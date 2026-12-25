//! Which beam continues which: the integer side of a beam-search step.
//!
//! Source `s` of a batch owns the decoder rows `s * K + k` for its beam slots
//! `k < K`. After every decoder step the search ranks the continuations
//! (parent slot, next token) of each source by score and then has to decide,
//! without looking at a score again:
//!
//! 1. which ranks finish a hypothesis and which ones stay alive
//!    ([`split_ranked`]);
//! 2. whether the source is searched any further ([`source_stops`]);
//! 3. which cached row, next token, and position every row of the next decoder
//!    call gets ([`plan_step`]).
//!
//! These decisions live here on plain integers and booleans. `seq2seq.rs` keeps
//! the scores, their total order, and the tensors, and turns the faults below
//! into contextual errors.
//!
//! # Verified properties
//!
//! `verus/generation.rs` proves for every admissible input that:
//!
//! - a full frontier always fills all `K` beams: among `K * (E + 1)` distinct
//!   continuations at most `K * E` end with one of `E` end tokens
//!   (`lemma_full_frontiers_fill_every_beam`), which is why the search ranks
//!   that many;
//! - row `s * K + k` of a step continues the row of the `k`-th best live
//!   continuation of source `s` with its token and position, and every other
//!   row is an unselected copy of itself with a PAD token, so no hypothesis
//!   ever moves to another source or overwrites one of its siblings;
//! - during a whole search the decoder cache of every live row holds exactly the
//!   tokens of the hypothesis kept there
//!   (`lemma_every_search_keeps_caches_and_hypotheses_together`), and that
//!   hypothesis began in a row of the same source
//!   (`lemma_every_search_keeps_hypotheses_with_their_source`), so the encoder
//!   rows never need to be gathered;
//! - a source stops at the length limit, without a successor, when its pool of
//!   finished hypotheses is final, or when its early-stopping rule says so, and
//!   equal scores are ranked by parent slot and then token, the order of the
//!   flattened `[K, V]` score matrix;
//! - the configuration, the cache size, and the shapes of an encoder output are
//!   refused exactly if a rule is broken, and the first broken one is named.
//!
//! Not proved: that the scores are right and that the ranking keeps the best
//! ones. Those are floating-point and heap operations; the tests of
//! `seq2seq.rs` compare them with a full sort and an exhaustive search.

use core::cmp::Ordering;

use crate::generation::bookkeeping::{
    FrontierPlan, beam_row, partition_frontier, required_cache_capacity,
};
use crate::generation::layout::first_outside_vocabulary;

#[cfg(verus_keep_ghost)]
use crate::generation::bookkeeping::{count_matching, fed_back_tokens, frontier_split_correct};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// When beam search stops a source row, mirroring Transformers' `early_stopping`.
///
/// All three rules wait for a full finished pool of `num_beams` hypotheses
/// and differ in how they decide that no live beam can still improve it. With
/// `c` the best live beam's cumulative log probability, `lp` the length
/// penalty, `w` the worst finished score, and `n` the live beam's generated
/// length, the heuristic stops once `c / n^lp <= w`, while "never" stops only
/// once `c / L^lp < w` for every reachable length `L`. Serializes exactly like
/// Transformers' `GenerationConfig.early_stopping`: [`Self::Eager`] as `true`,
/// [`Self::Heuristic`] as `false`, and [`Self::Never`] as `"never"`.
///
/// ```
/// use transformers::generation::EarlyStopping;
///
/// let never: EarlyStopping = serde_json::from_str("\"never\"").unwrap();
/// assert_eq!(never, EarlyStopping::Never);
/// assert_eq!(EarlyStopping::from(false), EarlyStopping::Heuristic);
/// assert_eq!(serde_json::to_string(&EarlyStopping::Eager).unwrap(), "true");
/// ```
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(not(verus_keep_ghost), derive(Default))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EarlyStopping {
    /// `true`: stop as soon as `num_beams` finished hypotheses exist.
    Eager,
    /// `false` (the Transformers default): stop once the best live beam, scored
    /// at its current generated length, cannot beat the worst finished score.
    #[cfg_attr(not(verus_keep_ghost), default)]
    Heuristic,
    /// `"never"`: stop only when no live beam can beat the worst finished score
    /// at any reachable length; identical to searching to the length bound.
    Never,
}

/// One continuation of a source without its score: beam `parent_slot` extended by `token_id`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Continuation {
    /// Slot of the extended beam within its source, below the beam width.
    pub(super) parent_slot: usize,
    /// Token that the continuation appends.
    pub(super) token_id: u32,
}

/// A live continuation that becomes a beam of the next step.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Successor {
    /// The extended beam and its new token.
    pub(super) continuation: Continuation,
    /// Explicit position of the new token, if the request supplies positions.
    pub(super) position: Option<i64>,
}

/// Decoder inputs of the next call, one entry per row `source * beams + slot`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(super) struct StepPlan {
    /// Row whose cache each row takes over; its own row for an idle one.
    pub(super) parent_indices: Vec<usize>,
    /// Next token of each row; PAD for an idle one.
    pub(super) tokens: Vec<i64>,
    /// Whether the row decodes a real token in this step.
    pub(super) valid: Vec<bool>,
    /// Explicit positions, zero for an idle row; absent without request positions.
    pub(super) positions: Option<Vec<i64>>,
}

/// First broken rule of a beam-search configuration.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConfigFault {
    /// The vocabulary is empty.
    EmptyVocabulary,
    /// No token may be generated.
    NoNewTokens,
    /// There is no beam.
    NoBeams,
    /// There are more beams than tokens to continue the first one with.
    BeamsExceedVocabulary,
    /// The number of returned sequences is not in `1..=beams`.
    ReturnCount,
    /// The length penalty cannot be used.
    Penalty(
        /// What is wrong with it.
        PenaltyFault,
    ),
    /// Some token ID does not fit `u32`.
    VocabularyExceedsTokenIds,
    /// The PAD token is not in the vocabulary.
    PadOutsideVocabulary,
    /// An end token is not in the vocabulary.
    EosOutsideVocabulary {
        /// The first such token in configuration order.
        token_id: u32,
    },
}

/// Why a length penalty cannot be used; decided by the caller, which owns the floats.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PenaltyFault {
    /// It is infinite or not a number.
    NotFinite,
    /// The normalizer of the longest hypothesis overflows or vanishes.
    NotRepresentable,
}

/// Why a cache cannot hold the beams of a request.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CacheFault {
    /// `sources * beams` rows overflow `usize`.
    RowsOverflow,
    /// The cache does not track one row per beam of every source.
    RowCount {
        /// The rows it has to track.
        expected: usize,
    },
    /// The longest prompt and the new tokens overflow `usize`.
    CapacityOverflow,
    /// A row can become longer than the cache allows.
    Capacity {
        /// Length of the longest prompt.
        longest_prompt: usize,
        /// Capacity that it needs: the prompt and all but the last new token.
        required: usize,
    },
}

/// First part of an encoder output whose shape does not belong to its hidden state.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EncoderFault {
    /// The hidden state has another batch or an empty axis.
    HiddenState,
    /// The mask is not `[batch, source]`.
    TokenMask,
    /// A captured hidden state differs from the final one.
    CapturedState(
        /// Its index.
        usize,
    ),
    /// An attention map is not `[batch, heads, source, source]` with some head.
    Attention(
        /// Its index.
        usize,
    ),
}

/// What a whole search planned: the plan of every step and the successors behind it.
#[cfg(verus_keep_ghost)]
#[verus_verify]
pub(super) struct PlannedSearch {
    /// Plan of each step.
    pub(super) plans: Seq<StepPlan>,
    /// Live successors of every source at each step.
    pub(super) successors: Seq<Seq<Vec<Successor>>>,
    /// Independent encoder rows.
    pub(super) sources: int,
    /// Beam width.
    pub(super) beams: int,
    /// PAD token of idle rows.
    pub(super) pad: u32,
    /// Whether the request supplies explicit positions.
    pub(super) has_positions: bool,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The continuation ends its hypothesis: by an end token, or because no more tokens may follow.
pub open spec fn ends(token_id: u32, eos: Seq<u32>, at_length_limit: bool) -> bool {
    at_length_limit || eos.contains(token_id)
}

/// Which ranks end their hypothesis.
pub(super) open spec fn ending_flags(
    ranked: Seq<Continuation>,
    eos: Seq<u32>,
    at_length_limit: bool,
) -> Seq<bool> {
    Seq::new(ranked.len(), |rank: int| ends(ranked[rank].token_id, eos, at_length_limit))
}

/// Continuations as a scan of every live beam and token yields them: each pair at most once.
pub(super) open spec fn distinct_continuations(ranked: Seq<Continuation>, beams: usize) -> bool {
    &&& forall|rank: int| 0 <= rank < ranked.len() ==> (#[trigger] ranked[rank]).parent_slot < beams
    &&& forall|a: int, b: int|
        0 <= a < b < ranked.len() ==> #[trigger] ranked[a] != #[trigger] ranked[b]
}

/// Number of indices below `n` that satisfy `rule`.
spec fn count_where(n: int, rule: spec_fn(int) -> bool) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        count_where(n - 1, rule) + if rule(n - 1) {
            1nat
        } else {
            0nat
        }
    }
}

/// Indices that satisfy one of two rules number at most both counts together.
proof fn lemma_count_of_a_union(
    n: int,
    either: spec_fn(int) -> bool,
    first: spec_fn(int) -> bool,
    second: spec_fn(int) -> bool,
)
    requires
        forall|i: int| 0 <= i < n && #[trigger] either(i) ==> first(i) || second(i),
    ensures
        count_where(n, either) <= count_where(n, first) + count_where(n, second),
    decreases n,
{
    if n > 0 {
        lemma_count_of_a_union(n - 1, either, first, second);
    }
}

/// A rule that no index satisfies counts nothing, and one that at most one satisfies counts it once.
proof fn lemma_count_of_at_most_one(n: int, rule: spec_fn(int) -> bool)
    requires
        forall|a: int, b: int| 0 <= a < b < n ==> !(#[trigger] rule(a) && #[trigger] rule(b)),
    ensures
        count_where(n, rule) <= 1,
        (forall|i: int| 0 <= i < n ==> !#[trigger] rule(i)) ==> count_where(n, rule) == 0,
    decreases n,
{
    if n > 0 {
        lemma_count_of_at_most_one(n - 1, rule);
        if rule(n - 1) {
            assert forall|i: int| 0 <= i < n - 1 implies !#[trigger] rule(i) by {
                assert(!(rule(i) && rule(n - 1)));
            }
        }
    }
}

/// At most `slots` distinct continuations append the same token to one of the first `slots` beams.
proof fn lemma_count_of_one_token(ranked: Seq<Continuation>, beams: usize, token: u32, slots: int)
    requires
        distinct_continuations(ranked, beams),
        slots >= 0,
    ensures
        count_where(
            ranked.len() as int,
            |i: int| ranked[i].token_id == token && ranked[i].parent_slot < slots,
        ) <= slots,
    decreases slots,
{
    let n = ranked.len() as int;
    let within = |i: int| ranked[i].token_id == token && ranked[i].parent_slot < slots;
    if slots == 0 {
        lemma_count_of_at_most_one(n, within);
    } else {
        let before = |i: int| ranked[i].token_id == token && ranked[i].parent_slot < slots - 1;
        let last = |i: int| ranked[i].token_id == token && ranked[i].parent_slot == slots - 1;
        lemma_count_of_one_token(ranked, beams, token, slots - 1);
        assert forall|a: int, b: int| 0 <= a < b < n implies !(#[trigger] last(a)
            && #[trigger] last(b)) by {
            assert(ranked[a] != ranked[b]);
        }
        lemma_count_of_at_most_one(n, last);
        lemma_count_of_a_union(n, within, before, last);
    }
}

/// At most `beams` distinct continuations per end token end a hypothesis.
proof fn lemma_count_of_end_tokens(ranked: Seq<Continuation>, beams: usize, eos: Seq<u32>)
    requires
        distinct_continuations(ranked, beams),
    ensures
        count_where(ranked.len() as int, |i: int| eos.contains(ranked[i].token_id)) <= beams
            * eos.len(),
    decreases eos.len(),
{
    let n = ranked.len() as int;
    let ending = |i: int| eos.contains(ranked[i].token_id);
    if eos.len() == 0 {
        lemma_count_of_at_most_one(n, ending);
    } else {
        let fewer = eos.drop_last();
        let token = eos.last();
        let earlier = |i: int| fewer.contains(ranked[i].token_id);
        let last = |i: int| ranked[i].token_id == token && ranked[i].parent_slot < beams;
        lemma_count_of_end_tokens(ranked, beams, fewer);
        lemma_count_of_one_token(ranked, beams, token, beams as int);
        assert forall|i: int| 0 <= i < n && #[trigger] ending(i) implies earlier(i) || last(i) by {
            let at = choose|at: int| 0 <= at < eos.len() && eos[at] == ranked[i].token_id;
            if at < eos.len() - 1 {
                assert(fewer[at] == ranked[i].token_id);
            } else {
                assert(ranked[i].parent_slot < beams);
            }
        }
        lemma_count_of_a_union(n, ending, earlier, last);
        assert(beams * eos.len() == beams * fewer.len() + beams) by (nonlinear_arith)
            requires
                eos.len() == fewer.len() + 1,
        ;
    }
}

/// The two counts of a flag list are complementary, and `count_where` counts the set ones.
proof fn lemma_flag_counts(flags: Seq<bool>, rule: spec_fn(int) -> bool, end: int)
    requires
        0 <= end <= flags.len(),
        forall|i: int| 0 <= i < end ==> #[trigger] flags[i] == rule(i),
    ensures
        count_matching(flags, true, 0, end) == count_where(end, rule),
        count_matching(flags, true, 0, end) + count_matching(flags, false, 0, end) == end,
    decreases end,
{
    if end > 0 {
        lemma_flag_counts(flags, rule, end - 1);
        assert(flags[end - 1] == rule(end - 1));
    }
}

/// `K * (E + 1)` distinct continuations contain at least `K` that do not end with an end token.
///
/// Each of the `E` end tokens can follow each of the `K` beams once, so at most
/// `K * E` of them end. This is the frontier that `frontier_capacity` ranks:
/// a beam only stays empty if fewer continuations have a finite score.
pub(super) proof fn lemma_full_frontiers_fill_every_beam(
    ranked: Seq<Continuation>,
    eos: Seq<u32>,
    beams: usize,
)
    requires
        distinct_continuations(ranked, beams),
        ranked.len() >= beams * (eos.len() + 1),
    ensures
        count_matching(ending_flags(ranked, eos, false), false, 0, ranked.len() as int) >= beams,
{
    let flags = ending_flags(ranked, eos, false);
    let ending = |i: int| eos.contains(ranked[i].token_id);
    lemma_flag_counts(flags, ending, ranked.len() as int);
    lemma_count_of_end_tokens(ranked, beams, eos);
    assert(beams * (eos.len() + 1) == beams * eos.len() + beams) by (nonlinear_arith);
}

/// At the length limit every rank ends, so none is left to continue.
proof fn lemma_nothing_lives_at_the_limit(ranked: Seq<Continuation>, eos: Seq<u32>)
    ensures
        count_matching(ending_flags(ranked, eos, true), false, 0, ranked.len() as int) == 0,
{
    let flags = ending_flags(ranked, eos, true);
    let every = |i: int| true;
    lemma_flag_counts(flags, every, ranked.len() as int);
    lemma_count_of_everything(ranked.len() as int, every);
}

/// A rule that every index satisfies counts all of them.
proof fn lemma_count_of_everything(n: int, rule: spec_fn(int) -> bool)
    requires
        n >= 0,
        forall|i: int| 0 <= i < n ==> #[trigger] rule(i),
    ensures
        count_where(n, rule) == n,
    decreases n,
{
    if n > 0 {
        lemma_count_of_everything(n - 1, rule);
        assert(rule(n - 1));
    }
}

/// Row `row` takes over beam `parent_slot` of its own source and decodes the successor's token.
pub(super) open spec fn row_continues(
    plan: StepPlan,
    row: int,
    source: int,
    beams: int,
    successor: Successor,
) -> bool {
    &&& plan.parent_indices@[row] == source * beams + successor.continuation.parent_slot
    &&& plan.tokens@[row] == successor.continuation.token_id
    &&& plan.valid@[row]
    &&& plan.positions matches Some(positions) ==> successor.position == Some(positions@[row])
}

/// Row `row` keeps its own cache and decodes nothing.
pub(super) open spec fn row_is_idle(plan: StepPlan, row: int, pad: u32) -> bool {
    &&& plan.parent_indices@[row] == row
    &&& plan.tokens@[row] == pad
    &&& !plan.valid@[row]
    &&& plan.positions matches Some(positions) ==> positions@[row] == 0
}

/// Row `row` does what the successors of its source say about its slot.
pub(super) open spec fn row_is_planned(
    plan: StepPlan,
    row: int,
    beams: int,
    pad: u32,
    successors: Seq<Vec<Successor>>,
) -> bool {
    let source = row / beams;
    let slot = row % beams;
    if slot < successors[source]@.len() {
        row_continues(plan, row, source, beams, successors[source]@[slot])
    } else {
        row_is_idle(plan, row, pad)
    }
}

/// The first `rows` rows of a plan are complete.
pub(super) open spec fn rows_are_planned(
    plan: StepPlan,
    rows: int,
    beams: int,
    pad: u32,
    has_positions: bool,
    successors: Seq<Vec<Successor>>,
) -> bool {
    &&& plan.parent_indices.len() == rows
    &&& plan.tokens.len() == rows
    &&& plan.valid.len() == rows
    &&& plan.positions is Some == has_positions
    &&& plan.positions matches Some(positions) ==> positions.len() == rows
    &&& forall|row: int| 0 <= row < rows ==> #[trigger] row_is_planned(
        plan,
        row,
        beams,
        pad,
        successors,
    )
}

/// Every source has at most `beams` successors, each of one of its own beams.
pub(super) open spec fn successors_fit(successors: Seq<Vec<Successor>>, beams: int) -> bool {
    forall|source: int|
        0 <= source < successors.len() ==> #[trigger] source_successors_fit(
            successors[source]@,
            beams,
        )
}

/// One source has at most `beams` successors, each of one of its own beams.
pub(super) open spec fn source_successors_fit(successors: Seq<Successor>, beams: int) -> bool {
    &&& successors.len() <= beams
    &&& forall|slot: int|
        0 <= slot < successors.len() ==> (#[trigger] successors[slot]).continuation.parent_slot
            < beams
}

/// A planned row takes its cache from a row of the same source.
pub(super) proof fn lemma_parents_stay_with_their_source(
    plan: StepPlan,
    rows: int,
    beams: int,
    pad: u32,
    has_positions: bool,
    successors: Seq<Vec<Successor>>,
    row: int,
)
    requires
        beams > 0,
        rows == successors.len() * beams,
        successors_fit(successors, beams),
        rows_are_planned(plan, rows, beams, pad, has_positions, successors),
        0 <= row < rows,
    ensures
        plan.parent_indices@[row] as int / beams == row / beams,
        plan.parent_indices@[row] < rows,
{
    let source = row / beams;
    let slot = row % beams;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row, beams);
    vstd::arithmetic::div_mod::lemma_mod_pos_bound(row, beams);
    assert(0 <= source < successors.len()) by (nonlinear_arith)
        requires
            row == beams * source + slot,
            0 <= slot < beams,
            0 <= row < successors.len() * beams,
    ;
    assert(row_is_planned(plan, row, beams, pad, successors));
    assert(source_successors_fit(successors[source]@, beams));
    if slot < successors[source]@.len() {
        let parent_slot = successors[source]@[slot].continuation.parent_slot as int;
        assert(row_continues(plan, row, source, beams, successors[source]@[slot]));
        assert(parent_slot < beams);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            source * beams + parent_slot,
            beams,
            source,
            parent_slot,
        );
        let sources = successors.len() as int;
        assert(source * beams + beams <= sources * beams) by (nonlinear_arith)
            requires
                source + 1 <= sources,
                beams > 0,
        ;
    }
}

/// Tokens that the decoder cache holds per row after it is reordered and `plan` is decoded.
///
/// The reorder gathers the parent rows; then each valid row appends its token,
/// and an idle row, whose token is masked, appends nothing.
pub(super) open spec fn cached_after(cached: Seq<Seq<i64>>, plan: StepPlan) -> Seq<Seq<i64>> {
    Seq::new(
        plan.parent_indices@.len(),
        |row: int|
            {
                let history = cached[plan.parent_indices@[row] as int];
                if plan.valid@[row] {
                    history.push(plan.tokens@[row])
                } else {
                    history
                }
            },
    )
}

/// Every live row's cache holds exactly the generated tokens of its hypothesis.
pub(super) open spec fn caches_match(
    cached: Seq<Seq<i64>>,
    hypotheses: Seq<Option<Seq<i64>>>,
) -> bool {
    &&& cached.len() == hypotheses.len()
    &&& forall|row: int|
        0 <= row < hypotheses.len() ==> (#[trigger] hypotheses[row] matches Some(tokens)
            ==> cached[row] == tokens)
}

/// A live row's next hypothesis is its parent's with one more token; an idle row has none.
pub(super) open spec fn extends_parents(
    hypotheses: Seq<Option<Seq<i64>>>,
    next: Seq<Option<Seq<i64>>>,
    plan: StepPlan,
) -> bool {
    &&& next.len() == hypotheses.len()
    &&& forall|row: int|
        0 <= row < next.len() ==> if #[trigger] plan.valid@[row] {
            &&& hypotheses[plan.parent_indices@[row] as int] is Some
            &&& next[row] == Some(
                hypotheses[plan.parent_indices@[row] as int]->Some_0.push(plan.tokens@[row]),
            )
        } else {
            next[row] is None
        }
}

/// After a step the cache of every live row holds exactly the tokens of its hypothesis.
///
/// `hypotheses[row]` are the generated tokens of the beam in that row before
/// the step, and `next[row]` those of the beam that the search keeps there
/// afterwards. A row of a finished source keeps the cache it had.
pub(super) proof fn lemma_cached_rows_hold_their_hypotheses(
    cached: Seq<Seq<i64>>,
    hypotheses: Seq<Option<Seq<i64>>>,
    next: Seq<Option<Seq<i64>>>,
    plan: StepPlan,
    rows: int,
    beams: int,
    pad: u32,
    has_positions: bool,
    successors: Seq<Vec<Successor>>,
)
    requires
        beams > 0,
        rows == successors.len() * beams,
        hypotheses.len() == rows,
        successors_fit(successors, beams),
        rows_are_planned(plan, rows, beams, pad, has_positions, successors),
        caches_match(cached, hypotheses),
        extends_parents(hypotheses, next, plan),
    ensures
        caches_match(cached_after(cached, plan), next),
        forall|row: int|
            0 <= row < rows && !#[trigger] plan.valid@[row] ==> cached_after(cached, plan)[row]
                == cached[row],
{
    assert forall|row: int| 0 <= row < rows implies (#[trigger] next[row] matches Some(tokens)
        ==> cached_after(cached, plan)[row] == tokens) by {
        lemma_parents_stay_with_their_source(
            plan,
            rows,
            beams,
            pad,
            has_positions,
            successors,
            row,
        );
        if plan.valid@[row] {
            let parent = plan.parent_indices@[row] as int;
            assert(hypotheses[parent] is Some);
        }
    }
    assert forall|row: int| 0 <= row < rows && !#[trigger] plan.valid@[row] implies cached_after(
        cached,
        plan,
    )[row] == cached[row] by {
        assert(row_is_planned(plan, row, beams, pad, successors));
    }
}

impl PlannedSearch {
    /// Decoder rows, `beams` for each source.
    pub(super) open spec fn rows(self) -> int {
        self.sources * self.beams
    }

    /// Step `step` is what `plan_step` returns for successors that fit the beam width.
    pub(super) open spec fn step_is_planned(self, step: int) -> bool {
        &&& self.successors[step].len() == self.sources
        &&& successors_fit(self.successors[step], self.beams)
        &&& rows_are_planned(
            self.plans[step],
            self.rows(),
            self.beams,
            self.pad,
            self.has_positions,
            self.successors[step],
        )
    }

    /// Every step is planned for the same rows.
    pub(super) open spec fn is_planned(self) -> bool {
        &&& self.beams > 0
        &&& self.successors.len() == self.plans.len()
        &&& forall|step: int|
            0 <= step < self.plans.len() ==> #[trigger] self.step_is_planned(step)
    }

    /// Generated tokens that each row's cache holds after the first `steps` steps.
    pub(super) open spec fn cached(self, steps: int) -> Seq<Seq<i64>>
        decreases steps,
    {
        if steps <= 0 {
            Seq::new(self.rows() as nat, |row: int| Seq::empty())
        } else {
            cached_after(self.cached(steps - 1), self.plans[steps - 1])
        }
    }

    /// Row where the hypothesis that `row` holds after `steps` steps began.
    pub(super) open spec fn origin(self, steps: int, row: int) -> int
        decreases steps,
    {
        if steps <= 0 {
            row
        } else {
            self.origin(steps - 1, self.plans[steps - 1].parent_indices@[row] as int)
        }
    }
}

/// During a whole search every live row's cache holds exactly the tokens of its hypothesis.
///
/// `hypotheses[step]` are the beams before step `step`. The first ones have no
/// generated tokens; which of them are live does not matter.
pub(super) proof fn lemma_every_search_keeps_caches_and_hypotheses_together(
    search: PlannedSearch,
    hypotheses: Seq<Seq<Option<Seq<i64>>>>,
    steps: int,
)
    requires
        search.is_planned(),
        0 <= steps <= search.plans.len(),
        hypotheses.len() == search.plans.len() + 1,
        hypotheses[0].len() == search.rows(),
        forall|row: int|
            0 <= row < search.rows() ==> (#[trigger] hypotheses[0][row] matches Some(tokens)
                ==> tokens.len() == 0),
        forall|step: int|
            0 <= step < search.plans.len() ==> extends_parents(
                hypotheses[step],
                hypotheses[step + 1],
                #[trigger] search.plans[step],
            ),
    ensures
        hypotheses[steps].len() == search.rows(),
        caches_match(search.cached(steps), hypotheses[steps]),
    decreases steps,
{
    if steps == 0 {
        assert forall|row: int| 0 <= row < search.rows() implies (#[trigger] hypotheses[0][row]
            matches Some(tokens) ==> search.cached(0)[row] == tokens) by {
            if let Some(tokens) = hypotheses[0][row] {
                assert(tokens =~= Seq::empty());
            }
        }
    } else {
        let last = steps - 1;
        lemma_every_search_keeps_caches_and_hypotheses_together(search, hypotheses, last);
        assert(search.step_is_planned(last));
        assert(extends_parents(hypotheses[last], hypotheses[last + 1], search.plans[last]));
        lemma_cached_rows_hold_their_hypotheses(
            search.cached(last),
            hypotheses[last],
            hypotheses[steps],
            search.plans[last],
            search.rows(),
            search.beams,
            search.pad,
            search.has_positions,
            search.successors[last],
        );
    }
}

/// During a whole search no hypothesis ever leaves the rows of its source.
///
/// The encoder output is expanded once, source `s` to rows `s * K..(s + 1) * K`,
/// and never gathered again. A row therefore always attends to the encoder rows
/// of the source that its hypothesis answers.
pub(super) proof fn lemma_every_search_keeps_hypotheses_with_their_source(
    search: PlannedSearch,
    steps: int,
    row: int,
)
    requires
        search.is_planned(),
        0 <= steps <= search.plans.len(),
        0 <= row < search.rows(),
    ensures
        0 <= search.origin(steps, row) < search.rows(),
        search.origin(steps, row) / search.beams == row / search.beams,
    decreases steps,
{
    if steps > 0 {
        let last = steps - 1;
        assert(search.step_is_planned(last));
        lemma_parents_stay_with_their_source(
            search.plans[last],
            search.rows(),
            search.beams,
            search.pad,
            search.has_positions,
            search.successors[last],
            row,
        );
        let parent = search.plans[last].parent_indices@[row] as int;
        lemma_every_search_keeps_hypotheses_with_their_source(search, last, parent);
    }
}

/// Position of a continuation in the flattened `[beams, vocabulary]` score matrix.
pub(super) open spec fn flat_index(continuation: Continuation, vocabulary: int) -> int {
    continuation.parent_slot * vocabulary + continuation.token_id
}

/// Ties are broken in the order of the flattened score matrix, as one `topk` over it would.
pub(super) proof fn lemma_tie_order_is_the_flat_order(
    left: Continuation,
    right: Continuation,
    vocabulary: int,
)
    requires
        left.token_id < vocabulary,
        right.token_id < vocabulary,
    ensures
        ties_before(left, right) <==> flat_index(left, vocabulary) < flat_index(right, vocabulary),
{
    let (a, b) = (left.parent_slot as int, right.parent_slot as int);
    if a < b {
        assert(a * vocabulary + vocabulary <= b * vocabulary) by (nonlinear_arith)
            requires
                a < b,
                vocabulary > 0,
        ;
    } else if b < a {
        assert(b * vocabulary + vocabulary <= a * vocabulary) by (nonlinear_arith)
            requires
                b < a,
                vocabulary > 0,
        ;
    }
}

/// With equal scores, `left` is ranked before `right`: by parent slot, then by token.
pub(super) open spec fn ties_before(left: Continuation, right: Continuation) -> bool {
    ||| left.parent_slot < right.parent_slot
    ||| left.parent_slot == right.parent_slot && left.token_id < right.token_id
}

/// Every end token is in the vocabulary.
pub open spec fn tokens_in_vocabulary(tokens: Seq<u32>, vocabulary: usize) -> bool {
    forall|i: int| 0 <= i < tokens.len() ==> #[trigger] tokens[i] < vocabulary
}

} // verus!

/// Returns whether a token ends a hypothesis.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(found => ensures found == eos@.contains(token_id)))]
pub(super) fn is_end_token(token_id: u32, eos: &[u32]) -> bool {
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= eos.len(),
            forall|i: int| 0 <= i < index ==> #[trigger] eos[i] != token_id,
        decreases eos.len() - index,
    ))]
    while index < eos.len() {
        if eos[index] == token_id {
            return true;
        }
        index += 1;
    }
    false
}

/// Orders two continuations of equal score: by parent slot, then by token.
///
/// The order is total and strict, so a ranking never depends on the order in
/// which continuations are visited. It is that of the flattened
/// `[beams, vocabulary]` score matrix (`lemma_tie_order_is_the_flat_order`).
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(order =>
    ensures
        match order {
            Ordering::Less => ties_before(left, right),
            Ordering::Equal => left == right,
            Ordering::Greater => ties_before(right, left),
        }
))]
pub(super) fn tie_order(left: Continuation, right: Continuation) -> Ordering {
    match left.parent_slot.cmp(&right.parent_slot) {
        Ordering::Equal => left.token_id.cmp(&right.token_id),
        order => order,
    }
}

/// Splits the ranked continuations of one source into finished and live ones.
///
/// Verified: `finalized` lists exactly the ranks below `beams` that end their
/// hypothesis and `selected` the first `beams` ranks that do not, both best
/// first. At the length limit nothing lives on. Before it, a full frontier of
/// distinct continuations, as `frontier_capacity` sizes it, fills every beam.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(plan =>
    ensures
        frontier_split_correct(plan, ending_flags(ranked@, eos@, at_length_limit), beams),
        at_length_limit ==> plan.selected.len() == 0,
        !at_length_limit && distinct_continuations(ranked@, beams)
            && ranked.len() >= beams * (eos.len() + 1) ==> plan.selected.len() == beams,
))]
pub(super) fn split_ranked(
    ranked: &[Continuation],
    eos: &[u32],
    beams: usize,
    at_length_limit: bool,
) -> FrontierPlan {
    let mut finished: Vec<bool> = Vec::with_capacity(ranked.len());
    let mut rank = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            rank <= ranked.len(),
            finished.len() == rank,
            forall|r: int| 0 <= r < rank ==> #[trigger] finished@[r]
                == ends(ranked[r].token_id, eos@, at_length_limit),
        decreases ranked.len() - rank,
    ))]
    while rank < ranked.len() {
        finished.push(at_length_limit || is_end_token(ranked[rank].token_id, eos));
        rank += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(finished@ =~= ending_flags(ranked@, eos@, at_length_limit));
        if at_length_limit {
            lemma_nothing_lives_at_the_limit(ranked@, eos@);
        } else if distinct_continuations(ranked@, beams)
            && ranked.len() >= beams * (eos.len() + 1) {
            lemma_full_frontiers_fill_every_beam(ranked@, eos@, beams);
        }
    }
    partition_frontier(&finished, beams)
}

/// Decides whether a source is searched any further.
///
/// `successors` is the number of its live continuations and `pool_full` tells
/// whether it has as many finished hypotheses as beams. `heuristic_final` and
/// `pool_final` are the outcomes of the two score comparisons, which are only
/// true for a full pool: whether the best live beam, scored at its current
/// length, does not beat the worst finished hypothesis, and whether none of its
/// descendants can at any length.
///
/// Verified: a source stops at the length limit, without a successor, when its
/// pool is final, or by its rule. One that goes on has at least one live beam.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(stops =>
    ensures
        !stops <==> !at_length_limit && successors > 0 && !pool_final && match rule {
            EarlyStopping::Eager => !pool_full,
            EarlyStopping::Heuristic => !heuristic_final,
            EarlyStopping::Never => true,
        },
))]
pub(super) fn source_stops(
    rule: EarlyStopping,
    at_length_limit: bool,
    successors: usize,
    pool_full: bool,
    heuristic_final: bool,
    pool_final: bool,
) -> bool {
    let rule_stops = match rule {
        EarlyStopping::Eager => pool_full,
        EarlyStopping::Heuristic => heuristic_final,
        EarlyStopping::Never => false,
    };
    at_length_limit || successors == 0 || rule_stops || pool_final
}

/// Marks the rows whose hypothesis is still searched.
///
/// `occupied[row]` tells whether the row holds a hypothesis and `done[source]`
/// whether its source has stopped. `occupied` has `beams` rows per source.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(rows =>
    requires
        beams > 0,
        occupied.len() == done.len() * beams,
    ensures
        rows.len() == occupied.len(),
        forall|row: int| 0 <= row < rows.len() ==> #[trigger] rows@[row]
            == (occupied[row] && !done[row / (beams as int)]),
))]
pub(super) fn live_rows(occupied: &[bool], done: &[bool], beams: usize) -> Vec<bool> {
    let mut rows = Vec::with_capacity(occupied.len());
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            beams > 0,
            occupied.len() == done.len() * beams,
            row <= occupied.len(),
            rows.len() == row,
            forall|r: int| 0 <= r < row ==> #[trigger] rows@[r]
                == (occupied[r] && !done[r / (beams as int)]),
        decreases occupied.len() - row,
    ))]
    while row < occupied.len() {
        #[cfg(verus_keep_ghost)]
        proof! {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row as int, beams as int);
            assert((row / beams) < done.len()) by (nonlinear_arith)
                requires
                    row == beams * (row / beams) + row % beams,
                    row % beams >= 0,
                    0 <= row < done.len() * beams,
            ;
        }
        rows.push(occupied[row] && !done[row / beams]);
        row += 1;
    }
    rows
}

/// Builds the next decoder call from the live successors of every source.
///
/// `successors[source]` lists the source's next beams, best first; it is empty
/// for a source that has stopped. The result has one row per beam slot. `None`
/// means that a successor lacks the explicit position that the request requires.
///
/// Verified: row `source * beams + slot` takes over the cached row of the
/// `slot`-th successor's parent, which belongs to the same source
/// (`lemma_parents_stay_with_their_source`), with that successor's token and
/// position. A slot without a successor keeps its own cache and decodes a PAD
/// token with a false mask.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(plan =>
    requires
        beams > 0,
        successors.len() * beams <= usize::MAX,
        successors_fit(successors@, beams as int),
    ensures
        match plan {
            Some(plan) => rows_are_planned(
                plan,
                successors.len() * beams,
                beams as int,
                pad,
                has_positions,
                successors@,
            ),
            None => {
                &&& has_positions
                &&& exists|source: int, slot: int| {
                    &&& 0 <= source < successors.len()
                    &&& 0 <= slot < successors[source]@.len()
                    &&& (#[trigger] successors[source]@[slot]).position is None
                }
            },
        },
))]
pub(super) fn plan_step(
    beams: usize,
    pad: u32,
    has_positions: bool,
    successors: &[Vec<Successor>],
) -> Option<StepPlan> {
    let rows = successors.len() * beams;
    let mut plan = StepPlan {
        parent_indices: Vec::with_capacity(rows),
        tokens: Vec::with_capacity(rows),
        valid: Vec::with_capacity(rows),
        positions: if has_positions {
            Some(Vec::with_capacity(rows))
        } else {
            None
        },
    };
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            beams > 0,
            rows == successors.len() * beams,
            successors_fit(successors@, beams as int),
            row <= rows,
            rows_are_planned(plan, row as int, beams as int, pad, has_positions, successors@),
        decreases rows - row,
    ))]
    while row < rows {
        let source = row / beams;
        let slot = row % beams;
        #[cfg(verus_keep_ghost)]
        proof! {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row as int, beams as int);
            assert(source < successors.len()) by (nonlinear_arith)
                requires
                    row == beams * source + slot,
                    0 <= slot < beams,
                    0 <= row < successors.len() * beams,
            ;
            assert(source * beams <= row) by (nonlinear_arith)
                requires
                    row == beams * source + slot,
                    slot >= 0,
            ;
            assert(source * beams + beams <= rows) by (nonlinear_arith)
                requires
                    source < successors.len(),
                    rows == successors.len() * beams,
            ;
            assert(source_successors_fit(successors@[source as int]@, beams as int));
        }
        let mut parent = row;
        let mut token = pad;
        let mut valid = false;
        let mut position = 0;
        if slot < successors[source].len() {
            let successor = successors[source][slot];
            parent = beam_row(source, beams, successor.continuation.parent_slot)?;
            token = successor.continuation.token_id;
            valid = true;
            if has_positions {
                position = successor.position?;
            }
        }
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = plan;
        }
        plan.parent_indices.push(parent);
        plan.tokens.push(i64::from(token));
        plan.valid.push(valid);
        if let Some(positions) = &mut plan.positions {
            positions.push(position);
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|earlier: int| 0 <= earlier < row + 1 implies #[trigger] row_is_planned(
                plan,
                earlier,
                beams as int,
                pad,
                successors@,
            ) by {
                if earlier < row {
                    assert(row_is_planned(before, earlier, beams as int, pad, successors@));
                }
            }
        }
        row += 1;
    }
    Some(plan)
}

/// Finds the first broken rule of a beam-search configuration.
///
/// `penalty` is the caller's verdict on the length penalty, which needs floats.
/// Verified: a configuration is accepted exactly if every documented rule
/// holds, and otherwise the first broken rule in the order of
/// [`ConfigFault`] is named.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        ({
            let sizes = 0 < vocabulary && 0 < max_new_tokens;
            let widths = sizes && 0 < beams <= vocabulary;
            let counts = widths && 1 <= returned <= beams;
            let scores = counts && penalty is None;
            let tokens = scores && vocabulary - 1 <= u32::MAX;
            let padded = tokens && pad < vocabulary;
            match fault {
                None => padded && tokens_in_vocabulary(eos@, vocabulary),
                Some(ConfigFault::EmptyVocabulary) => vocabulary == 0,
                Some(ConfigFault::NoNewTokens) => vocabulary > 0 && max_new_tokens == 0,
                Some(ConfigFault::NoBeams) => sizes && beams == 0,
                Some(ConfigFault::BeamsExceedVocabulary) => sizes && beams > vocabulary,
                Some(ConfigFault::ReturnCount) => widths && !(1 <= returned <= beams),
                Some(ConfigFault::Penalty(reason)) => counts && penalty == Some(reason),
                Some(ConfigFault::VocabularyExceedsTokenIds) => scores
                    && vocabulary - 1 > u32::MAX,
                Some(ConfigFault::PadOutsideVocabulary) => tokens && pad >= vocabulary,
                Some(ConfigFault::EosOutsideVocabulary { token_id }) => {
                    &&& padded
                    &&& exists|i: int| {
                        &&& 0 <= i < eos.len()
                        &&& #[trigger] eos[i] == token_id
                        &&& token_id >= vocabulary
                        &&& tokens_in_vocabulary(eos@.take(i), vocabulary)
                    }
                },
            }
        }),
))]
pub(super) fn config_fault(
    vocabulary: usize,
    max_new_tokens: usize,
    beams: usize,
    returned: usize,
    penalty: Option<PenaltyFault>,
    pad: u32,
    eos: &[u32],
) -> Option<ConfigFault> {
    if vocabulary == 0 {
        return Some(ConfigFault::EmptyVocabulary);
    }
    if max_new_tokens == 0 {
        return Some(ConfigFault::NoNewTokens);
    }
    if beams == 0 {
        return Some(ConfigFault::NoBeams);
    }
    if beams > vocabulary {
        return Some(ConfigFault::BeamsExceedVocabulary);
    }
    if returned == 0 || returned > beams {
        return Some(ConfigFault::ReturnCount);
    }
    if let Some(reason) = penalty {
        return Some(ConfigFault::Penalty(reason));
    }
    if vocabulary - 1 > u32::MAX as usize {
        return Some(ConfigFault::VocabularyExceedsTokenIds);
    }
    if pad as usize >= vocabulary {
        return Some(ConfigFault::PadOutsideVocabulary);
    }
    let index = first_outside_vocabulary(eos, vocabulary)?;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(tokens_in_vocabulary(eos@.take(index as int), vocabulary));
        assert(eos[index as int] >= vocabulary);
    }
    Some(ConfigFault::EosOutsideVocabulary {
        token_id: eos[index],
    })
}

/// Returns the decoder rows of a request, one per beam of every source.
///
/// Verified: the rows are `sources * beams`, the cache tracks exactly that
/// many, and each row can take its prompt and all but the last new token,
/// which is never fed back. Otherwise the first violated condition is reported,
/// in the order of [`CacheFault`].
///
/// # Errors
///
/// See [`CacheFault`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        match result {
            Ok(rows) => {
                &&& rows == sources * beams
                &&& rows == cache_rows
                &&& fed_back_tokens(max_new_tokens as int) <= cache_capacity
                &&& forall|source: int| 0 <= source < prompt_lengths.len() ==>
                    #[trigger] prompt_lengths[source] + fed_back_tokens(max_new_tokens as int)
                        <= cache_capacity
            },
            Err(CacheFault::RowsOverflow) => sources * beams > usize::MAX,
            Err(CacheFault::RowCount { expected }) => {
                &&& expected == sources * beams
                &&& cache_rows != expected
            },
            Err(CacheFault::CapacityOverflow) => {
                &&& cache_rows == sources * beams
                &&& exists|source: int| 0 <= source < prompt_lengths.len()
                    && #[trigger] prompt_lengths[source] + fed_back_tokens(max_new_tokens as int)
                        > usize::MAX
            },
            Err(CacheFault::Capacity { longest_prompt, required }) => {
                &&& cache_rows == sources * beams
                &&& required == longest_prompt + fed_back_tokens(max_new_tokens as int)
                &&& required > cache_capacity
                &&& prompt_lengths@.contains(longest_prompt) || longest_prompt == 0
                &&& forall|source: int| 0 <= source < prompt_lengths.len() ==>
                    #[trigger] prompt_lengths[source] <= longest_prompt
            },
        },
))]
pub(super) fn expanded_rows(
    sources: usize,
    beams: usize,
    cache_rows: usize,
    cache_capacity: usize,
    prompt_lengths: &[usize],
    max_new_tokens: usize,
) -> Result<usize, CacheFault> {
    let Some(rows) = sources.checked_mul(beams) else {
        return Err(CacheFault::RowsOverflow);
    };
    if cache_rows != rows {
        return Err(CacheFault::RowCount { expected: rows });
    }
    let mut longest_prompt = 0;
    let mut source = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            source <= prompt_lengths.len(),
            prompt_lengths@.contains(longest_prompt) || longest_prompt == 0,
            forall|s: int| 0 <= s < source ==> #[trigger] prompt_lengths[s] <= longest_prompt,
        decreases prompt_lengths.len() - source,
    ))]
    while source < prompt_lengths.len() {
        if prompt_lengths[source] > longest_prompt {
            longest_prompt = prompt_lengths[source];
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(prompt_lengths@[source as int] == longest_prompt);
            }
        }
        source += 1;
    }
    let Some(required) = required_cache_capacity(longest_prompt, max_new_tokens) else {
        return Err(CacheFault::CapacityOverflow);
    };
    if cache_capacity < required {
        return Err(CacheFault::Capacity {
            longest_prompt,
            required,
        });
    }
    Ok(rows)
}

/// Checks the shapes of an encoder output for `batch` rows.
///
/// `hidden` is the shape `[batch, source, width]` of the final hidden state,
/// `mask` that of its token mask, and `states` and `attentions` those of the
/// optional captures.
///
/// Verified: `None` exactly if every tensor has the documented shape, and
/// otherwise the first misshapen one, captures by their index.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        ({
            let source = hidden[1];
            let hidden_fits = hidden[0] == batch && hidden[1] > 0 && hidden[2] > 0;
            let mask_fits = mask matches Some(dims) ==> dims[0] == batch && dims[1] == source;
            match fault {
                None => {
                    &&& hidden_fits
                    &&& mask_fits
                    &&& forall|i: int| 0 <= i < states.len() ==> #[trigger] states[i]@ == hidden@
                    &&& forall|i: int| 0 <= i < attentions.len() ==> attention_fits(
                        #[trigger] attentions[i]@, batch, source)
                },
                Some(EncoderFault::HiddenState) => !hidden_fits,
                Some(EncoderFault::TokenMask) => hidden_fits && !mask_fits,
                Some(EncoderFault::CapturedState(index)) => {
                    &&& hidden_fits
                    &&& mask_fits
                    &&& index < states.len()
                    &&& states[index as int]@ != hidden@
                    &&& forall|i: int| 0 <= i < index ==> #[trigger] states[i]@ == hidden@
                },
                Some(EncoderFault::Attention(index)) => {
                    &&& hidden_fits
                    &&& mask_fits
                    &&& forall|i: int| 0 <= i < states.len() ==> #[trigger] states[i]@ == hidden@
                    &&& index < attentions.len()
                    &&& !attention_fits(attentions[index as int]@, batch, source)
                    &&& forall|i: int| 0 <= i < index ==> attention_fits(
                        #[trigger] attentions[i]@, batch, source)
                },
            }
        }),
))]
pub(super) fn encoder_fault(
    batch: usize,
    hidden: [usize; 3],
    mask: Option<[usize; 2]>,
    states: &[[usize; 3]],
    attentions: &[[usize; 4]],
) -> Option<EncoderFault> {
    let source = hidden[1];
    if hidden[0] != batch || source == 0 || hidden[2] == 0 {
        return Some(EncoderFault::HiddenState);
    }
    let mask_fits = match mask {
        Some(dims) => dims[0] == batch && dims[1] == source,
        None => true,
    };
    if !mask_fits {
        return Some(EncoderFault::TokenMask);
    }
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= states.len(),
            hidden[0] == batch && hidden[1] == source && source > 0 && hidden[2] > 0,
            mask matches Some(dims) ==> dims[0] == batch && dims[1] == source,
            forall|i: int| 0 <= i < index ==> #[trigger] states[i]@ == hidden@,
        decreases states.len() - index,
    ))]
    while index < states.len() {
        let dims = states[index];
        if dims[0] != batch || dims[1] != source || dims[2] != hidden[2] {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(dims@[0] != hidden@[0] || dims@[1] != hidden@[1] || dims@[2] != hidden@[2]);
            }
            return Some(EncoderFault::CapturedState(index));
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(dims@ =~= hidden@);
        }
        index += 1;
    }
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= attentions.len(),
            hidden[0] == batch && hidden[1] == source && source > 0 && hidden[2] > 0,
            mask matches Some(dims) ==> dims[0] == batch && dims[1] == source,
            forall|i: int| 0 <= i < states.len() ==> #[trigger] states[i]@ == hidden@,
            forall|i: int| 0 <= i < index ==> attention_fits(
                #[trigger] attentions[i]@, batch, source),
        decreases attentions.len() - index,
    ))]
    while index < attentions.len() {
        let dims = attentions[index];
        if dims[0] != batch || dims[1] == 0 || dims[2] != source || dims[3] != source {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(!attention_fits(dims@, batch, source));
            }
            return Some(EncoderFault::Attention(index));
        }
        index += 1;
    }
    None
}

#[cfg(verus_keep_ghost)]
verus! {

/// An attention map has shape `[batch, heads, source, source]` with at least one head.
pub open spec fn attention_fits(dims: Seq<usize>, batch: usize, source: usize) -> bool {
    &&& dims[0] == batch
    &&& dims[1] > 0
    &&& dims[2] == source
    &&& dims[3] == source
}

} // verus!

#[cfg(test)]
#[path = "beams_tests.rs"]
mod tests;
