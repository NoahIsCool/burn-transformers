//! Which query may attend to which key, decided on integers and checked in place by Verus.
//!
//! [`AttentionConnectivity`] is the rule of one layer, [`AttentionConnectivity::excludes`]
//! applies it to one link, and [`plan_positions`] turns it into the one comparison of
//! small integers that the parent module evaluates on tensors. The module holds no Burn
//! types, so that Verus checks these exact bodies through `verus/attention.rs` (see
//! `verus/README.md`).
//!
//! # Positions
//!
//! A mask has `Q` query rows and `K` key columns, and row `t` is the token of column
//! `t + K - Q`. A column's *local position* is
//!
//! - its index when no key mask is given, or
//! - the number of valid tokens before it in its row when one is: `cumsum(valid) - 1`,
//!   formed from a running count of the row's tokens that can reach `K`.
//!
//! Its *absolute position* adds `key_start`, the number of tokens that a cache dropped
//! before the first key. The rules speak about absolute positions, tensors compare local
//! ones, and [`plan_positions`] chooses a comparison that gives the same answer.
//!
//! # Verified properties
//!
//! - [`AttentionConnectivity::excludes`] is the table of the parent module for every rule,
//!   with and without causality. A causal rule hides every later key
//!   (`lemma_causal_rules_hide_later_keys`). What a usable rule shows is one interval that
//!   holds the query's own token (`lemma_visible_keys_are_one_interval`).
//! - [`connectivity_fault`] refuses exactly the rules under which a token cannot see itself.
//! - [`plan_positions`] refuses a mask exactly when its alignment or its integers cannot
//!   work, in this order. Otherwise its comparison hides exactly the links that the rule
//!   hides, no parameter, sum, or token count that it forms exceeds the reported peak, and
//!   it needs no positions only when nothing is hidden.
//! - Without padding, row `t` therefore sees exactly the keys of its column's position
//!   (`lemma_rows_see_exactly_the_rule`). With padding, valid tokens keep their order, so
//!   causality never shows a later token, and a window hides a key exactly when as many
//!   valid tokens as it is wide lie between the key and the query
//!   (`lemma_padded_rows_see_exactly_the_rule`).
//! - Two masks that cover the same link agree on it, whatever they cover besides
//!   (`lemma_plans_agree_on_shared_links`): a decode step sees what the same row of a full
//!   pass sees. A bounded chunk that reads only its window's keys leaves out no visible key
//!   (`lemma_window_chunk_keeps_every_visible_key`).
//! - The causal planes built without this module hide the same links
//!   (`lemma_causal_planes_agree`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::attention::{
    geometry::bottom_right_excludes,
    plan::{chunk_of, frame_phase, visible_to_rows, window_key_range_contract, window_visible},
    rules::{
        absolute_window_excluded, chunk_excluded, local_excluded, short_keys_rejected,
        window_excluded,
    },
};

use crate::attention::rules::{self, LocalRule, PositionSource};

/// Which keys a query may attend to, measured in token positions.
///
/// Families with per-layer local/global schedules choose one rule per layer
/// and build masks with [`Self::exclusion_mask`] instead of re-implementing
/// window algebra. [`crate::attention::sliding_window_key_range`] gives the
/// matching key slice for bounded chunked execution.
///
/// ```
/// use burn::backend::Flex;
/// use transformers::attention::{AttentionConnectivity, MaskGeometry};
///
/// // A causal two-token window over three tokens (`true` excludes a link).
/// let mask = AttentionConnectivity::SlidingWindow { window: 2 }
///     .exclusion_mask::<Flex>(true, MaskGeometry::new(1, 1, 3, 3), None, None, &Default::default())
///     .expect("valid geometry")
///     .expect("causal windows exclude links");
/// assert_eq!(
///     mask.into_data().to_vec::<bool>().unwrap(),
///     [false, true, true, false, false, true, true, false, false],
/// );
/// ```
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    not(verus_keep_ghost),
    derive(Default, serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum AttentionConnectivity {
    /// Every key is visible, subject only to causality and padding.
    #[cfg_attr(not(verus_keep_ghost), default)]
    Global,
    /// Only the `window` newest positions up to the query are visible.
    ///
    /// Query position `p` sees keys `p - window < j`, matching Hugging Face's
    /// `sliding_window` convention. A window of one sees only the query token.
    SlidingWindow {
        /// Number of positions visible to each query, including itself.
        window: usize,
    },
    /// Positions attend only within their aligned chunk of `chunk` tokens.
    ///
    /// Query position `p` sees keys `[C * floor(p / C), C * floor(p / C) + C)`.
    /// Positions are absolute: chunks align to position zero of the whole
    /// sequence, so a cache that dropped earlier keys must report their count
    /// through [`crate::attention::MaskGeometry::key_start`].
    ChunkedLocal {
        /// Width of each independent attention chunk.
        chunk: usize,
    },
}

#[cfg(verus_keep_ghost)]
verus! {

/// The link from query position `query` to key position `key` is hidden.
///
/// Causality hides every later key. A window hides the keys `window` or more
/// positions back, a chunked rule hides every key of another chunk, and a
/// width of zero hides everything.
pub open spec fn link_excluded(
    rule: AttentionConnectivity,
    causal: bool,
    query: int,
    key: int,
) -> bool {
    ||| causal && key > query
    ||| match rule {
        AttentionConnectivity::Global => false,
        AttentionConnectivity::SlidingWindow { window } => {
            window == 0 || window_excluded(query, key, window as int)
        },
        AttentionConnectivity::ChunkedLocal { chunk } => {
            chunk == 0 || chunk_excluded(query, key, chunk as int)
        },
    }
}

/// The rule has a positive width, so it can show a key.
pub open spec fn usable(rule: AttentionConnectivity) -> bool {
    match rule {
        AttentionConnectivity::Global => true,
        AttentionConnectivity::SlidingWindow { window } => window >= 1,
        AttentionConnectivity::ChunkedLocal { chunk } => chunk >= 1,
    }
}

/// The oldest key position that a usable rule shows to position `query`.
pub open spec fn first_visible(rule: AttentionConnectivity, query: int) -> int {
    match rule {
        AttentionConnectivity::Global => 0,
        AttentionConnectivity::SlidingWindow { window } => {
            if query + 1 >= window {
                query + 1 - window
            } else {
                0
            }
        },
        AttentionConnectivity::ChunkedLocal { chunk } => chunk * chunk_of(query, chunk as int),
    }
}

/// `key` is not past the newest position that a usable rule shows to position `query`.
///
/// Causality ends the interval at the query itself and a chunked rule at the
/// end of the query's chunk; otherwise it has no end.
pub open spec fn up_to_last_visible(
    rule: AttentionConnectivity,
    causal: bool,
    query: int,
    key: int,
) -> bool {
    &&& causal ==> key <= query
    &&& rule matches AttentionConnectivity::ChunkedLocal { chunk } ==> key < first_visible(
        rule,
        query,
    ) + chunk
}

/// A causal rule never shows a later key, whatever else it says.
pub proof fn lemma_causal_rules_hide_later_keys(
    rule: AttentionConnectivity,
    query: int,
    key: int,
)
    requires
        key > query,
    ensures
        link_excluded(rule, true, query, key),
{
}

/// What a usable rule shows is one interval of positions, and it holds the query itself.
///
/// With causality the interval is `[first_visible, query]`: `[0, p]` for a
/// global rule, the `W` newest positions `(p - W, p]` for a window, and
/// `[C * floor(p / C), p]` for a chunked rule.
pub proof fn lemma_visible_keys_are_one_interval(
    rule: AttentionConnectivity,
    causal: bool,
    query: int,
    key: int,
)
    requires
        usable(rule),
        query >= 0,
        key >= 0,
    ensures
        !link_excluded(rule, causal, query, key) <==> first_visible(rule, query) <= key
            && up_to_last_visible(rule, causal, query, key),
        0 <= first_visible(rule, query) <= query,
        !link_excluded(rule, causal, query, query),
{
    if let AttentionConnectivity::ChunkedLocal { chunk } = rule {
        let width = chunk as int;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(query, width);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(key, width);
        vstd::arithmetic::div_mod::lemma_mod_pos_bound(query, width);
        vstd::arithmetic::div_mod::lemma_mod_pos_bound(key, width);
        assert(query / width >= 0) by {
            vstd::arithmetic::div_mod::lemma_div_pos_is_pos(query, width);
        }
        assert(width * (query / width) >= 0) by (nonlinear_arith)
            requires
                width >= 1,
                query / width >= 0,
        ;
        let first = width * (query / width);
        if first <= key && key < first + width {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                key,
                width,
                query / width,
                key - first,
            );
        }
    }
}

/// Number of valid tokens in columns `start..end` of a row.
pub open spec fn valid_between(valid: Seq<bool>, start: int, end: int) -> int
    decreases end - start,
{
    if end <= start {
        0
    } else {
        valid_between(valid, start, end - 1) + if valid[end - 1] { 1int } else { 0int }
    }
}

/// Local position of a column in a padded row: `cumsum(valid) - 1`, or zero at padding.
///
/// For a valid token this is the number of valid tokens before it.
pub open spec fn ordinal(valid: Seq<bool>, column: int) -> int {
    if valid[column] {
        valid_between(valid, 0, column + 1) - 1
    } else {
        0
    }
}

/// Columns `start..end` hold between zero and `end - start` valid tokens, and counts add up.
proof fn lemma_valid_between_splits(valid: Seq<bool>, start: int, middle: int, end: int)
    requires
        start <= middle <= end,
    ensures
        valid_between(valid, start, end) == valid_between(valid, start, middle) + valid_between(
            valid,
            middle,
            end,
        ),
        0 <= valid_between(valid, middle, end) <= end - middle,
        0 <= valid_between(valid, start, middle) <= middle - start,
    decreases end - start,
{
    if end > middle {
        lemma_valid_between_splits(valid, start, middle, end - 1);
    } else if middle > start {
        lemma_valid_between_splits(valid, start, middle - 1, end - 1);
    }
}

/// Every ordinal is a local position of the row.
pub proof fn lemma_ordinals_lie_in_the_span(valid: Seq<bool>, column: int)
    requires
        0 <= column < valid.len(),
    ensures
        0 <= ordinal(valid, column) < valid.len(),
        ordinal(valid, column) <= column,
{
    lemma_valid_between_splits(valid, 0, column, column + 1);
    lemma_valid_between_splits(valid, 0, 0, column);
}

/// Ordinals of valid tokens keep their order and are as far apart as there are tokens between them.
pub proof fn lemma_ordinals_keep_the_order(valid: Seq<bool>, first: int, second: int)
    requires
        0 <= first < second < valid.len(),
        valid[first],
        valid[second],
    ensures
        ordinal(valid, first) < ordinal(valid, second),
        ordinal(valid, second) - ordinal(valid, first) == valid_between(valid, first, second),
{
    lemma_valid_between_splits(valid, 0, first + 1, second + 1);
    lemma_valid_between_splits(valid, first + 1, second, second + 1);
    lemma_valid_between_splits(valid, first, first + 1, second);
    assert(valid_between(valid, first, first + 1) == 1) by {
        reveal_with_fuel(valid_between, 2);
    }
    assert(valid_between(valid, second, second + 1) == 1) by {
        reveal_with_fuel(valid_between, 2);
    }
}

} // verus!

impl AttentionConnectivity {
    /// Scalar oracle: whether `key_position` is excluded for `query_position`.
    ///
    /// This is the exact rule the tensor builder vectorizes. Zero-sized
    /// windows and chunks exclude everything, mirroring [`Self::validate`].
    ///
    /// Verified: the result equals `link_excluded`, the table of the parent
    /// module, for every pair of positions.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(excluded =>
        ensures
            excluded == link_excluded(self, causal, query_position as int, key_position as int),
    ))]
    #[must_use]
    pub const fn excludes(self, causal: bool, query_position: usize, key_position: usize) -> bool {
        if causal && key_position > query_position {
            return true;
        }
        match self {
            Self::Global => false,
            // `key + window <= query`, compared as a gap to avoid overflow (verified).
            Self::SlidingWindow { window } => {
                rules::window_excludes(query_position, key_position, window)
            }
            Self::ChunkedLocal { chunk } => {
                rules::chunk_excludes(query_position, key_position, chunk)
            }
        }
    }
}

/// Why a connectivity rule can show no key at all.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectivityFault {
    /// A sliding window of zero positions.
    ZeroWindow,
    /// A chunk of zero positions.
    ZeroChunk,
}

/// Names the width of a rule that hides every key, or `None` for a usable rule.
///
/// Verified: a rule passes exactly when it is usable, and exactly then every
/// token sees itself, with and without causality.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        fault is None <==> usable(rule),
        fault == Some(ConnectivityFault::ZeroWindow)
            <==> rule == (AttentionConnectivity::SlidingWindow { window: 0 }),
        fault == Some(ConnectivityFault::ZeroChunk)
            <==> rule == (AttentionConnectivity::ChunkedLocal { chunk: 0 }),
        fault is None ==> forall|causal: bool, position: int|
            position >= 0 ==> !#[trigger] link_excluded(rule, causal, position, position),
        fault is Some ==> forall|causal: bool, query: int, key: int|
            #[trigger] link_excluded(rule, causal, query, key),
))]
pub const fn connectivity_fault(rule: AttentionConnectivity) -> Option<ConnectivityFault> {
    match rule {
        AttentionConnectivity::SlidingWindow { window: 0 } => Some(ConnectivityFault::ZeroWindow),
        AttentionConnectivity::ChunkedLocal { chunk: 0 } => Some(ConnectivityFault::ZeroChunk),
        AttentionConnectivity::Global
        | AttentionConnectivity::SlidingWindow { .. }
        | AttentionConnectivity::ChunkedLocal { .. } => None,
    }
}

/// The comparison of local positions that one mask evaluates, with small, exact parameters.
///
/// Windows of at least `K` positions, and chunks whose span holds no boundary,
/// exclude nothing and become [`Self::Unrestricted`]; every remaining parameter
/// is below `K` (see the documentation of the parent module). This is the
/// `i64` form of `rules::LocalRule`, which tensors compare with.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionRule {
    /// No connectivity exclusion.
    Unrestricted,
    /// Exclude `key + window <= query`.
    Window(
        /// Visible positions per query, `1 <= window < K`.
        i64,
    ),
    /// Exclude links whose `floor((position + phase) / width)` differ.
    Chunk {
        /// Frame width, `1 <= width <= K`.
        width: i64,
        /// Frame phase, `0 <= phase < width`.
        phase: i64,
    },
}

/// What one mask compares: the rule, where the positions come from, and their peak.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PositionPlan {
    /// Comparison of local positions.
    pub rule: PositionRule,
    /// Position vectors that the comparison needs.
    pub source: PositionSource,
    /// Largest integer that forming the positions and comparing them needs.
    pub peak: i64,
}

/// Why no position comparison exists for a mask, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionFault {
    /// More queries than keys under a local rule or causal padding.
    ShortKeys,
    /// The comparison would form an integer beyond `i64`.
    Overflow,
}

#[cfg(verus_keep_ghost)]
verus! {

/// What the tensor comparison of `rule` hides for local positions `query` and `key`.
pub open spec fn plane_excluded(rule: PositionRule, causal: bool, query: int, key: int) -> bool {
    ||| causal && key > query
    ||| match rule {
        PositionRule::Unrestricted => false,
        PositionRule::Window(window) => key + window <= query,
        PositionRule::Chunk { width, phase } => {
            (key + phase) / (width as int) != (query + phase) / (width as int)
        },
    }
}

/// The number that the comparison of `rule` adds to a local position.
pub open spec fn added(rule: PositionRule) -> int {
    match rule {
        PositionRule::Unrestricted => 0,
        PositionRule::Window(window) => window as int,
        PositionRule::Chunk { width, phase } => phase as int,
    }
}

/// The number that comparing `rule` over `span` keys after `key_start` dropped ones must add.
///
/// A window wider than the span and a span inside one chunk need no
/// comparison. Otherwise a window adds its width and a chunked rule its phase.
pub open spec fn needed_addend(rule: AttentionConnectivity, key_start: int, span: int) -> int {
    match rule {
        AttentionConnectivity::Global => 0,
        AttentionConnectivity::SlidingWindow { window } => {
            if window < span {
                window as int
            } else {
                0
            }
        },
        AttentionConnectivity::ChunkedLocal { chunk } => {
            if chunk_of(key_start + (span - 1), chunk as int) == chunk_of(key_start, chunk as int) {
                0
            } else {
                frame_phase(chunk as int, key_start, span)
            }
        },
    }
}

/// The parameters of `rule` are as small as [`PositionRule`] says for `span` keys.
///
/// A frame as wide as the span has a positive phase, so the width, too, is at
/// most the largest sum of a position and the addend.
pub open spec fn parameters_fit(rule: PositionRule, span: int) -> bool {
    match rule {
        PositionRule::Unrestricted => true,
        PositionRule::Window(window) => 1 <= window < span,
        PositionRule::Chunk { width, phase } => {
            &&& 0 <= phase < width <= span
            &&& width <= span - 1 + phase
        },
    }
}

/// The largest number that a mask of `key_sequence` keys forms.
///
/// The comparison adds its addend to positions below `K`. Ordinals are
/// `cumsum(valid) - 1`, so they also need the count of a row's tokens, which
/// is `K` in a row without padding.
pub open spec fn largest_formed(
    rule: PositionRule,
    source: PositionSource,
    key_sequence: int,
) -> int {
    let sum = key_sequence - 1 + added(rule);
    if source is Ordinals && sum < key_sequence {
        key_sequence
    } else {
        sum
    }
}

/// Column position of query row `row`, bottom-right aligned with the keys.
///
/// It is negative for the leading rows of a mask with more queries than keys.
pub open spec fn aligned(row: int, query_sequence: int, key_sequence: int) -> int {
    row + key_sequence - query_sequence
}

/// `query` and `key` are local positions that a mask can compare.
///
/// A key is a column or an ordinal, both in `[0, K)`; a query is one of these
/// or the position of an aligned row, which starts at `K - Q`.
pub open spec fn compared(query: int, key: int, query_sequence: int, key_sequence: int) -> bool {
    &&& 0 <= key < key_sequence
    &&& (0 <= query || key_sequence - query_sequence <= query)
    &&& query < key_sequence
}

/// `rule` hides local link `(query, key)` exactly when `connectivity` hides the absolute link.
pub open spec fn shows_the_rule(
    rule: PositionRule,
    connectivity: AttentionConnectivity,
    causal: bool,
    key_start: int,
    query: int,
    key: int,
) -> bool {
    plane_excluded(rule, causal, query, key) == link_excluded(
        connectivity,
        causal,
        key_start + query,
        key_start + key,
    )
}

/// What [`plan_positions`] promises about a plan that it returns.
pub open spec fn plan_is_exact(
    plan: PositionPlan,
    connectivity: AttentionConnectivity,
    causal: bool,
    key_masked: bool,
    query_sequence: int,
    key_sequence: int,
    key_start: int,
) -> bool {
    // Every link that a mask can compare is hidden exactly when the rule hides it.
    &&& forall|query: int, key: int|
        compared(query, key, query_sequence, key_sequence) ==> #[trigger] shows_the_rule(
            plan.rule,
            connectivity,
            causal,
            key_start,
            query,
            key,
        )
    // No position, parameter, sum of a position and the addend, or token count
    // exceeds the peak.
    &&& plan.peak == largest_formed(plan.rule, plan.source, key_sequence)
    &&& added(plan.rule) == needed_addend(connectivity, key_start, key_sequence)
    &&& parameters_fit(plan.rule, key_sequence)
    // Positions are left out only when nothing is hidden, and a rule that is
    // compared without causality hides at least the oldest key from the newest query.
    &&& plan.source == PositionSource::Unneeded ==> !causal && forall|query: int, key: int|
        compared(query, key, query_sequence, key_sequence) ==> !#[trigger] link_excluded(
            connectivity,
            causal,
            key_start + query,
            key_start + key,
        )
    &&& !causal && plan.source != PositionSource::Unneeded ==> link_excluded(
        connectivity,
        causal,
        key_start + (key_sequence - 1),
        key_start,
    )
    // A key mask turns columns into ordinals; the queries are the last `Q` of them.
    &&& plan.source == PositionSource::Columns ==> !key_masked
    &&& plan.source matches PositionSource::Ordinals { query_offset } ==> {
        &&& key_masked
        &&& query_offset == key_sequence - query_sequence
        &&& query_offset >= 0
    }
}

} // verus!

/// Rewrites a usable rule for local positions of `span` keys after `key_start` dropped ones.
///
/// Verified: the comparison hides exactly the links that the rule hides, for
/// every pair of positions in the span, and its parameters are in the ranges
/// that [`PositionRule`] documents.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(rule =>
    requires
        usable(connectivity),
        1 <= span <= i64::MAX,
        key_start + span <= usize::MAX,
    ensures
        connectivity is Global ==> rule is Unrestricted,
        added(rule) == needed_addend(connectivity, key_start as int, span as int),
        parameters_fit(rule, span as int),
        forall|causal: bool, query: int, key: int|
            0 <= query < span && 0 <= key < span ==> #[trigger] shows_the_rule(
                rule,
                connectivity,
                causal,
                key_start as int,
                query,
                key,
            ),
        !(rule is Unrestricted) ==> link_excluded(
            connectivity,
            false,
            key_start + (span - 1),
            key_start as int,
        ),
))]
fn position_rule(
    connectivity: AttentionConnectivity,
    key_start: usize,
    span: usize,
) -> PositionRule {
    let local = match connectivity {
        AttentionConnectivity::Global => LocalRule::Unrestricted,
        AttentionConnectivity::SlidingWindow { window } => rules::reduce_window(window, span),
        AttentionConnectivity::ChunkedLocal { chunk } => {
            rules::reduce_chunk(chunk, key_start, span)
        }
    };
    // Every parameter is at most `span`, so the conversions to `i64` are exact.
    let rule = match local {
        LocalRule::Unrestricted => PositionRule::Unrestricted,
        LocalRule::Window(window) => PositionRule::Window(window as i64),
        LocalRule::Chunk { width, phase } => PositionRule::Chunk {
            width: width as i64,
            phase: phase as i64,
        },
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|causal: bool, query: int, key: int| 0 <= query < span && 0 <= key < span
            implies #[trigger] shows_the_rule(
                rule,
                connectivity,
                causal,
                key_start as int,
                query,
                key,
            ) by {
            assert(plane_excluded(rule, false, query, key) == local_excluded(local, query, key));
        }
        // Without a phase, a frame as wide as the span would have no boundary inside it.
        if let LocalRule::Chunk { width, phase } = local {
            if phase == 0 && width == span {
                vstd::arithmetic::div_mod::lemma_basic_div(span - 1, span as int);
                vstd::arithmetic::div_mod::lemma_basic_div(0, span as int);
                assert(!local_excluded(local, span - 1, 0));
            }
        }
        assert(local_excluded(local, span - 1, 0) ==> shows_the_rule(
            rule,
            connectivity,
            false,
            key_start as int,
            span - 1,
            0,
        ));
    }
    rule
}

/// Chooses the comparison, the positions, and the integer range of one mask.
///
/// The caller has checked the rule ([`connectivity_fault`]) and the extents
/// (`rules::mask_geometry_fault`). Then every rule but an unpadded global one
/// needs at least as many keys as queries, and the comparison must stay inside
/// `i64`; the first failed check is reported in this order.
///
/// Verified: `Err` exactly for these two faults, and otherwise `plan_is_exact`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(plan =>
    requires
        usable(connectivity),
        1 <= query_sequence <= i64::MAX,
        1 <= key_sequence <= i64::MAX,
        key_start + key_sequence <= usize::MAX,
    ensures
        plan == Err::<PositionPlan, PositionFault>(PositionFault::ShortKeys) <==> short_keys_rejected(
            connectivity is Global,
            causal,
            key_masked,
            query_sequence as int,
            key_sequence as int,
        ),
        plan == Err::<PositionPlan, PositionFault>(PositionFault::Overflow) <==> {
            &&& !short_keys_rejected(
                connectivity is Global,
                causal,
                key_masked,
                query_sequence as int,
                key_sequence as int,
            )
            &&& key_sequence - 1 + needed_addend(
                connectivity,
                key_start as int,
                key_sequence as int,
            ) > i64::MAX
        },
        plan matches Ok(plan) ==> plan_is_exact(
            plan,
            connectivity,
            causal,
            key_masked,
            query_sequence as int,
            key_sequence as int,
            key_start as int,
        ),
))]
pub fn plan_positions(
    connectivity: AttentionConnectivity,
    causal: bool,
    key_masked: bool,
    query_sequence: usize,
    key_sequence: usize,
    key_start: usize,
) -> Result<PositionPlan, PositionFault> {
    let global = matches!(connectivity, AttentionConnectivity::Global);
    if rules::rejects_short_keys(global, causal, key_masked, query_sequence, key_sequence) {
        return Err(PositionFault::ShortKeys);
    }
    let rule = position_rule(connectivity, key_start, key_sequence);
    let (unrestricted, addend) = match rule {
        PositionRule::Unrestricted => (true, 0),
        PositionRule::Window(window) => (false, window),
        PositionRule::Chunk { phase, .. } => (false, phase),
    };
    let source = rules::position_source(
        unrestricted,
        causal,
        key_masked,
        query_sequence,
        key_sequence,
    );
    // Ordinals subtract one from a count that reaches `K`, one past the last position.
    let extent = match source {
        PositionSource::Ordinals { .. } if addend == 0 => 1,
        _ => addend,
    };
    // Both addends are below `K`, so the sum is below `2 * K`; the check still
    // guards spans beyond `i64::MAX / 2`.
    let Some(peak) = rules::position_peak(key_sequence as i64, extent) else {
        return Err(PositionFault::Overflow);
    };
    let plan = PositionPlan { rule, source, peak };
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|query: int, key: int| compared(
            query,
            key,
            query_sequence as int,
            key_sequence as int,
        ) implies #[trigger] shows_the_rule(
            plan.rule,
            connectivity,
            causal,
            key_start as int,
            query,
            key,
        ) by {
            // A negative query position needs more queries than keys, which
            // only an unpadded global rule admits.
            if query < 0 {
                assert(connectivity is Global);
            }
        }
        if plan.source == PositionSource::Unneeded {
            assert forall|query: int, key: int| compared(
                query,
                key,
                query_sequence as int,
                key_sequence as int,
            ) implies !#[trigger] link_excluded(
                connectivity,
                causal,
                key_start + query,
                key_start + key,
            ) by {
                assert(shows_the_rule(
                    plan.rule,
                    connectivity,
                    causal,
                    key_start as int,
                    query,
                    key,
                ));
            }
        }
    }
    Ok(plan)
}

#[cfg(verus_keep_ghost)]
verus! {

/// Without padding, row `row` sees exactly the keys that its position may see.
///
/// The row's token sits at column `row + K - Q`. Under causality no key after
/// that column is visible, and a row before the first key sees nothing.
pub proof fn lemma_rows_see_exactly_the_rule(
    plan: PositionPlan,
    connectivity: AttentionConnectivity,
    causal: bool,
    query_sequence: int,
    key_sequence: int,
    key_start: int,
    row: int,
    key: int,
)
    requires
        plan_is_exact(
            plan,
            connectivity,
            causal,
            false,
            query_sequence,
            key_sequence,
            key_start,
        ),
        0 <= row < query_sequence,
        0 <= key < key_sequence,
    ensures
        plane_excluded(plan.rule, causal, aligned(row, query_sequence, key_sequence), key)
            == link_excluded(
            connectivity,
            causal,
            key_start + aligned(row, query_sequence, key_sequence),
            key_start + key,
        ),
        causal && key > aligned(row, query_sequence, key_sequence) ==> plane_excluded(
            plan.rule,
            causal,
            aligned(row, query_sequence, key_sequence),
            key,
        ),
{
    let query = aligned(row, query_sequence, key_sequence);
    assert(compared(query, key, query_sequence, key_sequence));
    assert(shows_the_rule(plan.rule, connectivity, causal, key_start, query, key));
}

/// With padding, valid tokens see exactly what the rule shows at their ordinals.
///
/// `valid` is one row of the key mask, `query` the column of a query and `key`
/// a key column, both valid. Under causality a later column stays hidden, since
/// ordinals keep the order of valid tokens. Padding takes no room in a window:
/// a window hides an earlier key exactly when at least `window` valid tokens lie
/// in columns `key..query`. Invalid keys are hidden from everybody by the
/// padding exclusion, so nothing that a padded query computes reaches a valid
/// token.
pub proof fn lemma_padded_rows_see_exactly_the_rule(
    plan: PositionPlan,
    connectivity: AttentionConnectivity,
    causal: bool,
    query_sequence: int,
    key_start: int,
    valid: Seq<bool>,
    query: int,
    key: int,
)
    requires
        plan_is_exact(
            plan,
            connectivity,
            causal,
            true,
            query_sequence,
            valid.len() as int,
            key_start,
        ),
        0 <= query < valid.len(),
        0 <= key < valid.len(),
        valid[query],
        valid[key],
    ensures
        plane_excluded(plan.rule, causal, ordinal(valid, query), ordinal(valid, key))
            == link_excluded(
            connectivity,
            causal,
            key_start + ordinal(valid, query),
            key_start + ordinal(valid, key),
        ),
        causal && key > query ==> plane_excluded(
            plan.rule,
            causal,
            ordinal(valid, query),
            ordinal(valid, key),
        ),
        connectivity is Global ==> (plane_excluded(
            plan.rule,
            causal,
            ordinal(valid, query),
            ordinal(valid, key),
        ) <==> causal && key > query),
        connectivity matches AttentionConnectivity::SlidingWindow { window } ==> window >= 1 ==> (
        plane_excluded(plan.rule, causal, ordinal(valid, query), ordinal(valid, key)) <==> (causal
            && key > query) || (key < query && valid_between(valid, key, query) >= window)),
{
    lemma_ordinals_lie_in_the_span(valid, query);
    lemma_ordinals_lie_in_the_span(valid, key);
    let span = valid.len() as int;
    assert(compared(ordinal(valid, query), ordinal(valid, key), query_sequence, span));
    assert(shows_the_rule(
        plan.rule,
        connectivity,
        causal,
        key_start,
        ordinal(valid, query),
        ordinal(valid, key),
    ));
    if key < query {
        lemma_ordinals_keep_the_order(valid, key, query);
    } else if query < key {
        lemma_ordinals_keep_the_order(valid, query, key);
    }
}

/// Two masks of one rule agree on every link that both cover.
///
/// The masks may differ in length and in how many tokens were dropped before
/// their first key. A cached decode step therefore sees exactly the keys that
/// the same token's row of a full pass sees, as far as the cache still holds them.
pub proof fn lemma_plans_agree_on_shared_links(
    connectivity: AttentionConnectivity,
    causal: bool,
    first: PositionPlan,
    first_extents: (int, int, int),
    second: PositionPlan,
    second_extents: (int, int, int),
    query: int,
    key: int,
)
    requires
        plan_is_exact(
            first,
            connectivity,
            causal,
            false,
            first_extents.0,
            first_extents.1,
            first_extents.2,
        ),
        plan_is_exact(
            second,
            connectivity,
            causal,
            false,
            second_extents.0,
            second_extents.1,
            second_extents.2,
        ),
        // `query` and `key` are absolute; each mask covers them locally.
        compared(
            query - first_extents.2,
            key - first_extents.2,
            first_extents.0,
            first_extents.1,
        ),
        compared(
            query - second_extents.2,
            key - second_extents.2,
            second_extents.0,
            second_extents.1,
        ),
    ensures
        plane_excluded(first.rule, causal, query - first_extents.2, key - first_extents.2)
            == plane_excluded(second.rule, causal, query - second_extents.2, key - second_extents.2),
{
    assert(shows_the_rule(
        first.rule,
        connectivity,
        causal,
        first_extents.2,
        query - first_extents.2,
        key - first_extents.2,
    ));
    assert(shows_the_rule(
        second.rule,
        connectivity,
        causal,
        second_extents.2,
        query - second_extents.2,
        key - second_extents.2,
    ));
}

/// Some row of `start..end` sees key `key` under a causal window without padding.
pub open spec fn shown_to_chunk(
    window: usize,
    query_sequence: int,
    key_sequence: int,
    start: int,
    end: int,
    key: int,
) -> bool {
    exists|row: int|
        start <= row < end && !#[trigger] link_excluded(
            AttentionConnectivity::SlidingWindow { window },
            true,
            aligned(row, query_sequence, key_sequence),
            key,
        )
}

/// A chunk of rows that reads only its window's key range misses no visible key.
///
/// `range` is what `plan::sliding_window_key_range` returns for rows
/// `start..end` of a causal window over unpadded keys. A key is visible to a
/// row of the chunk only if it lies in the range, and every key of the range is
/// visible to some row, so chunked and complete evaluation read the same links
/// and no shorter range would do.
pub proof fn lemma_window_chunk_keeps_every_visible_key(
    query_sequence: usize,
    key_sequence: usize,
    start: usize,
    end: usize,
    window: usize,
    range: (usize, usize),
)
    requires
        window_key_range_contract(query_sequence, key_sequence, start, end, window, Some(range)),
    ensures
        forall|key: int|
            0 <= key < key_sequence ==> (#[trigger] shown_to_chunk(
                window,
                query_sequence as int,
                key_sequence as int,
                start as int,
                end as int,
                key,
            ) <==> range.0 <= key < range.1),
{
    let rule = AttentionConnectivity::SlidingWindow { window };
    let (queries, keys) = (query_sequence as int, key_sequence as int);
    let offset = keys - queries;
    assert forall|key: int| 0 <= key < keys implies (#[trigger] shown_to_chunk(
        window,
        queries,
        keys,
        start as int,
        end as int,
        key,
    ) <==> range.0 <= key < range.1) by {
        if shown_to_chunk(window, queries, keys, start as int, end as int, key) {
            let row = choose|row: int|
                start <= row < end && !#[trigger] link_excluded(
                    rule,
                    true,
                    aligned(row, queries, keys),
                    key,
                );
            assert(window_visible(row, key, offset, window as int));
        }
        if range.0 <= key < range.1 {
            assert(visible_to_rows(start as int, end as int, key, offset, window as int));
            let row = choose|row: int|
                start <= row < end && #[trigger] window_visible(row, key, offset, window as int);
            assert(!link_excluded(rule, true, aligned(row, queries, keys), key));
        }
    }
}

/// The bottom-right causal plane is the causal global rule.
///
/// `mask::bottom_right_causal_plane` and the backend's own causal flag (used
/// only where it means the same, see `geometry::native_route`) therefore hide
/// the same links as a mask built from [`AttentionConnectivity::Global`].
pub proof fn lemma_causal_planes_agree(
    row: int,
    key: int,
    query_sequence: int,
    key_sequence: int,
    key_start: int,
)
    ensures
        bottom_right_excludes(row, key, query_sequence, key_sequence) == link_excluded(
            AttentionConnectivity::Global,
            true,
            key_start + aligned(row, query_sequence, key_sequence),
            key_start + key,
        ),
{
}

} // verus!

/// Host form of `valid_token_ordinals` for one row, the oracle of its tests.
///
/// Verified: entry `c` is `ordinal(valid, c)`, that is `cumsum(valid)[c] - 1`
/// for a valid token and zero for padding.
#[cfg(any(test, verus_keep_ghost))]
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(ordinals =>
    ensures
        ordinals.len() == valid.len(),
        forall|column: int| 0 <= column < valid.len() ==> #[trigger] ordinals@[column] == ordinal(
            valid@,
            column,
        ),
))]
pub fn token_ordinals(valid: &[bool]) -> Vec<usize> {
    let mut ordinals = Vec::with_capacity(valid.len());
    let mut seen = 0;
    let mut column = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            column <= valid.len(),
            seen <= column,
            seen == valid_between(valid@, 0, column as int),
            ordinals.len() == column,
            forall|earlier: int| 0 <= earlier < column ==> #[trigger] ordinals@[earlier] == ordinal(
                valid@,
                earlier,
            ),
        decreases valid.len() - column,
    ))]
    while column < valid.len() {
        if valid[column] {
            ordinals.push(seen);
            seen += 1;
        } else {
            ordinals.push(0);
        }
        column += 1;
    }
    ordinals
}

#[cfg(test)]
#[path = "links_tests.rs"]
mod tests;
