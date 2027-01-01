//! Integer planning of row copies, row clearing, and prefix reuse.
//!
//! Copying a row means giving a destination row the first `n` tokens of a
//! source row. Which bytes that takes is a question about integers only: how
//! many tokens each copy keeps, which of them each storage mode still holds,
//! and which time slot holds each one. This module answers those questions
//! without touching a tensor; the cache groups then copy the planned slots.
//!
//! # What a copy needs
//!
//! Let the source row hold `L` tokens, let the copy keep the first `n <= L`,
//! and let a sliding ring of width `W` hold only its row's newest
//! `min(L, W)` positions (full storage holds all of them, `W = ∞`). A
//! destination of width `W_d` stores the newest `k = min(n, W_d)` positions of
//! the prefix, `[n - k, n)`. The source still holds `[L - min(L, W_s), L)`, so
//! the copy is possible exactly when `k = 0` or
//!
//! ```text
//! n - k >= L - min(L, W_s).
//! ```
//!
//! For equal widths that is the rewind rule of `retention.rs`: everything may
//! be copied while the ring has not wrapped (`L <= W`), and afterwards only
//! the whole row (`n = L`). A recurrent terminal state cannot be rewound at
//! all, so it supports only `n = L` and `n = 0`.
//!
//! # Slots
//!
//! Position `p` lives in slot `p` of full storage and in slot `p mod W` of a
//! ring, with a second copy at `+ W` in a mirrored ring. [`plan_slot_copies`]
//! composes the verified read planner of the source group with the verified
//! write planner of the destination group, so each kept position is read from
//! the slot that holds it and written to the slot (or both slots) where the
//! destination will look for it.
//!
//! # Clean tails
//!
//! A row that already held tokens may have used slots that its new contents
//! do not cover. [`stale_ranges`] lists them so they can be zeroed: afterwards
//! the row's bytes are those of a freshly reset row that received only the
//! copied tokens, and families that skip masking while "every slot beyond a
//! row's length is zero" may keep doing so.
//!
//! # Verified behavior
//!
//! Verus checks this module in place through `verus/cache.rs`. A list of copies
//! is accepted exactly when no entry breaks a rule, and otherwise the first
//! broken rule of the first such entry is reported. A prefix is planned exactly
//! when the source still stores every position that the destination has to show.
//!
//! The proofs also say what the destination row *contains* afterwards
//! (`lemma_copied_row_is_a_fresh_row`): a row that held any other tokens, and
//! zeros elsewhere, holds the first `n` tokens of the source row, and zeros
//! elsewhere. Two rows of which both is true are equal slot by slot, so the
//! copy cannot be told from a fresh row that received only these `n` tokens.

use core::ops::Range;

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::cache::retention::{
    copied, lemma_near_positions_differ, ring_rewind_safe, ring_stores, visible_start,
};
use crate::cache::retention::{recurrent_rewind_is_exact, ring_rewind_is_safe};
#[cfg(verus_keep_ghost)]
use crate::cache::ring::ring_slot;
#[cfg(verus_keep_ghost)]
use crate::cache::tensor::kv::{
    DirectSegment, ReadSegment, direct_segments_correct, read_segments_correct, slot_holds,
    visible_count_spec,
};
use crate::cache::tensor::kv::{
    KvCacheStorage, SegmentViolation, committed_read_segments, direct_write_segments, visible_count,
};

/// One row copy between decode states: which row, to where, and how much of it.
///
/// The destination row afterwards holds the first [`length`](Self::length)
/// tokens of the source row, or the whole row when no length is given, and
/// nothing else. Lengths count *logical* tokens, including those a sliding
/// window has already dropped.
///
/// ```
/// use transformers::cache::RowCopy;
///
/// // A finished prompt joins row 3 of a running batch.
/// let join = RowCopy::whole(0, 3);
/// // Another request reuses only the shared 512-token system prompt.
/// let shared = RowCopy::prefix(0, 5, 512);
/// assert_eq!((join.source(), join.destination(), join.length()), (0, 3, None));
/// assert_eq!(shared.length(), Some(512));
/// ```
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowCopy {
    /// Row of the source state.
    source: usize,
    /// Row of the destination state.
    destination: usize,
    /// Leading tokens to keep, or `None` for all of them.
    length: Option<usize>,
}

#[cfg(verus_keep_ghost)]
verus! {

impl RowCopy {
    /// Row that is read.
    pub closed spec fn source_view(self) -> usize {
        self.source
    }

    /// Row that is replaced.
    pub closed spec fn destination_view(self) -> usize {
        self.destination
    }

    /// Leading tokens to keep; none for the whole row.
    pub closed spec fn length_view(self) -> Option<usize> {
        self.length
    }
}

} // verus!

impl RowCopy {
    /// Copies every token of row `source` to row `destination`.
    #[must_use]
    pub const fn whole(source: usize, destination: usize) -> Self {
        Self {
            source,
            destination,
            length: None,
        }
    }

    /// Copies the first `length` tokens of row `source` to row `destination`.
    ///
    /// A length of zero empties the destination row.
    #[must_use]
    pub const fn prefix(source: usize, destination: usize, length: usize) -> Self {
        Self {
            source,
            destination,
            length: Some(length),
        }
    }

    /// Returns the row read from the source state.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(source => ensures source == self.source_view()))]
    #[must_use]
    pub const fn source(self) -> usize {
        self.source
    }

    /// Returns the row replaced in the destination state.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(destination => ensures destination == self.destination_view()))]
    #[must_use]
    pub const fn destination(self) -> usize {
        self.destination
    }

    /// Returns the number of leading tokens to keep, or `None` for the whole row.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(length => ensures length == self.length_view()))]
    #[must_use]
    pub const fn length(self) -> Option<usize> {
        self.length
    }
}

impl From<(usize, usize)> for RowCopy {
    /// Reads a `(source, destination)` pair as a whole-row copy.
    fn from((source, destination): (usize, usize)) -> Self {
        Self::whole(source, destination)
    }
}

/// Reason a list of row copies is rejected; `copy` is its position in the list.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowCopyViolation {
    /// The source row does not exist.
    SourceOutOfBounds {
        /// Offending entry.
        copy: usize,
    },
    /// The destination row does not exist.
    DestinationOutOfBounds {
        /// Offending entry.
        copy: usize,
    },
    /// An earlier entry already replaces the same destination row.
    DuplicateDestination {
        /// Offending entry.
        copy: usize,
    },
    /// The requested prefix is longer than the source row.
    PrefixExceedsSource {
        /// Offending entry.
        copy: usize,
    },
    /// The copied tokens do not fit the destination's logical capacity.
    ExceedsCapacity {
        /// Offending entry.
        copy: usize,
        /// Tokens the entry would copy.
        tokens: usize,
    },
}

/// One validated row copy with every length it depends on.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedCopy {
    /// Row read from the source state.
    pub(crate) source: usize,
    /// Row replaced in the destination state.
    pub(crate) destination: usize,
    /// Tokens the destination row holds afterwards.
    pub(crate) tokens: usize,
    /// Tokens the source row holds.
    pub(crate) source_length: usize,
    /// Tokens the destination row held before the copy.
    pub(crate) replaced_length: usize,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Tokens that a copy asks for: its prefix, or the whole row.
pub(crate) open spec fn requested_tokens(request: RowCopy, sources: Seq<usize>) -> usize {
    match request.length_view() {
        Some(length) => length,
        None => sources[request.source_view() as int],
    }
}

/// One of the first `end` copies replaces the destination row `row`.
pub(crate) open spec fn replaces_before(copies: Seq<RowCopy>, end: int, row: int) -> bool {
    exists|earlier: int| 0 <= earlier < end
        && (#[trigger] copies[earlier]).destination_view() == row
}

/// The first rule that entry `copy` breaks, in the order of [`RowCopyViolation`].
pub(crate) open spec fn broken_rule(
    copies: Seq<RowCopy>,
    sources: Seq<usize>,
    destinations: Seq<usize>,
    capacity: usize,
    copy: int,
) -> Option<RowCopyViolation> {
    let request = copies[copy];
    let tokens = requested_tokens(request, sources);
    let entry = copy as usize;
    if request.source_view() >= sources.len() {
        Some(RowCopyViolation::SourceOutOfBounds { copy: entry })
    } else if request.destination_view() >= destinations.len() {
        Some(RowCopyViolation::DestinationOutOfBounds { copy: entry })
    } else if replaces_before(copies, copy, request.destination_view() as int) {
        Some(RowCopyViolation::DuplicateDestination { copy: entry })
    } else if tokens > sources[request.source_view() as int] {
        Some(RowCopyViolation::PrefixExceedsSource { copy: entry })
    } else if tokens > capacity {
        Some(RowCopyViolation::ExceedsCapacity { copy: entry, tokens })
    } else {
        None
    }
}

/// `resolved` is the request with its token count and the lengths of both rows.
pub(crate) open spec fn resolves(
    resolved: ResolvedCopy,
    request: RowCopy,
    sources: Seq<usize>,
    destinations: Seq<usize>,
) -> bool {
    &&& resolved.source == request.source_view()
    &&& resolved.destination == request.destination_view()
    &&& resolved.tokens == requested_tokens(request, sources)
    &&& resolved.source_length == sources[request.source_view() as int]
    &&& resolved.replaced_length == destinations[request.destination_view() as int]
}

/// Every copy replaces an existing row, and no two copies the same one.
pub(crate) open spec fn distinct_destinations(copies: Seq<ResolvedCopy>, rows: int) -> bool {
    &&& forall|copy: int| 0 <= copy < copies.len() ==> (#[trigger] copies[copy]).destination < rows
    &&& forall|first: int, second: int| 0 <= first < second < copies.len() ==>
        (#[trigger] copies[first]).destination != (#[trigger] copies[second]).destination
}

/// One of the first `end` resolved copies replaces the destination row `row`.
pub(crate) open spec fn replaced_by(copies: Seq<ResolvedCopy>, end: int, row: int) -> bool {
    exists|copy: int| 0 <= copy < end && (#[trigger] copies[copy]).destination == row
}

} // verus!

/// Validates row copies against both states' lengths and resolves their token counts.
///
/// Entry `i` is accepted when its rows exist, no earlier entry names the same
/// destination, and `n <= L_source` and `n <= capacity` hold for its token
/// count `n` (the requested length, or the whole row). The result lists the
/// entries in order. The first violating entry is reported, and within one
/// entry the rules are checked in the order of [`RowCopyViolation`].
///
/// Proved: the list is accepted exactly when no entry breaks a rule, and then
/// every entry is resolved with the lengths of its own rows. A rejection is the
/// first broken rule of the first entry that breaks one.
///
/// # Errors
///
/// Returns the first violation; see above.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        match result {
            Ok(resolved) => {
                &&& resolved.len() == copies.len()
                &&& forall|copy: int| 0 <= copy < copies.len() ==> #[trigger] broken_rule(copies@,
                    source_lengths@, destination_lengths@, capacity, copy) is None
                &&& forall|copy: int| 0 <= copy < copies.len() ==> resolves(
                    #[trigger] resolved[copy], copies[copy], source_lengths@, destination_lengths@)
                &&& distinct_destinations(resolved@, destination_lengths.len() as int)
                &&& forall|copy: int| 0 <= copy < copies.len() ==>
                    (#[trigger] resolved[copy]).tokens <= resolved[copy].source_length
                        && resolved[copy].tokens <= capacity
            },
            Err(violation) => exists|copy: int| {
                &&& 0 <= copy < copies.len()
                &&& #[trigger] broken_rule(copies@, source_lengths@, destination_lengths@,
                    capacity, copy) == Some(violation)
                &&& forall|earlier: int| 0 <= earlier < copy ==> #[trigger] broken_rule(copies@,
                    source_lengths@, destination_lengths@, capacity, earlier) is None
            },
        },
))]
pub(crate) fn resolve_row_copies(
    copies: &[RowCopy],
    source_lengths: &[usize],
    destination_lengths: &[usize],
    capacity: usize,
) -> Result<Vec<ResolvedCopy>, RowCopyViolation> {
    let mut replaced = vec![false; destination_lengths.len()];
    let mut resolved: Vec<ResolvedCopy> = Vec::with_capacity(copies.len());
    let mut copy = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            copy <= copies.len(),
            replaced.len() == destination_lengths.len(),
            forall|row: int| 0 <= row < replaced.len() ==> #[trigger] replaced[row]
                == replaces_before(copies@, copy as int, row),
            resolved.len() == copy,
            forall|entry: int| 0 <= entry < copy ==> #[trigger] broken_rule(copies@,
                source_lengths@, destination_lengths@, capacity, entry) is None,
            forall|entry: int| 0 <= entry < copy ==> resolves(#[trigger] resolved[entry],
                copies[entry], source_lengths@, destination_lengths@),
        decreases copies.len() - copy,
    ))]
    while copy < copies.len() {
        let request = copies[copy];
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost rule = broken_rule(copies@, source_lengths@, destination_lengths@, capacity,
                copy as int);
        }
        if request.source >= source_lengths.len() {
            return Err(RowCopyViolation::SourceOutOfBounds { copy });
        }
        if request.destination >= destination_lengths.len() {
            return Err(RowCopyViolation::DestinationOutOfBounds { copy });
        }
        if replaced[request.destination] {
            return Err(RowCopyViolation::DuplicateDestination { copy });
        }
        let source_length = source_lengths[request.source];
        let tokens = request.length.unwrap_or(source_length);
        if tokens > source_length {
            return Err(RowCopyViolation::PrefixExceedsSource { copy });
        }
        if tokens > capacity {
            return Err(RowCopyViolation::ExceedsCapacity { copy, tokens });
        }
        replaced[request.destination] = true;
        resolved.push(ResolvedCopy {
            source: request.source,
            destination: request.destination,
            tokens,
            source_length,
            replaced_length: destination_lengths[request.destination],
        });
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(rule is None);
            assert forall|row: int| 0 <= row < replaced.len() implies #[trigger] replaced[row]
                == replaces_before(copies@, copy + 1, row) by {
                if replaces_before(copies@, copy as int, row) {
                    let earlier = choose|earlier: int| 0 <= earlier < copy
                        && (#[trigger] copies[earlier]).destination_view() == row;
                    assert(0 <= earlier < copy + 1 && copies[earlier].destination_view() == row);
                }
                if row == request.destination {
                    assert(copies[copy as int].destination_view() == row);
                }
            }
        }
        copy += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|entry: int| 0 <= entry < copies.len() implies (
            #[trigger] resolved[entry]).destination < destination_lengths.len()
            && resolved[entry].tokens <= resolved[entry].source_length
            && resolved[entry].tokens <= capacity by {
            assert(broken_rule(copies@, source_lengths@, destination_lengths@, capacity, entry)
                is None);
        }
        assert forall|first: int, second: int| 0 <= first < second < resolved.len() implies (
            #[trigger] resolved[first]).destination != (#[trigger] resolved[second]).destination
        by {
            assert(broken_rule(copies@, source_lengths@, destination_lengths@, capacity, second)
                is None);
            assert(!replaces_before(copies@, second, copies[second].destination_view() as int));
            assert(copies[first].destination_view() != copies[second].destination_view());
        }
    }
    Ok(resolved)
}

/// Returns the destination lengths after the copies: `n` for a replaced row, else unchanged.
///
/// The copies must replace existing rows, and no row twice; those that
/// [`resolve_row_copies`] returns do.
///
/// Proved: exactly this.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(lengths =>
    requires
        distinct_destinations(copies@, destination_lengths.len() as int),
    ensures
        lengths.len() == destination_lengths.len(),
        forall|copy: int| 0 <= copy < copies.len() ==>
            lengths[(#[trigger] copies[copy]).destination as int] == copies[copy].tokens,
        forall|row: int| 0 <= row < lengths.len() && !replaced_by(copies@, copies.len() as int, row)
            ==> #[trigger] lengths[row] == destination_lengths[row],
))]
pub(crate) fn lengths_after_copies(
    destination_lengths: &[usize],
    copies: &[ResolvedCopy],
) -> Vec<usize> {
    let mut lengths: Vec<usize> = Vec::with_capacity(destination_lengths.len());
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            row <= destination_lengths.len(),
            lengths@ == destination_lengths@.take(row as int),
        decreases destination_lengths.len() - row,
    ))]
    while row < destination_lengths.len() {
        lengths.push(destination_lengths[row]);
        row += 1;
    }
    let mut copy = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            copy <= copies.len(),
            distinct_destinations(copies@, destination_lengths.len() as int),
            lengths.len() == destination_lengths.len(),
            forall|entry: int| 0 <= entry < copy ==>
                lengths[(#[trigger] copies[entry]).destination as int] == copies[entry].tokens,
            forall|row: int| 0 <= row < lengths.len() && !replaced_by(copies@, copy as int, row)
                ==> #[trigger] lengths[row] == destination_lengths[row],
        decreases copies.len() - copy,
    ))]
    while copy < copies.len() {
        let replaced = copies[copy];
        lengths[replaced.destination] = replaced.tokens;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|row: int| 0 <= row < lengths.len()
                && !replaced_by(copies@, copy + 1, row) implies #[trigger] lengths[row]
                == destination_lengths[row] by {
                assert(copies[copy as int].destination != row);
                if replaced_by(copies@, copy as int, row) {
                    let entry = choose|entry: int| 0 <= entry < copy
                        && (#[trigger] copies[entry]).destination == row;
                    assert(0 <= entry < copy + 1 && copies[entry].destination == row);
                }
            }
        }
        copy += 1;
    }
    lengths
}

/// Where one cache group keeps a row's positions.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowStorage {
    /// Mapping from positions to time slots.
    pub(crate) storage: KvCacheStorage,
    /// Ring width; `None` exactly for full storage.
    pub(crate) window: Option<usize>,
}

/// One contiguous run of time slots to copy.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verifier::allow(autoderive_clone_without_spec))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlotCopy {
    /// Slots read from the source row.
    pub(crate) source: Range<usize>,
    /// Slots written in the destination row; as long as `source`.
    pub(crate) destination: Range<usize>,
    /// The second destination of a mirrored ring, `W` slots later.
    pub(crate) mirror: Option<Range<usize>>,
}

/// Reason a prefix cannot be copied between two groups.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotCopyViolation {
    /// The source ring has overwritten positions that the prefix must show.
    Evicted {
        /// Oldest position the destination has to store.
        needed: usize,
        /// Oldest position the source still stores.
        stored: usize,
    },
    /// A segment planner rejected the storage geometry.
    Segment(
        /// The verified planner's violation.
        SegmentViolation,
    ),
}

#[cfg(verus_keep_ghost)]
verus! {

/// `row` describes a cache group that `committed_time_slots` allocated, or a ring without a width.
///
/// Full storage has no width, and a ring's is positive, for a mirrored ring
/// with a representable `2W`.
pub(crate) open spec fn storage_allocated(row: RowStorage) -> bool {
    &&& row.storage == KvCacheStorage::Full ==> row.window is None
    &&& row.window matches Some(width) ==> width > 0 && 2 * width <= usize::MAX
}

/// A planner can map the positions of `row` to slots: a ring has a width.
pub(crate) open spec fn has_slots(row: RowStorage) -> bool {
    row.storage == KvCacheStorage::Full || row.window is Some
}

/// Oldest position that reads of a row of `length` tokens return, the oldest one that it stores.
pub(crate) open spec fn oldest_read(row: RowStorage, length: usize) -> int {
    length - visible_count_spec(length, row.window)
}

/// First position that run `index` moves, if run 0 begins with position `first`.
pub(crate) open spec fn run_start(copies: Seq<SlotCopy>, first: int, index: int) -> int
    decreases index,
{
    if index <= 0 {
        first
    } else {
        run_start(copies, first, index - 1) + (copies[index - 1].source.end
            - copies[index - 1].source.start)
    }
}

/// Entry `offset` of `run` moves `position` from the slot that holds it to every slot where the
/// destination looks for it.
pub(crate) open spec fn moves_position(
    run: SlotCopy,
    source: RowStorage,
    destination: RowStorage,
    offset: int,
    position: int,
) -> bool {
    &&& slot_holds(source.storage, source.window, run.source.start + offset, position)
    &&& slot_holds(destination.storage, destination.window, run.destination.start + offset,
        position)
    &&& run.mirror matches Some(mirror) ==> slot_holds(destination.storage, destination.window,
        mirror.start + offset, position)
}

/// Run `index` moves consecutive positions, and writes them twice exactly in a mirrored ring.
pub(crate) open spec fn run_correct(
    copies: Seq<SlotCopy>,
    source: RowStorage,
    destination: RowStorage,
    first: int,
    index: int,
) -> bool {
    let run = copies[index];
    let count = run.source.end - run.source.start;
    &&& count > 0
    &&& run.destination.end - run.destination.start == count
    &&& destination.window matches Some(width) ==> run.destination.end <= width
    &&& match run.mirror {
        Some(mirror) => {
            &&& destination.storage == KvCacheStorage::MirroredSlidingRing
            &&& mirror.start == run.destination.start + destination.window->0
            &&& mirror.end == run.destination.end + destination.window->0
        },
        None => destination.storage != KvCacheStorage::MirroredSlidingRing,
    }
    &&& forall|offset: int| 0 <= offset < count ==> #[trigger] moves_position(run, source,
        destination, offset, run_start(copies, first, index) + offset)
}

/// The runs move exactly the positions `[first, end)`, in order and each once.
pub(crate) open spec fn runs_correct(
    copies: Seq<SlotCopy>,
    source: RowStorage,
    destination: RowStorage,
    first: int,
    end: int,
) -> bool {
    &&& run_start(copies, first, copies.len() as int) == end
    &&& forall|index: int| 0 <= index < copies.len() ==> #[trigger] run_correct(copies, source,
        destination, first, index)
}

/// Adding a run leaves the starts of the earlier ones and its own start at their end.
proof fn lemma_run_start_ignores_later_runs(
    copies: Seq<SlotCopy>,
    added: SlotCopy,
    first: int,
    index: int,
)
    requires
        0 <= index <= copies.len(),
    ensures
        run_start(copies.push(added), first, index) == run_start(copies, first, index),
    decreases index,
{
    if index > 0 {
        lemma_run_start_ignores_later_runs(copies, added, first, index - 1);
        assert(copies.push(added)[index - 1] == copies[index - 1]);
    }
}

/// Adding a run that moves the next positions extends the plan by them.
proof fn lemma_added_run_extends_the_plan(
    copies: Seq<SlotCopy>,
    added: SlotCopy,
    source: RowStorage,
    destination: RowStorage,
    first: int,
    end: int,
)
    requires
        runs_correct(copies, source, destination, first, end),
        run_correct(seq![added], source, destination, end, 0),
    ensures
        runs_correct(copies.push(added), source, destination, first,
            end + (added.source.end - added.source.start)),
{
    let extended = copies.push(added);
    let last = copies.len() as int;
    lemma_run_start_ignores_later_runs(copies, added, first, last);
    assert(run_start(extended, first, last + 1) == end + (added.source.end - added.source.start));
    assert forall|index: int| 0 <= index < extended.len() implies #[trigger] run_correct(extended,
        source, destination, first, index) by {
        lemma_run_start_ignores_later_runs(copies, added, first, index);
        if index < last {
            assert(run_correct(copies, source, destination, first, index));
            assert(extended[index] == copies[index]);
            let start = run_start(copies, first, index);
            assert forall|offset: int| 0 <= offset < extended[index].source.end
                - extended[index].source.start implies #[trigger] moves_position(extended[index],
                source, destination, offset, start + offset) by {
                assert(moves_position(copies[index], source, destination, offset, start + offset));
            }
        } else {
            assert(extended[index] == added);
            assert(seq![added][0] == added);
            assert(run_start(seq![added], end, 0) == end);
            assert forall|offset: int| 0 <= offset < added.source.end - added.source.start
                implies #[trigger] moves_position(extended[index], source, destination, offset,
                run_start(extended, first, index) + offset) by {
                assert(moves_position(seq![added][0], source, destination, offset, end + offset));
            }
        }
    }
}

/// A read slice and the write of one part of it compose to a run that moves this part.
proof fn lemma_composed_run_is_correct(
    read: ReadSegment,
    writes: Seq<DirectSegment>,
    part: int,
    run: SlotCopy,
    source: RowStorage,
    destination: RowStorage,
)
    requires
        storage_allocated(destination),
        read.absolute.start < read.absolute.end,
        forall|position: int| read.absolute.start <= position < read.absolute.end ==>
            #[trigger] slot_holds(source.storage, source.window,
                read.physical.start + (position - read.absolute.start), position),
        direct_segments_correct(writes, destination.storage, read.absolute.start,
            (read.absolute.end - read.absolute.start) as usize, 0, destination.window),
        0 <= part < writes.len(),
        run.source.start == read.physical.start + writes[part].input.start,
        run.source.end == read.physical.start + writes[part].input.end,
        run.destination == writes[part].primary,
        run.mirror == writes[part].mirror,
    ensures
        run_correct(seq![run], source, destination,
            read.absolute.start + writes[part].input.start, 0),
{
    let write = writes[part];
    let first = read.absolute.start + write.input.start;
    assert(seq![run][0] == run);
    assert(run_start(seq![run], first, 0) == first);
    assert forall|offset: int| 0 <= offset < run.source.end - run.source.start implies
        #[trigger] moves_position(run, source, destination, offset, first + offset) by {
        let position = first + offset;
        assert(slot_holds(source.storage, source.window, read.physical.start + (position
            - read.absolute.start), position));
        if destination.storage != KvCacheStorage::Full {
            let width = destination.window->0 as int;
            let slot = run.destination.start + offset;
            assert(ring_slot(read.absolute.start as int, write.input.start + offset - 0, width)
                == slot);
            vstd::arithmetic::div_mod::lemma_small_mod(slot as nat, width as nat);
            vstd::arithmetic::div_mod::lemma_mod_add_multiples_vanish(slot, width);
        }
    }
}

} // verus!

/// Plans the slots that give a destination row the first `tokens` tokens of a source row.
///
/// With `L = source_length`, `n = tokens <= L`, and widths `W_s` and `W_d`,
/// the copy covers the positions `[n - min(n, W_d), n)` the destination must
/// store. Every position is read from the source slot that holds it and
/// written to its destination slot, in chronological order; the runs partition
/// the interval, so nothing is copied twice. `n = 0` plans nothing.
///
/// Proved: exactly this, for every pair of storage modes and widths, and that
/// each of the two errors is returned exactly under its condition.
///
/// # Errors
///
/// Returns [`SlotCopyViolation::Evicted`] exactly when the source ring no
/// longer holds the oldest needed position (see the module documentation),
/// and [`SlotCopyViolation::Segment`] for ring storage without a width.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires
        tokens <= source_length,
        storage_allocated(source),
        storage_allocated(destination),
    ensures
        match result {
            Ok(copies) => {
                &&& tokens == 0 || {
                    &&& oldest_read(source, source_length) <= oldest_read(destination, tokens)
                    &&& has_slots(source) && has_slots(destination)
                }
                &&& runs_correct(copies@, source, destination, oldest_read(destination, tokens),
                    tokens as int)
            },
            Err(SlotCopyViolation::Evicted { needed, stored }) => {
                &&& tokens > 0
                &&& needed == oldest_read(destination, tokens)
                &&& stored == oldest_read(source, source_length)
                &&& needed < stored
            },
            Err(SlotCopyViolation::Segment(violation)) => {
                &&& tokens > 0
                &&& oldest_read(source, source_length) <= oldest_read(destination, tokens)
                &&& violation == SegmentViolation::WindowRequired
                &&& !has_slots(source) || !has_slots(destination)
            },
        },
))]
pub(crate) fn plan_slot_copies(
    source: RowStorage,
    source_length: usize,
    destination: RowStorage,
    tokens: usize,
) -> Result<Vec<SlotCopy>, SlotCopyViolation> {
    // The prover checks this as a precondition.
    #[cfg(not(verus_keep_ghost))]
    debug_assert!(tokens <= source_length);
    let mut copies: Vec<SlotCopy> = Vec::new();
    let keep = visible_count(tokens, destination.window);
    if keep == 0 {
        return Ok(copies);
    }
    let needed = tokens - keep;
    let stored = source_length - visible_count(source_length, source.window);
    if needed < stored {
        return Err(SlotCopyViolation::Evicted { needed, stored });
    }
    // `needed >= stored` bounds `keep` by the source window, which is the read
    // planner's precondition.
    let reads = match committed_read_segments(source.storage, tokens, keep, source.window) {
        Ok(reads) => reads,
        Err(violation) => return Err(SlotCopyViolation::Segment(violation)),
    };
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= reads.len(),
            tokens <= source_length,
            storage_allocated(source),
            storage_allocated(destination),
            has_slots(source),
            keep == visible_count_spec(tokens, destination.window),
            0 < keep <= tokens,
            needed == tokens - keep,
            oldest_read(source, source_length) <= needed,
            read_segments_correct(reads@, source.storage, tokens, keep, source.window),
            index > 0 ==> has_slots(destination),
            runs_correct(copies@, source, destination, needed as int,
                if index < reads.len() { reads[index as int].absolute.start as int }
                else { tokens as int }),
        decreases reads.len() - index,
    ))]
    while index < reads.len() {
        let read = &reads[index];
        let count = read.absolute.end - read.absolute.start;
        let writes = match direct_write_segments(
            destination.storage,
            read.absolute.start,
            count,
            0,
            destination.window,
        ) {
            Ok(writes) => writes,
            Err(violation) => return Err(SlotCopyViolation::Segment(violation)),
        };
        let mut part = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                index < reads.len(),
                part <= writes.len(),
                storage_allocated(source),
                storage_allocated(destination),
                has_slots(source),
                has_slots(destination),
                keep == visible_count_spec(tokens, destination.window),
                needed == tokens - keep,
                read_segments_correct(reads@, source.storage, tokens, keep, source.window),
                *read == reads[index as int],
                needed <= read.absolute.start < read.absolute.end <= tokens,
                count == read.absolute.end - read.absolute.start,
                direct_segments_correct(writes@, destination.storage, read.absolute.start, count,
                    0, destination.window),
                runs_correct(copies@, source, destination, needed as int,
                    read.absolute.start + if part < writes.len() {
                        writes[part as int].input.start as int
                    } else {
                        count as int
                    }),
            decreases writes.len() - part,
        ))]
        while part < writes.len() {
            let write = &writes[part];
            let mut run = SlotCopy {
                source: read.physical.start + write.input.start
                    ..read.physical.start + write.input.end,
                destination: write.primary.start..write.primary.end,
                mirror: None,
            };
            if let Some(mirror) = &write.mirror {
                run.mirror = Some(mirror.start..mirror.end);
            }
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_composed_run_is_correct(*read, writes@, part as int, run, source,
                    destination);
                lemma_added_run_extends_the_plan(copies@, run, source, destination,
                    needed as int, read.absolute.start + write.input.start);
            }
            copies.push(run);
            part += 1;
        }
        index += 1;
    }
    Ok(copies)
}

#[cfg(verus_keep_ghost)]
verus! {

/// `slot` is one of the time slots of a row; `full` counts those of full storage.
pub(crate) open spec fn slot_exists(row: RowStorage, full: int, slot: int) -> bool {
    0 <= slot < slot_count(row, full)
}

/// Number of time slots of a row; `full` counts those of full storage.
pub(crate) open spec fn slot_count(row: RowStorage, full: int) -> int {
    match row.storage {
        KvCacheStorage::Full => full,
        KvCacheStorage::SlidingRing => row.window->0 as int,
        KvCacheStorage::MirroredSlidingRing => 2 * row.window->0,
    }
}

/// A row of `length` tokens stores one of them in `slot`.
///
/// [`lemma_used_slots_hold_stored_positions`] shows that the formula says this.
pub(crate) open spec fn slot_used(row: RowStorage, slot: int, length: int) -> bool {
    match row.storage {
        KvCacheStorage::MirroredSlidingRing => slot % (row.window->0 as int) < length,
        _ => slot < length,
    }
}

/// `slot` lies in `range`.
pub(crate) open spec fn in_range(range: Range<usize>, slot: int) -> bool {
    range.start <= slot < range.end
}

/// `slot` lies in one of `ranges`.
pub(crate) open spec fn in_ranges(ranges: Seq<Range<usize>>, slot: int) -> bool {
    exists|index: int| 0 <= index < ranges.len() && in_range(#[trigger] ranges[index], slot)
}

/// A slot is used exactly if it holds a position that the row stores, here the returned one.
proof fn lemma_used_slots_hold_stored_positions(row: RowStorage, full: int, length: usize, slot: int)
    -> (position: int)
    requires
        storage_allocated(row),
        has_slots(row),
        slot_exists(row, full, slot),
    ensures
        slot_used(row, slot, length as int) ==> {
            &&& length - visible_count_spec(length, row.window) <= position < length
            &&& slot_holds(row.storage, row.window, slot, position)
        },
        !slot_used(row, slot, length as int) ==> forall|other: int| 0 <= other < length
            ==> !#[trigger] slot_holds(row.storage, row.window, slot, other),
{
    if row.storage == KvCacheStorage::Full {
        slot
    } else {
        let width = row.window->0 as int;
        let residue = slot % width;
        vstd::arithmetic::div_mod::lemma_mod_pos_bound(slot, width);
        if row.storage == KvCacheStorage::SlidingRing {
            vstd::arithmetic::div_mod::lemma_small_mod(slot as nat, width as nat);
        }
        assert forall|other: int| 0 <= other < length implies #[trigger] (other % width) <= other by {
            vstd::arithmetic::div_mod::lemma_mod_decreases(other as nat, width as nat);
        }
        if residue >= length {
            residue
        } else {
            // The newest position of this residue: step back from the last one.
            let distance = (length - 1 - residue) % width;
            let wraps = (length - 1 - residue) / width;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(length - 1 - residue, width);
            vstd::arithmetic::div_mod::lemma_mod_pos_bound(length - 1 - residue, width);
            let position = length - 1 - distance;
            assert(position == width * wraps + residue);
            vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(wraps, residue, width);
            vstd::arithmetic::div_mod::lemma_small_mod(residue as nat, width as nat);
            assert(wraps >= 0) by (nonlinear_arith)
                requires
                    width * wraps + distance == length - 1 - residue,
                    length - 1 - residue >= 0,
                    0 <= distance < width,
            ;
            assert(position >= 0) by (nonlinear_arith)
                requires
                    position == width * wraps + residue,
                    wraps >= 0,
                    width > 0,
                    residue >= 0,
            ;
            position
        }
    }
}

/// In each half of its slots a row of `length` tokens uses the first `min(length, W)`.
proof fn lemma_used_slots_come_first(row: RowStorage, full: int, slot: int, length: usize)
    requires
        storage_allocated(row),
        has_slots(row),
        slot_exists(row, full, slot),
    ensures
        slot_used(row, slot, length as int) <==> (if row.storage
            == KvCacheStorage::MirroredSlidingRing && slot >= row.window->0 {
            slot - row.window->0
        } else {
            slot
        }) < visible_count_spec(length, row.window),
{
    if row.storage == KvCacheStorage::MirroredSlidingRing {
        let width = row.window->0 as int;
        if slot < width {
            vstd::arithmetic::div_mod::lemma_small_mod(slot as nat, width as nat);
        } else {
            vstd::arithmetic::div_mod::lemma_small_mod((slot - width) as nat, width as nat);
            vstd::arithmetic::div_mod::lemma_mod_add_multiples_vanish(slot - width, width);
        }
    }
}

} // verus!

/// Returns the slots a row of `replaced` tokens used that a row of `tokens` tokens does not.
///
/// A row of `n` tokens uses the slots `[0, min(n, W))` (`[0, n)` under full
/// storage), so the result is `[used(tokens), used(replaced))`, or empty when
/// the new contents cover at least as many slots. In a mirrored ring the same
/// interval is also stale `W` slots later; [`stale_ranges`] adds it.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(stale =>
    ensures
        stale.start == visible_count_spec(tokens, window),
        stale.end == if visible_count_spec(replaced, window) <= stale.start {
            stale.start
        } else {
            visible_count_spec(replaced, window)
        },
))]
fn stale_slots(replaced: usize, tokens: usize, window: Option<usize>) -> Range<usize> {
    let used = visible_count(tokens, window);
    used..visible_count(replaced, window).max(used)
}

/// Returns every slot range that `replaced` tokens used and `tokens` tokens do not.
///
/// The second half of a mirrored ring repeats the first `W` slots later. The
/// result is empty if the new contents cover all old ones.
///
/// Proved: the ranges hold exactly the slots that a row of `replaced` tokens
/// uses and one of `tokens` tokens does not.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(ranges =>
    requires
        storage_allocated(row),
        has_slots(row),
    ensures
        forall|full: int, slot: int| #[trigger] slot_exists(row, full, slot) ==> (
            in_ranges(ranges@, slot) <==> slot_used(row, slot, replaced as int)
                && !slot_used(row, slot, tokens as int)),
))]
pub(crate) fn stale_ranges(row: RowStorage, replaced: usize, tokens: usize) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    let stale = stale_slots(replaced, tokens, row.window);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|full: int, slot: int| #[trigger] slot_exists(row, full, slot) implies (
        slot_used(row, slot, replaced as int) && !slot_used(row, slot, tokens as int)
            <==> in_range(stale, slot) || (row.storage == KvCacheStorage::MirroredSlidingRing
            && in_range(stale, slot - row.window->0))) by {
            lemma_used_slots_come_first(row, full, slot, replaced);
            lemma_used_slots_come_first(row, full, slot, tokens);
        }
    }
    if stale.start == stale.end {
        return ranges;
    }
    let mirror = match (row.storage, row.window) {
        (KvCacheStorage::MirroredSlidingRing, Some(width)) => {
            Some(stale.start + width..stale.end + width)
        }
        _ => None,
    };
    ranges.push(stale);
    if let Some(mirror) = mirror {
        ranges.push(mirror);
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|full: int, slot: int| #[trigger] slot_exists(row, full, slot) implies (
        in_ranges(ranges@, slot) <==> slot_used(row, slot, replaced as int)
            && !slot_used(row, slot, tokens as int)) by {
            if in_range(stale, slot) {
                assert(in_range(ranges@[0], slot));
            } else if row.storage == KvCacheStorage::MirroredSlidingRing
                && in_range(stale, slot - row.window->0) {
                assert(in_range(ranges@[1], slot));
            }
        }
    }
    ranges
}

#[cfg(verus_keep_ghost)]
verus! {

/// Every group still represents the first `prefix` tokens of a row of `length` tokens.
///
/// A ring does if it still stores all positions that the shorter row shows,
/// and a recurrent terminal state if there is nothing to take back or nothing left.
pub(crate) open spec fn keeps_prefix(
    length: int,
    prefix: int,
    window: Option<usize>,
    terminal: bool,
) -> bool {
    &&& window matches Some(width) ==> ring_rewind_safe(length, prefix, width as int)
    &&& terminal ==> prefix == length || prefix == 0
}

/// A prefix that the narrowest ring of a state keeps can be copied from every group of the state.
///
/// `narrowest` is the least ring width, so `row` is a full group or a ring at
/// least this wide. Then no needed position is evicted, and
/// [`plan_slot_copies`] accepts the copy to a group of the same width.
pub(crate) proof fn lemma_kept_prefixes_can_be_copied(
    row: RowStorage,
    length: usize,
    prefix: usize,
    narrowest: Option<usize>,
)
    requires
        prefix <= length,
        narrowest matches Some(width) ==> width > 0,
        row.window matches Some(width) ==> narrowest is Some && narrowest->0 <= width,
        keeps_prefix(length as int, prefix as int, narrowest, false),
    ensures
        prefix == 0 || oldest_read(row, length) <= oldest_read(row, prefix),
{
    if prefix > 0 && row.window is Some {
        let width = narrowest->0 as int;
        let oldest = visible_start(prefix as int, width);
        assert(ring_stores(oldest, length as int, width));
    }
}

} // verus!

/// Returns how many leading tokens of a row can be kept, asking for at most `limit`.
///
/// `window` is the narrowest ring width among the state's groups and
/// `terminal` tells whether it holds a recurrent terminal state. The answer is
/// `n = min(limit, length)` when every group can still represent the prefix of
/// `n` tokens, and zero otherwise: rings that have wrapped and recurrent
/// states represent only the whole row, and there is nothing between.
///
/// Proved: exactly this. `lemma_kept_prefixes_can_be_copied` adds that a copy
/// of the answered length is never refused.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(kept =>
    requires
        window matches Some(width) ==> width > 0,
    ensures
        ({
            let prefix = if limit <= length { limit } else { length };
            kept == if keeps_prefix(length as int, prefix as int, window, terminal) {
                prefix
            } else {
                0
            }
        }),
        keeps_prefix(length as int, kept as int, window, terminal),
))]
pub(crate) fn reusable_prefix_length(
    length: usize,
    limit: usize,
    window: Option<usize>,
    terminal: bool,
) -> usize {
    let prefix = limit.min(length);
    let in_ring = match window {
        Some(width) => ring_rewind_is_safe(length, prefix, width),
        None => true,
    };
    let in_terminal = !terminal || recurrent_rewind_is_exact(length, prefix);
    if in_ring && in_terminal { prefix } else { 0 }
}

// ---------------------------------------------------------------------------
// What a copied row contains
// ---------------------------------------------------------------------------

#[cfg(verus_keep_ghost)]
verus! {

/// Reads of a row find every token of `history` that they return in `slots`.
///
/// These are the newest `min(L, W)` tokens, each in every slot that holds its position.
pub(crate) open spec fn row_holds<T>(slots: Seq<T>, row: RowStorage, history: Seq<T>) -> bool {
    forall|slot: int, position: int|
        0 <= slot < slots.len() && oldest_read(row, history.len() as usize) <= position
            < history.len() && #[trigger] slot_holds(row.storage, row.window, slot, position)
            ==> slots[slot] == history[position]
}

/// Every slot that stores none of a row's `length` tokens is `zero`.
pub(crate) open spec fn row_clean<T>(slots: Seq<T>, row: RowStorage, length: int, zero: T) -> bool {
    forall|slot: int| 0 <= slot < slots.len() && !slot_used(row, slot, length)
        ==> #[trigger] slots[slot] == zero
}

/// The destination's slots after the first `done` runs were copied from the slots `from`.
pub(crate) open spec fn after_runs<T>(
    from: Seq<T>,
    slots: Seq<T>,
    copies: Seq<SlotCopy>,
    done: int,
) -> Seq<T>
    decreases done,
{
    if done <= 0 {
        slots
    } else {
        let run = copies[done - 1];
        let count = run.source.end - run.source.start;
        let primary = copied(
            after_runs(from, slots, copies, done - 1),
            run.source.start as int,
            run.destination.start as int,
            count,
            from,
        );
        match run.mirror {
            Some(mirror) => copied(primary, run.source.start as int, mirror.start as int, count,
                from),
            None => primary,
        }
    }
}

/// Slots after those in `ranges` were zeroed.
pub(crate) open spec fn zeroed<T>(slots: Seq<T>, ranges: Seq<Range<usize>>, zero: T) -> Seq<T> {
    Seq::new(slots.len(), |slot: int| if in_ranges(ranges, slot) { zero } else { slots[slot] })
}

/// A slot that holds a position below `length` is used by a row of `length` tokens.
proof fn lemma_holding_slots_are_used(row: RowStorage, slot: int, position: int, length: int)
    requires
        storage_allocated(row),
        has_slots(row),
        0 <= position < length,
        slot_holds(row.storage, row.window, slot, position),
    ensures
        slot_used(row, slot, length),
{
    if row.storage != KvCacheStorage::Full {
        vstd::arithmetic::div_mod::lemma_mod_decreases(position as nat, row.window->0 as nat);
    }
}

/// No slot holds two positions that a row stores at the same time.
proof fn lemma_stored_positions_have_their_own_slots(
    row: RowStorage,
    slot: int,
    first: int,
    second: int,
)
    requires
        storage_allocated(row),
        has_slots(row),
        0 <= first < second,
        row.window matches Some(width) ==> second < first + width,
        slot_holds(row.storage, row.window, slot, first),
    ensures
        !slot_holds(row.storage, row.window, slot, second),
{
    if row.storage != KvCacheStorage::Full {
        lemma_near_positions_differ(first, second, row.window->0 as int);
    }
}

/// The starts of a correct plan's runs ascend from its first position to its end.
proof fn lemma_run_starts_stay_inside(
    copies: Seq<SlotCopy>,
    source: RowStorage,
    destination: RowStorage,
    first: int,
    end: int,
    index: int,
)
    requires
        runs_correct(copies, source, destination, first, end),
        0 <= index <= copies.len(),
    ensures
        first <= run_start(copies, first, index) <= end,
    decreases copies.len() - index,
{
    if index < copies.len() {
        lemma_run_starts_stay_inside(copies, source, destination, first, end, index + 1);
        assert(run_correct(copies, source, destination, first, index));
    }
    lemma_run_starts_reach(copies, source, destination, first, end, index);
}

/// No run start lies before the first position.
proof fn lemma_run_starts_reach(
    copies: Seq<SlotCopy>,
    source: RowStorage,
    destination: RowStorage,
    first: int,
    end: int,
    index: int,
)
    requires
        runs_correct(copies, source, destination, first, end),
        0 <= index <= copies.len(),
    ensures
        first <= run_start(copies, first, index),
    decreases index,
{
    if index > 0 {
        lemma_run_starts_reach(copies, source, destination, first, end, index - 1);
        assert(run_correct(copies, source, destination, first, index - 1));
    }
}

/// After `done` runs every position they cover can be read, and unused slots are as before.
proof fn lemma_runs_move_their_tokens<T>(
    from: Seq<T>,
    history: Seq<T>,
    source: RowStorage,
    slots: Seq<T>,
    destination: RowStorage,
    copies: Seq<SlotCopy>,
    tokens: usize,
    done: int,
)
    requires
        storage_allocated(source) && has_slots(source),
        storage_allocated(destination) && has_slots(destination),
        from.len() == slot_count(source, from.len() as int),
        slots.len() == slot_count(destination, slots.len() as int),
        history.len() <= usize::MAX,
        source.storage == KvCacheStorage::Full ==> history.len() <= from.len(),
        row_holds(from, source, history),
        tokens <= history.len(),
        oldest_read(source, history.len() as usize) <= oldest_read(destination, tokens),
        runs_correct(copies, source, destination, oldest_read(destination, tokens),
            tokens as int),
        0 <= done <= copies.len(),
    ensures
        after_runs(from, slots, copies, done).len() == slots.len(),
        forall|slot: int, position: int|
            0 <= slot < slots.len() && oldest_read(destination, tokens) <= position
                < run_start(copies, oldest_read(destination, tokens), done)
                && #[trigger] slot_holds(destination.storage, destination.window, slot, position)
                ==> after_runs(from, slots, copies, done)[slot] == history[position],
        forall|slot: int| 0 <= slot < slots.len() && !slot_used(destination, slot, tokens as int)
            ==> #[trigger] after_runs(from, slots, copies, done)[slot] == slots[slot],
    decreases done,
{
    let first = oldest_read(destination, tokens);
    if done > 0 {
        lemma_runs_move_their_tokens(from, history, source, slots, destination, copies, tokens,
            done - 1);
        lemma_run_starts_stay_inside(copies, source, destination, first, tokens as int, done - 1);
        lemma_run_starts_stay_inside(copies, source, destination, first, tokens as int, done);
        assert(run_correct(copies, source, destination, first, done - 1));
        let run = copies[done - 1];
        let start = run_start(copies, first, done - 1);
        let count = run.source.end - run.source.start;
        let before = after_runs(from, slots, copies, done - 1);
        let after = after_runs(from, slots, copies, done);
        let width = destination.window->0 as int;
        assert(run_start(copies, first, done) == start + count);
        // Every slot that this run writes holds one of its positions.
        assert forall|offset: int| 0 <= offset < count implies {
            &&& slot_holds(destination.storage, destination.window, run.destination.start + offset,
                #[trigger] (start + offset))
            &&& run.mirror is Some ==> slot_holds(destination.storage, destination.window,
                run.mirror->0.start + offset, start + offset)
            &&& from[run.source.start + offset] == history[start + offset]
        } by {
            assert(moves_position(run, source, destination, offset, start + offset));
            if source.storage == KvCacheStorage::SlidingRing {
                vstd::arithmetic::div_mod::lemma_mod_pos_bound(start + offset,
                    source.window->0 as int);
            }
        }
        assert forall|slot: int, position: int|
            0 <= slot < slots.len() && first <= position < start + count
                && #[trigger] slot_holds(destination.storage, destination.window, slot, position)
                implies after[slot] == history[position] by {
            if position >= start {
                let offset = position - start;
                let primary = run.destination.start + offset;
                assert(slot_holds(destination.storage, destination.window, primary,
                    start + offset));
                if destination.storage == KvCacheStorage::MirroredSlidingRing {
                    vstd::arithmetic::div_mod::lemma_small_mod(primary as nat, width as nat);
                    if slot < width {
                        vstd::arithmetic::div_mod::lemma_small_mod(slot as nat, width as nat);
                    } else {
                        vstd::arithmetic::div_mod::lemma_small_mod((slot - width) as nat,
                            width as nat);
                        vstd::arithmetic::div_mod::lemma_mod_add_multiples_vanish(slot - width,
                            width);
                    }
                    assert(slot == primary || slot == primary + width);
                } else {
                    assert(slot == primary);
                }
                assert(from[run.source.start + offset] == history[start + offset]);
            } else {
                assert(before[slot] == history[position]);
                if run.destination.start <= slot < run.destination.end {
                    let offset = slot - run.destination.start;
                    lemma_stored_positions_have_their_own_slots(destination, slot, position,
                        start + offset);
                }
                if run.mirror is Some && run.mirror->0.start <= slot < run.mirror->0.end {
                    let offset = slot - run.mirror->0.start;
                    lemma_stored_positions_have_their_own_slots(destination, slot, position,
                        start + offset);
                }
                assert(after[slot] == before[slot]);
            }
        }
        assert forall|slot: int| 0 <= slot < slots.len()
            && !slot_used(destination, slot, tokens as int) implies #[trigger] after[slot]
            == slots[slot] by {
            if run.destination.start <= slot < run.destination.end {
                let offset = slot - run.destination.start;
                lemma_holding_slots_are_used(destination, slot, start + offset, tokens as int);
            }
            if run.mirror is Some && run.mirror->0.start <= slot < run.mirror->0.end {
                let offset = slot - run.mirror->0.start;
                lemma_holding_slots_are_used(destination, slot, start + offset, tokens as int);
            }
            assert(before[slot] == slots[slot]);
        }
    }
}

/// Carrying out a plan, then zeroing the stale slots, leaves a row of the copied tokens alone.
///
/// The source row has received `history`. The destination row held `replaced`
/// tokens, whatever they were, and zeros in its other slots. The preconditions
/// on `copies` and `stale` are what [`plan_slot_copies`] and [`stale_ranges`]
/// guarantee. Afterwards the destination holds the first `tokens` tokens of
/// `history`, with zeros in its other slots.
pub(crate) proof fn lemma_copied_row_is_a_fresh_row<T>(
    from: Seq<T>,
    history: Seq<T>,
    source: RowStorage,
    slots: Seq<T>,
    replaced: usize,
    destination: RowStorage,
    copies: Seq<SlotCopy>,
    stale: Seq<Range<usize>>,
    tokens: usize,
    zero: T,
)
    requires
        storage_allocated(source) && has_slots(source),
        storage_allocated(destination) && has_slots(destination),
        from.len() == slot_count(source, from.len() as int),
        slots.len() == slot_count(destination, slots.len() as int),
        history.len() <= usize::MAX,
        source.storage == KvCacheStorage::Full ==> history.len() <= from.len(),
        row_holds(from, source, history),
        row_clean(slots, destination, replaced as int, zero),
        tokens <= history.len(),
        tokens == 0 || oldest_read(source, history.len() as usize)
            <= oldest_read(destination, tokens),
        runs_correct(copies, source, destination, oldest_read(destination, tokens),
            tokens as int),
        forall|full: int, slot: int| #[trigger] slot_exists(destination, full, slot) ==> (
            in_ranges(stale, slot) <==> slot_used(destination, slot, replaced as int)
                && !slot_used(destination, slot, tokens as int)),
    ensures
        ({
            let after = zeroed(after_runs(from, slots, copies, copies.len() as int), stale, zero);
            &&& after.len() == slots.len()
            &&& row_holds(after, destination, history.take(tokens as int))
            &&& row_clean(after, destination, tokens as int, zero)
        }),
{
    let done = copies.len() as int;
    let moved = after_runs(from, slots, copies, done);
    let after = zeroed(moved, stale, zero);
    let prefix = history.take(tokens as int);
    if tokens == 0 {
        // An empty plan: a run would move a position below zero.
        if done > 0 {
            lemma_run_starts_stay_inside(copies, source, destination, 0, 0, done - 1);
            assert(run_correct(copies, source, destination, 0, done - 1));
        }
        assert(moved == slots);
    } else {
        lemma_runs_move_their_tokens(from, history, source, slots, destination, copies, tokens,
            done);
    }
    assert forall|slot: int, position: int|
        0 <= slot < after.len() && oldest_read(destination, prefix.len() as usize) <= position
            < prefix.len()
            && #[trigger] slot_holds(destination.storage, destination.window, slot, position)
            implies after[slot] == prefix[position] by {
        assert(slot_exists(destination, slots.len() as int, slot));
        lemma_holding_slots_are_used(destination, slot, position, tokens as int);
        assert(moved[slot] == history[position]);
    }
    assert forall|slot: int| 0 <= slot < after.len()
        && !slot_used(destination, slot, tokens as int) implies #[trigger] after[slot] == zero by {
        assert(slot_exists(destination, slots.len() as int, slot));
        assert(moved[slot] == slots[slot]);
        if !slot_used(destination, slot, replaced as int) {
            assert(slots[slot] == zero);
        }
    }
}

/// Two rows of the same tokens with zeros in their other slots are equal slot by slot.
pub(crate) proof fn lemma_rows_of_the_same_tokens_are_equal<T>(
    left: Seq<T>,
    right: Seq<T>,
    row: RowStorage,
    history: Seq<T>,
    zero: T,
)
    requires
        storage_allocated(row) && has_slots(row),
        left.len() == slot_count(row, left.len() as int),
        left.len() == right.len(),
        history.len() <= usize::MAX,
        row_holds(left, row, history) && row_clean(left, row, history.len() as int, zero),
        row_holds(right, row, history) && row_clean(right, row, history.len() as int, zero),
    ensures
        left == right,
{
    assert forall|slot: int| 0 <= slot < left.len() implies left[slot] == right[slot] by {
        assert(slot_exists(row, left.len() as int, slot));
        let position = lemma_used_slots_hold_stored_positions(row, left.len() as int,
            history.len() as usize, slot);
        if slot_used(row, slot, history.len() as int) {
            assert(slot_holds(row.storage, row.window, slot, position));
        }
    }
    assert(left =~= right);
}

} // verus!

#[cfg(test)]
#[path = "row_copy_tests.rs"]
mod tests;
