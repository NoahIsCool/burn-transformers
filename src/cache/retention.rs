//! Verified retention arithmetic for sliding-window and recurrent caches.
//!
//! A sliding ring of width `W` that has received absolute positions
//! `[0, L)` still stores exactly the positions `p` with `p + W >= L`; older
//! positions were overwritten by `p + W`, `p + 2W`, …. Attention at the end of
//! a sequence of length `L` sees the window `[L - min(L, W), L)`.
//!
//! This module answers three questions with pure integer functions:
//!
//! * **Rewind safety.** After a ring has received `[0, from)`, rewinding to
//!   `to <= from` exposes the window `[to - min(to, W), to)`. The rewind is
//!   safe iff every exposed position is still stored, which holds iff
//!   `to == from`, `to == 0` (nothing is exposed), or `from <= W` (nothing was
//!   ever overwritten). Recurrent terminal states are not invertible, so they
//!   can only "rewind" to `to == from` or restart from `to == 0`.
//! * **Working windows.** During speculation, `C` committed tokens live in the
//!   ring and `P` proposal tokens live in separate linear staging. The visible
//!   window of the working sequence `[C + P - min(C + P, W), C + P)` keeps the
//!   newest `min(P, W)` proposals and then the newest committed tokens that
//!   still fit.
//! * **Slot positions.** A batched read may return ring slots in physical
//!   order. Slot `s < W` of a row with length `L` holds the newest position
//!   `p < L` with `p ≡ s (mod W)`, which exists iff `s < L`.
//!
//! # Verified behavior
//!
//! `verus/cache.rs` checks these functions in place. The rewind predicates are
//! proved sound *and* complete against the eviction model above, the working
//! window is proved to partition the visible suffix contiguously, and slot
//! positions are proved to lie in the visible window with the right residue.
//! All arithmetic is proved free of overflow and underflow.
//!
//! The proofs also say what one row's ring *contains*. `ring_holds` states that
//! each stored position `p` of a token history is in slot `p mod W`, and with it:
//!
//! * the copies of a write plan append exactly their inputs to the history, and
//!   a read plan returns its newest `min(L, window)` tokens, oldest first; the
//!   same holds for both halves of a doubled ring and its one contiguous slice;
//! * a safe rewind leaves the shorter history, while an unsafe one would show
//!   a token that was meant to be dropped;
//! * proposals written straight into a full ring would overwrite the oldest
//!   visible token, which is why a transaction stages them outside the ring;
//! * a speculative read joins history and proposals to the newest `W` tokens.
//!
//! `transaction/lifecycle.rs` builds the lifecycle of whole batches on these.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::cache::ring::{
    MirroredRingReadPlan, MirroredRingWriteSegment, RingReadSegment, RingWriteSegment,
    mirrored_plan_correct, mirrored_read_correct, reads_in_order, ring_slot, writes_in_order,
};

#[cfg(verus_keep_ghost)]
verus! {

/// Position `p` is still stored after a ring of width `window` received `[0, written)`.
pub open spec fn ring_stores(p: int, written: int, window: int) -> bool {
    p + window >= written
}

/// First absolute position visible to attention at the end of a length-`length` sequence.
pub open spec fn visible_start(length: int, window: int) -> int {
    if length >= window { length - window } else { 0 }
}

/// Every position visible after rewinding to `to` is still stored in the ring.
pub open spec fn ring_rewind_safe(from: int, to: int, window: int) -> bool {
    forall|p: int| visible_start(to, window) <= p < to ==> #[trigger] ring_stores(p, from, window)
}

} // verus!

#[cfg(verus_keep_ghost)]
verus! {

/// The slots of a ring hold what a row received, as far as a ring of this width can.
///
/// `history` lists the row's tokens (or their keys and values) in order. Every
/// position that no later one overwrote is in slot `p mod W`; these are the
/// newest `min(L, W)` tokens. No read uses the other slots.
pub open spec fn ring_holds<T>(slots: Seq<T>, history: Seq<T>) -> bool {
    &&& slots.len() > 0
    &&& forall|p: int|
        0 <= p < history.len() && ring_stores(p, history.len() as int, slots.len() as int)
            ==> slots[#[trigger] ring_slot(p, 0, slots.len() as int)] == history[p]
}

/// Slots after one contiguous copy of `chunk` entries from `input` to `physical`.
pub open spec fn copied<T>(
    slots: Seq<T>,
    input: int,
    physical: int,
    count: int,
    chunk: Seq<T>,
) -> Seq<T> {
    Seq::new(
        slots.len(),
        |slot: int|
            if physical <= slot < physical + count {
                chunk[input + (slot - physical)]
            } else {
                slots[slot]
            },
    )
}

/// Slots after the copies of a write plan, in the order of its segments.
pub open(crate) spec fn written<T>(
    slots: Seq<T>,
    segments: Seq<RingWriteSegment>,
    chunk: Seq<T>,
) -> Seq<T>
    decreases segments.len(),
{
    if segments.len() == 0 {
        slots
    } else {
        let segment = segments.last();
        copied(
            written(slots, segments.drop_last(), chunk),
            segment.input.start as int,
            segment.physical.start as int,
            segment.physical.end - segment.physical.start,
            chunk,
        )
    }
}

/// Entries that a read plan returns: its slices, joined in the order of its segments.
pub open(crate) spec fn gathered<T>(slots: Seq<T>, segments: Seq<RingReadSegment>) -> Seq<T>
    decreases segments.len(),
{
    if segments.len() == 0 {
        Seq::empty()
    } else {
        let segment = segments.last();
        gathered(slots, segments.drop_last()) + slots.subrange(
            segment.physical.start as int,
            segment.physical.end as int,
        )
    }
}

/// Two positions less than one ring width apart never share a slot.
pub(crate) proof fn lemma_near_positions_differ(first: int, second: int, width: int)
    requires
        0 <= first < second < first + width,
    ensures
        first % width != second % width,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(first, width);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(second, width);
    if first % width == second % width {
        let turns = second / width - first / width;
        assert(second - first == width * turns) by (nonlinear_arith)
            requires
                first == width * (first / width) + first % width,
                second == width * (second / width) + second % width,
                first % width == second % width,
                turns == second / width - first / width,
        ;
        assert(turns <= 0 || width * turns >= width) by (nonlinear_arith)
            requires
                width > 0,
        ;
        assert(turns >= 1 || width * turns <= 0) by (nonlinear_arith)
            requires
                width > 0,
        ;
    }
}

/// A slot that some segment covers receives that segment's input, and any other slot keeps its entry.
proof fn lemma_written_slot<T>(
    slots: Seq<T>,
    segments: Seq<RingWriteSegment>,
    chunk: Seq<T>,
    slot: int,
)
    requires
        segments.len() <= 2,
        segments.len() == 2 ==> segments[1].physical.end <= segments[0].physical.start,
        0 <= slot < slots.len(),
    ensures
        written(slots, segments, chunk).len() == slots.len(),
        forall|i: int|
            0 <= i < segments.len() && (#[trigger] segments[i]).physical.start <= slot
                < segments[i].physical.end ==> written(slots, segments, chunk)[slot]
                == chunk[segments[i].input.start + (slot - segments[i].physical.start)],
        (forall|i: int|
            0 <= i < segments.len() ==> !((#[trigger] segments[i]).physical.start <= slot
                < segments[i].physical.end)) ==> written(slots, segments, chunk)[slot]
            == slots[slot],
{
    reveal_with_fuel(written, 3);
    if segments.len() == 2 {
        assert(segments.drop_last()[0] == segments[0]);
        assert(segments.last() == segments[1]);
    } else if segments.len() == 1 {
        assert(segments.last() == segments[0]);
    }
}

/// Appending `count` entries of `chunk` through a write plan extends the history by exactly them.
///
/// `history` has `start` tokens. This is the step from one ring state to the
/// next for a direct append (`count` is the whole chunk) and for the commit of
/// a staged proposal (`chunk` is the staging buffer and `count` the accepted
/// prefix, so nothing of the rejected suffix enters the ring).
pub(crate) proof fn lemma_append_extends_the_history<T>(
    slots: Seq<T>,
    history: Seq<T>,
    segments: Seq<RingWriteSegment>,
    chunk: Seq<T>,
    count: int,
)
    requires
        ring_holds(slots, history),
        0 <= count <= chunk.len(),
        writes_in_order(segments, history.len() as int, count, slots.len() as int),
    ensures
        written(slots, segments, chunk).len() == slots.len(),
        ring_holds(written(slots, segments, chunk), history + chunk.take(count)),
{
    let width = slots.len() as int;
    let start = history.len() as int;
    let after = written(slots, segments, chunk);
    let extended = history + chunk.take(count);
    lemma_written_slot(slots, segments, chunk, 0);
    assert forall|p: int| 0 <= p < extended.len() && ring_stores(p, extended.len() as int, width)
        implies after[#[trigger] ring_slot(p, 0, width)] == extended[p] by {
        let slot = ring_slot(p, 0, width);
        vstd::arithmetic::div_mod::lemma_mod_pos_bound(p, width);
        lemma_written_slot(slots, segments, chunk, slot);
        if p >= start {
            // A new token: the segment that holds its input index writes its slot.
            let input = p - start;
            assert(ring_slot(start, input, width) == slot);
            let owner = if segments[0].input.start <= input < segments[0].input.end {
                0int
            } else {
                1int
            };
            assert(segments[owner].input.start <= input < segments[owner].input.end);
        } else {
            // An old token that survives: every written slot belongs to a
            // position less than one width later, so none of them is its slot.
            assert(ring_stores(p, start, width));
            assert forall|i: int| 0 <= i < segments.len() implies !((
            #[trigger] segments[i]).physical.start <= slot < segments[i].physical.end) by {
                if segments[i].physical.start <= slot < segments[i].physical.end {
                    let input = segments[i].input.start + (slot - segments[i].physical.start);
                    assert(segments[i].input.start <= input < segments[i].input.end);
                    assert(ring_slot(start, input, width) == slot);
                    lemma_near_positions_differ(p, start + input, width);
                }
            }
        }
    }
}

/// A read plan returns the newest `min(L, window)` tokens, oldest first.
pub(crate) proof fn lemma_read_returns_the_newest_tokens<T>(
    slots: Seq<T>,
    history: Seq<T>,
    segments: Seq<RingReadSegment>,
    window: int,
)
    requires
        ring_holds(slots, history),
        0 < window <= slots.len(),
        reads_in_order(
            segments,
            visible_start(history.len() as int, window),
            history.len() as int,
            slots.len() as int,
        ),
    ensures
        gathered(slots, segments) == history.subrange(
            visible_start(history.len() as int, window),
            history.len() as int,
        ),
{
    let width = slots.len() as int;
    let start = visible_start(history.len() as int, window);
    let end = history.len() as int;
    reveal_with_fuel(gathered, 3);
    assert forall|i: int| 0 <= i < segments.len() implies slots.subrange(
        (#[trigger] segments[i]).physical.start as int,
        segments[i].physical.end as int,
    ) == history.subrange(segments[i].absolute.start as int, segments[i].absolute.end as int) by {
        let segment = segments[i];
        let slice = slots.subrange(segment.physical.start as int, segment.physical.end as int);
        let tokens = history.subrange(segment.absolute.start as int, segment.absolute.end as int);
        assert forall|offset: int| 0 <= offset < slice.len() implies #[trigger] slice[offset]
            == tokens[offset] by {
            let p = segment.absolute.start + offset;
            assert(ring_stores(p, end, width));
            assert(ring_slot(p, 0, width) == segment.physical.start + offset);
        }
        assert(slice =~= tokens);
    }
    if segments.len() == 2 {
        assert(segments.drop_last()[0] == segments[0]);
        assert(segments.last() == segments[1]);
    } else if segments.len() == 1 {
        assert(segments.last() == segments[0]);
    }
    assert(gathered(slots, segments) =~= history.subrange(start, end));
}

/// Both halves of a doubled ring of `2 * width` slots hold the history as rings of their own.
pub open spec fn mirror_holds<T>(slots: Seq<T>, history: Seq<T>, width: int) -> bool {
    &&& width > 0
    &&& slots.len() == 2 * width
    &&& ring_holds(slots.subrange(0, width), history)
    &&& ring_holds(slots.subrange(width, 2 * width), history)
}

/// Slots of a doubled ring after every segment was copied to its primary and its mirrored range.
pub open(crate) spec fn mirror_written<T>(
    slots: Seq<T>,
    segments: Seq<MirroredRingWriteSegment>,
    chunk: Seq<T>,
) -> Seq<T>
    decreases segments.len(),
{
    if segments.len() == 0 {
        slots
    } else {
        let segment = segments.last();
        let count = segment.input.end - segment.input.start;
        let primary = copied(
            mirror_written(slots, segments.drop_last(), chunk),
            segment.input.start as int,
            segment.primary.start as int,
            count,
            chunk,
        );
        copied(primary, segment.input.start as int, segment.mirror.start as int, count, chunk)
    }
}

/// The standard segments that a doubled ring's first half receives.
pub open(crate) spec fn primary_segments(segments: Seq<MirroredRingWriteSegment>) -> Seq<
    RingWriteSegment,
> {
    Seq::new(
        segments.len(),
        |i: int| RingWriteSegment { input: segments[i].input, physical: segments[i].primary },
    )
}

/// Each half of a doubled ring receives exactly the standard writes of its primary ranges.
proof fn lemma_mirrored_writes_reach_both_halves<T>(
    slots: Seq<T>,
    segments: Seq<MirroredRingWriteSegment>,
    chunk: Seq<T>,
    width: int,
)
    requires
        slots.len() == 2 * width,
        forall|i: int| #![auto] 0 <= i < segments.len() ==> {
            &&& segments[i].input.start <= segments[i].input.end
            &&& segments[i].primary.end <= width
            &&& segments[i].primary.end - segments[i].primary.start == segments[i].input.end
                - segments[i].input.start
            &&& segments[i].mirror.start == segments[i].primary.start + width
        },
    ensures
        mirror_written(slots, segments, chunk).len() == 2 * width,
        mirror_written(slots, segments, chunk).subrange(0, width) == written(
            slots.subrange(0, width),
            primary_segments(segments),
            chunk,
        ),
        mirror_written(slots, segments, chunk).subrange(width, 2 * width) == written(
            slots.subrange(width, 2 * width),
            primary_segments(segments),
            chunk,
        ),
    decreases segments.len(),
{
    if segments.len() > 0 {
        let earlier = segments.drop_last();
        assert forall|i: int| #![auto] 0 <= i < earlier.len() implies {
            &&& earlier[i].input.start <= earlier[i].input.end
            &&& earlier[i].primary.end <= width
            &&& earlier[i].primary.end - earlier[i].primary.start == earlier[i].input.end
                - earlier[i].input.start
            &&& earlier[i].mirror.start == earlier[i].primary.start + width
        } by {
            assert(earlier[i] == segments[i]);
        }
        lemma_mirrored_writes_reach_both_halves(slots, earlier, chunk, width);
        assert(primary_segments(segments).drop_last() =~= primary_segments(earlier));
        let after = mirror_written(slots, segments, chunk);
        assert(segments.last() == segments[segments.len() - 1]);
        assert(after.subrange(0, width) =~= written(
            slots.subrange(0, width),
            primary_segments(segments),
            chunk,
        ));
        assert(after.subrange(width, 2 * width) =~= written(
            slots.subrange(width, 2 * width),
            primary_segments(segments),
            chunk,
        ));
    }
}

/// Appending a chunk through a mirrored plan extends the history in both halves.
pub(crate) proof fn lemma_mirrored_append_extends_the_history<T>(
    slots: Seq<T>,
    history: Seq<T>,
    segments: Seq<MirroredRingWriteSegment>,
    chunk: Seq<T>,
    start: usize,
    count: usize,
    width: usize,
)
    requires
        mirror_holds(slots, history, width as int),
        history.len() == start,
        chunk.len() == count,
        mirrored_plan_correct(segments, start, count, width),
    ensures
        mirror_holds(mirror_written(slots, segments, chunk), history + chunk, width as int),
{
    let standard = primary_segments(segments);
    lemma_mirrored_writes_reach_both_halves(slots, segments, chunk, width as int);
    assert(writes_in_order(standard, start as int, count as int, width as int));
    assert(chunk.take(count as int) =~= chunk);
    lemma_append_extends_the_history(
        slots.subrange(0, width as int),
        history,
        standard,
        chunk,
        count as int,
    );
    lemma_append_extends_the_history(
        slots.subrange(width as int, 2 * width),
        history,
        standard,
        chunk,
        count as int,
    );
}

/// The single slice of a mirrored read is the newest `min(L, W)` tokens, oldest first.
pub(crate) proof fn lemma_mirrored_read_returns_the_newest_tokens<T>(
    slots: Seq<T>,
    history: Seq<T>,
    plan: MirroredRingReadPlan,
    length: usize,
    width: usize,
)
    requires
        mirror_holds(slots, history, width as int),
        history.len() == length,
        mirrored_read_correct(plan, length, width),
    ensures
        slots.subrange(plan.physical_view().0, plan.physical_view().1) == history.subrange(
            visible_start(length as int, width as int),
            length as int,
        ),
{
    let first = visible_start(length as int, width as int);
    let physical = plan.physical_view().0;
    let ring = width as int;
    vstd::arithmetic::div_mod::lemma_mod_pos_bound(first, ring);
    let slice = slots.subrange(plan.physical_view().0, plan.physical_view().1);
    let tokens = history.subrange(first, length as int);
    assert forall|offset: int| 0 <= offset < slice.len() implies #[trigger] slice[offset]
        == tokens[offset] by {
        let p = first + offset;
        assert(ring_stores(p, length as int, ring));
        assert(ring_slot(physical, offset, ring) == ring_slot(first, offset, ring));
        assert(ring_slot(first, offset, ring) == ring_slot(p, 0, ring));
        // The slice crosses into the second half at most once.
        if physical + offset < ring {
            vstd::arithmetic::div_mod::lemma_small_mod((physical + offset) as nat, ring as nat);
            assert(slots.subrange(0, ring)[physical + offset] == history[p]);
        } else {
            vstd::arithmetic::div_mod::lemma_small_mod(
                (physical + offset - ring) as nat,
                ring as nat,
            );
            vstd::arithmetic::div_mod::lemma_mod_sub_multiples_vanish(physical + offset, ring);
            assert(slots.subrange(ring, 2 * ring)[physical + offset - ring] == history[p]);
        }
    }
    assert(slice =~= tokens);
}

} // verus!

#[cfg(verus_keep_ghost)]
verus! {

/// `plan` splits the visible window of `committed + staged` working tokens.
///
/// With `visible = min(committed + staged, window)`, the plan keeps the newest
/// `committed_keep` committed tokens and the staged suffix from `staged_skip`,
/// together exactly `visible` positions starting at `retained_start`, and
/// keeps committed tokens only when no proposal was dropped.
pub(crate) open spec fn working_window_correct(
    plan: WorkingWindow,
    committed: int,
    staged: int,
    window: int,
) -> bool {
    let working = committed + staged;
    let visible = if working <= window { working } else { window };
    let staged_keep = staged - plan.staged_skip;
    &&& plan.staged_skip <= staged
    &&& plan.committed_keep <= committed
    &&& plan.committed_keep <= window
    &&& plan.committed_keep + staged_keep == visible
    &&& plan.retained_start == working - visible
    &&& plan.committed_keep > 0 ==> plan.staged_skip == 0
        && plan.retained_start == committed - plan.committed_keep
    &&& plan.committed_keep == 0 ==> plan.retained_start == committed + plan.staged_skip
}

/// A safe rewind leaves the ring exactly as if the dropped tokens had never been written.
///
/// Only the logical length changes, no slot does. Later appends therefore
/// continue from the shorter history.
pub(crate) proof fn lemma_safe_rewind_keeps_the_history<T>(
    slots: Seq<T>,
    history: Seq<T>,
    to: int,
)
    requires
        ring_holds(slots, history),
        0 <= to <= history.len(),
        ring_rewind_safe(history.len() as int, to, slots.len() as int),
    ensures
        ring_holds(slots, history.take(to)),
{
    let width = slots.len() as int;
    assert forall|p: int| 0 <= p < to && ring_stores(p, to, width) implies slots[
    #[trigger] ring_slot(p, 0, width)] == history.take(to)[p] by {
        assert(visible_start(to, width) <= p);
        assert(ring_stores(p, history.len() as int, width));
    }
}

/// An unsafe rewind would show a token that it is meant to drop, so it has to be refused.
///
/// Some position `p` below `to` is visible afterwards, but its slot already
/// holds the token of a `later` position at or past `to`.
pub(crate) proof fn lemma_unsafe_rewind_would_show_a_dropped_token<T>(
    slots: Seq<T>,
    history: Seq<T>,
    to: int,
) -> (found: (int, int))
    requires
        ring_holds(slots, history),
        0 <= to <= history.len(),
        !ring_rewind_safe(history.len() as int, to, slots.len() as int),
    ensures
        visible_start(to, slots.len() as int) <= found.0 < to <= found.1 < history.len(),
        slots[ring_slot(found.0, 0, slots.len() as int)] == history[found.1],
{
    let width = slots.len() as int;
    let length = history.len() as int;
    let shown = choose|p: int|
        visible_start(to, width) <= p < to && !#[trigger] ring_stores(p, length, width);
    // The newest position of the same slot is `turns` ring widths later.
    let gap = length - 1 - shown;
    let turns = gap / width;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(gap, width);
    vstd::arithmetic::div_mod::lemma_mod_pos_bound(gap, width);
    assert(turns >= 1) by (nonlinear_arith)
        requires
            gap == width * turns + gap % width,
            gap % width < width,
            gap >= width,
    ;
    assert(width * turns >= width) by (nonlinear_arith)
        requires
            turns >= 1,
            width >= 1,
    ;
    let later = shown + width * turns;
    vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(turns, shown, width);
    assert(ring_stores(later, length, width));
    assert(ring_slot(later, 0, width) == ring_slot(shown, 0, width));
    (shown, later)
}

/// Proposals written straight into a full ring would destroy a token that a rollback needs.
///
/// `W <= L` tokens fill the ring, so position `L - W` is visible at length
/// `L`. After a direct write of any proposal its slot holds a proposed token,
/// and restoring the length `L` alone cannot bring the old one back. This is
/// why a transaction stages its proposals outside the ring.
pub(crate) proof fn lemma_unstaged_proposals_would_lose_history<T>(
    slots: Seq<T>,
    history: Seq<T>,
    segments: Seq<RingWriteSegment>,
    proposal: Seq<T>,
) -> (written_input: int)
    requires
        ring_holds(slots, history),
        slots.len() <= history.len(),
        proposal.len() >= 1,
        writes_in_order(
            segments,
            history.len() as int,
            proposal.len() as int,
            slots.len() as int,
        ),
    ensures
        visible_start(history.len() as int, slots.len() as int) == history.len() - slots.len(),
        0 <= written_input < proposal.len(),
        written(slots, segments, proposal)[ring_slot(
            history.len() - slots.len(),
            0,
            slots.len() as int,
        )] == proposal[written_input],
{
    let width = slots.len() as int;
    let length = history.len() as int;
    let count = proposal.len() as int;
    let after = written(slots, segments, proposal);
    lemma_append_extends_the_history(slots, history, segments, proposal, count);
    assert(proposal.take(count) =~= proposal);
    // The newest proposed position that shares the slot of position `L - W`.
    let turns = (count - 1) / width;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(count - 1, width);
    vstd::arithmetic::div_mod::lemma_mod_pos_bound(count - 1, width);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(count - 1, width);
    let input = width * turns;
    assert(input >= 0) by (nonlinear_arith)
        requires
            input == width * turns,
            width >= 1,
            turns >= 0,
    ;
    let p = length + input;
    assert(ring_stores(p, length + count, width));
    assert((history + proposal)[p] == proposal[input]);
    assert(p == (length - width) + width * (turns + 1)) by (nonlinear_arith)
        requires
            p == length + input,
            input == width * turns,
    ;
    vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(turns + 1, length - width, width);
    assert(ring_slot(p, 0, width) == ring_slot(length - width, 0, width));
    input
}

/// A speculative read shows the newest tokens of history and proposal together.
///
/// The committed part comes from the ring, which still stores each of its
/// tokens, and the rest from the staging buffer. No proposal was written to
/// the ring, so dropping the buffer is a complete rollback, and the ring still
/// holds `history`.
pub(crate) proof fn lemma_working_read_joins_history_and_proposal<T>(
    slots: Seq<T>,
    history: Seq<T>,
    staged: Seq<T>,
    plan: WorkingWindow,
)
    requires
        ring_holds(slots, history),
        working_window_correct(
            plan,
            history.len() as int,
            staged.len() as int,
            slots.len() as int,
        ),
    ensures
        history.subrange(history.len() - plan.committed_keep, history.len() as int)
            + staged.subrange(plan.staged_skip as int, staged.len() as int) == (history
            + staged).subrange(
            visible_start((history + staged).len() as int, slots.len() as int),
            (history + staged).len() as int,
        ),
        forall|p: int|
            history.len() - plan.committed_keep <= p < history.len() ==> slots[
            #[trigger] ring_slot(p, 0, slots.len() as int)] == history[p],
{
    let width = slots.len() as int;
    let joined = (history + staged).subrange(
        visible_start((history + staged).len() as int, width),
        (history + staged).len() as int,
    );
    assert(history.subrange(history.len() - plan.committed_keep, history.len() as int)
        + staged.subrange(plan.staged_skip as int, staged.len() as int) =~= joined);
    assert forall|p: int| history.len() - plan.committed_keep <= p < history.len() implies slots[
    #[trigger] ring_slot(p, 0, width)] == history[p] by {
        assert(ring_stores(p, history.len() as int, width));
    }
}

} // verus!

/// Returns whether rewinding a sliding ring from `from` to `to` keeps every
/// newly visible position available.
///
/// The caller has already rejected extensions (`to > from`). The result is
/// `to == from || to == 0 || from <= window`; the proof shows this closed form
/// is equivalent to "every position in the new window survived eviction".
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(safe =>
    requires
        window > 0,
        to <= from,
    ensures
        safe == ring_rewind_safe(from as int, to as int, window as int),
))]
pub(crate) fn ring_rewind_is_safe(from: usize, to: usize, window: usize) -> bool {
    let safe = to == from || to == 0 || from <= window;
    #[cfg(verus_keep_ghost)]
    proof! {
        if !safe {
            // The oldest newly visible position was overwritten.
            let oldest = visible_start(to as int, window as int);
            assert(oldest < to);
            assert(!ring_stores(oldest, from as int, window as int));
        }
    }
    safe
}

/// Returns whether a recurrent terminal state can represent length `to` after `from`.
///
/// Only the unchanged state (`to == from`) or the exact initial state
/// (`to == 0`, restored by zeroing) is reconstructible; intermediate states
/// would require inverting the recurrence.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(safe =>
    ensures
        safe == (to == from || to == 0),
))]
pub(crate) fn recurrent_rewind_is_exact(from: usize, to: usize) -> bool {
    to == from || to == 0
}

/// Returns the first row whose ring rewind would expose overwritten history.
///
/// Rows are checked in order so diagnostics name the lowest offending row:
/// the proof shows the result is `None` exactly when every row is safe, and
/// otherwise names an unsafe row before which every row is safe.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(first =>
    requires
        window > 0,
        current.len() == requested.len(),
        forall|i: int| 0 <= i < current.len() ==> #[trigger] requested[i] <= current[i],
    ensures
        first is None <==> forall|i: int| 0 <= i < current.len() ==>
            ring_rewind_safe(#[trigger] current[i] as int, requested[i] as int, window as int),
        first matches Some(row) ==> {
            &&& row < current.len()
            &&& !ring_rewind_safe(current[row as int] as int, requested[row as int] as int,
                window as int)
            &&& forall|i: int| 0 <= i < row ==>
                ring_rewind_safe(#[trigger] current[i] as int, requested[i] as int,
                    window as int)
        },
))]
pub(crate) fn first_unsafe_ring_rewind(
    current: &[usize],
    requested: &[usize],
    window: usize,
) -> Option<usize> {
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            row <= current.len(),
            current.len() == requested.len(),
            window > 0,
            forall|i: int| 0 <= i < current.len() ==> #[trigger] requested[i] <= current[i],
            forall|i: int| 0 <= i < row ==>
                ring_rewind_safe(#[trigger] current[i] as int, requested[i] as int,
                    window as int),
        decreases current.len() - row,
    ))]
    while row < current.len() {
        if !ring_rewind_is_safe(current[row], requested[row], window) {
            return Some(row);
        }
        row += 1;
    }
    None
}

/// Returns the first row whose recurrent state cannot represent its requested length.
///
/// Proved: `None` exactly when every row stays put or restarts from zero;
/// otherwise the lowest row that does neither.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(first =>
    requires
        current.len() == requested.len(),
    ensures
        first is None <==> forall|i: int| 0 <= i < current.len() ==>
            (#[trigger] requested[i] == current[i] || requested[i] == 0),
        first matches Some(row) ==> {
            &&& row < current.len()
            &&& requested[row as int] != current[row as int]
            &&& requested[row as int] != 0
            &&& forall|i: int| 0 <= i < row ==>
                (#[trigger] requested[i] == current[i] || requested[i] == 0)
        },
))]
pub(crate) fn first_inexact_recurrent_rewind(
    current: &[usize],
    requested: &[usize],
) -> Option<usize> {
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            row <= current.len(),
            current.len() == requested.len(),
            forall|i: int| 0 <= i < row ==>
                (#[trigger] requested[i] == current[i] || requested[i] == 0),
        decreases current.len() - row,
    ))]
    while row < current.len() {
        if !recurrent_rewind_is_exact(current[row], requested[row]) {
            return Some(row);
        }
        row += 1;
    }
    None
}

/// Visible suffix of a speculative working sequence over ring storage.
///
/// With committed length `C`, staged proposal length `P`, and window `W`, the
/// visible absolute interval is `[retained_start, C + P)`. It consists of the
/// committed positions `[C - committed_keep, C)` (read from the ring) followed
/// by the proposal offsets `[staged_skip, P)` (read from linear staging).
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkingWindow {
    /// First visible absolute position.
    pub(crate) retained_start: usize,
    /// Newest committed tokens kept, at most `min(C, W)`.
    pub(crate) committed_keep: usize,
    /// Oldest proposal offsets dropped because `P > W`.
    pub(crate) staged_skip: usize,
}

/// Plans the visible committed and staged parts of a ring working sequence.
///
/// `staged_keep = min(P, W)` proposals stay visible, then
/// `committed_keep = min(C, W - staged_keep)` committed tokens fill the rest of
/// the window. The committed part always lies inside the ring's own retained
/// suffix `[C - min(C, W), C)`, so it is readable without reconstruction.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(plan =>
    requires
        window > 0,
        committed + staged <= usize::MAX,
    ensures
        working_window_correct(plan, committed as int, staged as int, window as int),
))]
pub(crate) fn ring_working_window(committed: usize, staged: usize, window: usize) -> WorkingWindow {
    let staged_keep = staged.min(window);
    let committed_keep = committed.min(window - staged_keep);
    WorkingWindow {
        retained_start: committed + staged - committed_keep - staged_keep,
        committed_keep,
        staged_skip: staged - staged_keep,
    }
}

/// Returns the absolute position held by ring slot `slot` of a length-`length` row.
///
/// The slot holds the newest position `p < length` with `p mod window == slot`,
/// namely `p = slot + window * floor((length - 1 - slot) / window)`. A slot that
/// was never written (`slot >= length`) returns `None`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(position =>
    requires
        window > 0,
        slot < window,
    ensures
        position is Some <==> slot < length,
        position matches Some(p) ==> {
            &&& p < length
            &&& p % window == slot
            &&& p + window >= length
        },
))]
pub(crate) fn ring_slot_position(length: usize, slot: usize, window: usize) -> Option<usize> {
    if slot >= length {
        return None;
    }
    let distance = length - 1 - slot;
    let wraps = distance / window;
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(distance as int, window as int);
        assert(window * wraps + distance % window == distance);
        assert(0 <= distance % window < window);
        assert(wraps * window <= distance) by (nonlinear_arith)
            requires
                window * wraps + distance % window == distance,
                0 <= distance % window,
        ;
        vstd::arithmetic::div_mod::lemma_mod_multiples_vanish(wraps as int, slot as int, window as int);
        vstd::arithmetic::div_mod::lemma_small_mod(slot as nat, window as nat);
        assert((window * wraps + slot) % (window as int) == slot);
        assert(wraps * window == window * wraps) by (nonlinear_arith);
    }
    Some(slot + wraps * window)
}

#[cfg(test)]
#[path = "retention_tests.rs"]
mod tests;
