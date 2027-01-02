//! Integer decisions of continuous batching: chunk sizes, model calls, rows.
//!
//! Nothing here knows tensors, tokens' meaning, or requests; every function
//! maps integers to integers and has one exact, documented answer. The
//! scheduler composes them.
//!
//! # Prompt chunks
//!
//! A long prompt is computed in several steps, so that running requests keep
//! getting tokens in between. A chunk never leaves exactly one prompt token
//! for later ([`prompt_chunk`]): several architectures compute one token with
//! another kernel than a longer chunk, and Nemotron-H's official code even
//! uses another formula there (it limits the Mamba-2 time step only in longer
//! chunks). A prompt cut this way gives the state of an uncut one up to
//! rounding in every family.
//!
//! # Model calls
//!
//! A model call computes a rectangle: `w` neighbouring rows times the longest
//! new token run among them. The cost of a call is modelled as
//!
//! ```text
//! cost = overhead + w * max_r tokens[r]
//! ```
//!
//! in units of one computed token; `overhead` stands for the fixed cost of
//! launching the model's operations. One rectangle over all rows wastes work
//! when one row reads a chunk and the others one token each, and one call per
//! row wastes launches. [`plan_calls`] finds the cheapest split of the rows
//! into calls. A row without new tokens may lie inside a call only when that
//! call computes single tokens, because prompt processing (`prefill`) accepts
//! no empty row.
//!
//! # Rows
//!
//! [`place`] chooses the row of a new request and the row whose state it
//! starts from, and [`cut_point`] where a prompt must pause so that a request
//! with the same beginning can copy its state.
//!
//! A row is chosen for its contents, so running requests end up scattered
//! among rows that only keep old states. That is slow, because a call covers
//! neighbouring rows: it either computes the idle rows in between too, or
//! covers fewer requests. [`gather`] names the exchanges of rows that bring
//! the running ones together.
//!
//! # Verified behavior
//!
//! Verus checks every function of this module in place through
//! `verus/serving.rs`: each returns what its documentation says for all
//! inputs, among them that no split of the rows into calls is cheaper than the
//! planned one, and that carrying out one exchange after the other brings all
//! running rows together in the fewest steps.

use core::ops::Range;

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// ---------------------------------------------------------------------------
// Prompt chunks
// ---------------------------------------------------------------------------

#[cfg(verus_keep_ghost)]
verus! {

/// A step that may compute `limit` tokens may take `count` of a prompt's `remaining` ones.
///
/// It leaves nothing or at least two tokens, and takes at least two, except
/// that a single remaining token is taken alone.
pub(crate) open spec fn chunk_allowed(remaining: int, limit: int, count: int) -> bool {
    &&& 0 <= count <= limit
    &&& count <= remaining
    &&& remaining - count != 1
    &&& count >= 2 || count == remaining
}

} // verus!

/// Returns how many of a prompt's `remaining` tokens to compute now, at most `limit`.
///
/// The result is the largest count that is at most `limit` and leaves either
/// nothing or at least two tokens. It is itself at least two, except that a
/// single remaining token is taken alone. Zero means that `limit` allows no
/// such count; that never happens for `limit >= 3` and `remaining >= 1`.
///
/// Proved: exactly this. So with `limit >= 3` every prompt ends after finitely
/// many chunks, and only a prompt of one token has a chunk of one.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
    ensures
        count == 0 || chunk_allowed(remaining as int, limit as int, count as int),
        forall|other: int| #[trigger] chunk_allowed(remaining as int, limit as int, other)
            ==> other <= count,
        limit >= 3 && remaining >= 1 ==> count >= 1,
))]
pub(crate) const fn prompt_chunk(remaining: usize, limit: usize) -> usize {
    if remaining <= limit {
        return remaining;
    }
    let count = if remaining - limit == 1 {
        limit.saturating_sub(1)
    } else {
        limit
    };
    if count < 2 { 0 } else { count }
}

// ---------------------------------------------------------------------------
// Model calls
// ---------------------------------------------------------------------------

#[cfg(verus_keep_ghost)]
verus! {

/// Row `row` has no new token.
pub(crate) open spec fn row_idle(tokens: Seq<usize>, row: int) -> bool {
    tokens[row] == 0
}

/// Row `row` has at most one new token.
pub(crate) open spec fn row_single(tokens: Seq<usize>, row: int) -> bool {
    tokens[row] <= 1
}

/// One model call may compute the rows `[start, end)`.
///
/// It starts and ends at rows with work, and contains a row without work only
/// if every row has at most one token.
pub(crate) open spec fn call_allowed(tokens: Seq<usize>, start: int, end: int) -> bool {
    &&& 0 <= start < end <= tokens.len()
    &&& !row_idle(tokens, start)
    &&& !row_idle(tokens, end - 1)
    &&& {
        ||| forall|row: int| start <= row < end ==> !#[trigger] row_idle(tokens, row)
        ||| forall|row: int| start <= row < end ==> #[trigger] row_single(tokens, row)
    }
}

/// Most new tokens of one row among the rows `[start, end)`.
pub(crate) open spec fn longest_run(tokens: Seq<usize>, start: int, end: int) -> int
    decreases end - start,
{
    if start >= end {
        0
    } else {
        let later = longest_run(tokens, start + 1, end);
        if tokens[start] > later {
            tokens[start] as int
        } else {
            later
        }
    }
}

/// Cost of the model call over the rows `[start, end)`; see the module documentation.
pub(crate) open spec fn call_cost(tokens: Seq<usize>, overhead: usize, start: int, end: int)
    -> int {
    (end - start) * longest_run(tokens, start, end) + overhead
}

/// `calls` are ascending calls that compute all work of the rows `[0, end)`, each row at most once.
pub(crate) open spec fn split_allowed(tokens: Seq<usize>, calls: Seq<Range<usize>>, end: int)
    -> bool
    decreases calls.len(),
{
    if calls.len() == 0 {
        forall|row: int| 0 <= row < end ==> #[trigger] row_idle(tokens, row)
    } else {
        let last = calls.last();
        &&& call_allowed(tokens, last.start as int, last.end as int)
        &&& last.end <= end
        &&& forall|row: int| last.end <= row < end ==> #[trigger] row_idle(tokens, row)
        &&& split_allowed(tokens, calls.drop_last(), last.start as int)
    }
}

/// Total cost of `calls`.
pub(crate) open spec fn split_cost(tokens: Seq<usize>, overhead: usize, calls: Seq<Range<usize>>)
    -> int
    decreases calls.len(),
{
    if calls.len() == 0 {
        0
    } else {
        let last = calls.last();
        split_cost(tokens, overhead, calls.drop_last()) + call_cost(tokens, overhead,
            last.start as int, last.end as int)
    }
}

/// Going backwards, the first call in which two splits differ is longer in `calls` than in `other`.
pub(crate) open spec fn later_calls_longer(calls: Seq<Range<usize>>, other: Seq<Range<usize>>)
    -> bool
    decreases calls.len(),
{
    if calls.len() == 0 || other.len() == 0 {
        calls.len() == other.len()
    } else {
        ||| calls.last().start < other.last().start
        ||| calls.last() == other.last() && later_calls_longer(calls.drop_last(),
            other.drop_last())
    }
}

/// `value`, or the largest `usize` if that is smaller.
pub(crate) open spec fn saturated(value: int) -> int {
    if value <= usize::MAX {
        value
    } else {
        usize::MAX as int
    }
}

/// The split of the rows `[0, end)` that the table of first rows describes.
///
/// `first[end]` is the first row of the last call, or `end` if row `end - 1`
/// has no work.
pub(crate) open spec fn table_split(first: Seq<usize>, end: int) -> Seq<Range<usize>>
    decreases end,
{
    if end <= 0 {
        Seq::empty()
    } else if first[end] >= end {
        table_split(first, end - 1)
    } else {
        table_split(first, first[end] as int).push(Range { start: first[end], end: end as usize })
    }
}

/// The table entries `end` describe an allowed split of `[0, end)` of least cost.
pub(crate) open spec fn entry_optimal(
    tokens: Seq<usize>,
    overhead: usize,
    cost: Seq<usize>,
    first: Seq<usize>,
    end: int,
) -> bool {
    let calls = table_split(first, end);
    &&& split_allowed(tokens, calls, end)
    &&& cost[end] == saturated(split_cost(tokens, overhead, calls))
    &&& forall|other: Seq<Range<usize>>| #[trigger] split_allowed(tokens, other, end) ==> {
        &&& cost[end] <= split_cost(tokens, overhead, other)
        &&& split_cost(tokens, overhead, other) == cost[end] && cost[end] < usize::MAX
            ==> later_calls_longer(calls, other)
    }
}

/// Saturated cost of the best split whose last call is `[start, end)`.
pub(crate) open spec fn candidate_cost(
    tokens: Seq<usize>,
    overhead: usize,
    cost: Seq<usize>,
    start: int,
    end: int,
) -> int {
    saturated(call_cost(tokens, overhead, start, end) + cost[start])
}

/// No row of a range has more new tokens than the longest run of the range.
proof fn lemma_longest_run_bounds_every_row(tokens: Seq<usize>, start: int, end: int, row: int)
    requires
        0 <= start <= row < end <= tokens.len(),
    ensures
        tokens[row] <= longest_run(tokens, start, end),
    decreases end - start,
{
    if start < row {
        lemma_longest_run_bounds_every_row(tokens, start + 1, end, row);
    }
}

/// Some row of a range has as many new tokens as its longest run, here the returned one.
proof fn lemma_longest_run_is_attained(tokens: Seq<usize>, start: int, end: int) -> (row: int)
    requires
        0 <= start < end <= tokens.len(),
    ensures
        start <= row < end,
        tokens[row] == longest_run(tokens, start, end),
    decreases end - start,
{
    reveal_with_fuel(longest_run, 2);
    if start + 1 < end {
        let later = lemma_longest_run_is_attained(tokens, start + 1, end);
        if tokens[start] > longest_run(tokens, start + 1, end) {
            start
        } else {
            later
        }
    } else {
        start
    }
}

/// What the planner checks for a range that ends with work decides whether it may form a call.
proof fn lemma_checked_ranges_are_allowed(tokens: Seq<usize>, start: int, end: int, idle: bool)
    requires
        0 <= start < end <= tokens.len(),
        !row_idle(tokens, end - 1),
        idle == exists|row: int| start <= row < end && #[trigger] row_idle(tokens, row),
    ensures
        call_allowed(tokens, start, end) <==> !row_idle(tokens, start) && !(idle && longest_run(
            tokens, start, end) > 1),
{
    let longest = longest_run(tokens, start, end);
    let most = lemma_longest_run_is_attained(tokens, start, end);
    if longest <= 1 {
        assert forall|row: int| start <= row < end implies #[trigger] row_single(tokens, row) by {
            lemma_longest_run_bounds_every_row(tokens, start, end, row);
        }
    } else {
        assert(!row_single(tokens, most));
    }
}

/// A range that holds an idle row and a longer run is part of no call, and neither is a wider one.
proof fn lemma_mixed_ranges_end_the_search(tokens: Seq<usize>, start: int, end: int, earlier: int)
    requires
        0 <= earlier <= start < end <= tokens.len(),
        exists|row: int| start <= row < end && #[trigger] row_idle(tokens, row),
        longest_run(tokens, start, end) > 1,
    ensures
        !call_allowed(tokens, earlier, end),
{
    let idle = choose|row: int| start <= row < end && #[trigger] row_idle(tokens, row);
    let most = lemma_longest_run_is_attained(tokens, start, end);
    assert(!row_single(tokens, most));
    assert(row_idle(tokens, idle));
}

/// The split of a prefix depends only on the table entries of that prefix.
proof fn lemma_table_split_reads_earlier_entries(
    first: Seq<usize>,
    changed: Seq<usize>,
    end: int,
)
    requires
        0 <= end < first.len(),
        first.len() == changed.len(),
        forall|entry: int| 0 <= entry <= end ==> #[trigger] first[entry] == changed[entry],
    ensures
        table_split(first, end) == table_split(changed, end),
    decreases end,
{
    if end > 0 {
        assert(first[end] == changed[end]);
        if first[end] >= end {
            lemma_table_split_reads_earlier_entries(first, changed, end - 1);
        } else {
            lemma_table_split_reads_earlier_entries(first, changed, first[end] as int);
        }
    }
}

/// Optimal entries stay optimal when later entries change.
proof fn lemma_entries_stay_optimal(
    tokens: Seq<usize>,
    overhead: usize,
    cost: Seq<usize>,
    first: Seq<usize>,
    changed_cost: Seq<usize>,
    changed_first: Seq<usize>,
    end: int,
)
    requires
        0 <= end < first.len(),
        first.len() == changed_first.len(),
        entry_optimal(tokens, overhead, cost, first, end),
        cost[end] == changed_cost[end],
        forall|entry: int| 0 <= entry <= end ==> #[trigger] first[entry] == changed_first[entry],
    ensures
        entry_optimal(tokens, overhead, changed_cost, changed_first, end),
{
    lemma_table_split_reads_earlier_entries(first, changed_first, end);
}

/// A row without work needs no call, so the best split of the rows before it remains best.
proof fn lemma_idle_row_keeps_the_split(
    tokens: Seq<usize>,
    overhead: usize,
    cost: Seq<usize>,
    first: Seq<usize>,
    end: int,
)
    requires
        0 < end <= tokens.len(),
        end < first.len(),
        row_idle(tokens, end - 1),
        entry_optimal(tokens, overhead, cost, first, end - 1),
        cost[end] == cost[end - 1],
        first[end] == end,
    ensures
        entry_optimal(tokens, overhead, cost, first, end),
{
    let calls = table_split(first, end);
    assert(calls == table_split(first, end - 1));
    assert forall|other: Seq<Range<usize>>| #[trigger] split_allowed(tokens, other, end) implies
        split_allowed(tokens, other, end - 1) by {
        if other.len() > 0 {
            let last = other.last();
            assert(!row_idle(tokens, last.end - 1));
        }
    }
    if calls.len() == 0 {
        assert forall|row: int| 0 <= row < end implies #[trigger] row_idle(tokens, row) by {
            if row < end - 1 {
                assert(row_idle(tokens, row));
            }
        }
    }
}

/// The best last call, on top of the best split before it, is a best split.
proof fn lemma_best_last_call_is_optimal(
    tokens: Seq<usize>,
    overhead: usize,
    cost: Seq<usize>,
    first: Seq<usize>,
    end: int,
)
    requires
        0 < end <= tokens.len() <= usize::MAX,
        end < first.len(),
        !row_idle(tokens, end - 1),
        first[end] < end,
        call_allowed(tokens, first[end] as int, end),
        cost[end] == candidate_cost(tokens, overhead, cost, first[end] as int, end),
        forall|earlier: int| 0 <= earlier < end ==> #[trigger] entry_optimal(tokens, overhead,
            cost, first, earlier),
        forall|start: int| 0 <= start < end && #[trigger] call_allowed(tokens, start, end) ==> {
            &&& cost[end] <= candidate_cost(tokens, overhead, cost, start, end)
            &&& start < first[end] ==> cost[end] < candidate_cost(tokens, overhead, cost, start,
                end)
        },
    ensures
        entry_optimal(tokens, overhead, cost, first, end),
{
    let chosen = first[end] as int;
    let before = table_split(first, chosen);
    let call = Range { start: first[end], end: end as usize };
    let calls = table_split(first, end);
    assert(calls == before.push(call));
    assert(calls.drop_last() =~= before);
    assert(calls.last() == call);
    assert(entry_optimal(tokens, overhead, cost, first, chosen));
    assert forall|other: Seq<Range<usize>>| #[trigger] split_allowed(tokens, other, end) implies {
        &&& cost[end] <= split_cost(tokens, overhead, other)
        &&& split_cost(tokens, overhead, other) == cost[end] && cost[end] < usize::MAX
            ==> later_calls_longer(calls, other)
    } by {
        // The last row has work, so the last call of any split ends with it.
        if other.len() == 0 {
            assert(row_idle(tokens, end - 1));
        }
        let last = other.last();
        if last.end < end {
            assert(row_idle(tokens, end - 1));
        }
        let start = last.start as int;
        let rest = other.drop_last();
        assert(call_allowed(tokens, start, end));
        assert(entry_optimal(tokens, overhead, cost, first, start));
        assert(split_allowed(tokens, rest, start));
        assert(cost[start] <= split_cost(tokens, overhead, rest));
    }
}

} // verus!

/// Splits the rows that have new tokens into model calls of least total cost.
///
/// `tokens[r]` counts the new tokens of row `r`; a row with zero has no work.
/// The calls are disjoint ascending row ranges that together contain every row
/// with work, start and end at such rows, and contain a row without work only
/// if every row in the range has at most one token. Among all such splits the
/// result minimizes `sum over calls of (overhead + rows * longest run)`; for
/// equal costs, later calls are as long as possible.
///
/// Dynamic programme over row prefixes, `O(rows^2)` time.
///
/// Proved: exactly this, against every allowed split of the rows. Costs beyond
/// `usize::MAX` count as `usize::MAX`, so splits that all cost more than that
/// are not told apart.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(calls =>
    requires
        tokens.len() < usize::MAX,
    ensures
        split_allowed(tokens@, calls@, tokens.len() as int),
        forall|other: Seq<Range<usize>>| #[trigger] split_allowed(tokens@, other,
            tokens.len() as int) && split_cost(tokens@, overhead, other) < usize::MAX ==> {
            &&& split_cost(tokens@, overhead, calls@) <= split_cost(tokens@, overhead, other)
            &&& split_cost(tokens@, overhead, calls@) == split_cost(tokens@, overhead, other)
                ==> later_calls_longer(calls@, other)
        },
))]
pub(crate) fn plan_calls(tokens: &[usize], overhead: usize) -> Vec<Range<usize>> {
    let rows = tokens.len();
    // `cost[end]`: least cost of calls that cover the work of rows `0..end`.
    // `first[end]`: first row of the last such call, or `end` if row
    // `end - 1` has no work and therefore needs no call.
    let mut cost = vec![0_usize; rows + 1];
    let mut first = vec![0_usize; rows + 1];
    let mut end = 1;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(table_split(first@, 0) =~= Seq::<Range<usize>>::empty());
        assert(entry_optimal(tokens@, overhead, cost@, first@, 0)) by {
            assert forall|other: Seq<Range<usize>>| #[trigger] split_allowed(tokens@, other, 0)
                implies other.len() == 0 by {}
        }
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            rows == tokens.len(),
            rows < usize::MAX,
            1 <= end <= rows + 1,
            cost.len() == rows + 1,
            first.len() == rows + 1,
            forall|entry: int| 0 <= entry < end ==> #[trigger] entry_optimal(tokens@, overhead,
                cost@, first@, entry),
        decreases rows + 1 - end,
    ))]
    while end <= rows {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost old_cost = cost@;
            let ghost old_first = first@;
        }
        if tokens[end - 1] == 0 {
            cost[end] = cost[end - 1];
            first[end] = end;
            #[cfg(verus_keep_ghost)]
            proof! {
                assert forall|entry: int| 0 <= entry < end implies #[trigger] entry_optimal(
                    tokens@, overhead, cost@, first@, entry) by {
                    assert(entry_optimal(tokens@, overhead, old_cost, old_first, entry));
                    lemma_entries_stay_optimal(tokens@, overhead, old_cost, old_first, cost@,
                        first@, entry);
                }
                lemma_idle_row_keeps_the_split(tokens@, overhead, cost@, first@, end as int);
            }
        } else {
            let mut least = usize::MAX;
            let mut chosen = end;
            let mut longest = 0;
            let mut idle = false;
            let mut start = end;
            // An idle row and a longer run never share a call. Every earlier
            // start has both too, so the search ends there.
            #[cfg_attr(verus_keep_ghost, verus_spec(
                invariant
                    rows == tokens.len(),
                    1 <= end <= rows,
                    start <= end,
                    cost.len() == rows + 1,
                    !row_idle(tokens@, end - 1),
                    longest == longest_run(tokens@, start as int, end as int),
                    idle == exists|row: int| start <= row < end
                        && #[trigger] row_idle(tokens@, row),
                    chosen == end ==> start == end && least == usize::MAX,
                    chosen != end ==> {
                        &&& start <= chosen < end
                        &&& call_allowed(tokens@, chosen as int, end as int)
                        &&& least == candidate_cost(tokens@, overhead, cost@, chosen as int,
                            end as int)
                    },
                    forall|other: int| start <= other < end && #[trigger] call_allowed(tokens@,
                        other, end as int) ==> {
                        &&& least <= candidate_cost(tokens@, overhead, cost@, other, end as int)
                        &&& other < chosen ==> least < candidate_cost(tokens@, overhead, cost@,
                            other, end as int)
                    },
                decreases start,
            ))]
            while start > 0 && !(idle && longest > 1) {
                #[cfg(verus_keep_ghost)]
                proof_decl! {
                    let ghost was_idle = idle;
                }
                start -= 1;
                longest = longest.max(tokens[start]);
                idle = idle || tokens[start] == 0;
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert(idle == exists|row: int| start <= row < end
                        && #[trigger] row_idle(tokens@, row)) by {
                        if was_idle {
                            let row = choose|row: int| start + 1 <= row < end
                                && #[trigger] row_idle(tokens@, row);
                            assert(start <= row < end && row_idle(tokens@, row));
                        } else if idle {
                            assert(row_idle(tokens@, start as int));
                        }
                    }
                    lemma_checked_ranges_are_allowed(tokens@, start as int, end as int, idle);
                }
                if tokens[start] > 0 && !(idle && longest > 1) {
                    let candidate = (end - start)
                        .saturating_mul(longest)
                        .saturating_add(overhead)
                        .saturating_add(cost[start]);
                    if candidate <= least {
                        least = candidate;
                        chosen = start;
                    }
                }
            }
            cost[end] = least;
            first[end] = chosen;
            #[cfg(verus_keep_ghost)]
            proof! {
                assert forall|entry: int| 0 <= entry < end implies #[trigger] entry_optimal(
                    tokens@, overhead, cost@, first@, entry) by {
                    assert(entry_optimal(tokens@, overhead, old_cost, old_first, entry));
                    lemma_entries_stay_optimal(tokens@, overhead, old_cost, old_first, cost@,
                        first@, entry);
                }
                assert forall|other: int| 0 <= other < end
                    && #[trigger] call_allowed(tokens@, other, end as int) implies {
                    &&& cost[end as int] <= candidate_cost(tokens@, overhead, cost@, other,
                        end as int)
                    &&& other < first[end as int] ==> cost[end as int] < candidate_cost(tokens@,
                        overhead, cost@, other, end as int)
                } by {
                    if other < start {
                        lemma_mixed_ranges_end_the_search(tokens@, start as int, end as int,
                            other);
                    }
                    assert(cost[other] == old_cost[other]);
                }
                lemma_best_last_call_is_optimal(tokens@, overhead, cost@, first@, end as int);
            }
        }
        end += 1;
    }
    let mut calls: Vec<Range<usize>> = Vec::new();
    let mut end = rows;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            rows == tokens.len(),
            end <= rows,
            first.len() == rows + 1,
            entry_optimal(tokens@, overhead, cost@, first@, rows as int),
            table_split(first@, rows as int) == table_split(first@, end as int) + calls@,
        decreases end,
    ))]
    while end > 0 {
        if first[end] >= end {
            end -= 1;
        } else {
            calls.insert(0, first[end]..end);
            end = first[end];
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(table_split(first@, 0) + calls@ =~= calls@);
        assert(entry_optimal(tokens@, overhead, cost@, first@, rows as int));
    }
    calls
}

// ---------------------------------------------------------------------------
// The row of a new request
// ---------------------------------------------------------------------------

/// Returns the length of the longest common prefix of two token lists.
///
/// Proved: the lists agree up to there, and one of them ends or they differ next.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(length =>
    ensures
        length <= left.len() && length <= right.len(),
        left@.take(length as int) == right@.take(length as int),
        length < left.len() && length < right.len() ==> left[length as int]
            != right[length as int],
))]
pub(crate) fn common_prefix(left: &[u32], right: &[u32]) -> usize {
    let mut length = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            length <= left.len() && length <= right.len(),
            left@.take(length as int) =~= right@.take(length as int),
        decreases left.len() - length,
    ))]
    while length < left.len() && length < right.len() && left[length] == right[length] {
        length += 1;
    }
    length
}

/// What one row offers to a request that needs a place.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowOffer {
    /// Whether the row serves no request and may be taken.
    pub(crate) free: bool,
    /// Tokens whose state the row holds.
    pub(crate) held: usize,
    /// Leading tokens of the request's prompt that can be taken from the row.
    pub(crate) usable: usize,
    /// Whether prompts are known to continue the row's contents in several ways.
    pub(crate) branching: bool,
    /// Time of the row's last use; smaller is longer ago.
    pub(crate) last_used: u64,
}

/// Where a request goes and what it starts from.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Placement {
    /// Row the request takes.
    pub(crate) row: usize,
    /// Row whose first `tokens` tokens it starts from; equal to `row` when it
    /// keeps the beginning of what that row holds.
    pub(crate) source: usize,
    /// Reused tokens; zero starts from an empty row.
    pub(crate) tokens: usize,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The contents of `offer` are less worth keeping than those of `other`.
///
/// Empty rows are worth least, then those without a mark as `branching`, and
/// of two rows alike in both the one used longer ago.
pub(crate) open spec fn worth_less(offer: RowOffer, other: RowOffer) -> bool {
    if (offer.held > 0) != (other.held > 0) {
        offer.held == 0
    } else if offer.branching != other.branching {
        other.branching
    } else {
        offer.last_used < other.last_used
    }
}

/// Row `row` may be given away: it is free and not the exception.
pub(crate) open spec fn may_take(offers: Seq<RowOffer>, except: Option<usize>, row: int) -> bool {
    &&& 0 <= row < offers.len()
    &&& offers[row].free
    &&& except != Some(row as usize)
}

/// `least` is the row to give away first, or `None` if none may be given away.
///
/// Of two rows that are worth the same, the lower one goes first.
pub(crate) open spec fn is_least_valuable(
    offers: Seq<RowOffer>,
    except: Option<usize>,
    least: Option<usize>,
) -> bool {
    match least {
        None => forall|row: int| 0 <= row < offers.len() ==> !#[trigger] may_take(offers, except,
            row),
        Some(least) => {
            &&& may_take(offers, except, least as int)
            &&& forall|row: int| #[trigger] may_take(offers, except, row) && row != least ==> {
                ||| worth_less(offers[least as int], offers[row])
                ||| !worth_less(offers[row], offers[least as int]) && least < row
            }
        },
    }
}

/// A request can continue the tokens of this row without a copy.
///
/// The row is free, holds nothing but the reused tokens, and no other prompt
/// is expected to continue them in another way.
pub(crate) open spec fn continues_in_place(offer: RowOffer) -> bool {
    &&& offer.free
    &&& !offer.branching
    &&& offer.held == offer.usable
}

/// The row offers at least `minimum` tokens, and at least one.
pub(crate) open spec fn offers_enough(offer: RowOffer, minimum: usize) -> bool {
    offer.usable >= minimum && offer.usable >= 1
}

/// Starting from `offer` is better than starting from `other`, wherever the rows are.
pub(crate) open spec fn better_source(offer: RowOffer, other: RowOffer) -> bool {
    ||| offer.usable > other.usable
    ||| offer.usable == other.usable && continues_in_place(offer) && !continues_in_place(other)
}

/// `source` is the best row to start from, or `None` if no row offers enough tokens.
///
/// Of two equally good rows, it is the lower one.
pub(crate) open spec fn is_best_source(
    offers: Seq<RowOffer>,
    minimum: usize,
    source: Option<usize>,
) -> bool {
    match source {
        None => forall|row: int| 0 <= row < offers.len() ==> !offers_enough(#[trigger] offers[row],
            minimum),
        Some(source) => {
            &&& source < offers.len()
            &&& offers_enough(offers[source as int], minimum)
            &&& forall|row: int| 0 <= row < offers.len() && row != source && offers_enough(
                #[trigger] offers[row], minimum) ==> {
                ||| better_source(offers[source as int], offers[row])
                ||| !better_source(offers[row], offers[source as int]) && source < row
            }
        },
    }
}

/// `placement` is where a request goes that starts from `source`.
pub(crate) open spec fn placed_from(
    offers: Seq<RowOffer>,
    source: Option<usize>,
    placement: Placement,
) -> bool {
    match source {
        None => {
            &&& is_least_valuable(offers, None, Some(placement.row))
            &&& placement.source == placement.row
            &&& placement.tokens == 0
        },
        Some(source) => {
            &&& placement.source == source
            &&& placement.tokens == offers[source as int].usable
            &&& if continues_in_place(offers[source as int]) {
                placement.row == source
            } else {
                ||| is_least_valuable(offers, Some(source), Some(placement.row))
                ||| {
                    &&& is_least_valuable(offers, Some(source), None)
                    &&& offers[source as int].free
                    &&& placement.row == source
                }
            }
        },
    }
}

} // verus!

/// Returns whether a request can continue a row's tokens in place; see [`place`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result => ensures result == continues_in_place(*offer)))]
fn taken_in_place(offer: &RowOffer) -> bool {
    offer.free && !offer.branching && offer.held == offer.usable
}

/// Returns the row that a request should start from, or `None` if no row offers enough.
///
/// It offers the most usable tokens, at least `minimum` and at least one. Equal
/// offers prefer a free row to take in place, then the lowest row.
///
/// Proved: exactly this.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(source =>
    ensures
        is_best_source(offers@, minimum, source),
))]
fn best_source(offers: &[RowOffer], minimum: usize) -> Option<usize> {
    let mut source: Option<usize> = None;
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            row <= offers.len(),
            is_best_source(offers@.take(row as int), minimum, source),
        decreases offers.len() - row,
    ))]
    while row < offers.len() {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost seen = offers@.take(row as int);
            let ghost earlier = source;
        }
        let offer = &offers[row];
        if offer.usable >= minimum && offer.usable >= 1 {
            let better = match source {
                None => true,
                Some(best) => {
                    let best = &offers[best];
                    offer.usable > best.usable
                        || (offer.usable == best.usable
                            && taken_in_place(offer)
                            && !taken_in_place(best))
                }
            };
            if better {
                source = Some(row);
            }
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            let now = offers@.take(row + 1);
            assert(now[row as int] == *offer);
            assert forall|other: int| 0 <= other < row implies #[trigger] now[other]
                == seen[other] by {}
            assert(is_best_source(now, minimum, source));
        }
        row += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(offers@.take(offers.len() as int) =~= offers@);
    }
    source
}

/// Chooses a row for a request, or `None` when no row is free.
///
/// The source is the row that offers the most usable tokens, provided it
/// offers at least `minimum` (and at least one); equal offers prefer a free
/// row to take in place, then the lowest row. A free source is taken in place
/// if it holds only the reused tokens: the request continues them, as the next
/// turn of a conversation does. Any other source, and one whose contents are
/// `branching`, stays as it is, for later requests, and the request takes the
/// [least valuable](least_valuable) free row instead; only when the source is
/// the last free row is it taken, and shortened, in place.
///
/// Proved: exactly this; in particular the chosen row is always free.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        match result {
            None => forall|row: int| 0 <= row < offers.len() ==> !(#[trigger] offers[row]).free,
            Some(placement) => {
                &&& placement.row < offers.len() && offers[placement.row as int].free
                &&& exists|source: Option<usize>| #[trigger] is_best_source(offers@, minimum,
                    source) && placed_from(offers@, source, placement)
            },
        },
))]
pub(crate) fn place(offers: &[RowOffer], minimum: usize) -> Option<Placement> {
    let Some(source) = best_source(offers, minimum) else {
        let Some(row) = least_valuable(offers, None) else {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert forall|row: int| 0 <= row < offers.len() implies !(
                #[trigger] offers[row]).free by {
                    assert(!may_take(offers@, None, row));
                }
            }
            return None;
        };
        return Some(Placement {
            row,
            source: row,
            tokens: 0,
        });
    };
    let row = if taken_in_place(&offers[source]) {
        source
    } else {
        match least_valuable(offers, Some(source)) {
            Some(row) => row,
            None => {
                if !offers[source].free {
                    #[cfg(verus_keep_ghost)]
                    proof! {
                        assert forall|row: int| 0 <= row < offers.len() implies !(
                        #[trigger] offers[row]).free by {
                            assert(!may_take(offers@, Some(source), row));
                        }
                    }
                    return None;
                }
                source
            }
        }
    };
    let placement = Placement {
        row,
        source,
        tokens: offers[source].usable,
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(is_best_source(offers@, minimum, Some(source)));
        assert(placed_from(offers@, Some(source), placement));
    }
    Some(placement)
}

/// Returns the free row whose contents are least worth keeping, other than `except`.
///
/// Empty rows come first, then rows that are not `branching`; within each kind
/// the row used longest ago, then the lowest row.
///
/// Proved: exactly this.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(least =>
    ensures
        is_least_valuable(offers@, except, least),
))]
pub(crate) fn least_valuable(offers: &[RowOffer], except: Option<usize>) -> Option<usize> {
    let mut least: Option<usize> = None;
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            row <= offers.len(),
            is_least_valuable(offers@.take(row as int), except, least),
        decreases offers.len() - row,
    ))]
    while row < offers.len() {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost seen = offers@.take(row as int);
        }
        let excepted = match except {
            Some(except) => except == row,
            None => false,
        };
        if offers[row].free && !excepted {
            let less = match least {
                None => true,
                Some(best) => is_worth_less(&offers[row], &offers[best]),
            };
            if less {
                least = Some(row);
            }
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            let now = offers@.take(row + 1);
            assert(now[row as int] == offers[row as int]);
            assert forall|other: int| 0 <= other < row implies #[trigger] now[other]
                == seen[other] by {}
            assert forall|other: int| #[trigger] may_take(now, except, other) && other < row
                implies may_take(seen, except, other) by {}
            assert(is_least_valuable(now, except, least)) by {
                if least is None {
                    assert forall|other: int| 0 <= other < now.len() implies !#[trigger] may_take(
                        now, except, other) by {
                        if other < row {
                            assert(!may_take(seen, except, other));
                        }
                    }
                }
            }
        }
        row += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(offers@.take(offers.len() as int) =~= offers@);
    }
    least
}

/// Returns whether a row's contents are less worth keeping than another's; see [`least_valuable`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(less => ensures less == worth_less(*offer, *other)))]
fn is_worth_less(offer: &RowOffer, other: &RowOffer) -> bool {
    if (offer.held > 0) != (other.held > 0) {
        offer.held == 0
    } else if offer.branching != other.branching {
        other.branching
    } else {
        offer.last_used < other.last_used
    }
}

#[cfg(verus_keep_ghost)]
verus! {

/// `placement` keeps the row `row` and starts from the best other row that offers enough.
///
/// That is the one with the most usable tokens, of equal ones the lowest. If
/// none offers enough, the request starts from nothing.
pub(crate) open spec fn placed_in(
    offers: Seq<RowOffer>,
    row: usize,
    minimum: usize,
    placement: Placement,
) -> bool {
    &&& placement.row == row
    &&& if placement.tokens == 0 {
        &&& placement.source == row
        &&& forall|other: int| 0 <= other < offers.len() && other != row ==> !offers_enough(
            #[trigger] offers[other], minimum)
    } else {
        &&& placement.source < offers.len() && placement.source != row
        &&& placement.tokens == offers[placement.source as int].usable
        &&& placement.tokens >= minimum
        &&& forall|other: int| 0 <= other < offers.len() && other != row ==> {
            ||| (#[trigger] offers[other]).usable < placement.tokens
            ||| offers[other].usable == placement.tokens && placement.source <= other
        }
    }
}

} // verus!

/// Chooses the best source for a request that already has the row `row`.
///
/// The row itself holds nothing, so it is never its own source. The source
/// offers the most usable tokens, at least `minimum` and at least one; of
/// equal offers the lowest row is taken. Without such a row the request starts
/// from nothing.
///
/// Proved: exactly this.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(placement =>
    ensures
        placed_in(offers@, row, minimum, placement),
))]
pub(crate) fn place_in(offers: &[RowOffer], row: usize, minimum: usize) -> Placement {
    let mut best = Placement {
        row,
        source: row,
        tokens: 0,
    };
    let mut source = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            source <= offers.len(),
            placed_in(offers@.take(source as int), row, minimum, best),
        decreases offers.len() - source,
    ))]
    while source < offers.len() {
        let usable = offers[source].usable;
        if source != row && usable >= minimum && usable >= 1 && usable > best.tokens {
            best.source = source;
            best.tokens = usable;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            let seen = offers@.take(source as int);
            let now = offers@.take(source + 1);
            assert forall|other: int| 0 <= other < source implies #[trigger] now[other]
                == seen[other] by {}
        }
        source += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(offers@.take(offers.len() as int) =~= offers@);
    }
    best
}

// ---------------------------------------------------------------------------
// Rows that run together
// ---------------------------------------------------------------------------

#[cfg(verus_keep_ghost)]
verus! {

/// One for a running row, zero for a free one.
pub(crate) open spec fn running_row(offer: RowOffer) -> int {
    if offer.free { 0 } else { 1 }
}

/// Running rows among the first `end` rows.
pub(crate) open spec fn running_before(rows: Seq<RowOffer>, end: int) -> int
    decreases end,
{
    if end <= 0 {
        0
    } else {
        running_before(rows, end - 1) + running_row(rows[end - 1])
    }
}

/// Number of running rows.
pub(crate) open spec fn running_rows(rows: Seq<RowOffer>) -> int {
    running_before(rows, rows.len() as int)
}

/// The range that begins at `start` and has as many rows as run lies within the rows.
pub(crate) open spec fn range_fits(rows: Seq<RowOffer>, start: int) -> bool {
    0 <= start && start + running_rows(rows) <= rows.len()
}

/// `row` runs outside the range that begins at `start`, or is free inside it.
pub(crate) open spec fn misplaced(rows: Seq<RowOffer>, start: int, row: int) -> bool {
    (start <= row < start + running_rows(rows)) == rows[row].free
}

/// Running rows outside the range that begins at `start`.
///
/// As many rows are free inside it, so this is the number of exchanges after
/// which the range holds every running row.
pub(crate) open spec fn exchanges_needed(rows: Seq<RowOffer>, start: int) -> int {
    running_rows(rows) - (running_before(rows, start + running_rows(rows)) - running_before(rows,
        start))
}

/// Tokens that the misplaced ones among the first `end` rows hold.
pub(crate) open spec fn misplaced_tokens(rows: Seq<RowOffer>, start: int, end: int) -> int
    decreases end,
{
    if end <= 0 {
        0
    } else {
        misplaced_tokens(rows, start, end - 1) + if misplaced(rows, start, end - 1) {
            rows[end - 1].held as int
        } else {
            0
        }
    }
}

/// Collecting the running rows at `start` is cheaper than collecting them at `other`.
///
/// Fewer exchanges count first, then fewer tokens to move, then the lower range.
pub(crate) open spec fn cheaper_range(rows: Seq<RowOffer>, start: int, other: int) -> bool {
    let end = rows.len() as int;
    let own = (exchanges_needed(rows, start), saturated(misplaced_tokens(rows, start, end)));
    let others = (exchanges_needed(rows, other), saturated(misplaced_tokens(rows, other, end)));
    if own.0 != others.0 {
        own.0 < others.0
    } else if own.1 != others.1 {
        own.1 < others.1
    } else {
        start < other
    }
}

/// `start` begins the range that is cheapest to fill with the running rows.
pub(crate) open spec fn is_cheapest_range(rows: Seq<RowOffer>, start: int) -> bool {
    &&& range_fits(rows, start)
    &&& forall|other: int| #[trigger] range_fits(rows, other) && other != start
        ==> cheaper_range(rows, start, other)
}

/// The rows `[first, end)` run and no others do.
pub(crate) open spec fn run_together(rows: Seq<RowOffer>, first: int, end: int) -> bool {
    &&& 0 <= first <= end <= rows.len()
    &&& forall|row: int| 0 <= row < rows.len() ==> (#[trigger] rows[row]).free
        == !(first <= row < end)
}

/// `outside` is the first running row outside the range at `start`, and `gap` its first free row.
pub(crate) open spec fn fills_range(rows: Seq<RowOffer>, start: int, outside: int, gap: int)
    -> bool {
    &&& 0 <= outside < rows.len() && !rows[outside].free
    &&& !(start <= outside < start + running_rows(rows))
    &&& start <= gap < start + running_rows(rows) && rows[gap].free
    &&& forall|row: int| 0 <= row < outside && !(#[trigger] rows[row]).free
        ==> start <= row < start + running_rows(rows)
    &&& forall|row: int| start <= row < gap ==> !(#[trigger] rows[row]).free
}

/// The rows after two of them exchanged their contents.
pub(crate) open spec fn exchanged(rows: Seq<RowOffer>, left: int, right: int) -> Seq<RowOffer> {
    rows.update(left, rows[right]).update(right, rows[left])
}

/// A range of rows has between no and all rows running, and a given row counts as what it is.
proof fn lemma_running_rows_of_a_range(rows: Seq<RowOffer>, first: int, end: int, row: int)
    requires
        0 <= first <= end <= rows.len(),
    ensures
        0 <= running_before(rows, end) - running_before(rows, first) <= end - first,
        first <= row < end && rows[row].free ==> running_before(rows, end) - running_before(rows,
            first) < end - first,
        first <= row < end && !rows[row].free ==> running_before(rows, end) - running_before(rows,
            first) > 0,
    decreases end - first,
{
    if first < end {
        lemma_running_rows_of_a_range(rows, first, end - 1, row);
    }
}

/// A range in which some row runs holds such a row, here the returned one.
proof fn lemma_some_row_runs(rows: Seq<RowOffer>, first: int, end: int) -> (row: int)
    requires
        0 <= first <= end <= rows.len(),
        running_before(rows, end) > running_before(rows, first),
    ensures
        first <= row < end,
        !rows[row].free,
    decreases end - first,
{
    if rows[end - 1].free {
        lemma_some_row_runs(rows, first, end - 1)
    } else {
        end - 1
    }
}

/// A range in which not every row runs holds a free row, here the returned one.
proof fn lemma_some_row_is_free(rows: Seq<RowOffer>, first: int, end: int) -> (row: int)
    requires
        0 <= first <= end <= rows.len(),
        running_before(rows, end) - running_before(rows, first) < end - first,
    ensures
        first <= row < end,
        rows[row].free,
    decreases end - first,
{
    if rows[end - 1].free {
        end - 1
    } else {
        lemma_some_row_is_free(rows, first, end - 1)
    }
}

/// Replacing one row changes the counts of the ranges that begin at row zero and hold it.
proof fn lemma_running_rows_after_a_change(
    rows: Seq<RowOffer>,
    changed: int,
    offer: RowOffer,
    end: int,
)
    requires
        0 <= changed < rows.len(),
        0 <= end <= rows.len(),
    ensures
        running_before(rows.update(changed, offer), end) == running_before(rows, end) + if changed
            < end {
            running_row(offer) - running_row(rows[changed])
        } else {
            0
        },
    decreases end,
{
    if end > 0 {
        lemma_running_rows_after_a_change(rows, changed, offer, end - 1);
    }
}

/// An exchange changes only the counts of ranges that begin at row zero and hold one of the rows.
proof fn lemma_running_rows_after_an_exchange(
    rows: Seq<RowOffer>,
    left: int,
    right: int,
    end: int,
)
    requires
        0 <= left < rows.len(),
        0 <= right < rows.len(),
        0 <= end <= rows.len(),
    ensures
        running_before(exchanged(rows, left, right), end) == running_before(rows, end) + (if left
            < end {
            running_row(rows[right]) - running_row(rows[left])
        } else {
            0
        }) + (if right < end {
            running_row(rows[left]) - running_row(rows[right])
        } else {
            0
        }),
{
    let once = rows.update(left, rows[right]);
    lemma_running_rows_after_a_change(rows, left, rows[right], end);
    lemma_running_rows_after_a_change(once, right, rows[left], end);
}

/// No exchange of two rows saves more than one of the exchanges that a range still needs.
pub(crate) proof fn lemma_an_exchange_saves_at_most_one(
    rows: Seq<RowOffer>,
    left: int,
    right: int,
    start: int,
)
    requires
        0 <= left < rows.len(),
        0 <= right < rows.len(),
        range_fits(rows, start),
    ensures
        running_rows(exchanged(rows, left, right)) == running_rows(rows),
        range_fits(exchanged(rows, left, right), start),
        exchanges_needed(exchanged(rows, left, right), start) >= exchanges_needed(rows, start) - 1,
        fills_range(rows, start, left, right) ==> exchanges_needed(exchanged(rows, left, right),
            start) == exchanges_needed(rows, start) - 1,
{
    let size = running_rows(rows);
    lemma_running_rows_of_a_range(rows, 0, rows.len() as int, 0);
    lemma_running_rows_after_an_exchange(rows, left, right, rows.len() as int);
    lemma_running_rows_after_an_exchange(rows, left, right, start + size);
    lemma_running_rows_after_an_exchange(rows, left, right, start);
}

/// Running rows with a free one between them do not fit into one range of their number.
///
/// So some row runs outside the range at `start`, and some row inside it is free.
proof fn lemma_range_lacks_a_running_row(
    rows: Seq<RowOffer>,
    start: int,
    first: int,
    free: int,
    later: int,
)
    requires
        range_fits(rows, start),
        0 <= first < free < later < rows.len(),
        !rows[first].free && rows[free].free && !rows[later].free,
    ensures
        exists|row: int| 0 <= row < rows.len() && !(#[trigger] rows[row]).free && !(start <= row
            < start + running_rows(rows)),
        exists|row: int| start <= row < start + running_rows(rows) && (#[trigger] rows[row]).free,
{
    let end = start + running_rows(rows);
    let last = rows.len() as int;
    lemma_running_rows_of_a_range(rows, 0, last, 0);
    lemma_running_rows_of_a_range(rows, 0, start, first);
    lemma_running_rows_of_a_range(rows, start, end, free);
    lemma_running_rows_of_a_range(rows, end, last, later);
    if start <= first && later < end {
        // The free row lies inside, so the range cannot hold all running rows.
        assert(rows[free].free);
        if running_before(rows, start) > 0 {
            let row = lemma_some_row_runs(rows, 0, start);
            assert(!rows[row].free);
        } else {
            let row = lemma_some_row_runs(rows, end, last);
            assert(!rows[row].free);
        }
    } else {
        // One of the two running rows lies outside, so a row inside is free.
        assert(!rows[first].free && !rows[later].free);
        lemma_running_rows_of_a_range(rows, 0, start, later);
        lemma_running_rows_of_a_range(rows, end, last, first);
        let row = lemma_some_row_is_free(rows, start, end);
        assert(rows[row].free);
    }
}

/// Carrying out the exchange that [`gather`] names leaves one exchange less to do, and never fewer.
///
/// Since every exchange saves at most one, repeating this until `gather` names
/// none brings the running rows together in the fewest exchanges.
pub(crate) proof fn lemma_gathering_takes_the_fewest_exchanges(
    rows: Seq<RowOffer>,
    start: int,
    outside: int,
    gap: int,
)
    requires
        is_cheapest_range(rows, start),
        fills_range(rows, start, outside, gap),
    ensures
        ({
            let after = exchanged(rows, outside, gap);
            &&& range_fits(after, start)
            &&& exchanges_needed(after, start) == exchanges_needed(rows, start) - 1
            &&& forall|other: int| #[trigger] range_fits(after, other) ==> exchanges_needed(after,
                other) >= exchanges_needed(rows, start) - 1
        }),
{
    let after = exchanged(rows, outside, gap);
    lemma_an_exchange_saves_at_most_one(rows, outside, gap, start);
    assert forall|other: int| #[trigger] range_fits(after, other) implies exchanges_needed(after,
        other) >= exchanges_needed(rows, start) - 1 by {
        assert(range_fits(rows, other));
        lemma_an_exchange_saves_at_most_one(rows, outside, gap, other);
        if other != start {
            assert(cheaper_range(rows, start, other));
        }
    }
}

} // verus!

/// Returns what filling the `running` rows from `start` on takes: exchanges and tokens to move.
///
/// Proved: the exact number of exchanges, and the tokens of all misplaced rows
/// or `usize::MAX` if they are more.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(cost =>
    requires
        running == running_rows(rows@),
        range_fits(rows@, start as int),
    ensures
        cost.0 == exchanges_needed(rows@, start as int),
        cost.1 == saturated(misplaced_tokens(rows@, start as int, rows.len() as int)),
))]
fn range_cost(rows: &[RowOffer], start: usize, running: usize) -> (usize, usize) {
    let end = start + running;
    let mut exchanges = 0;
    let mut tokens: usize = 0;
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            running == running_rows(rows@),
            range_fits(rows@, start as int),
            end == start + running,
            row <= rows.len(),
            exchanges <= row,
            exchanges == running_before(rows@, row as int) - (running_before(rows@,
                if row < start { start as int } else if row > end { end as int } else {
                    row as int
                }) - running_before(rows@, start as int)),
            tokens == saturated(misplaced_tokens(rows@, start as int, row as int)),
        decreases rows.len() - row,
    ))]
    while row < rows.len() {
        let inside = start <= row && row < end;
        if inside == rows[row].free {
            tokens = tokens.saturating_add(rows[row].held);
            if !inside {
                exchanges += 1;
            }
        }
        row += 1;
    }
    (exchanges, tokens)
}

/// Returns the start of the range of `running` rows that is cheapest to fill; see [`gather`].
///
/// Proved: exactly this.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(start =>
    requires
        running == running_rows(rows@),
        running <= rows.len() < usize::MAX,
    ensures
        is_cheapest_range(rows@, start as int),
))]
fn cheapest_range(rows: &[RowOffer], running: usize) -> usize {
    let mut best = 0;
    let (mut exchanges, mut tokens) = range_cost(rows, 0, running);
    let mut start = 1;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            running == running_rows(rows@),
            rows.len() < usize::MAX,
            1 <= start <= rows.len() - running + 1,
            best < start,
            range_fits(rows@, best as int),
            exchanges == exchanges_needed(rows@, best as int),
            tokens == saturated(misplaced_tokens(rows@, best as int, rows.len() as int)),
            forall|other: int| 0 <= other < start && other != best ==> #[trigger] cheaper_range(
                rows@, best as int, other),
        decreases rows.len() + 1 - start,
    ))]
    while start <= rows.len() - running {
        let (fewer, lighter) = range_cost(rows, start, running);
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = best as int;
        }
        if fewer < exchanges || (fewer == exchanges && lighter < tokens) {
            best = start;
            exchanges = fewer;
            tokens = lighter;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|other: int| 0 <= other < start + 1 && other != best implies
                #[trigger] cheaper_range(rows@, best as int, other) by {
                if other < start && other != before {
                    assert(cheaper_range(rows@, before, other));
                }
            }
        }
        start += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|other: int| #[trigger] range_fits(rows@, other) && other != best implies
            cheaper_range(rows@, best as int, other) by {}
    }
    best
}

/// Returns an exchange of two rows that brings the running rows closer together.
///
/// The goal is one range of rows that holds every running row (one that is
/// not `free`) and nothing else. Among all ranges of that size, the function
/// aims for the one that takes the fewest exchanges, among those the one with
/// the fewest `held` tokens to move, and then the lowest. The result is the
/// first running row outside this range and the first free row inside it.
///
/// `None` means that the running rows are neighbours. Otherwise, exchanging
/// the two rows lowers the number of exchanges still needed by one, so
/// carrying out one result after the other reaches the goal.
///
/// Takes `O(rows)` time if the running rows are neighbours, otherwise
/// `O(rows^2)`.
///
/// Proved: exactly this. `lemma_gathering_takes_the_fewest_exchanges` shows
/// that an exchange saves one, and that no other one could save more. More
/// tokens than `usize::MAX` count as `usize::MAX`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(exchange =>
    requires
        rows.len() < usize::MAX,
    ensures
        match exchange {
            None => exists|first: int, end: int| #[trigger] run_together(rows@, first, end),
            Some((outside, gap)) => {
                &&& forall|first: int, end: int| !#[trigger] run_together(rows@, first, end)
                &&& exists|start: int| #[trigger] is_cheapest_range(rows@, start) && fills_range(
                    rows@, start, outside as int, gap as int)
            },
        },
))]
pub(crate) fn gather(rows: &[RowOffer]) -> Option<(usize, usize)> {
    // The first running rows that are neighbours are `[first, end)`.
    let mut first = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            first <= rows.len(),
            forall|row: int| 0 <= row < first ==> (#[trigger] rows[row]).free,
            running_before(rows@, first as int) == 0,
        decreases rows.len() - first,
    ))]
    while first < rows.len() && rows[first].free {
        first += 1;
    }
    let mut end = first;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            first <= end <= rows.len(),
            forall|row: int| first <= row < end ==> !(#[trigger] rows[row]).free,
            running_before(rows@, end as int) == end - first,
        decreases rows.len() - end,
    ))]
    while end < rows.len() && !rows[end].free {
        end += 1;
    }
    let mut running = end - first;
    let mut row = end;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            first <= end <= row <= rows.len(),
            forall|row: int| 0 <= row < first ==> (#[trigger] rows[row]).free,
            forall|row: int| first <= row < end ==> !(#[trigger] rows[row]).free,
            end < rows.len() ==> rows[end as int].free,
            running_before(rows@, end as int) == end - first,
            running <= row,
            running == running_before(rows@, row as int),
        decreases rows.len() - row,
    ))]
    while row < rows.len() {
        if !rows[row].free {
            running += 1;
        }
        row += 1;
    }
    if running == end - first {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|row: int| 0 <= row < rows.len() implies (#[trigger] rows[row]).free
                == !(first <= row < end) by {
                if row >= end {
                    lemma_running_rows_of_a_range(rows@, end as int, rows.len() as int, row);
                }
            }
            assert(run_together(rows@, first as int, end as int));
        }
        return None;
    }
    let start = cheapest_range(rows, running);
    #[cfg(verus_keep_ghost)]
    proof! {
        // Another running row follows the free row `end`.
        lemma_running_rows_of_a_range(rows@, end as int, rows.len() as int, 0);
        let later = lemma_some_row_runs(rows@, end as int, rows.len() as int);
        assert forall|other: int, stop: int| !#[trigger] run_together(rows@, other, stop) by {
            if run_together(rows@, other, stop) {
                assert(!rows[first as int].free && !rows[later].free && rows[end as int].free);
            }
        }
        lemma_range_lacks_a_running_row(rows@, start as int, first as int, end as int, later);
    }
    let mut outside = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            running == running_rows(rows@),
            range_fits(rows@, start as int),
            outside <= rows.len(),
            exists|row: int| outside <= row < rows.len() && !(#[trigger] rows[row]).free
                && !(start <= row < start + running),
            forall|row: int| 0 <= row < outside && !(#[trigger] rows[row]).free
                ==> start <= row < start + running,
        decreases rows.len() - outside,
    ))]
    while rows[outside].free || (start <= outside && outside < start + running) {
        outside += 1;
    }
    let mut gap = start;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            running == running_rows(rows@),
            range_fits(rows@, start as int),
            start <= gap <= start + running,
            exists|row: int| gap <= row < start + running && (#[trigger] rows[row]).free,
            forall|row: int| start <= row < gap ==> !(#[trigger] rows[row]).free,
        decreases rows.len() - gap,
    ))]
    while !rows[gap].free {
        gap += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(fills_range(rows@, start as int, outside as int, gap as int));
    }
    Some((outside, gap))
}

// ---------------------------------------------------------------------------
// Pauses
// ---------------------------------------------------------------------------

#[cfg(verus_keep_ghost)]
verus! {

/// A prompt may pause after `point` tokens; see [`cut_point`].
pub(crate) open spec fn pause_allowed(
    point: int,
    start: int,
    cuts: Seq<usize>,
    total: int,
) -> bool {
    &&& start < point <= total
    &&& {
        ||| point == total
        ||| is_cut(cuts, point)
        ||| {
            &&& point - start >= 2
            &&& total - point != 1
            &&& !is_cut(cuts, point - 1)
            &&& !is_cut(cuts, point + 1)
        }
    }
}

/// The prompt already pauses after `point` tokens.
pub(crate) open spec fn is_cut(cuts: Seq<usize>, point: int) -> bool {
    exists|index: int| 0 <= index < cuts.len() && #[trigger] cuts[index] == point
}

} // verus!

/// Returns whether a cut is at `point`, and whether one is exactly one token away from it.
///
/// Proved: exactly this.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(near =>
    ensures
        near.0 == is_cut(cuts@, point as int),
        near.1 == (is_cut(cuts@, point - 1) || is_cut(cuts@, point + 1)),
))]
fn cuts_near(cuts: &[usize], point: usize) -> (bool, bool) {
    let mut here = false;
    let mut beside = false;
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= cuts.len(),
            here == exists|i: int| 0 <= i < index && #[trigger] cuts[i] == point,
            beside == exists|i: int| 0 <= i < index && (#[trigger] cuts[i] == point - 1
                || cuts[i] == point + 1),
        decreases cuts.len() - index,
    ))]
    while index < cuts.len() {
        let cut = cuts[index];
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost (was_here, was_beside) = (here, beside);
        }
        here = here || cut == point;
        // The prover's library has no specification of `abs_diff`.
        let distance = cut.max(point) - cut.min(point);
        beside = beside || distance == 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            if was_here {
                let i = choose|i: int| 0 <= i < index && #[trigger] cuts[i] == point;
                assert(0 <= i < index + 1 && cuts[i] == point);
            } else if here {
                assert(cuts[index as int] == point);
            }
            if was_beside {
                let i = choose|i: int| 0 <= i < index && (#[trigger] cuts[i] == point - 1
                    || cuts[i] == point + 1);
                assert(0 <= i < index + 1 && (cuts[i] == point - 1 || cuts[i] == point + 1));
            } else if beside {
                assert(cuts[index as int] == point - 1 || cuts[index as int] == point + 1);
            }
        }
        index += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        if beside {
            let i = choose|i: int| 0 <= i < cuts.len() && (#[trigger] cuts[i] == point - 1
                || cuts[i] == point + 1);
            assert(cuts[i] == point - 1 || cuts[i] == point + 1);
        }
    }
    (here, beside)
}

/// Returns the largest point up to `shared` at which a prompt may pause.
///
/// The prompt has `total` tokens, is computed from token `start` on, and
/// already pauses at the ascending points `cuts`. A new pause at `p` must not
/// create a piece of exactly one token (see [`prompt_chunk`]): `p` is an
/// existing cut, or the end, or at least two tokens away from `start`, from
/// every cut, and from the end. `None` when no such `p > start` exists.
///
/// Proved: exactly this.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        match result {
            Some(point) => {
                &&& point <= shared
                &&& pause_allowed(point as int, start as int, cuts@, total as int)
                &&& forall|other: int| point < other <= shared ==> !#[trigger] pause_allowed(other,
                    start as int, cuts@, total as int)
            },
            None => forall|other: int| other <= shared ==> !#[trigger] pause_allowed(other,
                start as int, cuts@, total as int),
        },
))]
pub(crate) fn cut_point(
    shared: usize,
    start: usize,
    cuts: &[usize],
    total: usize,
) -> Option<usize> {
    let mut point = shared.min(total);
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            point <= shared && point <= total,
            forall|other: int| point < other <= shared ==> !#[trigger] pause_allowed(other,
                start as int, cuts@, total as int),
        decreases point,
    ))]
    while point > start {
        let (reached, beside) = cuts_near(cuts, point);
        let clear = point - start >= 2 && total - point != 1 && !beside;
        if point == total || reached || clear {
            return Some(point);
        }
        point -= 1;
    }
    None
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
