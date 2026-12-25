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

use core::ops::Range;

/// Returns how many of a prompt's `remaining` tokens to compute now, at most `limit`.
///
/// The result is the largest count that is at most `limit` and leaves either
/// nothing or at least two tokens. It is itself at least two, except that a
/// single remaining token is taken alone. Zero means that `limit` allows no
/// such count; that never happens for `limit >= 3` and `remaining >= 1`.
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
pub(crate) fn plan_calls(tokens: &[usize], overhead: usize) -> Vec<Range<usize>> {
    let rows = tokens.len();
    // `cost[end]`: least cost of calls that cover the work of rows `0..end`.
    // `first[end]`: first row of the last such call, or `end` if row
    // `end - 1` has no work and therefore needs no call.
    let mut cost = vec![0_usize; rows + 1];
    let mut first = vec![0_usize; rows + 1];
    for end in 1..=rows {
        if tokens[end - 1] == 0 {
            cost[end] = cost[end - 1];
            first[end] = end;
            continue;
        }
        cost[end] = usize::MAX;
        let mut longest = 0;
        let mut idle = false;
        for start in (0..end).rev() {
            longest = longest.max(tokens[start]);
            idle |= tokens[start] == 0;
            if idle && longest > 1 {
                // Every earlier start keeps both properties.
                break;
            }
            if tokens[start] == 0 {
                continue;
            }
            let candidate = (end - start)
                .saturating_mul(longest)
                .saturating_add(overhead)
                .saturating_add(cost[start]);
            if candidate <= cost[end] {
                cost[end] = candidate;
                first[end] = start;
            }
        }
    }
    let mut calls = Vec::new();
    let mut end = rows;
    while end > 0 {
        if first[end] == end {
            end -= 1;
        } else {
            calls.push(first[end]..end);
            end = first[end];
        }
    }
    calls.reverse();
    calls
}

/// Returns the length of the longest common prefix of two token lists.
pub(crate) fn common_prefix(left: &[u32], right: &[u32]) -> usize {
    let mut length = 0;
    while length < left.len() && length < right.len() && left[length] == right[length] {
        length += 1;
    }
    length
}

/// What one row offers to a request that needs a place.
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
pub(crate) fn place(offers: &[RowOffer], minimum: usize) -> Option<Placement> {
    let taken_in_place =
        |offer: &RowOffer| offer.free && !offer.branching && offer.held == offer.usable;
    let mut source: Option<usize> = None;
    for (row, offer) in offers.iter().enumerate() {
        if offer.usable < minimum.max(1) {
            continue;
        }
        let better = source.is_none_or(|best| {
            let best = &offers[best];
            offer.usable > best.usable
                || (offer.usable == best.usable && taken_in_place(offer) && !taken_in_place(best))
        });
        if better {
            source = Some(row);
        }
    }
    let Some(source) = source else {
        let row = least_valuable(offers, None)?;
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
            None if offers[source].free => source,
            None => return None,
        }
    };
    Some(Placement {
        row,
        source,
        tokens: offers[source].usable,
    })
}

/// Returns the free row whose contents are least worth keeping, other than `except`.
///
/// Empty rows come first, then rows that are not `branching`; within each kind
/// the row used longest ago, then the lowest row.
pub(crate) fn least_valuable(offers: &[RowOffer], except: Option<usize>) -> Option<usize> {
    offers
        .iter()
        .enumerate()
        .filter(|&(row, offer)| offer.free && Some(row) != except)
        .min_by_key(|&(row, offer)| (offer.held > 0, offer.branching, offer.last_used, row))
        .map(|(row, _)| row)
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
pub(crate) fn gather(rows: &[RowOffer]) -> Option<(usize, usize)> {
    let running = rows.iter().filter(|offer| !offer.free).count();
    let first = rows.iter().position(|offer| !offer.free)?;
    let last = rows.iter().rposition(|offer| !offer.free)?;
    if last - first + 1 == running {
        return None;
    }
    // A row is out of place if it runs outside the range or is free inside it.
    let misplaced = |range: Range<usize>| {
        rows.iter()
            .enumerate()
            .filter(move |&(row, offer)| range.contains(&row) == offer.free)
    };
    let start = (0..=rows.len() - running).min_by_key(|&start| {
        misplaced(start..start + running).fold((0_usize, 0_usize), |(count, tokens), (_, offer)| {
            (count + 1, tokens.saturating_add(offer.held))
        })
    })?;
    let range = start..start + running;
    let (outside, _) = misplaced(range.clone()).find(|(_, offer)| !offer.free)?;
    let (gap, _) = misplaced(range).find(|(_, offer)| offer.free)?;
    Some((outside, gap))
}

/// Returns the largest point up to `shared` at which a prompt may pause.
///
/// The prompt has `total` tokens, is computed from token `start` on, and
/// already pauses at the ascending points `cuts`. A new pause at `p` must not
/// create a piece of exactly one token (see [`prompt_chunk`]): `p` is an
/// existing cut, or the end, or at least two tokens away from `start`, from
/// every cut, and from the end. `None` when no such `p > start` exists.
pub(crate) fn cut_point(
    shared: usize,
    start: usize,
    cuts: &[usize],
    total: usize,
) -> Option<usize> {
    let mut point = shared.min(total);
    while point > start {
        let reached = point == total || cuts.contains(&point);
        let clear = point - start >= 2
            && total - point != 1
            && cuts.iter().all(|&cut| cut.abs_diff(point) != 1);
        if reached || clear {
            return Some(point);
        }
        point -= 1;
    }
    None
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
