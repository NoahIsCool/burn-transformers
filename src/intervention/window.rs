//! Pure index arithmetic for sequences that several passes process piece by piece.
//!
//! A generation processes one sequence of `T` columns in passes: pass `i` holds
//! the columns `[o_i, o_i + S_i)`. A hook selects columns of the whole sequence,
//! so every pass applies only the part of a selection it holds, and a capture is
//! assembled afterwards from the parts of all passes. This module holds that
//! arithmetic on integers, free of Burn types, so that Verus checks these exact
//! bodies through `verus/experiment.rs` (see `verus/README.md`).
//!
//! # Definitions
//!
//! With a selection `[a, b)` and a pass window `[o, o + S)`:
//!
//! ```text
//! part(i)   = [a, b) ∩ [o, o + S) − o              what one pass applies
//! joined    = [a, min(b, T))                       what a capture finally holds
//! gap       = columns of `joined` in no pass       skipped padding; reads zero
//! ```
//!
//! An open-ended selection has `b = usize::MAX` ([`OPEN_END`]): it ends where
//! the sequence ends.
//!
//! # Verified properties
//!
//! - [`window_part`] is exactly the intersection of the selection and the window.
//! - A pass that [`is_due`] calls unnecessary holds no pair of a selected token and a
//!   selected key that a causal attention could link, so leaving it out loses nothing.
//! - [`joined_columns`] holds exactly the selected columns of the finished sequence.
//! - [`join_steps`] succeeds exactly for nonempty, increasing, disjoint parts inside the
//!   joined columns. Its steps then cover those columns from left to right without
//!   overlap, take every part once at its own columns, and fill exactly the maximal runs
//!   between them, which hold no column of any part (`lemma_gap_holds_no_part`).
//! - [`split_axis`] keeps the number of elements (`lemma_split_keeps_elements`) and the
//!   row-major index of every element (`lemma_split_keeps_order`).

use core::ops::Range;

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// End of an open-ended selection, which extends to the end of the sequence.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const OPEN_END: usize = usize::MAX;

/// Returns the part of `selected` inside the window `offset..offset + extent`.
///
/// The result is relative to the window: index `i < extent` lies in it exactly
/// when `selected.start <= offset + i < selected.end` over the integers. `None`
/// means that the window holds no selected position. No addition is performed,
/// so no operand can overflow.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(part =>
    ensures
        match part {
            Some(part) => {
                &&& part.start < part.end <= extent
                &&& selects(*selected, offset + part.start)
                &&& forall|column: int| offset <= column < offset + extent ==>
                    (#[trigger] selects(*selected, column)
                        <==> offset + part.start <= column < offset + part.end)
            },
            None => forall|column: int| offset <= column < offset + extent
                ==> !#[trigger] selects(*selected, column),
        },
))]
pub(crate) fn window_part(
    selected: &Range<usize>,
    offset: usize,
    extent: usize,
) -> Option<Range<usize>> {
    if selected.end <= offset {
        return None;
    }
    let last = if selected.end - offset < extent {
        selected.end - offset
    } else {
        extent
    };
    let first = selected.start.saturating_sub(offset);
    if first < last {
        Some(first..last)
    } else {
        None
    }
}

/// Ends an open-ended range at `extent`; closed ranges are returned unchanged.
///
/// An open range that starts at or beyond `extent` becomes empty or reversed,
/// which the selection check rejects like any other range outside its extent.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(closed =>
    ensures
        closed.start == range.start,
        closed.end == if range.end == OPEN_END { extent } else { range.end },
))]
pub(crate) fn close_range(range: &Range<usize>, extent: usize) -> Range<usize> {
    if range.end == OPEN_END {
        range.start..extent
    } else {
        range.start..range.end
    }
}

/// Whether a sequence of at most `limit` columns can hold the selection.
///
/// A closed selection must end by `limit`. An open one may start at `limit`
/// itself: "every token from here on" is then empty, not a mistake, like the
/// generated tokens that a generation of one token reads back.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(plannable =>
    ensures
        plannable == if range.end == OPEN_END {
            range.start <= limit
        } else {
            range.start < range.end <= limit
        },
))]
pub(crate) fn is_plannable(range: &Range<usize>, limit: usize) -> bool {
    if range.end == OPEN_END {
        range.start <= limit
    } else {
        range.start < range.end && range.end <= limit
    }
}

/// Whether the pass `offset..offset + columns` must compute a selection of tokens and keys.
///
/// It must when it holds a selected token and the first selected key exists by
/// its end: a query cannot attend to a key of a later column, so an earlier pass
/// has only zeros to offer. `None` stands for a point without that axis, which
/// every pass may compute, also one without columns, such as an encoder's.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(due =>
    ensures
        due ==> (tokens matches Some(tokens) ==> exists|token: int|
            offset <= token < offset + columns && #[trigger] selects(*tokens, token)),
        due ==> (keys matches Some(keys) ==> keys.start < offset + columns),
        !due && offset + columns <= usize::MAX ==> forall|token: int, key: int|
            offset <= token < offset + columns
                && #[trigger] selects_or_lacks(tokens, token)
                && #[trigger] selects_or_lacks(keys, key)
                ==> token < key,
))]
pub(crate) fn is_due(
    tokens: Option<&Range<usize>>,
    keys: Option<&Range<usize>>,
    offset: usize,
    columns: usize,
) -> bool {
    let holds_token = match tokens {
        Some(tokens) => window_part(tokens, offset, columns).is_some(),
        None => true,
    };
    let key_exists = match keys {
        Some(keys) => keys.start < offset.saturating_add(columns),
        None => true,
    };
    holds_token && key_exists
}

/// Returns the columns a finished capture holds, or `None` if the sequence ended before them.
///
/// `total` is the number of processed columns. A closed selection is available
/// only as a whole; an open one ends at `total`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(joined =>
    ensures
        match joined {
            Some(joined) => {
                &&& joined.start == selected.start
                &&& joined.end == selection_end(*selected, total as int)
                &&& joined.start < joined.end <= total
                &&& forall|column: int| 0 <= column < total ==>
                    (#[trigger] selects(joined, column) <==> selects(*selected, column))
            },
            None => selected.start >= selection_end(*selected, total as int)
                || total < selection_end(*selected, total as int),
        },
))]
pub(crate) fn joined_columns(selected: &Range<usize>, total: usize) -> Option<Range<usize>> {
    let end = if selected.end == OPEN_END {
        total
    } else {
        selected.end
    };
    if selected.start < end && end <= total {
        Some(selected.start..end)
    } else {
        None
    }
}

/// One step of joining the parts of a capture along the column axis.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JoinStep {
    /// `columns` columns that no pass processed; they read zero.
    Gap {
        /// Number of missing columns.
        columns: usize,
    },
    /// The part with this index, as recorded.
    Part {
        /// Index into the recorded parts.
        index: usize,
    },
}

/// Orders recorded parts and the gaps between them so that they cover `joined` exactly.
///
/// `parts[i]` are the absolute columns of part `i`, in recording order. Parts must
/// be disjoint and increasing and lie inside `joined`; otherwise the result is
/// `None`. The returned steps cover `joined.start..joined.end` from left to right:
/// every part once, and one gap for every maximal run of columns in no part.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(steps =>
    ensures
        steps.is_some() == joinable(*joined, parts@),
        steps matches Some(steps) ==> {
            &&& step_start(*joined, parts@, steps@, steps.len() as int) == joined.end
            &&& parts_before(steps@, steps.len() as int) == parts.len()
            &&& forall|step: int| 0 <= step < steps.len()
                ==> #[trigger] step_is_exact(*joined, parts@, steps@, step)
        },
))]
pub(crate) fn join_steps(joined: &Range<usize>, parts: &[Range<usize>]) -> Option<Vec<JoinStep>> {
    let mut steps = Vec::new();
    let mut next = joined.start;
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= index <= parts.len(),
            next == part_boundary(*joined, parts@, index as int),
            parts_fit(*joined, parts@, index as int),
            forall|part: int| 0 <= part < index ==> (#[trigger] parts@[part]).end <= next,
            step_start(*joined, parts@, steps@, steps.len() as int) == next,
            parts_before(steps@, steps.len() as int) == index,
            forall|step: int| 0 <= step < steps.len()
                ==> #[trigger] step_is_exact(*joined, parts@, steps@, step),
        decreases parts.len() - index,
    ))]
    while index < parts.len() {
        let part = &parts[index];
        if part.start < next || part.end <= part.start || part.end > joined.end {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(parts@[index as int] == *part);
                if index > 0 {
                    assert(parts@[index - 1].end == next);
                }
            }
            return None;
        }
        if part.start > next {
            let gap = JoinStep::Gap {
                columns: part.start - next,
            };
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_push_step(*joined, parts@, steps@, gap);
            }
            steps.push(gap);
        }
        let step = JoinStep::Part { index };
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_push_step(*joined, parts@, steps@, step);
        }
        steps.push(step);
        next = part.end;
        index += 1;
    }
    if next > joined.end {
        return None;
    }
    if next < joined.end {
        let gap = JoinStep::Gap {
            columns: joined.end - next,
        };
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_push_step(*joined, parts@, steps@, gap);
        }
        steps.push(gap);
    }
    Some(steps)
}

/// Splits a shape around dimension `dimension`: `[outer, extent, inner]`.
///
/// `outer` is the product of the dimensions before it and `inner` the product of
/// those after it, so a row-major tensor of `shape` has the same element order as
/// `[outer, extent, inner]`. Returns `None` for a dimension outside the shape or
/// an unrepresentable product.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(split =>
    ensures
        match split {
            Some(split) => {
                &&& dimension < shape.len()
                &&& split[0] == extent_product(shape@, 0, dimension as int)
                &&& split[1] == shape@[dimension as int]
                &&& split[2] == extent_product(shape@, dimension + 1, shape.len() as int)
            },
            None => dimension >= shape.len() || exists|start: int, end: int|
                0 <= start <= end <= shape.len()
                    && #[trigger] extent_product(shape@, start, end) > usize::MAX,
        },
))]
pub(crate) fn split_axis(shape: &[usize], dimension: usize) -> Option<[usize; 3]> {
    if dimension >= shape.len() {
        return None;
    }
    let outer = product(shape, 0, dimension)?;
    let inner = product(shape, dimension + 1, shape.len())?;
    Some([outer, shape[dimension], inner])
}

/// Multiplies `shape[start..end]`, or returns `None` on overflow.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(total =>
    requires
        start <= end <= shape.len(),
    ensures
        match total {
            Some(total) => total == extent_product(shape@, start as int, end as int),
            None => exists|stop: int| start <= stop <= end
                && #[trigger] extent_product(shape@, start as int, stop) > usize::MAX,
        },
))]
fn product(shape: &[usize], start: usize, end: usize) -> Option<usize> {
    let mut total: usize = 1;
    let mut index = start;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            start <= index <= end <= shape.len(),
            total == extent_product(shape@, start as int, index as int),
        decreases end - index,
    ))]
    while index < end {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(extent_product(shape@, start as int, index + 1) == total * shape@[index as int]);
        }
        total = total.checked_mul(shape[index])?;
        index += 1;
    }
    Some(total)
}

#[cfg(verus_keep_ghost)]
verus! {

/// Whether `selected` holds the sequence column `column`.
pub(crate) open spec fn selects(selected: Range<usize>, column: int) -> bool {
    selected.start <= column < selected.end
}

/// Whether an optional selection holds `column`; a point without the axis has all of them.
pub(crate) open spec fn selects_or_lacks(selected: Option<&Range<usize>>, column: int) -> bool {
    selected matches Some(selected) ==> selects(*selected, column)
}

/// First column after a selection in a finished sequence of `total` columns.
pub(crate) open spec fn selection_end(selected: Range<usize>, total: int) -> int {
    if selected.end == OPEN_END { total } else { selected.end as int }
}

/// A selection that [`is_plannable`] accepts can be read back from a sequence of `limit`
/// columns, or it is open and asks for the columns after the last one, which are none.
pub(crate) proof fn lemma_plannable_selection_is_readable(selected: Range<usize>, limit: usize)
    requires
        if selected.end == OPEN_END {
            selected.start <= limit
        } else {
            selected.start < selected.end <= limit
        },
    ensures
        selection_end(selected, limit as int) <= limit,
        selected.start < selection_end(selected, limit as int)
            || selected.end == OPEN_END && selected.start == limit,
{
}

/// Whether the first `count` parts are nonempty, increasing, and disjoint inside `joined`.
pub(crate) open spec fn parts_fit(
    joined: Range<usize>,
    parts: Seq<Range<usize>>,
    count: int,
) -> bool {
    &&& forall|part: int| 0 <= part < count ==> joined.start <= (#[trigger] parts[part]).start
        && parts[part].start < parts[part].end && parts[part].end <= joined.end
    &&& forall|part: int, later: int| 0 <= part < later < count
        ==> (#[trigger] parts[part]).end <= (#[trigger] parts[later]).start
}

/// Whether parts can be joined to the columns `joined`.
pub(crate) open spec fn joinable(joined: Range<usize>, parts: Seq<Range<usize>>) -> bool {
    joined.start <= joined.end && parts_fit(joined, parts, parts.len() as int)
}

/// Column at which the first `count` parts end.
pub(crate) open spec fn part_boundary(
    joined: Range<usize>,
    parts: Seq<Range<usize>>,
    count: int,
) -> int {
    if count <= 0 { joined.start as int } else { parts[count - 1].end as int }
}

/// Number of columns that `step` adds.
pub(crate) open spec fn step_width(parts: Seq<Range<usize>>, step: JoinStep) -> int {
    match step {
        JoinStep::Gap { columns } => columns as int,
        JoinStep::Part { index } => parts[index as int].end - parts[index as int].start,
    }
}

/// Column at which step `count` starts: every step begins where the previous one ends.
pub(crate) open spec fn step_start(
    joined: Range<usize>,
    parts: Seq<Range<usize>>,
    steps: Seq<JoinStep>,
    count: int,
) -> int
    decreases count,
{
    if count <= 0 {
        joined.start as int
    } else {
        step_start(joined, parts, steps, count - 1) + step_width(parts, steps[count - 1])
    }
}

/// Number of parts among the first `count` steps.
pub(crate) open spec fn parts_before(steps: Seq<JoinStep>, count: int) -> int
    decreases count,
{
    if count <= 0 {
        0
    } else {
        parts_before(steps, count - 1) + if steps[count - 1] is Part { 1int } else { 0int }
    }
}

/// Whether a step stands at the right columns.
///
/// A part stands at its own columns, and parts keep their order. A gap reaches from the
/// end of the previous part to the start of the next one, or to the ends of `joined`.
pub(crate) open spec fn step_is_exact(
    joined: Range<usize>,
    parts: Seq<Range<usize>>,
    steps: Seq<JoinStep>,
    step: int,
) -> bool {
    let first = step_start(joined, parts, steps, step);
    let before = parts_before(steps, step);
    match steps[step] {
        JoinStep::Part { index } => {
            &&& index == before
            &&& index < parts.len()
            &&& parts[index as int].start == first
        },
        JoinStep::Gap { columns } => {
            &&& columns > 0
            &&& 0 <= before <= parts.len()
            &&& first == part_boundary(joined, parts, before)
            &&& first + columns == if before < parts.len() {
                parts[before].start as int
            } else {
                joined.end as int
            }
        },
    }
}

/// Positions and part counts depend only on the steps before them.
pub(crate) proof fn lemma_earlier_steps_stay(
    joined: Range<usize>,
    parts: Seq<Range<usize>>,
    steps: Seq<JoinStep>,
    added: JoinStep,
    count: int,
)
    requires
        0 <= count <= steps.len(),
    ensures
        step_start(joined, parts, steps.push(added), count)
            == step_start(joined, parts, steps, count),
        parts_before(steps.push(added), count) == parts_before(steps, count),
    decreases count,
{
    if count > 0 {
        lemma_earlier_steps_stay(joined, parts, steps, added, count - 1);
        assert(steps.push(added)[count - 1] == steps[count - 1]);
    }
}

/// Adding a step keeps all earlier ones exact and moves the end by the step's width.
pub(crate) proof fn lemma_push_step(
    joined: Range<usize>,
    parts: Seq<Range<usize>>,
    steps: Seq<JoinStep>,
    added: JoinStep,
)
    ensures
        step_start(joined, parts, steps.push(added), steps.len() as int)
            == step_start(joined, parts, steps, steps.len() as int),
        parts_before(steps.push(added), steps.len() as int)
            == parts_before(steps, steps.len() as int),
        step_start(joined, parts, steps.push(added), steps.len() as int + 1)
            == step_start(joined, parts, steps, steps.len() as int) + step_width(parts, added),
        parts_before(steps.push(added), steps.len() as int + 1)
            == parts_before(steps, steps.len() as int) + if added is Part { 1int } else { 0int },
        steps.push(added)[steps.len() as int] == added,
        forall|step: int| 0 <= step < steps.len() ==> (
            #[trigger] step_is_exact(joined, parts, steps.push(added), step)
                == step_is_exact(joined, parts, steps, step)),
{
    let longer = steps.push(added);
    lemma_earlier_steps_stay(joined, parts, steps, added, steps.len() as int);
    assert(longer[steps.len() as int] == added);
    assert forall|step: int| 0 <= step < steps.len() implies (
        #[trigger] step_is_exact(joined, parts, longer, step)
            == step_is_exact(joined, parts, steps, step)) by {
        lemma_earlier_steps_stay(joined, parts, steps, added, step);
        assert(longer[step] == steps[step]);
    }
}

/// No part has a column in a gap: reading zero there hides nothing.
pub(crate) proof fn lemma_gap_holds_no_part(
    joined: Range<usize>,
    parts: Seq<Range<usize>>,
    steps: Seq<JoinStep>,
    step: int,
    part: int,
    column: int,
)
    requires
        joinable(joined, parts),
        0 <= step < steps.len(),
        steps[step] is Gap,
        step_is_exact(joined, parts, steps, step),
        0 <= part < parts.len(),
        step_start(joined, parts, steps, step) <= column
            < step_start(joined, parts, steps, step) + step_width(parts, steps[step]),
    ensures
        !selects(parts[part], column),
{
    let before = parts_before(steps, step);
    if part < before {
        assert(parts[part].end <= parts[before - 1].end) by {
            if part < before - 1 {
                assert(parts[part].end <= parts[before - 1].start);
            }
        }
    } else if part > before {
        assert(parts[before].end <= parts[part].start);
    }
}

/// Every joined column lies in some step, and steps do not overlap.
pub(crate) proof fn lemma_step_of_column(
    joined: Range<usize>,
    parts: Seq<Range<usize>>,
    steps: Seq<JoinStep>,
    count: int,
    column: int,
) -> (step: int)
    requires
        0 <= count <= steps.len(),
        joined.start <= column < step_start(joined, parts, steps, count),
    ensures
        0 <= step < count,
        step_start(joined, parts, steps, step) <= column
            < step_start(joined, parts, steps, step + 1),
    decreases count,
{
    if step_start(joined, parts, steps, count - 1) <= column {
        count - 1
    } else {
        lemma_step_of_column(joined, parts, steps, count - 1, column)
    }
}

/// Product of the extents `shape[start..end]`.
pub(crate) open spec fn extent_product(shape: Seq<usize>, start: int, end: int) -> int
    decreases end - start,
{
    if start >= end { 1 } else { extent_product(shape, start, end - 1) * shape[end - 1] }
}

/// Row-major index of the element with coordinates `at[start..end]` in `shape[start..end]`.
pub(crate) open spec fn row_major_index(
    shape: Seq<usize>,
    at: Seq<int>,
    start: int,
    end: int,
) -> int
    decreases end - start,
{
    if start >= end {
        0
    } else {
        row_major_index(shape, at, start, end - 1) * shape[end - 1] + at[end - 1]
    }
}

/// `[outer, extent, inner]` has as many elements as the shape.
pub(crate) proof fn lemma_split_keeps_elements(shape: Seq<usize>, dimension: int, end: int)
    requires
        0 <= dimension < end <= shape.len(),
    ensures
        extent_product(shape, 0, dimension) * shape[dimension]
            * extent_product(shape, dimension + 1, end) == extent_product(shape, 0, end),
    decreases end,
{
    if dimension + 1 < end {
        lemma_split_keeps_elements(shape, dimension, end - 1);
        let front = extent_product(shape, 0, dimension) * shape[dimension];
        let inner = extent_product(shape, dimension + 1, end - 1);
        assert(front * (inner * shape[end - 1]) == (front * inner) * shape[end - 1])
            by (nonlinear_arith);
    } else {
        assert(extent_product(shape, dimension + 1, end) == 1);
        assert(extent_product(shape, 0, end)
            == extent_product(shape, 0, dimension) * shape[dimension]);
    }
}

/// An element keeps its row-major index: in `[outer, extent, inner]` its coordinates are the
/// index within the outer dimensions, `at[dimension]`, and the index within the inner ones.
pub(crate) proof fn lemma_split_keeps_order(
    shape: Seq<usize>,
    at: Seq<int>,
    dimension: int,
    end: int,
)
    requires
        0 <= dimension < end <= shape.len(),
    ensures
        row_major_index(shape, at, 0, end)
            == (row_major_index(shape, at, 0, dimension) * shape[dimension] + at[dimension])
                * extent_product(shape, dimension + 1, end)
                + row_major_index(shape, at, dimension + 1, end),
    decreases end,
{
    if dimension + 1 < end {
        lemma_split_keeps_order(shape, at, dimension, end - 1);
        let front = row_major_index(shape, at, 0, dimension) * shape[dimension] + at[dimension];
        let inner = extent_product(shape, dimension + 1, end - 1);
        let rest = row_major_index(shape, at, dimension + 1, end - 1);
        let extent = shape[end - 1] as int;
        assert((front * inner + rest) * extent == front * (inner * extent) + rest * extent)
            by (nonlinear_arith);
    } else {
        assert(extent_product(shape, dimension + 1, end) == 1);
        assert(row_major_index(shape, at, dimension + 1, end) == 0);
        assert(row_major_index(shape, at, 0, end)
            == row_major_index(shape, at, 0, dimension) * shape[dimension] + at[dimension]);
    }
}

} // verus!

#[cfg(test)]
#[path = "window_tests.rs"]
mod tests;
