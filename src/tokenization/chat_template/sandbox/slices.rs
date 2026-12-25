//! Which items a slice selects, as arithmetic on indices.
//!
//! `values[start:stop:step]` selects the indices of an arithmetic progression.
//! A slice of a slice, or a reversed slice, selects a progression of the
//! original list again, so the sandbox can represent every one of them as one
//! view of one list ([`Selection`]). MiniJinja instead wraps a view around a
//! view, and a loop such as `{% set x = x[1:] %}` then builds a chain whose
//! destruction overflows the native stack.
//!
//! # Semantics
//!
//! The selected indices are exactly MiniJinja 2.19's, which differ from
//! Python's for some negative steps. Let `n` be the length, and let `at(p)` be
//! `p`, or `n + p` for a negative `p`, clamped to `0..=n`.
//!
//! - `step > 0`: `at(start) + k * step` below `at(stop)`, where an omitted
//!   `start` is 0 and an omitted `stop` is `n`;
//! - `step < 0`: `min(at(start), n - 1) - k * |step|` above `at(stop)`, or
//!   down to and including 0 when `at(stop)` is 0 or omitted. (Python excludes
//!   index 0 when `stop` resolves to it.) The empty list has no items; there
//!   MiniJinja's own arithmetic panics.
//!
//! The characters of a string are selected in the same way.
//!
//! # Verified behavior
//!
//! `verus/tokenization.rs` checks every function here in place: [`select`]
//! returns exactly the progressions above (`forward`, `backward`), all of them
//! below the length and as many as there are; [`select_unsized`] does the same
//! for an iterable that cannot tell its length; [`within`] composes two
//! selections item by item; [`reversed`] selects every index once, last to
//! first; and [`position`] returns the `k`-th index without overflow.
//! [`falling_count`] and [`falling_item`] give exactly the items of a `range`
//! with a negative step.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// The indices `first`, `first ± stride`, `first ± 2 * stride`, ..., `count` of them.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Selection {
    /// The first index.
    pub(crate) first: usize,
    /// Distance between neighbors.
    pub(crate) stride: usize,
    /// Whether the indices fall.
    pub(crate) descending: bool,
    /// Number of indices.
    pub(crate) count: usize,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The `k`-th index of `selection`.
pub(crate) open spec fn index_at(selection: Selection, k: int) -> int {
    if selection.descending {
        selection.first - k * selection.stride
    } else {
        selection.first + k * selection.stride
    }
}

/// Whether every selected index is below `length`.
pub(crate) open spec fn selects_below(selection: Selection, length: int) -> bool {
    forall|k: int| 0 <= k < selection.count ==> 0 <= #[trigger] index_at(selection, k) < length
}

/// A bound counted from the end if negative, clamped to `0..=length`.
pub(crate) open spec fn resolved(position: int, length: int) -> int {
    let index = if position >= 0 {
        position
    } else {
        length + position
    };
    if index < 0 {
        0
    } else if index > length {
        length
    } else {
        index
    }
}

/// The index a slice with a positive step starts at.
pub(crate) open spec fn forward_start(start: Option<i64>, length: int) -> int {
    match start {
        Some(start) => resolved(start as int, length),
        None => 0,
    }
}

/// The first index past a slice with a positive step.
pub(crate) open spec fn forward_stop(stop: Option<i64>, length: int) -> int {
    match stop {
        Some(stop) => resolved(stop as int, length),
        None => length,
    }
}

/// The index a slice of a list that is not empty starts at with a negative step.
pub(crate) open spec fn backward_start(start: Option<i64>, length: int) -> int {
    let start = match start {
        Some(start) => resolved(start as int, length),
        None => length,
    };
    if start < length {
        start
    } else {
        length - 1
    }
}

/// The lowest index a slice with a negative step may select.
pub(crate) open spec fn backward_stop(stop: Option<i64>, length: int) -> int {
    let stop = match stop {
        Some(stop) => resolved(stop as int, length),
        None => 0,
    };
    if stop > 0 {
        stop + 1
    } else {
        0
    }
}

/// A bound counted from the start, where one counted from the end is 0.
pub(crate) open spec fn from_start(position: Option<i64>) -> int {
    match position {
        Some(position) => if position > 0 {
            position as int
        } else {
            0
        },
        None => 0,
    }
}

/// `selection` is `start`, `start + step`, ... up to, not including, `stop`.
pub(crate) open spec fn forward(selection: Selection, start: int, stop: int, step: int) -> bool {
    &&& forall|k: int|
        0 <= k < selection.count ==> #[trigger] index_at(selection, k) == start + k * step
            && start + k * step < stop
    &&& start + selection.count * step >= stop
}

/// `selection` is `start`, `start - step`, ... down to and including `lowest`.
pub(crate) open spec fn backward(selection: Selection, start: int, lowest: int, step: int) -> bool {
    &&& forall|k: int|
        0 <= k < selection.count ==> #[trigger] index_at(selection, k) == start - k * step
            && start - k * step >= lowest
    &&& start - selection.count * step < lowest
}

/// The steps that fit between two indices: `count - 1 = (distance / stride)`.
proof fn lemma_steps(distance: int, stride: int)
    requires
        distance >= 0,
        stride > 0,
    ensures
        distance / stride >= 0,
        distance / stride <= distance,
        forall|k: int| 0 <= k <= distance / stride ==> 0 <= #[trigger] (k * stride) <= distance,
        (distance / stride + 1) * stride > distance,
{
    let steps = distance / stride;
    assert(steps >= 0 && steps * stride <= distance && (steps + 1) * stride > distance && steps
        <= distance) by (nonlinear_arith)
        requires
            distance >= 0,
            stride > 0,
            steps == distance / stride,
    ;
    assert forall|k: int| 0 <= k <= steps implies 0 <= #[trigger] (k * stride) <= distance by {
        assert(0 <= k * stride <= steps * stride) by (nonlinear_arith)
            requires
                0 <= k <= steps,
                stride > 0,
        ;
    }
}

} // verus!

/// `position`, counted from the end of `length` items if negative, clamped to `0..=length`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(index =>
    requires
        length < i64::MAX,
    ensures
        index == resolved(position as int, length as int),
))]
fn resolve(position: i64, length: usize) -> usize {
    let items = length as i64;
    if position >= items {
        length
    } else if position >= 0 {
        position as usize
    } else if items + position > 0 {
        (items + position) as usize
    } else {
        0
    }
}

/// The indices `first`, `first + stride`, ... below `end`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(selection =>
    requires
        stride > 0,
    ensures
        selection.stride == stride,
        !selection.descending,
        first >= end ==> selection.count == 0,
        forward(selection, first as int, end as int, stride as int),
))]
fn rising(first: usize, end: usize, stride: usize) -> Selection {
    let count = if first < end {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_steps(end - first - 1, stride as int);
        }
        (end - first - 1) / stride + 1
    } else {
        0
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(0 * stride == 0) by (nonlinear_arith);
    }
    Selection {
        first,
        stride,
        descending: false,
        count,
    }
}

/// The indices `first`, `first - stride`, ... down to and including `lowest`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(selection =>
    requires
        stride > 0,
        first < usize::MAX,
    ensures
        selection.stride == stride,
        backward(selection, first as int, lowest as int, stride as int),
))]
fn falling(first: usize, lowest: usize, stride: usize) -> Selection {
    let count = if first >= lowest {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_steps(first - lowest, stride as int);
        }
        (first - lowest) / stride + 1
    } else {
        0
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(0 * stride == 0) by (nonlinear_arith);
    }
    Selection {
        first,
        stride,
        descending: true,
        count,
    }
}

/// The items `[start:stop:step]` selects from `length` items.
///
/// `length` is below `i64::MAX` and `usize::MAX`, as the length of every
/// allocated list is, and `step` is not zero. Verified: exactly the
/// progression in the module documentation.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(selection =>
    requires
        length < i64::MAX,
        length < usize::MAX,
        step != 0,
    ensures
        selects_below(selection, length as int),
        selection.stride >= 1,
        length == 0 ==> selection.count == 0,
        length > 0 && step > 0 ==> forward(
            selection,
            forward_start(start, length as int),
            forward_stop(stop, length as int),
            step as int,
        ),
        length > 0 && step < 0 ==> backward(
            selection,
            backward_start(start, length as int),
            backward_stop(stop, length as int),
            -step,
        ),
))]
pub(crate) fn select(length: usize, start: Option<i64>, stop: Option<i64>, step: i64) -> Selection {
    if length == 0 {
        return rising(0, 0, 1);
    }
    if step > 0 {
        let first = match start {
            Some(start) => resolve(start, length),
            None => 0,
        };
        let end = match stop {
            Some(stop) => resolve(stop, length),
            None => length,
        };
        // A step past the length selects the first item only, as the length does.
        let stride = if step as u64 > length as u64 {
            length
        } else {
            step as usize
        };
        let selection = rising(first, end, stride);
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_long_rise(selection, first as int, end as int, stride as int, step as int);
        }
        selection
    } else {
        let first = match start {
            Some(start) => resolve(start, length).min(length - 1),
            None => length - 1,
        };
        let stop = match stop {
            Some(stop) => resolve(stop, length),
            None => 0,
        };
        let lowest = if stop > 0 { stop + 1 } else { 0 };
        let stride = if step < -(length as i64) {
            length
        } else {
            (-step) as usize
        };
        let selection = falling(first, lowest, stride);
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_long_fall(selection, first as int, lowest as int, stride as int, -step);
        }
        selection
    }
}

/// A number of items as large as `number`, or the largest one the platform has.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(items =>
    ensures
        number <= 0 ==> items == 0,
        0 < number <= usize::MAX ==> items == number,
        number > usize::MAX ==> items == usize::MAX,
))]
fn items_up_to(number: i64) -> usize {
    if number <= 0 {
        0
    } else if number as u64 > usize::MAX as u64 {
        usize::MAX
    } else {
        number as usize
    }
}

/// The items `[start:stop:step]` with a positive `step` selects from an iterable of unknown length.
///
/// MiniJinja counts such an iterable as empty when it resolves a bound that is
/// relative to the end, so an omitted or negative `stop` selects nothing. An
/// iterable shorter than `stop` has only the first of these indices. Verified:
/// exactly that progression, on platforms with 64-bit indices.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(selection =>
    requires
        step > 0,
    ensures
        selection.stride >= 1,
        !selection.descending,
        usize::MAX >= i64::MAX ==> forward(
            selection,
            from_start(start),
            from_start(stop),
            step as int,
        ),
))]
pub(crate) fn select_unsized(start: Option<i64>, stop: Option<i64>, step: i64) -> Selection {
    let first = match start {
        Some(start) => items_up_to(start),
        None => 0,
    };
    let end = match stop {
        Some(stop) => items_up_to(stop),
        None => 0,
    };
    rising(first, end, items_up_to(step))
}

#[cfg(verus_keep_ghost)]
verus! {

/// A step at least as long as the whole range selects what any longer one does.
proof fn lemma_long_rise(selection: Selection, start: int, stop: int, stride: int, step: int)
    requires
        forward(selection, start, stop, stride),
        0 < stride <= step,
        stride == step || stride >= stop - start,
    ensures
        forward(selection, start, stop, step),
{
    if stride != step {
        assert(0 * stride == 0 && 0 * step == 0 && 1 * stride == stride && 1 * step == step)
            by (nonlinear_arith);
        if selection.count >= 2 {
            assert(index_at(selection, 1) == start + 1 * stride);
        }
    }
}

/// See [`lemma_long_rise`], for falling indices.
proof fn lemma_long_fall(selection: Selection, start: int, lowest: int, stride: int, step: int)
    requires
        backward(selection, start, lowest, stride),
        0 < stride <= step,
        stride == step || stride > start - lowest,
    ensures
        backward(selection, start, lowest, step),
{
    if stride != step {
        assert(0 * stride == 0 && 0 * step == 0 && 1 * stride == stride && 1 * step == step)
            by (nonlinear_arith);
        if selection.count >= 2 {
            assert(index_at(selection, 1) == start - 1 * stride);
        }
    }
}

} // verus!

/// All of `length` items, first to last.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(selection =>
    ensures
        selection.count == length,
        selects_below(selection, length as int),
        forall|k: int| #[trigger] index_at(selection, k) == k,
))]
pub(crate) fn everything(length: usize) -> Selection {
    Selection {
        first: 0,
        stride: 1,
        descending: false,
        count: length,
    }
}

/// All of `length` items, last to first.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(selection =>
    ensures
        selection.count == length,
        selects_below(selection, length as int),
        length > 0 ==> forall|k: int| #[trigger] index_at(selection, k) == length - 1 - k,
))]
pub(crate) fn reversed(length: usize) -> Selection {
    Selection {
        first: length.saturating_sub(1),
        stride: 1,
        descending: true,
        count: length,
    }
}

/// The `k`-th index of `selection`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(index =>
    requires
        k < selection.count,
        selects_below(selection, usize::MAX as int),
    ensures
        index == index_at(selection, k as int),
))]
pub(crate) fn position(selection: Selection, k: usize) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(0 <= index_at(selection, k as int) < usize::MAX);
        assert(0 <= k * selection.stride) by (nonlinear_arith);
    }
    if selection.descending {
        selection.first - k * selection.stride
    } else {
        selection.first + k * selection.stride
    }
}

/// The items `inner` selects from the items `outer` selects, as one selection.
///
/// Verified: the `k`-th index is `outer`'s index at `inner`'s `k`-th.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(both =>
    requires
        selects_below(outer, usize::MAX as int),
        selects_below(inner, outer.count as int),
    ensures
        both.count == inner.count,
        forall|k: int| 0 <= k < both.count ==> #[trigger] index_at(both, k) == index_at(
            outer,
            index_at(inner, k),
        ),
        forall|length: int| #[trigger] selects_below(outer, length) ==> selects_below(both, length),
))]
pub(crate) fn within(outer: Selection, inner: Selection) -> Selection {
    let descending = outer.descending != inner.descending;
    if inner.count == 0 {
        return Selection {
            first: 0,
            stride: 1,
            descending,
            count: 0,
        };
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(0 <= index_at(inner, 0) < outer.count);
        assert(0 * inner.stride == 0) by (nonlinear_arith);
    }
    let first = position(outer, inner.first);
    // One item has no neighbors, whose distance could overflow.
    let stride = if inner.count == 1 {
        1
    } else {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_strides(outer, inner);
        }
        outer.stride * inner.stride
    };
    let both = Selection {
        first,
        stride,
        descending,
        count: inner.count,
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|k: int| 0 <= k < both.count implies #[trigger] index_at(both, k) == index_at(
            outer,
            index_at(inner, k),
        ) by {
            let (a, b, f) = (outer.stride as int, inner.stride as int, inner.first as int);
            if inner.count == 1 {
                assert(k == 0);
                assert(0 * both.stride == 0 && 0 * b == 0) by (nonlinear_arith);
            } else {
                assert((f + k * b) * a == f * a + k * (a * b)) by (nonlinear_arith);
                assert((f - k * b) * a == f * a - k * (a * b)) by (nonlinear_arith);
            }
        }
        assert forall|length: int| #[trigger] selects_below(outer, length) implies selects_below(
            both,
            length,
        ) by {
            assert forall|k: int| 0 <= k < both.count implies 0 <= #[trigger] index_at(both, k)
                < length by {
                assert(0 <= index_at(inner, k) < outer.count);
                assert(0 <= index_at(outer, index_at(inner, k)) < length);
            }
        }
    }
    both
}

/// Number of items of `range(start, end, -step)`, which falls from `start` and stays above `end`.
///
/// Verified: that many items `start - k * step` lie above `end`, and the next
/// one does not. MiniJinja adds the distance and the step before it divides,
/// which overflows for numbers near the ends of the integers.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
    requires
        step > 0,
    ensures
        forall|k: int| 0 <= k < count ==> start - #[trigger] (k * step) > end,
        start - count * step <= end,
))]
pub(crate) fn falling_count(start: i64, end: i64, step: u64) -> u64 {
    if start <= end {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(0 * step == 0) by (nonlinear_arith);
        }
        return 0;
    }
    let distance = (start as i128 - end as i128) as u64;
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_steps(distance - 1, step as int);
    }
    (distance - 1) / step + 1
}

/// The item of such a range that `k` others precede.
///
/// Verified: exactly `start - k * step`, if that is an integer of 64 bits.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(item =>
    requires
        start - k * step >= i64::MIN,
    ensures
        item == start - k * step,
))]
pub(crate) fn falling_item(start: i64, step: u64, k: u64) -> i64 {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(0 <= k * step) by (nonlinear_arith);
    }
    (start as i128 - k as i128 * step as i128) as i64
}

#[cfg(verus_keep_ghost)]
verus! {

/// The strides of two composed selections with neighbors have a product that fits.
proof fn lemma_strides(outer: Selection, inner: Selection)
    requires
        selects_below(outer, usize::MAX as int),
        selects_below(inner, outer.count as int),
        inner.count >= 2,
    ensures
        outer.stride * inner.stride <= usize::MAX,
{
    let (a, b) = (outer.stride as int, inner.stride as int);
    let (near, far) = (index_at(inner, 0), index_at(inner, 1));
    assert(0 * b == 0 && 1 * b == b) by (nonlinear_arith);
    // Both neighbors are items of the outer selection, `a * b` apart.
    assert(0 <= near < outer.count && 0 <= far < outer.count);
    assert(0 <= index_at(outer, near) < usize::MAX);
    assert(0 <= index_at(outer, far) < usize::MAX);
    assert((near + b) * a == near * a + a * b) by (nonlinear_arith);
    assert((near - b) * a == near * a - a * b) by (nonlinear_arith);
}

} // verus!

#[cfg(test)]
#[path = "slices_tests.rs"]
mod tests;
