//! What one action covers: its columns of a sequence, its block of one activation, and
//! its part of a donor.
//!
//! A selection names ranges on some axes of an activation. Within a generation one of
//! those axes grows: a pass holds only the columns `[first, first + extent)` of the
//! token axis, and an attention matrix holds the keys that exist so far. Every pass
//! therefore works on the block
//!
//! ```text
//! block = { at : 0 ≤ at[d] < shape[d] and, on every axis d,
//!           first(d) + at[d] ∈ selected(d)   if the axis grows
//!           at[d] ∈ selected(d)              otherwise (all of it if not selected) }
//! ```
//!
//! and a replacement, whose first token stands for the first selected column, supplies
//! the elements `first + at − selected.start` for it. This module holds that logic free
//! of Burn types, so that Verus checks these exact bodies through `verus/experiment.rs`
//! (see `verus/README.md`).
//!
//! # Verified properties
//!
//! - [`covered_columns`] decides exactly which selections a planned sequence can serve, and
//!   covers all columns that the hooked passes compute when nothing is selected.
//! - [`pass_block`] finds exactly the selected elements of an activation: an element lies in
//!   the block if and only if the action selects it on every axis
//!   (`lemma_block_is_the_selection`). It reports a pass without any of them, and a
//!   selection that no activation of this shape can hold.
//! - [`donor_range`] is as long as the part of the pass that it replaces and lies inside the
//!   donor if and only if the donor is accepted. The element that a pass takes for a column
//!   is the one that a capture of the same selection stores for it, so replaying a capture
//!   gives every token its own values back (`lemma_replay_returns_each_column`).
//! - Consecutive passes hold every column between the first and the last one, each exactly
//!   once (`lemma_one_pass_holds_each_column`).

use core::ops::Range;

use super::{
    selection::ResolvedSlice,
    window::{OPEN_END, close_range, is_plannable, window_part},
};

#[cfg(verus_keep_ghost)]
use super::{
    selection::slice_well_formed,
    window::{selection_end, selects},
};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Why a planned sequence cannot serve an action.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CoverFault {
    /// The selection reaches beyond the planned columns.
    Beyond,
    /// The selection starts among columns that were cached before the first hooked pass.
    Cached,
    /// A replacement does not say whether it starts at the first column of the text or at
    /// the first one after the cache.
    Unplaced,
}

/// Returns the columns that an action covers in a sequence of which `start` columns are cached.
///
/// `selected` is the action's own selection, `limit` the planned number of columns, and
/// `donor` tells whether the action brings values for the columns. An action without a
/// selection covers the columns that hooked passes compute.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(covered =>
    requires
        start <= limit,
    ensures
        match covered {
            Ok(columns) => {
                &&& start <= columns.start
                &&& selection_end(columns, limit as int) <= limit
                &&& match selected {
                    Some(selected) => columns == *selected,
                    None => columns.start == start && columns.end == OPEN_END
                        && (donor ==> start == 0),
                }
            },
            Err(CoverFault::Beyond) => selected matches Some(selected)
                && !(selected.start < selection_end(*selected, limit as int) <= limit)
                && !(selected.end == OPEN_END && selected.start == limit),
            Err(CoverFault::Cached) => selected matches Some(selected) && selected.start < start,
            Err(CoverFault::Unplaced) => selected is None && donor && start > 0,
        },
))]
pub(crate) fn covered_columns(
    selected: Option<&Range<usize>>,
    start: usize,
    limit: usize,
    donor: bool,
) -> Result<Range<usize>, CoverFault> {
    match selected {
        Some(selected) => {
            if !is_plannable(selected, limit) {
                Err(CoverFault::Beyond)
            } else if selected.start < start {
                Err(CoverFault::Cached)
            } else {
                Ok(selected.start..selected.end)
            }
        }
        None => {
            if donor && start > 0 {
                Err(CoverFault::Unplaced)
            } else {
                Ok(start..OPEN_END)
            }
        }
    }
}

/// An axis of an activation that grows with the sequence, so that one pass holds a part of it.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct GrowingAxis {
    /// Dimension of the activation.
    pub(crate) dimension: usize,
    /// Selected columns of the sequence.
    pub(crate) selected: Range<usize>,
    /// Column that index 0 of this dimension stands for.
    pub(crate) first: usize,
}

/// The elements of one emitted activation that an action selects.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PassBlock {
    /// One range per dimension.
    pub(crate) ranges: Vec<Range<usize>>,
    /// Number of selected indices of every dimension; zero on axes that grow, where the
    /// parts of several passes add up.
    pub(crate) extents: Vec<usize>,
    /// Whether the pass holds any selected element; otherwise `ranges` has no meaning.
    pub(crate) present: bool,
    /// Whether the block is the complete activation.
    pub(crate) whole: bool,
}

/// Finds the block of an activation shaped `shape` that an action selects.
///
/// `slices` are the ranges that the action selects on single axes, checked by
/// [`first_ill_formed_slice`](super::selection::first_ill_formed_slice), and `growing` the
/// axes of which the pass holds only a part. Other axes must contain their complete
/// selection in every pass; `Err(i)` names the first slice that does not fit.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(block =>
    requires
        forall|slice: int| 0 <= slice < slices.len()
            ==> #[trigger] slice_well_formed(slices@, slice),
        forall|axis: int| 0 <= axis < growing.len()
            ==> (#[trigger] growing@[axis]).dimension < shape.len(),
    ensures
        match block {
            Err(index) => {
                &&& index < slices.len()
                &&& !fits_every_pass(shape@, slices@[index as int], growing@)
                &&& forall|earlier: int| 0 <= earlier < index
                    ==> #[trigger] fits_every_pass(shape@, slices@[earlier], growing@)
            },
            Ok(block) => {
                &&& block.ranges.len() == shape.len()
                &&& block.extents.len() == shape.len()
                &&& forall|dimension: int| 0 <= dimension < shape.len()
                    ==> #[trigger] range_holds(
                        block.ranges@[dimension],
                        shape@,
                        slices@,
                        growing@,
                        dimension,
                        block.present,
                    )
                &&& forall|dimension: int| 0 <= dimension < shape.len()
                    ==> #[trigger] block.extents@[dimension] == if grows(growing@, dimension) {
                        0
                    } else {
                        block.ranges@[dimension].end - block.ranges@[dimension].start
                    }
                &&& block.present || misses(shape@, slices@, growing@, shape.len() as int)
                &&& block.whole == are_all(block.ranges@, shape@)
            },
        },
))]
pub(crate) fn pass_block(
    shape: &[usize],
    slices: &[ResolvedSlice],
    growing: &[GrowingAxis],
) -> Result<PassBlock, usize> {
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= index <= slices.len(),
            forall|earlier: int| 0 <= earlier < index
                ==> #[trigger] fits_every_pass(shape@, slices@[earlier], growing@),
        decreases slices.len() - index,
    ))]
    while index < slices.len() {
        let slice = &slices[index];
        if growing_axis(growing, slice.dimension).is_none() {
            if slice.dimension >= shape.len() {
                return Err(index);
            }
            let range = close_range(&slice.range, shape[slice.dimension]);
            if range.start >= range.end || range.end > shape[slice.dimension] {
                return Err(index);
            }
        }
        index += 1;
    }
    let mut ranges: Vec<Range<usize>> = Vec::new();
    let mut extents: Vec<usize> = Vec::new();
    let mut present = true;
    let mut whole = true;
    let mut dimension = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= dimension <= shape.len(),
            ranges.len() == dimension,
            extents.len() == dimension,
            forall|slice: int| 0 <= slice < slices.len()
                ==> #[trigger] slice_well_formed(slices@, slice),
            forall|slice: int| 0 <= slice < slices.len()
                ==> #[trigger] fits_every_pass(shape@, slices@[slice], growing@),
            forall|done: int| 0 <= done < dimension
                ==> #[trigger] range_holds(ranges@[done], shape@, slices@, growing@, done, present),
            forall|done: int| 0 <= done < dimension
                ==> #[trigger] extents@[done] == if grows(growing@, done) {
                    0
                } else {
                    ranges@[done].end - ranges@[done].start
                },
            present || misses(shape@, slices@, growing@, dimension as int),
            whole == are_all(ranges@, shape@),
        decreases shape.len() - dimension,
    ))]
    while dimension < shape.len() {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost earlier = ranges@;
            let ghost was_present = present;
        }
        let extent = shape[dimension];
        let range = match growing_axis(growing, dimension) {
            Some(axis) => {
                extents.push(0);
                let part = window_part(&growing[axis].selected, growing[axis].first, extent);
                #[cfg(verus_keep_ghost)]
                proof! {
                    lemma_window_part_is_picked(
                        shape@,
                        slices@,
                        growing@,
                        dimension as int,
                        axis as int,
                        part,
                    );
                }
                match part {
                    Some(part) => part,
                    None => {
                        present = false;
                        0..0
                    }
                }
            }
            None => {
                let range = sliced_range(slices, dimension, extent);
                #[cfg(verus_keep_ghost)]
                proof! {
                    lemma_sliced_range_is_picked(
                        shape@,
                        slices@,
                        growing@,
                        dimension as int,
                        range,
                    );
                }
                extents.push(range.end - range.start);
                range
            }
        };
        if range.start != 0 || range.end != extent {
            whole = false;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_push_range(earlier, shape@, range);
            assert forall|done: int| 0 <= done < dimension
                implies #[trigger] range_holds(
                    earlier[done],
                    shape@,
                    slices@,
                    growing@,
                    done,
                    present,
                ) by {
                assert(range_holds(earlier[done], shape@, slices@, growing@, done, was_present));
            }
            if !present && !was_present {
                let done = choose|done: int| 0 <= done < dimension
                    && #[trigger] picks_nothing(shape@, slices@, growing@, done);
                assert(picks_nothing(shape@, slices@, growing@, done));
            }
        }
        ranges.push(range);
        dimension += 1;
    }
    Ok(PassBlock {
        ranges,
        extents,
        present,
        whole,
    })
}

/// Returns the index of the growing axis at `dimension`, if there is one.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(found =>
    ensures
        match found {
            Some(axis) => first_growing(growing@, dimension as int, axis as int),
            None => !grows(growing@, dimension as int),
        },
))]
fn growing_axis(growing: &[GrowingAxis], dimension: usize) -> Option<usize> {
    let mut axis = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= axis <= growing.len(),
            forall|earlier: int| 0 <= earlier < axis
                ==> (#[trigger] growing@[earlier]).dimension != dimension,
        decreases growing.len() - axis,
    ))]
    while axis < growing.len() {
        if growing[axis].dimension == dimension {
            return Some(axis);
        }
        axis += 1;
    }
    None
}

/// Returns the range that the slices select on `dimension`, or all of `0..extent`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(range =>
    requires
        forall|slice: int| 0 <= slice < slices.len()
            ==> #[trigger] slice_well_formed(slices@, slice),
    ensures
        forall|slice: int| 0 <= slice < slices.len()
            && (#[trigger] slices@[slice]).dimension == dimension
            ==> range == closed(slices@[slice].range, extent),
        !is_sliced(slices@, dimension as int) ==> is_all(range, extent),
))]
fn sliced_range(slices: &[ResolvedSlice], dimension: usize, extent: usize) -> Range<usize> {
    let mut slice = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= slice <= slices.len(),
            forall|slice: int| 0 <= slice < slices.len()
                ==> #[trigger] slice_well_formed(slices@, slice),
            forall|earlier: int| 0 <= earlier < slice
                ==> (#[trigger] slices@[earlier]).dimension != dimension,
        decreases slices.len() - slice,
    ))]
    while slice < slices.len() {
        if slices[slice].dimension == dimension {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert forall|other: int| 0 <= other < slices.len()
                    && (#[trigger] slices@[other]).dimension == dimension
                    implies other == slice by {
                    assert(slice_well_formed(slices@, other));
                }
            }
            return close_range(&slices[slice].range, extent);
        }
        slice += 1;
    }
    0..extent
}

/// Returns the elements of a donor that replace what one pass holds, and whether the donor has them.
///
/// `selected` are the columns that the donor stands for, `first` is the column of the
/// activation's index 0, `held` the nonempty part of the activation to replace, and
/// `extent` the donor's extent. A donor for a closed selection must cover it exactly; one
/// for an open selection may be longer than the sequence turns out to be.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(part =>
    requires
        held.start < held.end,
        first + held.end <= usize::MAX,
        selected.start <= first + held.start,
    ensures
        part.0.start == first + held.start - selected.start,
        part.0.end == first + held.end - selected.start,
        part.1 == (part.0.end <= extent
            && (selected.end == OPEN_END || extent == selected.end - selected.start)),
))]
pub(crate) fn donor_range(
    selected: &Range<usize>,
    first: usize,
    held: &Range<usize>,
    extent: usize,
) -> (Range<usize>, bool) {
    let start = first + held.start - selected.start;
    let end = first + held.end - selected.start;
    let complete = selected.end == OPEN_END
        || selected.start <= selected.end && extent == selected.end - selected.start;
    (start..end, complete && end <= extent)
}

#[cfg(verus_keep_ghost)]
verus! {

/// A range whose open end, if it has one, is replaced by `extent`.
pub(crate) open spec fn closed(range: Range<usize>, extent: usize) -> Range<usize> {
    if range.end == OPEN_END { range.start..extent } else { range }
}

/// Whether `range` is all of `0..extent`.
pub(crate) open spec fn is_all(range: Range<usize>, extent: usize) -> bool {
    range.start == 0 && range.end == extent
}

/// Whether `axis` is the first growing axis at `dimension`.
pub(crate) open spec fn first_growing(
    growing: Seq<GrowingAxis>,
    dimension: int,
    axis: int,
) -> bool {
    &&& 0 <= axis < growing.len()
    &&& growing[axis].dimension == dimension
    &&& forall|earlier: int| 0 <= earlier < axis
        ==> (#[trigger] growing[earlier]).dimension != dimension
}

/// Whether `dimension` grows with the sequence.
pub(crate) open spec fn grows(growing: Seq<GrowingAxis>, dimension: int) -> bool {
    exists|axis: int| 0 <= axis < growing.len()
        && (#[trigger] growing[axis]).dimension == dimension
}

/// Whether some slice selects a range on `dimension`.
pub(crate) open spec fn is_sliced(slices: Seq<ResolvedSlice>, dimension: int) -> bool {
    exists|slice: int| 0 <= slice < slices.len()
        && (#[trigger] slices[slice]).dimension == dimension
}

/// Whether an activation of this shape holds all that one slice selects on an axis that does
/// not grow. A slice on a growing axis fits every activation.
pub(crate) open spec fn fits_every_pass(
    shape: Seq<usize>,
    slice: ResolvedSlice,
    growing: Seq<GrowingAxis>,
) -> bool {
    grows(growing, slice.dimension as int) || {
        &&& slice.dimension < shape.len()
        &&& slice.range.start < closed(slice.range, shape[slice.dimension as int]).end
        &&& closed(slice.range, shape[slice.dimension as int]).end <= shape[slice.dimension as int]
    }
}

/// Whether the action selects index `index` of `dimension`.
///
/// On a growing axis the index stands for the column `first + index`; elsewhere every slice
/// of the dimension must contain it.
pub(crate) open spec fn picks(
    shape: Seq<usize>,
    slices: Seq<ResolvedSlice>,
    growing: Seq<GrowingAxis>,
    dimension: int,
    index: int,
) -> bool {
    if grows(growing, dimension) {
        forall|axis: int| #[trigger] first_growing(growing, dimension, axis)
            ==> selects(growing[axis].selected, growing[axis].first + index)
    } else {
        forall|slice: int| 0 <= slice < slices.len()
            && (#[trigger] slices[slice]).dimension == dimension
            ==> selects(closed(slices[slice].range, shape[dimension]), index)
    }
}

/// Whether the action selects no index of `dimension` in an activation of this shape.
pub(crate) open spec fn picks_nothing(
    shape: Seq<usize>,
    slices: Seq<ResolvedSlice>,
    growing: Seq<GrowingAxis>,
    dimension: int,
) -> bool {
    forall|index: int| 0 <= index < shape[dimension]
        ==> !#[trigger] picks(shape, slices, growing, dimension, index)
}

/// Whether the action selects nothing on one of the first `count` dimensions.
pub(crate) open spec fn misses(
    shape: Seq<usize>,
    slices: Seq<ResolvedSlice>,
    growing: Seq<GrowingAxis>,
    count: int,
) -> bool {
    exists|dimension: int| 0 <= dimension < count
        && #[trigger] picks_nothing(shape, slices, growing, dimension)
}

/// Whether every range is all of its dimension.
pub(crate) open spec fn are_all(ranges: Seq<Range<usize>>, shape: Seq<usize>) -> bool {
    forall|dimension: int| 0 <= dimension < ranges.len()
        ==> is_all(#[trigger] ranges[dimension], shape[dimension])
}

/// One more range keeps the property of [`are_all`] if and only if it is all of its dimension.
pub(crate) proof fn lemma_push_range(
    ranges: Seq<Range<usize>>,
    shape: Seq<usize>,
    range: Range<usize>,
)
    ensures
        are_all(ranges.push(range), shape)
            == (are_all(ranges, shape) && is_all(range, shape[ranges.len() as int])),
{
    let longer = ranges.push(range);
    assert(longer[ranges.len() as int] == range);
    assert forall|dimension: int| 0 <= dimension < ranges.len()
        implies #[trigger] ranges[dimension] == longer[dimension] by {}
    if are_all(longer, shape) {
        assert forall|dimension: int| 0 <= dimension < ranges.len()
            implies is_all(#[trigger] ranges[dimension], shape[dimension]) by {
            assert(is_all(longer[dimension], shape[dimension]));
        }
    }
    if are_all(ranges, shape) && is_all(range, shape[ranges.len() as int]) {
        assert forall|dimension: int| 0 <= dimension < longer.len()
            implies is_all(#[trigger] longer[dimension], shape[dimension]) by {
            if dimension < ranges.len() {
                assert(is_all(ranges[dimension], shape[dimension]));
            }
        }
    }
}

/// The part of a pass on a growing axis holds exactly the indices that the action selects.
pub(crate) proof fn lemma_window_part_is_picked(
    shape: Seq<usize>,
    slices: Seq<ResolvedSlice>,
    growing: Seq<GrowingAxis>,
    dimension: int,
    axis: int,
    part: Option<Range<usize>>,
)
    requires
        0 <= dimension < shape.len(),
        first_growing(growing, dimension, axis),
        match part {
            Some(part) => {
                &&& part.start < part.end <= shape[dimension]
                &&& forall|column: int|
                    growing[axis].first <= column < growing[axis].first + shape[dimension] ==> (
                        #[trigger] selects(growing[axis].selected, column)
                            <==> growing[axis].first + part.start <= column
                                < growing[axis].first + part.end)
            },
            None => forall|column: int|
                growing[axis].first <= column < growing[axis].first + shape[dimension]
                    ==> !#[trigger] selects(growing[axis].selected, column),
        },
    ensures
        grows(growing, dimension),
        match part {
            Some(part) => range_holds(part, shape, slices, growing, dimension, true),
            None => picks_nothing(shape, slices, growing, dimension),
        },
{
    assert(growing[axis].dimension == dimension);
    assert forall|index: int| 0 <= index < shape[dimension] implies (
        #[trigger] picks(shape, slices, growing, dimension, index)
            <==> selects(growing[axis].selected, growing[axis].first + index)) by {
        assert forall|other: int| #[trigger] first_growing(growing, dimension, other)
            implies other == axis by {
            if other < axis {
                assert(growing[other].dimension != dimension);
            } else if axis < other {
                assert(growing[axis].dimension != dimension);
            }
        }
    }
}

/// The slice of an axis that does not grow holds exactly the indices that the action selects.
pub(crate) proof fn lemma_sliced_range_is_picked(
    shape: Seq<usize>,
    slices: Seq<ResolvedSlice>,
    growing: Seq<GrowingAxis>,
    dimension: int,
    range: Range<usize>,
)
    requires
        0 <= dimension < shape.len(),
        !grows(growing, dimension),
        forall|slice: int| 0 <= slice < slices.len()
            ==> #[trigger] fits_every_pass(shape, slices[slice], growing),
        forall|slice: int| 0 <= slice < slices.len()
            && (#[trigger] slices[slice]).dimension == dimension
            ==> range == closed(slices[slice].range, shape[dimension]),
        !is_sliced(slices, dimension) ==> is_all(range, shape[dimension]),
    ensures
        range_holds(range, shape, slices, growing, dimension, true),
{
    if is_sliced(slices, dimension) {
        let slice = choose|slice: int| 0 <= slice < slices.len()
            && (#[trigger] slices[slice]).dimension == dimension;
        assert(fits_every_pass(shape, slices[slice], growing));
        assert(range == closed(slices[slice].range, shape[dimension]));
        assert forall|index: int| 0 <= index < shape[dimension] implies (
            range.start <= index < range.end
                <==> #[trigger] picks(shape, slices, growing, dimension, index)) by {
            if picks(shape, slices, growing, dimension, index) {
                assert(selects(closed(slices[slice].range, shape[dimension]), index));
            }
        }
    }
}

/// Whether `range` lies inside `dimension` and, if the pass holds any selected element,
/// contains exactly the indices that the action selects.
pub(crate) open spec fn range_holds(
    range: Range<usize>,
    shape: Seq<usize>,
    slices: Seq<ResolvedSlice>,
    growing: Seq<GrowingAxis>,
    dimension: int,
    present: bool,
) -> bool {
    &&& range.start <= range.end <= shape[dimension]
    &&& present ==> forall|index: int| 0 <= index < shape[dimension]
        ==> (range.start <= index < range.end
            <==> #[trigger] picks(shape, slices, growing, dimension, index))
}

/// Whether `at` is an element of an activation of this shape.
pub(crate) open spec fn is_element(shape: Seq<usize>, at: Seq<int>) -> bool {
    &&& at.len() == shape.len()
    &&& forall|dimension: int| 0 <= dimension < shape.len()
        ==> 0 <= #[trigger] at[dimension] < shape[dimension]
}

/// Whether the action selects the element `at`: on every axis it selects the element's index.
pub(crate) open spec fn selects_element(
    shape: Seq<usize>,
    slices: Seq<ResolvedSlice>,
    growing: Seq<GrowingAxis>,
    at: Seq<int>,
) -> bool {
    forall|dimension: int| 0 <= dimension < shape.len()
        ==> picks(shape, slices, growing, dimension, #[trigger] at[dimension])
}

/// Whether the block contains the element `at`.
pub(crate) open spec fn block_holds(block: PassBlock, at: Seq<int>) -> bool {
    block.present && forall|dimension: int| 0 <= dimension < at.len()
        ==> block.ranges@[dimension].start <= #[trigger] at[dimension]
            < block.ranges@[dimension].end
}

/// What [`pass_block`] returns contains an element if and only if the action selects it.
pub(crate) proof fn lemma_block_is_the_selection(
    shape: Seq<usize>,
    slices: Seq<ResolvedSlice>,
    growing: Seq<GrowingAxis>,
    block: PassBlock,
    at: Seq<int>,
)
    requires
        is_element(shape, at),
        block.ranges.len() == shape.len(),
        forall|dimension: int| 0 <= dimension < shape.len()
            ==> #[trigger] range_holds(
                block.ranges@[dimension],
                shape,
                slices,
                growing,
                dimension,
                block.present,
            ),
        block.present || misses(shape, slices, growing, shape.len() as int),
    ensures
        block_holds(block, at) == selects_element(shape, slices, growing, at),
{
    if block.present {
        assert forall|dimension: int| 0 <= dimension < shape.len() implies (
            block.ranges@[dimension].start <= #[trigger] at[dimension]
                < block.ranges@[dimension].end
                <==> picks(shape, slices, growing, dimension, at[dimension])) by {
            assert(range_holds(
                block.ranges@[dimension],
                shape,
                slices,
                growing,
                dimension,
                true,
            ));
        }
    } else {
        let dimension = choose|dimension: int| 0 <= dimension < shape.len()
            && #[trigger] picks_nothing(shape, slices, growing, dimension);
        assert(!picks(shape, slices, growing, dimension, at[dimension]));
    }
}

/// Position of a column in a capture of `selected`, and in a donor for it.
pub(crate) open spec fn place_of(selected: Range<usize>, column: int) -> int {
    column - selected.start
}

/// A pass reads from a donor, for every column it holds, the element at which a capture of
/// the same selection stores that column.
///
/// `index` counts within the part `held` of the activation, whose index 0 is column `first`.
pub(crate) proof fn lemma_replay_returns_each_column(
    selected: Range<usize>,
    first: int,
    held: Range<usize>,
    index: int,
)
    requires
        0 <= index < held.end - held.start,
        selected.start <= first + held.start,
    ensures
        (first + held.start - selected.start) + index
            == place_of(selected, first + held.start + index),
{
}

/// Whether passes that end at the given columns follow one another from `start`.
pub(crate) open spec fn follows_on(ends: Seq<int>, start: int) -> bool
    decreases ends.len(),
{
    ends.len() == 0 || {
        &&& if ends.len() == 1 { start <= ends[0] } else { ends[ends.len() - 2] <= ends.last() }
        &&& follows_on(ends.drop_last(), start)
    }
}

/// First column of pass `pass`.
pub(crate) open spec fn first_column(ends: Seq<int>, start: int, pass: int) -> int {
    if pass <= 0 { start } else { ends[pass - 1] }
}

/// The ends of consecutive passes never decrease.
pub(crate) proof fn lemma_ends_increase(ends: Seq<int>, start: int, pass: int, later: int)
    requires
        follows_on(ends, start),
        0 <= pass <= later <= ends.len(),
    ensures
        first_column(ends, start, pass) <= first_column(ends, start, later),
    decreases ends.len(), later - pass,
{
    if pass < later {
        if later < ends.len() {
            lemma_ends_increase(ends.drop_last(), start, pass, later);
            assert(first_column(ends.drop_last(), start, pass) == first_column(ends, start, pass));
            assert(first_column(ends.drop_last(), start, later)
                == first_column(ends, start, later));
        } else {
            lemma_ends_increase(ends.drop_last(), start, pass, later - 1);
            assert(first_column(ends.drop_last(), start, pass) == first_column(ends, start, pass));
            assert(first_column(ends.drop_last(), start, later - 1)
                == first_column(ends, start, later - 1));
        }
    }
}

/// Every column between the first and the last one belongs to exactly one pass.
pub(crate) proof fn lemma_one_pass_holds_each_column(
    ends: Seq<int>,
    start: int,
    column: int,
) -> (pass: int)
    requires
        follows_on(ends, start),
        ends.len() > 0,
        start <= column < ends.last(),
    ensures
        0 <= pass < ends.len(),
        first_column(ends, start, pass) <= column < ends[pass],
        forall|other: int| 0 <= other < ends.len()
            && #[trigger] first_column(ends, start, other) <= column < ends[other]
            ==> other == pass,
    decreases ends.len(),
{
    let last = ends.len() - 1;
    let pass = if first_column(ends, start, last) <= column {
        last
    } else {
        assert(ends.drop_last().last() == ends[last - 1]);
        let pass = lemma_one_pass_holds_each_column(ends.drop_last(), start, column);
        assert(first_column(ends.drop_last(), start, pass) == first_column(ends, start, pass));
        pass
    };
    assert forall|other: int| 0 <= other < ends.len()
        && #[trigger] first_column(ends, start, other) <= column < ends[other]
        implies other == pass by {
        if other < pass {
            lemma_ends_increase(ends, start, other + 1, pass);
        } else if pass < other {
            lemma_ends_increase(ends, start, pass + 1, other);
        }
    }
    pass
}

} // verus!

#[cfg(test)]
#[path = "block_tests.rs"]
mod tests;
