//! Where elements go: blocks of an activation, and the layouts of attention heads.
//!
//! These functions move elements and compute nothing. Which element lands where is easy to
//! get wrong without any error, because every wrong order has the right shape, so each of
//! them is proven for all shapes by `verus/tensors.rs`. The proofs rest on the meaning of a
//! few Burn operations, which is stated in one file, `verus/assumed/burn.rs`, and checked
//! against Burn itself by `tests/burn_contracts.rs`.
//!
//! # Head layouts
//!
//! ```text
//! channels       x [b, t, h · w + c]        [batch, tokens, heads · width]
//! split_heads    y [b, h, t, c]             [batch, heads, tokens, width]
//! repeat_heads   y'[b, h, t, c] = y [b, h div n, t, c]
//! join_heads     z [b, t, h · w + c] = y [b, h, t, c]
//! ```
//!
//! `join_heads` undoes `split_heads` (`lemma_join_undoes_split`).

use core::ops::Range;

use burn::tensor::{BasicOps, Tensor, backend::Backend};

#[cfg(verus_keep_ghost)]
use burn::tensor::{
    broadcasts, elements, extendable, extents, fits, holds, nonempty, place, prepends, relative,
    repeated, same_order, swapped, within,
};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Blocks

/// Whether the ranges select every element of a tensor with this shape.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(whole =>
    requires
        ranges.len() == shape.len(),
    ensures
        whole == selects_all(shape@, ranges@),
))]
fn is_whole(shape: &[usize], ranges: &[Range<usize>]) -> bool {
    let mut dimension = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= dimension <= shape.len(),
            ranges.len() == shape.len(),
            forall|d: int| 0 <= d < dimension ==> #[trigger] selects_axis(shape@, ranges@, d),
        decreases shape.len() - dimension,
    ))]
    while dimension < shape.len() {
        if ranges[dimension].start != 0 || ranges[dimension].end != shape[dimension] {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(!selects_axis(shape@, ranges@, dimension as int));
            }
            return false;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(selects_axis(shape@, ranges@, dimension as int));
        }
        dimension += 1;
    }
    true
}

/// Reads the block that `ranges` select, one range per dimension.
///
/// A complete tensor is returned as it is, without another operation on the device.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(block =>
    requires
        fits(tensor.shape(), ranges@),
    ensures
        is_block(block, tensor, ranges@),
))]
pub(crate) fn read_block<B: Backend, const D: usize, K: BasicOps<B>>(
    tensor: Tensor<B, D, K>,
    ranges: [Range<usize>; D],
) -> Tensor<B, D, K> {
    if is_whole(&tensor.dims(), &ranges) {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_whole_block(tensor.shape(), ranges@);
        }
        tensor
    } else {
        tensor.slice(ranges)
    }
}

/// Returns the tensor with the block that `ranges` select replaced by `values`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(changed =>
    requires
        fits(tensor.shape(), ranges@),
        values.shape() == extents(ranges@),
    ensures
        is_changed(changed, tensor, ranges@, values),
))]
pub(crate) fn write_block<B: Backend, const D: usize, K: BasicOps<B>>(
    tensor: Tensor<B, D, K>,
    ranges: [Range<usize>; D],
    values: Tensor<B, D, K>,
) -> Tensor<B, D, K> {
    if is_whole(&tensor.dims(), &ranges) {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_whole_block(tensor.shape(), ranges@);
        }
        values
    } else {
        tensor.slice_assign(ranges, values)
    }
}

// Added dimensions

/// Number of elements of a tensor with this shape.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
    requires
        nonempty(shape@),
        elements(shape@) <= usize::MAX,
    ensures
        count == elements(shape@),
        count > 0,
))]
fn element_count(shape: &[usize]) -> usize {
    let mut count = 1;
    let mut dimension = 0;
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_no_dimensions(shape@);
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= dimension <= shape.len(),
            nonempty(shape@),
            elements(shape@) <= usize::MAX,
            count == elements(shape@.take(dimension as int)),
            count > 0,
        decreases shape.len() - dimension,
    ))]
    while dimension < shape.len() {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_next_dimension(shape@, dimension as int);
        }
        count *= shape[dimension];
        dimension += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(shape@.take(dimension as int) =~= shape@);
    }
    count
}

/// Moves dimensions of extent one to the places that they have in the given shape.
///
/// A dimension of extent one can change places with a neighbour without changing the
/// row-major order of the elements, and no backend copies anything for that. From the last
/// place to the first, the nearest dimension with the right extent moves there. If the two
/// shapes differ in more than the places of such dimensions, this stops at the first
/// difference.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(placed =>
    requires
        nonempty(tensor.shape()),
        shape.len() == D,
    ensures
        nonempty(placed.shape()),
        elements(placed.shape()) == elements(tensor.shape()),
        same_order(tensor, placed),
))]
fn place_units<B: Backend, const D: usize, K: BasicOps<B>>(
    tensor: Tensor<B, D, K>,
    shape: &[usize],
) -> Tensor<B, D, K> {
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_order_is_reflexive(tensor);
    }
    let mut placed = tensor;
    let mut place = D;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= place <= D,
            shape.len() == D,
            nonempty(placed.shape()),
            elements(placed.shape()) == elements(tensor.shape()),
            same_order(tensor, placed),
        decreases place,
    ))]
    while place > 0 {
        place -= 1;
        let dims = placed.dims();
        let mut from = place;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= from <= place < D,
                shape.len() == D,
            decreases from,
        ))]
        while from > 0 && dims[from] != shape[place] {
            from -= 1;
        }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= from <= place < D,
                nonempty(placed.shape()),
                elements(placed.shape()) == elements(tensor.shape()),
                same_order(tensor, placed),
            decreases place - from,
        ))]
        while from < place {
            let dims = placed.dims();
            if dims[from] != 1 && dims[from + 1] != 1 {
                return placed;
            }
            #[cfg(verus_keep_ghost)]
            proof_decl! {
                let ghost before = placed;
            }
            placed = placed.swap_dims(from, from + 1);
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_exchange_keeps_order(tensor, before, placed, from as int);
            }
            from += 1;
        }
    }
    placed
}

/// Gives the elements of any tensor another shape, in the same row-major order.
///
/// Use this function, and not Burn's `reshape`, to add dimensions to a tensor whose last
/// extent can be one, or to remove dimensions if the new last extent can be one.
///
/// # Added dimensions
///
/// Burn 0.21's CubeCL backends reshape a view (a slice, or a transposed or expanded tensor) by
/// computing new strides, and `burn_std::tensor::split_strides` never gets past a last
/// dimension of extent one: the result reads other elements of the buffer, or beyond its end
/// (`docs/upstream/19-cubecl-reshape-unit-axis.md`). CUDA and ROCm treat most new tensors like
/// views as well, because CubeCL pads their rows.
///
/// Two reshapes are right for every view: one that only puts dimensions of extent one in
/// front, and one that keeps the number of dimensions. So such a tensor first gets its new
/// dimensions in front. [`place_units`] moves them to their places, which copies nothing. In
/// most cases this is the new shape, and Burn's `reshape` then has nothing left to do;
/// otherwise it splits or joins the other dimensions.
///
/// # Removed dimensions
///
/// The backward pass gives the gradient the shape of the tensor again, so it adds the
/// dimensions that this function removes, and the gradient can be a view too. If the new shape
/// ends in an extent of one, the elements therefore go through a single dimension on their way,
/// and so does the gradient. Dimensions can be added anywhere to a tensor with one long
/// dimension.
///
/// The proof covers tensors without an empty dimension. An empty tensor is left to Burn, whose
/// CubeCL backends can fail for one (see the contract of `reshape` in `verus/assumed/burn.rs`).
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(reshaped =>
    requires
        D > 0,
        E > 0,
        nonempty(tensor.shape()),
        nonempty(shape@),
        elements(shape@) == elements(tensor.shape()),
        elements(shape@) <= isize::MAX,
    ensures
        reshaped.shape() == shape@,
        same_order(tensor, reshaped),
))]
pub(crate) fn reshape<B: Backend, const D: usize, const E: usize, K: BasicOps<B>>(
    tensor: Tensor<B, D, K>,
    shape: [usize; E],
) -> Tensor<B, E, K> {
    let dims = tensor.dims();
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_extents_fit(shape@);
        assert(tensor.shape().last() == dims[D - 1]);
        assert(shape@.last() == shape[E - 1]);
    }
    let count = element_count(&shape);
    if E < D && shape[E - 1] == 1 && count != 1 {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_one_dimension(count);
            assert([count]@ =~= seq![count]);
        }
        let line: Tensor<B, 1, K> = tensor.reshape([count]);
        let reshaped = line.reshape(shape);
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_order_is_transitive(tensor, line, reshaped);
        }
        return reshaped;
    }
    if E <= D || dims[D - 1] != 1 || count == 1 {
        return tensor.reshape(shape);
    }
    let mut leading = [1; E];
    let mut dimension = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            D < E,
            0 <= dimension <= D,
            dims == tensor.sizes(),
            forall|d: int| 0 <= d < E ==> #[trigger] leading[d] == if E - D <= d < E - D + dimension {
                dims[d - (E - D)]
            } else {
                1
            },
        decreases D - dimension,
    ))]
    while dimension < D {
        leading[E - D + dimension] = dims[dimension];
        dimension += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(prepends(tensor.shape(), leading@));
        lemma_units_in_front(tensor.shape(), leading@);
        lemma_extents_fit(leading@);
    }
    let extended = tensor.reshape(leading);
    let placed = place_units(extended, &shape);
    let reshaped = placed.reshape(shape);
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_order_is_transitive(tensor, extended, placed);
        lemma_order_is_transitive(tensor, placed, reshaped);
    }
    reshaped
}

/// Adds a dimension of extent one at position `axis` of any tensor.
///
/// This is Burn's `unsqueeze_dim` by way of [`reshape`], so it is right for views as well.
/// The result has `E = D + 1` dimensions.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(extended =>
    requires
        D > 0,
        E == D + 1,
        axis <= D,
        nonempty(tensor.shape()),
        elements(tensor.shape()) <= isize::MAX,
    ensures
        is_extended(extended, tensor, axis as int),
))]
pub(crate) fn insert_axis<B: Backend, const D: usize, const E: usize, K: BasicOps<B>>(
    tensor: Tensor<B, D, K>,
    axis: usize,
) -> Tensor<B, E, K> {
    let dims = tensor.dims();
    let mut shape = [1; E];
    let mut dimension = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            E == D + 1,
            axis <= D,
            0 <= dimension <= D,
            dims == tensor.sizes(),
            forall|d: int| 0 <= d < E ==> #[trigger] shape[d] == if d < dimension && d < axis {
                dims[d]
            } else if axis < d <= dimension {
                dims[d - 1]
            } else {
                1
            },
        decreases D - dimension,
    ))]
    while dimension < D {
        if dimension < axis {
            shape[dimension] = dims[dimension];
        } else {
            shape[dimension + 1] = dims[dimension];
        }
        dimension += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(shape@ =~= tensor.shape().insert(axis as int, 1));
        lemma_inserted_axis(tensor.shape(), axis as int);
    }
    reshape(tensor, shape)
}

// Heads

/// Splits `[batch, tokens, heads * width]` channels into heads: `[batch, heads, tokens, width]`.
///
/// No dimension may be empty, and `heads` must divide the channels.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(split =>
    requires
        nonempty(tensor.shape()),
        elements(tensor.shape()) <= isize::MAX,
        heads > 0,
        tensor.shape()[2] as int % heads as int == 0,
    ensures
        is_split(split, tensor, heads as int),
))]
pub(crate) fn split_heads<B: Backend, K: BasicOps<B>>(
    tensor: Tensor<B, 3, K>,
    heads: usize,
) -> Tensor<B, 4, K> {
    let dims = tensor.dims();
    let (batch, tokens, channels) = (dims[0], dims[1], dims[2]);
    let width = channels / heads;
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_exact_quotient(channels as int, heads as int);
        assert(heads * width == channels) by (nonlinear_arith)
            requires width * heads == channels;
        assert(width > 0) by (nonlinear_arith)
            requires heads * width == channels, channels > 0, width >= 0;
        assert(tensor.shape() =~= seq![batch, tokens, channels]);
        assert(batch == tensor.shape()[0] && tokens == tensor.shape()[1]);
        assert([batch, tokens, heads, width]@ =~= seq![batch, tokens, heads, width]);
        lemma_same_elements(batch, tokens, heads, width, channels);
    }
    let rows = reshape(tensor, [batch, tokens, heads, width]);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(swapped(rows.shape(), 1, 2) =~= seq![batch, heads, tokens, width]);
        assert forall|b: int, h: int, t: int, c: int|
            0 <= b < batch && 0 <= h < heads && 0 <= t < tokens && 0 <= c < width
            implies {
                &&& within(seq![batch, heads, tokens, width], #[trigger] cell(b, h, t, c))
                &&& swapped(cell(b, h, t, c), 1, 2) == cell(b, t, h, c)
                &&& rows.at(cell(b, t, h, c)) == tensor.at(entry(b, t, h * width + c))
            } by {
            lemma_swapped_rows(b, h, t, c);
            assert(within(seq![batch, tokens, heads, width], cell(b, t, h, c)));
            lemma_same_place(batch, tokens, heads, width, channels, b, t, h, c);
        }
    }
    rows.swap_dims(1, 2)
}

/// Joins the heads of `[batch, heads, tokens, width]` into channels: `[batch, tokens, heads * width]`.
///
/// No dimension may be empty.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(joined =>
    requires
        nonempty(tensor.shape()),
        elements(tensor.shape()) <= isize::MAX,
    ensures
        is_joined(joined, tensor),
))]
pub(crate) fn join_heads<B: Backend, K: BasicOps<B>>(tensor: Tensor<B, 4, K>) -> Tensor<B, 3, K> {
    let dims = tensor.dims();
    let (batch, heads, tokens, width) = (dims[0], dims[1], dims[2], dims[3]);
    let rows = tensor.swap_dims(1, 2);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(tensor.shape() =~= seq![batch, heads, tokens, width]);
        assert(batch == tensor.shape()[0] && heads == tensor.shape()[1]);
        assert(tokens == tensor.shape()[2] && width == tensor.shape()[3]);
        lemma_extents_fit(tensor.shape());
        lemma_places(tensor.shape(), cell(0, 0, 0, 0));
        lemma_places(seq![batch, tokens, heads, width], cell(0, 0, 0, 0));
        assert(batch * tokens * heads * width == batch * heads * tokens * width)
            by (nonlinear_arith);
        assert(0 < heads * width <= batch * heads * tokens * width) by (nonlinear_arith)
            requires batch > 0, heads > 0, tokens > 0, width > 0;
        let channels = (heads * width) as usize;
        assert(rows.shape() =~= seq![batch, tokens, heads, width]);
        lemma_same_elements(batch, tokens, heads, width, channels);
        assert forall|b: int, h: int, t: int, c: int|
            within(tensor.shape(), #[trigger] cell(b, h, t, c))
            implies {
                &&& within(rows.shape(), cell(b, t, h, c))
                &&& rows.at(cell(b, t, h, c)) == tensor.at(cell(b, h, t, c))
                &&& within(seq![batch, tokens, channels], entry(b, t, h * width + c))
                &&& place(rows.shape(), cell(b, t, h, c))
                    == place(seq![batch, tokens, channels], entry(b, t, h * width + c))
            } by {
            let index = cell(b, h, t, c);
            assert(0 <= index[0] < batch && 0 <= index[1] < heads);
            assert(0 <= index[2] < tokens && 0 <= index[3] < width);
            lemma_swapped_rows(b, t, h, c);
            assert(within(rows.shape(), cell(b, t, h, c)));
            lemma_same_place(batch, tokens, heads, width, channels, b, t, h, c);
        }
    }
    reshape(rows, [batch, tokens, heads * width])
}

/// Gives every head of `[batch, heads, tokens, width]` to `count` consecutive heads.
///
/// Query heads that share keys and values read them this way: query head `h` reads the
/// shared head `h / count`. Unless `count` is one, no dimension may be empty, and the number of
/// repeated elements must fit in an `isize`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(repeated =>
    requires
        count != 1 ==> {
            &&& count > 0
            &&& nonempty(tensor.shape())
            &&& elements(tensor.shape()) * count <= isize::MAX
        },
    ensures
        is_repeated(repeated, tensor, count as int),
))]
pub(crate) fn repeat_heads<B: Backend, K: BasicOps<B>>(
    tensor: Tensor<B, 4, K>,
    count: usize,
) -> Tensor<B, 4, K> {
    if count == 1 {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(tensor.shape()
                =~= seq![tensor.shape()[0], tensor.shape()[1], tensor.shape()[2], tensor.shape()[3]]);
            assert forall|b: int, h: int, t: int, c: int|
                #[trigger] cell(b, h, t, c) == cell(b, h / 1, t, c) by {}
        }
        return tensor;
    }
    let dims = tensor.dims();
    let (batch, heads, tokens, width) = (dims[0], dims[1], dims[2], dims[3]);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(tensor.shape() =~= seq![batch, heads, tokens, width]);
        assert(batch == tensor.shape()[0] && heads == tensor.shape()[1]);
        assert(tokens == tensor.shape()[2] && width == tensor.shape()[3]);
        assert([batch, heads, 1, tokens, width]@ =~= seq![batch, heads, 1, tokens, width]);
        lemma_extents_fit(tensor.shape());
        lemma_unit_axis_elements(batch, heads, tokens, width);
        let every = elements(tensor.shape());
        assert(every <= every * count && heads * count <= every * count) by (nonlinear_arith)
            requires 0 < heads <= every, count > 0;
        assert(count <= heads * count) by (nonlinear_arith)
            requires heads > 0, count > 0;
        assert(heads * count > 0) by (nonlinear_arith)
            requires heads > 0, count > 0;
    }
    let single = reshape(tensor, [batch, heads, 1, tokens, width]);
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_single_copy(tensor, single);
    }
    let copies = single.expand([batch, heads, count, tokens, width]);
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_copies(tensor, single, copies);
        lemma_repeated_elements(batch, heads, count, tokens, width);
        lemma_places(tensor.shape(), cell(0, 0, 0, 0));
        lemma_place_of_five(copies.shape(), copy(0, 0, 0, 0, 0));
        assert(batch * heads * count * tokens * width == batch * heads * tokens * width * count)
            by (nonlinear_arith);
        lemma_copies_in_order(tensor, copies);
    }
    reshape(copies, [batch, heads * count, tokens, width])
}

#[cfg(verus_keep_ghost)]
verus! {

/// Index of an element in three dimensions.
pub(crate) open spec fn entry(first: int, second: int, third: int) -> Seq<int> {
    seq![first, second, third]
}

/// Index of an element in four dimensions.
pub(crate) open spec fn cell(first: int, second: int, third: int, fourth: int) -> Seq<int> {
    seq![first, second, third, fourth]
}

/// Index of an element among copies of heads.
pub(crate) open spec fn copy(batch: int, head: int, number: int, token: int, channel: int) -> Seq<int> {
    seq![batch, head, number, token, channel]
}

/// Whether the range is all of dimension `d`.
pub(crate) open spec fn selects_axis(shape: Seq<usize>, ranges: Seq<Range<usize>>, d: int) -> bool {
    ranges[d].start == 0 && ranges[d].end == shape[d]
}

/// Whether the ranges are all of their dimensions.
pub(crate) open spec fn selects_all(shape: Seq<usize>, ranges: Seq<Range<usize>>) -> bool {
    forall|d: int| 0 <= d < shape.len() ==> #[trigger] selects_axis(shape, ranges, d)
}

/// `block` holds exactly the selected elements, in their order.
pub(crate) open spec fn is_block<B: Backend, const D: usize, K: BasicOps<B>>(
    block: Tensor<B, D, K>,
    tensor: Tensor<B, D, K>,
    ranges: Seq<Range<usize>>,
) -> bool {
    &&& block.shape() == extents(ranges)
    &&& forall|index: Seq<int>| within(tensor.shape(), index) && holds(ranges, index)
        ==> block.at(#[trigger] relative(ranges, index)) == tensor.at(index)
}

/// `changed` has `values` in the selected block and the old elements everywhere else.
pub(crate) open spec fn is_changed<B: Backend, const D: usize, K: BasicOps<B>>(
    changed: Tensor<B, D, K>,
    tensor: Tensor<B, D, K>,
    ranges: Seq<Range<usize>>,
    values: Tensor<B, D, K>,
) -> bool {
    &&& changed.shape() == tensor.shape()
    &&& forall|index: Seq<int>| within(tensor.shape(), index)
        ==> #[trigger] changed.at(index) == if holds(ranges, index) {
            values.at(relative(ranges, index))
        } else {
            tensor.at(index)
        }
}

/// Channel `h * width + c` of a token is channel `c` of its head `h`.
pub(crate) open spec fn is_split<B: Backend, K: BasicOps<B>>(
    split: Tensor<B, 4, K>,
    tensor: Tensor<B, 3, K>,
    heads: int,
) -> bool {
    let shape = tensor.shape();
    let width = shape[2] as int / heads;
    &&& split.shape() == seq![shape[0], heads as usize, shape[1], width as usize]
    &&& width * heads == shape[2]
    &&& forall|b: int, h: int, t: int, c: int|
        0 <= b < shape[0] && 0 <= h < heads && 0 <= t < shape[1] && 0 <= c < width
            ==> #[trigger] split.at(cell(b, h, t, c)) == tensor.at(entry(b, t, h * width + c))
}

/// Channel `c` of head `h` is channel `h * width + c` of the token.
pub(crate) open spec fn is_joined<B: Backend, K: BasicOps<B>>(
    joined: Tensor<B, 3, K>,
    tensor: Tensor<B, 4, K>,
) -> bool {
    let shape = tensor.shape();
    let width = shape[3] as int;
    &&& joined.shape() == seq![shape[0], shape[2], (shape[1] * width) as usize]
    &&& forall|b: int, h: int, t: int, c: int|
        within(shape, #[trigger] cell(b, h, t, c))
            ==> joined.at(entry(b, t, h * width + c)) == tensor.at(cell(b, h, t, c))
}

/// Head `h` is a copy of the shared head `h / count`.
pub(crate) open spec fn is_repeated<B: Backend, K: BasicOps<B>>(
    repeated: Tensor<B, 4, K>,
    tensor: Tensor<B, 4, K>,
    count: int,
) -> bool {
    let shape = tensor.shape();
    &&& repeated.shape() == seq![shape[0], (shape[1] * count) as usize, shape[2], shape[3]]
    &&& forall|b: int, h: int, t: int, c: int|
        0 <= b < shape[0] && 0 <= h < shape[1] * count && 0 <= t < shape[2] && 0 <= c < shape[3]
            ==> #[trigger] repeated.at(cell(b, h, t, c)) == tensor.at(cell(b, h / count, t, c))
}

/// A block of complete dimensions is the tensor itself.
pub(crate) proof fn lemma_whole_block(shape: Seq<usize>, ranges: Seq<Range<usize>>)
    requires
        ranges.len() == shape.len(),
        selects_all(shape, ranges),
    ensures
        extents(ranges) == shape,
        forall|index: Seq<int>| #[trigger] within(shape, index)
            ==> holds(ranges, index) && relative(ranges, index) == index,
{
    assert forall|d: int| 0 <= d < shape.len() implies extents(ranges)[d] == shape[d] by {
        assert(selects_axis(shape, ranges, d));
    }
    assert(extents(ranges) =~= shape);
    assert forall|index: Seq<int>| #[trigger] within(shape, index)
        implies holds(ranges, index) && relative(ranges, index) == index by {
        assert forall|d: int| 0 <= d < ranges.len()
            implies (#[trigger] ranges[d]).start <= index[d] < ranges[d].end by {
            assert(selects_axis(shape, ranges, d));
            assert(0 <= index[d] < shape[d]);
        }
        assert forall|d: int| 0 <= d < ranges.len()
            implies relative(ranges, index)[d] == index[d] by {
            assert(selects_axis(shape, ranges, d));
        }
        assert(relative(ranges, index) =~= index);
    }
}

/// Writing back what was read changes nothing.
pub(crate) proof fn lemma_unchanged_round_trip<B: Backend, const D: usize, K: BasicOps<B>>(
    tensor: Tensor<B, D, K>,
    ranges: Seq<Range<usize>>,
    block: Tensor<B, D, K>,
    changed: Tensor<B, D, K>,
)
    requires
        is_block(block, tensor, ranges),
        is_changed(changed, tensor, ranges, block),
    ensures
        forall|index: Seq<int>| within(tensor.shape(), index)
            ==> #[trigger] changed.at(index) == tensor.at(index),
{
}

/// Reading a block after writing it returns the written values.
pub(crate) proof fn lemma_written_values_are_read<B: Backend, const D: usize, K: BasicOps<B>>(
    tensor: Tensor<B, D, K>,
    ranges: Seq<Range<usize>>,
    values: Tensor<B, D, K>,
    changed: Tensor<B, D, K>,
    block: Tensor<B, D, K>,
)
    requires
        is_changed(changed, tensor, ranges, values),
        is_block(block, changed, ranges),
    ensures
        forall|index: Seq<int>| within(tensor.shape(), index) && holds(ranges, index)
            ==> block.at(#[trigger] relative(ranges, index)) == values.at(relative(ranges, index)),
{
}

/// Joining the heads of split channels returns the channels.
pub(crate) proof fn lemma_join_undoes_split<B: Backend, K: BasicOps<B>>(
    tensor: Tensor<B, 3, K>,
    heads: int,
    split: Tensor<B, 4, K>,
    joined: Tensor<B, 3, K>,
)
    requires
        0 < heads <= usize::MAX,
        tensor.shape().len() == 3,
        is_split(split, tensor, heads),
        is_joined(joined, split),
    ensures
        joined.shape() == tensor.shape(),
        forall|b: int, t: int, c: int| within(tensor.shape(), #[trigger] entry(b, t, c))
            ==> joined.at(entry(b, t, c)) == tensor.at(entry(b, t, c)),
{
    let shape = tensor.shape();
    let width = shape[2] as int / heads;
    assert(joined.shape() =~= shape) by {
        assert(heads * width == shape[2]) by (nonlinear_arith)
            requires width * heads == shape[2];
    }
    assert forall|b: int, t: int, c: int| within(shape, #[trigger] entry(b, t, c))
        implies joined.at(entry(b, t, c)) == tensor.at(entry(b, t, c)) by {
        let index = entry(b, t, c);
        assert(0 <= index[0] < shape[0] && 0 <= index[1] < shape[1] && 0 <= index[2] < shape[2]);
        assert(width > 0) by (nonlinear_arith)
            requires width * heads == shape[2], shape[2] > 0, heads > 0;
        let head = c / width;
        let channel = c % width;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(c, width);
        assert(0 <= head < heads) by (nonlinear_arith)
            requires
                c == width * head + channel,
                0 <= channel < width,
                0 <= c < width * heads,
                width > 0;
        assert(head * width + channel == c) by (nonlinear_arith)
            requires c == width * head + channel;
        assert(within(split.shape(), cell(b, head, t, channel)));
        assert(split.at(cell(b, head, t, channel)) == tensor.at(entry(b, t, c)));
    }
}

/// The row-major place in five dimensions, written out.
pub(crate) proof fn lemma_place_of_five(shape: Seq<usize>, index: Seq<int>)
    requires
        shape.len() == 5,
        index.len() == 5,
    ensures
        elements(shape) == shape[0] * shape[1] * shape[2] * shape[3] * shape[4],
        place(shape, index)
            == (((index[0] * shape[1] + index[1]) * shape[2] + index[2]) * shape[3] + index[3])
                * shape[4] + index[4],
{
    reveal_with_fuel(elements, 7);
    reveal_with_fuel(place, 7);
}

/// A dimension of extent one keeps the number of elements.
pub(crate) proof fn lemma_unit_axis_elements(
    batch: usize,
    heads: usize,
    tokens: usize,
    width: usize,
)
    ensures
        elements(seq![batch, heads, 1, tokens, width])
            == elements(seq![batch, heads, tokens, width]),
{
    lemma_places(seq![batch, heads, tokens, width], cell(0, 0, 0, 0));
    lemma_place_of_five(seq![batch, heads, 1, tokens, width], copy(0, 0, 0, 0, 0));
}

/// Heads with a dimension of extent one behind them hold the same elements.
pub(crate) proof fn lemma_single_copy<B: Backend, K: BasicOps<B>>(
    tensor: Tensor<B, 4, K>,
    single: Tensor<B, 5, K>,
)
    requires
        tensor.shape().len() == 4,
        single.shape() == seq![
            tensor.shape()[0],
            tensor.shape()[1],
            1,
            tensor.shape()[2],
            tensor.shape()[3],
        ],
        same_order(tensor, single),
    ensures
        forall|b: int, h: int, t: int, c: int| within(tensor.shape(), #[trigger] cell(b, h, t, c))
            ==> single.at(copy(b, h, 0, t, c)) == tensor.at(cell(b, h, t, c)),
{
    let shape = tensor.shape();
    assert forall|b: int, h: int, t: int, c: int| within(shape, #[trigger] cell(b, h, t, c))
        implies single.at(copy(b, h, 0, t, c)) == tensor.at(cell(b, h, t, c)) by {
        let index = cell(b, h, t, c);
        assert(0 <= index[0] < shape[0] && 0 <= index[1] < shape[1]);
        assert(0 <= index[2] < shape[2] && 0 <= index[3] < shape[3]);
        lemma_places(shape, index);
        lemma_place_of_five(single.shape(), copy(b, h, 0, t, c));
        assert(within(single.shape(), copy(b, h, 0, t, c)));
    }
}

/// Every copy of a head equals the head.
pub(crate) proof fn lemma_copies<B: Backend, K: BasicOps<B>>(
    tensor: Tensor<B, 4, K>,
    single: Tensor<B, 5, K>,
    copies: Tensor<B, 5, K>,
)
    requires
        tensor.shape().len() == 4,
        single.shape() == seq![
            tensor.shape()[0],
            tensor.shape()[1],
            1,
            tensor.shape()[2],
            tensor.shape()[3],
        ],
        copies.shape().len() == 5,
        copies.shape()[0] == tensor.shape()[0],
        copies.shape()[1] == tensor.shape()[1],
        copies.shape()[3] == tensor.shape()[2],
        copies.shape()[4] == tensor.shape()[3],
        forall|index: Seq<int>| within(copies.shape(), index)
            ==> #[trigger] copies.at(index) == single.at(repeated(single.shape(), index)),
        forall|b: int, h: int, t: int, c: int| within(tensor.shape(), #[trigger] cell(b, h, t, c))
            ==> single.at(copy(b, h, 0, t, c)) == tensor.at(cell(b, h, t, c)),
    ensures
        forall|b: int, h: int, k: int, t: int, c: int|
            within(copies.shape(), #[trigger] copy(b, h, k, t, c))
                ==> copies.at(copy(b, h, k, t, c)) == tensor.at(cell(b, h, t, c)),
{
    assert forall|b: int, h: int, k: int, t: int, c: int|
        within(copies.shape(), #[trigger] copy(b, h, k, t, c))
        implies copies.at(copy(b, h, k, t, c)) == tensor.at(cell(b, h, t, c)) by {
        let index = copy(b, h, k, t, c);
        let shape = copies.shape();
        assert(0 <= index[0] < shape[0] && 0 <= index[1] < shape[1] && 0 <= index[2] < shape[2]);
        assert(0 <= index[3] < shape[3] && 0 <= index[4] < shape[4]);
        assert(repeated(single.shape(), index) =~= copy(b, h, 0, t, c));
        assert(within(tensor.shape(), cell(b, h, t, c)));
    }
}

/// Merging the copies into the heads puts copy `k` of head `s` at head `s * count + k`.
pub(crate) proof fn lemma_copies_in_order<B: Backend, K: BasicOps<B>>(
    tensor: Tensor<B, 4, K>,
    copies: Tensor<B, 5, K>,
)
    requires
        tensor.shape().len() == 4,
        copies.shape().len() == 5,
        copies.shape()[0] == tensor.shape()[0],
        copies.shape()[1] == tensor.shape()[1],
        copies.shape()[3] == tensor.shape()[2],
        copies.shape()[4] == tensor.shape()[3],
        copies.shape()[1] * copies.shape()[2] <= usize::MAX,
        forall|b: int, h: int, k: int, t: int, c: int|
            within(copies.shape(), #[trigger] copy(b, h, k, t, c))
                ==> copies.at(copy(b, h, k, t, c)) == tensor.at(cell(b, h, t, c)),
    ensures
        forall|merged: Tensor<B, 4, K>|
            merged.shape() == seq![
                tensor.shape()[0],
                (tensor.shape()[1] * copies.shape()[2]) as usize,
                tensor.shape()[2],
                tensor.shape()[3],
            ] && #[trigger] same_order(copies, merged)
                ==> is_repeated(merged, tensor, copies.shape()[2] as int),
{
    let shape = tensor.shape();
    let count = copies.shape()[2];
    let heads = (shape[1] * count) as usize;
    assert(copies.shape() =~= seq![shape[0], shape[1], count, shape[2], shape[3]]);
    assert forall|merged: Tensor<B, 4, K>|
        merged.shape() == seq![shape[0], heads, shape[2], shape[3]]
            && #[trigger] same_order(copies, merged)
        implies is_repeated(merged, tensor, count as int) by {
        assert forall|b: int, h: int, t: int, c: int|
            0 <= b < shape[0] && 0 <= h < shape[1] * count && 0 <= t < shape[2]
                && 0 <= c < shape[3]
            implies #[trigger] merged.at(cell(b, h, t, c))
                == tensor.at(cell(b, h / count as int, t, c)) by {
            lemma_repeated_place(shape[0], shape[1], count, shape[2], shape[3], b, h, t, c);
            let from = copy(b, h / count as int, h % count as int, t, c);
            assert(copies.at(from) == tensor.at(cell(b, h / count as int, t, c)));
        }
    }
}

/// Merging the copies into the heads keeps the number of elements.
pub(crate) proof fn lemma_repeated_elements(
    batch: usize,
    heads: usize,
    count: usize,
    tokens: usize,
    width: usize,
)
    requires
        heads * count <= usize::MAX,
    ensures
        elements(seq![batch, heads, count, tokens, width])
            == elements(seq![batch, (heads * count) as usize, tokens, width]),
{
    lemma_places(seq![batch, (heads * count) as usize, tokens, width], cell(0, 0, 0, 0));
    lemma_place_of_five(seq![batch, heads, count, tokens, width], copy(0, 0, 0, 0, 0));
    assert(batch * heads * count == batch * (heads * count)) by (nonlinear_arith);
}

/// Copy `h % count` of head `h / count` has the place of head `h`.
pub(crate) proof fn lemma_repeated_place(
    batch: usize,
    heads: usize,
    count: usize,
    tokens: usize,
    width: usize,
    b: int,
    h: int,
    t: int,
    c: int,
)
    requires
        heads * count <= usize::MAX,
        0 <= b < batch,
        0 <= h < heads * count,
        0 <= t < tokens,
        0 <= c < width,
    ensures
        0 <= (h / count as int) < heads,
        within(
            seq![batch, heads, count, tokens, width],
            copy(b, h / count as int, h % count as int, t, c),
        ),
        within(seq![batch, (heads * count) as usize, tokens, width], cell(b, h, t, c)),
        place(
            seq![batch, heads, count, tokens, width],
            copy(b, h / count as int, h % count as int, t, c),
        ) == place(seq![batch, (heads * count) as usize, tokens, width], cell(b, h, t, c)),
{
    let shared = h / count as int;
    let number = h % count as int;
    assert(count > 0) by (nonlinear_arith)
        requires 0 <= h < heads * count, heads >= 0, count >= 0;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(h, count as int);
    assert(0 <= shared < heads) by (nonlinear_arith)
        requires
            h == count * shared + number,
            0 <= number < count,
            0 <= h < heads * count,
            count > 0;
    lemma_place_of_five(seq![batch, heads, count, tokens, width], copy(b, shared, number, t, c));
    lemma_places(seq![batch, (heads * count) as usize, tokens, width], cell(b, h, t, c));
    assert((b * heads + shared) * count + number == b * (heads * count) + h) by (nonlinear_arith)
        requires h == count * shared + number;
}

/// `extended` has another dimension of extent one at `axis`, and the same elements.
pub(crate) open spec fn is_extended<B: Backend, const D: usize, const E: usize, K: BasicOps<B>>(
    extended: Tensor<B, E, K>,
    tensor: Tensor<B, D, K>,
    axis: int,
) -> bool {
    &&& extended.shape() == tensor.shape().insert(axis, 1)
    &&& forall|index: Seq<int>| within(tensor.shape(), index)
        ==> extended.at(index.insert(axis, 0)) == #[trigger] tensor.at(index)
}

/// A tensor without dimensions has one element.
pub(crate) proof fn lemma_no_dimensions(shape: Seq<usize>)
    ensures
        elements(shape.take(0)) == 1,
{
    reveal(elements);
}

/// A single dimension has as many elements as its extent.
pub(crate) proof fn lemma_one_dimension(count: usize)
    ensures
        elements(seq![count]) == count,
{
    reveal_with_fuel(elements, 2);
    assert(seq![count].drop_last() =~= Seq::<usize>::empty());
}

/// Leading dimensions have at least one element, and at most as many as all of them.
pub(crate) proof fn lemma_leading_elements(shape: Seq<usize>, count: int)
    requires
        nonempty(shape),
        0 <= count <= shape.len(),
    ensures
        0 < elements(shape.take(count)) <= elements(shape),
    decreases shape.len(),
{
    reveal(elements);
    if shape.len() == 0 {
        assert(shape.take(count) =~= shape);
    } else {
        let rest = shape.drop_last();
        assert forall|d: int| 0 <= d < rest.len() implies 0 < #[trigger] rest[d] by {
            assert(rest[d] == shape[d]);
        }
        let last = shape.last();
        assert(last > 0) by {
            assert(last == shape[shape.len() - 1]);
        }
        lemma_leading_elements(rest, if count == shape.len() { count - 1 } else { count });
        assert(elements(rest) <= elements(rest) * last) by (nonlinear_arith)
            requires elements(rest) >= 0, last > 0;
        if count == shape.len() {
            assert(shape.take(count) =~= shape);
            assert(rest.take(count - 1) =~= rest);
        } else {
            assert(rest.take(count) =~= shape.take(count));
        }
    }
}

/// One more leading dimension multiplies the number of elements by its extent.
pub(crate) proof fn lemma_next_dimension(shape: Seq<usize>, dimension: int)
    requires
        nonempty(shape),
        0 <= dimension < shape.len(),
    ensures
        elements(shape.take(dimension + 1)) == elements(shape.take(dimension)) * shape[dimension],
        0 < elements(shape.take(dimension + 1)) <= elements(shape),
{
    lemma_leading_elements(shape, dimension + 1);
    let leading = shape.take(dimension + 1);
    assert(leading.drop_last() =~= shape.take(dimension));
    assert(leading.last() == shape[dimension]);
    reveal(elements);
}

/// Without an empty dimension, no extent exceeds the number of elements.
pub(crate) proof fn lemma_extents_fit(shape: Seq<usize>)
    requires
        nonempty(shape),
    ensures
        forall|d: int| 0 <= d < shape.len() ==> 0 < #[trigger] shape[d] <= elements(shape),
{
    assert forall|d: int| 0 <= d < shape.len() implies 0 < #[trigger] shape[d] <= elements(shape) by {
        lemma_next_dimension(shape, d);
        lemma_leading_elements(shape, d);
        let before = elements(shape.take(d));
        assert(shape[d] <= before * shape[d]) by (nonlinear_arith)
            requires before > 0, shape[d] >= 0;
    }
}

/// Every element has a place below the number of elements.
pub(crate) proof fn lemma_place_in_range(shape: Seq<usize>, index: Seq<int>)
    requires
        within(shape, index),
    ensures
        0 <= place(shape, index) < elements(shape),
    decreases shape.len(),
{
    reveal(elements);
    reveal(place);
    if shape.len() > 0 {
        let rest = shape.drop_last();
        let leading = index.drop_last();
        assert forall|d: int| 0 <= d < rest.len() implies 0 <= #[trigger] leading[d] < rest[d] by {
            assert(leading[d] == index[d]);
        }
        lemma_place_in_range(rest, leading);
        let (before, last) = (place(rest, leading), index.last());
        assert(0 <= last < shape.last()) by {
            assert(last == index[shape.len() - 1]);
        }
        assert(0 <= before * shape.last() + last < elements(rest) * shape.last()) by (nonlinear_arith)
            requires 0 <= before < elements(rest), 0 <= last < shape.last();
    }
}

/// Index of the element with place `p`.
#[verifier::opaque]
pub(crate) open spec fn index_at(shape: Seq<usize>, p: int) -> Seq<int>
    decreases shape.len(),
{
    if shape.len() == 0 {
        Seq::empty()
    } else {
        index_at(shape.drop_last(), p / shape.last() as int).push(p % shape.last() as int)
    }
}

/// Every place below the number of elements belongs to an element.
pub(crate) proof fn lemma_every_place(shape: Seq<usize>, p: int)
    requires
        nonempty(shape),
        0 <= p < elements(shape),
    ensures
        within(shape, index_at(shape, p)),
        place(shape, index_at(shape, p)) == p,
    decreases shape.len(),
{
    reveal(elements);
    reveal(place);
    reveal(index_at);
    if shape.len() > 0 {
        let rest = shape.drop_last();
        let last = shape.last() as int;
        assert(last > 0) by {
            assert(last == shape[shape.len() - 1]);
        }
        assert forall|d: int| 0 <= d < rest.len() implies 0 < #[trigger] rest[d] by {
            assert(rest[d] == shape[d]);
        }
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(p, last);
        let (before, number) = (p / last, p % last);
        assert(0 <= before < elements(rest)) by (nonlinear_arith)
            requires
                p == last * before + number,
                0 <= number < last,
                0 <= p < elements(rest) * last;
        lemma_every_place(rest, before);
        let index = index_at(shape, p);
        assert(index.drop_last() =~= index_at(rest, before));
        assert forall|d: int| 0 <= d < shape.len() implies 0 <= #[trigger] index[d] < shape[d] by {
            if d < rest.len() {
                assert(index[d] == index_at(rest, before)[d] && shape[d] == rest[d]);
            }
        }
        assert(before * last + number == p) by (nonlinear_arith)
            requires p == last * before + number;
    }
}

/// No two elements have the same place.
pub(crate) proof fn lemma_place_is_unique(shape: Seq<usize>, index: Seq<int>)
    requires
        within(shape, index),
    ensures
        index_at(shape, place(shape, index)) == index,
    decreases shape.len(),
{
    reveal(place);
    reveal(index_at);
    if shape.len() > 0 {
        let rest = shape.drop_last();
        let leading = index.drop_last();
        assert forall|d: int| 0 <= d < rest.len() implies 0 <= #[trigger] leading[d] < rest[d] by {
            assert(leading[d] == index[d]);
        }
        lemma_place_is_unique(rest, leading);
        let last = shape.last() as int;
        assert(0 <= index.last() < last) by {
            assert(index.last() == index[shape.len() - 1]);
        }
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            place(shape, index),
            last,
            place(rest, leading),
            index.last(),
        );
        assert(index_at(shape, place(shape, index)) =~= index);
    } else {
        assert(index =~= Seq::<int>::empty());
    }
}

/// A tensor has the same order as itself.
pub(crate) proof fn lemma_order_is_reflexive<B: Backend, const D: usize, K: BasicOps<B>>(
    tensor: Tensor<B, D, K>,
)
    ensures
        same_order(tensor, tensor),
{
    let shape = tensor.shape();
    assert forall|from: Seq<int>, to: Seq<int>|
        #![trigger tensor.at(from), tensor.at(to)]
        within(shape, from) && within(shape, to) && place(shape, from) == place(shape, to)
        implies tensor.at(to) == tensor.at(from) by {
        lemma_place_is_unique(shape, from);
        lemma_place_is_unique(shape, to);
    }
}

/// Two reshapes one after the other keep the order as one does.
pub(crate) proof fn lemma_order_is_transitive<
    B: Backend,
    const D: usize,
    const E: usize,
    const F: usize,
    K: BasicOps<B>,
>(first: Tensor<B, D, K>, second: Tensor<B, E, K>, third: Tensor<B, F, K>)
    requires
        nonempty(second.shape()),
        elements(second.shape()) == elements(first.shape()),
        same_order(first, second),
        same_order(second, third),
    ensures
        same_order(first, third),
{
    assert forall|from: Seq<int>, to: Seq<int>|
        #![trigger first.at(from), third.at(to)]
        within(first.shape(), from) && within(third.shape(), to)
            && place(first.shape(), from) == place(third.shape(), to)
        implies third.at(to) == first.at(from) by {
        let p = place(first.shape(), from);
        lemma_place_in_range(first.shape(), from);
        lemma_every_place(second.shape(), p);
        assert(second.at(index_at(second.shape(), p)) == first.at(from));
    }
}

/// Exchanging a dimension of extent one with a neighbour keeps the place of every element.
pub(crate) proof fn lemma_units_pass(shape: Seq<usize>, from: int)
    requires
        0 <= from,
        from + 1 < shape.len(),
        shape[from] == 1 || shape[from + 1] == 1,
    ensures
        elements(swapped(shape, from, from + 1)) == elements(shape),
        forall|index: Seq<int>| #[trigger] within(swapped(shape, from, from + 1), index) ==> {
            &&& within(shape, swapped(index, from, from + 1))
            &&& place(shape, swapped(index, from, from + 1))
                == place(swapped(shape, from, from + 1), index)
        },
{
    let after = swapped(shape, from, from + 1);
    // Where the dimension of extent one is before and after the exchange.
    let (unit, moved) = if shape[from] == 1 { (from, from + 1) } else { (from + 1, from) };
    let rest = shape.remove(unit);
    assert(rest.insert(unit, 1) =~= shape);
    assert(rest.insert(moved, 1) =~= after);
    lemma_inserted_elements(rest, unit);
    lemma_inserted_elements(rest, moved);
    assert forall|index: Seq<int>| #[trigger] within(after, index) implies {
        &&& within(shape, swapped(index, from, from + 1))
        &&& place(shape, swapped(index, from, from + 1)) == place(after, index)
    } by {
        let before = swapped(index, from, from + 1);
        assert(0 <= index[from] < after[from] && 0 <= index[from + 1] < after[from + 1]);
        let others = index.remove(moved);
        assert(others.insert(moved, 0) =~= index);
        assert(others.insert(unit, 0) =~= before);
        assert forall|d: int| 0 <= d < shape.len() implies 0 <= #[trigger] before[d] < shape[d] by {
            if d != from && d != from + 1 {
                assert(before[d] == index[d] && shape[d] == after[d]);
            }
        }
        lemma_inserted_place(rest, others, unit);
        lemma_inserted_place(rest, others, moved);
    }
}

/// Exchanging a dimension of extent one with a neighbour keeps the order of the elements.
pub(crate) proof fn lemma_exchange_keeps_order<
    B: Backend,
    const D: usize,
    const E: usize,
    K: BasicOps<B>,
>(tensor: Tensor<B, D, K>, before: Tensor<B, E, K>, after: Tensor<B, E, K>, from: int)
    requires
        0 <= from,
        from + 1 < before.shape().len(),
        before.shape()[from] == 1 || before.shape()[from + 1] == 1,
        nonempty(before.shape()),
        same_order(tensor, before),
        after.shape() == swapped(before.shape(), from, from + 1),
        forall|index: Seq<int>| within(after.shape(), index)
            ==> #[trigger] after.at(index) == before.at(swapped(index, from, from + 1)),
    ensures
        nonempty(after.shape()),
        elements(after.shape()) == elements(before.shape()),
        same_order(tensor, after),
{
    lemma_units_pass(before.shape(), from);
    assert forall|d: int| 0 <= d < after.shape().len() implies 0 < #[trigger] after.shape()[d] by {
        let source = if d == from { from + 1 } else if d == from + 1 { from } else { d };
        assert(after.shape()[d] == before.shape()[source]);
    }
    assert forall|index: Seq<int>, to: Seq<int>|
        #![trigger tensor.at(index), after.at(to)]
        within(tensor.shape(), index) && within(after.shape(), to)
            && place(tensor.shape(), index) == place(after.shape(), to)
        implies after.at(to) == tensor.at(index) by {
        assert(before.at(swapped(to, from, from + 1)) == tensor.at(index));
    }
}

/// Dimensions of extent one in front of a shape do not change the number of elements.
pub(crate) proof fn lemma_units_in_front(shape: Seq<usize>, extended: Seq<usize>)
    requires
        nonempty(shape),
        prepends(shape, extended),
    ensures
        nonempty(extended),
        elements(extended) == elements(shape),
    decreases extended.len(),
{
    assert forall|d: int| 0 <= d < extended.len() implies 0 < #[trigger] extended[d] by {
        let added = extended.len() - shape.len();
        if d >= added {
            assert(extended[d] == shape[d - added]);
        }
    }
    if extended.len() == shape.len() {
        assert(extended =~= shape);
    } else {
        let rest = extended.remove(0);
        assert forall|d: int| 0 <= d < rest.len() implies #[trigger] rest[d]
            == if d < rest.len() - shape.len() { 1 } else { shape[d - (rest.len() - shape.len())] } by {
            assert(rest[d] == extended[d + 1]);
        }
        lemma_units_in_front(shape, rest);
        assert(rest.insert(0, 1) =~= extended);
        lemma_inserted_elements(rest, 0);
    }
}

/// A dimension of extent one changes neither the number of elements nor any place.
pub(crate) proof fn lemma_inserted_axis(shape: Seq<usize>, axis: int)
    requires
        nonempty(shape),
        0 <= axis <= shape.len(),
    ensures
        nonempty(shape.insert(axis, 1)),
        elements(shape.insert(axis, 1)) == elements(shape),
        forall|index: Seq<int>| #[trigger] within(shape, index) ==> {
            &&& within(shape.insert(axis, 1), index.insert(axis, 0))
            &&& place(shape.insert(axis, 1), index.insert(axis, 0)) == place(shape, index)
        },
{
    let extended = shape.insert(axis, 1);
    assert forall|d: int| 0 <= d < extended.len() implies 0 < #[trigger] extended[d] by {
        if d < axis {
            assert(extended[d] == shape[d]);
        } else if d > axis {
            assert(extended[d] == shape[d - 1]);
        }
    }
    lemma_inserted_elements(shape, axis);
    assert forall|index: Seq<int>| #[trigger] within(shape, index) implies {
        &&& within(extended, index.insert(axis, 0))
        &&& place(extended, index.insert(axis, 0)) == place(shape, index)
    } by {
        let inserted = index.insert(axis, 0);
        assert forall|d: int| 0 <= d < extended.len() implies 0 <= #[trigger] inserted[d] < extended[d] by {
            if d < axis {
                assert(inserted[d] == index[d] && extended[d] == shape[d]);
            } else if d > axis {
                assert(inserted[d] == index[d - 1] && extended[d] == shape[d - 1]);
            }
        }
        lemma_inserted_place(shape, index, axis);
    }
}

/// A dimension of extent one does not change the number of elements.
pub(crate) proof fn lemma_inserted_elements(shape: Seq<usize>, axis: int)
    requires
        0 <= axis <= shape.len(),
    ensures
        elements(shape.insert(axis, 1)) == elements(shape),
    decreases shape.len(),
{
    reveal(elements);
    let extended = shape.insert(axis, 1);
    if axis == shape.len() {
        assert(extended.drop_last() =~= shape);
    } else {
        assert(extended.drop_last() =~= shape.drop_last().insert(axis, 1));
        assert(extended.last() == shape.last());
        lemma_inserted_elements(shape.drop_last(), axis);
    }
}

/// A dimension of extent one does not change the place of an element.
pub(crate) proof fn lemma_inserted_place(shape: Seq<usize>, index: Seq<int>, axis: int)
    requires
        index.len() == shape.len(),
        0 <= axis <= shape.len(),
    ensures
        place(shape.insert(axis, 1), index.insert(axis, 0)) == place(shape, index),
    decreases shape.len(),
{
    reveal(place);
    let extended = shape.insert(axis, 1);
    let inserted = index.insert(axis, 0);
    if axis == shape.len() {
        assert(extended.drop_last() =~= shape);
        assert(inserted.drop_last() =~= index);
    } else {
        assert(extended.drop_last() =~= shape.drop_last().insert(axis, 1));
        assert(inserted.drop_last() =~= index.drop_last().insert(axis, 0));
        assert(extended.last() == shape.last() && inserted.last() == index.last());
        lemma_inserted_place(shape.drop_last(), index.drop_last(), axis);
    }
}

/// Exchanging the second and the third entry of an index.
pub(crate) proof fn lemma_swapped_rows(b: int, h: int, t: int, c: int)
    ensures
        swapped(cell(b, h, t, c), 1, 2) == cell(b, t, h, c),
{
    assert(swapped(cell(b, h, t, c), 1, 2) =~= cell(b, t, h, c));
}

/// `n = (n / d) · d` when `d` divides `n`.
pub(crate) proof fn lemma_exact_quotient(value: int, divisor: int)
    requires
        value >= 0,
        divisor > 0,
        value % divisor == 0,
    ensures
        (value / divisor) * divisor == value,
        0 <= value / divisor <= value,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(value, divisor);
    assert(divisor * (value / divisor) == (value / divisor) * divisor) by (nonlinear_arith);
    assert(value / divisor <= value) by (nonlinear_arith)
        requires (value / divisor) * divisor == value, divisor > 0, value >= 0;
    assert(value / divisor >= 0) by (nonlinear_arith)
        requires (value / divisor) * divisor == value, divisor > 0, value >= 0;
}

/// The row-major place in three and in four dimensions, written out.
pub(crate) proof fn lemma_places(shape: Seq<usize>, index: Seq<int>)
    requires
        shape.len() == index.len(),
        shape.len() == 3 || shape.len() == 4,
    ensures
        shape.len() == 3 ==> {
            &&& elements(shape) == shape[0] * shape[1] * shape[2]
            &&& place(shape, index) == (index[0] * shape[1] + index[1]) * shape[2] + index[2]
        },
        shape.len() == 4 ==> {
            &&& elements(shape) == shape[0] * shape[1] * shape[2] * shape[3]
            &&& place(shape, index)
                == ((index[0] * shape[1] + index[1]) * shape[2] + index[2]) * shape[3] + index[3]
        },
{
    reveal_with_fuel(elements, 6);
    reveal_with_fuel(place, 6);
}

/// Splitting channels keeps the number of elements.
pub(crate) proof fn lemma_same_elements(
    batch: usize,
    tokens: usize,
    heads: usize,
    width: usize,
    channels: usize,
)
    requires
        heads * width == channels,
    ensures
        elements(seq![batch, tokens, heads, width]) == elements(seq![batch, tokens, channels]),
{
    lemma_places(seq![batch, tokens, heads, width], seq![0, 0, 0, 0]);
    lemma_places(seq![batch, tokens, channels], seq![0, 0, 0]);
    assert(batch * tokens * heads * width == batch * tokens * channels) by (nonlinear_arith)
        requires heads * width == channels;
}

/// Splitting channels keeps the place of every element.
pub(crate) proof fn lemma_same_place(
    batch: usize,
    tokens: usize,
    heads: usize,
    width: usize,
    channels: usize,
    b: int,
    t: int,
    h: int,
    c: int,
)
    requires
        heads * width == channels,
        within(seq![batch, tokens, heads, width], cell(b, t, h, c)),
    ensures
        within(seq![batch, tokens, channels], entry(b, t, h * width + c)),
        place(seq![batch, tokens, heads, width], cell(b, t, h, c))
            == place(seq![batch, tokens, channels], entry(b, t, h * width + c)),
{
    let index = cell(b, t, h, c);
    let shape = seq![batch, tokens, heads, width];
    assert(0 <= index[0] < shape[0] && 0 <= index[1] < shape[1]);
    assert(0 <= index[2] < shape[2] && 0 <= index[3] < shape[3]);
    lemma_places(shape, index);
    lemma_places(seq![batch, tokens, channels], entry(b, t, h * width + c));
    assert(0 <= h * width + c < channels) by (nonlinear_arith)
        requires heads * width == channels, 0 <= h < heads, 0 <= c < width;
    assert(((b * tokens + t) * heads + h) * width + c
        == (b * tokens + t) * channels + (h * width + c)) by (nonlinear_arith)
        requires heads * width == channels;
}

} // verus!

#[cfg(test)]
#[path = "layout_tests.rs"]
mod tests;
