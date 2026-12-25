//! Strided rows of a rank-four host buffer, and the channel pairs of split-half RoPE.
//!
//! A Flex tensor is one buffer with a start offset and one stride per axis.
//! Element `[b, h, t, j]` of a `[batch, heads, sequence, channel]` operand is
//! stored at
//!
//! ```text
//! offset + b·s0 + h·s1 + t·s2 + j·s3
//! ```
//!
//! That one formula covers contiguous tensors, heads-swapped views (`s1 < s2`),
//! and slices (`offset > 0`, or strides wider than the row).
//!
//! # Verified with Verus
//!
//! `verus/position.rs` proves, in place:
//!
//! * [`StridedRows::row_start`] followed by [`StridedRows::at`] reads exactly
//!   the element that the formula names, without overflow and inside the
//!   buffer, and [`StridedRows::contiguous_row`] lends the same channels as a
//!   slice exactly when they are adjacent;
//! * a layout whose last element is inside the buffer holds every element
//!   (`lemma_layouts_hold_every_element`), so the kernel only relies on Flex's
//!   own guarantee for the last one;
//! * [`rotation_partner`] pairs channel `j < half` with `j + half` and back,
//!   with a minus sign only for the first of the two
//!   (`lemma_rotation_partners_are_mutual`): each complex pair turns into
//!   itself, and no channel at or beyond `2·half` is touched.
//!
//! The sums and products of the rotation are floating point; the tests of the
//! kernel compare them bit for bit with the broadcast formulation.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// A rank-four operand's typed buffer with its non-negative strides and offset.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(super) struct StridedRows<'a, E> {
    /// The whole host buffer, indexed through `offset` and `strides`.
    pub(super) storage: &'a [E],
    /// Element strides of `[batch, heads, sequence, channel]`.
    pub(super) strides: [usize; 4],
    /// Element offset of index `[0, 0, 0, 0]`.
    pub(super) offset: usize,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Storage index of element `[batch, head, token, channel]`.
pub open spec fn element_index(
    strides: Seq<usize>,
    offset: int,
    batch: int,
    head: int,
    token: int,
    channel: int,
) -> int {
    offset + batch * strides[0] + head * strides[1] + token * strides[2] + channel * strides[3]
}

/// Index `[batch, head, token, channel]` lies inside `shape`.
pub open spec fn in_shape(
    shape: (int, int, int, int),
    batch: int,
    head: int,
    token: int,
    channel: int,
) -> bool {
    0 <= batch < shape.0 && 0 <= head < shape.1 && 0 <= token < shape.2 && 0 <= channel < shape.3
}

/// If the last element of a shape is inside the buffer, every element is.
///
/// Strides are not negative, so no index exceeds that of the last element.
pub proof fn lemma_layouts_hold_every_element(
    strides: Seq<usize>,
    offset: int,
    shape: (int, int, int, int),
    length: int,
    batch: int,
    head: int,
    token: int,
    channel: int,
)
    requires
        strides.len() == 4,
        offset >= 0,
        in_shape(shape, batch, head, token, channel),
        element_index(strides, offset, shape.0 - 1, shape.1 - 1, shape.2 - 1, shape.3 - 1) < length,
    ensures
        0 <= element_index(strides, offset, batch, head, token, channel) < length,
{
    lemma_stride_products_grow(batch, shape.0 - 1, strides[0] as int);
    lemma_stride_products_grow(head, shape.1 - 1, strides[1] as int);
    lemma_stride_products_grow(token, shape.2 - 1, strides[2] as int);
    lemma_stride_products_grow(channel, shape.3 - 1, strides[3] as int);
}

/// A non-negative stride keeps the order of indices.
proof fn lemma_stride_products_grow(index: int, last: int, stride: int)
    requires
        0 <= index <= last,
        stride >= 0,
    ensures
        0 <= index * stride <= last * stride,
{
    assert(0 <= index * stride <= last * stride) by (nonlinear_arith)
        requires
            0 <= index <= last,
            stride >= 0,
    ;
}

/// The two channels of a complex pair are each other's partners, with opposite signs.
///
/// Channel `i < half` is the real and `i + half` the imaginary part of pair
/// `i`, which split-half RoPE turns by its angle:
/// `(x_i, x_{i+half})` becomes
/// `(x_i cos - x_{i+half} sin, x_{i+half} cos + x_i sin)`.
pub proof fn lemma_rotation_partners_are_mutual(channel: int, half: int)
    requires
        0 <= channel < 2 * half,
    ensures
        ({
            let (partner, negated) = spec_rotation_partner(channel, half);
            &&& 0 <= partner < 2 * half
            &&& partner != channel
            &&& partner % half == channel % half
            &&& spec_rotation_partner(partner, half) == (channel, !negated)
        }),
{
    if channel < half {
        vstd::arithmetic::div_mod::lemma_mod_add_multiples_vanish(channel, half);
    } else {
        vstd::arithmetic::div_mod::lemma_mod_add_multiples_vanish(channel - half, half);
    }
}

/// `rotate_half` as a map of channels: the source of `channel`, and whether it is negated.
pub open spec fn spec_rotation_partner(channel: int, half: int) -> (int, bool) {
    if channel < half {
        (channel + half, true)
    } else {
        (channel - half, false)
    }
}

} // verus!

impl<'a, E: Copy> StridedRows<'a, E> {
    /// Storage index of channel zero of row `(batch, head, token)`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(start =>
        requires
            element_index(
                self.strides@,
                self.offset as int,
                batch as int,
                head as int,
                token as int,
                0,
            ) <= usize::MAX,
        ensures
            start == element_index(
                self.strides@,
                self.offset as int,
                batch as int,
                head as int,
                token as int,
                0,
            ),
    ))]
    pub(super) fn row_start(&self, batch: usize, head: usize, token: usize) -> usize {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_stride_products_grow(batch as int, batch as int, self.strides[0] as int);
            lemma_stride_products_grow(head as int, head as int, self.strides[1] as int);
            lemma_stride_products_grow(token as int, token as int, self.strides[2] as int);
        }
        self.offset + batch * self.strides[0] + head * self.strides[1] + token * self.strides[2]
    }

    /// Channel `channel` of the row starting at `start`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(value =>
        requires
            start + channel * self.strides@[3] < self.storage.len(),
        ensures
            value == self.storage@[start + channel * self.strides@[3]],
    ))]
    pub(super) fn at(&self, start: usize, channel: usize) -> E {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_stride_products_grow(channel as int, channel as int, self.strides[3] as int);
        }
        self.storage[start + channel * self.strides[3]]
    }

    /// The row starting at `start` as a slice of `length` channels, when channels are adjacent.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(row =>
        requires
            self.strides@[3] == 1 ==> start + length <= self.storage.len(),
        ensures
            row is Some == (self.strides@[3] == 1),
            row matches Some(row) ==> {
                &&& row@.len() == length
                &&& forall|channel: int| 0 <= channel < length ==> #[trigger] row@[channel]
                    == self.storage@[start + channel * self.strides@[3]]
            },
    ))]
    pub(super) fn contiguous_row(&self, start: usize, length: usize) -> Option<&'a [E]> {
        if self.strides[3] != 1 {
            return None;
        }
        Some(&self.storage[start..start + length])
    }
}

/// Returns the channel that rotation mixes into `channel`, and whether it enters negated.
///
/// `half` is the number of complex pairs. This is `rotate_half`, which maps the
/// halves `(x_real, x_imaginary)` to `(-x_imaginary, x_real)`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires
        channel < 2 * half <= usize::MAX,
    ensures
        (result.0 as int, result.1) == spec_rotation_partner(channel as int, half as int),
        result.0 < 2 * half,
))]
pub(super) fn rotation_partner(channel: usize, half: usize) -> (usize, bool) {
    if channel < half {
        (channel + half, true)
    } else {
        (channel - half, false)
    }
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
