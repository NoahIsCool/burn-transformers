//! The supported symmetric grids: precisions, group sizes, and packed layouts.
//!
//! A precision of `b` bits uses the integer codes `[-q_max, q_max]` with
//! `q_max = 2^(b - 1) - 1`, that is 127 for Q8 and 7 for Q4. The one remaining
//! two's-complement code `-2^(b - 1)` is never written, so that reading it shows
//! corruption. A group of values that share a scale has 32, 64, or 128 values.
//!
//! These types are read from the JSON of an untrusted artifact, and everything
//! that is counted, allocated, or indexed for a packed tensor follows from them.
//! Their fields are private or closed, and Verus checks this file in place through
//! `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! - A [`QuantizationGroupSize`] is 32, 64, or 128 wherever it exists: that is a
//!   proved invariant of the type, so [`QuantizationGroupSize::get`] never returns
//!   zero, never exceeds [`QuantizationGroupSize::MAX`] (the length of the stack
//!   buffer that decodes one group), and is a multiple of eight. `MAX` is itself a
//!   size, so the buffer is no longer than the largest group needs
//!   (`lemma_max_is_the_largest_size`).
//! - [`group_size`] accepts exactly the three sizes and keeps the value.
//! - [`SymmetricQuantization::qmax`] is the largest code the stored width can hold,
//!   and its negation is one above the reserved code, so no code of the grid is ever
//!   the reserved one.
//! - [`packed_layout`] names the layout that stores the precision's code width.

#[cfg(not(verus_keep_ghost))]
use serde::{Deserialize, Serialize};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::checkpoint::quantization::packing::CodeWidth;
#[cfg(verus_keep_ghost)]
use crate::checkpoint::quantization::packing::reserved_value;

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: `value` is one of the group sizes a sidecar may use.
pub open spec fn supported_size(value: int) -> bool {
    value == 32 || value == 64 || value == 128
}

/// Specification: the code width that stores a precision.
pub(crate) open spec fn width_of(scheme: SymmetricQuantization) -> CodeWidth {
    match scheme {
        SymmetricQuantization::Q8 => CodeWidth::Byte,
        SymmetricQuantization::Q4 => CodeWidth::Nibble,
    }
}

/// Specification: the code width that a persisted layout describes.
pub(crate) open spec fn layout_width(layout: PackedValueLayout) -> CodeWidth {
    match layout {
        PackedValueLayout::SignedI8TwosComplement => CodeWidth::Byte,
        PackedValueLayout::SignedI4TwosComplementLowNibbleFirst => CodeWidth::Nibble,
    }
}

impl QuantizationGroupSize {
    /// Specification: the number of values in a full group.
    pub closed spec fn values(self) -> int {
        self.0 as int
    }

    /// Invariant of the type: only the supported sizes exist.
    #[verifier::type_invariant]
    spec fn is_supported(self) -> bool {
        supported_size(self.0 as int)
    }
}

/// [`QuantizationGroupSize::MAX`] is a supported size, and no supported size is larger.
pub proof fn lemma_max_is_the_largest_size(size: int)
    ensures
        supported_size(QuantizationGroupSize::MAX as int),
        supported_size(size) ==> size <= QuantizationGroupSize::MAX,
{
}

/// The codes `[-qmax, qmax]` are all the codes of the stored width except the reserved one.
pub(crate) proof fn lemma_grid_avoids_the_reserved_code(scheme: SymmetricQuantization, code: int)
    ensures
        ({
            let qmax: int = if scheme is Q8 { 127 } else { 7 };
            let reserved = reserved_value(width_of(scheme));
            -qmax <= code <= qmax <==> reserved < code < -reserved
        }),
{
}

/// Every supported size is a multiple of eight.
///
/// A row that ends on a group boundary therefore also ends on a boundary of packed
/// `u32` words, which hold four Q8 or eight Q4 codes.
pub proof fn lemma_whole_groups_fill_words(columns: int, size: int)
    requires
        supported_size(size),
        columns % size == 0,
    ensures
        columns % 4 == 0,
        columns % 8 == 0,
{
    if size == 32 {
        assert(columns % 32 == 0 ==> columns % 8 == 0 && columns % 4 == 0);
    } else if size == 64 {
        assert(columns % 64 == 0 ==> columns % 8 == 0 && columns % 4 == 0);
    } else {
        assert(columns % 128 == 0 ==> columns % 8 == 0 && columns % 4 == 0);
    }
}

} // verus!

/// Symmetric integer precision used for a weight tensor.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(verus_keep_ghost),
    derive(Serialize, Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum SymmetricQuantization {
    /// One signed byte per value, with usable codes `[-127, 127]`.
    Q8,
    /// One signed four-bit value per element, with usable codes `[-7, 7]`.
    Q4,
}

impl SymmetricQuantization {
    /// Returns the largest-magnitude integer code used by the symmetric grid.
    ///
    /// Verified: 127 for Q8 and 7 for Q4. `lemma_grid_avoids_the_reserved_code` adds that
    /// no code in `[-qmax, qmax]` is the reserved one of the stored width.
    #[must_use]
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(code =>
        ensures
            self is Q8 ==> code == 127,
            self is Q4 ==> code == 7,
    ))]
    pub const fn qmax(self) -> i8 {
        match self {
            Self::Q8 => 127,
            Self::Q4 => 7,
        }
    }

    /// Maps this precision to the packed code width that stores it.
    ///
    /// Q8 stores one two's-complement code per byte and Q4 two codes per byte,
    /// low nibble first; every packed-length, wire-count, and code-validation
    /// computation takes its width from here.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(width =>
        ensures
            width == width_of(self),
    ))]
    pub(crate) const fn code_width(self) -> CodeWidth {
        match self {
            Self::Q8 => CodeWidth::Byte,
            Self::Q4 => CodeWidth::Nibble,
        }
    }
}

/// Bit-level ordering of signed quantized values.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(verus_keep_ghost),
    derive(Serialize, Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum PackedValueLayout {
    /// One two's-complement `i8` code in each byte.
    SignedI8TwosComplement,
    /// Two four-bit two's-complement codes, even index in the low nibble.
    SignedI4TwosComplementLowNibbleFirst,
}

/// Maps a precision to its sole canonical two's-complement byte layout.
///
/// Verified: the layout that stores exactly the precision's code width.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(layout =>
    ensures
        layout_width(layout) == width_of(scheme),
))]
pub(crate) fn packed_layout(scheme: SymmetricQuantization) -> PackedValueLayout {
    match scheme {
        SymmetricQuantization::Q8 => PackedValueLayout::SignedI8TwosComplement,
        SymmetricQuantization::Q4 => PackedValueLayout::SignedI4TwosComplementLowNibbleFirst,
    }
}

/// Number of flattened values sharing one symmetric scale.
///
/// Restricting this parameter to a small vocabulary makes persisted artifacts
/// predictable for future kernels while retaining useful accuracy/size tradeoffs.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(not(verus_keep_ghost), derive(Serialize), serde(transparent))]
pub struct QuantizationGroupSize(
    /// Validated group size: exactly 32, 64, or 128 scalar values.
    usize,
);

/// Default number of contiguous values per scale: 64.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures
        DEFAULT_GROUP_SIZE.values() == 64,
))]
pub(crate) const DEFAULT_GROUP_SIZE: QuantizationGroupSize = QuantizationGroupSize(64);

/// Creates a group size, or returns `None` for an unsupported number of values.
///
/// Verified: succeeds exactly for 32, 64, and 128, and keeps the value.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(size =>
    ensures
        match size {
            Some(size) => supported_size(value as int) && size.values() == value,
            None => !supported_size(value as int),
        }
))]
pub(crate) fn group_size(value: usize) -> Option<QuantizationGroupSize> {
    match value {
        32 | 64 | 128 => Some(QuantizationGroupSize(value)),
        _ => None,
    }
}

impl QuantizationGroupSize {
    /// Largest supported group size; bounds per-group stack buffers.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    pub const MAX: usize = 128;

    /// Returns the number of contiguous flattened values in a full group.
    ///
    /// Verified: 32, 64, or 128.
    #[must_use]
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(size =>
        ensures
            size == self.values(),
            supported_size(size as int),
            0 < size <= QuantizationGroupSize::MAX,
    ))]
    pub const fn get(self) -> usize {
        #[cfg(verus_keep_ghost)]
        proof! {
            use_type_invariant(self);
        }
        self.0
    }

    /// Returns the group size in the `u64` domain of the wire-count arithmetic.
    ///
    /// Verified: the same 32, 64, or 128, so this widening is exact on every host and
    /// needs no fallible conversion.
    #[must_use]
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(size =>
        ensures
            size == self.values(),
            supported_size(size as int),
    ))]
    pub(crate) const fn get_u64(self) -> u64 {
        #[cfg(verus_keep_ghost)]
        proof! {
            use_type_invariant(self);
        }
        self.0 as u64
    }
}

#[cfg(test)]
#[path = "grid_tests.rs"]
mod tests;
