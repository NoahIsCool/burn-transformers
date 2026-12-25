//! Floating-point formats that the quantizer reads, and their SafeTensors names.
//!
//! A packed tensor records the format its values had before quantization. A strict
//! load plan names formats with [`TensorDType`] instead, and the two vocabularies
//! differ: the quantizer accepts only the four castable formats, and Burn's `Flex32`
//! has no SafeTensors spelling. Conversion maps a planned dtype to the recorded one,
//! and loading maps it back to compare the artifact with the plan.
//!
//! Verus checks this file in place through `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! - [`source_float_dtype`] accepts exactly F16, BF16, F32, and F64, the dtypes that the
//!   loader can cast.
//! - [`source_tensor_dtype`] is its inverse: a dtype that conversion recorded is read back
//!   as itself, distinct formats keep distinct names, and only `Flex32` has none.
//! - [`SourceFloatDType::byte_width`] is the stored width of that dtype in whole bytes.

#[cfg(not(verus_keep_ghost))]
use serde::{Deserialize, Serialize};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::checkpoint::dtype::TensorDType;
#[cfg(verus_keep_ghost)]
use crate::checkpoint::dtype::{castable, width_bits};

/// Floating-point representation presented to the quantizer.
///
/// Architecture-aware conversion records the post-transform value. For example,
/// a BF16 checkpoint loaded through `Cast(F16)` is recorded as F16. Legacy
/// low-level writers record the dtype of the `TensorData` they receive.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(verus_keep_ghost),
    derive(Serialize, Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum SourceFloatDType {
    /// IEEE-754 half precision.
    F16,
    /// Brain floating point half precision.
    Bf16,
    /// IEEE-754 single precision.
    F32,
    /// Burn's single-precision storage with flexible compute precision.
    Flex32,
    /// IEEE-754 double precision, rounded to `f32` before quantization.
    F64,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the SafeTensors name of a source format, if it has one.
pub open spec fn tensor_dtype_of(format: SourceFloatDType) -> Option<TensorDType> {
    match format {
        SourceFloatDType::F16 => Some(TensorDType::F16),
        SourceFloatDType::Bf16 => Some(TensorDType::BF16),
        SourceFloatDType::F32 => Some(TensorDType::F32),
        SourceFloatDType::Flex32 => None,
        SourceFloatDType::F64 => Some(TensorDType::F64),
    }
}

/// Distinct source formats never share a SafeTensors name, so comparing names loses nothing.
pub proof fn lemma_names_are_distinct(first: SourceFloatDType, second: SourceFloatDType)
    requires
        tensor_dtype_of(first) is Some,
        tensor_dtype_of(first) == tensor_dtype_of(second),
    ensures
        first == second,
{
}

} // verus!

impl SourceFloatDType {
    /// Returns the number of bytes occupied by one unpacked source value.
    ///
    /// Verified: the SafeTensors width of the same format in bytes, and four for Flex32.
    #[must_use]
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(bytes =>
        ensures
            match tensor_dtype_of(self) {
                Some(dtype) => 8 * bytes == width_bits(dtype),
                None => bytes == 4,
            }
    ))]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 | Self::Flex32 => 4,
            Self::F64 => 8,
        }
    }
}

/// Converts persisted source dtype metadata back to the strict plan vocabulary.
///
/// Verified: the dtype for which [`source_float_dtype`] recorded the format, and `None`
/// exactly for Flex32.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(dtype =>
    ensures
        dtype == tensor_dtype_of(format),
        dtype is None <==> format is Flex32,
))]
pub(crate) const fn source_tensor_dtype(format: SourceFloatDType) -> Option<TensorDType> {
    match format {
        SourceFloatDType::F16 => Some(TensorDType::F16),
        SourceFloatDType::Bf16 => Some(TensorDType::BF16),
        SourceFloatDType::F32 => Some(TensorDType::F32),
        SourceFloatDType::F64 => Some(TensorDType::F64),
        SourceFloatDType::Flex32 => None,
    }
}

/// Maps a planned float dtype to the quantizer's source-dtype vocabulary.
///
/// Verified: `Some` exactly for the four castable formats, and [`source_tensor_dtype`]
/// returns the planned dtype again.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(format =>
    ensures
        match format {
            Some(format) => castable(dtype) && tensor_dtype_of(format) == Some(dtype),
            None => !castable(dtype),
        }
))]
pub(crate) const fn source_float_dtype(dtype: TensorDType) -> Option<SourceFloatDType> {
    match dtype {
        TensorDType::F16 => Some(SourceFloatDType::F16),
        TensorDType::BF16 => Some(SourceFloatDType::Bf16),
        TensorDType::F32 => Some(SourceFloatDType::F32),
        TensorDType::F64 => Some(SourceFloatDType::F64),
        _ => None,
    }
}

#[cfg(test)]
#[path = "source_tests.rs"]
mod tests;
