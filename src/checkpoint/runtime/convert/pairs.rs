//! Which scalar conversions exist, and how wide their scalars are.
//!
//! Plan validation, which runs before anything is read, and the conversion kernels must
//! agree about the pairs of dtypes they accept: a pair that validation accepts and the
//! kernels reject would fail in the middle of a load, and a pair with a wrong width would
//! read or write the wrong bytes. Both take the pairs from this file. The planner
//! (`mapping`) states the same rules again in its own code, which these proofs do not
//! cover. This file has no dependency but the scalar dtypes, so Verus can check it in place
//! through `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! - [`conversion`] succeeds exactly for equal dtypes of whole bytes and for distinct
//!   dtypes that are both castable floats. Its result has exactly the source's and the
//!   target's scalar widths. So integers are never reinterpreted, and equal dtypes never
//!   pass through a floating-point value.
//! - [`accepts_cast`], the rule of plan validation, holds for every pair that
//!   [`conversion`] accepts, and the only further pairs are equal dtypes narrower than a
//!   byte, which have no Burn storage. A validated plan therefore always has its kernel.
//! - `lemma_in_place_keeps_the_width`: whenever the executor converts in place, the source
//!   and target scalars have the same width, so no slot overlaps another.
//! - [`decodes_mxfp4`] accepts exactly U8 blocks, U8 or F8_E8M0 scales, and a castable
//!   target.
//! - [`decodes_fp8`] accepts exactly F8_E4M3 codes, scales of a dtype whose values are F32
//!   values, and a castable target. Only such scales are widened to F32 without rounding.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::checkpoint::dtype::TensorDType;
#[cfg(verus_keep_ghost)]
use crate::checkpoint::dtype::{castable, half_width_float, scales_fp8, width_bits};

/// One supported map from a stored scalar to a native one.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Conversion {
    /// Keeps the bytes of one-byte scalars.
    Keep1,
    /// Keeps the bits of two-byte scalars.
    Keep2,
    /// Keeps the bits of four-byte scalars.
    Keep4,
    /// Keeps the bits of eight-byte scalars.
    Keep8,
    /// Casts F16 to BF16.
    F16ToBf16,
    /// Casts F16 to F32.
    F16ToF32,
    /// Casts F16 to F64.
    F16ToF64,
    /// Casts BF16 to F16.
    Bf16ToF16,
    /// Casts BF16 to F32.
    Bf16ToF32,
    /// Casts BF16 to F64.
    Bf16ToF64,
    /// Casts F32 to F16.
    F32ToF16,
    /// Casts F32 to BF16.
    F32ToBf16,
    /// Casts F32 to F64.
    F32ToF64,
    /// Casts F64 to F16.
    F64ToF16,
    /// Casts F64 to BF16.
    F64ToBf16,
    /// Casts F64 to F32.
    F64ToF32,
}

/// Why a pair of dtypes has no conversion.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConversionFault {
    /// The dtypes are equal, but their scalars are narrower than a byte.
    SubByte,
    /// The dtypes differ and at least one of them is not a castable float.
    Reinterpretation,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the bytes `(source, target)` of one scalar of a conversion.
pub(super) open spec fn scalar_bytes(conversion: Conversion) -> (int, int) {
    match conversion {
        Conversion::Keep1 => (1, 1),
        Conversion::Keep2 | Conversion::F16ToBf16 | Conversion::Bf16ToF16 => (2, 2),
        Conversion::Keep4 => (4, 4),
        Conversion::Keep8 => (8, 8),
        Conversion::F16ToF32 | Conversion::Bf16ToF32 => (2, 4),
        Conversion::F16ToF64 | Conversion::Bf16ToF64 => (2, 8),
        Conversion::F32ToF16 | Conversion::F32ToBf16 => (4, 2),
        Conversion::F32ToF64 => (4, 8),
        Conversion::F64ToF16 | Conversion::F64ToBf16 => (8, 2),
        Conversion::F64ToF32 => (8, 4),
    }
}

/// Specification: the pair of dtypes that a cast converts, `None` for a kept format.
pub(super) open spec fn cast_pair(conversion: Conversion) -> Option<(TensorDType, TensorDType)> {
    match conversion {
        Conversion::Keep1 | Conversion::Keep2 | Conversion::Keep4 | Conversion::Keep8 => None,
        Conversion::F16ToBf16 => Some((TensorDType::F16, TensorDType::BF16)),
        Conversion::F16ToF32 => Some((TensorDType::F16, TensorDType::F32)),
        Conversion::F16ToF64 => Some((TensorDType::F16, TensorDType::F64)),
        Conversion::Bf16ToF16 => Some((TensorDType::BF16, TensorDType::F16)),
        Conversion::Bf16ToF32 => Some((TensorDType::BF16, TensorDType::F32)),
        Conversion::Bf16ToF64 => Some((TensorDType::BF16, TensorDType::F64)),
        Conversion::F32ToF16 => Some((TensorDType::F32, TensorDType::F16)),
        Conversion::F32ToBf16 => Some((TensorDType::F32, TensorDType::BF16)),
        Conversion::F32ToF64 => Some((TensorDType::F32, TensorDType::F64)),
        Conversion::F64ToF16 => Some((TensorDType::F64, TensorDType::F16)),
        Conversion::F64ToBf16 => Some((TensorDType::F64, TensorDType::BF16)),
        Conversion::F64ToF32 => Some((TensorDType::F64, TensorDType::F32)),
    }
}

/// Specification: the pair has a kernel.
pub(super) open spec fn convertible(source: TensorDType, target: TensorDType) -> bool {
    if source == target {
        width_bits(source) >= 8
    } else {
        castable(source) && castable(target)
    }
}

/// Specification: the pair passes plan validation.
pub(super) open spec fn cast_accepted(source: TensorDType, target: TensorDType) -> bool {
    source == target || (castable(source) && castable(target))
}

/// A validated pair has a kernel unless its scalars are narrower than a byte.
pub(super) proof fn lemma_validated_pairs_are_convertible(source: TensorDType, target: TensorDType)
    ensures
        convertible(source, target) ==> cast_accepted(source, target),
        cast_accepted(source, target) && !convertible(source, target) ==> {
            source == target && width_bits(source) < 8
        },
{
}

/// A pair that the executor converts in place has a kernel with equal scalar widths.
///
/// The premise is the verified meaning of `TensorDType::converts_in_place_to`.
pub(super) proof fn lemma_in_place_keeps_the_width(
    source: TensorDType,
    target: TensorDType,
    conversion: Conversion,
)
    requires
        source == target || (half_width_float(source) && half_width_float(target)),
        8 * scalar_bytes(conversion).0 == width_bits(source),
        8 * scalar_bytes(conversion).1 == width_bits(target),
    ensures
        scalar_bytes(conversion).0 == scalar_bytes(conversion).1,
{
}

} // verus!

/// Selects the conversion of a `source` scalar to a `target` scalar.
///
/// Verified: succeeds exactly for equal whole-byte dtypes, whose bits are kept, and for
/// distinct castable floats, whose variant names the pair. The widths of the result are
/// those of the two dtypes. The fault tells equal sub-byte dtypes from all other pairs.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(selected =>
    ensures
        selected is Ok <==> convertible(source, target),
        match selected {
            Ok(conversion) => {
                &&& 8 * scalar_bytes(conversion).0 == width_bits(source)
                &&& 8 * scalar_bytes(conversion).1 == width_bits(target)
                &&& cast_pair(conversion)
                    == (if source == target { None } else { Some((source, target)) })
            },
            Err(ConversionFault::SubByte) => source == target && width_bits(source) < 8,
            Err(ConversionFault::Reinterpretation) => {
                source != target && !(castable(source) && castable(target))
            },
        }
))]
pub(super) fn conversion(
    source: TensorDType,
    target: TensorDType,
) -> Result<Conversion, ConversionFault> {
    use TensorDType::{BF16, F16, F32, F64};

    // Discriminant comparison: derived `==` is not available to verified code.
    if source as u8 == target as u8 {
        return match source.bits() {
            8 => Ok(Conversion::Keep1),
            16 => Ok(Conversion::Keep2),
            32 => Ok(Conversion::Keep4),
            64 => Ok(Conversion::Keep8),
            _ => Err(ConversionFault::SubByte),
        };
    }
    match (source, target) {
        (F16, BF16) => Ok(Conversion::F16ToBf16),
        (F16, F32) => Ok(Conversion::F16ToF32),
        (F16, F64) => Ok(Conversion::F16ToF64),
        (BF16, F16) => Ok(Conversion::Bf16ToF16),
        (BF16, F32) => Ok(Conversion::Bf16ToF32),
        (BF16, F64) => Ok(Conversion::Bf16ToF64),
        (F32, F16) => Ok(Conversion::F32ToF16),
        (F32, BF16) => Ok(Conversion::F32ToBf16),
        (F32, F64) => Ok(Conversion::F32ToF64),
        (F64, F16) => Ok(Conversion::F64ToF16),
        (F64, BF16) => Ok(Conversion::F64ToBf16),
        (F64, F32) => Ok(Conversion::F64ToF32),
        _ => Err(ConversionFault::Reinterpretation),
    }
}

/// Returns whether plan validation accepts loading `source` values as `target`.
///
/// Equal dtypes are accepted here whatever their width; whether Burn can store the dtype
/// at all is a separate check of the same validation.
///
/// Verified: true exactly for equal dtypes and for two castable floats.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(accepted =>
    ensures
        accepted == cast_accepted(source, target),
))]
pub(super) fn accepts_cast(source: TensorDType, target: TensorDType) -> bool {
    source as u8 == target as u8 || (source.is_castable_float() && target.is_castable_float())
}

/// Returns whether an MXFP4 pair of `blocks` and `scales` can be decoded into `target`.
///
/// Verified: true exactly for U8 blocks, U8 or F8_E8M0 scales, and a castable target.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(decodable =>
    ensures
        decodable == (blocks is U8 && (scales is U8 || scales is F8_E8M0) && castable(target)),
))]
pub(crate) fn decodes_mxfp4(blocks: TensorDType, scales: TensorDType, target: TensorDType) -> bool {
    matches!(blocks, TensorDType::U8)
        && matches!(scales, TensorDType::U8 | TensorDType::F8_E8M0)
        && target.is_castable_float()
}

/// Returns whether FP8 `codes` with these `scales` can be decoded into `target`.
///
/// Verified: true exactly for F8_E4M3 codes, scales in F32, BF16, F16, or F8_E8M0, and a
/// castable target.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(decodable =>
    ensures
        decodable == (codes is F8_E4M3 && scales_fp8(scales) && castable(target)),
))]
pub(crate) fn decodes_fp8(codes: TensorDType, scales: TensorDType, target: TensorDType) -> bool {
    matches!(codes, TensorDType::F8_E4M3) && scales.holds_fp8_scales() && target.is_castable_float()
}

#[cfg(test)]
#[path = "pairs_tests.rs"]
mod tests;
