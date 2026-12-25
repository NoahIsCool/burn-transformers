//! Order of the castable formats' ranges, and the first declared hazard of a plan.
//!
//! A binary format with `e` exponent bits and `m` explicit mantissa bits holds finite
//! magnitudes up to `(2 - 2^-m) · 2^(2^(e-1) - 1)`, which is the integer
//! `(2^(m+1) - 1) · 2^(2^(e-1) - 1 - m)` for each of F16, BF16, F32, and F64. The proofs
//! compare those integers with the order that [`range_exceeds`] lists as a table. This
//! needs no floating-point reasoning, so Verus can check this file in place through
//! `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! - [`range_exceeds`] holds exactly when both dtypes are castable and the first one's
//!   largest finite value is strictly larger.
//! - [`wider_dtypes`] lists F32 and BF16, in that order, exactly where they are wider than
//!   the hazard's dtype, and F64 exactly when neither is and F64 is.
//! - [`first_match`] finds a hazard exactly when some planned dtype is a declared one. It
//!   reports the first such declaration, its first planned tensor, and how many planned
//!   tensors take the dtype.

#[cfg(verus_keep_ghost)]
use vstd::{
    arithmetic::power2::{lemma_pow2_adds, lemma_pow2_pos, pow2},
    prelude::*,
};

use crate::checkpoint::dtype::TensorDType;
#[cfg(verus_keep_ghost)]
use crate::checkpoint::dtype::castable;

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the exponent and explicit mantissa bits `(e, m)` of a castable format.
pub(crate) open spec fn format_bits(dtype: TensorDType) -> (nat, nat) {
    match dtype {
        TensorDType::F16 => (5, 10),
        TensorDType::BF16 => (8, 7),
        TensorDType::F32 => (8, 23),
        _ => (11, 52),
    }
}

/// Specification: the largest finite value `(2^(m+1) - 1) · 2^(2^(e-1) - 1 - m)`.
pub(crate) open spec fn largest_finite_value(dtype: TensorDType) -> nat {
    let (e, m) = format_bits(dtype);
    let bias = (pow2((e - 1) as nat) - 1) as nat;
    ((pow2(m + 1) - 1) * pow2((bias - m) as nat)) as nat
}

/// Specification: `wide` holds larger finite values than `narrow`, both being castable.
pub(crate) open spec fn wider(wide: TensorDType, narrow: TensorDType) -> bool {
    castable(wide) && castable(narrow)
        && largest_finite_value(wide) > largest_finite_value(narrow)
}

/// The largest finite values are strictly ordered F16 < BF16 < F32 < F64.
proof fn lemma_ranges_are_ordered()
    ensures
        largest_finite_value(TensorDType::F16) == 65504,
        largest_finite_value(TensorDType::F16) < largest_finite_value(TensorDType::BF16),
        largest_finite_value(TensorDType::BF16) < largest_finite_value(TensorDType::F32),
        largest_finite_value(TensorDType::F32) < largest_finite_value(TensorDType::F64),
{
    vstd::arithmetic::power2::lemma2_to64();
    vstd::arithmetic::power2::lemma2_to64_rest();
    let unit = pow2(104) as int;
    let growth = pow2(867) as int;
    lemma_pow2_pos(104);
    lemma_pow2_pos(867);
    lemma_pow2_adds(16, 104);
    lemma_pow2_adds(104, 867);
    let double_significand = pow2(53) as int;
    // Every largest value as a multiple of 2^104.
    assert(largest_finite_value(TensorDType::F16) == 2047 * 32) by {
        assert((pow2(11) - 1) * pow2(5) == 2047 * 32) by (nonlinear_arith)
            requires
                pow2(11) == 2048,
                pow2(5) == 32,
        ;
    }
    assert(largest_finite_value(TensorDType::BF16) == 255 * (65536 * unit)) by {
        assert((pow2(8) - 1) * pow2(120) == 255 * (65536 * unit)) by (nonlinear_arith)
            requires
                pow2(8) == 256,
                pow2(120) == 65536 * unit,
        ;
    }
    assert(largest_finite_value(TensorDType::F32) == 16777215 * unit) by {
        assert((pow2(24) - 1) * pow2(104) == 16777215 * unit) by (nonlinear_arith)
            requires
                pow2(24) == 16777216,
                pow2(104) == unit,
        ;
    }
    assert(largest_finite_value(TensorDType::F64) == (double_significand - 1) * (unit * growth));
    assert(65504 < 255 * (65536 * unit)) by (nonlinear_arith)
        requires
            unit >= 1,
    ;
    assert(255 * (65536 * unit) < 16777215 * unit) by (nonlinear_arith)
        requires
            unit >= 1,
    ;
    assert(16777215 * unit < (double_significand - 1) * (unit * growth)) by (nonlinear_arith)
        requires
            unit >= 1,
            growth >= 1,
            double_significand - 1 > 16777215,
    ;
}

/// Specification: the wider candidates of a hazard in `dtype`, in the order offered.
pub(crate) open spec fn alternatives_of(dtype: TensorDType) -> Seq<TensorDType> {
    let single = if wider(TensorDType::F32, dtype) { seq![TensorDType::F32] } else { Seq::empty() };
    let half = if wider(TensorDType::BF16, dtype) { seq![TensorDType::BF16] } else { Seq::empty() };
    let offered = single + half;
    if offered.len() == 0 && wider(TensorDType::F64, dtype) {
        seq![TensorDType::F64]
    } else {
        offered
    }
}

/// Specification: how many of the first `end` planned dtypes are `dtype`.
pub(crate) open spec fn occurrences(planned: Seq<TensorDType>, dtype: TensorDType, end: int) -> int
    decreases end,
{
    if end <= 0 {
        0
    } else {
        occurrences(planned, dtype, end - 1) + if planned[end - 1] == dtype { 1int } else { 0 }
    }
}

} // verus!

/// Returns whether `wide` holds larger finite values than `narrow`.
///
/// Verified: true exactly when the loader can cast both and the largest finite value of
/// `wide` is strictly larger.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(exceeds =>
    ensures
        exceeds == wider(wide, narrow),
))]
pub(super) fn range_exceeds(wide: TensorDType, narrow: TensorDType) -> bool {
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_ranges_are_ordered();
    }
    matches!(
        (wide, narrow),
        (TensorDType::BF16, TensorDType::F16)
            | (TensorDType::F32, TensorDType::F16 | TensorDType::BF16)
            | (
                TensorDType::F64,
                TensorDType::F16 | TensorDType::BF16 | TensorDType::F32
            )
    )
}

/// Lists the dtypes to offer instead of a hazard's dtype.
///
/// Verified: F32 and then BF16, each exactly if it is wider; F64 alone exactly if neither
/// is and F64 is wider. A dtype that cannot be cast has no alternatives.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(offered =>
    ensures
        offered@ == alternatives_of(dtype),
        forall|i: int| 0 <= i < offered@.len() ==> wider(#[trigger] offered@[i], dtype),
))]
pub(super) fn wider_dtypes(dtype: TensorDType) -> Vec<TensorDType> {
    let mut offered = Vec::new();
    if range_exceeds(TensorDType::F32, dtype) {
        offered.push(TensorDType::F32);
    }
    if range_exceeds(TensorDType::BF16, dtype) {
        offered.push(TensorDType::BF16);
    }
    if offered.is_empty() && range_exceeds(TensorDType::F64, dtype) {
        offered.push(TensorDType::F64);
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(offered@ =~= alternatives_of(dtype));
    }
    offered
}

/// The first declared hazard that a plan meets.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HazardMatch {
    /// Position of the declaration.
    pub(super) hazard: usize,
    /// Position of the first planned tensor that takes the hazard's dtype.
    pub(super) first: usize,
    /// Number of planned tensors that take the hazard's dtype.
    pub(super) parameters: usize,
}

/// Finds the first declared hazard whose dtype some planned tensor takes.
///
/// Verified: `None` exactly when no planned dtype is a declared one. Otherwise no earlier
/// declaration matches any tensor, no earlier tensor matches this declaration, and the
/// count is exact.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(found =>
    ensures
        match found {
            None => forall|h: int, p: int| 0 <= h < hazards@.len() && 0 <= p < planned@.len()
                ==> #[trigger] hazards@[h] != #[trigger] planned@[p],
            Some(found) => {
                &&& found.hazard < hazards@.len()
                &&& forall|h: int, p: int| 0 <= h < found.hazard && 0 <= p < planned@.len()
                    ==> #[trigger] hazards@[h] != #[trigger] planned@[p]
                &&& found.first < planned@.len()
                &&& planned@[found.first as int] == hazards@[found.hazard as int]
                &&& forall|p: int| 0 <= p < found.first
                    ==> #[trigger] planned@[p] != hazards@[found.hazard as int]
                &&& found.parameters == occurrences(
                    planned@,
                    hazards@[found.hazard as int],
                    planned@.len() as int,
                )
            },
        }
))]
pub(super) fn first_match(planned: &[TensorDType], hazards: &[TensorDType]) -> Option<HazardMatch> {
    let mut hazard = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            hazard <= hazards@.len(),
            forall|h: int, p: int| 0 <= h < hazard && 0 <= p < planned@.len()
                ==> #[trigger] hazards@[h] != #[trigger] planned@[p],
        decreases hazards@.len() - hazard,
    ))]
    while hazard < hazards.len() {
        if let Some((first, parameters)) = first_and_count(planned, hazards[hazard]) {
            return Some(HazardMatch {
                hazard,
                first,
                parameters,
            });
        }
        hazard += 1;
    }
    None
}

/// Returns the first position of a dtype and how often it occurs, or `None` if it does not.
///
/// Verified: exactly that.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(found =>
    ensures
        match found {
            None => forall|p: int| 0 <= p < planned@.len() ==> #[trigger] planned@[p] != dtype,
            Some((first, count)) => {
                &&& first < planned@.len()
                &&& planned@[first as int] == dtype
                &&& forall|p: int| 0 <= p < first ==> #[trigger] planned@[p] != dtype
                &&& count == occurrences(planned@, dtype, planned@.len() as int)
            },
        }
))]
fn first_and_count(planned: &[TensorDType], dtype: TensorDType) -> Option<(usize, usize)> {
    let mut found: Option<(usize, usize)> = None;
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= planned@.len(),
            match found {
                None => {
                    &&& forall|p: int| 0 <= p < index ==> #[trigger] planned@[p] != dtype
                    &&& occurrences(planned@, dtype, index as int) == 0
                },
                Some((first, count)) => {
                    &&& first < index
                    &&& planned@[first as int] == dtype
                    &&& forall|p: int| 0 <= p < first ==> #[trigger] planned@[p] != dtype
                    &&& count == occurrences(planned@, dtype, index as int)
                    &&& count <= index
                },
            },
        decreases planned@.len() - index,
    ))]
    while index < planned.len() {
        // Discriminant comparison: derived `==` is not available to verified code.
        if planned[index] as u8 == dtype as u8 {
            found = match found {
                None => Some((index, 1)),
                Some((first, count)) => Some((first, count + 1)),
            };
        }
        index += 1;
    }
    found
}

#[cfg(test)]
#[path = "range_tests.rs"]
mod tests;
