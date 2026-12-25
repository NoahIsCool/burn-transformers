//! Checks of the range order and of the first matching declaration.

use proptest::prelude::*;

use super::*;

/// The castable formats with their exponent and mantissa bits.
const CASTABLE: [(TensorDType, i32, i32); 4] = [
    (TensorDType::F16, 5, 10),
    (TensorDType::BF16, 8, 7),
    (TensorDType::F32, 8, 23),
    (TensorDType::F64, 11, 52),
];

/// Computes `(2 - 2^-m) · 2^(2^(e-1) - 1)`, which `f64` holds exactly for these formats.
fn largest_finite(exponent_bits: i32, mantissa_bits: i32) -> f64 {
    (2.0 - 2_f64.powi(-mantissa_bits)) * 2_f64.powi((1 << (exponent_bits - 1)) - 1)
}

/// The order equals the comparison of the largest finite values, and needs castable dtypes.
#[test]
fn ranges_are_ordered_by_their_largest_finite_value() {
    for (wide, wide_exponent, wide_mantissa) in CASTABLE {
        for (narrow, exponent, mantissa) in CASTABLE {
            assert_eq!(
                range_exceeds(wide, narrow),
                largest_finite(wide_exponent, wide_mantissa) > largest_finite(exponent, mantissa),
                "{wide} > {narrow}"
            );
        }
        for other in [
            TensorDType::I64,
            TensorDType::F8_E5M2,
            TensorDType::F4,
            TensorDType::C64,
        ] {
            assert!(!range_exceeds(wide, other) && !range_exceeds(other, wide));
        }
    }
}

/// F32 comes before BF16, and F64 is offered only when it is the only wider format.
#[test]
fn wider_dtypes_are_offered_in_a_fixed_order() {
    use TensorDType::{BF16, F16, F32, F64, U8};
    assert_eq!(wider_dtypes(F16), [F32, BF16]);
    assert_eq!(wider_dtypes(BF16), [F32]);
    assert_eq!(wider_dtypes(F32), [F64]);
    assert!(wider_dtypes(F64).is_empty());
    assert!(wider_dtypes(U8).is_empty());
}

/// The first declaration wins over an earlier tensor of a later declaration.
#[test]
fn the_first_declaration_wins_over_the_first_tensor() {
    use TensorDType::{BF16, F16, F32};
    let planned = [F32, BF16, F16, BF16, F16, F16];
    assert_eq!(
        first_match(&planned, &[F16, BF16]),
        Some(HazardMatch {
            hazard: 0,
            first: 2,
            parameters: 3
        })
    );
    assert_eq!(
        first_match(&planned, &[TensorDType::F64, BF16, F16]),
        Some(HazardMatch {
            hazard: 1,
            first: 1,
            parameters: 2
        })
    );
    assert_eq!(first_match(&planned, &[TensorDType::F64]), None);
    assert_eq!(first_match(&planned, &[]), None);
    assert_eq!(first_match(&[], &[F16]), None);
}

proptest! {
    /// The search equals its definition with iterators.
    #[test]
    fn matches_equal_their_definition(
        planned in proptest::collection::vec(0_usize..4, 0..8),
        hazards in proptest::collection::vec(0_usize..4, 0..4),
    ) {
        let dtypes = |indices: &[usize]| -> Vec<TensorDType> {
            indices.iter().map(|&index| CASTABLE[index].0).collect()
        };
        let (planned, hazards) = (dtypes(&planned), dtypes(&hazards));
        let expected = hazards.iter().enumerate().find_map(|(hazard, dtype)| {
            let first = planned.iter().position(|planned| planned == dtype)?;
            Some(HazardMatch {
                hazard,
                first,
                parameters: planned.iter().filter(|planned| *planned == dtype).count(),
            })
        });
        prop_assert_eq!(first_match(&planned, &hazards), expected);
    }
}
