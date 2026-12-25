//! Tests for the choice of the tensor program that numbers a call's positions.

use proptest::prelude::*;

use super::*;

/// The contract's numbers of one row, written directly from the module documentation.
fn contract_row(
    sequence: usize,
    explicit: Option<&Vec<i64>>,
    mask: Option<&Vec<bool>>,
    implicit: ImplicitPositions,
    padded: PaddedPositions,
) -> Option<Vec<i64>> {
    let valid = |column: usize| mask.is_none_or(|mask| mask[column]);
    let numbers = (0..sequence).map(|column| match explicit {
        Some(positions) => Some(if padded == PaddedPositions::ZeroFill && !valid(column) {
            0
        } else {
            positions[column]
        }),
        None => match implicit {
            ImplicitPositions::ValidTokenOrdinals => Some(if valid(column) {
                (0..=column).filter(|&earlier| valid(earlier)).count() as i64 - 1
            } else {
                0
            }),
            ImplicitPositions::PhysicalColumns => Some(column as i64),
            ImplicitPositions::Unused => None,
        },
    });
    numbers.collect()
}

/// The numbers that a tensor program computes for one row, as [`super::super`] evaluates it.
fn program_row(sequence: usize, source: PositionSource<&Vec<i64>, &Vec<bool>>) -> Option<Vec<i64>> {
    match source {
        PositionSource::Explicit(positions) => Some(positions.clone()),
        PositionSource::ZeroFilled(positions, mask) => Some(
            positions
                .iter()
                .zip(mask)
                .map(|(&position, &valid)| if valid { position } else { 0 })
                .collect(),
        ),
        PositionSource::ValidTokenOrdinals(mask) => {
            let mut sum = 0;
            Some(
                mask.iter()
                    .map(|&valid| {
                        sum += i64::from(valid);
                        if valid { sum - 1 } else { 0 }
                    })
                    .collect(),
            )
        }
        PositionSource::PhysicalColumns => Some((0..sequence as i64).collect()),
        PositionSource::Absent => None,
    }
}

proptest! {
    /// The chosen program yields the documented number at every column for
    /// every combination of tensors and policies.
    #[test]
    fn chosen_program_computes_the_documented_numbering(
        row in prop::collection::vec((-3_i64..9, any::<bool>()), 1..9),
    ) {
        let (positions, mask): (Vec<i64>, Vec<bool>) = row.into_iter().unzip();
        let sequence = positions.len();
        for explicit in [None, Some(&positions)] {
            for mask in [None, Some(&mask)] {
                for implicit in [
                    ImplicitPositions::ValidTokenOrdinals,
                    ImplicitPositions::PhysicalColumns,
                    ImplicitPositions::Unused,
                ] {
                    for padded in [PaddedPositions::Keep, PaddedPositions::ZeroFill] {
                        let source = position_source(explicit, mask, implicit, padded);
                        let expected = contract_row(sequence, explicit, mask, implicit, padded);
                        prop_assert_eq!(program_row(sequence, source), expected);
                    }
                }
            }
        }
    }
}

/// Without a mask no program reads one, so dense calls run no mask kernel.
#[test]
fn dense_calls_choose_programs_without_a_mask() {
    let positions = 7;
    for padded in [PaddedPositions::Keep, PaddedPositions::ZeroFill] {
        for implicit in [
            ImplicitPositions::ValidTokenOrdinals,
            ImplicitPositions::PhysicalColumns,
        ] {
            assert_eq!(
                position_source(None::<i32>, None::<()>, implicit, padded),
                PositionSource::PhysicalColumns
            );
            assert_eq!(
                position_source(Some(positions), None::<()>, implicit, padded),
                PositionSource::Explicit(positions)
            );
        }
    }
}
