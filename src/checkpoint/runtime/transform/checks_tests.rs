//! Checks of the operation rules and counters against direct definitions.

use proptest::prelude::*;

use super::*;
use crate::checkpoint::layout::slice_block;

/// Only exchanged dimensions of two matrices are a transposition.
#[test]
fn transposition_exchanges_exactly_two_dimensions() {
    assert!(is_transposed(&[2, 3], &[3, 2]));
    assert!(is_transposed(&[2, 2], &[2, 2]));
    assert!(is_transposed(&[0, 3], &[3, 0]));
    for (source, target) in [
        (&[2, 3][..], &[2, 3][..]),
        (&[2, 3], &[3, 3]),
        (&[2, 3], &[2, 2]),
        (&[2, 3], &[3]),
        (&[2, 3], &[3, 2, 1]),
        (&[2, 3, 1], &[3, 2]),
        (&[6], &[6]),
        (&[], &[]),
    ] {
        assert!(!is_transposed(source, target), "{source:?} -> {target:?}");
    }
}

/// Each rule of a concatenation is reported for the first source that breaks it.
#[test]
fn concatenation_faults_name_the_first_broken_rule() {
    use TensorDType::{F16, F32};
    let check = |sources: &[(TensorDType, &[u64])], target: &[u64], axis| {
        check_concatenation(sources, target, axis)
    };
    let first: (TensorDType, &[u64]) = (F16, &[2, 3]);
    assert_eq!(check(&[first, (F16, &[2, 4])], &[2, 7], 1), Ok(()));
    assert_eq!(check(&[first], &[2, 3], 0), Ok(()));
    assert_eq!(check(&[], &[2, 3], 0), Err(ConcatenationFault::Empty));
    assert_eq!(check(&[first], &[2, 3], 2), Err(ConcatenationFault::Axis));
    // The dtype of a source is checked before its shape, and both before later sources.
    assert_eq!(
        check(&[first, (F32, &[9, 9]), (F16, &[9, 9])], &[2, 3], 1),
        Err(ConcatenationFault::Dtype { index: 1 })
    );
    assert_eq!(
        check(&[first, (F16, &[3, 3]), (F32, &[2, 3])], &[2, 3], 1),
        Err(ConcatenationFault::Shape { index: 1 })
    );
    assert_eq!(
        check(&[first, (F16, &[2, 3, 1])], &[2, 6], 1),
        Err(ConcatenationFault::Shape { index: 1 })
    );
    assert_eq!(
        check(&[first, (F16, &[2, u64::MAX - 3])], &[2, u64::MAX], 1),
        Ok(())
    );
    assert_eq!(
        check(&[first, (F16, &[2, u64::MAX - 2])], &[2, 0], 1),
        Err(ConcatenationFault::Overflow { index: 1 })
    );
    for target in [&[2, 6][..], &[2, 8], &[1, 7], &[2], &[2, 7, 1]] {
        assert_eq!(
            check(&[first, (F16, &[2, 4])], target, 1),
            Err(ConcatenationFault::Target {
                expected: vec![2, 7]
            }),
            "{target:?}"
        );
    }
}

/// Alias and owner need the same length and must fit the bound together.
#[test]
fn equivalence_pairs_fit_the_bound_together() {
    assert_eq!(equivalence_pair(5, 5, 10), Ok(10));
    assert_eq!(equivalence_pair(0, 0, 0), Ok(0));
    assert_eq!(
        equivalence_pair(5, 5, 9),
        Err(PairFault::TooLarge { bytes: 10 })
    );
    assert_eq!(equivalence_pair(5, 4, 0), Err(PairFault::Lengths));
    let half = 1 << 63;
    assert_eq!(equivalence_pair(half, half, 0), Err(PairFault::Overflow));
    assert_eq!(
        equivalence_pair(half - 1, half - 1, u64::MAX),
        Ok(u64::MAX - 1)
    );
}

/// A read stays counted when its bytes no longer fit the sum.
#[test]
fn reads_are_counted_even_if_the_byte_sum_overflows() {
    let totals = SourceReads {
        reads: 3,
        bytes: 10,
        largest: 6,
    };
    let after = |totals, payload| counters_after_read(totals, payload);
    for (payload, largest) in [(5, 6), (6, 6), (7, 7)] {
        let expected = SourceReads {
            reads: 4,
            bytes: 10 + payload,
            largest,
        };
        assert_eq!(after(totals, payload), (expected, None));
    }
    assert_eq!(after(totals, u64::MAX - 10).1, None);
    assert_eq!(
        after(totals, u64::MAX - 9),
        (
            SourceReads { reads: 4, ..totals },
            Some(ReadOverflow::Bytes)
        )
    );
    let full = SourceReads {
        reads: u64::MAX,
        ..totals
    };
    assert_eq!(after(full, u64::MAX), (full, Some(ReadOverflow::Reads)));
}

/// The high-water marks are maxima of the joint size and of the output alone.
#[test]
fn staging_peaks_are_maxima() {
    let peak = StagingPeak {
        staged: 20,
        output: 8,
    };
    let after = |source, output| {
        peak_after_staging(peak, source, output).map(|peak| (peak.staged, peak.output))
    };
    assert_eq!(after(12, 8), Some((20, 8)));
    assert_eq!(after(13, 8), Some((21, 8)));
    assert_eq!(after(0, 9), Some((20, 9)));
    assert_eq!(after(21, 0), Some((21, 8)));
    assert_eq!(after(u64::MAX, 0), Some((u64::MAX, 8)));
    assert_eq!(after(u64::MAX, 1), None);
}

proptest! {
    /// The first byte above one is found, wherever it is.
    #[test]
    fn invalid_booleans_are_found_at_their_first_position(
        bytes in proptest::collection::vec(prop_oneof![5 => 0_u8..2, 1 => any::<u8>()], 0..20),
    ) {
        prop_assert_eq!(
            first_invalid_bool(&bytes),
            bytes.iter().position(|byte| ![0, 1].contains(byte))
        );
    }

    /// The concatenation rule equals its definition with iterators, fault for fault.
    #[test]
    fn concatenations_match_their_definition(
        sources in proptest::collection::vec(
            (
                prop_oneof![9 => Just(TensorDType::F16), 1 => Just(TensorDType::F32)],
                proptest::collection::vec(prop_oneof![9 => 1_u64..3, 1 => Just(u64::MAX - 1)], 1..3),
            ),
            0..4,
        ),
        target in proptest::collection::vec(1_u64..8, 1..3),
        repair in any::<bool>(),
        axis in 0_usize..3,
    ) {
        let sources: Vec<(TensorDType, &[u64])> = sources
            .iter()
            .map(|(dtype, shape)| (*dtype, shape.as_slice()))
            .collect();
        let expected_shape = |count: usize| -> Option<Vec<u64>> {
            let mut shape = sources[0].1.to_vec();
            shape[axis] = sources[..count]
                .iter()
                .try_fold(0_u64, |sum, source| sum.checked_add(source.1[axis]))?;
            Some(shape)
        };
        let without_axis = |shape: &[u64]| -> Vec<u64> {
            let mut shape = shape.to_vec();
            shape[axis] = 0;
            shape
        };
        let fault = if sources.is_empty() {
            Some(ConcatenationFault::Empty)
        } else if axis >= sources[0].1.len() {
            Some(ConcatenationFault::Axis)
        } else {
            sources.iter().enumerate().find_map(|(index, source)| {
                if source.0 != sources[0].0 {
                    Some(ConcatenationFault::Dtype { index })
                } else if source.1.len() != sources[0].1.len()
                    || without_axis(source.1) != without_axis(sources[0].1)
                {
                    Some(ConcatenationFault::Shape { index })
                } else if expected_shape(index + 1).is_none() {
                    Some(ConcatenationFault::Overflow { index })
                } else {
                    None
                }
            })
        };
        let shape = if fault.is_none() { expected_shape(sources.len()) } else { None };
        // Half of the cases ask for the right target.
        let target = shape.clone().filter(|_| repair).unwrap_or(target);
        let expected = match (fault, shape) {
            (Some(fault), _) => Err(fault),
            (None, Some(shape)) if shape != target => {
                Err(ConcatenationFault::Target { expected: shape })
            }
            _ => Ok(()),
        };
        prop_assert_eq!(check_concatenation(&sources, &target, axis), expected);
    }

    /// The blocks of accepted sources write every element of the target exactly once.
    #[test]
    fn concatenated_blocks_write_every_element_once(
        outer in 0_usize..4,
        inner in 0_usize..4,
        lengths in proptest::collection::vec(0_usize..4, 1..5),
    ) {
        let axis: usize = lengths.iter().sum();
        let mut writes = vec![0; outer * axis * inner];
        let mut start = 0;
        for &length in &lengths {
            for row in 0..outer {
                let block = slice_block(row, outer, axis, inner, start, length);
                prop_assert_eq!(block.source.len(), block.target.len());
                for element in block.source {
                    writes[element] += 1;
                }
            }
            start += length;
        }
        prop_assert!(writes.iter().all(|&count| count == 1), "{:?}", writes);
    }
}
