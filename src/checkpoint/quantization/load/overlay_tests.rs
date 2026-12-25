//! Checks of the overlay's dtype rule, payload bound, and counters.

use proptest::prelude::*;

use super::*;

/// The dtypes that a recorded, planned, or checkpoint tensor has in these tests.
const DTYPES: [TensorDType; 4] = [
    TensorDType::F16,
    TensorDType::BF16,
    TensorDType::F32,
    TensorDType::I64,
];

/// A bound entry needs the planned dtype; a legacy one may record the common source dtype.
#[test]
fn legacy_entries_may_record_the_checkpoint_dtype() {
    use TensorDType::{BF16, F16, F32};
    for bound in [false, true] {
        assert!(recorded_dtype_admitted(bound, Some(F16), F16, &[BF16]));
        assert!(recorded_dtype_admitted(bound, Some(F16), F16, &[]));
        assert!(!recorded_dtype_admitted(bound, None, F16, &[F16]));
        assert!(!recorded_dtype_admitted(bound, Some(F32), F16, &[]));
        assert!(!recorded_dtype_admitted(
            bound,
            Some(BF16),
            F16,
            &[BF16, F32]
        ));
        assert_eq!(
            recorded_dtype_admitted(bound, Some(BF16), F16, &[BF16, BF16]),
            !bound
        );
    }
}

/// A payload may fill the bound exactly but not exceed it.
#[test]
fn payloads_are_admitted_up_to_the_bound() {
    assert_eq!(staged_payload(6, 4, 10), Ok(10));
    assert_eq!(staged_payload(0, 0, 0), Ok(0));
    assert_eq!(
        staged_payload(6, 5, 10),
        Err(StagedPayloadFault::TooLarge { bytes: 11 })
    );
    assert_eq!(staged_payload(u64::MAX, 0, u64::MAX), Ok(u64::MAX));
    assert_eq!(
        staged_payload(u64::MAX, 1, u64::MAX),
        Err(StagedPayloadFault::Overflow)
    );
}

/// A read and an installation advance only their own counters.
#[test]
fn reads_and_installations_are_counted_separately() {
    let read = counters_after_read(PackedLoadStats::default(), 30, 10).unwrap();
    assert_eq!(
        read,
        PackedLoadStats {
            tensor_reads: 1,
            payload_bytes: 40,
            largest_payload_bytes: 40,
            tensors_applied: 0,
        }
    );
    let (payload, installed) = counters_after_install(read, 30, 10).unwrap();
    assert_eq!(payload, 40);
    assert_eq!(
        installed,
        PackedLoadStats {
            tensors_applied: 1,
            ..read
        }
    );
    let smaller = counters_after_read(installed, 8, 4).unwrap();
    assert_eq!(
        (smaller.payload_bytes, smaller.largest_payload_bytes),
        (52, 40)
    );
}

/// Every counter reports its overflow, in the order payload, tensors, total.
#[test]
fn full_counters_name_the_first_overflow() {
    let full = PackedLoadStats {
        tensor_reads: u64::MAX,
        payload_bytes: u64::MAX,
        largest_payload_bytes: 0,
        tensors_applied: usize::MAX,
    };
    assert_eq!(
        counters_after_read(full, u64::MAX, 1),
        Err(CounterOverflow::Payload)
    );
    assert_eq!(
        counters_after_read(full, 1, 1),
        Err(CounterOverflow::Tensors)
    );
    let reads_left = PackedLoadStats {
        tensor_reads: 0,
        ..full
    };
    assert_eq!(
        counters_after_read(reads_left, 1, 0),
        Err(CounterOverflow::Total)
    );
    assert!(counters_after_read(reads_left, 0, 0).is_ok());
    assert_eq!(
        counters_after_install(full, u64::MAX, 1),
        Err(CounterOverflow::Payload)
    );
    assert_eq!(
        counters_after_install(full, 1, 1),
        Err(CounterOverflow::Tensors)
    );
}

proptest! {
    /// The dtype rule equals its definition with iterators.
    #[test]
    fn the_dtype_rule_matches_its_definition(
        bound in any::<bool>(),
        recorded in prop::option::of(prop::sample::select(DTYPES.to_vec())),
        target in prop::sample::select(DTYPES.to_vec()),
        sources in proptest::collection::vec(prop::sample::select(DTYPES.to_vec()), 0..4),
    ) {
        let from_sources = recorded.is_some_and(|dtype| {
            !sources.is_empty() && sources.iter().all(|&source| source == dtype)
        });
        let expected = recorded == Some(target) || (!bound && from_sources);
        prop_assert_eq!(recorded_dtype_admitted(bound, recorded, target, &sources), expected);
    }

    /// The payload bound and the counters match 128-bit arithmetic.
    #[test]
    fn payload_arithmetic_matches_wide_sums(
        packed in any::<u64>(),
        scales in any::<u64>(),
        limit in any::<u64>(),
        total in any::<u64>(),
    ) {
        let sum = u128::from(packed) + u128::from(scales);
        let admitted = staged_payload(packed, scales, limit);
        prop_assert_eq!(admitted.is_ok(), sum <= u128::from(limit));
        if let Ok(bytes) | Err(StagedPayloadFault::TooLarge { bytes }) = admitted {
            prop_assert_eq!(u128::from(bytes), sum);
        }
        let stats = PackedLoadStats { payload_bytes: total, ..PackedLoadStats::default() };
        let read = counters_after_read(stats, packed, scales);
        prop_assert_eq!(read.is_ok(), sum + u128::from(total) <= u128::from(u64::MAX));
        if let Ok(next) = read {
            prop_assert_eq!(u128::from(next.payload_bytes), sum + u128::from(total));
            prop_assert_eq!(u128::from(next.largest_payload_bytes), sum);
        }
    }
}
