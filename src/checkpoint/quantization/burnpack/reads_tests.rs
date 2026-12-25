//! Boundary checks of stored byte vectors, payload lengths, and read accounting.

use proptest::prelude::*;

use super::*;

/// A stored vector must be U8, have the exact shape, and hold exactly its bytes.
#[test]
fn stored_vectors_report_their_first_difference() {
    assert_eq!(byte_vector_fault(true, &[7], None, 7), None);
    assert_eq!(byte_vector_fault(true, &[7], Some(7), 7), None);
    assert_eq!(byte_vector_fault(true, &[0], Some(0), 0), None);
    // The dtype is checked before the shape, and the shape before the data.
    assert_eq!(
        byte_vector_fault(false, &[8], Some(6), 7),
        Some(ByteVectorFault::Dtype)
    );
    for shape in [&[8][..], &[6], &[], &[7, 1], &[1, 7]] {
        assert_eq!(
            byte_vector_fault(true, shape, Some(6), 7),
            Some(ByteVectorFault::Shape),
            "{shape:?}"
        );
    }
    for bytes in [6, 8] {
        assert_eq!(
            byte_vector_fault(true, &[7], Some(bytes), 7),
            Some(ByteVectorFault::Length { bytes })
        );
    }
}

/// The stored manifest is one U8 dimension of at most the caller's limit.
#[test]
fn manifest_lengths_are_bounded_before_reading() {
    assert_eq!(manifest_length(true, &[0], 0), Ok(0));
    assert_eq!(manifest_length(true, &[9], 9), Ok(9));
    assert_eq!(
        manifest_length(true, &[10], 9),
        Err(ManifestVectorFault::TooLong { bytes: 10 })
    );
    for shape in [&[][..], &[9, 1], &[1, 9]] {
        assert_eq!(
            manifest_length(true, shape, 9),
            Err(ManifestVectorFault::Rank),
            "{shape:?}"
        );
    }
    assert_eq!(
        manifest_length(false, &[], 0),
        Err(ManifestVectorFault::Dtype)
    );
}

/// Scale bytes hold whole four-byte scales or are refused.
#[test]
fn scale_counts_divide_the_length_exactly() {
    for bytes in 0..64 {
        let expected = (0..=bytes).find(|count| 4 * count == bytes);
        assert_eq!(scale_count(bytes), expected, "{bytes}");
    }
    assert_eq!(scale_count(usize::MAX), None);
    assert_eq!(scale_count(usize::MAX - 3), Some(usize::MAX / 4));
}

/// Payload lengths name the `u64` overflow, and otherwise fit every 64-bit host.
#[test]
fn payload_lengths_are_exact_or_name_the_overflow() {
    assert_eq!(payload_length(16, 8), Ok(24));
    assert_eq!(payload_length(0, 0), Ok(0));
    assert_eq!(
        payload_length(u64::MAX, 1),
        Err(PayloadLengthFault::Overflow)
    );
    assert_eq!(
        payload_length(u64::MAX - 1, 1),
        usize::try_from(u64::MAX).map_err(|_| PayloadLengthFault::Host)
    );
}

/// Two reads add up, keep the larger maxima, and leave the valid count to its own step.
#[test]
fn audits_accumulate_reads_and_valid_payloads_separately() {
    let read = |payload_bytes, peak_owned_payload_bytes| BurnpackPayloadReadStats {
        tensor_reads: 1,
        payload_bytes,
        peak_owned_payload_bytes,
    };
    let audit = audit_after_read(BurnpackValidationAudit::default(), read(40, 48)).unwrap();
    let audit = audit_after_validation(audit).unwrap();
    let audit = audit_after_read(audit, read(8, 90)).unwrap();
    assert_eq!(
        audit,
        BurnpackValidationAudit {
            tensor_reads: 2,
            tensors_validated: 1,
            payload_bytes: 48,
            largest_payload_bytes: 40,
            peak_owned_payload_bytes: 90,
        }
    );
    // A failed read contributes nothing but may still have owned nothing.
    assert_eq!(
        audit_after_read(audit, BurnpackPayloadReadStats::default()),
        Ok(audit)
    );
    let full = BurnpackValidationAudit {
        tensors_validated: usize::MAX,
        ..audit
    };
    assert_eq!(audit_after_validation(full), None);
}

proptest! {
    /// Audit sums and owned bytes match 128-bit arithmetic and name the first overflow.
    #[test]
    fn accounting_matches_wide_arithmetic(
        reads in prop_oneof![any::<u64>(), Just(u64::MAX)],
        bytes in any::<u64>(),
        more in any::<u64>(),
        capacity in prop_oneof![any::<usize>(), 0_usize..64],
        scales in prop_oneof![any::<usize>(), 0_usize..64],
    ) {
        let audit = BurnpackValidationAudit {
            tensor_reads: reads,
            payload_bytes: bytes,
            ..BurnpackValidationAudit::default()
        };
        let read = BurnpackPayloadReadStats {
            tensor_reads: 1,
            payload_bytes: more,
            peak_owned_payload_bytes: more,
        };
        let expected = if reads == u64::MAX {
            Err(AuditOverflow::Reads)
        } else if u128::from(bytes) + u128::from(more) > u128::from(u64::MAX) {
            Err(AuditOverflow::Bytes)
        } else {
            Ok((reads + 1, bytes + more))
        };
        prop_assert_eq!(
            audit_after_read(audit, read).map(|next| (next.tensor_reads, next.payload_bytes)),
            expected
        );

        let scale_bytes = 4 * scales as u128;
        let total = capacity as u128 + scale_bytes;
        let expected = if scale_bytes > u128::from(u64::MAX) {
            Err(OwnedBytesOverflow::Scales)
        } else if total > u128::from(u64::MAX) {
            Err(OwnedBytesOverflow::Total)
        } else {
            Ok(total as u64)
        };
        prop_assert_eq!(owned_bytes(capacity, scales), expected);
    }
}
