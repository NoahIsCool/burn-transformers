//! Checks of session totals and size estimates against wide and closed-form references.

use proptest::prelude::*;

use super::super::super::staging::{admit_tensor, bounded_add};
use super::*;

/// Limits that admit up to `tensors` tensors of 8 bytes, 20 staged and 30 manifest bytes.
fn small_limits(tensors: usize) -> BurnpackSessionLimits {
    BurnpackSessionLimits {
        max_tensors: tensors,
        max_staged_bytes: 20,
        max_tensor_payload_bytes: 8,
        max_manifest_bytes: 30,
        max_tensor_name_bytes: 16,
    }
}

/// Admits one `(payload, entry)` tensor with the checks and in the order of a session.
fn append(
    stats: BurnpackStagingStats,
    limits: &BurnpackSessionLimits,
    (payload, entry): (u64, u64),
) -> Option<BurnpackStagingStats> {
    let admitted = admit_tensor(
        stats.tensor_count,
        stats.staged_payload_bytes,
        payload,
        limits.max_tensors,
        limits.max_tensor_payload_bytes,
        limits.max_staged_bytes,
    )
    .ok()?;
    let estimate = bounded_add(
        stats.estimated_manifest_bytes,
        entry,
        limits.max_manifest_bytes as u64,
    )
    .ok()?;
    Some(totals_after_append(
        stats,
        payload,
        admitted.staged,
        estimate,
    ))
}

/// Committing takes over both sums, counts one tensor, and keeps the largest payload.
#[test]
fn an_append_advances_every_total_once() {
    let stats = BurnpackStagingStats {
        tensor_count: 2,
        staged_payload_bytes: 11,
        largest_payload_bytes: 6,
        estimated_manifest_bytes: 13,
    };
    for (payload, largest) in [(5, 6), (6, 6), (7, 7)] {
        assert_eq!(
            totals_after_append(stats, payload, 11 + payload, 20),
            BurnpackStagingStats {
                tensor_count: 3,
                staged_payload_bytes: 11 + payload,
                largest_payload_bytes: largest,
                estimated_manifest_bytes: 20,
            }
        );
    }
}

/// Entry estimates charge indentation, framing, and the digest line, and report overflow.
#[test]
fn entry_estimates_are_exact_up_to_the_last_representable_sum() {
    assert_eq!(entry_estimate(0, 0, 0), Some(104));
    assert_eq!(entry_estimate(21, 500, 40), Some(84 + 500 + 40 + 104));
    let room = u64::MAX - 104;
    assert_eq!(entry_estimate(0, room, 0), Some(u64::MAX));
    assert_eq!(entry_estimate(0, room, 1), None);
    assert_eq!(entry_estimate(0, 0, room + 1), None);
    assert_eq!(entry_estimate(u64::MAX / 4, 3, 0), None);
    assert_eq!(entry_estimate(u64::MAX / 4 + 1, 0, 0), None);
}

/// Shard estimates name the escaped path before the running total.
#[test]
fn shard_estimates_name_the_first_overflowing_step() {
    assert_eq!(shard_estimate(1024, 10), Ok(1024 + 512 + 60));
    assert_eq!(shard_estimate(u64::MAX - 512, 0), Ok(u64::MAX));
    assert_eq!(
        shard_estimate(u64::MAX - 511, 0),
        Err(ShardEstimateFault::Total)
    );
    assert_eq!(
        shard_estimate(u64::MAX - 512, 1),
        Err(ShardEstimateFault::Total)
    );
    assert_eq!(
        shard_estimate(0, u64::MAX / 6),
        Err(ShardEstimateFault::Total)
    );
    assert_eq!(
        shard_estimate(u64::MAX, u64::MAX / 6 + 1),
        Err(ShardEstimateFault::Path)
    );
}

/// A bound estimate never shrinks and covers the manifest that was serialized.
#[test]
fn binding_keeps_the_largest_estimate() {
    for (values, expected) in [
        ((1, 2, 3), 3),
        ((1, 3, 2), 3),
        ((3, 1, 2), 3),
        ((2, 2, 2), 2),
    ] {
        assert_eq!(
            estimate_after_binding(values.0, values.1, values.2),
            expected
        );
    }
}

proptest! {
    /// Step-by-step admission equals the closed form over counts and sums, in any order.
    #[test]
    fn inventories_are_admitted_by_their_sums_in_any_order(
        tensors in 0_usize..6,
        inventory in proptest::collection::vec((0_u64..10, 0_u64..9), 0..7),
        rotation in 0_usize..7,
    ) {
        let limits = small_limits(tensors);
        let admitted = |inventory: &[(u64, u64)]| {
            inventory
                .iter()
                .try_fold(BurnpackStagingStats::default(), |stats, &tensor| {
                    append(stats, &limits, tensor)
                })
        };
        let payloads: u64 = inventory.iter().map(|tensor| tensor.0).sum();
        let entries: u64 = inventory.iter().map(|tensor| tensor.1).sum();
        let fits = inventory.len() <= tensors
            && inventory.iter().all(|tensor| tensor.0 <= 8)
            && payloads <= 20
            && entries <= 30;
        let forward = admitted(&inventory);
        prop_assert_eq!(forward.is_some(), fits);
        if let Some(stats) = forward {
            prop_assert_eq!(stats.tensor_count, inventory.len());
            prop_assert_eq!(stats.staged_payload_bytes, payloads);
            prop_assert_eq!(stats.estimated_manifest_bytes, entries);
            prop_assert_eq!(
                stats.largest_payload_bytes,
                inventory.iter().map(|tensor| tensor.0).max().unwrap_or(0)
            );
        }
        let mut other = inventory.clone();
        other.rotate_left(rotation % inventory.len().max(1));
        prop_assert_eq!(admitted(&other), forward);
        other.reverse();
        prop_assert_eq!(admitted(&other), forward);
    }

    /// Both estimates equal their sums in 128-bit arithmetic, or fail exactly past `u64::MAX`.
    #[test]
    fn estimates_match_wide_sums(
        first in any::<u64>(),
        second in any::<u64>(),
        third in any::<u64>(),
        shift in 0_u32..64,
    ) {
        let (first, second, third) = (first >> shift, second >> shift, third >> shift);
        let wide = 4 * u128::from(first) + u128::from(second) + u128::from(third) + 104;
        prop_assert_eq!(
            entry_estimate(first, second, third).map(u128::from),
            u64::try_from(wide).ok().map(u128::from)
        );
        let wide = u128::from(first) + 512 + 6 * u128::from(second);
        prop_assert_eq!(
            shard_estimate(first, second).ok().map(u128::from),
            u64::try_from(wide).ok().map(u128::from)
        );
    }
}
