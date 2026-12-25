//! Exact T5 relative-bucket reference cases, saturation, and geometry diagnostics.

use super::*;

/// Directional bucket counts and logarithmic boundaries enforce constructor invariants.
#[test]
fn validates_bucket_geometry() {
    assert_eq!(
        T5RelativePositionBuckets::new(1, 128, false),
        Err(T5BucketError::TooFewBuckets {
            num_buckets: 1,
            bidirectional: false,
            minimum: 2,
        })
    );
    assert_eq!(
        T5RelativePositionBuckets::new(2, 128, true),
        Err(T5BucketError::TooFewBuckets {
            num_buckets: 2,
            bidirectional: true,
            minimum: 4,
        })
    );
    assert_eq!(
        T5RelativePositionBuckets::new(5, 128, true),
        Err(T5BucketError::OddBidirectionalBucketCount { num_buckets: 5 })
    );
    assert_eq!(
        T5RelativePositionBuckets::new(32, 16, false),
        Err(T5BucketError::MaxDistanceNotBeyondExact {
            max_distance: 16,
            max_exact: 16,
        })
    );
    assert_eq!(
        T5RelativePositionBuckets::new(32, 8, true),
        Err(T5BucketError::MaxDistanceNotBeyondExact {
            max_distance: 8,
            max_exact: 8,
        })
    );
}

/// Causal exact and logarithmic regions match fixed reference bucket assignments.
#[test]
fn matches_reference_causal_buckets() {
    let buckets = T5RelativePositionBuckets::new(32, 128, false).expect("valid config");
    let cases = [
        (0, 0),
        (-1, 1),
        (-2, 2),
        (-15, 15),
        (-16, 16),
        (-32, 21),
        (-64, 26),
        (-127, 31),
        (-128, 31),
        (-1024, 31),
        (1, 0),
        (100, 0),
    ];
    for (relative_position, expected) in cases {
        assert_eq!(
            buckets.bucket(relative_position),
            expected,
            "relative_position={relative_position}"
        );
    }
}

/// Past and future displacements use the expected independent table halves.
#[test]
fn matches_reference_bidirectional_buckets() {
    let buckets = T5RelativePositionBuckets::new(32, 128, true).expect("valid config");
    let cases = [
        (0, 0),
        (-1, 1),
        (-7, 7),
        (-8, 8),
        (-16, 10),
        (-32, 12),
        (-64, 14),
        (-127, 15),
        (-128, 15),
        (1, 17),
        (7, 23),
        (8, 24),
        (16, 26),
        (32, 28),
        (64, 30),
        (127, 31),
        (128, 31),
    ];
    for (relative_position, expected) in cases {
        assert_eq!(
            buckets.bucket(relative_position),
            expected,
            "relative_position={relative_position}"
        );
    }
}

/// Absolute query/key coordinates agree with signed key-minus-query displacement.
#[test]
fn explicit_positions_match_signed_displacements() {
    let buckets = T5RelativePositionBuckets::new(32, 128, true).expect("valid config");
    for query in 0..=100usize {
        for key in 0..=100usize {
            let relative = key as i64 - query as i64;
            assert_eq!(
                buckets.bucket_for_positions(query, key),
                buckets.bucket(relative)
            );
        }
    }
}

/// Signed minima and maximum absolute indices saturate without arithmetic overflow.
#[test]
fn signed_and_unsigned_extremes_saturate_without_panicking() {
    let bidirectional = T5RelativePositionBuckets::new(32, 128, true).expect("valid config");
    assert_eq!(bidirectional.bucket(i64::MIN), 15);
    assert_eq!(bidirectional.bucket(i64::MAX), 31);
    assert_eq!(bidirectional.bucket_for_positions(usize::MAX, 0), 15);
    assert_eq!(bidirectional.bucket_for_positions(0, usize::MAX), 31);

    let causal = T5RelativePositionBuckets::new(32, 128, false).expect("valid config");
    assert_eq!(causal.bucket(i64::MIN), 31);
    assert_eq!(causal.bucket(i64::MAX), 0);
}

/// Increasing distance never decreases a directional bucket and reaches its last bucket.
#[test]
fn buckets_are_monotonic_and_saturating_in_each_direction() {
    for num_buckets in [4, 8, 16, 32, 64] {
        let max_distance = num_buckets * 8;
        let bidirectional = T5RelativePositionBuckets::new(num_buckets, max_distance, true)
            .expect("valid geometry");
        let half = num_buckets / 2;
        let mut previous_past = 0;
        let mut previous_future = half;
        for distance in 0..=(max_distance * 4) {
            let past = bidirectional.bucket(-(distance as i64));
            let future = bidirectional.bucket(distance as i64);
            assert!(past >= previous_past && past < half);
            if distance == 0 {
                assert_eq!(future, 0);
            } else {
                assert!(future >= previous_future && future < num_buckets);
                previous_future = future;
            }
            previous_past = past;
        }
        assert_eq!(bidirectional.bucket(-((max_distance * 4) as i64)), half - 1);
        assert_eq!(
            bidirectional.bucket((max_distance * 4) as i64),
            num_buckets - 1
        );
    }
}

/// Accessors return the constructor's accepted table and direction settings.
#[test]
fn accessors_preserve_validated_configuration() {
    let buckets = T5RelativePositionBuckets::new(32, 128, true).expect("valid config");
    assert_eq!(buckets.num_buckets(), 32);
    assert_eq!(buckets.max_distance(), 128);
    assert!(buckets.is_bidirectional());
}

/// Rejected table sizes and distance thresholds retain actionable numerical diagnostics.
#[test]
fn validation_errors_explain_invalid_geometry() {
    let messages = [
        T5BucketError::TooFewBuckets {
            num_buckets: 1,
            bidirectional: false,
            minimum: 2,
        }
        .to_string(),
        T5BucketError::TooFewBuckets {
            num_buckets: 2,
            bidirectional: true,
            minimum: 4,
        }
        .to_string(),
        T5BucketError::OddBidirectionalBucketCount { num_buckets: 5 }.to_string(),
        T5BucketError::MaxDistanceNotBeyondExact {
            max_distance: 8,
            max_exact: 8,
        }
        .to_string(),
    ];
    assert_eq!(
        messages[0],
        "T5 causal bucketing requires at least 2 buckets, got 1"
    );
    assert_eq!(
        messages[1],
        "T5 bidirectional bucketing requires at least 4 buckets, got 2"
    );
    assert!(messages[2].contains("must be even"));
    assert!(messages[3].contains("must exceed exact-region boundary"));
}

/// Integer assembly clips any proposed logarithmic offset, including `usize::MAX`.
#[test]
fn bucket_assembly_clips_arbitrary_logarithmic_offsets() {
    // Causal, 32 buckets: exact region 0..16, logarithmic region 16..32.
    assert_eq!(combine_bucket(32, false, false, 20, usize::MAX), 31);
    assert_eq!(combine_bucket(32, false, false, 20, 15), 31);
    assert_eq!(combine_bucket(32, false, false, 20, 14), 30);
    assert_eq!(combine_bucket(32, false, false, 7, usize::MAX), 7);
    assert_eq!(combine_bucket(32, false, true, 1_000, usize::MAX), 0);
    // Bidirectional, 32 buckets: 16 per direction, exact region 0..8 in each half.
    assert_eq!(combine_bucket(32, true, true, 3, 0), 19);
    assert_eq!(combine_bucket(32, true, false, 3, 0), 3);
    assert_eq!(combine_bucket(32, true, true, 9, usize::MAX), 31);
    assert_eq!(combine_bucket(32, true, false, 9, usize::MAX), 15);
    // Smallest geometries: two causal buckets, four bidirectional buckets.
    assert_eq!(combine_bucket(2, false, false, u64::MAX, usize::MAX), 1);
    assert_eq!(combine_bucket(4, true, true, u64::MAX, usize::MAX), 3);
}

/// Signed and absolute displacements split into the exact direction and distance at the extremes.
#[test]
fn displacement_parts_are_exact_at_extremes() {
    assert_eq!(signed_direction_distance(0), (false, 0));
    assert_eq!(signed_direction_distance(1), (true, 1));
    assert_eq!(signed_direction_distance(-1), (false, 1));
    assert_eq!(signed_direction_distance(i64::MAX), (true, i64::MAX as u64));
    assert_eq!(signed_direction_distance(i64::MIN), (false, 1u64 << 63));
    assert_eq!(position_direction_distance(7, 7), (false, 0));
    assert_eq!(
        position_direction_distance(0, usize::MAX),
        (true, usize::MAX as u64)
    );
    assert_eq!(
        position_direction_distance(usize::MAX, 0),
        (false, usize::MAX as u64)
    );
}

/// The geometry check returns the first failed condition, and accepts the smallest valid tables.
#[test]
fn geometry_check_orders_failures_and_accepts_minimal_tables() {
    // Odd and too small at once: the count check comes first.
    assert_eq!(
        checked_bucket_geometry(3, 0, true),
        Err(T5BucketError::TooFewBuckets {
            num_buckets: 3,
            bidirectional: true,
            minimum: 4,
        })
    );
    // Odd and too short a distance at once: parity comes first.
    assert_eq!(
        checked_bucket_geometry(7, 0, true),
        Err(T5BucketError::OddBidirectionalBucketCount { num_buckets: 7 })
    );
    assert!(checked_bucket_geometry(2, 2, false).is_ok());
    assert!(checked_bucket_geometry(4, 2, true).is_ok());
    assert!(checked_bucket_geometry(3, 2, false).is_ok());
    assert_eq!(
        checked_bucket_geometry(4, 1, true),
        Err(T5BucketError::MaxDistanceNotBeyondExact {
            max_distance: 1,
            max_exact: 1,
        })
    );
}

/// Bucket of the Transformers formula, written out in one piece.
fn reference_bucket(
    num_buckets: usize,
    max_distance: usize,
    bidirectional: bool,
    relative: i64,
) -> usize {
    let per_direction = if bidirectional {
        num_buckets / 2
    } else {
        num_buckets
    };
    let direction_offset = if bidirectional && relative > 0 {
        per_direction
    } else {
        0
    };
    let distance = if bidirectional || relative < 0 {
        relative.unsigned_abs()
    } else {
        0
    };
    let max_exact = per_direction / 2;
    let within_direction = if distance < max_exact as u64 {
        distance as usize
    } else {
        let logarithm = (distance as f64 / max_exact as f64).ln()
            / (max_distance as f64 / max_exact as f64).ln()
            * (per_direction - max_exact) as f64;
        (max_exact + logarithm as usize).min(per_direction - 1)
    };
    direction_offset + within_direction
}

/// The logarithm is needed from the first distance without a bucket of its own.
#[test]
fn logarithmic_region_starts_after_the_exact_buckets() {
    let causal = LogarithmicRegion {
        max_exact: 16,
        buckets: 16,
    };
    assert_eq!(logarithmic_region(32, false, false, 15), None);
    assert_eq!(logarithmic_region(32, false, false, 16), Some(causal));
    assert_eq!(logarithmic_region(32, false, false, u64::MAX), Some(causal));
    // Causal future keys count as distance zero.
    assert_eq!(logarithmic_region(32, false, true, u64::MAX), None);
    let bidirectional = LogarithmicRegion {
        max_exact: 8,
        buckets: 8,
    };
    for key_is_future in [false, true] {
        assert_eq!(logarithmic_region(32, true, key_is_future, 7), None);
        assert_eq!(
            logarithmic_region(32, true, key_is_future, 8),
            Some(bidirectional)
        );
    }
    // Odd and minimal tables keep one exact and at least one logarithmic bucket.
    let odd = LogarithmicRegion {
        max_exact: 2,
        buckets: 3,
    };
    assert_eq!(logarithmic_region(5, false, false, 2), Some(odd));
    let minimal = LogarithmicRegion {
        max_exact: 1,
        buckets: 1,
    };
    assert_eq!(logarithmic_region(2, false, false, 0), None);
    assert_eq!(logarithmic_region(2, false, false, 1), Some(minimal));
    assert_eq!(logarithmic_region(4, true, true, 1), Some(minimal));
}

/// In the geometry of every published T5 checkpoint, rounding never moves a bucket boundary.
///
/// `floor(log(d/E) / log(M/E) * n)` is the largest `k` with
/// `(M/E)^k * E^n <= d^n`, which exact integers decide.
#[test]
fn published_geometries_agree_with_exact_integer_arithmetic() {
    let max_distance = 128_u128;
    for (bidirectional, max_exact) in [(true, 8_u128), (false, 16)] {
        let buckets = T5RelativePositionBuckets::new(32, 128, bidirectional).expect("valid config");
        let ratio = max_distance / max_exact;
        let logarithmic = max_exact as u32;
        for distance in max_exact..max_distance {
            let power = distance.pow(logarithmic);
            let offset = (0..logarithmic)
                .rev()
                .find(|&offset| ratio.pow(offset) * max_exact.pow(logarithmic) <= power)
                .expect("offset zero always fits");
            assert_eq!(
                buckets.bucket(-(distance as i64)),
                (max_exact as usize) + offset as usize,
                "distance={distance}"
            );
        }
    }
}

/// Tables too large for exact `f64` ratios still map every distance into the right part.
///
/// On 64-bit hosts `M / E` rounds to one here, so the logarithm divides by zero.
#[test]
fn geometries_beyond_exact_f64_ratios_give_valid_indices() {
    let per_direction = 1_usize << (usize::BITS - 3);
    let max_exact = per_direction / 2;
    let causal = T5RelativePositionBuckets::new(per_direction, max_exact + 1, false)
        .expect("valid geometry");
    let bidirectional = T5RelativePositionBuckets::new(2 * per_direction, max_exact + 1, true)
        .expect("valid geometry");
    for distance in [max_exact, max_exact + 1, 2 * max_exact, usize::MAX] {
        let shared = max_exact..per_direction;
        assert!(shared.contains(&causal.bucket_for_positions(distance, 0)));
        assert_eq!(causal.bucket_for_positions(0, distance), 0);
        assert!(shared.contains(&bidirectional.bucket_for_positions(distance, 0)));
        let future = bidirectional.bucket_for_positions(0, distance);
        assert!(shared.contains(&(future - per_direction)));
    }
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(128))]

    /// Splitting the logarithm off the integer steps leaves the reference formula unchanged.
    #[test]
    fn buckets_equal_the_reference_formula(
        half_buckets in 1_usize..40,
        extra_distance in 1_usize..300,
        bidirectional in proptest::bool::ANY,
        relative in proptest::prop_oneof![
            -600_i64..600,
            proptest::num::i64::ANY,
        ],
    ) {
        let num_buckets = if bidirectional { 2 * half_buckets.max(2) } else { half_buckets + 1 };
        let max_exact = if bidirectional { num_buckets / 4 } else { num_buckets / 2 };
        let max_distance = max_exact + extra_distance;
        let buckets = T5RelativePositionBuckets::new(num_buckets, max_distance, bidirectional)
            .expect("valid geometry");
        proptest::prop_assert_eq!(
            buckets.bucket(relative),
            reference_bucket(num_buckets, max_distance, bidirectional, relative)
        );
    }

    /// The overflow-free magnitude equals the standard library's `unsigned_abs`.
    #[test]
    fn signed_distance_matches_unsigned_abs(relative in proptest::num::i64::ANY) {
        proptest::prop_assert_eq!(
            signed_direction_distance(relative),
            (relative > 0, relative.unsigned_abs())
        );
    }

    /// Absolute positions agree with the signed displacement whenever it fits in `i64`.
    #[test]
    fn position_distance_matches_signed_displacement(
        query in 0usize..1 << 40,
        key in 0usize..1 << 40,
    ) {
        proptest::prop_assert_eq!(
            position_direction_distance(query, key),
            signed_direction_distance(key as i64 - query as i64)
        );
    }

    /// Every proposed offset yields an in-range index on the correct side of the table.
    #[test]
    fn bucket_assembly_stays_in_range_for_any_offset(
        per_direction in 2usize..64,
        bidirectional in proptest::bool::ANY,
        key_is_future in proptest::bool::ANY,
        distance in proptest::num::u64::ANY,
        offset in proptest::num::usize::ANY,
    ) {
        let num_buckets = if bidirectional { 2 * per_direction } else { per_direction };
        let bucket = combine_bucket(num_buckets, bidirectional, key_is_future, distance, offset);
        proptest::prop_assert!(bucket < num_buckets);
        if bidirectional {
            proptest::prop_assert_eq!(bucket >= num_buckets / 2, key_is_future);
        } else if key_is_future {
            proptest::prop_assert_eq!(bucket, 0);
        }
    }
}
