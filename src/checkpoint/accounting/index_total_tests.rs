//! Checks of the two totals that an index may declare.

use proptest::prelude::*;

use super::*;

/// The index of DeepSeek-V3 declares two bytes per element; that of DeepSeek-V4 does not.
///
/// The numbers are those of the published headers of DeepSeek-V3 on 2026-12-25.
#[test]
fn published_totals_are_accepted() {
    let (stored, elements) = (688_574_839_360, 684_531_386_000);
    assert!(total_describes(1_369_062_772_000, stored, Some(elements)));
    assert!(total_describes(stored, stored, Some(elements)));
    // Neither number passes if it is off by one, nor the larger one without FP8 matrices.
    for declared in [
        1_369_062_771_999,
        1_369_062_772_001,
        stored - 1,
        stored + 1,
        0,
    ] {
        assert!(!total_describes(declared, stored, Some(elements)));
    }
    assert!(!total_describes(1_369_062_772_000, stored, None));
    assert!(total_describes(stored, stored, None));
}

/// Twice a number of elements that leaves 64 bits does not wrap around to a small total.
#[test]
fn a_total_beyond_64_bits_equals_nothing() {
    let half = 1_u64 << 63;
    assert!(!total_describes(0, 1, Some(half)));
    assert!(!total_describes(2, 1, Some(half + 1)));
    assert!(total_describes(u64::MAX - 1, 1, Some(half - 1)));
}

proptest! {
    /// The verdict is the comparison of the integers in 128 bits.
    #[test]
    fn totals_are_compared_as_integers(
        declared in prop_oneof![any::<u64>(), 0_u64..20],
        stored in prop_oneof![any::<u64>(), 0_u64..20],
        elements in proptest::option::of(prop_oneof![any::<u64>(), 0_u64..10]),
    ) {
        let doubled = elements.map(|elements| u128::from(elements) * 2);
        prop_assert_eq!(
            total_describes(declared, stored, elements),
            declared == stored || doubled == Some(u128::from(declared))
        );
    }
}
