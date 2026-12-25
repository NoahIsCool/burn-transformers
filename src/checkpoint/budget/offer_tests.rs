//! Checks of the offered source count at and beyond the end of `usize`.

use proptest::prelude::*;

use super::*;

/// The count is the sum, and stays at the largest value instead of wrapping around.
#[test]
fn offers_add_up_without_wrapping() {
    assert_eq!(offered_sources(0, 0), 0);
    assert_eq!(offered_sources(3, 2), 5);
    assert_eq!(offered_sources(usize::MAX - 1, 1), usize::MAX);
    assert_eq!(offered_sources(usize::MAX, 1), usize::MAX);
    assert_eq!(offered_sources(usize::MAX, usize::MAX), usize::MAX);
}

proptest! {
    /// Comparing with the count decides like comparing with the sum in 128 bits.
    #[test]
    fn offers_decide_like_the_true_sum(
        tensors in prop_oneof![any::<usize>(), usize::MAX - 4..=usize::MAX, 0_usize..5],
        aliases in prop_oneof![any::<usize>(), 0_usize..5],
        required in prop_oneof![any::<usize>(), usize::MAX - 4..=usize::MAX, 0_usize..10],
    ) {
        let offered = offered_sources(tensors, aliases);
        let sum = tensors as u128 + aliases as u128;
        prop_assert_eq!(required <= offered, required as u128 <= sum);
        if required > offered {
            prop_assert_eq!(offered as u128, sum);
        }
    }
}
