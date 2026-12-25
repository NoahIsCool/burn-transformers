//! Tests for the marks of layers whose attention an experiment overrides.

use proptest::prelude::*;

use super::*;

proptest! {
    /// Marks are membership in the address list, and one foreign address refuses all.
    #[test]
    fn marks_are_membership_unless_an_address_misses_the_stack(
        addresses in prop::collection::vec(prop::option::weighted(0.95, 0_usize..7), 0..6),
        layers in 0_usize..7,
    ) {
        let all_known = addresses.iter().all(|address| address.is_some_and(|layer| layer < layers));
        let expected: Option<Vec<_>> = all_known
            .then(|| (0..layers).map(|layer| addresses.contains(&Some(layer))).collect());
        prop_assert_eq!(overridden_layers(&addresses, layers), expected);
    }
}

/// The last layer can be overridden, the index after it cannot.
#[test]
fn the_stack_ends_after_its_last_layer() {
    assert_eq!(overridden_layers(&[Some(1)], 2), Some(vec![false, true]));
    assert_eq!(overridden_layers(&[Some(2)], 2), None);
    assert_eq!(overridden_layers(&[Some(usize::MAX)], 2), None);
}

/// Several overrides may address one layer; none leaves every layer unmarked.
#[test]
fn repeated_and_absent_overrides_are_accepted() {
    assert_eq!(
        overridden_layers(&[Some(0), Some(0)], 2),
        Some(vec![true, false])
    );
    assert_eq!(overridden_layers(&[], 2), Some(vec![false, false]));
    assert_eq!(overridden_layers(&[], 0), Some(Vec::new()));
}

/// A layer of another stack is refused even if its index exists here.
#[test]
fn a_layer_of_another_stack_is_refused() {
    assert_eq!(overridden_layers(&[Some(0), None], 2), None);
}
