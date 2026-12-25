//! Tests for the learned-bias plan of a staged encoder range.

use proptest::prelude::*;

use super::*;
use crate::models::t5::buckets::bias_owners;

proptest! {
    /// Owners are listed once in order of first use, and layers point at their own.
    #[test]
    fn plan_lists_each_owner_at_its_first_use(
        sources in prop::collection::vec(0_usize..5, 0..9),
        start in 0_usize..11,
        length in 0_usize..11,
    ) {
        let plan = range_biases(&sources, start, start + length);
        let used: Vec<usize> = sources.iter().copied().skip(start).take(length).collect();
        let mut owners = Vec::new();
        for owner in &used {
            if !owners.contains(owner) {
                owners.push(*owner);
            }
        }
        prop_assert_eq!(&plan.owners, &owners);
        let read: Vec<usize> = plan.slots.iter().map(|&slot| plan.owners[slot]).collect();
        prop_assert_eq!(read, used);
    }

    /// Layers of an edited encoder share a bias exactly when their head counts agree.
    #[test]
    fn layers_share_a_bias_exactly_when_their_head_counts_agree(
        heads in prop::collection::vec(1_usize..4, 1..9),
    ) {
        let plan = range_biases(&bias_owners(&heads), 0, heads.len());
        for (left, left_slot) in heads.iter().zip(&plan.slots) {
            for (right, right_slot) in heads.iter().zip(&plan.slots) {
                prop_assert_eq!(left == right, left_slot == right_slot);
            }
        }
    }
}

/// A range past the registered owners keeps the plan of the layers before it.
#[test]
fn plan_stops_at_the_first_layer_without_an_owner() {
    let plan = range_biases(&[0, 1, 0], 1, 5);
    assert_eq!(plan.owners, vec![1, 0]);
    assert_eq!(plan.slots, vec![0, 1]);
    assert_eq!(range_biases(&[0], 1, 2).slots, Vec::<usize>::new());
    assert_eq!(range_biases(&[0], 7, 9).slots, Vec::<usize>::new());
}

/// Every distance between two positions stays within the bound, and one reaches it.
#[test]
fn largest_displacement_is_attained() {
    for context in 1_usize..12 {
        let distances =
            (0..context).flat_map(|query| (0..context).map(move |key| query.abs_diff(key)));
        assert_eq!(distances.max(), Some(largest_displacement(context)));
    }
    assert_eq!(largest_displacement(0), 0);
    assert_eq!(largest_displacement(usize::MAX), usize::MAX - 1);
}
