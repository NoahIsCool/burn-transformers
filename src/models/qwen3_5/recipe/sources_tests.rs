//! Tests for the checkpoint layers that edited blocks reuse.

use std::collections::BTreeSet;

use proptest::prelude::*;

use super::*;

proptest! {
    /// The reported block is the first whose layer is absent or already taken.
    #[test]
    fn the_first_absent_or_repeated_source_is_reported(
        sources in prop::collection::vec(prop::option::of(0_usize..8), 0..8),
        available in 0_usize..9,
    ) {
        let mut taken = BTreeSet::new();
        let expected = sources.iter().position(|source| {
            source.is_some_and(|source| source >= available || !taken.insert(source))
        });
        prop_assert_eq!(first_unusable_source(&sources, available), expected);
    }
}

/// Reordered, omitted, and newly initialized layers are all allowed.
#[test]
fn distinct_sources_may_come_in_any_order() {
    assert_eq!(
        first_unusable_source(&[Some(3), None, Some(0), None], 4),
        None
    );
    assert_eq!(first_unusable_source(&[None, None], 0), None);
    assert_eq!(first_unusable_source(&[], 4), None);
}

/// The last checkpoint layer can be reused, and the index after it cannot.
#[test]
fn sources_end_after_the_last_checkpoint_layer() {
    assert_eq!(first_unusable_source(&[Some(3)], 4), None);
    assert_eq!(first_unusable_source(&[Some(1), Some(4)], 4), Some(1));
    assert_eq!(first_unusable_source(&[Some(usize::MAX)], 4), Some(0));
}

/// The block that repeats a layer is reported, not the one that took it first.
#[test]
fn the_second_use_of_a_layer_is_reported() {
    assert_eq!(
        first_unusable_source(&[Some(2), None, Some(1), Some(2)], 4),
        Some(3)
    );
}
