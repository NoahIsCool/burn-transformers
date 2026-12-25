//! Comparison of stored and recorded tensor names against sets of strings.

use proptest::prelude::*;

use super::*;

/// The reserved name of these tests; it sorts between the other names.
const RESERVED: &str = "b";

/// Compares two sorted lists of names as the artifact reader does.
fn fault(stored: &[&str], recorded: &[&str]) -> Option<KeyFault> {
    let stored: Vec<_> = stored.iter().map(|name| name.as_bytes()).collect();
    let recorded: Vec<_> = recorded.iter().map(|name| name.as_bytes()).collect();
    key_fault(&stored, &recorded, RESERVED.as_bytes())
}

/// The reserved name may be stored, and every other name must occur on both sides.
#[test]
fn stored_names_are_the_recorded_ones_and_the_reserved_one() {
    assert_eq!(fault(&["a", "b", "c"], &["a", "c"]), None);
    assert_eq!(fault(&["b"], &[]), None);
    assert_eq!(fault(&[], &[]), None);
    assert_eq!(
        fault(&["a", "b"], &["a", "c"]),
        Some(KeyFault::Missing { index: 1 })
    );
    assert_eq!(
        fault(&["a", "b", "c"], &["c"]),
        Some(KeyFault::Unexpected { index: 0 })
    );
    // A name is compared as a whole, not by its prefix.
    assert_eq!(
        fault(&["a", "b"], &["a", "aa"]),
        Some(KeyFault::Missing { index: 1 })
    );
}

/// A tensor that the file lacks is reported before one that the manifest lacks.
#[test]
fn missing_tensors_are_reported_before_unexpected_ones() {
    assert_eq!(
        fault(&["a", "b", "d"], &["c", "d"]),
        Some(KeyFault::Missing { index: 0 })
    );
}

proptest! {
    /// The fault is the one that a search in the lists themselves finds.
    #[test]
    fn faults_match_a_direct_comparison(
        stored in proptest::collection::btree_set("[a-c]{0,3}", 0..12),
        recorded in proptest::collection::btree_set("[a-c]{0,3}", 0..12),
    ) {
        let stored: Vec<&str> = stored.iter().map(String::as_str).collect();
        let recorded: Vec<&str> = recorded.iter().map(String::as_str).collect();
        let missing = recorded.iter().position(|name| !stored.contains(name));
        let unexpected = stored
            .iter()
            .position(|name| *name != RESERVED && !recorded.contains(name));
        let expected = missing
            .map(|index| KeyFault::Missing { index })
            .or(unexpected.map(|index| KeyFault::Unexpected { index }));
        prop_assert_eq!(fault(&stored, &recorded), expected);
    }

    /// One pass finds exactly the names of a list, also when names repeat on either side.
    #[test]
    fn searches_that_go_on_find_every_name(
        names in proptest::collection::vec("[a-c]{0,3}", 0..12),
        wanted in proptest::collection::vec("[a-c]{0,3}", 0..12),
    ) {
        let (mut names, mut wanted) = (names, wanted);
        names.sort();
        wanted.sort();
        let bytes: Vec<_> = names.iter().map(String::as_bytes).collect();
        let mut at = 0;
        for name in &wanted {
            let (next, found) = seek(&bytes, at, name.as_bytes());
            prop_assert_eq!(found, names.contains(name));
            // The same position as that of a search from the beginning.
            prop_assert_eq!(next, names.partition_point(|other| other < name));
            at = next;
        }
    }
}
