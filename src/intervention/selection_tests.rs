//! Selection arithmetic tests against direct reference definitions.

use super::*;

/// Builds a resolved slice from its dimension, axis multiplicity, and range.
fn slice(dimension: usize, occurrences: usize, range: Range<usize>) -> ResolvedSlice {
    ResolvedSlice {
        dimension,
        occurrences,
        range,
    }
}

/// Axes resolve to their first declaring dimension and count every declaration.
#[test]
fn axes_resolve_to_their_first_declaration() {
    assert_eq!(resolve_slice(&[], 0..1), slice(0, 0, 0..1));
    assert_eq!(
        resolve_slice(&[false, true, false], 2..5),
        slice(1, 1, 2..5)
    );
    assert_eq!(resolve_slice(&[false, false], 0..1), slice(2, 0, 0..1));
    assert_eq!(resolve_slice(&[true, false, true], 0..1), slice(0, 2, 0..1));
}

/// Length-one ranges never overflow and saturate to an empty range at the maximum index.
#[test]
fn unit_ranges_select_one_index_or_saturate_empty() {
    assert_eq!(unit_range(0), 0..1);
    assert_eq!(unit_range(41), 41..42);
    assert_eq!(unit_range(usize::MAX), usize::MAX..usize::MAX);
    assert_eq!(
        first_ill_formed_slice(&[slice(0, 1, unit_range(usize::MAX))]),
        Some(0)
    );
}

/// The first ambiguous, empty, or duplicate slice is reported by index.
#[test]
fn ill_formed_slices_are_reported_in_order() {
    assert_eq!(first_ill_formed_slice(&[]), None);
    assert_eq!(
        first_ill_formed_slice(&[slice(0, 1, 0..1), slice(2, 1, 1..3)]),
        None
    );
    assert_eq!(first_ill_formed_slice(&[slice(0, 0, 0..1)]), Some(0));
    assert_eq!(first_ill_formed_slice(&[slice(0, 2, 0..1)]), Some(0));
    assert_eq!(
        first_ill_formed_slice(&[slice(0, 1, 0..1), slice(1, 1, 2..2)]),
        Some(1)
    );
    assert_eq!(
        first_ill_formed_slice(&[slice(1, 1, 0..1), slice(0, 1, 0..1), slice(1, 1, 1..2)]),
        Some(2)
    );
}

proptest::proptest! {
    /// Axis resolution agrees with the iterator `position` and `filter().count()` reference.
    #[test]
    fn resolve_slice_matches_iterator_reference(
        matches in proptest::collection::vec(proptest::bool::ANY, 0..8),
        start in 0usize..4,
        end in 0usize..4,
    ) {
        let resolved = resolve_slice(&matches, start..end);
        let first = matches.iter().position(|&matched| matched).unwrap_or(matches.len());
        let count = matches.iter().filter(|&&matched| matched).count();
        proptest::prop_assert_eq!(resolved, slice(first, count, start..end));
    }

    /// Well-formedness agrees with its definition: one occurrence, nonempty, distinct dimensions.
    #[test]
    fn first_ill_formed_slice_matches_its_definition(
        raw in proptest::collection::vec((0usize..4, 0usize..3, 0usize..5, 0usize..5), 0..5)
    ) {
        let slices = raw
            .iter()
            .map(|&(dimension, occurrences, start, end)| slice(dimension, occurrences, start..end))
            .collect::<Vec<_>>();
        let expected = slices.iter().enumerate().position(|(index, candidate)| {
            candidate.occurrences != 1
                || candidate.range.start >= candidate.range.end
                || slices[..index]
                    .iter()
                    .any(|earlier| earlier.dimension == candidate.dimension)
        });
        proptest::prop_assert_eq!(first_ill_formed_slice(&slices), expected);
    }
}
