//! Verdicts, fault order, and boundary values of the declared model extents,
//! compared with direct definitions over random geometries.

use proptest::prelude::*;

use super::*;

/// A geometry with every fact given as an argument and generous bounds.
fn fault(
    extents: &[usize],
    layers: usize,
    experts: Option<usize>,
    query_heads: usize,
    key_value_heads: usize,
) -> Option<GeometryFault> {
    geometry_fault(extents, layers, 8, experts, 4, query_heads, key_value_heads)
}

/// The first zero is found wherever it stands; positive and empty lists have none.
#[test]
fn the_first_zero_extent_is_reported() {
    assert_eq!(first_zero(&[]), None);
    assert_eq!(first_zero(&[1, 2, 3]), None);
    assert_eq!(first_zero(&[0, 2, 0]), Some(0));
    assert_eq!(first_zero(&[1, 2, 0]), Some(2));
}

/// Both ends of the layer and expert ranges are accepted, their neighbours are not.
#[test]
fn counts_are_accepted_up_to_and_including_their_bounds() {
    for layers in [1, 8] {
        assert_eq!(fault(&[1], layers, Some(4), 4, 2), None);
    }
    assert_eq!(fault(&[1], 1, Some(1), 4, 2), None);
    assert_eq!(fault(&[1], 1, None, 4, 2), None);
    assert_eq!(
        fault(&[1], 0, None, 4, 2),
        Some(GeometryFault::Layers(CountFault::Zero))
    );
    assert_eq!(
        fault(&[1], 9, None, 4, 2),
        Some(GeometryFault::Layers(CountFault::AboveMaximum))
    );
    assert_eq!(
        fault(&[1], 1, Some(0), 4, 2),
        Some(GeometryFault::Experts {
            count: 0,
            fault: CountFault::Zero
        })
    );
    assert_eq!(
        fault(&[1], 1, Some(usize::MAX), 4, 2),
        Some(GeometryFault::Experts {
            count: usize::MAX,
            fault: CountFault::AboveMaximum
        })
    );
}

/// A geometry that breaks every rule reports them one after the other as they are repaired.
#[test]
fn geometry_faults_follow_the_documented_order() {
    assert_eq!(
        fault(&[3, 0, 0], 0, Some(0), 0, 0),
        Some(GeometryFault::Zero { index: 1 })
    );
    assert_eq!(
        fault(&[3, 1, 1], 0, Some(0), 0, 0),
        Some(GeometryFault::Layers(CountFault::Zero))
    );
    assert_eq!(
        fault(&[3, 1, 1], 1, Some(0), 0, 0),
        Some(GeometryFault::Experts {
            count: 0,
            fault: CountFault::Zero
        })
    );
    assert_eq!(
        fault(&[3, 1, 1], 1, Some(1), 0, 0),
        Some(GeometryFault::Heads(DivisibilityFault::ZeroNumerator))
    );
    assert_eq!(
        fault(&[3, 1, 1], 1, Some(1), 6, 0),
        Some(GeometryFault::Heads(DivisibilityFault::ZeroDenominator))
    );
    assert_eq!(
        fault(&[3, 1, 1], 1, Some(1), 6, 4),
        Some(GeometryFault::Heads(DivisibilityFault::Indivisible))
    );
    assert_eq!(fault(&[3, 1, 1], 1, Some(1), 6, 3), None);
}

/// The largest representable matrices are accepted and one more element is not.
#[test]
fn matrices_are_accepted_up_to_the_last_representable_element() {
    assert_eq!(matrix_fault(usize::MAX, 1, usize::MAX), None);
    assert_eq!(matrix_fault(1, usize::MAX, 1), None);
    assert_eq!(matrix_fault(usize::MAX / 2, 2, 1), None);
    assert_eq!(
        matrix_fault(usize::MAX / 2 + 1, 2, 1),
        Some(MatrixFault::Embedding)
    );
    assert_eq!(
        matrix_fault(1, 2, usize::MAX / 2 + 1),
        Some(MatrixFault::FeedForward)
    );
    // The embedding table is reported before the feed-forward projections.
    assert_eq!(
        matrix_fault(usize::MAX, 2, usize::MAX),
        Some(MatrixFault::Embedding)
    );
    // An empty axis has no element to count.
    assert_eq!(matrix_fault(usize::MAX, 0, usize::MAX), None);
}

/// An inventory is accepted up to its limit; an unrepresentable one never is.
#[test]
fn inventories_are_accepted_up_to_the_limit() {
    assert_eq!(inventory_fault(Some(0), 0), None);
    assert_eq!(inventory_fault(Some(10), 10), None);
    assert_eq!(
        inventory_fault(Some(11), 10),
        Some(InventoryFault::AboveMaximum { count: 11 })
    );
    assert_eq!(
        inventory_fault(None, usize::MAX),
        Some(InventoryFault::Overflow)
    );
}

proptest! {
    /// The geometry verdict equals the first failing check of a direct list of checks.
    #[test]
    fn geometry_verdicts_equal_the_first_failing_check(
        extents in proptest::collection::vec(0usize..4, 0..6),
        layers in 0usize..11,
        experts in proptest::option::of(0usize..7),
        query_heads in 0usize..9,
        key_value_heads in 0usize..5,
    ) {
        let zero = extents
            .iter()
            .position(|&extent| extent == 0)
            .map(|index| GeometryFault::Zero { index });
        let depth = (!(1..=8).contains(&layers)).then_some(GeometryFault::Layers(
            if layers == 0 { CountFault::Zero } else { CountFault::AboveMaximum },
        ));
        let routed = experts
            .filter(|count| !(1..=4).contains(count))
            .map(|count| GeometryFault::Experts {
                count,
                fault: if count == 0 { CountFault::Zero } else { CountFault::AboveMaximum },
            });
        let grouped = if query_heads == 0 {
            Some(DivisibilityFault::ZeroNumerator)
        } else if key_value_heads == 0 {
            Some(DivisibilityFault::ZeroDenominator)
        } else if !query_heads.is_multiple_of(key_value_heads) {
            Some(DivisibilityFault::Indivisible)
        } else {
            None
        }
        .map(GeometryFault::Heads);
        prop_assert_eq!(
            fault(&extents, layers, experts, query_heads, key_value_heads),
            zero.or(depth).or(routed).or(grouped)
        );
    }

    /// The matrix verdict equals the comparison of the exact 128-bit products.
    #[test]
    fn matrix_verdicts_equal_the_exact_products(
        vocab_size in prop_oneof![0usize..1000, (usize::MAX - 1000)..=usize::MAX, any::<usize>()],
        hidden_size in prop_oneof![0usize..1000, (1usize << 31)..(1usize << 33)],
        intermediate_size in prop_oneof![0usize..1000, (1usize << 31)..(1usize << 33)],
    ) {
        let fits = |rows: usize, columns: usize| {
            rows as u128 * columns as u128 <= usize::MAX as u128
        };
        let expected = if !fits(vocab_size, hidden_size) {
            Some(MatrixFault::Embedding)
        } else if !fits(hidden_size, intermediate_size) {
            Some(MatrixFault::FeedForward)
        } else {
            None
        };
        prop_assert_eq!(matrix_fault(vocab_size, hidden_size, intermediate_size), expected);
    }

    /// An accepted token reads one row that ends inside a formable embedding table.
    #[test]
    fn accepted_tokens_read_rows_inside_a_formable_table(
        vocab_size in 1usize..1 << 20,
        hidden_size in 1usize..1 << 20,
        fraction in 0.0f64..1.0,
    ) {
        let token = ((vocab_size as f64 * fraction) as usize).min(vocab_size - 1);
        prop_assert_eq!(matrix_fault(vocab_size, hidden_size, 1), None);
        let end = token
            .checked_mul(hidden_size)
            .and_then(|start| start.checked_add(hidden_size));
        prop_assert!(end.is_some_and(|end| end <= vocab_size * hidden_size));
    }
}
