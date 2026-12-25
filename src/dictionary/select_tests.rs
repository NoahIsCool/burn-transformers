//! Selection order, ties, NaN reports, and chunk coverage.

use proptest::prelude::*;

use super::*;

/// Ranks by a complete sort: decreasing value, then increasing index.
fn sorted_positions(values: &[f64]) -> Vec<usize> {
    let mut order = (0..values.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| {
        values[*right]
            .total_cmp(&values[*left])
            .then(left.cmp(right))
    });
    order
}

/// Runs [`top_k`] on a slice without NaN.
fn top(values: &[f64], k: usize) -> Vec<usize> {
    let mut selected = Vec::new();
    top_k(values, k, &mut selected).unwrap();
    selected
}

/// Equal values are ordered by index, and the last place goes to the smallest tied index.
#[test]
fn ties_prefer_smaller_indices() {
    assert_eq!(top(&[1.0, 2.0, 2.0, 1.0, 2.0], 2), [1, 2]);
    assert_eq!(top(&[1.0, 2.0, 2.0, 1.0, 2.0], 4), [1, 2, 4, 0]);
    assert_eq!(top(&[0.0; 4], 3), [0, 1, 2]);
    // Negative zero equals zero, so index order decides.
    assert_eq!(top(&[-0.0, 0.0, -0.0], 2), [0, 1]);
}

/// Infinities rank as values, and a budget above the row length keeps everything.
#[test]
fn infinities_and_oversized_budgets_are_ordinary() {
    let values = [f64::NEG_INFINITY, 1.0, f64::INFINITY];
    assert_eq!(top(&values, 1), [2]);
    assert_eq!(top(&values, 9), [2, 1, 0]);
    assert!(top(&values, 0).is_empty());
    assert!(top(&[], 2).is_empty());
}

/// Every rule names the first NaN instead of ranking it.
#[test]
fn nan_positions_are_reported() {
    let values = [1.0_f32, 0.5, f32::NAN, f32::NAN];
    let mut selected = vec![7];
    assert_eq!(top_k(&values, 1, &mut selected), Err(Unordered(2)));
    assert_eq!(selected, [7], "a failed row adds nothing");
    assert_eq!(group_max(&values, 2, &mut Vec::new()), Err(Unordered(2)));
    assert_eq!(batch_top_k(&values, 1), Err(Unordered(2)));
}

/// Group maxima are positions in the whole row, smallest index first among equals.
#[test]
fn group_maxima_are_row_positions() {
    let mut selected = Vec::new();
    group_max(&[0.0, 3.0, 5.0, 5.0, -2.0, -1.0], 3, &mut selected).unwrap();
    assert_eq!(selected, [1, 2, 5]);
}

/// Batch selection only keeps strictly positive values, in position order.
#[test]
fn batch_selection_ignores_nonpositive_values() {
    let values = [0.0, 3.0, -1.0, 2.0, 3.0, 1.0];
    assert_eq!(batch_top_k(&values, 2).unwrap(), [1, 4]);
    assert_eq!(batch_top_k(&values, 3).unwrap(), [1, 3, 4]);
    assert_eq!(batch_top_k(&values, 6).unwrap(), [1, 3, 4, 5]);
    assert!(batch_top_k(&values, 0).unwrap().is_empty());
    assert!(batch_top_k(&[0.0, -1.0], 2).unwrap().is_empty());
}

/// Chunk sizes never reach zero and never exceed the budget when a row fits.
#[test]
fn chunk_sizes_make_progress() {
    assert_eq!(rows_per_chunk(16, 64), 4);
    assert_eq!(rows_per_chunk(65, 64), 1);
    assert_eq!(rows_per_chunk(0, 64), 1);
    assert!(chunk_ranges(0, 4).is_empty());
    assert_eq!(chunk_ranges(5, 2), [0..2, 2..4, 4..5]);
    assert_eq!(chunk_ranges(3, 0), [0..1, 1..2, 2..3]);
}

proptest! {
    /// The heap selection equals the head of a complete sort, also with many ties.
    #[test]
    fn heap_selection_matches_a_sort(
        values in prop::collection::vec((-4_i8..=4).prop_map(f64::from), 1..40),
        k in 0_usize..45,
    ) {
        let mut expected = sorted_positions(&values);
        expected.truncate(k);
        prop_assert_eq!(top(&values, k), expected);
    }

    /// Batch selection equals the positive head of a complete sort, by position.
    #[test]
    fn batch_selection_matches_a_sort(
        values in prop::collection::vec((-4_i8..=4).prop_map(f64::from), 1..40),
        count in 0_usize..45,
    ) {
        let mut expected = sorted_positions(&values)
            .into_iter()
            .filter(|index| values[*index] > 0.0)
            .take(count)
            .collect::<Vec<_>>();
        expected.sort_unstable();
        prop_assert_eq!(batch_top_k(&values, count).unwrap(), expected);
    }

    /// Chunks partition the rows in order, and every chunk is nonempty and within the limit.
    #[test]
    fn chunks_partition_rows(rows in 0_usize..500, step in 1_usize..70) {
        let ranges = chunk_ranges(rows, step);
        let mut next = 0;
        for range in &ranges {
            prop_assert_eq!(range.start, next);
            prop_assert!(!range.is_empty() && range.len() <= step);
            next = range.end;
        }
        prop_assert_eq!(next, rows);
    }
}
