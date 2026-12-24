//! Window arithmetic tests against direct, membership-based reference definitions.

use proptest::prelude::*;

use super::*;

/// Lists the window indices whose absolute position is selected, by definition.
fn selected_indices(selected: &Range<usize>, offset: usize, extent: usize) -> Vec<usize> {
    (0..extent)
        .filter(|index| selected.contains(&(offset + index)))
        .collect()
}

/// Windows before, across, inside, and after a selection apply exactly their share of it.
#[test]
fn windows_apply_exactly_their_share_of_a_selection() {
    assert_eq!(window_part(&(3..7), 0, 3), None);
    assert_eq!(window_part(&(3..7), 0, 4), Some(3..4));
    assert_eq!(window_part(&(3..7), 4, 2), Some(0..2));
    assert_eq!(window_part(&(3..7), 6, 5), Some(0..1));
    assert_eq!(window_part(&(3..7), 7, 5), None);
    assert_eq!(window_part(&(3..OPEN_END), 2, 4), Some(1..4));
    assert_eq!(window_part(&(3..OPEN_END), 9, 1), Some(0..1));
    assert_eq!(window_part(&(5..5), 0, 9), None);
    assert_eq!(window_part(&(0..1), 0, 0), None);
}

/// Extreme offsets and extents never overflow.
#[test]
fn windows_at_the_index_limit_do_not_overflow() {
    assert_eq!(window_part(&(0..OPEN_END), OPEN_END - 1, 1), Some(0..1));
    assert_eq!(
        window_part(&(OPEN_END - 1..OPEN_END), 0, OPEN_END),
        Some(OPEN_END - 1..OPEN_END)
    );
    assert_eq!(window_part(&(0..1), OPEN_END, OPEN_END), None);
}

/// Only an open end is closed at the extent.
#[test]
fn open_ranges_close_at_the_extent() {
    assert_eq!(close_range(&(2..OPEN_END), 5), 2..5);
    assert_eq!(close_range(&(2..4), 5), 2..4);
    assert_eq!(close_range(&(2..9), 5), 2..9);
    assert_eq!(close_range(&(6..OPEN_END), 5).start, 6);
}

/// Closed selections need every column below the limit; an open one may start at the limit.
#[test]
fn limits_bound_closed_ends_and_open_starts() {
    assert!(is_plannable(&(0..5), 5));
    assert!(!is_plannable(&(0..6), 5));
    assert!(!is_plannable(&(3..3), 5));
    assert!(is_plannable(&(5..OPEN_END), 5));
    assert!(!is_plannable(&(6..OPEN_END), 5));
    assert!(is_plannable(&(0..OPEN_END), 0));
}

/// A pass computes a selection when it holds a selected token whose selected keys exist.
#[test]
fn passes_are_due_for_tokens_whose_keys_exist() {
    let all = 0..OPEN_END;
    // The pass holds columns 4 and 5.
    let due = |tokens: Range<usize>, keys: Range<usize>| is_due(&tokens, &keys, 4, 2, false);
    assert!(due(all.clone(), all.clone()));
    assert!(due(5..6, all.clone()));
    assert!(!due(0..4, all.clone()));
    assert!(!due(6..9, all.clone()));
    assert!(due(all.clone(), 5..6));
    assert!(!due(all.clone(), 6..7), "no query can see a later key");
    assert!(!due(6..OPEN_END, 0..1));
    // The addition that finds the end of the pass must not overflow.
    assert!(is_due(&all, &all, OPEN_END - 1, 5, false));
}

/// The pass that ends a selection computes it for its shape when no earlier pass could.
#[test]
fn unseen_selections_are_due_once_their_last_column_has_passed() {
    let all = 0..OPEN_END;
    let due = |tokens: Range<usize>, unseen| is_due(&tokens, &all, 4, 2, unseen);
    assert!(due(0..4, true), "columns 0..4 were padding");
    assert!(!due(0..4, false), "an earlier pass has emitted the point");
    assert!(!due(6..8, true), "a later pass holds these tokens");
    assert!(!due(9..OPEN_END, true));
}

/// A finished capture is all of a closed selection, or an open one up to the last column.
#[test]
fn joined_columns_require_complete_closed_selections() {
    assert_eq!(joined_columns(&(2..4), 6), Some(2..4));
    assert_eq!(joined_columns(&(2..4), 3), None);
    assert_eq!(joined_columns(&(2..OPEN_END), 6), Some(2..6));
    assert_eq!(joined_columns(&(6..OPEN_END), 6), None);
}

/// Parts are joined in order with one gap for every skipped run of columns.
#[test]
fn join_steps_fill_every_gap_once() {
    let part = |index| JoinStep::Part { index };
    let gap = |columns| JoinStep::Gap { columns };
    assert_eq!(
        join_steps(&(2..9), &[3..5, 5..6, 8..9]),
        Some(vec![gap(1), part(0), part(1), gap(2), part(2)])
    );
    assert_eq!(
        join_steps(&(0..3), std::slice::from_ref(&(0..1))),
        Some(vec![part(0), gap(2)]),
        "a trailing gap"
    );
    assert_eq!(join_steps(&(0..3), &[]), Some(vec![gap(3)]));
    assert_eq!(join_steps(&(0..3), &[1..2, 0..1]), None, "out of order");
    assert_eq!(join_steps(&(0..3), &[0..2, 1..3]), None, "overlapping");
    for (joined, part, fault) in [
        (0..3, 2..4, "past the end"),
        (1..3, 0..2, "before the start"),
        (0..3, 1..1, "empty part"),
    ] {
        assert_eq!(join_steps(&joined, &[part]), None, "{fault}");
    }
}

/// Splitting keeps the element count and rejects missing dimensions and overflow.
#[test]
fn axes_split_into_outer_extent_and_inner_products() {
    assert_eq!(split_axis(&[2, 3, 4, 5], 2), Some([6, 4, 5]));
    assert_eq!(split_axis(&[2, 3], 0), Some([1, 2, 3]));
    assert_eq!(split_axis(&[2, 3], 1), Some([2, 3, 1]));
    assert_eq!(split_axis(&[2, 3], 2), None);
    assert_eq!(split_axis(&[], 0), None);
    assert_eq!(split_axis(&[usize::MAX, 2, 1], 2), None);
}

/// Builds one row's records from the columns of its cached tokens.
fn records(columns: &[usize]) -> RowColumns {
    let mut row = RowColumns::default();
    for &column in columns {
        row.push(column);
    }
    row
}

/// Padding shifts every later cache position; rows without padding stay unshifted.
#[test]
fn records_know_whether_padding_shifted_a_row() {
    let mut dense = RowColumns::default();
    assert_eq!(
        (dense.len(), dense.last(), dense.is_shifted()),
        (0, None, false)
    );
    dense.extend_dense(0, 3);
    dense.extend_slots(3, &[Some(0), Some(1)]);
    assert_eq!(
        (dense.len(), dense.last(), dense.is_shifted()),
        (5, Some(4), false)
    );
    // A trailing pad moves only the tokens after it.
    dense.extend_slots(5, &[Some(0), None]);
    assert!(!dense.is_shifted());
    dense.extend_dense(7, 1);
    assert!(dense.is_shifted());
    assert_eq!(dense, {
        let mut same = records(&[0, 1, 2, 3, 4, 5, 7]);
        same.shifted = true;
        same
    });
}

/// The table lists records first and then predicts one token per column.
#[test]
fn column_tables_predict_the_continuation() {
    // Row 0 is `[pad, pad, a, b]`; row 1 is `[c, d, e, f]`.
    let rows = [records(&[2, 3]), records(&[0, 1, 2, 3])];
    let table = column_table(&rows, 4, 6);
    assert_eq!(table, [2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5]);
    // The prediction holds for a generation and fails once a row gets padding.
    let mut row = rows[0].clone();
    row.extend_dense(4, 2);
    assert!(row.agrees_from(2, &table[..6]));
    let mut late = rows[0].clone();
    late.extend_dense(5, 1);
    assert!(!late.agrees_from(2, &table[..6]));
    assert!(
        late.agrees_from(3, &table[..6]),
        "only new positions are compared"
    );
    row.extend_dense(6, 3);
    assert!(!row.agrees_from(4, &table[..6]), "the table is too short");
    assert!(column_table(&[], 4, 6).is_empty());
    assert_eq!(
        column_table(&rows[..1], usize::MAX, 4)[2..],
        [usize::MAX; 2]
    );
}

/// Occupied slots must name strictly increasing columns of the pass.
#[test]
fn misplaced_slots_are_found() {
    assert_eq!(misplaced_slot(&[Some(0), None, Some(2)], 3), None);
    assert_eq!(misplaced_slot(&[None, None], 1), None);
    assert_eq!(misplaced_slot(&[Some(1), None, Some(1)], 3), Some(2));
    assert_eq!(misplaced_slot(&[Some(1), Some(0)], 3), Some(1));
    assert_eq!(misplaced_slot(&[Some(3)], 3), Some(0));
    assert_eq!(occupied_slots(&[Some(0), None, Some(2)]), 2);
    assert_eq!(occupied_slots(&[]), 0);
}

proptest! {
    /// A window's part holds exactly the selected positions, for arbitrary small windows.
    #[test]
    fn window_parts_equal_membership(
        start in 0_usize..20,
        length in 0_usize..20,
        open in any::<bool>(),
        offset in 0_usize..20,
        extent in 0_usize..20,
    ) {
        let selected = if open { start..OPEN_END } else { start..start + length };
        let expected = selected_indices(&selected, offset, extent);
        let part = window_part(&selected, offset, extent);
        prop_assert_eq!(part.unwrap_or(0..0).collect::<Vec<_>>(), expected);
    }

    /// Consecutive passes reproduce a selection exactly once, and joining covers it.
    #[test]
    fn consecutive_passes_cover_a_selection_once(
        lengths in prop::collection::vec(1_usize..5, 1..8),
        skipped in prop::collection::vec(any::<bool>(), 8),
        start in 0_usize..12,
        length in 1_usize..12,
    ) {
        let total: usize = lengths.iter().sum();
        let selected = start..start + length;
        let mut offset = 0;
        let mut parts = Vec::new();
        for (extent, &skip) in lengths.iter().zip(&skipped) {
            if !skip && let Some(part) = window_part(&selected, offset, *extent) {
                parts.push(offset + part.start..offset + part.end);
            }
            offset += extent;
        }
        let Some(joined) = joined_columns(&selected, total) else {
            prop_assert!(selected.end > total);
            return Ok(());
        };
        let steps = join_steps(&joined, &parts).expect("parts are ordered and disjoint");
        let mut column = joined.start;
        for step in steps {
            match step {
                JoinStep::Gap { columns } => {
                    for missing in column..column + columns {
                        prop_assert!(parts.iter().all(|part| !part.contains(&missing)));
                    }
                    column += columns;
                }
                JoinStep::Part { index } => {
                    prop_assert_eq!(parts[index].start, column);
                    column = parts[index].end;
                }
            }
        }
        prop_assert_eq!(column, joined.end);
    }

    /// Whatever the passes and their padding, position `p` is the `p`-th token's column.
    #[test]
    fn records_list_the_columns_of_the_tokens_in_order(
        passes in prop::collection::vec(prop::collection::vec(any::<bool>(), 1..5), 1..6),
    ) {
        let mut row = RowColumns::default();
        let mut tokens = Vec::new();
        let mut offset = 0;
        for pass in &passes {
            let slots: Vec<_> = pass
                .iter()
                .enumerate()
                .map(|(column, &valid)| valid.then_some(column))
                .collect();
            prop_assert_eq!(misplaced_slot(&slots, pass.len()), None);
            prop_assert_eq!(occupied_slots(&slots), pass.iter().filter(|&&valid| valid).count());
            tokens.extend(slots.iter().flatten().map(|column| offset + column));
            if pass.iter().all(|&valid| valid) {
                row.extend_dense(offset, pass.len());
            } else {
                row.extend_slots(offset, &slots);
            }
            offset += pass.len();
        }
        prop_assert_eq!(row.len(), tokens.len());
        prop_assert_eq!(row.last(), tokens.last().copied());
        let shifted = tokens.iter().enumerate().any(|(position, &column)| position != column);
        prop_assert_eq!(row.is_shifted(), shifted);
        let width = tokens.len() + 2;
        let table = column_table(std::slice::from_ref(&row), offset, width);
        prop_assert_eq!(&table[..tokens.len()], &tokens[..]);
        prop_assert_eq!(&table[tokens.len()..], &[offset, offset + 1]);
        prop_assert!(row.agrees_from(0, &table));
    }
}
