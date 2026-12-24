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

/// Closed selections need every column below the limit; open ones only their first.
#[test]
fn limits_bound_closed_ends_and_open_starts() {
    assert!(within_limit(&(0..5), 5));
    assert!(!within_limit(&(0..6), 5));
    assert!(!within_limit(&(3..3), 5));
    assert!(within_limit(&(4..OPEN_END), 5));
    assert!(!within_limit(&(5..OPEN_END), 5));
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

/// Left padding shifts cached prompt positions; generated tokens follow the prompt's columns.
#[test]
fn key_columns_follow_valid_prompt_columns_then_generated_ones() {
    // Row 0 is `[pad, pad, a, b]`; row 1 is `[c, d, e, f]`; two columns are generated.
    let valid = [false, false, true, true, true, true, true, true];
    assert_eq!(
        key_column_table(&valid, 2, 4, 6),
        Some(vec![2, 3, 4, 5, 5, 5, 0, 1, 2, 3, 4, 5])
    );
    assert_eq!(key_column_table(&[true; 8], 2, 4, 6), None, "no padding");
    assert_eq!(key_column_table(&valid, 2, 3, 6), None, "wrong geometry");
    assert_eq!(key_column_table(&valid, 2, 4, 3), None, "too few columns");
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

    /// Every cached position maps to the column that holds its token.
    #[test]
    fn key_columns_point_at_the_cached_token(
        batch in 1_usize..4,
        prompt in 1_usize..6,
        generated in 0_usize..4,
        flags in prop::collection::vec(any::<bool>(), 18),
    ) {
        let valid = &flags[..batch * prompt];
        let columns = prompt + generated;
        let Some(table) = key_column_table(valid, batch, prompt, columns) else {
            prop_assert!(valid.iter().all(|&flag| flag));
            return Ok(());
        };
        prop_assert_eq!(table.len(), batch * columns);
        for row in 0..batch {
            let cached: Vec<usize> = (0..prompt)
                .filter(|column| valid[row * prompt + column])
                .chain(prompt..columns)
                .collect();
            for (position, &column) in cached.iter().enumerate() {
                prop_assert_eq!(table[row * columns + position], column);
            }
            for &column in &table[row * columns..(row + 1) * columns] {
                prop_assert!(column < columns);
            }
        }
    }
}
