//! Slot grids against direct definitions: which grids are accepted, and how many tokens they add.

use proptest::prelude::*;

use super::*;

/// Checks a grid that must describe a pass with moved or missing tokens.
fn grid(columns: usize, slots: &[Option<usize>], rows: usize) -> SlotGrid {
    slot_grid(columns, slots.to_vec(), rows)
        .expect("valid grid")
        .expect("some slot differs from its column")
}

/// Occupied slots must name strictly increasing columns of the pass.
#[test]
fn misplaced_slots_are_found() {
    let find = |slots: &[Option<usize>], columns| misplaced_slot(slots, 0, slots.len(), columns);
    assert_eq!(find(&[Some(0), None, Some(2)], 3), None);
    assert_eq!(find(&[None, None], 1), None);
    assert_eq!(find(&[Some(1), None, Some(1)], 3), Some((2, 1)));
    assert_eq!(find(&[Some(1), Some(0)], 3), Some((1, 0)));
    assert_eq!(find(&[Some(3)], 3), Some((0, 3)));
    // Only the requested part counts, and its slots are numbered from its start.
    let slots = [Some(2), Some(0), Some(1), Some(1)];
    assert_eq!(misplaced_slot(&slots, 1, 2, 3), None);
    assert_eq!(misplaced_slot(&slots, 1, 3, 3), Some((2, 1)));
    assert_eq!(occupied_slots(&[Some(0), None, Some(2), Some(3)], 1, 2), 1);
    assert_eq!(occupied_slots(&[], 0, 0), 0);
}

/// Grids need rows, slots, input columns, and equally long rows.
#[test]
fn grids_are_rectangular_and_not_empty() {
    let slots = vec![Some(0); 3];
    for (columns, slots, rows) in [
        (1, vec![], 1),
        (1, slots.clone(), 0),
        (0, slots.clone(), 3),
        (1, slots, 2),
    ] {
        assert_eq!(slot_grid(columns, slots, rows), Err(GridFault::Shape));
    }
}

/// The first misplaced slot of the first wrong row is reported with its column.
#[test]
fn grids_report_the_first_misplaced_slot() {
    let slots = vec![Some(0), Some(1), Some(1), Some(0), Some(4), None];
    assert_eq!(
        slot_grid(2, slots, 3),
        Err(GridFault::Order {
            row: 1,
            slot: 1,
            column: 0
        })
    );
}

/// A pass needs no grid exactly when every slot holds the column of its own number.
#[test]
fn grids_are_dropped_when_slots_are_columns() {
    let dense = vec![Some(0), Some(1), Some(0), Some(1)];
    assert_eq!(slot_grid(2, dense.clone(), 2), Ok(None));
    // Two of three columns are left out, so the pass is not dense although nothing moves.
    let fewer = grid(3, &dense, 2);
    assert!(!fewer.is_in_place());
    assert_eq!((fewer.per_row(), fewer.slots()), (2, &dense[..]));
    let padded = grid(2, &[None, Some(1), Some(0), Some(1)], 2);
    assert!(padded.is_in_place());
    let compacted = grid(2, &[Some(1), None, Some(0), Some(1)], 2);
    assert!(!compacted.is_in_place());
}

/// Every row grows by its occupied slots, or by all columns of a pass without a grid.
#[test]
fn rows_grow_by_their_tokens() {
    let grid = grid(3, &[Some(1), None, Some(0), Some(2), None, None], 3);
    let grid = Some(&grid);
    let lengths = [4, 1, 9];
    assert_eq!(
        [0, 1, 2].map(|row| length_after(lengths[row], 3, grid, row)),
        [5, 3, 9]
    );
    assert_eq!(longest_after(&lengths, 3, grid), 9);
    assert_eq!(longest_after(&lengths[..2], 3, grid), 5);
    assert_eq!(longest_after(&lengths, 3, None), 12);
    assert_eq!(longest_after(&[], 3, None), 0);
    assert_eq!(other_length(&lengths, 3, grid, 5), Some((1, 3)));
    assert_eq!(other_length(&[2, 2], 3, None, 5), None);
    assert_eq!(other_length(&[2, 1], 3, None, 5), Some((1, 4)));
    // No cache is that long; the sum must not wrap around to a short one.
    assert_eq!(length_after(usize::MAX - 1, 3, None, 0), usize::MAX);
}

/// The slots of a row's tokens are listed by their number in the row, not by their column.
#[test]
fn token_slots_are_listed_per_row() {
    let grid = grid(3, &[Some(1), None, None, Some(2), None, None], 3);
    let grid = Some(&grid);
    let listed = [0, 1, 2].map(|row| token_slots(3, grid, row));
    assert_eq!(listed, [vec![0], vec![1], vec![]]);
    assert_eq!([0, 1, 2].map(|row| added_tokens(3, grid, row)), [1, 1, 0]);
    assert_eq!(token_slots(3, None, 1), [0, 1, 2]);
    assert_eq!(added_tokens(3, None, 1), 3);
}

proptest! {
    /// A grid is accepted exactly when every row names strictly increasing columns, by definition.
    #[test]
    fn grids_accept_exactly_ordered_rows(
        columns in 1_usize..5,
        slots in prop::collection::vec(prop::option::of(0_usize..5), 1..13),
        rows in 1_usize..5,
    ) {
        let rectangular = slots.len().is_multiple_of(rows);
        let ordered = rectangular && slots.chunks(slots.len() / rows).all(|row| {
            let named = row.iter().flatten().collect::<Vec<_>>();
            named.iter().all(|&&column| column < columns)
                && named.windows(2).all(|pair| pair[0] < pair[1])
        });
        let per_row = slots.len() / rows;
        let dense = ordered
            && per_row == columns
            && slots.iter().enumerate().all(|(slot, column)| *column == Some(slot % per_row));
        match slot_grid(columns, slots.clone(), rows) {
            Err(GridFault::Shape) => prop_assert!(!rectangular),
            Err(GridFault::Order { row, slot, column }) => {
                prop_assert!(rectangular && !ordered);
                prop_assert_eq!(slots[row * per_row + slot], Some(column));
            }
            Ok(None) => prop_assert!(dense),
            Ok(Some(grid)) => {
                prop_assert!(ordered && !dense);
                prop_assert_eq!(grid.slots(), &slots[..]);
                let still = slots.iter().enumerate()
                    .all(|(slot, column)| column.is_none_or(|column| column == slot % per_row));
                prop_assert_eq!(grid.is_in_place(), per_row == columns && still);
                let lengths = (0..rows).collect::<Vec<_>>();
                let after = slots.chunks(per_row).zip(&lengths)
                    .map(|(row, length)| length + row.iter().flatten().count());
                let after = after.collect::<Vec<_>>();
                prop_assert_eq!(longest_after(&lengths, columns, Some(&grid)), *after.iter().max().unwrap());
                let other = after.iter().copied().enumerate().find(|&(_, length)| length != 2);
                prop_assert_eq!(other_length(&lengths, columns, Some(&grid), 2), other);
                for (row, slots) in slots.chunks(per_row).enumerate() {
                    let occupied = slots.iter().enumerate().filter(|(_, column)| column.is_some());
                    let occupied = occupied.map(|(slot, _)| slot).collect::<Vec<_>>();
                    prop_assert_eq!(added_tokens(columns, Some(&grid), row), occupied.len());
                    prop_assert_eq!(token_slots(columns, Some(&grid), row), occupied);
                }
            }
        }
    }
}
