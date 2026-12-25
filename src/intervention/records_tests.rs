//! Records of cached tokens against a plain list of the tokens' columns.

use proptest::prelude::*;

use super::*;
use crate::intervention::slots::slot_grid;

/// Opens the records of a sequence that starts with an empty cache.
fn open(limit: usize) -> SequenceRecords {
    open_records(limit, 0, None).expect("nothing is cached")
}

/// Returns the slots of a pass whose row-major mask is `valid`, or `None` when every entry is a token.
fn masked(valid: &[bool], rows: usize) -> Option<SlotGrid> {
    let columns = valid.len() / rows;
    let slots = valid.iter().enumerate();
    let slots = slots.map(|(slot, &valid)| valid.then_some(slot % columns));
    slot_grid(columns, slots.collect(), rows).expect("masks are ordered")
}

/// Builds one row's records from the columns of its cached tokens.
fn row(columns: &[usize]) -> RowColumns {
    let mut row = empty_row();
    for &column in columns {
        row.push(column);
    }
    row
}

/// Padding shifts every later cache position; rows without padding stay unshifted.
#[test]
fn rows_know_whether_padding_shifted_them() {
    let mut dense = empty_row();
    assert_eq!(
        (dense.len(), dense.last(), dense.is_shifted()),
        (0, None, false)
    );
    dense.extend_dense(0, 3);
    dense.extend_slots(3, &[Some(9), Some(0), Some(1)], 1, 2);
    assert_eq!(
        (dense.len(), dense.last(), dense.is_shifted()),
        (5, Some(4), false)
    );
    // A trailing pad moves only the tokens after it.
    dense.extend_slots(5, &[Some(0), None], 0, 2);
    assert!(!dense.is_shifted());
    dense.extend_dense(7, 1);
    assert!(dense.is_shifted());
    assert_eq!(dense, row(&[0, 1, 2, 3, 4, 5, 7]));
}

/// The table lists records first and then predicts one token per column.
#[test]
fn tables_predict_the_continuation() {
    // Row 0 is `[pad, pad, a, b]`; row 1 is `[c, d, e, f]`.
    let mut records = open(20);
    let grid = masked(&[false, false, true, true, true, true, true, true], 2);
    assert_eq!(records.begin(&[0, 0], 4, grid.as_ref()), None);
    assert!(records.advance(4));
    assert_eq!((records.rows(), records.longest()), (2, 4));
    let table = records.table(6);
    assert_eq!(table, [2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5]);
    // The prediction holds for a generation, one token per row and column.
    assert_eq!(records.begin(&[2, 4], 2, None), None);
    assert!(records.advance(2));
    assert!(records.still_lists(&[2, 4], &table, 6));
    assert_eq!(records.table(6), table);
    // It fails for a row that pauses, although the other one goes on.
    let pause = masked(&[false, true, true, true], 2);
    assert_eq!(records.begin(&[4, 6], 2, pause.as_ref()), None);
    assert!(!records.still_lists(&[4, 6], &table, 6));
    let longer = records.table(8);
    assert_eq!(longer, [2, 3, 4, 5, 7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6, 7]);
    // Only positions from the given ones on are compared, but every row must fit.
    let mut wrong = longer;
    wrong[0] = 0;
    assert!(records.still_lists(&[1, 0], &wrong, 8));
    assert!(!records.still_lists(&[0, 0], &wrong, 8));
    assert_eq!(
        column_table(&[row(&[2])], usize::MAX, 3)[1..],
        [usize::MAX; 2]
    );
    assert!(column_table(&[], 4, 6).is_empty());
}

/// The mask of a cached prompt gives every row its own columns.
#[test]
fn cached_prompts_are_recorded_by_their_mask() {
    let mask = [false, true, true, true, true, true];
    let mut records = open_records(5, 3, Some(&mask)).expect("three of five columns");
    assert_eq!(
        (
            records.limit(),
            records.start(),
            records.offset(),
            records.rows()
        ),
        (5, 3, 3, 2)
    );
    assert!(records.is_shifted());
    assert_eq!(records.begin(&[2, 3], 1, None), None);
    assert_eq!(records.table(4), [1, 2, 3, 4, 0, 1, 2, 3]);
    assert_eq!(open_records(2, 3, Some(&mask)), None);
    assert_eq!(open_records(2, 3, None), None);
    // Without a mask the first pass tells the number of rows.
    let mut dense = open_records(4, 3, None).expect("three of four columns");
    assert_eq!((dense.rows(), dense.is_shifted()), (0, false));
    assert_eq!(dense.begin(&[3, 3], 1, None), None);
    assert_eq!((dense.rows(), dense.is_shifted()), (2, false));
}

/// Refused passes name the first reason and leave the records as they were.
#[test]
fn refused_passes_change_nothing() {
    let mut records = open(3);
    for (lengths, columns, reason) in [
        (&[0][..], 4, Mismatch::Reach),
        (&[], 4, Mismatch::Reach),
        (&[], 1, Mismatch::NoRows),
        (
            &[0, 2, 1],
            1,
            Mismatch::Tokens {
                row: 1,
                cached: 2,
                known: 0,
            },
        ),
    ] {
        assert_eq!(records.begin(lengths, columns, None), Some(reason));
        assert_eq!(records, open(3));
    }
    assert_eq!(records.begin(&[0, 0], 2, None), None);
    assert!(records.advance(2));
    let rows = Mismatch::Rows { known: 2 };
    assert_eq!(records.begin(&[2], 1, None), Some(rows));
    assert!(!records.advance(2));
    assert!(!records.advance(usize::MAX));
    assert_eq!(records.offset(), 2);
    assert!(records.advance(1));
}

proptest! {
    /// Whatever the passes and their padding, position `p` is the `p`-th token's column.
    #[test]
    fn records_list_the_columns_of_the_tokens_in_order(
        rows in 1_usize..4,
        passes in prop::collection::vec((1_usize..5, any::<u32>(), 0_usize..3), 1..7),
    ) {
        let limit = passes.iter().map(|(columns, _, skipped)| columns + skipped).sum();
        let mut records = open(limit);
        let mut tokens = vec![Vec::new(); rows];
        let mut table: Option<(Vec<usize>, usize)> = None;
        for (columns, mask, skipped) in passes {
            let valid = (0..rows * columns).map(|slot| mask >> (slot % 32) & 1 == 1);
            let valid = valid.collect::<Vec<_>>();
            let lengths = tokens.iter().map(Vec::len).collect::<Vec<_>>();
            prop_assert_eq!(records.begin(&lengths, columns, masked(&valid, rows).as_ref()), None);
            let offset = records.offset();
            for (row, valid) in valid.chunks(columns).enumerate() {
                let new = valid.iter().enumerate().filter(|(_, valid)| **valid);
                tokens[row].extend(new.map(|(column, _)| offset + column));
            }
            // An accepted table stays right; a refused one is wrong or too short.
            if let Some((host, width)) = &table {
                let right = tokens.iter().zip(host.chunks(*width))
                    .all(|(tokens, table)| table.get(..tokens.len()) == Some(&tokens[..]));
                prop_assert_eq!(records.still_lists(&lengths, host, *width), right);
            }
            let longest = tokens.iter().map(Vec::len).max().unwrap();
            prop_assert_eq!(records.longest(), longest);
            let width = longest + 2;
            let host = records.table(width);
            for (tokens, table) in tokens.iter().zip(host.chunks(width)) {
                prop_assert_eq!(&table[..tokens.len()], &tokens[..]);
            }
            let shifted = tokens.iter()
                .any(|row| row.iter().enumerate().any(|(position, &column)| position != column));
            prop_assert_eq!(records.is_shifted(), shifted);
            table = Some((host, width));
            prop_assert!(records.advance(columns) && records.advance(skipped));
        }
        prop_assert_eq!(records.offset(), limit);
        prop_assert!(!records.advance(1));
    }
}
