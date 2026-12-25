//! Tests for the choice of the tensor program that reads the requested columns.

use proptest::prelude::*;

use super::*;

/// Columns that a program takes from one row, as [`super::super`] evaluates it.
fn columns_of(read: ColumnRead<'_, &[bool]>, sequence: usize) -> Vec<usize> {
    match read {
        ColumnRead::Every => (0..sequence).collect(),
        ColumnRead::Shared(column) => vec![column],
        ColumnRead::GreatestValid(valid) => {
            // The first maximum of the scores `m[t] ? t : -1`.
            let score = |column: usize| if valid[column] { column as i64 } else { -1 };
            let mut best = 0;
            for column in 1..sequence {
                if score(column) > score(best) {
                    best = column;
                }
            }
            vec![best]
        }
        ColumnRead::Listed(positions) => positions.to_vec(),
    }
}

proptest! {
    /// Every request reads the documented columns of a row with any mask.
    #[test]
    fn chosen_program_reads_the_requested_columns(
        valid in prop::collection::vec(any::<bool>(), 1..9),
        list in prop::collection::vec(0_usize..9, 1..5),
    ) {
        let sequence = valid.len();
        let list = list.into_iter().map(|column| column % sequence).collect::<Vec<_>>();
        let last = valid.iter().rposition(|&flag| flag).unwrap_or(0);
        for (mask, last) in [(None, sequence - 1), (Some(valid.as_slice()), last)] {
            prop_assert_eq!(
                columns_of(column_read(Request::All, mask, sequence), sequence),
                (0..sequence).collect::<Vec<_>>()
            );
            prop_assert_eq!(
                columns_of(column_read(Request::Last, mask, sequence), sequence),
                vec![last]
            );
            prop_assert_eq!(
                columns_of(column_read(Request::Positions(&list), mask, sequence), sequence),
                list.clone()
            );
        }
    }
}

/// Dense calls slice the final column instead of running the mask kernels.
#[test]
fn dense_last_requests_slice_the_final_column() {
    for sequence in 1..4 {
        assert_eq!(
            column_read(Request::Last, None::<()>, sequence),
            ColumnRead::Shared(sequence - 1)
        );
    }
}
