//! Row-focus index mapping against its documented equations.

use proptest::prelude::*;

use super::*;

/// The full focus is the identity mapping over every allocated row.
#[test]
fn the_full_focus_is_the_identity() {
    let focus = RowFocus::all(3);
    assert!(focus.is_all());
    assert_eq!((focus.len(), focus.total(), focus.range()), (3, 3, 0..3));
    assert_eq!(
        (0..4).map(|row| focus.allocated(row)).collect::<Vec<_>>(),
        [Some(0), Some(1), Some(2), None]
    );
    assert_eq!(focus.allocated_range(&(1..3)), 1..3);
    assert_eq!(focus.spread(&[4, 5, 6]), [4, 5, 6]);
}

/// Empty, reversed, and overlong ranges are not a focus.
#[test]
fn a_focus_is_never_empty_or_out_of_range() {
    let reversed = Range { start: 2, end: 1 };
    for rows in [0..0, 2..2, 4..4, reversed, 0..5, 3..5] {
        assert_eq!(RowFocus::narrow(4, &rows), None, "{rows:?}");
    }
    assert_eq!(RowFocus::narrow(0, &(0..0)), None);
    assert_eq!(RowFocus::narrow(4, &(0..4)), Some(RowFocus::all(4)));
}

proptest! {
    /// Every mapping adds the first focused row, and nothing else is visible.
    #[test]
    fn a_narrow_focus_shifts_rows_by_its_start(
        total in 1_usize..12,
        start in 0_usize..12,
        len in 1_usize..12,
    ) {
        let rows = start..start + len;
        let Some(focus) = RowFocus::narrow(total, &rows) else {
            prop_assert!(rows.end > total);
            return Ok(());
        };
        prop_assert!(rows.end <= total);
        prop_assert_eq!(focus.range(), rows.clone());
        prop_assert_eq!(focus.is_all(), rows == (0..total));
        for row in 0..total + 1 {
            prop_assert_eq!(focus.allocated(row), (row < len).then_some(start + row));
        }
        prop_assert_eq!(focus.allocated_range(&(0..len)), rows.clone());
        let values: Vec<usize> = (1..=len).collect();
        let spread = focus.spread(&values);
        prop_assert_eq!(spread.len(), total);
        for (row, value) in spread.into_iter().enumerate() {
            let expected = if rows.contains(&row) { row - start + 1 } else { 0 };
            prop_assert_eq!(value, expected);
        }
    }
}
