//! Tests for slot layout, first-failure order, and handle reads.
//!
//! Every property compares the verified bookkeeping with a direct definition:
//! the readback is written out value by value as the registrations happen, and
//! the first failure is found by evaluating the documented predicates on the
//! original numbers instead of on slots.

use proptest::prelude::*;

use super::*;

/// Distinct check names, so that a reported check identifies its registration.
const NAMES: [&str; 8] = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"];

/// One registration together with the values that its tensors would hold.
#[derive(Debug, Clone)]
enum Registration {
    /// A `[minimum, maximum]` pair with an exclusive limit.
    Range {
        /// Exclusive upper bound.
        limit: usize,
        /// Reduced minimum.
        minimum: i64,
        /// Reduced maximum.
        maximum: i64,
    },
    /// A smallest per-row valid count.
    Rows {
        /// Reduced count.
        smallest: i64,
    },
    /// A whole mask, row by row.
    Mask {
        /// Rows of equal width.
        rows: Vec<Vec<bool>>,
        /// Width of every row, kept for masks without rows.
        sequence: usize,
    },
}

/// Handle returned for a registration.
#[derive(Debug, Clone, Copy)]
enum Handle {
    /// Handle of [`Registration::Range`].
    Range(
        /// Slots of the smallest and largest value.
        RangeId,
    ),
    /// Handle of [`Registration::Rows`].
    Rows(
        /// Slot of the smallest row count.
        RowCountId,
    ),
    /// Handle of [`Registration::Mask`].
    Mask(
        /// Slots and extents of the flags.
        MaskId,
    ),
}

/// Generates registrations whose predicates hold and fail about equally often.
fn registration() -> impl Strategy<Value = Registration> {
    prop_oneof![
        (0_usize..5, -2_i64..6, 0_i64..4).prop_map(|(limit, minimum, spread)| {
            Registration::Range {
                limit,
                minimum,
                maximum: minimum + spread,
            }
        }),
        (-1_i64..4).prop_map(|smallest| Registration::Rows { smallest }),
        (0_usize..4, 0_usize..5).prop_flat_map(|(batch, sequence)| {
            prop::collection::vec(prop::collection::vec(any::<bool>(), sequence), batch)
                .prop_map(move |rows| Registration::Mask { rows, sequence })
        }),
    ]
}

/// Registers every entry and writes its values to the readback in order.
fn register(registrations: &[Registration]) -> (CheckList<'static>, Vec<Handle>, Readout) {
    let mut list = empty_list();
    let mut handles = Vec::new();
    let mut values = Vec::new();
    for (index, registration) in registrations.iter().enumerate() {
        match registration {
            Registration::Range {
                limit,
                minimum,
                maximum,
            } => {
                handles.push(Handle::Range(list.range(NAMES[index], "token", *limit)));
                values.extend([*minimum, *maximum]);
            }
            Registration::Rows { smallest } => {
                handles.push(Handle::Rows(list.nonempty_rows(NAMES[index])));
                values.push(*smallest);
            }
            Registration::Mask { rows, sequence } => {
                handles.push(Handle::Mask(list.mask(rows.len(), *sequence)));
                values.extend(rows.iter().flatten().map(|&flag| i64::from(flag)));
            }
        }
    }
    (list, handles, Readout { values })
}

/// Name carried by a registered check.
fn check_name<'a>(check: &Check<'a>) -> &'a str {
    match check {
        Check::Range { name, .. } | Check::NonEmptyRows { name, .. } => name,
    }
}

proptest! {
    /// Every handle reads back exactly the values its registration contributed,
    /// whatever was registered before and after it.
    #[test]
    fn handles_read_the_values_of_their_registration(
        registrations in prop::collection::vec(registration(), 0..8),
    ) {
        let (_, handles, readout) = register(&registrations);
        for (registration, handle) in registrations.iter().zip(handles) {
            match (registration, handle) {
                (Registration::Range { minimum, maximum, .. }, Handle::Range(id)) => {
                    prop_assert_eq!(readout.range(id), (*minimum, *maximum));
                }
                (Registration::Rows { smallest }, Handle::Rows(id)) => {
                    prop_assert_eq!(readout.min_row_count(id), *smallest);
                }
                (Registration::Mask { rows, .. }, Handle::Mask(id)) => {
                    let expected = rows
                        .iter()
                        .map(|row| {
                            (0..row.len()).filter(|&column| row[column]).collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>();
                    prop_assert_eq!(readout.valid_columns(id), expected);
                }
                (registration, handle) => {
                    prop_assert!(false, "{:?} returned {:?}", registration, handle);
                }
            }
        }
    }

    /// The reported check is the first one whose documented predicate is false.
    #[test]
    fn first_failed_check_follows_registration_order(
        registrations in prop::collection::vec(registration(), 0..8),
    ) {
        let (list, _, readout) = register(&registrations);
        let expected = registrations.iter().position(|registration| match registration {
            // The tensor behind the pair holds values between its extremes.
            Registration::Range { limit, minimum, maximum } => (*minimum..=*maximum)
                .any(|value| usize::try_from(value).map_or(true, |value| value >= *limit)),
            Registration::Rows { smallest } => *smallest <= 0,
            Registration::Mask { .. } => false,
        });
        prop_assert_eq!(
            list.first_failed(&readout).map(check_name),
            expected.map(|index| NAMES[index])
        );
    }
}

/// Values at the ends of the integer range are compared without wrapping.
#[test]
fn extreme_values_are_compared_exactly() {
    for (minimum, maximum, limit, passes) in [
        (0, i64::MAX, usize::MAX, true),
        (0, i64::MAX, i64::MAX as usize, false),
        (0, i64::MAX - 1, i64::MAX as usize, true),
        (i64::MIN, 0, usize::MAX, false),
        (i64::MIN, i64::MIN, usize::MAX, false),
        (0, 0, 0, false),
        (0, 0, 1, true),
    ] {
        let mut list = empty_list();
        list.range("t", "token", limit);
        let readout = Readout {
            values: vec![minimum, maximum],
        };
        assert_eq!(
            list.first_failed(&readout).is_none(),
            passes,
            "{minimum}..={maximum} against {limit}"
        );
    }
}

/// A list without predicates accepts any readback, including an empty one.
#[test]
fn lists_without_predicates_never_fail() {
    let list = empty_list();
    assert!(list.first_failed(&Readout { values: Vec::new() }).is_none());

    let mut list = empty_list();
    let id = list.mask(1, 2);
    let readout = Readout { values: vec![0, 0] };
    assert!(list.first_failed(&readout).is_none());
    assert_eq!(readout.valid_columns(id), vec![Vec::<usize>::new()]);
}

/// Masks without cells take no slot, so later handles start where they would have.
#[test]
fn masks_without_cells_take_no_slot() {
    let mut list = empty_list();
    let wide = list.mask(0, 7);
    let tall = list.mask(3, 0);
    let count = list.nonempty_rows("t.mask");
    let readout = Readout { values: vec![4] };
    assert_eq!(readout.min_row_count(count), 4);
    assert!(readout.valid_columns(wide).is_empty());
    assert_eq!(readout.valid_columns(tall), vec![Vec::<usize>::new(); 3]);
    assert!(list.first_failed(&readout).is_none());
}
