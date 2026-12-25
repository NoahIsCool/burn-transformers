//! Compares the slice arithmetic with MiniJinja's own slices.

use std::panic::catch_unwind;

use minijinja::{Environment, Value, context};
use proptest::prelude::*;

use super::*;

/// The indices of `selection`, in order.
fn indices(selection: Selection) -> Vec<usize> {
    (0..selection.count)
        .map(|k| position(selection, k))
        .collect()
}

/// The numbers MiniJinja selects from `values`.
///
/// With a negative step its arithmetic underflows for an empty list and, in
/// builds that check for overflow, for a start before the stop. Neither
/// selects anything.
fn engine_slice(
    values: impl FnOnce() -> Value + std::panic::UnwindSafe,
    start: Option<i64>,
    stop: Option<i64>,
    step: i64,
) -> Vec<usize> {
    let sliced = catch_unwind(move || {
        let values = values();
        let sliced = Environment::new()
            .compile_expression("values[start:stop:step]")
            .and_then(|slice| slice.eval(context! { values, start, stop, step }))
            .expect("a slice of a sequence");
        let items = sliced.try_iter().expect("a slice is iterable");
        items
            .map(|item| item.as_usize().expect("an index"))
            .collect()
    });
    match sliced {
        Ok(indices) => indices,
        Err(_) => {
            assert!(step < 0, "MiniJinja panics for negative steps only");
            Vec::new()
        }
    }
}

/// An omitted bound, one near the ends of a short list, or an extreme one.
fn bound() -> impl Strategy<Value = Option<i64>> {
    prop_oneof![
        2 => Just(None),
        6 => (-14i64..=14).prop_map(Some),
        1 => prop::sample::select(vec![i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX])
            .prop_map(Some),
    ]
}

/// A positive step, short or extreme.
fn rising_step() -> impl Strategy<Value = i64> {
    prop_oneof![
        6 => 1i64..=14,
        1 => Just(i64::MAX),
    ]
}

/// Any step MiniJinja can negate.
fn any_step() -> impl Strategy<Value = i64> {
    (rising_step(), any::<bool>()).prop_map(|(step, falls)| if falls { -step } else { step })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2_048))]

    /// A selection holds the indices of MiniJinja's slice, in its order.
    #[test]
    fn a_selection_is_minijinjas_slice(
        length in 0usize..12,
        start in bound(),
        stop in bound(),
        step in any_step(),
    ) {
        let list = move || Value::from((0..length).collect::<Vec<_>>());
        prop_assert_eq!(
            indices(select(length, start, stop, step)),
            engine_slice(list, start, stop, step)
        );
    }

    /// The same holds for an iterable that cannot tell its length.
    #[test]
    fn a_selection_of_unknown_length_is_minijinjas_slice(
        length in 0usize..12,
        start in bound(),
        stop in bound(),
        step in rising_step(),
    ) {
        let iterable = move || Value::make_iterable(move || (0..length).filter(|_| true));
        let selection = select_unsized(start, stop, step);
        let selected = (0..length)
            .skip(selection.first)
            .step_by(selection.stride)
            .take(selection.count)
            .collect::<Vec<_>>();
        prop_assert_eq!(selected, engine_slice(iterable, start, stop, step));
    }

    /// Composing two selections selects from the first selection's items.
    #[test]
    fn a_slice_of_a_slice_selects_from_its_items(
        length in 0usize..40,
        outer in (bound(), bound(), any_step()),
        inner in (bound(), bound(), any_step()),
    ) {
        let outer = select(length, outer.0, outer.1, outer.2);
        let inner = select(outer.count, inner.0, inner.1, inner.2);
        let items = indices(outer);
        let expected = indices(inner)
            .into_iter()
            .map(|index| items[index])
            .collect::<Vec<_>>();
        prop_assert_eq!(indices(within(outer, inner)), expected);
    }
}

/// Whole and reversed lists select every index once.
#[test]
fn whole_and_reversed_lists_select_every_index() {
    for length in 0..5 {
        let forward = (0..length).collect::<Vec<_>>();
        let backward = (0..length).rev().collect::<Vec<_>>();
        assert_eq!(indices(everything(length)), forward);
        assert_eq!(indices(reversed(length)), backward);
        assert_eq!(indices(within(reversed(length), reversed(length))), forward);
    }
}

/// A falling range holds every number from its start down that is above its end.
#[test]
fn falling_ranges_hold_the_numbers_above_their_end() {
    for start in -6i64..=6 {
        for end in -6i64..=6 {
            for step in 1u64..=7 {
                let items = (0..falling_count(start, end, step))
                    .map(|k| falling_item(start, step, k))
                    .collect::<Vec<_>>();
                let expected = (-20..=start)
                    .rev()
                    .step_by(step as usize)
                    .take_while(|number| *number > end)
                    .collect::<Vec<_>>();
                assert_eq!(items, expected, "{start} {end} -{step}");
            }
        }
    }
    let (first, last) = (i64::MAX, i64::MIN);
    assert_eq!(falling_count(first, last, 1), u64::MAX);
    assert_eq!(falling_item(first, 1, u64::MAX - 1), last + 1);
    assert_eq!(falling_count(first, last, i64::MAX as u64), 3);
    assert_eq!(falling_item(first, i64::MAX as u64, 2), -i64::MAX);
    assert_eq!(falling_count(first, last, u64::MAX), 1);
    assert_eq!(falling_count(last, first, 1), 0);
}

/// The longest lengths and steps do not overflow.
#[test]
fn extreme_lengths_stay_in_range() {
    let length = i64::MAX as usize - 1;
    let all = select(length, None, None, 1);
    assert_eq!(all.count, length);
    assert_eq!(position(all, length - 1), length - 1);
    let backward = select(length, None, None, -1);
    assert_eq!(backward.count, length);
    assert_eq!(position(backward, length - 1), 0);
    let ends = select(length, None, None, i64::MAX);
    assert_eq!(indices(ends), [0]);
    let halves = select(length, None, None, i64::MAX / 2);
    assert_eq!(halves.count, 2);
    let last = within(halves, select(2, Some(-1), None, 1));
    assert_eq!(indices(last), [i64::MAX as usize / 2]);
    // One item has no neighbors, so a product of strides that overflows is never needed.
    let one = within(
        select(length, None, None, i64::MAX - 3),
        select(2, None, Some(1), i64::MAX),
    );
    assert_eq!(indices(one), [0]);
    let unsized_end = select_unsized(Some(i64::MAX - 2), Some(i64::MAX), 1);
    assert_eq!(unsized_end.count, 2);
}
