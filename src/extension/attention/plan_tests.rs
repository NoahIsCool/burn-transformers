//! Join plans against rows that remember every token.

use proptest::prelude::*;

use super::*;

/// Builds a window.
fn window(tokens: usize) -> Option<NonZeroUsize> {
    NonZeroUsize::new(tokens)
}

/// Rows that hold the given positions.
fn rows(held: &[(usize, usize)]) -> Vec<Held> {
    let rows = held.iter();
    rows.map(|&(first, end)| Held { first, end }).collect()
}

/// A window counts the query's own token, and none sees everything.
#[test]
fn a_window_ends_at_the_query() {
    let oldest = |position, tokens| oldest_visible(position, window(tokens));
    assert_eq!([oldest(0, 3), oldest(2, 3), oldest(3, 3)], [0, 0, 1]);
    assert_eq!([oldest(5, 1), oldest(5, usize::MAX)], [5, 0]);
    assert_eq!(oldest_visible(usize::MAX, None), 0);
    assert_eq!(oldest_visible(usize::MAX, window(1)), usize::MAX);
}

/// Equal rows only append: the oldest keys go, and the pass follows.
#[test]
fn equal_rows_append_the_pass() {
    let every = vec![vec![0, 1], vec![0, 1]];
    let first = Join::plan(&rows(&[(0, 0), (0, 0)]), 0, &every, 2, None).unwrap();
    assert_eq!(first.assembly, Assembly::Append { skip: 0, kept: 0 });
    assert!(first.is_causal(None) && first.is_chronological() && !first.has_gaps());

    let later = Join::plan(&rows(&[(1, 5), (1, 5)]), 4, &every, 2, window(3)).unwrap();
    // The query at position five sees three to five.
    assert_eq!(later.assembly, Assembly::Append { skip: 2, kept: 2 });
    assert_eq!(later.held, rows(&[(3, 7), (3, 7)]));
    assert_eq!(later.width, 4);
    // The query at position six no longer sees three.
    assert!(!later.is_causal(window(3)) && !later.is_chronological());
    assert_eq!(later.key_positions(), [3, 4, 5, 6, 3, 4, 5, 6]);

    let one = Join::plan(&rows(&[(1, 5)]), 4, &[vec![0]], 1, window(3)).unwrap();
    assert!(one.is_causal(window(3)), "one token sees its whole window");
}

/// Rows of different lengths are gathered, and what is left of the axis is empty.
#[test]
fn uneven_rows_are_gathered() {
    let before = rows(&[(0, 3), (0, 1), (0, 2)]);
    // The first row reads a token behind padding, the second two, the third none.
    let tokens = vec![vec![1], vec![0, 1], vec![]];
    let join = Join::plan(&before, 3, &tokens, 2, None).unwrap();
    assert_eq!(join.held, rows(&[(0, 4), (0, 3), (0, 2)]));
    // Slots 0 to 2 are stored, 3 and 4 belong to the pass, and 5 is empty.
    let sources = vec![0, 1, 2, 4, 0, 3, 4, 5, 0, 1, 5, 5];
    assert_eq!(join.assembly, Assembly::Gather(sources));
    assert!(join.has_gaps() && !join.is_causal(None) && join.is_chronological());
    let occupied = [
        true, true, true, true, true, true, true, false, true, true, false, false,
    ];
    assert_eq!(join.occupied(), occupied);
    // Padding looks from the latest token of its row.
    let queries = query_positions(&before, &join.held, &tokens, 2);
    assert_eq!(queries, [3, 3, 1, 2, 1, 1]);
}

/// A finished row keeps one window, which bounds the joined axis and still lets it go back.
#[test]
fn a_finished_row_keeps_one_window() {
    let before = rows(&[(0, 100), (0, 100)]);
    let join = Join::plan(&before, 100, &[vec![0], vec![]], 1, window(4)).unwrap();
    assert_eq!(join.held, rows(&[(97, 101), (96, 100)]));
    assert_eq!(join.width, 4);
    let again = Join::plan(&join.held, 4, &[vec![0], vec![]], 1, window(4)).unwrap();
    assert_eq!(again.held, rows(&[(98, 102), (96, 100)]));
}

/// Going back works while the next token sees all of its window.
#[test]
fn rows_go_back_within_their_window() {
    let held = Held { first: 6, end: 10 };
    let back = |length| rewound(held, length, window(4));
    assert_eq!(back(10), Some(held));
    assert_eq!(back(9), Some(Held { first: 6, end: 9 }));
    assert_eq!(back(8), None, "position five is gone");
    assert_eq!(back(0), Some(Held::default()));
    assert_eq!(back(11), None, "the row never had eleven tokens");
    let complete = Held { first: 0, end: 10 };
    assert!((0..=10).all(|length| rewound(complete, length, window(4)).is_some()));
    // Under a window of one no token needs the key of another.
    let latest = Held { first: 9, end: 10 };
    assert_eq!(
        rewound(latest, 4, window(1)),
        Some(Held { first: 4, end: 4 })
    );
}

/// A window that grows would need keys that are gone.
#[test]
fn a_wider_window_is_refused() {
    let before = rows(&[(0, 2), (7, 10)]);
    let tokens = vec![vec![0], vec![0]];
    assert_eq!(Join::plan(&before, 3, &tokens, 1, window(8)), Err(1));
    assert_eq!(Join::plan(&before, 3, &tokens, 1, None), Err(1));
    assert!(Join::plan(&before, 3, &tokens, 1, window(4)).is_ok());
}

/// What one step of a random history does to three rows.
#[derive(Clone, Debug)]
enum Event {
    /// A pass.
    Pass(
        /// Which of the three rows hold a token, for every slot.
        Vec<[bool; 3]>,
    ),
    /// A return to an earlier length.
    Back(
        /// How many of its latest tokens every row gives up, if it has as many.
        [usize; 3],
    ),
    /// New places for the rows.
    Reorder(
        /// Which row each row continues.
        [usize; 3],
    ),
}

/// Draws a step.
fn event() -> impl Strategy<Value = Event> {
    let slots = prop::collection::vec(any::<[bool; 3]>(), 1..5);
    let dense = (1..5_usize).prop_map(|slots| vec![[true; 3]; slots]);
    prop_oneof![
        4 => slots.prop_map(Event::Pass),
        2 => dense.prop_map(Event::Pass),
        1 => prop::array::uniform3(0..4_usize).prop_map(Event::Back),
        1 => prop::array::uniform3(0..3_usize).prop_map(Event::Reorder),
    ]
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(256))]

    /// Every key that a query sees comes from the right token, whatever happened before.
    #[test]
    fn joined_keys_are_those_of_the_right_tokens(
        events in prop::collection::vec(event(), 1..12),
        tokens in prop::option::of(1..6_usize),
    ) {
        let window = tokens.and_then(NonZeroUsize::new);
        // The complete text of every row, and what the state holds of it.
        let mut texts: [Vec<usize>; 3] = Default::default();
        let mut held = vec![Held::default(); 3];
        let mut stored: Vec<Vec<usize>> = vec![Vec::new(); 3];
        let mut fresh = 1_usize;
        for event in events {
            match event {
                Event::Pass(slots) if slots.iter().flatten().any(|&token| token) => {
                    let tokens: Vec<Vec<usize>> = (0..3)
                        .map(|row| (0..slots.len()).filter(|&slot| slots[slot][row]).collect())
                        .collect();
                    // Padding holds a number that no token has.
                    let mut pass = vec![vec![usize::MAX; slots.len()]; 3];
                    for (row, tokens) in tokens.iter().enumerate() {
                        for &slot in tokens {
                            pass[row][slot] = fresh;
                            texts[row].push(fresh);
                            fresh += 1;
                        }
                    }
                    let join =
                        Join::plan(&held, stored[0].len(), &tokens, slots.len(), window).unwrap();
                    let queries = query_positions(&held, &join.held, &tokens, slots.len());
                    stored = assembled(&join, &stored, &pass);
                    check(&join, &queries, &tokens, &texts, &stored, window)?;
                    held = join.held;
                }
                Event::Pass(_) => {}
                Event::Back(steps) => {
                    let lengths: Vec<usize> = (0..3)
                        .map(|row| texts[row].len().saturating_sub(steps[row]))
                        .collect();
                    let back: Option<Vec<Held>> = held
                        .iter()
                        .zip(&lengths)
                        .map(|(&row, &length)| rewound(row, length, window))
                        .collect();
                    // Refused only when a next token would miss a key that it sees.
                    let misses = (0..3).any(|row| {
                        let seen = oldest_visible(lengths[row], window)..lengths[row];
                        let keys = &stored[row][..held[row].keys()];
                        texts[row][seen].iter().any(|token| !keys.contains(token))
                    });
                    prop_assert_eq!(back.is_none(), misses);
                    if let Some(back) = back {
                        held = back;
                        for (text, length) in texts.iter_mut().zip(lengths) {
                            text.truncate(length);
                        }
                    }
                }
                Event::Reorder(rows) => {
                    texts = rows.map(|row| texts[row].clone());
                    held = rows.iter().map(|&row| held[row]).collect();
                    stored = rows.iter().map(|&row| stored[row].clone()).collect();
                }
            }
        }
    }
}

/// Moves numbers as the plan says; the empty slot holds zero, which no token has.
fn assembled(join: &Join, stored: &[Vec<usize>], pass: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let row = |row: usize| match &join.assembly {
        Assembly::Append { skip, kept } => {
            let stored = &stored[row][*skip..skip + kept];
            stored.iter().chain(&pass[row]).copied().collect()
        }
        Assembly::Gather(sources) => {
            let all: Vec<usize> = stored[row]
                .iter()
                .chain(&pass[row])
                .copied()
                .chain([0])
                .collect();
            sources[row * join.width..(row + 1) * join.width]
                .iter()
                .map(|&source| all[source])
                .collect()
        }
    };
    (0..stored.len()).map(row).collect()
}

/// Compares joined keys with the complete texts.
fn check(
    join: &Join,
    queries: &[usize],
    tokens: &[Vec<usize>],
    texts: &[Vec<usize>; 3],
    keys: &[Vec<usize>],
    window: Option<NonZeroUsize>,
) -> Result<(), TestCaseError> {
    let (positions, occupied) = (join.key_positions(), join.occupied());
    let slots = queries.len() / texts.len();
    for (row, text) in texts.iter().enumerate() {
        prop_assert_eq!(join.held[row].end, text.len());
        prop_assert_eq!(keys[row].len(), join.width);
        for (slot, &key) in keys[row].iter().enumerate() {
            let index = row * join.width + slot;
            let expected = if occupied[index] {
                text[positions[index]]
            } else {
                0
            };
            prop_assert_eq!(key, expected, "row {}, slot {}", row, slot);
        }
        let new = tokens[row].len();
        for (ordinal, slot) in tokens[row].iter().enumerate() {
            let query = queries[row * slots + slot];
            prop_assert_eq!(query, text.len() - new + ordinal);
            prop_assert!(join.held[row].first <= oldest_visible(query, window));
        }
        if let Some(window) = window {
            prop_assert!(join.held[row].keys() < window.get() + new.max(1));
        }
        if join.is_causal(window) {
            prop_assert!(!join.has_gaps() && new == slots);
            let latest = oldest_visible(text.len() - 1, window);
            prop_assert!(
                join.held[row].first >= latest,
                "a query must see every earlier key"
            );
        }
    }
    Ok(())
}
