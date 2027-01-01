//! Join plans against rows that remember every token.

use proptest::prelude::*;

use super::*;

/// Builds a window.
fn window(tokens: usize) -> Option<NonZeroUsize> {
    NonZeroUsize::new(tokens)
}

/// Rows that hold the positions `first..end` from slot `start` on.
fn rows(held: &[(usize, usize, usize)]) -> Vec<Held> {
    let rows = held.iter();
    rows.map(|&(first, end, start)| Held { first, end, start })
        .collect()
}

/// Whether a plan leaves the stored keys where they are.
fn appends(join: &Join) -> bool {
    matches!(join.assembly, Assembly::Append { .. })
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
    let empty = rows(&[(0, 0, 0), (0, 0, 0)]);
    let first = Join::plan(&empty, 0, &every, 2, None).unwrap();
    assert_eq!(first.assembly, Assembly::Append { skip: 0, kept: 0 });
    assert!(first.is_causal(None) && first.is_chronological() && !first.has_gaps());

    let stored = rows(&[(1, 5, 0), (1, 5, 0)]);
    let later = Join::plan(&stored, 4, &every, 2, window(3)).unwrap();
    // The query at position five sees three to five.
    assert_eq!(later.assembly, Assembly::Append { skip: 2, kept: 2 });
    assert_eq!(later.held, rows(&[(3, 7, 0), (3, 7, 0)]));
    assert_eq!(later.width, 4);
    // The query at position six no longer sees three.
    assert!(!later.is_causal(window(3)) && !later.is_chronological());
    assert_eq!(later.key_positions(), [3, 4, 5, 6, 3, 4, 5, 6]);

    let one = Join::plan(&stored[..1], 4, &[vec![0]], 1, window(3)).unwrap();
    assert!(one.is_causal(window(3)), "one token sees its whole window");
}

/// A pass whose tokens cannot follow the stored keys moves all of them to a new axis.
///
/// Every row ends in its last slot, and what is left in front is empty.
#[test]
fn uneven_passes_are_gathered() {
    let before = rows(&[(0, 3, 0), (0, 1, 2), (0, 2, 1)]);
    // The first row reads a token behind padding, the second two, the third none.
    let tokens = vec![vec![1], vec![0, 1], vec![]];
    let join = Join::plan(&before, 3, &tokens, 2, None).unwrap();
    assert_eq!(join.held, rows(&[(0, 4, 0), (0, 3, 1), (0, 2, 2)]));
    // Slots 0 to 2 are stored, 3 and 4 belong to the pass, and 5 is empty.
    let sources = vec![0, 1, 2, 4, 5, 2, 3, 4, 5, 5, 1, 2];
    assert_eq!(join.assembly, Assembly::Gather(sources));
    assert!(join.has_gaps() && !join.is_causal(None) && !join.is_chronological());
    let occupied = [
        true, true, true, true, false, true, true, true, false, false, true, true,
    ];
    assert_eq!(join.occupied(), occupied);
    assert_eq!(join.key_positions(), [0, 1, 2, 3, 0, 0, 1, 2, 0, 0, 0, 1]);
    // Padding looks from the latest token of its row.
    let queries = query_positions(&before, &join.held, &tokens, 2);
    assert_eq!(queries, [3, 3, 1, 2, 1, 1]);
}

/// A pass between whose tokens lies padding cannot be appended either.
#[test]
fn padding_inside_a_row_is_gathered() {
    let join = Join::plan(
        &rows(&[(0, 0, 0); 2]),
        0,
        &[vec![0, 2], vec![0, 1, 2]],
        3,
        None,
    );
    let join = join.unwrap();
    assert_eq!(join.held, rows(&[(0, 2, 1), (0, 3, 0)]));
    assert_eq!(join.assembly, Assembly::Gather(vec![3, 0, 2, 0, 1, 2]));
}

/// Generates one token for every row after a prompt and counts the passes that move keys.
///
/// `tokens` are the slots of the prompt that hold one.
fn moves_after(tokens: &[Vec<usize>], slots: usize) -> (bool, usize) {
    let empty = vec![Held::default(); tokens.len()];
    let mut join = Join::plan(&empty, 0, tokens, slots, None).unwrap();
    let prompt = !appends(&join);
    let mut moves = 0;
    for _ in 0..100 {
        let step = vec![vec![0]; tokens.len()];
        join = Join::plan(&join.held, join.width, &step, 1, None).unwrap();
        moves += usize::from(!appends(&join));
        assert!(join.has_gaps());
    }
    (prompt, moves)
}

/// A batch keeps its keys in place when the prompt has its padding in front.
#[test]
fn a_prompt_padded_in_front_only_appends() {
    let prompt = [vec![2, 3, 4], (0..5).collect()];
    assert_eq!(moves_after(&prompt, 5), (false, 0));
}

/// Padding behind the prompt costs one move, before the first generated token.
#[test]
fn a_prompt_padded_behind_moves_its_keys_once() {
    let prompt = [vec![0, 1, 2], (0..5).collect()];
    assert_eq!(moves_after(&prompt, 5), (false, 1));
}

/// A row that starts anew does so behind the keys of the others.
#[test]
fn a_new_row_starts_behind_the_others() {
    let before = rows(&[(0, 0, 0), (0, 8, 0)]);
    let join = Join::plan(&before, 8, &[vec![1], vec![0, 1]], 2, None).unwrap();
    assert_eq!(join.assembly, Assembly::Append { skip: 0, kept: 8 });
    assert_eq!(join.held, rows(&[(0, 1, 9), (0, 10, 0)]));
}

/// Rows that go back by the same number of tokens go on in place, others move once.
#[test]
fn rows_go_on_after_a_return() {
    let held = rows(&[(0, 8, 0), (0, 6, 2)]);
    let back = |tokens: [usize; 2]| -> Vec<Held> {
        let rows = held.iter().zip(tokens);
        rows.map(|(&row, tokens)| rewound(row, row.end - tokens, None).unwrap())
            .collect()
    };
    let step = [vec![0], vec![0]];
    let equal = Join::plan(&back([3, 3]), 8, &step, 1, None).unwrap();
    assert_eq!(equal.assembly, Assembly::Append { skip: 0, kept: 5 });
    assert_eq!(equal.held, rows(&[(0, 6, 0), (0, 4, 2)]));
    let uneven = Join::plan(&back([3, 0]), 8, &step, 1, None).unwrap();
    assert!(!appends(&uneven));
    assert_eq!(uneven.held, rows(&[(0, 6, 1), (0, 7, 0)]));
}

/// A finished row keeps one window, which bounds the joined axis and still lets it go back.
#[test]
fn a_finished_row_keeps_one_window() {
    let before = rows(&[(0, 100, 0), (0, 100, 0)]);
    let step = [vec![0], vec![]];
    let join = Join::plan(&before, 100, &step, 1, window(4)).unwrap();
    // The slots 97 to 99 of the first row and 96 to 99 of the second stay.
    assert_eq!(join.assembly, Assembly::Append { skip: 96, kept: 4 });
    assert_eq!(join.held, rows(&[(97, 101, 1), (96, 100, 0)]));
    // One more slot would be more than a quarter of the longest row.
    let again = Join::plan(&join.held, 5, &step, 1, window(4)).unwrap();
    assert_eq!(again.held, rows(&[(98, 102, 0), (96, 100, 0)]));
    assert_eq!(
        again.assembly,
        Assembly::Gather(vec![2, 3, 4, 5, 0, 1, 2, 3])
    );
}

/// Beside a finished row, the axis neither grows without end nor moves in every pass.
#[test]
fn a_finished_row_moves_the_keys_now_and_then() {
    for tokens in [None, window(100)] {
        let mut join = Join::plan(&rows(&[(0, 0, 0); 2]), 0, &[vec![], vec![0]], 1, tokens);
        for _ in 1..100 {
            let state = join.unwrap();
            join = Join::plan(&state.held, state.width, &[vec![], vec![0]], 1, tokens);
        }
        let mut moves = 0;
        for step in 1..=1000 {
            let state = join.unwrap();
            join = Join::plan(&state.held, state.width, &[vec![0], vec![]], 1, tokens);
            let join = join.as_ref().unwrap();
            moves += usize::from(!appends(join));
            let longest = 100.max(tokens.map_or(step, |_| 100));
            assert!(join.width <= longest + longest / 4, "{} slots", join.width);
        }
        // Without a window the growing row soon is the longest one and needs no more moves.
        assert!(
            (1..=if tokens.is_some() { 40 } else { 4 }).contains(&moves),
            "{moves} moves"
        );
    }
}

/// Going back works while the next token sees all of its window.
#[test]
fn rows_go_back_within_their_window() {
    let held = |first, end| Held {
        first,
        end,
        start: 3,
    };
    let back = |length| rewound(held(6, 10), length, window(4));
    assert_eq!(back(10), Some(held(6, 10)));
    assert_eq!(back(9), Some(held(6, 9)));
    assert_eq!(back(8), None, "position five is gone");
    assert_eq!(back(0), Some(held(0, 0)));
    assert_eq!(back(11), None, "the row never had eleven tokens");
    assert!((0..=10).all(|length| rewound(held(0, 10), length, window(4)).is_some()));
    // Under a window of one no token needs the key of another.
    assert_eq!(rewound(held(9, 10), 4, window(1)), Some(held(4, 4)));
}

/// A window that grows would need keys that are gone.
#[test]
fn a_wider_window_is_refused() {
    let before = rows(&[(0, 2, 1), (7, 10, 0)]);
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
                        let keys = held[row].start..held[row].start + held[row].keys();
                        let keys = &stored[row][keys];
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

/// Moves numbers as the plan says. The empty slot holds zero, which no token has.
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
    let longest = join.held.iter().map(|row| row.keys()).max().unwrap();
    prop_assert!(join.width <= longest + longest / 4, "{} slots", join.width);
    for (row, text) in texts.iter().enumerate() {
        prop_assert_eq!(join.held[row].end, text.len());
        prop_assert_eq!(keys[row].len(), join.width);
        let slots_with_a_key = (0..join.width).filter(|slot| occupied[row * join.width + slot]);
        let mut keys_seen = 0;
        for slot in slots_with_a_key {
            let expected = text[positions[row * join.width + slot]];
            prop_assert_eq!(keys[row][slot], expected, "row {}, slot {}", row, slot);
            keys_seen += 1;
        }
        prop_assert_eq!(keys_seen, join.held[row].keys(), "every key has a slot");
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
