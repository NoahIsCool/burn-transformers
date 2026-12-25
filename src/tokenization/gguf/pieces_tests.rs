//! Tests of deriving merges from scores.

use std::collections::BTreeMap;

use proptest::prelude::*;

use super::*;

/// Derives the merges of a vocabulary whose tokens are all unions.
fn derived(pieces: &[(&str, f32)]) -> Result<Merges, String> {
    let known: BTreeMap<_, _> = pieces.iter().copied().collect();
    merges(pieces.iter().copied(), |text| known.contains_key(text))
}

/// Writes merges with a space between their parts.
fn written(merges: &Merges) -> Vec<String> {
    merges
        .iter()
        .map(|(left, right)| format!("{left} {right}"))
        .collect()
}

/// The highest score comes first, then the longer left, then the longer right part.
#[test]
fn unions_are_ordered_by_score_and_lengths() {
    let pieces = [
        ("a", -9.0),
        ("b", -9.0),
        ("ab", -2.0),
        ("ba", -1.0),
        ("aba", -2.0),
        ("abab", -2.0),
    ];
    assert_eq!(
        written(&derived(&pieces).unwrap()),
        ["b a", "aba b", "ab ab", "ab a", "a ba", "a b"]
    );
}

/// An infinite score puts runs of spaces before every other union.
#[test]
fn infinite_scores_come_first() {
    let pieces = [
        ("\u{2581}", -5.0),
        ("t", -6.0),
        ("\u{2581}t", 0.0),
        ("\u{2581}\u{2581}", f32::INFINITY),
        ("\u{2581}\u{2581}\u{2581}", f32::INFINITY),
    ];
    assert_eq!(
        written(&derived(&pieces).unwrap()),
        [
            "\u{2581}\u{2581} \u{2581}",
            "\u{2581} \u{2581}\u{2581}",
            "\u{2581} \u{2581}",
            "\u{2581} t",
        ]
    );
}

/// Texts are only divided between characters, and only into pieces.
#[test]
fn parts_are_whole_characters_and_pieces() {
    let pieces = [("é", -1.0), ("n", -1.0), ("né", -2.0), ("née", -3.0)];
    assert_eq!(written(&derived(&pieces).unwrap()), ["n é"]);
    assert!(derived(&[("", -1.0), ("a", -2.0)]).unwrap().is_empty());
    assert!(derived(&[]).unwrap().is_empty());
}

/// Equal scores everywhere mean that the converter did not know them.
#[test]
fn scores_without_an_order_are_refused() {
    let lost = [
        ("a", -1000.0),
        ("b", -1000.0),
        ("ab", -1000.0),
        ("ba", -1000.0),
    ];
    let reason = derived(&lost).unwrap_err();
    assert!(reason.contains("all its scores are equal"), "{reason}");
    // The runs of spaces do not hide it, and they alone are no order.
    let mut spaced = lost.to_vec();
    spaced.extend([(" ", -1000.0), ("  ", f32::INFINITY)]);
    assert!(derived(&spaced).is_err());

    // A single union has no order to lose.
    assert_eq!(written(&derived(&lost[..3]).unwrap()), ["a b"]);
    let mut different = lost;
    different[3].1 = -999.0;
    assert_eq!(written(&derived(&different).unwrap()), ["b a", "a b"]);
}

/// The search for parts is bounded.
#[test]
fn long_pieces_are_refused() {
    let longest = "a".repeat(MAX_PIECE_BYTES);
    assert!(derived(&[(&longest, -1.0)]).is_ok());
    let longer = "a".repeat(MAX_PIECE_BYTES + 1);
    let reason = derived(&[(&longer, -1.0)]).unwrap_err();
    assert!(reason.contains("a piece has 257 bytes"), "{reason}");
}

/// The number of merges is bounded, however few pieces there are.
#[test]
fn many_merges_are_refused() {
    // Every text counts as a piece, which gives 255 merges for each union.
    let long = "a".repeat(MAX_PIECE_BYTES);
    let count = MAX_MERGES / (MAX_PIECE_BYTES - 1) + 1;
    let pieces = (0..count).map(|index| (long.as_str(), -(index as f32)));
    let reason = merges(pieces, |_| true).unwrap_err();
    assert!(reason.contains("more than 2097152 merges"), "{reason}");
}

/// The definition of the order, written as Transformers has it.
///
/// `generate_merges` collects the pairs of one union, sorts them by the
/// lengths of their parts in descending order, and then sorts all pairs by
/// the score of the union. Both sorts are stable.
fn reference(pieces: &[(String, f32)]) -> Vec<(String, String)> {
    let known: BTreeMap<_, _> = pieces.iter().cloned().collect();
    let mut all = Vec::new();
    for (union, score) in pieces {
        for (split, _) in union.char_indices().skip(1) {
            let (left, right) = union.split_at(split);
            if known.contains_key(left) && known.contains_key(right) {
                all.push((*score, left.to_owned(), right.to_owned()));
            }
        }
    }
    let length = |text: &String| text.chars().count();
    all.sort_by_key(|(_, left, right)| std::cmp::Reverse((length(left), length(right))));
    all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    all.into_iter()
        .map(|(_, left, right)| (left, right))
        .collect()
}

proptest! {
    /// The derived order is the one that Transformers defines.
    #[test]
    fn the_order_agrees_with_its_definition(
        vocabulary in proptest::collection::btree_map("[abé]{1,5}", -3_i8..3, 1..40),
    ) {
        let pieces: Vec<_> = vocabulary
            .into_iter()
            .map(|(text, score)| (text, f32::from(score)))
            .collect();
        let known: BTreeMap<_, _> = pieces.iter().cloned().collect();
        let borrowed = pieces.iter().map(|(text, score)| (text.as_str(), *score));
        let expected = reference(&pieces);
        match merges(borrowed, |text| known.contains_key(text)) {
            Ok(found) => prop_assert_eq!(found, expected),
            Err(_) => {
                let scores: Vec<_> = expected
                    .iter()
                    .map(|(left, right)| known[&format!("{left}{right}")])
                    .collect();
                prop_assert!(scores.len() > 1);
                prop_assert!(scores.windows(2).all(|pair| pair[0] == pair[1]));
            }
        }
    }
}
