//! Tests of the stop filter against its definition, and of whole answers.

use proptest::prelude::*;

use super::*;
use crate::fixture::{byte_tokens, tokenizer};

/// The definition: the text before the longest stop string that ends at the
/// first character where any does.
fn definition(text: &str, stops: &[String]) -> (String, bool) {
    for (end, character) in text.char_indices() {
        let seen = &text[..end + character.len_utf8()];
        let longest = stops
            .iter()
            .filter(|stop| seen.ends_with(stop.as_str()))
            .map(String::len)
            .max();
        if let Some(length) = longest {
            return (seen[..seen.len() - length].to_owned(), true);
        }
    }
    (text.to_owned(), false)
}

/// Feeds pieces until the filter stops; returns the answer and every release.
fn filtered(pieces: &[&str], stops: &[String]) -> (String, bool, Vec<String>) {
    let mut filter = StopFilter::new(stops.to_vec());
    let mut released = Vec::new();
    for piece in pieces {
        let result = filter.push(piece);
        released.push(result.text);
        if result.stopped {
            return (released.concat(), true, released);
        }
    }
    released.push(filter.finish());
    (released.concat(), false, released)
}

/// Divides a text into pieces of one or more characters.
fn divided<'a>(text: &'a str, cuts: &[bool]) -> Vec<&'a str> {
    let mut pieces = Vec::new();
    let mut start = 0;
    for ((index, _), &cut) in text.char_indices().zip(cuts) {
        if cut && index > start {
            pieces.push(&text[start..index]);
            start = index;
        }
    }
    pieces.push(&text[start..]);
    pieces
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]

    /// The filter follows the definition however the text is divided.
    #[test]
    fn stops_do_not_depend_on_the_pieces(
        text in "[abé]{0,14}",
        stops in prop::collection::vec("[abé]{1,4}", 0..4),
        cuts in prop::collection::vec(any::<bool>(), 14),
    ) {
        let expected = definition(&text, &stops);
        let (answer, stopped, _) = filtered(&divided(&text, &cuts), &stops);
        prop_assert_eq!((answer, stopped), expected);
    }

    /// No released text is ever taken back, and nothing is held without need.
    #[test]
    fn text_is_released_as_early_as_possible(
        text in "[ab]{1,12}",
        stops in prop::collection::vec("[ab]{1,4}", 1..4),
    ) {
        let mut filter = StopFilter::new(stops.clone());
        let mut released = String::new();
        for (index, _) in text.char_indices() {
            released += &filter.push(&text[index..=index]).text;
            let seen = &text[..=index];
            if definition(seen, &stops).1 {
                break;
            }
            // Some continuation must be able to turn all that is held into a stop string.
            let held = &seen[released.len()..];
            prop_assert!(
                held.is_empty() || stops.iter().any(|stop| stop.starts_with(held) && stop != held)
            );
            // And what was released cannot belong to one.
            for start in 0..released.len() {
                prop_assert!(!stops.iter().any(|stop| stop.starts_with(&seen[start..])));
            }
        }
    }
}

/// Cases that are easy to get wrong.
#[test]
fn directed_stop_strings() {
    let stops = |list: &[&str]| list.iter().map(|&stop| stop.to_owned()).collect::<Vec<_>>();
    // The stop string that ends first counts, not the one that begins first.
    let (answer, stopped, _) = filtered(&["xab", "cd"], &stops(&["abcd", "b"]));
    assert_eq!((answer.as_str(), stopped), ("xa", true));
    // Of two that end together, the longer one.
    let (answer, stopped, _) = filtered(&["xabc"], &stops(&["c", "abc"]));
    assert_eq!((answer.as_str(), stopped), ("x", true));
    // A false start releases its text, and may contain the true one.
    let (answer, stopped, released) = filtered(&["\n", "\n#", " "], &stops(&["\n\n##", "\n\n\n"]));
    assert_eq!((answer.as_str(), stopped), ("\n\n# ", false));
    assert_eq!(released, ["", "", "\n\n# ", ""]);
    // Without stop strings everything passes at once.
    let (_, _, released) = filtered(&["a", "b"], &[]);
    assert_eq!(released, ["a", "b", ""]);
}

/// Characters that are spread over tokens arrive whole, and are cut nowhere.
#[test]
fn answers_wait_for_whole_characters() {
    let tokenizer = tokenizer();
    let tokens = byte_tokens("aé😀b");
    assert_eq!(tokens.len(), 1 + 2 + 4 + 1);
    let mut answer = AnswerText::new(&tokenizer, vec!["b".into()]);
    let pieces: Vec<Piece> = tokens.iter().map(|&t| answer.push(t).unwrap()).collect();
    let texts: Vec<&str> = pieces.iter().map(|piece| piece.text.as_str()).collect();
    assert_eq!(texts, ["a", "", "é", "", "", "", "😀", ""]);
    assert!(pieces.last().unwrap().stopped);

    // An answer that ends inside a character leaves its bytes out.
    let mut answer = AnswerText::new(&tokenizer, Vec::new());
    let mut text = String::new();
    for &token in &tokens[..5] {
        text += &answer.push(token).unwrap().text;
    }
    assert_eq!(text + &answer.finish(), "aé");
}

/// Special tokens leave no text.
#[test]
fn special_tokens_leave_no_text() {
    let tokenizer = tokenizer();
    let eos = tokenizer.metadata().special_tokens.eos.as_ref().unwrap().id;
    let mut answer = AnswerText::new(&tokenizer, Vec::new());
    assert_eq!(answer.push(eos).unwrap(), Piece::default());
    assert_eq!(answer.push(byte_tokens("x")[0]).unwrap().text, "x");
}

/// A continuation sees the end of its prompt, which some decoders need.
#[test]
fn continuations_complete_the_prompts_last_character() {
    let tokenizer = tokenizer();
    let tokens = byte_tokens("long prompt é");
    let (prompt, rest) = tokens.split_at(tokens.len() - 1);
    let mut answer = AnswerText::continuing(&tokenizer, prompt, Vec::new()).unwrap();
    assert_eq!(answer.push(rest[0]).unwrap().text, "é");
    let mut answer = AnswerText::new(&tokenizer, Vec::new());
    assert_eq!(answer.push(rest[0]).unwrap().text, "");
}
