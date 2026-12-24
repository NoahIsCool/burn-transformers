//! Tests of the named rules for splitting a text.

use std::collections::BTreeSet;

use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

use super::*;

/// Splits a text and shows every space and line break as itself.
fn split(name: &str, architecture: Option<&str>, text: &str) -> Vec<String> {
    let splitting = Splitting::find(name, architecture).unwrap();
    let mut state = PreTokenizedString::from(text);
    splitting
        .pre_tokenizer()
        .unwrap()
        .pre_tokenize(&mut state)
        .unwrap();
    let words = state.get_splits(OffsetReferential::Original, OffsetType::Byte);
    words
        .into_iter()
        .map(|(_, (start, end), _)| text[start..end].to_owned())
        .collect()
}

/// Every entry can be found, and its rules can be compiled.
#[test]
fn all_entries_are_reachable_and_valid() {
    let mut general = BTreeSet::new();
    for entry in &TABLE {
        assert!(!entry.names.is_empty() && !entry.steps.is_empty());
        entry.pre_tokenizer().unwrap();
        for name in entry.names {
            if entry.architectures.is_empty() {
                assert!(general.insert(*name), "{name} occurs twice");
                assert_eq!(Splitting::find(name, None), Some(entry));
                assert_eq!(Splitting::find(name, Some("other")), Some(entry));
            }
            for architecture in entry.architectures {
                assert_eq!(Splitting::find(name, Some(architecture)), Some(entry));
            }
        }
        // The last step always turns the text into the symbols of its bytes.
        let bytes = |step: &Step| matches!(step, Step::Words | Step::Bytes);
        assert_eq!(entry.steps.iter().filter(|step| bytes(step)).count(), 1);
    }
    for entry in &TABLE {
        // An exception stands before the general entry that it overrides.
        assert!(entry.names.iter().all(|name| general.contains(name)));
    }
    for unknown in ["", "default", "llama", "qwen", "QWEN2"] {
        assert_eq!(Splitting::find(unknown, None), None);
    }
}

/// Two architectures share a name but not all settings.
#[test]
fn architectures_choose_between_equal_names() {
    let find = |name, architecture| Splitting::find(name, Some(architecture)).unwrap();
    assert!(find("smaug-bpe", "smollm3").whole_words);
    assert!(!find("smaug-bpe", "llama").whole_words);
    for name in ["pixtral", "tekken"] {
        assert!(find(name, "llama").begins);
        assert!(!find(name, "nemotron_h").begins);
        assert!(!find(name, "nemotron_h_moe").begins);
    }
}

/// Digits stay together in groups of one or three.
#[test]
fn digits_are_grouped() {
    let text = "in 12345";
    let single = ["in", " ", "1", "2", "3", "4", "5"];
    for name in [
        "qwen2",
        "qwen35",
        "qwen4",
        "tekken",
        "smollm",
        "deepseek-llm",
    ] {
        assert_eq!(split(name, None, text), single, "{name}");
    }
    for name in ["llama-bpe", "gpt-4o", "glm4", "dbrx", "deepseek-v3"] {
        assert_eq!(split(name, None, text), ["in", " ", "123", "45"], "{name}");
    }
    assert_eq!(split("gpt-2", None, text), ["in", " 12345"]);
}

/// Contractions, capitals, and accents that follow a letter.
#[test]
fn words_end_where_the_original_ends_them() {
    assert_eq!(split("llama-bpe", None, "we'LL go"), ["we", "'LL", " go"]);
    assert_eq!(split("gpt-2", None, "we'LL go"), ["we", "'", "LL", " go"]);
    assert_eq!(split("gpt-4o", None, "we'LL go"), ["we'LL", " go"]);
    assert_eq!(split("tekken", None, "we'll go"), ["we", "'ll", " go"]);

    assert_eq!(split("gpt-4o", None, "helloWorld"), ["hello", "World"]);
    assert_eq!(split("qwen2", None, "helloWorld"), ["helloWorld"]);

    // A letter without a composed form, followed by a combining accent.
    let accent = "x\u{301}y";
    assert_eq!(split("qwen2", None, accent), ["x", "\u{301}y"]);
    assert_eq!(split("qwen35", None, accent), [accent]);
}

/// Line breaks belong to punctuation in some rules and never in others.
#[test]
fn line_breaks_follow_punctuation() {
    let text = "a;\n\n  b/\n";
    assert_eq!(split("qwen2", None, text), ["a", ";\n\n", " ", " b", "/\n"]);
    assert_eq!(
        split("seed-coder", None, text),
        ["a", ";", "\n\n", " ", " b", "/", "\n"]
    );
}

/// The rules of `DeepSeek` separate scripts and punctuation.
#[test]
fn deepseek_separates_scripts() {
    assert_eq!(
        split("deepseek-llm", None, "Hi 你好,x \n"),
        ["Hi", " ", "你好", ",", "x", " ", "\n"]
    );
    assert_eq!(split("deepseek-coder", None, "a+b"), ["a", "+", "b"]);
    assert_eq!(split("falcon3", None, "a, 12"), ["a", ",", " ", "1", "2"]);
}
