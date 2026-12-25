//! Tests of the named rules for splitting a text.

use std::collections::BTreeSet;

use serde_json::{Value, json};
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
        // Exactly one step turns the text into the symbols of its bytes.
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

/// Describes the steps of a `pre_tokenizer` by what decides where words end.
fn steps(pipeline: &Value) -> Vec<String> {
    let single = std::slice::from_ref(pipeline);
    let steps = pipeline["pretokenizers"].as_array();
    steps
        .map_or(single, Vec::as_slice)
        .iter()
        .map(|step| match step["type"].as_str().unwrap() {
            "Split" => {
                // OLMo 2 drops what lies between the matches. Its pattern
                // matches letters, digits, whitespace, and all the rest, so
                // nothing does.
                let kept = [json!(["Isolated", false]), json!(["Removed", true])];
                assert!(kept.contains(&json!([step["behavior"], step["invert"]])));
                // A pattern may spell a line break or contain it.
                let pattern = step["pattern"]["Regex"].as_str().unwrap();
                pattern.replace('\r', r"\r").replace('\n', r"\n")
            }
            "ByteLevel" => {
                assert_eq!(step["add_prefix_space"], false);
                // Old files do not have this setting, which was always on.
                let splits = step["use_regex"].as_bool().unwrap_or(true);
                format!("bytes, split: {splits}")
            }
            "Digits" => format!("digits, single: {}", step["individual_digits"]),
            "Punctuation" => format!("punctuation, {}", step["behavior"]),
            other => panic!("unexpected step {other}"),
        })
        .collect()
}

/// Every entry has the steps, patterns, and settings of its original.
///
/// Token IDs alone would not show all differences: no vocabulary has tokens
/// for each letter that a pattern names.
#[test]
fn entries_equal_their_originals() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/gguf_tokenizers/originals.json"
    );
    let originals: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut compared = BTreeSet::new();
    for (case, original) in originals.as_object().unwrap() {
        let pipeline = &original["pipeline"];
        if pipeline["decoder"]["type"] != "ByteLevel" {
            continue; // Its tokens are spelled in characters.
        }
        let name = original["pre"].as_str().unwrap();
        let architecture = match original["architecture"].as_str().unwrap() {
            "SmolLM3ForCausalLM" => "smollm3",
            "NemotronHForCausalLM" => "nemotron_h",
            _ => "llama",
        };
        let entry = Splitting::find(name, Some(architecture)).unwrap();
        let built = serde_json::to_value(entry.pre_tokenizer().unwrap()).unwrap();
        assert_eq!(steps(&built), steps(&pipeline["pre_tokenizer"]), "{case}");
        let composes = pipeline["normalizer"]["type"] == "NFC";
        assert_eq!(entry.composes, composes, "{case}");
        let whole_words = original["model"]["ignore_merges"] == true;
        assert_eq!(entry.whole_words, whole_words, "{case}");
        compared.insert(TABLE.iter().position(|other| other == entry));
    }
    assert_eq!(compared.len(), TABLE.len(), "every entry needs an original");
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
