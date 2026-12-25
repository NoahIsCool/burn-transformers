//! Tests of the small YAML reader.

use proptest::prelude::*;
use serde_json::json;

use super::*;

/// Parses a document and returns it as a JSON value.
fn read(text: &str) -> Result<Value, String> {
    parse(text).map(Value::Object)
}

/// Comments, quotes, numbers, and Booleans of the published files give the values of a YAML parser.
#[test]
fn published_configurations_are_read() {
    let text = "# Llama 3.2\nmodel_name: \"meta-llama/Llama-3.2-1B\"\nmodel_kind: transcoder_set\n\nfeature_input_hook: \"hook_resid_mid\"  # before the MLP\nfeature_output_hook: 'hook_mlp_out'\nk: 128\nscale: 0.5\nflag: true\nunset: null\n";
    assert_eq!(
        read(text).unwrap(),
        json!({
            "model_name": "meta-llama/Llama-3.2-1B",
            "model_kind": "transcoder_set",
            "feature_input_hook": "hook_resid_mid",
            "feature_output_hook": "hook_mlp_out",
            "k": 128,
            "scale": 0.5,
            "flag": true,
            "unset": null,
        })
    );
}

/// Lists may be indented or not, as YAML allows.
#[test]
fn lists_of_strings_follow_a_key_without_value() {
    let text =
        "transcoders:\n  - \"hf://org/name/layer_0?revision=main\"\n  - plain\n# end\nk: 1\n";
    assert_eq!(
        read(text).unwrap(),
        json!({"transcoders": ["hf://org/name/layer_0?revision=main", "plain"], "k": 1})
    );
    assert_eq!(read("a:\n- 1\n- 2\n").unwrap(), json!({"a": [1, 2]}));
}

/// Quoted text stays text, and unquoted numbers, Booleans, and nulls have their type.
#[test]
fn scalars_have_the_types_of_yaml() {
    for (text, expected) in [
        ("0", json!(0)),
        ("-12", json!(-12)),
        ("1.50", json!(1.5)),
        ("-0.25", json!(-0.25)),
        ("true", json!(true)),
        ("false", json!(false)),
        ("null", json!(null)),
        ("~", json!(null)),
        ("", json!(null)),
        ("\"12\"", json!("12")),
        ("'a # b'", json!("a # b")),
        ("\"\"", json!("")),
        ("a#b", json!("a#b")),
        ("blocks.0.hook_z", json!("blocks.0.hook_z")),
        ("https://example.org/a", json!("https://example.org/a")),
    ] {
        assert_eq!(
            read(&format!("key: {text}")).unwrap()["key"],
            expected,
            "{text}"
        );
    }
}

/// Nesting, block text, escapes, and words that YAML versions disagree about are errors.
#[test]
fn everything_else_is_refused_with_its_line() {
    for (text, expected) in [
        ("a: 1\n  b: 2\n", "line 2: only `key: value` lines"),
        ("a: 1\nb\n", "line 2: only `key: value` lines"),
        ("a:1\n", "line 1: only `key: value` lines"),
        ("\"a\": 1\n", "line 1: only `key: value` lines"),
        ("a: 1\n---\n", "line 2: only `key: value` lines"),
        ("a: 1\n\ta: 1\n", "line 2: only `key: value` lines"),
        ("a: 1\na: 2\n", "line 2: duplicate key `a`"),
        ("- 1\n", "line 1: a list item without a key"),
        ("a: 1\n- 1\n", "line 2: a list item without a key"),
        ("a:\n- [1]\n", "line 2: unsupported list item"),
    ] {
        let message = read(text).unwrap_err();
        assert!(message.starts_with(expected), "{message}");
    }
    for value in [
        "|", ">", "[1, 2]", "{a: 1}", "&anchor", "*alias", "!tag", "%x", "@x", "`x`", "\"open",
        "\"a\\n\"", "'it''s'", "\"a\" b", "yes", "No", "TRUE", "a: b", "a:", "- 1", "1e5", ".5",
        "1.", "012", "1_000", "0x1F", "+1", "1.2.3", "a\u{7}",
    ] {
        let message = read(&format!("key: {value}")).unwrap_err();
        assert_eq!(message, "line 1: unsupported value", "{value}");
    }
}

proptest! {
    /// No text makes the reader panic.
    #[test]
    fn arbitrary_text_never_panics(text in "[a-z0-9:#'\"\\- \n.~\\\\é]{0,60}") {
        let _ = parse(&text);
    }

    /// Quoted text without escapes and integers survive.
    #[test]
    fn simple_values_round_trip(text in "[A-Za-z0-9 #:/._-]{0,30}", number in any::<i64>()) {
        let document = format!("text: \"{text}\"\nnumber: {number}\n");
        prop_assert_eq!(read(&document).unwrap(), json!({"text": text, "number": number}));
    }
}
