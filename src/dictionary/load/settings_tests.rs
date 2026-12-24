//! Tests of strict configuration reading.

use serde_json::json;

use super::*;

/// Settings of an in-memory object.
fn settings(value: Value) -> Settings {
    let Value::Object(values) = value else {
        panic!("tests use objects")
    };
    Settings::new(Path::new("cfg.json"), values)
}

/// Writes `text` to a temporary file and reads it as settings.
fn read(text: impl AsRef<[u8]>) -> Result<Settings> {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("cfg.json");
    std::fs::write(&path, text).unwrap();
    Settings::read(&path)
}

/// Message of an error.
fn message<T: fmt::Debug>(result: Result<T>) -> String {
    result.unwrap_err().to_string()
}

/// Every accessor converts its type and removes the value, and `null` counts as absent.
#[test]
fn values_are_typed_and_taken_once() {
    let mut settings = settings(json!({
        "flag": true, "count": 7, "float_count": 32.0, "number": 0.5,
        "text": "relu", "nothing": null, "nested": {"k": 4},
    }));
    assert_eq!(settings.flag("flag").unwrap(), Some(true));
    assert_eq!(settings.flag("flag").unwrap(), None);
    assert_eq!(settings.count("count").unwrap(), Some(7));
    assert_eq!(settings.count("float_count").unwrap(), Some(32));
    assert_eq!(settings.number("number").unwrap(), Some(0.5));
    assert_eq!(settings.text("text").unwrap().as_deref(), Some("relu"));
    assert_eq!(settings.text("nothing").unwrap(), None);
    let mut nested = settings.object("nested").unwrap().unwrap();
    assert_eq!(nested.count("k").unwrap(), Some(4));
    settings.finish(&[]).unwrap();
}

/// Messages contain the file, the position inside it, and the value found.
#[test]
fn wrong_types_are_named_with_their_position() {
    let mut outer = settings(json!({"nested": {"k": "many"}, "flag": 1, "list": [1]}));
    let mut nested = outer.object("nested").unwrap().unwrap();
    assert_eq!(
        message(nested.count("k")),
        "artifact error at cfg.json: setting `nested.k` must be a nonnegative integer, found `\"many\"`"
    );
    assert!(message(outer.flag("flag")).contains("must be a Boolean, found `1`"));
    assert!(message(outer.text("list")).contains("must be a string, found a list"));
    let mut outer = settings(json!({"k": {"value": 32}}));
    assert!(message(outer.count("k")).contains("must be a nonnegative integer, found an object"));
}

/// Integers written as floats count, up to the largest one that a float represents exactly.
#[test]
fn counts_accept_only_exact_nonnegative_integers() {
    for (value, expected) in [
        (json!(0), Some(0)),
        (json!(-0.0), Some(0)),
        (json!(9_007_199_254_740_992.0), Some(9_007_199_254_740_992)),
        (json!(1.5), None),
        (json!(-1), None),
        (json!(-1.0), None),
        (json!(1e300), None),
    ] {
        let count = settings(json!({ "k": value.clone() })).count("k");
        assert_eq!(count.ok().flatten(), expected, "{value}");
    }
}

/// Two spellings of one setting may be present if they agree.
#[test]
fn older_spellings_move_to_the_current_one() {
    let mut renamed = settings(json!({"hook_point": "a", "same": 1, "alias": 1, "unset": null}));
    renamed.rename("hook_point", "hook_name").unwrap();
    renamed.rename("alias", "same").unwrap();
    renamed.rename("unset", "same").unwrap();
    renamed.rename("absent", "same").unwrap();
    assert_eq!(renamed.text("hook_name").unwrap().as_deref(), Some("a"));
    assert_eq!(renamed.count("same").unwrap(), Some(1));
    renamed.finish(&[]).unwrap();
    let mut different = settings(json!({"hook_point": "a", "hook_name": "b"}));
    let error = message(different.rename("hook_point", "hook_name"));
    assert!(
        error.contains("`hook_name` contradicts its older spelling `hook_point`"),
        "{error}"
    );
}

/// `float32` and `torch.float32` are the same dtype.
#[test]
fn dtypes_are_read_in_both_spellings_of_pytorch() {
    let dtype = |name: &str| settings(json!({ "dtype": name })).dtype("dtype");
    for (name, expected) in [
        ("float32", TensorDType::F32),
        ("torch.float32", TensorDType::F32),
        ("torch.float16", TensorDType::F16),
        ("bfloat16", TensorDType::BF16),
        ("float64", TensorDType::F64),
    ] {
        assert_eq!(dtype(name).unwrap(), Some(expected), "{name}");
    }
    assert!(message(dtype("torch.int8")).contains("must be a floating-point dtype"));
}

/// Lists of strings, untyped values, and the position of an absent object.
#[test]
fn lists_values_and_missing_objects_are_supported() {
    let mut outer =
        settings(json!({"names": ["a", "b"], "mixed": ["a", 1], "any": [1], "none": null}));
    assert_eq!(outer.texts("names").unwrap().unwrap(), ["a", "b"]);
    assert!(message(outer.texts("mixed")).contains("must be a list of strings, found a list"));
    assert_eq!(outer.value("any"), Some(json!([1])));
    assert_eq!(outer.value("none"), None);
    let empty = outer.empty("metadata");
    assert!(empty.values().is_empty());
    assert!(
        empty
            .error("k", "is bad")
            .to_string()
            .contains("setting `metadata.k` is bad")
    );
}

/// One message names all settings that are neither used nor known to have no effect.
#[test]
fn unknown_settings_are_refused_together() {
    let known = settings(json!({"seed": 42, "unset": null}));
    known.finish(&["seed"]).unwrap();
    let error = message(settings(json!({"b": 1, "a": 2, "seed": 3})).finish(&["seed"]));
    assert!(error.contains("unknown settings `a`, `b`"), "{error}");
}

/// Only the other value is refused, with its reason.
#[test]
fn a_flag_with_one_supported_value_may_be_absent() {
    let mut absent = settings(json!({}));
    absent.require_flag("signed", false, "reason").unwrap();
    let mut supported = settings(json!({"signed": false}));
    supported.require_flag("signed", false, "reason").unwrap();
    supported.finish(&[]).unwrap();
    let error = message(settings(json!({"signed": true})).require_flag("signed", false, "reason"));
    assert!(error.contains("`signed` is true, which is not supported: reason"));
}

/// Required settings are reported by name.
#[test]
fn a_missing_setting_is_named() {
    let settings = settings(json!({}));
    assert!(message(settings.require::<usize>("d_in", None)).contains("setting `d_in` is missing"));
    assert_eq!(settings.require("d_in", Some(3)).unwrap(), 3);
}

/// Duplicate keys at any depth, trailing text, and other top-level values are errors, and deep
/// nesting does not overflow the stack.
#[test]
fn files_must_hold_one_json_object_with_unique_keys() {
    assert_eq!(
        read(r#"{"a": [1, -2, 0.5, "x", false, null, {"b": 1}]}"#)
            .unwrap()
            .values()["a"],
        json!([1, -2, 0.5, "x", false, null, {"b": 1}])
    );
    assert!(message(read("[1]")).contains("expected a JSON object, found a list"));
    assert!(message(read(format!("\"{}\"", "x".repeat(50)))).contains("found a long string"));
    assert!(message(read("{")).contains("invalid JSON"));
    assert!(message(read(r#"{"a": 1} {}"#)).contains("invalid JSON"));
    assert!(message(read(r#"{"a": NaN}"#)).contains("invalid JSON"));
    for duplicate in [r#"{"k": 1, "k": 2}"#, r#"{"a": [{"k": 1, "k": 1}]}"#] {
        assert!(message(read(duplicate)).contains("duplicate key `k`"));
    }
    // Deep nesting is an error of the parser, not a stack overflow.
    assert!(message(read("[".repeat(100_000))).contains("invalid JSON"));
}

/// Folders, missing files, invalid UTF-8, and files past the size limit are errors.
#[test]
fn files_must_be_small_regular_text() {
    let folder = tempfile::tempdir().unwrap();
    assert!(message(read_text(folder.path())).contains("not a regular file"));
    assert!(matches!(
        read_text(&folder.path().join("absent")),
        Err(Error::Io { .. })
    ));
    let at_limit = " ".repeat(usize::try_from(MAX_BYTES).unwrap() - 2) + "{}";
    read(&at_limit).unwrap();
    assert!(message(read(at_limit + " ")).contains("must not exceed"));
    assert!(message(read([b'"', 0xff, b'"'])).contains("not UTF-8"));
}
