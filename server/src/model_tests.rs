//! Tests of loading a model directory.

use burn::backend::Flex;
use clap::Parser;

use super::*;
use crate::fixture;

/// Backend of the tests.
type TestBackend = Flex<f32, i32>;

/// Loads a directory with some flags.
fn load_with(directory: &Path, flags: &[&str]) -> Result<Model, ServerError> {
    let directory = directory.to_str().expect("temporary paths are UTF-8");
    let arguments = [&["transformers-server", directory], flags].concat();
    let options = Options::parse_from(arguments);
    load::<TestBackend>(&options, &Default::default()).map(|(_, model)| model)
}

/// Names and limits come from the directory unless the options say otherwise.
#[test]
fn names_and_limits_have_defaults() {
    let directory = fixture::model_directory();
    let model = load_with(directory.path(), &[]).unwrap();
    let name = directory.path().file_name().unwrap().to_str().unwrap();
    assert_eq!(model.name, name);
    assert_eq!(
        (model.vocabulary_size, model.context),
        (96, DEFAULT_CONTEXT)
    );
    assert_eq!(model.max_new_tokens, usize::MAX);
    assert_eq!(model.defaults.eos_token_ids, [2]);
    assert!(model.created > 1_700_000_000);
    assert!(
        model
            .tokenizer
            .metadata()
            .chat_templates
            .contains_key("default")
    );

    let flags = ["--model-name=tiny", "--context=33", "--max-new-tokens=5"];
    let model = load_with(directory.path(), &flags).unwrap();
    assert_eq!(
        (model.name.as_str(), model.context, model.max_new_tokens),
        ("tiny", 33, 5)
    );
    assert_eq!((model.room(1), model.room(33), model.room(34)), (33, 1, 0));
}

/// A model with a small limit gets a small default context.
#[test]
fn the_default_context_respects_the_model() {
    let directory = fixture::model_directory();
    let path = directory.path().join("config.json");
    let configuration = fs::read_to_string(&path).unwrap();
    let smaller = configuration.replace(&fixture::POSITIONS.to_string(), "50");
    assert_ne!(smaller, configuration);
    fs::write(&path, smaller).unwrap();
    assert_eq!(load_with(directory.path(), &[]).unwrap().context, 50);
}

/// A template file replaces the checkpoint's own, and must be usable.
#[test]
fn chat_templates_can_be_replaced() {
    let directory = fixture::model_directory();
    let template = directory.path().join("other.jinja");
    fs::write(&template, "other").unwrap();
    let flag = format!("--chat-template={}", template.display());
    let model = load_with(directory.path(), &[&flag]).unwrap();
    assert_eq!(
        model.tokenizer.metadata().chat_templates["default"],
        "other"
    );
    fs::write(&template, " ").unwrap();
    assert!(load_with(directory.path(), &[&flag]).is_err());
    fs::remove_file(&template).unwrap();
    let error = load_with(directory.path(), &[&flag])
        .unwrap_err()
        .to_string();
    assert!(error.contains("other.jinja"), "{error}");
}

/// The tokenizer's end-of-sequence token ends answers even if the checkpoint
/// names another one.
#[test]
fn both_ends_of_sequence_count() {
    let directory = fixture::model_directory();
    let settings = directory.path().join("generation_config.json");
    fs::write(&settings, r#"{"eos_token_id": 1}"#).unwrap();
    let model = load_with(directory.path(), &[]).unwrap();
    assert_eq!(model.defaults.eos_token_ids, [1, 2]);
}

/// Problems name the directory or the flag.
#[test]
fn problems_are_explained() {
    let directory = fixture::model_directory();
    let message = |flags: &[&str]| load_with(directory.path(), flags).unwrap_err().to_string();
    assert!(message(&["--max-new-tokens=0"]).contains("--max-new-tokens"));
    fs::remove_file(directory.path().join("tokenizer.json")).unwrap();
    assert!(message(&[]).contains("tokenizer.json"));
    fs::remove_file(directory.path().join("config.json")).unwrap();
    assert!(message(&[]).contains("cannot load the model"));
}
