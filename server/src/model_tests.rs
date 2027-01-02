//! Tests of finding, loading, and naming a model.

use burn::backend::Flex;
use clap::Parser;

use super::*;
use crate::fixture;

/// Backend of the tests.
type TestBackend = Flex<f32, i32>;

/// Loads a model with some flags.
fn load_with(path: &Path, flags: &[&str]) -> Result<Model, ServerError> {
    let path = path.to_str().expect("temporary paths are UTF-8");
    let arguments = [&["transformers-server", path], flags].concat();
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
    let file = fs::File::create(&template).unwrap();
    file.set_len(MAX_TEMPLATE_BYTES + 1).unwrap();
    let error = load_with(directory.path(), &[&flag])
        .unwrap_err()
        .to_string();
    assert!(error.contains("other.jinja is larger than"), "{error}");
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

/// A GGUF file brings its settings and its tokens along.
#[test]
fn a_gguf_file_is_a_whole_model() {
    let directory = tempfile::TempDir::new().unwrap();
    let path = fixture::gguf_file(directory.path());
    let model = load_with(&path, &[]).unwrap();
    assert_eq!(model.name, "tiny.F16");
    // The model allows 512 positions, less than the default context.
    assert_eq!((model.vocabulary_size, model.context), (48, 512));
    assert_eq!(model.defaults.eos_token_ids, [2]);
    let encoding = model.tokenizer.encode("the", &Default::default()).unwrap();
    assert_eq!(encoding.token_ids()[0], [44]);
    assert!(model.tokenizer.metadata().chat_templates.is_empty());

    let template = directory.path().join("chat.jinja");
    fs::write(&template, "other").unwrap();
    let flag = format!("--chat-template={}", template.display());
    let model = load_with(&path, &[&flag]).unwrap();
    assert_eq!(
        model.tokenizer.metadata().chat_templates["default"],
        "other"
    );
    // The only model of a folder can also be given as the folder.
    let model = load_with(directory.path(), &[]).unwrap();
    let name = directory.path().file_name().unwrap().to_str().unwrap();
    assert_eq!((model.name.as_str(), model.vocabulary_size), (name, 48));
}

/// The commit that names a cache folder, and the hash that names a cached
/// file, are no names for a model.
#[cfg(unix)]
#[test]
fn cached_models_have_the_names_that_people_know() {
    let (_cache, snapshot) = fixture::hub_cache();
    let model = load_with(&snapshot, &[]).unwrap();
    assert_eq!(
        (model.name.as_str(), model.vocabulary_size),
        ("tiny/llama", 96)
    );
    let model = load_with(&snapshot.join("tiny.F16.gguf"), &[]).unwrap();
    assert_eq!(
        (model.name.as_str(), model.vocabulary_size),
        ("tiny.F16", 48)
    );
}

/// Problems name the directory and what is missing in it.
#[test]
fn problems_are_explained() {
    let directory = fixture::model_directory();
    let message = |flags: &[&str]| load_with(directory.path(), flags).unwrap_err().to_string();
    fs::remove_file(directory.path().join("tokenizer.json")).unwrap();
    assert!(message(&[]).contains("tokenizer.json"));
    fs::remove_file(directory.path().join("config.json")).unwrap();
    assert!(message(&[]).contains("cannot load the model"));
    let missing = directory.path().join("missing");
    let error = load_with(&missing, &[]).unwrap_err().to_string();
    assert!(error.contains("there is no file or folder"), "{error}");
    assert!(error.contains(missing.to_str().unwrap()), "{error}");
}
