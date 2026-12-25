//! Tokenizers of GGUF files compared with the originals that they come from.
//!
//! `scripts/generate_gguf_tokenizer_goldens.py` gives a toy vocabulary to the
//! `tokenizer.json` of one published model for each supported kind of
//! tokenizer and converts it with llama.cpp's own converter. The vocabulary has
//! many tokens that reach across the borders between words, so that most
//! differences in the splitting change token IDs. It cannot have them for every
//! letter that a rule names; a unit test therefore compares the rules
//! themselves with those of the originals.
//!
//! The original, read by the ordinary loader, is the reference. The digests in
//! the fixture make sure that it is the tokenizer that Hugging Face's Python
//! package had.
//!
//! An ignored test does the same with a complete vocabulary. It needs a file and
//! the folder of the model that it was converted from.

#![cfg(feature = "tokenizers")]

use std::{fs, path::Path, sync::LazyLock};

use proptest::{prelude::*, strategy::ValueTree, test_runner::TestRunner};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use transformers::{
    EncodeOptions, LocalTokenizer,
    checkpoint::{ArtifactLimits, gguf::GgufModel},
};

#[path = "support/base64.rs"]
mod base64;

/// The toy whose GGUF file asks for a BOS token that the original leaves out.
///
/// The chat template of Gemma 4 writes this token itself. The converter always
/// switches it on, and so does llama.cpp.
const BEGINS_IN_GGUF: &str = "gemma-4";

/// Random texts for a complete vocabulary.
const RANDOM_TEXTS: usize = 10_000;

/// A tokenizer in both forms.
struct Case {
    /// Name in the fixtures.
    name: String,
    /// The `tokenizer.json` of the original with the toy vocabulary.
    original: LocalTokenizer,
    /// What the import makes of the converted file.
    imported: LocalTokenizer,
    /// BOS token that the file asks for although the original adds none.
    begins: Option<u32>,
    /// Tokens with a role in the original, as in `tokenizer_config.json`.
    roles: Map<String, Value>,
    /// SHA-256 of the token IDs of all sample texts.
    digest: String,
}

/// Reads one of the two fixtures.
fn fixture(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gguf_tokenizers")
        .join(name);
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// Generated files, vocabularies, and texts.
static GOLDENS: LazyLock<Value> = LazyLock::new(|| fixture("goldens.json"));

/// Every case, opened once.
static CASES: LazyLock<Vec<Case>> = LazyLock::new(|| {
    let originals = fixture("originals.json");
    let cases = GOLDENS["cases"].as_object().unwrap();
    assert_eq!(cases.len(), originals.as_object().unwrap().len());
    cases
        .iter()
        .map(|(name, golden)| open(name, golden, &originals[name]))
        .collect()
});

/// Opens both forms of a tokenizer.
fn open(name: &str, golden: &Value, original: &Value) -> Case {
    let vocabulary = &GOLDENS["vocabularies"][golden["vocabulary"].as_str().unwrap()];
    let folder = tempfile::tempdir().unwrap();
    let document = original_tokenizer(original, vocabulary).to_string();
    fs::write(folder.path().join("tokenizer.json"), document).unwrap();
    let reference = LocalTokenizer::from_directory(folder.path()).unwrap();

    // Without a `tokenizer.json` in its folder the file has to suffice.
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("toy.gguf");
    fs::write(&path, base64::decode(golden["gguf"].as_str().unwrap())).unwrap();
    let model = GgufModel::open(&path, &ArtifactLimits::default()).unwrap();
    let imported =
        LocalTokenizer::from_gguf(&model).unwrap_or_else(|error| panic!("{name}: {error}"));
    Case {
        name: name.to_owned(),
        begins: additional_bos(&model, &reference),
        original: reference,
        imported,
        roles: original["roles"].as_object().unwrap().clone(),
        digest: golden["ids_sha256"].as_str().unwrap().to_owned(),
    }
}

/// Puts the pipeline of an original around a toy vocabulary.
///
/// Tokens in bytes come before the added tokens, and tokens in characters,
/// which have scores, after them.
fn original_tokenizer(original: &Value, vocabulary: &Value) -> Value {
    let mut added = original["added_tokens"].as_array().unwrap().clone();
    let tokens = vocabulary["tokens"].as_array().unwrap();
    let texts = added.iter().map(|token| &token["content"]);
    let order: Vec<&Value> = if vocabulary["scores"].is_null() {
        tokens.iter().chain(texts).collect()
    } else {
        texts.chain(tokens).collect()
    };
    let mut numbers = Map::new();
    for text in order {
        let next = numbers.len();
        numbers.entry(text.as_str().unwrap()).or_insert(next.into());
    }
    for token in &mut added {
        token["id"] = numbers[token["content"].as_str().unwrap()].clone();
        for property in ["single_word", "lstrip", "rstrip"] {
            token[property] = false.into();
        }
    }
    added.sort_by_key(|token| token["id"].as_u64());

    let pipeline = &original["pipeline"];
    let mut template = pipeline["post_processor"].clone();
    renumber(&mut template, &numbers);
    let mut model = original["model"].clone();
    model["merges"] = vocabulary["merges"].clone();
    model["vocab"] = numbers.into();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": pipeline["normalizer"],
        "pre_tokenizer": pipeline["pre_tokenizer"],
        "post_processor": template,
        "decoder": pipeline["decoder"],
        "model": model,
    })
}

/// Gives the special tokens of a template the numbers of the toy vocabulary.
fn renumber(value: &mut Value, numbers: &Map<String, Value>) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(|item| renumber(item, numbers)),
        Value::Object(entries) => {
            if let Some(Value::Array(tokens)) = entries.get("tokens") {
                let ids = tokens
                    .iter()
                    .map(|token| numbers[token.as_str().unwrap()].clone())
                    .collect();
                entries.insert("ids".into(), Value::Array(ids));
            } else {
                entries
                    .values_mut()
                    .for_each(|item| renumber(item, numbers));
            }
        }
        _ => {}
    }
}

/// Encodes a text, which the library refuses if it has no tokens.
fn ids(tokenizer: &LocalTokenizer, text: &str, add_special_tokens: bool) -> Vec<u32> {
    let options = EncodeOptions {
        add_special_tokens,
        ..EncodeOptions::default()
    };
    match tokenizer.encode(text, &options) {
        Ok(batch) => batch.token_ids()[0].clone(),
        Err(error) if error.to_string().contains("encoded to no tokens") => Vec::new(),
        Err(error) => panic!("{text:?}: {error}"),
    }
}

/// Returns the BOS token that a file asks for although the original adds none.
///
/// Older converters copied this flag from `tokenizer_config.json`, which the
/// `tokenizer.json` overrules in Transformers 5 and in the pinned converter.
/// llama.cpp follows the file, and so does the import.
fn additional_bos(model: &GgufModel, original: &LocalTokenizer) -> Option<u32> {
    let entry = |key: &str| model.metadata().get(&format!("tokenizer.ggml.{key}"));
    let asked = entry("add_bos_token")?.as_bool().unwrap();
    let bos = u32::try_from(entry("bos_token_id")?.as_u64().unwrap()).unwrap();
    (asked && ids(original, "a", true).first() != Some(&bos)).then_some(bos)
}

/// Checks that both forms of a tokenizer treat a text alike.
fn compare(case: &Case, text: &str) -> std::result::Result<(), TestCaseError> {
    let name = &case.name;
    let expected = ids(&case.original, text, false);
    prop_assert_eq!(
        &ids(&case.imported, text, false),
        &expected,
        "{}: {:?}",
        name,
        text
    );
    let mut framed = Vec::from_iter(case.begins);
    framed.extend(ids(&case.original, text, true));
    prop_assert_eq!(
        ids(&case.imported, text, true),
        framed,
        "{}: {:?}",
        name,
        text
    );
    prop_assert_eq!(
        case.imported.decode(&expected, false).unwrap(),
        case.original.decode(&expected, false).unwrap(),
        "{}: {:?}",
        name,
        text
    );
    Ok(())
}

/// Texts whose token IDs are in the fixture.
fn samples() -> Vec<&'static str> {
    let texts = GOLDENS["texts"].as_array().unwrap().iter();
    texts.map(|text| text.as_str().unwrap()).collect()
}

/// The sample texts get the token IDs that Hugging Face's package assigns.
#[test]
fn imported_tokenizers_reproduce_the_samples() {
    let texts = samples();
    for case in CASES.iter() {
        let rows: Vec<_> = texts
            .iter()
            .map(|text| ids(&case.original, text, true))
            .collect();
        let digest = Sha256::digest(serde_json::to_vec(&rows).unwrap());
        assert_eq!(format!("{digest:x}"), case.digest, "{}", case.name);
        for text in &texts {
            compare(case, text).unwrap();
        }
    }
}

/// The special tokens keep their roles.
#[test]
fn imported_tokenizers_keep_the_special_tokens() {
    for case in CASES.iter() {
        let special = &case.imported.metadata().special_tokens;
        let found: Map<String, Value> = special
            .named()
            .map(|(role, token)| (role.to_owned(), token.content.clone().into()))
            .collect();
        for (role, text) in &case.roles {
            assert_eq!(found.get(role), Some(text), "{}: {role}", case.name);
        }
        let begins = special.bos.as_ref().map(|token| token.id);
        let expected = begins.filter(|_| case.name == BEGINS_IN_GGUF);
        assert_eq!(case.begins, expected, "{}", case.name);
    }
}

/// Texts that mix scripts, digits, punctuation, whitespace, and special tokens.
fn texts_of_all_kinds() -> impl Strategy<Value = String> {
    let special = prop::sample::select(vec![
        "<s>",
        "</s>",
        "<bos>",
        "<|endoftext|>",
        "<|im_end|>",
        "<tool_call>",
        "<｜end▁of▁sentence｜>",
        "<|im_",
        "<0x0A>",
        "\u{2581}\u{2581}",
        "\u{120}",
        "\u{10a}",
        "\u{f5}",
        "xylem",
        " xylem",
    ]);
    let part = prop_oneof![
        4 => "[a-z]{1,8}",
        2 => "[A-Za-z]{1,6}",
        3 => "[ ]{1,3}",
        2 => "[ \t\r\n]{1,5}",
        2 => "[0-9]{1,7}",
        3 => r"[!-/:-@\[-`{-~]{1,4}",
        1 => "['’](s|S|t|T|re|Re|VE|m|ll|LL|d)",
        2 => "[À-ÿĀ-ſΑ-ωА-я]{1,5}",
        1 => "[\u{300}-\u{30c}\u{323}\u{327}]{1,2}",
        1 => "[一-龥ぁ-んァ-ヶ가-힣]{1,4}",
        1 => "[ก-๛ऀ-ॿא-ת؀-ۿ]{1,4}",
        1 => "[٠-٩０-９²½Ⅷ①]{1,3}",
        1 => "[ａ-ｚ！-／、。“”–—…]{1,3}",
        1 => "[\u{a0}\u{2003}\u{3000}\u{200b}\u{200d}\u{feff}\u{0}-\u{1f}\u{7f}-\u{9f}]{1,2}",
        1 => "[🚀👩🏽💻🇺🇸\u{fe0f}\u{1d400}\u{20000}]{1,3}",
        1 => "\\PC{1,3}",
        2 => special.prop_map(str::to_owned),
    ];
    prop::collection::vec(part, 0..10).prop_map(|parts| parts.concat())
}

proptest! {
    /// Any text gets the same token IDs from both forms of every tokenizer.
    #[test]
    fn imported_tokenizers_agree_on_random_texts(text in texts_of_all_kinds()) {
        for case in CASES.iter() {
            compare(case, &text)?;
        }
    }
}

/// A complete vocabulary behaves like the `tokenizer.json` that it came from.
#[test]
#[ignore = "requires TRANSFORMERS_GGUF_FILE and TRANSFORMERS_GGUF_ORIGINAL_DIR"]
fn a_real_tokenizer_agrees_with_its_original() {
    let path = |name: &str| std::env::var_os(name).unwrap_or_else(|| panic!("set {name}"));
    let file = path("TRANSFORMERS_GGUF_FILE");
    let model = GgufModel::open(&file, &ArtifactLimits::default()).unwrap();
    let original = LocalTokenizer::from_directory(path("TRANSFORMERS_GGUF_ORIGINAL_DIR")).unwrap();
    let imported = LocalTokenizer::from_gguf(&model).unwrap();
    // Otherwise the test would compare a `tokenizer.json` with itself.
    assert_eq!(imported.source().extension().unwrap(), "gguf");
    let case = Case {
        name: Path::new(&file).display().to_string(),
        begins: additional_bos(&model, &original),
        original,
        imported,
        roles: Map::new(),
        digest: String::new(),
    };
    let mut texts: Vec<_> = samples().into_iter().map(str::to_owned).collect();
    let mut runner = TestRunner::deterministic();
    let random = texts_of_all_kinds();
    texts.extend((0..RANDOM_TEXTS).map(|_| random.new_tree(&mut runner).unwrap().current()));
    let tokens: usize = texts
        .iter()
        .map(|text| {
            compare(&case, text).unwrap();
            ids(&case.imported, text, false).len()
        })
        .sum();
    println!("{} texts, {tokens} tokens", texts.len());
    if let Some(bos) = case.begins {
        println!("the file asks for BOS token {bos}, which the original leaves out");
    }
}
