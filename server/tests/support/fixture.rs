//! Tiny models and tokenizers that need no download.
//!
//! The weights of the model directory are the library's committed Llama 3
//! golden checkpoint (four layers, 96 tokens, random values). It has no
//! tokenizer, so one is written beside it: three special tokens and 93 single
//! bytes, most of them printable ASCII characters. One character is therefore
//! one token, and the two bytes of `é` are two tokens, so that answers contain
//! incomplete characters.
//!
//! The GGUF file is another tiny model of the library's fixtures, which
//! llama.cpp's own converter wrote (two layers, 48 tokens, random values).
//!
//! Both the unit tests of the package and its integration tests include this
//! file, and neither uses all of it.
#![allow(dead_code)]

use std::{
    fs,
    path::{Path, PathBuf},
};

use serde_json::{Map, Value, json};
use tempfile::TempDir;
use transformers::LocalTokenizer;

#[path = "../../../tests/support/base64.rs"]
mod base64;

/// Special tokens; their positions are their IDs, as in the checkpoint's configuration.
const SPECIAL: [&str; 3] = ["<pad>", "<s>", "</s>"];

/// Tokens that one sequence of the fixture may have.
///
/// The checkpoint declares 64. Rotary positions have no weights, so a larger
/// limit is as good, and lets tests run answers that take a while.
pub const POSITIONS: usize = 8192;

/// Chat template of the fixture.
pub const CHAT_TEMPLATE: &str = "{% for message in messages %}{{ message.role }}: \
     {{ message.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}";

/// Returns the character that stands for a byte in a byte-level vocabulary.
///
/// This is GPT-2's table: printable Latin-1 characters stand for themselves,
/// and the other bytes for the characters from U+0100 on, in order.
fn byte_character(byte: u8) -> char {
    let printable = |byte: u8| matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    if printable(byte) {
        return char::from(byte);
    }
    let before = (0..byte).filter(|&other| !printable(other)).count();
    char::from_u32(0x100 + before as u32).expect("the table ends far below the surrogates")
}

/// Writes a byte-level tokenizer whose tokens are the special ones and `bytes`.
fn write_tokenizer(directory: &Path, bytes: &[u8]) {
    let mut vocabulary = Map::new();
    let mut added = Vec::new();
    for (id, token) in SPECIAL.iter().enumerate() {
        vocabulary.insert((*token).to_owned(), json!(id));
        added.push(json!({
            "id": id, "content": token, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true,
        }));
    }
    for (index, &byte) in bytes.iter().enumerate() {
        vocabulary.insert(
            byte_character(byte).to_string(),
            json!(SPECIAL.len() + index),
        );
    }
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true,
    });
    let tokenizer = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": byte_level,
        "post_processor": null,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": false, "vocab": vocabulary, "merges": [],
        },
    });
    let configuration = json!({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "pad_token": SPECIAL[0],
        "bos_token": SPECIAL[1],
        "eos_token": SPECIAL[2],
        "chat_template": CHAT_TEMPLATE,
    });
    write_json(&directory.join("tokenizer.json"), &tokenizer);
    write_json(&directory.join("tokenizer_config.json"), &configuration);
}

/// Writes one JSON file.
fn write_json(path: &Path, value: &Value) {
    fs::write(path, value.to_string()).expect("write a fixture file");
}

/// Returns a tokenizer that has a token for every byte: byte `b` is token `3 + b`.
pub fn tokenizer() -> LocalTokenizer {
    let directory = TempDir::new().expect("temporary directory");
    write_tokenizer(directory.path(), &(0..=255).collect::<Vec<u8>>());
    LocalTokenizer::from_directory(directory.path()).expect("load the byte tokenizer")
}

/// Returns the tokens of a text under [`tokenizer`].
pub fn byte_tokens(text: &str) -> Vec<u32> {
    text.bytes()
        .map(|byte| SPECIAL.len() as u32 + u32::from(byte))
        .collect()
}

/// Bytes that have a token in the model directory.
fn model_bytes() -> Vec<u8> {
    let mut bytes: Vec<u8> = (b' '..=b'~')
        .filter(|byte| !b"\\^`|~".contains(byte))
        .collect();
    bytes.extend(*b"\n\xC3\xA9");
    assert_eq!(
        SPECIAL.len() + bytes.len(),
        96,
        "the checkpoint has 96 tokens"
    );
    bytes
}

/// Creates a complete model directory.
pub fn model_directory() -> TempDir {
    let golden =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/tiny_goldens/llama3");
    let directory = TempDir::new().expect("temporary directory");
    fs::copy(
        golden.join("model.safetensors"),
        directory.path().join("model.safetensors"),
    )
    .expect("copy the golden weights");
    let configuration =
        fs::read_to_string(golden.join("config.json")).expect("read the golden configuration");
    let mut configuration: Value =
        serde_json::from_str(&configuration).expect("the golden configuration is JSON");
    configuration["max_position_embeddings"] = json!(POSITIONS);
    write_json(&directory.path().join("config.json"), &configuration);
    write_tokenizer(directory.path(), &model_bytes());
    directory
}

/// Writes a GGUF model into a directory and returns its path.
pub fn gguf_file(directory: &Path) -> PathBuf {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/gguf_models/llama3.json");
    let fixture = fs::read_to_string(fixture).expect("read the GGUF fixture");
    let fixture: Value = serde_json::from_str(&fixture).expect("the GGUF fixture is JSON");
    let content = fixture["files"]["llama3.gguf"].as_str().expect("the file");
    let path = directory.join("tiny.F16.gguf");
    fs::write(&path, base64::decode(content)).expect("write the GGUF file");
    path
}

/// Commit of the snapshot in [`hub_cache`].
pub const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// Creates a Hugging Face cache with the model `tiny/llama` and returns its snapshot, too.
///
/// As in a real cache, the snapshot consists of links to files that are named
/// after their content. It holds the files of the model directory and the GGUF
/// model.
#[cfg(unix)]
pub fn hub_cache() -> (TempDir, PathBuf) {
    let model = model_directory();
    gguf_file(model.path());
    let cache = TempDir::new().expect("temporary directory");
    let repository = cache.path().join("models--tiny--llama");
    let snapshot = repository.join("snapshots").join(COMMIT);
    for folder in [
        &snapshot,
        &repository.join("blobs"),
        &repository.join("refs"),
    ] {
        fs::create_dir_all(folder).expect("create a cache folder");
    }
    fs::write(repository.join("refs/main"), COMMIT).expect("write the reference");
    let files = fs::read_dir(model.path()).expect("list the model directory");
    for (number, file) in files.enumerate() {
        let file = file.expect("a file of the model");
        let blob = format!("{number:064x}");
        fs::copy(file.path(), repository.join("blobs").join(&blob)).expect("store a file");
        let target = Path::new("../../blobs").join(blob);
        std::os::unix::fs::symlink(target, snapshot.join(file.file_name())).expect("link a file");
    }
    (cache, snapshot)
}
