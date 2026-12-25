//! Damaged GGUF models and tokenizers through the complete import.
//!
//! The header of a file may be well-formed and still describe nonsense. The
//! import derives a configuration, a tensor inventory, and a tokenizer from
//! it, so every entry reaches code that divides, indexes, or allocates. The
//! harness starts from the files that llama.cpp's converter wrote for the tests
//! of the library: one tiny model for each supported architecture
//! (`tests/fixtures/gguf_models`) and one vocabulary for each kind of tokenizer
//! (`tests/fixtures/gguf_tokenizers`). It damages up to three parts of one file:
//!
//! - an entry is dropped, gets another value, or is taken from another file,
//!   and lists lose, repeat, or exchange elements;
//! - a tensor is dropped, renamed, repeated, reshaped, or gets another type.
//!
//! Nobody predicts which damage is harmful. Instead the harness checks:
//!
//! 1. An undamaged file loads.
//! 2. No file causes a panic, and every refusal has a message.
//! 3. A model that loads has used every tensor of its file, and computes logits
//!    for each of its tokens.
//! 4. A tokenizer that opens only returns numbers of tokens that exist, and
//!    decodes them.

use std::{fs, path::Path, sync::LazyLock};

use burn::{
    backend::Flex,
    tensor::{Int, Tensor as Array, TensorData},
};
use serde_json::Value;
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, EncodeOptions, ForwardOptions, LocalTokenizer,
    checkpoint::{ArtifactLimits, DTypePolicy, LoadOptions, TensorDType, gguf::GgufModel},
};

use crate::{
    Bytes,
    gguf::{Contents, STRING, Stored, Tensor, from_base64},
};

/// Fixtures with one model each.
///
/// The split model is left out: it has the architecture of the first two.
const MODELS: [(&str, &str); 16] = [
    (
        "llama3",
        include_str!("../../tests/fixtures/gguf_models/llama3.json"),
    ),
    (
        "llama-fused",
        include_str!("../../tests/fixtures/gguf_models/llama-fused.json"),
    ),
    (
        "qwen2",
        include_str!("../../tests/fixtures/gguf_models/qwen2.json"),
    ),
    (
        "qwen3",
        include_str!("../../tests/fixtures/gguf_models/qwen3.json"),
    ),
    (
        "qwen3-moe",
        include_str!("../../tests/fixtures/gguf_models/qwen3-moe.json"),
    ),
    (
        "smollm3",
        include_str!("../../tests/fixtures/gguf_models/smollm3.json"),
    ),
    (
        "olmo2",
        include_str!("../../tests/fixtures/gguf_models/olmo2.json"),
    ),
    (
        "gemma2",
        include_str!("../../tests/fixtures/gguf_models/gemma2.json"),
    ),
    (
        "gemma3",
        include_str!("../../tests/fixtures/gguf_models/gemma3.json"),
    ),
    (
        "gpt-oss",
        include_str!("../../tests/fixtures/gguf_models/gpt-oss.json"),
    ),
    (
        "qwen35",
        include_str!("../../tests/fixtures/gguf_models/qwen35.json"),
    ),
    (
        "deepseek-v2",
        include_str!("../../tests/fixtures/gguf_models/deepseek-v2.json"),
    ),
    (
        "deepseek-v3",
        include_str!("../../tests/fixtures/gguf_models/deepseek-v3.json"),
    ),
    (
        "nemotron-h",
        include_str!("../../tests/fixtures/gguf_models/nemotron-h.json"),
    ),
    (
        "nemotron-h-moe",
        include_str!("../../tests/fixtures/gguf_models/nemotron-h-moe.json"),
    ),
    (
        "muse-glimmer",
        include_str!("../../tests/fixtures/gguf_models/muse-glimmer.json"),
    ),
];

/// Fixture with all vocabularies.
const TOKENIZERS: &str = include_str!("../../tests/fixtures/gguf_tokenizers/goldens.json");

/// One file of the fixtures.
struct Original {
    /// Name of the fixture.
    name: String,
    /// Parts of the file.
    contents: Contents,
}

/// All files, the models first.
static ORIGINALS: LazyLock<Vec<Original>> = LazyLock::new(|| {
    let original = |name: &str, file: &Value| Original {
        name: name.to_owned(),
        contents: Contents::read(&from_base64(file.as_str().expect("base64"))),
    };
    let parse = |text| serde_json::from_str::<Value>(text).expect("a JSON fixture");
    let models = MODELS.iter().map(|(name, text)| {
        let fixture = parse(text);
        let files = fixture["files"].as_object().expect("files");
        original(name, files.values().next().expect("a file"))
    });
    let mut originals: Vec<_> = models.collect();
    let fixture = parse(TOKENIZERS);
    let cases = fixture["cases"].as_object().expect("cases");
    originals.extend(
        cases
            .iter()
            .map(|(name, case)| original(name, &case["gguf"])),
    );
    originals
});

/// Numbers that are special as a size, a count, or a token.
const NUMBERS: [u64; 14] = [
    0,
    1,
    2,
    3,
    5,
    8,
    255,
    1 << 16,
    (1 << 18) + 1,
    i32::MAX as u64,
    u32::MAX as u64,
    1 << 32,
    i64::MAX as u64,
    u64::MAX,
];

/// Texts that some entry of a supported file has, and some that none has.
const TEXTS: [&str; 24] = [
    "",
    "llama",
    "gemma4",
    "gpt2",
    "bert",
    "none",
    "no_vocab",
    "linear",
    "yarn",
    "longrope",
    "default",
    "gpt-2",
    "smollm",
    "tekken",
    "never",
    "first",
    "always",
    "adapter",
    "model",
    "qwen35",
    "deepseek2",
    "{{ messages[0].content }}",
    "\u{2581}",
    "\0",
];

/// Decodes a value of any type, often one that validation has to judge.
fn value(bytes: &mut Bytes<'_>) -> Stored {
    let number = bytes.pick(&NUMBERS);
    let one = match bytes.below(7) {
        0 | 1 => (4, (number as u32).to_le_bytes().to_vec()),
        2 => (5, (number as i32).wrapping_neg().to_le_bytes().to_vec()),
        3 => (10, number.to_le_bytes().to_vec()),
        4 => {
            let number = bytes.interesting_float() as f32;
            (6, number.to_le_bytes().to_vec())
        }
        5 => (7, vec![u8::from(bytes.flag())]),
        _ => (STRING, bytes.pick(&TEXTS).as_bytes().to_vec()),
    };
    match bytes.byte() {
        0..=191 => Stored::One(one.0, one.1),
        _ => Stored::Many(one.0, vec![one.1; bytes.below(6)]),
    }
}

/// Decodes a position below `bound`, which may exceed 256; zero if it is zero.
fn position(bytes: &mut Bytes<'_>, bound: usize) -> usize {
    let number = usize::from(bytes.byte()) * 256 + usize::from(bytes.byte());
    number.checked_rem(bound).unwrap_or(0)
}

/// Changes the elements of a list, or replaces another value.
fn change(bytes: &mut Bytes<'_>, stored: &mut Stored) {
    let Stored::Many(_, elements) = stored else {
        *stored = value(bytes);
        return;
    };
    let (first, second) = (
        position(bytes, elements.len()),
        position(bytes, elements.len()),
    );
    match bytes.below(5) {
        0 => {
            elements.pop();
        }
        1 if !elements.is_empty() => elements.swap(first, second),
        2 if !elements.is_empty() => elements[first] = elements[second].clone(),
        3 if !elements.is_empty() => {
            let element = &mut elements[first];
            if let Some(byte) = element.first_mut() {
                *byte = bytes.byte();
            }
        }
        _ => *stored = value(bytes),
    }
}

/// Damages one metadata entry.
fn damage_entry(bytes: &mut Bytes<'_>, contents: &mut Contents) {
    let index = position(bytes, contents.entries.len());
    let kind = bytes.below(8);
    if kind == 0 {
        // An entry of another file, under the name of this architecture.
        let donor = &bytes.pick(&originals()).contents.entries;
        let (key, stored) = &donor[position(bytes, donor.len())];
        let own = contents.entries.iter().find_map(|(key, value)| {
            let architecture = match value {
                Stored::One(_, bytes) if key == "general.architecture" => bytes,
                _ => return None,
            };
            std::str::from_utf8(architecture).ok()
        });
        let key = match (key.split_once('.'), own) {
            (Some((prefix, rest)), Some(own)) if !["general", "tokenizer"].contains(&prefix) => {
                format!("{own}.{rest}")
            }
            _ => key.clone(),
        };
        contents.entries.retain(|(other, _)| *other != key);
        contents.entries.push((key, stored.clone()));
        return;
    }
    let Some((_, stored)) = contents.entries.get_mut(index) else {
        return;
    };
    match kind {
        1 => {
            contents.entries.remove(index);
        }
        2 => {
            // A neighbor of the stored number, or another first letter.
            if let Stored::One(_, bytes) = stored
                && let Some(byte) = bytes.first_mut()
            {
                *byte = byte.wrapping_add(1);
            }
        }
        _ => change(bytes, stored),
    }
}

/// Returns references to all files, from which [`Bytes::pick`] can choose.
fn originals() -> Vec<&'static Original> {
    ORIGINALS.iter().collect()
}

/// Number, scalars per block, and bytes per block of a few types.
const KINDS: [(u32, u64, u64); 7] = [
    (0, 1, 4),
    (1, 1, 2),
    (30, 1, 2),
    (28, 1, 8),
    (26, 1, 4),
    (8, 32, 34),
    (35, 256, 66),
];

/// Gives a tensor the payload length that its description demands.
fn resize(tensor: &mut Tensor) {
    let elements: u64 = tensor.extents.iter().product();
    if let Some((_, scalars, size)) = KINDS.iter().find(|(kind, ..)| *kind == tensor.kind) {
        let bytes = elements / scalars * size;
        tensor.payload.resize(bytes as usize, 0);
    }
}

/// Damages the description of one tensor and keeps its payload consistent.
fn damage_tensor(bytes: &mut Bytes<'_>, tensors: &mut Vec<Tensor>) {
    if tensors.is_empty() {
        return;
    }
    let (index, other) = (
        position(bytes, tensors.len()),
        position(bytes, tensors.len()),
    );
    match bytes.below(6) {
        0 => {
            tensors.remove(index);
        }
        1 => {
            // Two tensors exchange their names, and so their roles.
            let name = tensors[index].name.clone();
            tensors[index].name = tensors[other].name.clone();
            tensors[other].name = name;
        }
        2 => {
            let mut copy = tensors[index].clone();
            copy.name = match bytes.below(3) {
                0 => copy.name.replacen(".0.", ".9.", 1),
                1 => copy.name.replacen(".weight", ".bias", 1),
                _ => "rope_freqs.weight".to_owned(),
            };
            if tensors.iter().all(|other| other.name != copy.name) {
                tensors.push(copy);
            }
        }
        3 => tensors[index].extents.reverse(),
        4 => {
            let tensor = &mut tensors[index];
            let axis = position(bytes, tensor.extents.len());
            if let Some(extent) = tensor.extents.get_mut(axis) {
                *extent = bytes.pick(&[0, 1, 2, 7, 64]);
            }
            resize(tensor);
        }
        _ => {
            let (kind, scalars, _) = bytes.pick(&KINDS);
            let tensor = &mut tensors[index];
            tensor.kind = kind;
            // A row must consist of whole blocks.
            if let Some(row) = tensor.extents.first_mut() {
                *row = row.next_multiple_of(scalars);
            }
            resize(tensor);
        }
    }
}

/// How far a file got.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Outcome {
    /// It was refused.
    Refused,
    /// A tokenizer opened and encoded texts.
    Encoded,
    /// A model loaded and computed logits.
    Computed,
}

/// Loads a model in F32, because Gemma 3 refuses F16, and runs it on a few tokens.
fn run_model(path: &Path, tensors: u64) -> transformers::Result<()> {
    let device = Default::default();
    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: DTypePolicy::Cast(TensorDType::F32),
            ..LoadOptions::default()
        },
        ..AutoLoadOptions::default()
    };
    let loaded = AutoCausalLm::<Flex>::load_local(path, &options, &device)?;
    let record = loaded.load_report().gguf.as_ref().expect("a GGUF origin");
    let used: u64 = record.storage.iter().map(|storage| storage.tensors).sum();
    assert_eq!(used, tensors, "every tensor is used");

    let vocabulary = loaded.model().config().vocabulary_size();
    let tokens: Vec<i32> = (0..vocabulary.min(3) as i32).collect();
    let length = tokens.len();
    // A context of fewer tokens may refuse the others, but never the first one.
    for length in [1, length] {
        let ids = TensorData::new(tokens[..length].to_vec(), [1, length]);
        let input = CausalLmInput {
            token_ids: Array::<Flex, 2, Int>::from_data(ids, &device),
            token_mask: None,
            position_ids: None,
        };
        let output = loaded.model().forward(input, &ForwardOptions::default());
        match output {
            Ok(output) => assert_eq!(output.logits.dims()[2], vocabulary),
            Err(error) => assert!(length > 1, "one token is refused: {error}"),
        }
    }
    Ok(())
}

/// Opens a tokenizer and encodes a few texts.
fn run_tokenizer(path: &Path, tokens: usize) -> transformers::Result<()> {
    /// Texts with letters, digits, whitespace, accents, symbols, and special tokens.
    const SAMPLES: [&str; 6] = [
        "",
        " Hello, the 1234 worlds!\n\n\tdef f(x):",
        "ca\u{300}fe\u{301} \u{4e2d}\u{6587} \u{1f680}",
        "<s><|im_end|></s><eos>",
        "\u{2581}\u{2581} \u{120}\u{10a}",
        "\0\u{7f}\u{a0}",
    ];
    let model = GgufModel::open(path, &ArtifactLimits::default())?;
    let tokenizer = LocalTokenizer::from_gguf(&model)?;
    for text in SAMPLES {
        for add_special_tokens in [false, true] {
            let options = EncodeOptions {
                add_special_tokens,
                ..EncodeOptions::default()
            };
            let Ok(encoding) = tokenizer.encode(text, &options) else {
                continue;
            };
            let ids = &encoding.token_ids()[0];
            assert!(ids.iter().all(|&id| (id as usize) < tokens), "{ids:?}");
            tokenizer
                .decode(ids, add_special_tokens)
                .expect("known tokens");
        }
    }
    Ok(())
}

/// Damages one file of the fixtures and imports it.
///
/// Byte layout: the file, the number of damages, and for each damage a byte
/// that chooses between an entry and a tensor and then its details.
pub fn exercise(input: &[u8]) {
    outcome(input);
}

/// [`exercise`], returning how far the file got.
fn outcome(input: &[u8]) -> Outcome {
    let mut bytes = Bytes::new(input);
    let index = bytes.below(ORIGINALS.len());
    let original = &ORIGINALS[index];
    let mut contents = original.contents.clone();
    let damages = bytes.below(4);
    for _ in 0..damages {
        if bytes.byte() < 160 {
            damage_entry(&mut bytes, &mut contents);
        } else {
            damage_tensor(&mut bytes, &mut contents.tensors);
        }
    }

    let folder = tempfile::tempdir().expect("create isolated artifact directory");
    let path = folder.path().join("model.gguf");
    fs::write(&path, contents.write(3).bytes).expect("write the file");
    let (result, success) = if index < MODELS.len() {
        let result = run_model(&path, contents.tensors.len() as u64);
        (result, Outcome::Computed)
    } else {
        let tokens = contents
            .entries
            .iter()
            .find_map(|(key, value)| match value {
                Stored::Many(_, tokens) if key == "tokenizer.ggml.tokens" => Some(tokens.len()),
                _ => None,
            });
        let result = run_tokenizer(&path, tokens.unwrap_or(0));
        (result, Outcome::Encoded)
    };
    match result {
        Ok(()) => success,
        Err(error) => {
            assert!(damages > 0, "{}: {error}", original.name);
            assert!(!error.to_string().is_empty());
            Outcome::Refused
        }
    }
}

#[cfg(test)]
#[path = "gguf_imports_tests.rs"]
mod tests;
