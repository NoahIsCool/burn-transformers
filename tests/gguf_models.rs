//! Import of GGUF files that llama.cpp's own converter wrote.
//!
//! Each fixture in `tests/fixtures/gguf_models` holds a tiny random model of
//! one architecture: its original `config.json`, the GGUF files that the
//! official converter made from it, and the SHA-256 of every original tensor
//! (`scripts/generate_gguf_model_goldens.py`). An import must undo everything
//! that the converter did:
//!
//! 1. It lists exactly the original tensors, with their shapes and values. The
//!    weights are multiples of 1/32, which F16 holds exactly. Only the
//!    logarithms that the converter exponentiates come back rounded.
//! 2. The imported model computes the same logits as the original checkpoint
//!    under its original configuration. The settings that a file holds have
//!    unusual values in the fixtures, so that a mistake in reading them shows.
//! 3. Where Transformers 5.2 implements the architecture, the logits also equal
//!    those that it computed.
//! 4. The converter drops some settings without a word. An import cannot
//!    restore them, but it names every one of them together with the value that
//!    it assumes.
//! 5. A low-rank adapter names the original modules, so the imported model takes
//!    it like the original one, with the same logits.

#![cfg(feature = "flex")]

use std::{collections::BTreeMap, fs, iter, path::Path};

use burn::{
    backend::Flex,
    tensor::{DType, Int, Tensor, TensorData},
};
use low_rank::wave_adapter;
use safetensors::{Dtype, tensor::TensorView};
use serde_json::Value;
use sha2::{Digest, Sha256};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, Error, ForwardOptions, LoadedModel,
    LogitsSelection,
    adapter::AdapterTargets,
    checkpoint::{
        ArtifactLimits, ArtifactSelection, ArtifactSource, CheckpointManifest, DTypePolicy,
        LoadOptions, LocalShardSource, PlannedSource, TensorDType, TensorSource,
        gguf::{GgufHeader, GgufTensorType},
    },
    models::AutoCausalConfigRef,
};

#[path = "support/base64.rs"]
mod base64;
#[path = "support/low_rank.rs"]
mod low_rank;

/// Deterministic F32 CPU backend.
type Cpu = Flex<f32, i32>;

/// Every fixture and the architecture that its file names.
const CASES: [(&str, &str); 18] = [
    ("llama3", "llama"),
    ("llama-fused", "llama"),
    ("mistral-split", "llama"),
    ("qwen2", "qwen2"),
    ("qwen3", "qwen3"),
    ("qwen3-moe", "qwen3moe"),
    ("smollm3", "smollm3"),
    ("olmo2", "olmo2"),
    ("gemma2", "gemma2"),
    ("gemma3", "gemma3"),
    ("gpt-oss", "gpt-oss"),
    ("qwen35", "qwen35"),
    ("deepseek-v2", "deepseek2"),
    ("deepseek-v3", "deepseek2"),
    ("deepseek-dense", "deepseek2"),
    ("nemotron-h", "nemotron_h"),
    ("nemotron-h-moe", "nemotron_h_moe"),
    ("muse-glimmer", "muse-glimmer"),
];

/// Largest difference from the logits that Transformers computed.
///
/// Both sides run F32 with sums in different orders. The bound is that of the
/// other tiny models (`tests/support/tiny_goldens.rs`).
const REFERENCE_TOLERANCE: f32 = 1e-5;

/// Largest difference of a logarithm that was stored as an F32 exponential.
///
/// Rounding the exponential changes it by at most half a unit in the last
/// place, a relative `2^-24`, and thus its logarithm by `2^-24`. Rounding the
/// result adds half a unit in the last place of a number below four.
const LOGARITHM_TOLERANCE: f32 = f32::EPSILON;

/// Settings that an import states in another form with the same meaning: the
/// case, the setting, the imported value, and the original one.
///
/// Files name Mistral models `llama`, round numbers to F32, and leave out what
/// has no effect: a list of equal layer types, the interval beside a list of
/// the layers with RoPE, a second statement of the rotated share, an epsilon
/// that the family does not read, and the width of feed-forward layers in a
/// model without any. The import writes out the rotary bases of Muse Glimmer,
/// which the original derives.
const EQUIVALENT: [(&str, &str, &str, &str); 13] = [
    ("mistral-split", "model_type", r#""llama""#, r#""mistral""#),
    ("mistral-split", "attention_bias", "false", "null"),
    ("mistral-split", "mlp_bias", "false", "null"),
    ("qwen2", "layer_types", "null", TWO_FULL_LAYERS),
    ("qwen3", "layer_types", "null", TWO_FULL_LAYERS),
    ("smollm3", "layer_types", "null", THREE_FULL_LAYERS),
    ("smollm3", "no_rope_layer_interval", "4", "2"),
    ("qwen35", "partial_rotary_factor", "null", "0.5"),
    ("nemotron-h", "rms_norm_eps", "null", "0.003"),
    ("nemotron-h-moe", "rms_norm_eps", "null", "0.003"),
    ("nemotron-h-moe", "intermediate_size", "21504", "24"),
    (
        "muse-glimmer",
        "layer_rope_theta",
        "[5000.0,5000.0,5000.0,0.0]",
        "[]",
    ),
    (
        "muse-glimmer",
        "output_multiplier",
        "0.19611613",
        "0.19611613513818404",
    ),
];

/// The types of two layers without a sliding window.
const TWO_FULL_LAYERS: &str = r#"["full_attention","full_attention"]"#;

/// The types of three layers without a sliding window.
const THREE_FULL_LAYERS: &str = r#"["full_attention","full_attention","full_attention"]"#;

/// One fixture.
struct Golden {
    /// Original configuration.
    config: Value,
    /// Settings that the converter dropped, each with a change of the
    /// configuration from which it makes the same files.
    unstored: BTreeMap<String, Value>,
    /// Names and contents of the GGUF files.
    files: Vec<(String, Vec<u8>)>,
    /// Original tensors by name.
    tensors: BTreeMap<String, Original>,
    /// Input of the reference.
    token_ids: Vec<i32>,
    /// Logits after every token, if Transformers has the architecture.
    logits: Option<Vec<f32>>,
}

/// What a fixture says about one original tensor.
struct Original {
    /// Row-major shape.
    shape: Vec<u64>,
    /// How its values are given.
    content: Content,
}

/// The values of an original tensor.
enum Content {
    /// The import recovers them exactly.
    Exact(
        /// SHA-256 of the little-endian F32 values.
        String,
    ),
    /// The import recovers them up to rounding.
    Rounded(
        /// The values themselves.
        Vec<f32>,
    ),
}

/// Reads an array of F32 values.
fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|number| number.as_f64().expect("number") as f32)
        .collect()
}

impl Golden {
    /// Reads a fixture.
    fn read(case: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gguf_models")
            .join(format!("{case}.json"));
        let document: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        let object = |key: &str| document[key].as_object().unwrap().clone();
        Self {
            config: document["config"].clone(),
            unstored: object("unstored").into_iter().collect(),
            files: object("files")
                .into_iter()
                .map(|(name, content)| (name, base64::decode(content.as_str().unwrap())))
                .collect(),
            tensors: object("tensors")
                .into_iter()
                .map(|(name, tensor)| {
                    let shape = tensor["shape"].as_array().unwrap();
                    let content = match tensor["sha256"].as_str() {
                        Some(digest) => Content::Exact(digest.to_owned()),
                        None => Content::Rounded(floats(&tensor["values"])),
                    };
                    let shape = shape.iter().map(|extent| extent.as_u64().unwrap());
                    let shape = shape.collect();
                    (name, Original { shape, content })
                })
                .collect(),
            token_ids: document["token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|token| token.as_i64().unwrap() as i32)
                .collect(),
            logits: (!document["logits"].is_null()).then(|| floats(&document["logits"])),
        }
    }

    /// Replaces the files by what llama.cpp's own tools would write.
    fn padded(mut self) -> Self {
        for (_, content) in &mut self.files {
            *content = with_padded_shapes(content);
        }
        self
    }

    /// Writes the GGUF files and returns the name of the first.
    fn write_gguf(&self, folder: &Path) -> &str {
        for (name, content) in &self.files {
            fs::write(folder.join(name), content).unwrap();
        }
        &self.files[0].0
    }
}

/// Pads every stored shape to four dimensions.
///
/// The converter states the dimensions that a tensor has. `llama-quantize` and
/// `llama-gguf-split`, through which most published files went, write four.
fn with_padded_shapes(file: &[u8]) -> Vec<u8> {
    let limits = ArtifactLimits::default();
    let header = GgufHeader::read(file, file.len() as u64, &limits).expect("a GGUF file");
    let alignment = header.alignment() as usize;
    let end = header.header_bytes() as usize;
    let data = end.next_multiple_of(alignment);
    // Every description holds a name, the rank, the dimensions, the type, and
    // the offset. The descriptions are the last part of the header.
    let described = header
        .tensors()
        .iter()
        .map(|tensor| 8 + tensor.name.len() + 4 + 8 * tensor.shape.len() + 4 + 8);
    let mut padded = file[..end - described.sum::<usize>()].to_vec();
    for tensor in header.tensors() {
        padded.extend((tensor.name.len() as u64).to_le_bytes());
        padded.extend(tensor.name.as_bytes());
        padded.extend(4_u32.to_le_bytes());
        let extents = tensor.shape.iter().rev().copied();
        for extent in extents.chain(iter::repeat(1)).take(4) {
            padded.extend(extent.to_le_bytes());
        }
        padded.extend(tensor.tensor_type.id().to_le_bytes());
        padded.extend((tensor.file_offset - data as u64).to_le_bytes());
    }
    padded.resize(padded.len().next_multiple_of(alignment), 0);
    padded.extend(&file[data..]);
    padded
}

/// Lists the original tensors that an import finds.
fn discover(folder: &Path, name: &str) -> CheckpointManifest {
    let options = LoadOptions {
        artifact: ArtifactSelection::Gguf(name.to_owned()),
        ..LoadOptions::default()
    };
    CheckpointManifest::discover(folder, &options).expect("import")
}

/// Reads all tensors of a checkpoint as F32.
fn read_all(manifest: &CheckpointManifest) -> BTreeMap<String, (Vec<u64>, Vec<f32>)> {
    let mut source = LocalShardSource::new(manifest);
    manifest
        .tensors
        .values()
        .map(|tensor| {
            let payload = source.read_tensor(&PlannedSource::from(tensor)).unwrap();
            let kind = match tensor.dtype {
                TensorDType::F32 => GgufTensorType::F32,
                TensorDType::F16 => GgufTensorType::F16,
                other => panic!("{}: unexpected dtype {other:?}", tensor.name),
            };
            let values = kind.decode(payload.bytes()).unwrap();
            (tensor.name.clone(), (tensor.shape.clone(), values))
        })
        .collect()
}

/// Returns the little-endian bytes of values.
fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Name of an original tensor in the text-only form that an import uses.
///
/// Released Muse Glimmer checkpoints keep the text decoder in a namespace of a
/// larger model.
fn text_only(name: &str) -> String {
    name.replacen("model.language_model.", "model.", 1)
}

/// The import finds exactly the original tensors.
///
/// It does not matter whether the converter or llama.cpp's C++ code wrote the
/// file.
#[test]
fn imports_recover_every_original_tensor() {
    let written = CASES.into_iter().flat_map(|(case, architecture)| {
        let golden = Golden::read(case);
        [(golden, false), (Golden::read(case).padded(), true)]
            .map(|(golden, padded)| (case, architecture, golden, padded))
    });
    for (case, architecture, golden, padded) in written {
        let case = &format!("{case}, padded: {padded}");
        let folder = tempfile::tempdir().unwrap();
        let manifest = discover(folder.path(), golden.write_gguf(folder.path()));
        let ArtifactSource::Gguf { import, .. } = &manifest.source else {
            panic!("{case}: not a GGUF source");
        };
        assert_eq!(import.record().architecture, architecture, "{case}");
        assert_eq!(import.record().files.len(), golden.files.len(), "{case}");
        let recovered = read_all(&manifest);
        let names: Vec<_> = recovered.keys().cloned().collect();
        let mut expected: Vec<_> = golden.tensors.keys().map(|name| text_only(name)).collect();
        expected.sort();
        assert_eq!(names, expected, "{case}");
        for (name, original) in &golden.tensors {
            let (shape, values) = &recovered[&text_only(name)];
            assert_eq!(shape, &original.shape, "{case}: {name}");
            match &original.content {
                Content::Exact(digest) => {
                    let found = format!("{:x}", Sha256::digest(bytes(values)));
                    assert_eq!(&found, digest, "{case}: {name}");
                }
                Content::Rounded(expected) => {
                    assert_eq!(values.len(), expected.len(), "{case}: {name}");
                    for (found, expected) in values.iter().zip(expected) {
                        let error = (found - expected).abs();
                        assert!(error <= LOGARITHM_TOLERANCE, "{case}: {name}: {error}");
                    }
                }
            }
        }
    }
}

/// Loads a model in F32 without a tokenizer.
fn load(path: &Path) -> LoadedModel<AutoCausalLm<Cpu>> {
    try_load(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// Loads a model as [`load`] does, or explains why this crate refuses it.
fn try_load(path: &Path) -> Result<LoadedModel<AutoCausalLm<Cpu>>, Error> {
    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: DTypePolicy::Cast(TensorDType::F32),
            ..LoadOptions::default()
        },
        load_tokenizer: false,
        ..AutoLoadOptions::default()
    };
    AutoCausalLm::load_local(path, &options, &Default::default())
}

/// Computes the logits after every token.
fn logits(model: &LoadedModel<AutoCausalLm<Cpu>>, token_ids: &[i32]) -> Vec<f32> {
    let input = CausalLmInput {
        token_ids: Tensor::<Cpu, 2, Int>::from_data(
            TensorData::new(token_ids.to_vec(), [1, token_ids.len()]),
            &Default::default(),
        ),
        token_mask: None,
        position_ids: None,
    };
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    };
    let output = model
        .model()
        .forward(input, &options)
        .expect("forward pass");
    output.logits.into_data().to_vec().unwrap()
}

/// Returns the largest absolute difference, or infinity if a value is NaN.
fn largest_difference(first: &[f32], second: &[f32]) -> f32 {
    assert_eq!(first.len(), second.len());
    first
        .iter()
        .zip(second)
        .map(|(first, second)| (first - second).abs())
        // `f32::max` would skip a NaN.
        .map(|difference| {
            if difference.is_nan() {
                f32::INFINITY
            } else {
                difference
            }
        })
        .fold(0.0, f32::max)
}

/// Writes the original checkpoint from its configuration and the recovered
/// tensors, which equal the original ones.
fn write_original(golden: &Golden, manifest: &CheckpointManifest, folder: &Path) {
    let recovered = read_all(manifest);
    let payloads: Vec<_> = golden
        .tensors
        .iter()
        .map(|(name, original)| {
            let content = match &original.content {
                Content::Exact(_) => bytes(&recovered[&text_only(name)].1),
                Content::Rounded(values) => bytes(values),
            };
            let shape: Vec<_> = original
                .shape
                .iter()
                .map(|&extent| extent as usize)
                .collect();
            (name, shape, content)
        })
        .collect();
    let views = payloads.iter().map(|(name, shape, content)| {
        let view = TensorView::new(Dtype::F32, shape.clone(), content).unwrap();
        (name.as_str(), view)
    });
    let file = safetensors::serialize(views, None).unwrap();
    fs::write(folder.join("model.safetensors"), file).unwrap();
    fs::write(folder.join("config.json"), golden.config.to_string()).unwrap();
}

/// Returns the settings of a model as JSON.
fn settings(model: &LoadedModel<AutoCausalLm<Cpu>>) -> Value {
    let settings = match model.model().config() {
        AutoCausalConfigRef::Llama(config) => serde_json::to_value(config),
        AutoCausalConfigRef::Gemma(config) => serde_json::to_value(config),
        AutoCausalConfigRef::GptOss(config) => serde_json::to_value(config),
        AutoCausalConfigRef::Qwen3Moe(config) => serde_json::to_value(config),
        AutoCausalConfigRef::Qwen3_5(config) => serde_json::to_value(config),
        AutoCausalConfigRef::DeepseekV2(config) => serde_json::to_value(config),
        AutoCausalConfigRef::NemotronH(config) => serde_json::to_value(config),
        AutoCausalConfigRef::MuseGlimmer(config) => serde_json::to_value(config),
        other => panic!("unexpected family {other:?}"),
    };
    settings.unwrap()
}

/// Compares an imported model with its original and returns every deviation.
fn deviations(case: &str, golden: Golden) -> Vec<String> {
    let folder = tempfile::tempdir().unwrap();
    let file = golden.write_gguf(folder.path()).to_owned();
    let manifest = discover(folder.path(), &file);
    let original = tempfile::tempdir().unwrap();
    write_original(&golden, &manifest, original.path());

    let mut imported = load(&folder.path().join(&file));
    let mut original = load(original.path());
    let mut deviations = Vec::new();
    let base = logits(&imported, &golden.token_ids);
    let rounded = |tensor: &Original| matches!(tensor.content, Content::Rounded(_));
    let bound = if golden.tensors.values().any(rounded) {
        REFERENCE_TOLERANCE
    } else {
        0.0
    };
    let difference = largest_difference(&base, &logits(&original, &golden.token_ids));
    if difference > bound {
        deviations.push(format!("{case}: {difference:e} from the original"));
    }
    if let Some(reference) = &golden.logits {
        let difference = largest_difference(&base, reference);
        if difference > REFERENCE_TOLERANCE {
            deviations.push(format!("{case}: {difference:e} from Transformers"));
        }
    }
    let (found, expected) = (settings(&imported), settings(&original));
    for (setting, original) in expected.as_object().unwrap() {
        let pair = (found[setting].to_string(), original.to_string());
        let equivalent = EQUIVALENT
            .iter()
            .any(|entry| *entry == (case, setting.as_str(), &*pair.0, &*pair.1));
        if pair.0 != pair.1 && !equivalent {
            let (found, original) = pair;
            deviations.push(format!("{case}: {setting}: {found} instead of {original}"));
        }
    }

    let layout = original.adapter_layout().unwrap();
    let adapter = wave_adapter("style", &layout, 2, 0.25, 0.3, &Default::default());
    for model in [&mut imported, &mut original] {
        model.attach(&adapter).unwrap();
    }
    let adapted = logits(&imported, &golden.token_ids);
    let change = largest_difference(&adapted, &base);
    assert!(change > 1e-2, "{case}: the adapter changes {change:e}");
    let difference = largest_difference(&adapted, &logits(&original, &golden.token_ids));
    if difference > bound {
        deviations.push(format!("{case} with an adapter: {difference:e}"));
    }
    deviations
}

/// An imported model computes what the original checkpoint computes, also with an adapter.
#[test]
fn imported_models_reproduce_the_original_logits() {
    let deviations: Vec<_> = CASES
        .iter()
        .flat_map(|(case, _)| deviations(case, Golden::read(case)))
        .collect();
    assert!(deviations.is_empty(), "{deviations:#?}");
}

/// The bias that selects the experts of DeepSeek-V3 stays exact beside F16 weights.
///
/// The converter stores vectors in F32 and matrices in F16. An import gives
/// the weights the type of the matrices, which rounded this bias, too.
#[test]
fn the_correction_bias_of_an_import_is_not_rounded() {
    let mut golden = Golden::read("deepseek-v3");
    let (_, content) = &mut golden.files[0];
    let limits = ArtifactLimits::default();
    let header = GgufHeader::read(&content[..], content.len() as u64, &limits).unwrap();
    let mut biases = Vec::new();
    for tensor in header.tensors() {
        if !tensor.name.ends_with(".exp_probs_b.bias") {
            continue;
        }
        assert_eq!(tensor.tensor_type, GgufTensorType::F32);
        // F16 holds none of the thirds.
        let values: Vec<_> = (0..tensor.shape[0])
            .map(|expert| (3 * expert + 1) as f32 / 48.0)
            .collect();
        let start = tensor.file_offset as usize;
        content[start..start + 4 * values.len()].copy_from_slice(&bytes(&values));
        biases.push(values);
    }
    assert!(!biases.is_empty());

    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join(golden.write_gguf(folder.path()));
    let options = AutoLoadOptions {
        load_tokenizer: false,
        ..AutoLoadOptions::default()
    };
    let imported = AutoCausalLm::<Cpu>::load_local(path, &options, &Default::default()).unwrap();
    let AutoCausalLm::DeepseekV2(model) = imported.model() else {
        panic!("another family");
    };
    let mixtures = model.model.layers.iter();
    let mixtures = mixtures.filter_map(|layer| layer.sparse_mlp.as_ref());
    let found: Vec<_> = mixtures
        .map(|mixture| {
            assert_eq!(mixture.routed.router.weight.dtype(), DType::F16);
            let bias = mixture.routed.correction_bias.as_ref().unwrap();
            bias.val().into_data().to_vec::<f32>().unwrap()
        })
        .collect();
    assert_eq!(found, biases);
}

/// Applies a change to the settings of the text model, descending into objects.
fn changed(config: &Value, change: &Value) -> Value {
    /// Replaces settings and those inside of objects.
    fn merge(settings: &mut Value, change: &Value) {
        for (name, value) in change.as_object().expect("an object") {
            let setting = &mut settings[name];
            if setting.is_object() && value.is_object() {
                merge(setting, value);
            } else {
                *setting = value.clone();
            }
        }
    }

    let mut config = config.clone();
    if config["text_config"].is_object() {
        merge(&mut config["text_config"], change);
    } else {
        merge(&mut config, change);
    }
    config
}

/// An import names exactly the settings that the converter dropped.
///
/// The converter makes the same files from every changed configuration, so
/// nothing but the record of the import can tell a user about the difference.
/// The change matters: this crate refuses the changed original or computes
/// other logits. Only dynamic NTK scaling has no effect, because it starts
/// beyond the context for which a model was trained, and this crate goes no
/// further than that.
#[test]
fn imports_name_the_settings_that_files_lack() {
    for (case, _) in CASES {
        let golden = Golden::read(case);
        let folder = tempfile::tempdir().unwrap();
        let manifest = discover(folder.path(), golden.write_gguf(folder.path()));
        let ArtifactSource::Gguf { import, .. } = &manifest.source else {
            panic!("{case}: not a GGUF source");
        };
        let assumed: Vec<_> = import.record().assumed.keys().collect();
        let dropped: Vec<_> = golden.unstored.keys().collect();
        assert_eq!(assumed, dropped, "{case}");

        let original = tempfile::tempdir().unwrap();
        write_original(&golden, &manifest, original.path());
        let expected = logits(&load(original.path()), &golden.token_ids);
        for (setting, change) in &golden.unstored {
            let config = changed(&golden.config, change).to_string();
            fs::write(original.path().join("config.json"), config).unwrap();
            let model = match try_load(original.path()) {
                Ok(model) => model,
                Err(Error::Configuration { .. }) => continue,
                Err(error) => panic!("{case}: {setting}: {error}"),
            };
            let difference = largest_difference(&expected, &logits(&model, &golden.token_ids));
            let dynamic = change["rope_parameters"]["rope_type"] == "dynamic";
            assert_eq!(
                difference == 0.0,
                dynamic,
                "{case}: {setting}: {difference}"
            );
        }
    }
}
