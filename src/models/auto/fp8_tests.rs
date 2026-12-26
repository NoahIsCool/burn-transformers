//! FP8 checkpoints of every family that loads automatically.
//!
//! See [`fp8_conformance`](crate::models::shared::fp8_conformance) for what is compared. The
//! matches over the registries below have no wildcard, so a new family does not compile
//! without a case.
//!
//! One more test, which needs local files, plans published checkpoints by their headers.

use std::{collections::BTreeSet, env, fs, io::Write};

use burn::{
    backend::Flex,
    tensor::{Int, Tensor},
};
use serde_json::json;

use super::*;
use crate::{
    CausalLmInput, ForwardOptions, LogitsSelection, Seq2SeqInput,
    checkpoint::{LoadReport, TensorDType},
    models::{
        AutoCausalConfigRef,
        auto::tests::tiny_auto_causal_models,
        config::ModelConfig,
        deepseek_v2::{DeepseekV2CheckpointOptions, DeepseekV2ForCausalLm},
        gemma::GemmaCheckpointOptions,
        gpt_oss::GptOssCheckpointOptions,
        llama::{LlamaCheckpointOptions, LlamaForCausalLm},
        muse_glimmer::{MuseGlimmerCheckpointOptions, MuseGlimmerCheckpointSource},
        nemotron_h::NemotronHCheckpointOptions,
        qwen3_5::{Qwen3_5CheckpointOptions, Qwen3_5CheckpointSource, Qwen3_5ForCausalLm},
        qwen3_moe::{Qwen3MoeCheckpointOptions, Qwen3MoeForCausalLm},
        shared::{fp8_conformance::assert_loads_fp8, tiny_checkpoints::stored_tensors},
    },
};

/// Deterministic CPU backend.
type TestBackend = Flex<f32, i32>;

/// The configuration of a model, and the names and shapes that its checkpoint stores.
type Case = (serde_json::Value, Vec<(String, Vec<usize>)>);

/// Reads a [`Case`] from a family's configuration and its checkpoint contract.
macro_rules! case {
    ($config:expr, $contract:expr) => {{
        let contract = $contract.unwrap();
        (
            serde_json::to_value($config).unwrap(),
            stored_tensors(contract.expected_tensors(), contract.mappings()),
        )
    }};
}

/// Returns the case of a causal configuration.
fn causal_case(config: AutoCausalConfigRef<'_>) -> Case {
    use AutoCausalConfigRef as Config;
    match config {
        Config::DeepseekV2(config) => case!(
            config,
            config.checkpoint_contract(DeepseekV2CheckpointOptions::default())
        ),
        Config::MuseGlimmer(config) => case!(
            config,
            config.checkpoint_contract(MuseGlimmerCheckpointOptions {
                source: MuseGlimmerCheckpointSource::TextOnly,
            })
        ),
        Config::NemotronH(config) => case!(
            config,
            config.checkpoint_contract(NemotronHCheckpointOptions::default())
        ),
        Config::Qwen3_5(config) => case!(
            config,
            config.checkpoint_contract(Qwen3_5CheckpointOptions {
                source: Qwen3_5CheckpointSource::TextOnly,
                include_mtp: false,
            })
        ),
        Config::Qwen3Moe(config) => case!(
            config,
            config.checkpoint_contract(Qwen3MoeCheckpointOptions::default())
        ),
        Config::GptOss(config) => case!(
            config,
            config.checkpoint_contract(GptOssCheckpointOptions::default())
        ),
        Config::Llama(config) => case!(
            config,
            config.checkpoint_contract(LlamaCheckpointOptions::default())
        ),
        Config::Gemma(config) => case!(
            config,
            config.checkpoint_contract(GemmaCheckpointOptions::default())
        ),
    }
}

/// Options of the automatic loader that use `options` for the weights.
fn automatic(options: &LoadOptions) -> AutoLoadOptions {
    AutoLoadOptions {
        checkpoint: options.clone(),
        load_tokenizer: false,
        ..AutoLoadOptions::default()
    }
}

/// One row of token IDs.
fn row(ids: [i32; 6]) -> CausalLmInput<TestBackend> {
    CausalLmInput {
        token_ids: Tensor::<TestBackend, 2, Int>::from_ints([ids], &Default::default()),
        token_mask: None,
        position_ids: None,
    }
}

/// Options for the logits of every token.
fn all_logits() -> ForwardOptions {
    ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    }
}

/// Requires equal and finite logits from the model that was read from FP8 and its twin.
fn assert_same_logits(name: &str, [logits, expected]: [Tensor<TestBackend, 3>; 2]) {
    let logits = logits.into_data();
    assert_eq!(logits, expected.into_data(), "{name}");
    let values = logits.as_slice::<f32>().unwrap();
    assert!(values.iter().all(|value| value.is_finite()), "{name}");
}

/// Every causal family loads FP8 matrices through the public automatic loader.
#[test]
fn every_causal_family_loads_fp8_matrices() {
    let device = Default::default();
    let mut loaded = BTreeSet::new();
    for (name, tiny) in tiny_auto_causal_models(&device) {
        loaded.insert(tiny.family().model_type());
        let (config, tensors) = causal_case(tiny.config());
        let models = assert_loads_fp8(&config, &tensors, |root, options| {
            let loaded =
                AutoCausalLm::<TestBackend>::load_local(root, &automatic(options), &device)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            let report: LoadReport = loaded.load_report().clone();
            (loaded.into_model(), report)
        });
        let logits = models.map(|model| {
            let input = row([1, 5, 9, 2, 30, 7]);
            model.forward(input, &all_logits()).unwrap().logits
        });
        assert_same_logits(name, logits);
    }
    let registered = AutoCausalConfig::ALL
        .iter()
        .map(|family| family.model_type());
    assert_eq!(loaded, registered.collect(), "every registered family");
}

/// The language model of a multimodal checkpoint is loaded with the settings in its own part of
/// the configuration.
#[test]
fn language_models_of_multimodal_checkpoints_load_fp8_matrices() {
    let device = Default::default();
    let models = tiny_auto_causal_models(&device);
    let config = models.iter().find_map(|(_, tiny)| match tiny.config() {
        AutoCausalConfigRef::Qwen3_5(config) => Some(config),
        _ => None,
    });
    let config = config.unwrap();
    let options = Qwen3_5CheckpointOptions {
        source: Qwen3_5CheckpointSource::Multimodal,
        include_mtp: false,
    };
    let (text, tensors) = case!(config, config.checkpoint_contract(options));
    assert!(
        tensors
            .iter()
            .any(|(name, _)| name.starts_with("model.language_model."))
    );
    let config = json!({"model_type": "qwen3_5", "text_config": text});
    assert_loads_fp8(&config, &tensors, |root, options| {
        let loaded =
            AutoCausalLm::<TestBackend>::load_local(root, &automatic(options), &device).unwrap();
        let report = loaded.load_report().clone();
        (loaded.into_model(), report)
    });
}

/// The encoder-decoder family, whose matrices are transposed, loads them as well.
#[test]
fn the_seq2seq_family_loads_fp8_matrices() {
    let device = Default::default();
    let config = super::tests::tiny_automatic_t5_config();
    let (config, tensors) = case!(&config, config.checkpoint_contract());
    let models = assert_loads_fp8(&config, &tensors, |root, options| {
        let loaded =
            AutoSeq2SeqLm::<TestBackend>::load_local(root, &automatic(options), &device).unwrap();
        let report = loaded.load_report().clone();
        (loaded.into_model(), report)
    });
    let logits = models.map(|model| {
        let input = Seq2SeqInput {
            encoder: row([3, 7, 1, 12, 9, 4]),
            decoder: row([0, 5, 2, 11, 8, 6]),
        };
        model.forward(input, &all_logits()).unwrap().decoder.logits
    });
    assert_same_logits("T5", logits);
}

/// Plans the checkpoint in `root` as the automatic loader does, without building the model.
fn plan<F: CausalFamily<TestBackend>>(root: &Path, json: &str) -> Result<PlannedCheckpoint> {
    let config = F::Config::from_json_str(json)?;
    F::plan_checkpoint(&config, root, &automatic(&LoadOptions::default()))
}

/// Copies a folder of published metadata, and gives every shard its published size.
///
/// A file `<shard>.header` becomes the beginning of `<shard>`. The weights are a hole behind
/// it, which takes no space on the disk.
fn with_empty_shards(published: &Path) -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    for file in fs::read_dir(published).unwrap() {
        let path = file.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap();
        let Some(shard) = name.strip_suffix(".header") else {
            fs::copy(&path, root.path().join(name)).unwrap();
            continue;
        };
        let header = fs::read(&path).unwrap();
        let tensors: BTreeMap<String, Value> = serde_json::from_slice(&header[8..]).unwrap();
        let ends = tensors
            .values()
            .filter_map(|tensor| tensor["data_offsets"][1].as_u64());
        let mut file = fs::File::create(root.path().join(shard)).unwrap();
        file.write_all(&header).unwrap();
        file.set_len(header.len() as u64 + ends.max().unwrap())
            .unwrap();
    }
    root
}

/// Published FP8 checkpoints are planned completely, judged by their headers.
///
/// `TRANSFORMERS_FP8_HEADERS_DIR` names a folder with one folder for each checkpoint. That has
/// the published `config.json`, the index unless the weights are one file, and for every shard
/// a file `<shard>.header` with the first `8 + n` bytes of the shard, where the first eight
/// give `n`. So a plan covers every name, shape, and dtype, the block size, and the total size
/// of the real checkpoint. No weight is read, and none is needed.
#[test]
#[ignore = "requires the headers of published checkpoints in TRANSFORMERS_FP8_HEADERS_DIR"]
fn published_checkpoints_are_planned() {
    let published = env::var_os("TRANSFORMERS_FP8_HEADERS_DIR")
        .expect("TRANSFORMERS_FP8_HEADERS_DIR must name the folder with the headers");
    let mut folders: Vec<_> = fs::read_dir(published)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    folders.sort();
    assert!(!folders.is_empty());
    let mut refused = Vec::new();
    for folder in folders {
        let name = folder.file_name().unwrap().to_string_lossy();
        let root = with_empty_shards(&folder);
        let json = fs::read_to_string(root.path().join("config.json")).unwrap();
        let planned = match detect_model_type(&json).unwrap().as_str() {
            "deepseek_v3" => plan::<DeepseekV2ForCausalLm<TestBackend>>(root.path(), &json),
            "qwen3" => plan::<LlamaForCausalLm<TestBackend>>(root.path(), &json),
            "qwen3_moe" => plan::<Qwen3MoeForCausalLm<TestBackend>>(root.path(), &json),
            "qwen3_5_text" => plan::<Qwen3_5ForCausalLm<TestBackend>>(root.path(), &json),
            other => panic!("{name}: add the family that loads `{other}`"),
        };
        match planned {
            Ok(PlannedCheckpoint { manifest, plan }) => {
                let record = plan.report.fp8.expect("the checkpoint stores FP8 matrices");
                let is_fp8 = |name: &&String| manifest.tensors[*name].dtype == TensorDType::F8_E4M3;
                let stored = manifest.tensors.keys().filter(is_fp8).count();
                let ignored = plan
                    .report
                    .allowlisted_ignored
                    .iter()
                    .filter(is_fp8)
                    .count();
                assert_eq!(record.matrices as usize + ignored, stored, "{name}");
                eprintln!(
                    "{name}: {} parameters from {} tensors; {} matrices with {} weights in \
                     blocks of {:?}; {ignored} matrices ignored; {} dtypes converted; {} bytes \
                     of parameters, at most {} bytes staged",
                    plan.parameter_count(),
                    manifest.tensors.len(),
                    record.matrices,
                    record.elements,
                    record.block_size,
                    plan.report.dtype_converted.len(),
                    plan.memory.target_parameter_bytes,
                    plan.required_host_staging_bytes().unwrap(),
                );
            }
            Err(error) => {
                eprintln!("{name}: {error}");
                refused.push(name.into_owned());
            }
        }
    }
    assert!(refused.is_empty(), "not planned: {refused:?}");
}
