//! FP8 checkpoints of every family that loads automatically.
//!
//! See [`fp8_conformance`](crate::models::shared::fp8_conformance) for what is compared. The
//! matches over the registries below have no wildcard, so a new family does not compile
//! without a case.

use std::collections::BTreeSet;

use burn::{
    backend::Flex,
    tensor::{Int, Tensor},
};

use super::*;
use crate::{
    CausalLmInput, ForwardOptions, LogitsSelection, Seq2SeqInput,
    checkpoint::LoadReport,
    models::{
        AutoCausalConfigRef,
        auto::tests::tiny_auto_causal_models,
        deepseek_v2::DeepseekV2CheckpointOptions,
        gemma::GemmaCheckpointOptions,
        gpt_oss::GptOssCheckpointOptions,
        llama::LlamaCheckpointOptions,
        muse_glimmer::{MuseGlimmerCheckpointOptions, MuseGlimmerCheckpointSource},
        nemotron_h::NemotronHCheckpointOptions,
        qwen3_5::{Qwen3_5CheckpointOptions, Qwen3_5CheckpointSource},
        qwen3_moe::Qwen3MoeCheckpointOptions,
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
