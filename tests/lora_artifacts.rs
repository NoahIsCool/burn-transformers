//! A trained adapter on a real checkpoint against what PEFT 0.18.1 computes with it.
//!
//! `scripts/generate_lora_reference.py` makes the reference bundle: it trains an adapter
//! for a few steps, saves it with PEFT, and records every prompt position's logits and a
//! cached greedy continuation of the first prompt, with the adapter attached and merged
//! (F32, CPU, eager attention). The tests are ignored by default and need two folders:
//!
//! ```text
//! TRANSFORMERS_LORA_DIR=/path/to/checkpoint \
//! TRANSFORMERS_LORA_REFERENCE_DIR=/path/to/bundle \
//! cargo test --release --test lora_artifacts -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Both sides compute in F32. The bundle records the SHA-256 of `config.json` and of the
//! weights, which are checked before anything is computed.
//!
//! # Tolerance
//!
//! Logits may differ by `1e-3`, the tolerance of the same comparison without adapters
//! (`tests/llama_family_artifacts.rs`, "Tolerance"). `TRANSFORMERS_LORA_TOLERANCE` sets
//! another one for other checkpoints or backends. The reference's greedy tokens are fed
//! back, and a step counts if its top-2 margin exceeds twice the tolerance.

#![cfg(feature = "flex")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;

use std::path::{Path, PathBuf};

use backend_numerics::{
    Gap, MatmulPrecision, check_teacher_forced_greedy, checkpoint_tolerance, host,
};
use burn::{
    backend::Flex,
    tensor::{Int, Tensor, TensorData, backend::Backend},
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalGenerationRequest, CausalLmInput, DecodeInput,
    ForwardOptions, GenerationConfig, LogitsSelection,
    adapter::{AdapterTargets, BaseWeights, PeftAdapter},
    cache::CacheConfig,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    generate_causal,
};

/// Name under which the adapter is attached.
const ADAPTER: &str = "trained";

/// The adapter must change some logit of every prompt by at least this many tolerances.
///
/// Otherwise the comparison would also pass without the adapter.
const LEAST_CHANGE: f64 = 100.0;

/// Greedy continuation of the first prompt: every token with its top-2 margin.
type Greedy = Vec<(i64, f32)>;

/// What PEFT computed in one condition.
struct Evaluation {
    /// Logits `[tokens, vocabulary]` of every prompt.
    logits: Vec<Vec<f32>>,
    /// Greedy continuation of the first prompt.
    greedy: Greedy,
}

/// The base model, the adapter, and the reference.
struct Case<B: Backend> {
    /// Base model without the adapter.
    model: AutoCausalLm<B>,
    /// Adapter as PEFT wrote it.
    adapter: PeftAdapter<B>,
    /// Token IDs of every prompt.
    prompts: Vec<Vec<i64>>,
    /// Reference with the adapter attached.
    attached: Evaluation,
    /// Reference with the adapter merged.
    merged: Evaluation,
    /// Greedy continuation of the base model.
    base_greedy: Greedy,
    /// Largest allowed difference of two logits.
    tolerance: f32,
}

/// Returns the folder that an environment variable names.
fn folder(variable: &str) -> PathBuf {
    std::env::var_os(variable)
        .unwrap_or_else(|| panic!("set {variable}"))
        .into()
}

/// Returns the bytes of a file after checking their recorded SHA-256.
fn verified(path: &Path, digest: &Value) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let actual: String = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(Some(&*actual), digest.as_str(), "{}", path.display());
    bytes
}

impl Evaluation {
    /// Reads the results of `condition`.
    fn read(bundle: &Path, reference: &Value, condition: &str, tolerance: f32) -> Self {
        let logits = reference["prompts"]
            .as_array()
            .expect("prompts")
            .iter()
            .map(|prompt| {
                let record = &prompt[condition];
                let change = record["largest_change"].as_f64().expect("largest_change");
                assert!(change >= LEAST_CHANGE * f64::from(tolerance), "{change}");
                let name = record["logits_file"].as_str().expect("logits_file");
                verified(&bundle.join(name), &record["logits_sha256"])
                    .as_chunks()
                    .0
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes))
                    .collect()
            })
            .collect();
        let greedy = steps(&reference["greedy"][condition]);
        Self { logits, greedy }
    }
}

/// Reads greedy tokens with their margins.
fn steps(steps: &Value) -> Greedy {
    steps
        .as_array()
        .expect("greedy steps")
        .iter()
        .map(|step| {
            let margin = step["margin"].as_f64().expect("margin") as f32;
            (step["token"].as_i64().expect("token"), margin)
        })
        .collect()
}

impl<B: Backend> Case<B> {
    /// Reads the bundle and loads the model that it was made from.
    fn load(device: &B::Device) -> Self {
        let precision = MatmulPrecision::probe::<B>(device);
        let tolerance = checkpoint_tolerance("TRANSFORMERS_LORA_TOLERANCE", 1e-3, precision);
        let root = folder("TRANSFORMERS_LORA_DIR");
        let bundle = folder("TRANSFORMERS_LORA_REFERENCE_DIR");
        let text = std::fs::read_to_string(bundle.join("reference.json")).expect("reference.json");
        let reference: Value = serde_json::from_str(&text).expect("valid reference.json");

        let provenance = &reference["provenance"];
        verified(&root.join("config.json"), &provenance["config_sha256"]);
        let weights = provenance["weights_sha256"].as_object().expect("weights");
        for (name, digest) in weights {
            verified(&root.join(name), digest);
        }
        let folder = bundle.join(reference["adapter"]["folder"].as_str().expect("folder"));
        for (name, digest) in reference["adapter"]["sha256"].as_object().expect("files") {
            verified(&folder.join(name), digest);
        }

        let options = AutoLoadOptions {
            checkpoint: LoadOptions {
                dtype_policy: DTypePolicy::Cast(TensorDType::F32),
                ..LoadOptions::default()
            },
            load_tokenizer: false,
            ..AutoLoadOptions::default()
        };
        let prompts = reference["prompts"].as_array().expect("prompts").iter();
        let read = |condition| Evaluation::read(&bundle, &reference, condition, tolerance);
        Self {
            model: AutoCausalLm::load_local(&root, &options, device)
                .expect("strict load")
                .into_model(),
            adapter: PeftAdapter::load(&folder, ADAPTER, device).expect("adapter"),
            prompts: prompts
                .map(|prompt| serde_json::from_value(prompt["token_ids"].clone()).expect("tokens"))
                .collect(),
            attached: read("attached"),
            merged: read("merged"),
            base_greedy: steps(&reference["greedy"]["base"]),
            tolerance,
        }
    }

    /// Attaches the adapter, which must reach every module that its configuration names.
    fn attach(&mut self) {
        let report = self.adapter.attach_to(&mut self.model).expect("attach");
        assert!(report.coverage.is_complete(), "{report}");
        eprintln!("{report}");
    }

    /// Returns the logits `[tokens, vocabulary]` of every prompt.
    fn logits(&self, device: &B::Device) -> Vec<Vec<f32>> {
        let options = ForwardOptions {
            logits: LogitsSelection::All,
            ..ForwardOptions::default()
        };
        self.prompts
            .iter()
            .map(|prompt| {
                let output = self.model.forward(input(prompt, device), &options);
                host(output.expect("forward").logits)
            })
            .collect()
    }

    /// Compares the logits of every prompt with the reference.
    fn check_logits(&self, condition: &str, expected: &Evaluation, device: &B::Device) {
        for (index, (actual, expected)) in
            self.logits(device).iter().zip(&expected.logits).enumerate()
        {
            let largest = Gap::measure(actual, expected).deviation;
            eprintln!("{condition}, prompt {index}: max |difference| = {largest:e}");
            assert!(
                largest <= self.tolerance,
                "{condition}, prompt {index}: {largest:e}"
            );
        }
    }

    /// Decodes the first prompt with the tokens of the reference and compares every step.
    fn check_steps(&self, condition: &str, expected: &Greedy, device: &B::Device) {
        let prompt = &self.prompts[0];
        let count = expected.len();
        let cache = CacheConfig::new(1, prompt.len() + count).expect("cache");
        let options = ForwardOptions::default();
        let mut state = self
            .model
            .new_decode_state(cache, 1, device)
            .expect("state");
        let prefill = self
            .model
            .prefill(input(prompt, device), &mut state, &options);
        let decode = |token| {
            let next = DecodeInput {
                token_ids: row::<B>(&[token], device),
                position_ids: None,
                token_mask: None,
            };
            let output = self.model.decode(next, &mut state, &options);
            host(output.expect("decode").logits)
        };
        check_teacher_forced_greedy(
            condition,
            expected,
            self.tolerance,
            count / 2,
            "TRANSFORMERS_LORA_TOLERANCE",
            host(prefill.expect("prefill").logits),
            decode,
        );
    }

    /// Generates text after the first prompt, which must be the reference's up to a tie.
    fn check_generated(&self, condition: &str, expected: &Greedy, device: &B::Device) {
        let prompt = &self.prompts[0];
        let request = CausalGenerationRequest {
            prompt: input(prompt, device),
            cache: CacheConfig::new(1, prompt.len() + expected.len()).expect("cache"),
            generation: GenerationConfig {
                max_new_tokens: expected.len(),
                ..GenerationConfig::default()
            },
            prefill_chunk_size: None,
            vocabulary_size: self.model.config().vocabulary_size(),
        };
        let output = generate_causal(&self.model, request).expect("generate");
        let tokens = output.sequences[0].token_ids.iter();
        let generated: Vec<i64> = tokens.map(|&token| i64::from(token)).collect();
        let decisive: Vec<i64> = expected
            .iter()
            .take_while(|(_, margin)| *margin > 2.0 * self.tolerance)
            .map(|&(token, _)| token)
            .collect();
        eprintln!("{condition}: {} tokens before a tie", decisive.len());
        assert_eq!(&generated[..decisive.len()], decisive, "{condition}");
    }
}

/// Uploads one row of token IDs.
fn row<B: Backend>(tokens: &[i64], device: &B::Device) -> Tensor<B, 2, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [1, tokens.len()]), device)
}

/// Returns one prompt without padding.
fn input<B: Backend>(tokens: &[i64], device: &B::Device) -> CausalLmInput<B> {
    CausalLmInput {
        token_ids: row(tokens, device),
        token_mask: None,
        position_ids: None,
    }
}

/// Compares every logit with the adapter attached, at strength zero, merged, and removed.
fn check_all_logits<B: Backend>(device: &B::Device) {
    let mut case = Case::<B>::load(device);
    let base = case.logits(device);
    case.attach();
    case.check_logits("attached", &case.attached, device);

    case.model.set_scale(ADAPTER, 0.0).expect("scale");
    assert!(case.logits(device) == base, "strength zero is not the base");
    case.model.set_scale(ADAPTER, 1.0).expect("scale");

    let merged = case.model.merge(ADAPTER, BaseWeights::Keep).expect("merge");
    case.check_logits("merged", &case.merged, device);
    case.model.unmerge(&merged).expect("unmerge");
    case.model.detach(ADAPTER).expect("detach");
    assert!(case.logits(device) == base, "the base was not restored");
}

/// Compares greedy continuations without the adapter, with it, and with it merged.
fn check_all_greedy<B: Backend>(device: &B::Device) {
    let mut case = Case::<B>::load(device);
    let tokens = |steps: &Greedy| steps.iter().map(|step| step.0).collect::<Vec<_>>();
    assert_ne!(tokens(&case.base_greedy), tokens(&case.attached.greedy));
    case.check_generated("base", &case.base_greedy, device);
    case.attach();
    case.check_steps("attached", &case.attached.greedy, device);
    case.check_generated("attached", &case.attached.greedy, device);
    case.model
        .merge(ADAPTER, BaseWeights::Discard)
        .expect("merge");
    case.check_steps("merged", &case.merged.greedy, device);
    case.check_generated("merged", &case.merged.greedy, device);
}

/// Flex: every logit of every prompt.
#[test]
#[ignore = "needs TRANSFORMERS_LORA_DIR and _REFERENCE_DIR"]
fn flex_logits_match_peft() {
    check_all_logits::<Flex<f32, i32>>(&Default::default());
}

/// Flex: the cached greedy continuation of the first prompt.
#[test]
#[ignore = "needs TRANSFORMERS_LORA_DIR and _REFERENCE_DIR"]
fn flex_greedy_tokens_match_peft() {
    check_all_greedy::<Flex<f32, i32>>(&Default::default());
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    //! Metal counterparts of the Flex checks, in F32.

    use burn::backend::Metal;

    /// Metal: every logit of every prompt.
    #[test]
    #[ignore = "needs Metal, TRANSFORMERS_LORA_DIR, and _REFERENCE_DIR"]
    fn metal_logits_match_peft() {
        super::check_all_logits::<Metal>(&Default::default());
    }

    /// Metal: the cached greedy continuation of the first prompt.
    #[test]
    #[ignore = "needs Metal, TRANSFORMERS_LORA_DIR, and _REFERENCE_DIR"]
    fn metal_greedy_tokens_match_peft() {
        super::check_all_greedy::<Metal>(&Default::default());
    }
}
