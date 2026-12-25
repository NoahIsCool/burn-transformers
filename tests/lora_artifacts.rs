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
//! The bundle records the SHA-256 of `config.json` and of the weights, which are checked
//! before anything is computed.
//!
//! # Tolerance
//!
//! In F32, logits may differ by `1e-3`, the tolerance of the same comparison without
//! adapters (`tests/llama_family_artifacts.rs`, "Tolerance"). `TRANSFORMERS_LORA_TOLERANCE`
//! sets another one for other checkpoints and for devices that multiply in TF32.
//!
//! `TRANSFORMERS_LORA_DTYPE=bf16` or `f16` runs the model in half precision against the
//! same F32 logits. The bundle must then have been made with `--half-precision`: it holds
//! the deviations of PEFT's own graphs in that dtype, which bound the run by the rule of
//! `tests/support/half_precision_calibration.rs`.
//!
//! The reference's greedy tokens are fed back, and a step counts if its top-2 margin
//! exceeds twice the largest deviation that the first prompt's logits may have.

#![cfg(feature = "flex")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/half_precision_calibration.rs"]
#[allow(
    dead_code,
    reason = "this gate uses the deviations and slacks, not the bundles without adapters"
)]
mod half_precision_calibration;

use std::path::{Path, PathBuf};

use backend_numerics::{
    MatmulPrecision, check_teacher_forced_greedy, checkpoint_tolerance, flex_products_round_once,
    host,
};
use burn::{
    backend::Flex,
    tensor::{Int, Tensor, TensorData, backend::Backend},
};
use half_precision_calibration::{
    Deviation, Statistic, is_half_precision, max_slack, mean_slack, reject_overrides, run_dtype,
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

/// Variable that replaces the F32 tolerance.
const TOLERANCE: &str = "TRANSFORMERS_LORA_TOLERANCE";

/// Official graphs that bound a half-precision run: CPU and MPS, each eager and SDPA.
const OFFICIAL_GRAPHS: usize = 4;

/// How far a run may be from the F32 reference.
enum Rule {
    /// Every logit within one tolerance, for a run in F32.
    Tolerance(
        /// Largest allowed difference of a logit.
        f32,
    ),
    /// The envelope of the official graphs.
    Envelope(
        /// Dtype of the run.
        TensorDType,
    ),
}

impl Rule {
    /// Chooses the rule for a run in `dtype` on a device.
    ///
    /// # Panics
    ///
    /// If a tolerance is set for a half-precision run, or not set for F32 products that
    /// the device computes in TF32.
    fn new<B: Backend>(dtype: TensorDType, device: &B::Device) -> Self {
        let precision = MatmulPrecision::probe::<B>(device);
        eprintln!("{dtype} run; F32 matrix products use {precision:?} inputs");
        if is_half_precision(dtype) {
            reject_overrides(&[TOLERANCE]);
            Self::Envelope(dtype)
        } else {
            Self::Tolerance(checkpoint_tolerance(TOLERANCE, 1e-3, precision))
        }
    }

    /// Returns the largest allowed maximum and mean deviation of one prompt's logits.
    fn bound(&self, reference: &Value, condition: &str, prompt: usize) -> Statistic {
        let dtype = match *self {
            Self::Tolerance(tolerance) => {
                let tolerance = tolerance.into();
                return Statistic {
                    maximum: tolerance,
                    mean: tolerance,
                };
            }
            Self::Envelope(dtype) => dtype,
        };
        let graphs = reference["deviations"][dtype.to_string()][condition]
            .as_object()
            .expect("a bundle made with --half-precision");
        assert_eq!(graphs.len(), OFFICIAL_GRAPHS, "{condition}");
        let read = |graph: &Value, field| graph[prompt][field].as_f64().expect("a deviation");
        let envelope = graphs
            .values()
            .map(|graph| Statistic {
                maximum: read(graph, "max"),
                mean: read(graph, "mean"),
            })
            .reduce(Statistic::larger)
            .expect("an official graph");
        Statistic {
            maximum: max_slack(dtype) * envelope.maximum,
            mean: mean_slack(dtype) * envelope.mean,
        }
    }
}

/// Greedy continuation of the first prompt.
struct Greedy {
    /// Every token with its top-2 margin.
    steps: Vec<(i64, f32)>,
    /// Largest allowed deviation of a logit; margins of at most twice of it are ties.
    tolerance: f32,
}

impl Greedy {
    /// Reads the continuation in `condition`.
    fn read(reference: &Value, condition: &str, rule: &Rule) -> Self {
        let steps = reference["greedy"][condition]
            .as_array()
            .expect("greedy steps")
            .iter()
            .map(|step| {
                let margin = step["margin"].as_f64().expect("margin") as f32;
                (step["token"].as_i64().expect("token"), margin)
            })
            .collect();
        Self {
            steps,
            tolerance: rule.bound(reference, condition, 0).maximum as f32,
        }
    }

    /// Returns the tokens.
    fn tokens(&self) -> Vec<i64> {
        self.steps.iter().map(|step| step.0).collect()
    }
}

/// What PEFT computed with the adapter in one condition.
struct Evaluation {
    /// Logits `[tokens, vocabulary]` of every prompt, with their largest deviations.
    prompts: Vec<(Vec<f32>, Statistic)>,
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
    ///
    /// The adapter must change some logit of every prompt by more than twice the allowed
    /// deviation. A model that ignores the adapter then cannot pass, even if it is as far
    /// from its own reference as a model may be.
    fn read(bundle: &Path, reference: &Value, condition: &str, rule: &Rule) -> Self {
        let prompts = reference["prompts"]
            .as_array()
            .expect("prompts")
            .iter()
            .enumerate()
            .map(|(index, prompt)| {
                let record = &prompt[condition];
                let bound = rule.bound(reference, condition, index);
                let change = record["largest_change"].as_f64().expect("largest_change");
                assert!(change > 2.0 * bound.maximum, "prompt {index}: {change}");
                let name = record["logits_file"].as_str().expect("logits_file");
                let logits = verified(&bundle.join(name), &record["logits_sha256"])
                    .as_chunks()
                    .0
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes))
                    .collect();
                (logits, bound)
            })
            .collect();
        Self {
            prompts,
            greedy: Greedy::read(reference, condition, rule),
        }
    }
}

impl<B: Backend> Case<B> {
    /// Reads the bundle and loads the model that it was made from in `dtype`.
    fn load(dtype: TensorDType, device: &B::Device) -> Self {
        let rule = Rule::new::<B>(dtype, device);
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
                dtype_policy: DTypePolicy::Cast(dtype),
                ..LoadOptions::default()
            },
            load_tokenizer: false,
            ..AutoLoadOptions::default()
        };
        let prompts = reference["prompts"].as_array().expect("prompts").iter();
        let read = |condition| Evaluation::read(&bundle, &reference, condition, &rule);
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
            base_greedy: Greedy::read(&reference, "base", &rule),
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
        let logits = self.logits(device);
        for (index, (actual, (truth, bound))) in logits.iter().zip(&expected.prompts).enumerate() {
            let context = format!("{condition}, prompt {index}");
            let observed = Deviation::measure(&context, actual, truth);
            eprintln!(
                "{context}: |difference| at most {:.3e} (allowed {:.3e}), mean {:.3e} (allowed {:.3e})",
                observed.maximum, bound.maximum, observed.mean, bound.mean
            );
            assert!(
                observed.maximum <= bound.maximum && observed.mean <= bound.mean,
                "{context}"
            );
        }
    }

    /// Decodes the first prompt with the tokens of the reference and compares every step.
    fn check_steps(&self, condition: &str, expected: &Greedy, device: &B::Device) {
        let prompt = &self.prompts[0];
        let count = expected.steps.len();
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
            &expected.steps,
            expected.tolerance,
            count / 2,
            TOLERANCE,
            host(prefill.expect("prefill").logits),
            decode,
        );
    }

    /// Generates text after the first prompt, which must be the reference's up to a tie.
    fn check_generated(&self, condition: &str, expected: &Greedy, device: &B::Device) {
        let prompt = &self.prompts[0];
        let request = CausalGenerationRequest {
            prompt: input(prompt, device),
            cache: CacheConfig::new(1, prompt.len() + expected.steps.len()).expect("cache"),
            generation: GenerationConfig {
                max_new_tokens: expected.steps.len(),
                ..GenerationConfig::default()
            },
            prefill_chunk_size: None,
            vocabulary_size: self.model.config().vocabulary_size(),
        };
        let output = generate_causal(&self.model, request).expect("generate");
        let tokens = output.sequences[0].token_ids.iter();
        let generated: Vec<i64> = tokens.map(|&token| i64::from(token)).collect();
        let decisive: Vec<i64> = expected
            .steps
            .iter()
            .take_while(|(_, margin)| *margin > 2.0 * expected.tolerance)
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
fn check_all_logits<B: Backend>(dtype: TensorDType, device: &B::Device) {
    let mut case = Case::<B>::load(dtype, device);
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
fn check_all_greedy<B: Backend>(dtype: TensorDType, device: &B::Device) {
    let mut case = Case::<B>::load(dtype, device);
    assert_ne!(case.base_greedy.tokens(), case.attached.greedy.tokens());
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

/// Reads the dtype of the run from `TRANSFORMERS_LORA_DTYPE`; F32 is the default.
fn chosen_dtype() -> TensorDType {
    run_dtype("TRANSFORMERS_LORA_DTYPE")
}

/// Reads the dtype of a run on Flex.
///
/// # Panics
///
/// If the CPU rounds the partial sums of products in that dtype, which no official graph
/// does.
fn dtype_on_flex() -> TensorDType {
    let dtype = chosen_dtype();
    assert!(
        !is_half_precision(dtype) || flex_products_round_once(dtype),
        "the official graphs do not bound {dtype} products on this CPU"
    );
    dtype
}

/// Flex: every logit of every prompt.
#[test]
#[ignore = "needs TRANSFORMERS_LORA_DIR and _REFERENCE_DIR"]
fn flex_logits_match_peft() {
    check_all_logits::<Flex<f32, i32>>(dtype_on_flex(), &Default::default());
}

/// Flex: the cached greedy continuation of the first prompt.
#[test]
#[ignore = "needs TRANSFORMERS_LORA_DIR and _REFERENCE_DIR"]
fn flex_greedy_tokens_match_peft() {
    check_all_greedy::<Flex<f32, i32>>(dtype_on_flex(), &Default::default());
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    //! Metal counterparts of the Flex checks, in F32 or F16.

    use burn::backend::Metal;

    use super::chosen_dtype;

    /// Metal: every logit of every prompt.
    #[test]
    #[ignore = "needs Metal, TRANSFORMERS_LORA_DIR, and _REFERENCE_DIR"]
    fn metal_logits_match_peft() {
        super::check_all_logits::<Metal>(chosen_dtype(), &Default::default());
    }

    /// Metal: the cached greedy continuation of the first prompt.
    #[test]
    #[ignore = "needs Metal, TRANSFORMERS_LORA_DIR, and _REFERENCE_DIR"]
    fn metal_greedy_tokens_match_peft() {
        super::check_all_greedy::<Metal>(chosen_dtype(), &Default::default());
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    //! CUDA counterparts of the Flex checks, in F32, F16 or BF16.

    use burn::backend::Cuda;

    use super::chosen_dtype;

    /// CUDA: every logit of every prompt.
    #[test]
    #[ignore = "needs CUDA, TRANSFORMERS_LORA_DIR, and _REFERENCE_DIR"]
    fn cuda_logits_match_peft() {
        super::check_all_logits::<Cuda>(chosen_dtype(), &Default::default());
    }

    /// CUDA: the cached greedy continuation of the first prompt.
    #[test]
    #[ignore = "needs CUDA, TRANSFORMERS_LORA_DIR, and _REFERENCE_DIR"]
    fn cuda_greedy_tokens_match_peft() {
        super::check_all_greedy::<Cuda>(chosen_dtype(), &Default::default());
    }
}
