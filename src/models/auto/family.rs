//! Family-specific steps of strict automatic causal loading.
//!
//! [`super::AutoCausalLm::load_local`] runs one pipeline for every family:
//! parse the configuration, resolve generation defaults, record provenance,
//! load the tokenizer, plan the checkpoint, initialize the graph, and execute
//! the plan. That pipeline lives once in `load::load_causal_family`. A family
//! contributes only what genuinely differs, through [`CausalFamily`]: its
//! configuration type, how its strict tensor contract and load plan are built
//! (namespace probing, provenance policies, optional MTP tensors), and any
//! load-time adjustment of the executable configuration.
//!
//! # Adding a causal family
//!
//! 1. Add one entry to the `causal_registry!` invocation in `auto.rs`; it
//!    generates `MODEL_TYPES` and every dispatch `match`.
//! 2. Add the family's variant to each of the four dispatch enums written out
//!    in `auto.rs`: [`AutoCausalConfig`](super::AutoCausalConfig),
//!    [`AutoCausalConfigRef`](super::AutoCausalConfigRef),
//!    [`AutoCausalDecodeState`](super::AutoCausalDecodeState), and
//!    [`AutoCausalLm`](super::AutoCausalLm). The compiler rejects an entry
//!    without variants and a variant without an entry.
//! 3. Implement [`CausalFamily`] for the family's model type below.
//!
//! The registry tests then check that the new `model_type` parses, loads, and
//! dispatches like every other family.

use std::path::Path;

use burn::tensor::backend::Backend;

use crate::{
    Result,
    checkpoint::{
        CheckpointManifest, LanguageNamespace, LoadPlan, TensorSink, require_source_tensors,
    },
    models::{
        config::{ModelConfig, TokenIds},
        deepseek_v2::{DeepseekV2CheckpointOptions, DeepseekV2Config, DeepseekV2ForCausalLm},
        gemma::{GemmaCheckpointOptions, GemmaCheckpointSource, GemmaConfig, GemmaForCausalLm},
        gpt_oss::{GptOssCheckpointOptions, GptOssConfig, GptOssForCausalLm},
        llama::{LlamaCheckpointOptions, LlamaFamilyConfig, LlamaForCausalLm},
        muse_glimmer::{
            MuseGlimmerCheckpointOptions, MuseGlimmerCheckpointSource, MuseGlimmerForCausalLm,
            MuseGlimmerTextConfig,
        },
        nemotron_h::{
            NemotronHCheckpointOptions, NemotronHCheckpointProvenance, NemotronHConfig,
            NemotronHForCausalLm,
        },
        qwen3_5::{
            Qwen3_5CheckpointOptions, Qwen3_5CheckpointSource, Qwen3_5ForCausalLm,
            Qwen3_5TextConfig,
        },
        qwen3_moe::{Qwen3MoeCheckpointOptions, Qwen3MoeConfig, Qwen3MoeForCausalLm},
    },
};

use super::AutoLoadOptions;

/// Generation-relevant token metadata read from a family configuration.
#[derive(Debug, Clone, Copy)]
pub(super) struct TokenMetadata<'a> {
    /// Rows of the model's embedding and output projection.
    pub(super) vocabulary_size: usize,
    /// End-of-sequence IDs declared by the model configuration.
    pub(super) eos: Option<&'a TokenIds>,
    /// Padding ID declared by the model configuration.
    pub(super) pad: Option<&'a TokenIds>,
}

impl<'a> TokenMetadata<'a> {
    /// Borrows the three fields every registered configuration declares.
    fn of(vocabulary_size: usize, eos: &'a Option<TokenIds>, pad: &'a Option<TokenIds>) -> Self {
        Self {
            vocabulary_size,
            eos: eos.as_ref(),
            pad: pad.as_ref(),
        }
    }
}

/// A discovered checkpoint and its strict, validated installation plan.
pub(super) struct PlannedCheckpoint {
    /// Complete SafeTensors header inventory of the local checkpoint.
    pub(super) manifest: CheckpointManifest,
    /// Exact tensor-by-tensor installation plan derived from the family contract.
    pub(super) plan: LoadPlan,
}

/// Family-specific steps of the shared automatic causal loading pipeline.
pub(super) trait CausalFamily<B: Backend>: Sized + TensorSink {
    /// Parsed and validated checkpoint configuration.
    type Config: ModelConfig;

    /// Returns the vocabulary size and generation token IDs of a configuration.
    fn token_metadata(config: &Self::Config) -> TokenMetadata<'_>;

    /// Returns a lower bound on the distinct source tensors a loadable
    /// checkpoint must contain, computed from the configuration alone.
    ///
    /// Planning compares it with the discovered checkpoint before it builds
    /// the per-tensor contract, whose cost grows with the declared depth and
    /// expert count (see [`require_source_tensors`]). Every layer owns at
    /// least one tensor, so the depth is always a bound; families whose
    /// contract maps one source tensor to each parameter return their exact
    /// inventory less the LM head, which a tied configuration aliases.
    fn minimum_checkpoint_tensors(config: &Self::Config) -> usize;

    /// Discovers the local checkpoint and plans its strict installation.
    fn plan_checkpoint(
        config: &Self::Config,
        root: &Path,
        options: &AutoLoadOptions,
    ) -> Result<PlannedCheckpoint>;

    /// Builds the executable graph that will receive the planned tensors.
    fn init_for_load(
        config: Self::Config,
        options: &AutoLoadOptions,
        device: &B::Device,
    ) -> Result<Self>;
}

// Shared planning helpers.

// Every typed `CheckpointError` of automatic planning converts into
// [`Error::CheckpointPlan`] through `?`, so callers can match the cause.

/// Discovers headers with the crate's generic strict artifact policy and
/// checks that they can hold `required` source tensors.
fn discover(root: &Path, options: &AutoLoadOptions, required: usize) -> Result<CheckpointManifest> {
    holding(
        CheckpointManifest::discover(root, &options.checkpoint)?,
        options,
        required,
    )
}

/// Returns `manifest` once it can provide `required` distinct source tensors.
///
/// Runs before the family contract is built, so a configuration far larger
/// than its checkpoint fails without allocating one entry per parameter.
fn holding(
    manifest: CheckpointManifest,
    options: &AutoLoadOptions,
    required: usize,
) -> Result<CheckpointManifest> {
    require_source_tensors(&manifest, &options.checkpoint, required)?;
    Ok(manifest)
}

/// Exact inventory less the LM head, for contracts mapping one source per parameter.
///
/// `count` is the family's validated `checkpoint_tensor_count()`, which
/// validation proved finite; `layers` is the fallback bound otherwise.
fn one_to_one_minimum(count: Option<usize>, layers: usize) -> usize {
    count.map_or(layers, |count| count.saturating_sub(1))
}

/// Classifies a discovered manifest's language namespace for `family`.
///
/// Uses the crate's shared, total and exclusive classifier, so automatic and
/// concrete-family loading choose the same Qwen3.5 or Muse layout.
fn manifest_namespace(
    manifest: &CheckpointManifest,
    family: &'static str,
) -> Result<LanguageNamespace> {
    Ok(LanguageNamespace::of_manifest(manifest, family)?)
}

// Registered families.

impl<B: Backend> CausalFamily<B> for DeepseekV2ForCausalLm<B> {
    /// The `deepseek_v2` and `deepseek_v3` text-decoder schema: MLA ranks, expert routing, and RoPE.
    type Config = DeepseekV2Config;

    /// Reads DeepSeek's vocabulary and token fields.
    fn token_metadata(config: &DeepseekV2Config) -> TokenMetadata<'_> {
        TokenMetadata::of(
            config.vocab_size,
            &config.eos_token_id,
            &config.pad_token_id,
        )
    }

    /// The exact one-to-one inventory less the LM head a tied configuration aliases.
    fn minimum_checkpoint_tensors(config: &DeepseekV2Config) -> usize {
        one_to_one_minimum(config.checkpoint_tensor_count(), config.num_hidden_layers)
    }

    /// Plans the single published DeepSeek namespace.
    fn plan_checkpoint(
        config: &DeepseekV2Config,
        root: &Path,
        options: &AutoLoadOptions,
    ) -> Result<PlannedCheckpoint> {
        let manifest = discover(root, options, Self::minimum_checkpoint_tensors(config))?;
        let contract = config.checkpoint_contract(DeepseekV2CheckpointOptions::default())?;
        let plan = contract.build_load_plan(&manifest, &options.checkpoint)?;
        Ok(PlannedCheckpoint { manifest, plan })
    }

    /// Initializes the graph from the unchanged configuration.
    fn init_for_load(
        config: DeepseekV2Config,
        _options: &AutoLoadOptions,
        device: &B::Device,
    ) -> Result<Self> {
        Self::init(config, device)
    }
}

impl<B: Backend> CausalFamily<B> for MuseGlimmerForCausalLm<B> {
    /// The `muse_glimmer_text` backbone, extracted from a multimodal `text_config`.
    type Config = MuseGlimmerTextConfig;

    /// Reads Muse Glimmer's vocabulary and token fields.
    fn token_metadata(config: &MuseGlimmerTextConfig) -> TokenMetadata<'_> {
        TokenMetadata::of(
            config.vocab_size,
            &config.eos_token_id,
            &config.pad_token_id,
        )
    }

    /// The depth: every block owns at least one tensor, and this dense
    /// contract grows only linearly with it.
    fn minimum_checkpoint_tensors(config: &MuseGlimmerTextConfig) -> usize {
        config.num_hidden_layers
    }

    /// Plans the multimodal or text-only namespace present in the checkpoint.
    fn plan_checkpoint(
        config: &MuseGlimmerTextConfig,
        root: &Path,
        options: &AutoLoadOptions,
    ) -> Result<PlannedCheckpoint> {
        let manifest = discover(root, options, Self::minimum_checkpoint_tensors(config))?;
        let source = match manifest_namespace(&manifest, "Muse")? {
            LanguageNamespace::Wrapped => MuseGlimmerCheckpointSource::Multimodal,
            LanguageNamespace::TextOnly => MuseGlimmerCheckpointSource::TextOnly,
        };
        let contract = config.checkpoint_contract(MuseGlimmerCheckpointOptions { source })?;
        let plan = contract.build_load_plan(&manifest, &options.checkpoint)?;
        Ok(PlannedCheckpoint { manifest, plan })
    }

    /// Initializes the graph from the unchanged configuration.
    fn init_for_load(
        config: MuseGlimmerTextConfig,
        _options: &AutoLoadOptions,
        device: &B::Device,
    ) -> Result<Self> {
        Self::init(config, device)
    }
}

impl<B: Backend> CausalFamily<B> for NemotronHForCausalLm<B> {
    /// The normalized `nemotron_h` schema (legacy Nemotron-H and Nemotron Nano).
    type Config = NemotronHConfig;

    /// Reads Nemotron-H's vocabulary and token fields.
    fn token_metadata(config: &NemotronHConfig) -> TokenMetadata<'_> {
        TokenMetadata::of(
            config.vocab_size,
            &config.eos_token_id,
            &config.pad_token_id,
        )
    }

    /// The exact one-to-one inventory less the LM head a tied configuration aliases.
    fn minimum_checkpoint_tensors(config: &NemotronHConfig) -> usize {
        one_to_one_minimum(
            config.checkpoint_tensor_count(),
            config.layers_block_type.len(),
        )
    }

    /// Plans with Nemotron's own discovery, which knows pinned NVIDIA provenance.
    ///
    /// When both a repository and a revision are recorded, the contract may
    /// apply the accounting exception reviewed for that exact NVIDIA artifact;
    /// otherwise discovery uses the generic strict policy.
    fn plan_checkpoint(
        config: &NemotronHConfig,
        root: &Path,
        options: &AutoLoadOptions,
    ) -> Result<PlannedCheckpoint> {
        let architecture_options = match (&options.repository, &options.revision) {
            (Some(repository), Some(revision)) => NemotronHCheckpointOptions::default()
                .with_provenance(NemotronHCheckpointProvenance::new(repository, revision)),
            _ => NemotronHCheckpointOptions::default(),
        };
        let manifest = holding(
            architecture_options.discover_checkpoint(root, &options.checkpoint)?,
            options,
            Self::minimum_checkpoint_tensors(config),
        )?;
        let contract = config.checkpoint_contract(architecture_options)?;
        let plan = contract.build_load_plan(&manifest, &options.checkpoint)?;
        Ok(PlannedCheckpoint { manifest, plan })
    }

    /// Initializes the graph from the unchanged configuration.
    fn init_for_load(
        config: NemotronHConfig,
        _options: &AutoLoadOptions,
        device: &B::Device,
    ) -> Result<Self> {
        Self::init(config, device)
    }
}

impl<B: Backend> CausalFamily<B> for Qwen3_5ForCausalLm<B> {
    /// The `qwen3_5_text` backbone shared by Qwen3.5–Qwen3.8, read from `text_config`.
    type Config = Qwen3_5TextConfig;

    /// Reads Qwen3.5's vocabulary and token fields.
    fn token_metadata(config: &Qwen3_5TextConfig) -> TokenMetadata<'_> {
        TokenMetadata::of(
            config.vocab_size,
            &config.eos_token_id,
            &config.pad_token_id,
        )
    }

    /// The depth: every block owns at least one tensor, and this dense
    /// contract grows only linearly with it.
    fn minimum_checkpoint_tensors(config: &Qwen3_5TextConfig) -> usize {
        config.num_hidden_layers
    }

    /// Plans the namespace present in the checkpoint, with MTP tensors on request.
    fn plan_checkpoint(
        config: &Qwen3_5TextConfig,
        root: &Path,
        options: &AutoLoadOptions,
    ) -> Result<PlannedCheckpoint> {
        let manifest = discover(root, options, Self::minimum_checkpoint_tensors(config))?;
        let source = match manifest_namespace(&manifest, "Qwen")? {
            LanguageNamespace::Wrapped => Qwen3_5CheckpointSource::Multimodal,
            LanguageNamespace::TextOnly => Qwen3_5CheckpointSource::TextOnly,
        };
        let contract = config.checkpoint_contract(Qwen3_5CheckpointOptions {
            source,
            include_mtp: options.qwen_mtp,
        })?;
        let plan = contract.build_load_plan(&manifest, &options.checkpoint)?;
        Ok(PlannedCheckpoint { manifest, plan })
    }

    /// Drops the MTP graph unless its tensors were planned.
    ///
    /// Base-only loading must not leave a randomly initialized MTP graph
    /// reachable through the public speculative API.
    fn init_for_load(
        mut config: Qwen3_5TextConfig,
        options: &AutoLoadOptions,
        device: &B::Device,
    ) -> Result<Self> {
        if !options.qwen_mtp {
            config.mtp_num_hidden_layers = 0;
        }
        Self::init(config, device)
    }
}

impl<B: Backend> CausalFamily<B> for Qwen3MoeForCausalLm<B> {
    /// The `qwen3_moe` schema, including sparse-layer placement and routing.
    type Config = Qwen3MoeConfig;

    /// Reads Qwen3-MoE's vocabulary and token fields.
    fn token_metadata(config: &Qwen3MoeConfig) -> TokenMetadata<'_> {
        TokenMetadata::of(
            config.vocab_size,
            &config.eos_token_id,
            &config.pad_token_id,
        )
    }

    /// The exact one-to-one inventory less the LM head a tied configuration aliases.
    fn minimum_checkpoint_tensors(config: &Qwen3MoeConfig) -> usize {
        one_to_one_minimum(config.checkpoint_tensor_count(), config.num_hidden_layers)
    }

    /// Plans the single published Qwen3-MoE namespace.
    fn plan_checkpoint(
        config: &Qwen3MoeConfig,
        root: &Path,
        options: &AutoLoadOptions,
    ) -> Result<PlannedCheckpoint> {
        let manifest = discover(root, options, Self::minimum_checkpoint_tensors(config))?;
        let contract = config.checkpoint_contract(Qwen3MoeCheckpointOptions::default())?;
        let plan = contract.build_load_plan(&manifest, &options.checkpoint)?;
        Ok(PlannedCheckpoint { manifest, plan })
    }

    /// Initializes the graph from the unchanged configuration.
    fn init_for_load(
        config: Qwen3MoeConfig,
        _options: &AutoLoadOptions,
        device: &B::Device,
    ) -> Result<Self> {
        Self::init(config, device)
    }
}

impl<B: Backend> CausalFamily<B> for LlamaForCausalLm<B> {
    /// One schema for every Llama-family `model_type`.
    type Config = LlamaFamilyConfig;

    /// Reads the Llama family's vocabulary and token fields.
    fn token_metadata(config: &LlamaFamilyConfig) -> TokenMetadata<'_> {
        TokenMetadata::of(
            config.vocab_size,
            &config.eos_token_id,
            &config.pad_token_id,
        )
    }

    /// The depth: every block owns at least one tensor, and this dense
    /// contract grows only linearly with it.
    fn minimum_checkpoint_tensors(config: &LlamaFamilyConfig) -> usize {
        config.num_hidden_layers
    }

    /// Plans the single text namespace every Llama-family reference publishes.
    fn plan_checkpoint(
        config: &LlamaFamilyConfig,
        root: &Path,
        options: &AutoLoadOptions,
    ) -> Result<PlannedCheckpoint> {
        let manifest = discover(root, options, Self::minimum_checkpoint_tensors(config))?;
        let contract = config.checkpoint_contract(LlamaCheckpointOptions::default())?;
        let plan = contract.build_load_plan(&manifest, &options.checkpoint)?;
        Ok(PlannedCheckpoint { manifest, plan })
    }

    /// Initializes the graph from the unchanged configuration.
    fn init_for_load(
        config: LlamaFamilyConfig,
        _options: &AutoLoadOptions,
        device: &B::Device,
    ) -> Result<Self> {
        Self::init(config, device)
    }
}

impl<B: Backend> CausalFamily<B> for GemmaForCausalLm<B> {
    /// One schema for `gemma2` and `gemma3_text` (also read from a Gemma 3 `text_config`).
    type Config = GemmaConfig;

    /// Reads the Gemma family's vocabulary and token fields.
    fn token_metadata(config: &GemmaConfig) -> TokenMetadata<'_> {
        TokenMetadata::of(
            config.vocab_size,
            &config.eos_token_id,
            &config.pad_token_id,
        )
    }

    /// The depth: every block owns at least one tensor, and this dense
    /// contract grows only linearly with it.
    fn minimum_checkpoint_tensors(config: &GemmaConfig) -> usize {
        config.num_hidden_layers
    }

    /// Plans the text-only, multimodal, or original-release namespace present in the checkpoint.
    ///
    /// A multimodal checkpoint's vision tower is exempted by the contract
    /// and reported as intentionally ignored. A checkpoint with no Gemma
    /// language embedding, or several, fails as [`crate::Error::CheckpointPlan`]
    /// like every other planning failure.
    fn plan_checkpoint(
        config: &GemmaConfig,
        root: &Path,
        options: &AutoLoadOptions,
    ) -> Result<PlannedCheckpoint> {
        let manifest = discover(root, options, Self::minimum_checkpoint_tensors(config))?;
        let source = GemmaCheckpointSource::detect(manifest.tensors.keys().map(String::as_str))?;
        let contract = config.checkpoint_contract(GemmaCheckpointOptions { source })?;
        let plan = contract.build_load_plan(&manifest, &options.checkpoint)?;
        Ok(PlannedCheckpoint { manifest, plan })
    }

    /// Initializes the graph from the unchanged configuration.
    fn init_for_load(
        config: GemmaConfig,
        _options: &AutoLoadOptions,
        device: &B::Device,
    ) -> Result<Self> {
        Self::init(config, device)
    }
}

impl<B: Backend> CausalFamily<B> for GptOssForCausalLm<B> {
    /// The parsed `gpt_oss` configuration.
    type Config = GptOssConfig;

    /// Reads gpt-oss's vocabulary and token fields.
    fn token_metadata(config: &GptOssConfig) -> TokenMetadata<'_> {
        TokenMetadata::of(
            config.vocab_size,
            &config.eos_token_id,
            &config.pad_token_id,
        )
    }

    /// The depth: every block owns at least one tensor, and gpt-oss stores
    /// each layer's experts in fused banks, so the contract grows only
    /// linearly with it.
    fn minimum_checkpoint_tensors(config: &GptOssConfig) -> usize {
        config.num_hidden_layers
    }

    /// Plans the single published namespace; MXFP4 experts decode when the config declares them.
    fn plan_checkpoint(
        config: &GptOssConfig,
        root: &Path,
        options: &AutoLoadOptions,
    ) -> Result<PlannedCheckpoint> {
        let manifest = discover(root, options, Self::minimum_checkpoint_tensors(config))?;
        let contract = config.checkpoint_contract(GptOssCheckpointOptions::default())?;
        let plan = contract.build_load_plan(&manifest, &options.checkpoint)?;
        Ok(PlannedCheckpoint { manifest, plan })
    }

    /// Initializes the graph from the unchanged configuration.
    fn init_for_load(
        config: GptOssConfig,
        _options: &AutoLoadOptions,
        device: &B::Device,
    ) -> Result<Self> {
        Self::init(config, device)
    }
}

#[cfg(test)]
#[path = "family_tests.rs"]
mod tests;
