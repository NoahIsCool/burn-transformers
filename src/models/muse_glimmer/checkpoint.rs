//! Exact Muse-Glimmer language-tower SafeTensors contract.
//!
//! The released checkpoint is a multimodal conditional-generation repository.
//! Its text parameters live under `model.language_model`, while the independent
//! vocabulary head remains `lm_head.weight`. The Burn model uses the canonical
//! internal `model.*` namespace, so every language key is explicitly renamed.
//! Vision-tower, adapter, and projection keys are accepted only through three
//! narrow prefix matchers and therefore remain visible as allowlisted entries in
//! the final load report.
//!
//! All matrices retain official `[output, input]` checkpoint order. Burn's
//! `LinearLayout::Col` record mapper performs the single runtime transpose when
//! each streamed parameter is installed.
//!
//! Which tensors a configuration expects, and in which order, is decided by
//! the private `inventory` module, which Verus verifies in place through
//! `verus/deepseek_muse.rs`; this module gives every entry its names and shape.

use serde::{Deserialize, Serialize};

use crate::checkpoint::{
    CheckpointManifest, ExpectedTensor, KeyMatcher, LoadOptions, LoadPlan, MappingPlan,
    TensorOperation, TensorTransform, build_load_plan,
};

use super::{ConfigError, MuseGlimmerTextConfig, Validate};

/// Family label attached to checkpoint dimension errors.
const FAMILY: &str = "muse_glimmer";

/// Serialized namespace containing a Muse text decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MuseGlimmerCheckpointSource {
    /// Official conditional-generation layout below `model.language_model`.
    Multimodal,
    /// Standalone causal-LM layout below `model` for converted local artifacts.
    TextOnly,
}

impl MuseGlimmerCheckpointSource {
    /// Returns the serialized prefix preceding language-model field names.
    const fn language_prefix(self) -> &'static str {
        match self {
            Self::Multimodal => "model.language_model",
            Self::TextOnly => "model",
        }
    }
}

/// Family-specific checkpoint selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuseGlimmerCheckpointOptions {
    /// Namespace layout exposed by the local artifact.
    pub source: MuseGlimmerCheckpointSource,
}

impl Default for MuseGlimmerCheckpointOptions {
    /// Selects the released multimodal repository layout.
    fn default() -> Self {
        Self {
            source: MuseGlimmerCheckpointSource::Multimodal,
        }
    }
}

/// Complete expected language inventory, mapping plan, and visual exceptions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseGlimmerCheckpointContract {
    /// Logical model parameters and their expected checkpoint shapes.
    expected: Vec<ExpectedTensor>,
    /// Explicit source mappings and embedding/head storage aliases.
    mappings: MappingPlan,
    /// Visual namespaces allowed by the selected source layout.
    allow_unexpected: Vec<KeyMatcher>,
}

impl MuseGlimmerCheckpointContract {
    /// Returns every logical Burn parameter in deterministic topology order.
    #[must_use]
    pub fn expected_tensors(&self) -> &[ExpectedTensor] {
        &self.expected
    }

    /// Returns every explicit source-to-target mapping and tied alias.
    #[must_use]
    pub const fn mappings(&self) -> &MappingPlan {
        &self.mappings
    }

    /// Returns narrow exceptions for intentionally uninstantiated visual tensors.
    #[must_use]
    pub fn allow_unexpected(&self) -> &[KeyMatcher] {
        &self.allow_unexpected
    }

    /// Adds family-owned exceptions without removing caller policy.
    pub fn configure_load_options(&self, options: &mut LoadOptions) {
        for matcher in &self.allow_unexpected {
            if !options.allow_unexpected.contains(matcher) {
                options.allow_unexpected.push(matcher.clone());
            }
        }
    }

    /// Strictly validates an observed manifest before any payload allocation.
    pub fn build_load_plan(
        &self,
        manifest: &CheckpointManifest,
        options: &LoadOptions,
    ) -> crate::checkpoint::Result<LoadPlan> {
        let mut options = options.clone();
        self.configure_load_options(&mut options);
        let plan = build_load_plan(manifest, &self.expected, &self.mappings, &options)?;
        if let Some(tensor) = plan.tensors.iter().find(|tensor| !tensor.dtype.is_float()) {
            return Err(crate::checkpoint::CheckpointError::InvalidMapping {
                message: format!(
                    "Muse-Glimmer parameter `{}` must be floating point, planned dtype is {}",
                    tensor.target, tensor.dtype
                ),
            });
        }
        Ok(plan)
    }
}

impl MuseGlimmerTextConfig {
    /// Derives the exact text-side inventory from validated shape metadata.
    ///
    /// The official 52-layer checkpoint contains 627 consumed tensors: 626 in
    /// `model.language_model` plus the vocabulary head. No Q/K norm parameter is
    /// expected because Muse's per-head normalization is scale-free.
    pub fn checkpoint_contract(
        &self,
        options: MuseGlimmerCheckpointOptions,
    ) -> Result<MuseGlimmerCheckpointContract, ConfigError> {
        self.validate()?;
        let dimensions = Dimensions::try_from(self)?;
        let mut builder = ContractBuilder::new(options.source);
        for entry in inventory(
            self.num_hidden_layers,
            self.attention_bias,
            self.tie_word_embeddings,
        ) {
            match entry {
                Entry::Embedding => builder.language(
                    "embed_tokens.weight",
                    vec![dimensions.vocab, dimensions.hidden],
                ),
                Entry::Layer(layer, tensor) => {
                    let (suffix, shape) = layer_parameter(tensor, &dimensions);
                    builder.language(&format!("layers.{layer}.{suffix}"), shape);
                }
                Entry::Norm => builder.language("norm.weight", vec![dimensions.hidden]),
                Entry::Head(storage) => {
                    builder.head(storage, vec![dimensions.vocab, dimensions.hidden]);
                }
            }
        }
        Ok(builder.finish())
    }
}

mod dimensions; // Verified attention-width arithmetic of the tensor contract.

use dimensions::{DimensionInputs, Dimensions, checkpoint_dimensions};

mod inventory; // Verified list of expected tensors, its order, and its length.

use inventory::{Entry, HeadStorage, LayerTensor, inventory};

impl TryFrom<&MuseGlimmerTextConfig> for Dimensions {
    /// Contextual multiplication failure.
    type Error = ConfigError;

    /// Converts portable dimensions and checks projection-width products with
    /// the verified [`checkpoint_dimensions`].
    fn try_from(config: &MuseGlimmerTextConfig) -> Result<Self, Self::Error> {
        checkpoint_dimensions(DimensionInputs {
            vocab: config.vocab_size,
            hidden: config.hidden_size,
            intermediate: config.intermediate_size,
            attention_heads: config.num_attention_heads,
            key_value_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
        })
        .map_err(|error| {
            ConfigError::new(FAMILY, error.field(), "dimension product overflows usize")
        })
    }
}

/// Incrementally builds deterministic model and source inventories.
struct ContractBuilder {
    /// Serialized language namespace used when constructing source keys.
    source: MuseGlimmerCheckpointSource,
    /// Logical model parameters and their expected checkpoint shapes.
    expected: Vec<ExpectedTensor>,
    /// Explicit source mappings and embedding/head storage aliases.
    mappings: MappingPlan,
    /// Visual namespaces allowed by the selected source layout.
    allow_unexpected: Vec<KeyMatcher>,
}

impl ContractBuilder {
    /// Creates an empty contract with source-specific visual exceptions.
    fn new(source: MuseGlimmerCheckpointSource) -> Self {
        let allow_unexpected = match source {
            MuseGlimmerCheckpointSource::Multimodal => vec![
                KeyMatcher::prefix("model.vision_tower."),
                KeyMatcher::prefix("model.vision_adapter."),
                KeyMatcher::prefix("model.vision_projection."),
            ],
            MuseGlimmerCheckpointSource::TextOnly => Vec::new(),
        };
        Self {
            source,
            expected: Vec::new(),
            mappings: MappingPlan::new(),
            allow_unexpected,
        }
    }

    /// Finalizes the immutable contract.
    fn finish(self) -> MuseGlimmerCheckpointContract {
        MuseGlimmerCheckpointContract {
            expected: self.expected,
            mappings: self.mappings,
            allow_unexpected: self.allow_unexpected,
        }
    }

    /// Adds one serialized language key and its canonical internal target.
    fn language(&mut self, suffix: &str, shape: Vec<u64>) {
        let source = format!("{}.{suffix}", self.source.language_prefix());
        let target = format!("model.{suffix}");
        self.expected.push(ExpectedTensor::new(&target, shape));
        self.mappings.push(TensorOperation::Map {
            source,
            target,
            transform: TensorTransform::Identity,
        });
    }

    /// Adds the vocabulary head, which has the same name in both namespaces.
    ///
    /// A tied head reads the embedding's storage; a checkpoint may still
    /// contain its redundant copy.
    fn head(&mut self, storage: HeadStorage, shape: Vec<u64>) {
        self.expected
            .push(ExpectedTensor::new("lm_head.weight", shape));
        match storage {
            HeadStorage::Embedding => {
                self.mappings
                    .alias("model.embed_tokens.weight", "lm_head.weight");
                self.allow_unexpected
                    .push(KeyMatcher::exact("lm_head.weight"));
            }
            HeadStorage::Own => {
                self.mappings.map("lm_head.weight", "lm_head.weight");
            }
        }
    }
}

/// Returns the name below `layers.{index}.` and the checkpoint shape of one layer tensor.
fn layer_parameter(tensor: LayerTensor, dimensions: &Dimensions) -> (&'static str, Vec<u64>) {
    let Dimensions {
        hidden,
        intermediate,
        query,
        key_value,
        ..
    } = *dimensions;
    match tensor {
        LayerTensor::InputNorm => ("input_layernorm.weight", vec![hidden]),
        LayerTensor::PostAttentionNorm => ("post_attention_layernorm.weight", vec![hidden]),
        LayerTensor::PreFeedForwardNorm => ("pre_feedforward_layernorm.weight", vec![hidden]),
        LayerTensor::PostFeedForwardNorm => ("post_feedforward_layernorm.weight", vec![hidden]),
        LayerTensor::Query => ("self_attn.q_proj.weight", vec![query, hidden]),
        LayerTensor::Key => ("self_attn.k_proj.weight", vec![key_value, hidden]),
        LayerTensor::Value => ("self_attn.v_proj.weight", vec![key_value, hidden]),
        LayerTensor::Gate => ("self_attn.gate_proj.weight", vec![query, hidden]),
        LayerTensor::Output => ("self_attn.o_proj.weight", vec![hidden, query]),
        LayerTensor::QueryBias => ("self_attn.q_proj.bias", vec![query]),
        LayerTensor::KeyBias => ("self_attn.k_proj.bias", vec![key_value]),
        LayerTensor::ValueBias => ("self_attn.v_proj.bias", vec![key_value]),
        LayerTensor::OutputBias => ("self_attn.o_proj.bias", vec![hidden]),
        LayerTensor::MlpGate => ("mlp.gate_proj.weight", vec![intermediate, hidden]),
        LayerTensor::MlpUp => ("mlp.up_proj.weight", vec![intermediate, hidden]),
        LayerTensor::MlpDown => ("mlp.down_proj.weight", vec![hidden, intermediate]),
    }
}

#[cfg(test)]
#[path = "checkpoint_tests.rs"]
mod tests;
