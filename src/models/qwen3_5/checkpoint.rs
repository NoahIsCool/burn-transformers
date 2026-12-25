//! Exact Qwen3.5/Qwen3.8 checkpoint tensor contract.
//!
//! Hugging Face's conditional-generation repositories wrap the text transformer
//! below `model.language_model`, while text-only causal-LM repositories place the
//! same parameters below `model`. This module makes that prefix distinction data
//! rather than loader heuristics. It also preserves Qwen's head-local gated-query
//! row layout and records every DeltaNet/MTP shape implied by the model config.
//!
//! Which tensors a configuration expects, and in which order, is decided by
//! the private `inventory` module, which Verus verifies in place through
//! `verus/qwen.rs`; this module gives every entry its names and shape.

use serde::{Deserialize, Serialize};

use crate::checkpoint::{
    CheckpointManifest, ExpectedTensor, KeyMatcher, LoadOptions, LoadPlan, MappingPlan,
    build_load_plan,
};

use super::{ConfigError, Qwen3_5LayerType, Qwen3_5TextConfig, Validate};

/// Family label attached to checkpoint geometry errors.
const FAMILY: &str = "qwen3_5";

/// Serialized namespace used by a Qwen3.5-family checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Qwen3_5CheckpointSource {
    /// `Qwen3_5ForConditionalGeneration`: text lives below `model.language_model`
    /// and `model.visual.*` belongs to the intentionally skipped vision tower.
    Multimodal,
    /// `Qwen3_5ForCausalLM`: the language backbone lives directly below `model`.
    TextOnly,
}

impl Qwen3_5CheckpointSource {
    /// Returns the exact source namespace for the selected text checkpoint layout.
    fn language_prefix(self) -> &'static str {
        match self {
            Self::Multimodal => "model.language_model",
            Self::TextOnly => "model",
        }
    }
}

/// Policy controlling which family-owned checkpoint tensors become model state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen3_5CheckpointOptions {
    /// Namespace layout exposed by the local checkpoint.
    pub source: Qwen3_5CheckpointSource,
    /// Include declared multi-token-prediction tensors in the expected inventory.
    ///
    /// Enable this when loading a model initialized with non-zero
    /// `mtp_num_hidden_layers`.  Leaving it disabled is the explicit base-only
    /// compatibility mode and reports MTP keys as an intentionally ignored
    /// optional subsystem.
    pub include_mtp: bool,
}

impl Default for Qwen3_5CheckpointOptions {
    /// Targets official multimodal repositories and the executable base LM only.
    fn default() -> Self {
        Self {
            source: Qwen3_5CheckpointSource::Multimodal,
            include_mtp: false,
        }
    }
}

/// Complete logical inventory, source mapping, and intentional-key exceptions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen3_5CheckpointContract {
    /// Required parameter names and shapes in deterministic topology order.
    expected: Vec<ExpectedTensor>,
    /// Explicit source-to-parameter transformations and tied-storage aliases.
    mappings: MappingPlan,
    /// Known vision or excluded MTP keys permitted outside the selected graph.
    allow_unexpected: Vec<KeyMatcher>,
}

impl Qwen3_5CheckpointContract {
    /// Returns the complete internal parameter inventory in topology order.
    #[must_use]
    pub fn expected_tensors(&self) -> &[ExpectedTensor] {
        &self.expected
    }

    /// Returns explicit source-to-target operations in topology order.
    #[must_use]
    pub fn mappings(&self) -> &MappingPlan {
        &self.mappings
    }

    /// Returns checkpoint keys intentionally outside the selected text graph.
    ///
    /// A multimodal source always contains the `model.visual.*` matcher. If MTP
    /// loading is disabled, `mtp.*` is present as a separate matcher so reports
    /// still distinguish optional prediction weights from unknown artifacts.
    #[must_use]
    pub fn allow_unexpected(&self) -> &[KeyMatcher] {
        &self.allow_unexpected
    }

    /// Adds family-owned exceptions to caller-supplied loader policy.
    ///
    /// Existing resource bounds, dtype policy, and caller exceptions are kept.
    pub fn configure_load_options(&self, options: &mut LoadOptions) {
        for matcher in &self.allow_unexpected {
            if !options.allow_unexpected.contains(matcher) {
                options.allow_unexpected.push(matcher.clone());
            }
        }
    }

    /// Strictly validates an observed local manifest against this family contract.
    pub fn build_load_plan(
        &self,
        manifest: &CheckpointManifest,
        options: &LoadOptions,
    ) -> crate::checkpoint::Result<LoadPlan> {
        let mut options = options.clone();
        self.configure_load_options(&mut options);
        build_load_plan(manifest, &self.expected, &self.mappings, &options)
    }
}

impl Qwen3_5TextConfig {
    /// Derives every expected tensor and checkpoint mapping from validated shape
    /// metadata, without opening or allocating checkpoint payloads.
    ///
    /// Gated full-attention query weights remain in their official head-local
    /// layout. The reference projection is reshaped as `[heads, 2, head_dim]`, so
    /// rows alternate one Q block and one gate block per head. The family model's
    /// attention primitive consumes that same layout directly.
    pub fn checkpoint_contract(
        &self,
        options: Qwen3_5CheckpointOptions,
    ) -> Result<Qwen3_5CheckpointContract, ConfigError> {
        self.validate()?;
        let mtp = mtp_inventory(
            options.include_mtp,
            self.mtp_use_dedicated_embeddings,
            self.mtp_num_hidden_layers,
        )
        .map_err(|_| {
            ConfigError::new(
                FAMILY,
                "mtp_use_dedicated_embeddings",
                "dedicated MTP embedding checkpoints have no released Qwen3.5 tensor contract",
            )
        })?;

        let dimensions = Dimensions::try_from(self)?;
        let mut builder = ContractBuilder::new(options.source);
        let mtp_layers = match mtp {
            MtpInventory::Load => Some(self.mtp_num_hidden_layers),
            MtpInventory::Exempt => {
                builder.allow_unexpected.push(KeyMatcher::prefix("mtp."));
                None
            }
            MtpInventory::Absent => None,
        };
        let full_attention = self
            .resolved_layer_types()
            .into_iter()
            .map(|layer_type| layer_type == Qwen3_5LayerType::FullAttention)
            .collect::<Vec<_>>();
        for entry in inventory(
            &full_attention,
            self.attention_bias,
            self.tie_word_embeddings,
            mtp_layers,
        ) {
            match entry {
                Entry::Embedding => builder.language(
                    "embed_tokens.weight",
                    vec![dimensions.vocab, dimensions.hidden],
                ),
                Entry::Layer {
                    stack,
                    layer,
                    tensor,
                } => {
                    let (suffix, shape) =
                        layer_parameter(tensor, &dimensions, self.attn_output_gate);
                    let name = format!("layers.{layer}.{suffix}");
                    match stack {
                        Stack::Language => builder.language(&name, shape),
                        Stack::Mtp => builder.mtp(&name, shape),
                    }
                }
                Entry::Norm => builder.language("norm.weight", vec![dimensions.hidden]),
                Entry::Head(storage) => {
                    builder.head(storage, vec![dimensions.vocab, dimensions.hidden]);
                }
                Entry::Mtp(tensor) => {
                    let (name, shape) = mtp_parameter(tensor, &dimensions);
                    builder.mtp(name, shape);
                }
            }
        }

        Ok(builder.finish())
    }
}

// Checked checkpoint geometry: no tensor data is allocated below.

mod dimensions; // Verified fused-width arithmetic of the tensor contract.

use dimensions::{DimensionInputs, Dimensions, checkpoint_dimensions, query_projection};

mod mtp; // Verified MTP tensor coverage policy.

use mtp::{MtpInventory, mtp_inventory};

mod inventory; // Verified list of expected tensors, its order, and its length.

use inventory::{Entry, HeadStorage, LayerTensor, MtpTensor, Stack, inventory};

impl TryFrom<&Qwen3_5TextConfig> for Dimensions {
    /// Configuration field and reason for an overflowing dimension.
    type Error = ConfigError;

    /// Computes portable tensor dimensions with checked products and sums.
    ///
    /// Projection widths are head counts times head widths; DeltaNet convolution
    /// channels concatenate Q, K, and V. Overflow is rejected before allocation
    /// by the verified [`checkpoint_dimensions`].
    fn try_from(config: &Qwen3_5TextConfig) -> Result<Self, Self::Error> {
        checkpoint_dimensions(DimensionInputs {
            vocab: config.vocab_size,
            hidden: config.hidden_size,
            intermediate: config.intermediate_size,
            attention_heads: config.num_attention_heads,
            key_value_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            delta_key_heads: config.linear_num_key_heads,
            delta_key_head_dim: config.linear_key_head_dim,
            delta_value_heads: config.linear_num_value_heads,
            delta_value_head_dim: config.linear_value_head_dim,
            conv_kernel: config.linear_conv_kernel_dim,
        })
        .map_err(|error| {
            ConfigError::new(
                FAMILY,
                error.field(),
                "overflows checkpoint tensor dimensions",
            )
        })
    }
}

// Topology-to-inventory translation and explicit source namespaces.

/// Accumulates required tensors and mappings for a selected source namespace.
struct ContractBuilder {
    /// Checkpoint wrapper whose language namespace supplies tensor names.
    source: Qwen3_5CheckpointSource,
    /// Required parameter names and shapes in deterministic topology order.
    expected: Vec<ExpectedTensor>,
    /// Explicit source-to-parameter transformations and tied-storage aliases.
    mappings: MappingPlan,
    /// Known vision or excluded MTP keys permitted outside the selected graph.
    allow_unexpected: Vec<KeyMatcher>,
}

impl ContractBuilder {
    /// Starts an empty contract and explicitly exempts the multimodal vision tower.
    fn new(source: Qwen3_5CheckpointSource) -> Self {
        let allow_unexpected = match source {
            Qwen3_5CheckpointSource::Multimodal => {
                vec![KeyMatcher::prefix("model.visual.")]
            }
            Qwen3_5CheckpointSource::TextOnly => Vec::new(),
        };
        Self {
            source,
            expected: Vec::new(),
            mappings: MappingPlan::new(),
            allow_unexpected,
        }
    }

    /// Publishes the completed inventory, mappings, and intentional key exceptions.
    fn finish(self) -> Qwen3_5CheckpointContract {
        Qwen3_5CheckpointContract {
            expected: self.expected,
            mappings: self.mappings,
            allow_unexpected: self.allow_unexpected,
        }
    }

    /// Maps one source text tensor to its canonical `model.*` target without reshaping.
    fn language(&mut self, suffix: &str, shape: Vec<u64>) {
        let source = format!("{}.{suffix}", self.source.language_prefix());
        let target = format!("model.{suffix}");
        self.tensor(source, target, shape);
    }

    /// Registers one unchanged `mtp.*` tensor in both source and target inventories.
    ///
    /// The multi-token-prediction stage has its own namespace and independent
    /// KV state during execution.
    fn mtp(&mut self, suffix: &str, shape: Vec<u64>) {
        let name = format!("mtp.{suffix}");
        self.tensor(name.clone(), name, shape);
    }

    /// Registers an expected target shape and its unchanged source tensor.
    ///
    /// Shapes describe checkpoint axes; the runtime parameter mapper handles
    /// Burn linear storage layout separately.
    fn tensor(&mut self, source: String, target: String, shape: Vec<u64>) {
        self.expected.push(ExpectedTensor::new(&target, shape));
        self.mappings.map(source, target);
    }

    /// Adds the vocabulary head, which has the same name in both namespaces.
    ///
    /// A tied head reads the embedding's storage through an alias.
    fn head(&mut self, storage: HeadStorage, shape: Vec<u64>) {
        self.expected
            .push(ExpectedTensor::new("lm_head.weight", shape));
        match storage {
            HeadStorage::Embedding => self
                .mappings
                .alias("model.embed_tokens.weight", "lm_head.weight"),
            HeadStorage::Own => self.mappings.map("lm_head.weight", "lm_head.weight"),
        };
    }
}

/// Returns the name below `layers.{index}.` and the checkpoint shape of one layer tensor.
///
/// Matrices are `[output, input]`. The depthwise DeltaNet convolution is
/// `[2 * key_width + value_width, 1, kernel]`. Gated query rows retain
/// `[head, Q_or_gate, head_dim]` order, and K/V keep their native head count
/// instead of being expanded to query heads. Recurrent state is no parameter.
fn layer_parameter(
    tensor: LayerTensor,
    dimensions: &Dimensions,
    output_gate: bool,
) -> (&'static str, Vec<u64>) {
    let query_width = query_projection(dimensions, output_gate);
    let Dimensions {
        hidden,
        intermediate,
        query,
        key_value,
        delta_value,
        delta_conv,
        head_dim,
        delta_value_heads,
        delta_value_head_dim,
        conv_kernel,
        ..
    } = *dimensions;
    match tensor {
        LayerTensor::InputNorm => ("input_layernorm.weight", vec![hidden]),
        LayerTensor::DeltaDecayLog => ("linear_attn.A_log", vec![delta_value_heads]),
        LayerTensor::DeltaConvolution => (
            "linear_attn.conv1d.weight",
            vec![delta_conv, 1, conv_kernel],
        ),
        LayerTensor::DeltaStepBias => ("linear_attn.dt_bias", vec![delta_value_heads]),
        LayerTensor::DeltaInputA => (
            "linear_attn.in_proj_a.weight",
            vec![delta_value_heads, hidden],
        ),
        LayerTensor::DeltaInputB => (
            "linear_attn.in_proj_b.weight",
            vec![delta_value_heads, hidden],
        ),
        LayerTensor::DeltaQueryKeyValue => {
            ("linear_attn.in_proj_qkv.weight", vec![delta_conv, hidden])
        }
        LayerTensor::DeltaGate => ("linear_attn.in_proj_z.weight", vec![delta_value, hidden]),
        LayerTensor::DeltaNorm => ("linear_attn.norm.weight", vec![delta_value_head_dim]),
        LayerTensor::DeltaOutput => ("linear_attn.out_proj.weight", vec![hidden, delta_value]),
        LayerTensor::Query => ("self_attn.q_proj.weight", vec![query_width, hidden]),
        LayerTensor::Key => ("self_attn.k_proj.weight", vec![key_value, hidden]),
        LayerTensor::Value => ("self_attn.v_proj.weight", vec![key_value, hidden]),
        LayerTensor::Output => ("self_attn.o_proj.weight", vec![hidden, query]),
        LayerTensor::QueryBias => ("self_attn.q_proj.bias", vec![query_width]),
        LayerTensor::KeyBias => ("self_attn.k_proj.bias", vec![key_value]),
        LayerTensor::ValueBias => ("self_attn.v_proj.bias", vec![key_value]),
        LayerTensor::OutputBias => ("self_attn.o_proj.bias", vec![hidden]),
        LayerTensor::QueryNorm => ("self_attn.q_norm.weight", vec![head_dim]),
        LayerTensor::KeyNorm => ("self_attn.k_norm.weight", vec![head_dim]),
        LayerTensor::PostAttentionNorm => ("post_attention_layernorm.weight", vec![hidden]),
        LayerTensor::MlpGate => ("mlp.gate_proj.weight", vec![intermediate, hidden]),
        LayerTensor::MlpUp => ("mlp.up_proj.weight", vec![intermediate, hidden]),
        LayerTensor::MlpDown => ("mlp.down_proj.weight", vec![hidden, intermediate]),
    }
}

/// Returns the name below `mtp.` and the shape of a tensor outside the stage's layers.
///
/// The fusion projection maps the concatenated embedding and hidden state of
/// width `2 * hidden` back to `hidden`.
fn mtp_parameter(tensor: MtpTensor, dimensions: &Dimensions) -> (&'static str, Vec<u64>) {
    let hidden = dimensions.hidden;
    match tensor {
        MtpTensor::Fusion => ("fc.weight", vec![hidden, dimensions.double_hidden]),
        MtpTensor::EmbeddingNorm => ("pre_fc_norm_embedding.weight", vec![hidden]),
        MtpTensor::HiddenNorm => ("pre_fc_norm_hidden.weight", vec![hidden]),
        MtpTensor::Norm => ("norm.weight", vec![hidden]),
    }
}

#[cfg(test)]
#[path = "checkpoint_tests.rs"]
mod tests;
