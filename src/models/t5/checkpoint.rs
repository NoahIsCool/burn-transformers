//! Exact SafeTensors inventory and mapping contract for T5-family checkpoints.
//!
//! Hugging Face T5 checkpoints use the original TensorFlow module names even
//! when the selected activation is GELU or SiLU: every feed-forward container is
//! named `DenseReluDense`. Dense variants store `wi` and `wo`; gated variants
//! store `wi_0`, `wi_1`, and `wo`, where `wi_0` is the nonlinear gate. This
//! module makes those historical names explicit instead of inferring topology
//! from whichever keys happen to be present.
//!
//! T5 has one learned relative-position table per stack, owned by block zero.
//! Later blocks reuse its computed bias and therefore must not acquire their own
//! checkpoint parameters. Burn stores linear weights in `[input, output]` order,
//! so every official `[output, input]` projection is represented by an explicit
//! rank-two transpose in the generic load plan. The logical LM head is always
//! present in the expected inventory. For original tied T5 it aliases
//! `shared.weight`; T5 v1.1, FLAN, and UL2 instead map an independently stored
//! `lm_head.weight` through the same explicit layout conversion.
//!
//! Which tensors a configuration expects, and in which order, is decided by
//! the private `inventory` module, which Verus verifies in place through
//! `verus/t5_gpt.rs`; this module gives every entry its names and shape.

use std::path::Path;

use crate::checkpoint::{
    CheckpointManifest, ExpectedTensor, IndexTensorAlias, KeyMatcher, LoadOptions, LoadPlan,
    MappingPlan, build_load_plan, discover_checkpoint, require_source_tensors,
};

use super::{ConfigError, T5Config, Validate};

/// Family label attached to checkpoint dimension conversion errors.
const FAMILY: &str = "t5";

/// Complete logical parameter inventory and explicit source mapping for T5.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T5CheckpointContract {
    /// Logical parameters and shapes in the executable Burn layout.
    expected: Vec<ExpectedTensor>,
    /// Source-key transformations and aliases that produce the logical parameters.
    mappings: MappingPlan,
    /// Family-owned source keys explicitly permitted to remain unused.
    allow_unexpected: Vec<KeyMatcher>,
    /// Shared embedding names that a checkpoint index may deduplicate.
    index_aliases: Vec<IndexTensorAlias>,
}

impl T5CheckpointContract {
    /// Returns every logical parameter implied by the validated architecture.
    ///
    /// A tied model still contains the logical `lm_head.weight`; its mapping is
    /// an alias and therefore does not allocate a second tensor.
    #[must_use]
    pub fn expected_tensors(&self) -> &[ExpectedTensor] {
        &self.expected
    }

    /// Returns the complete checkpoint-key-to-model-target mapping.
    #[must_use]
    pub fn mappings(&self) -> &MappingPlan {
        &self.mappings
    }

    /// Returns architecture-owned checkpoint keys that may be ignored explicitly.
    ///
    /// Shared embedding copies are not allowlisted: [`Self::index_aliases`]
    /// resolves index-only names and requires physical copies to compare exactly.
    #[must_use]
    pub fn allow_unexpected(&self) -> &[KeyMatcher] {
        &self.allow_unexpected
    }

    /// Returns exact framework aliases that an index may deduplicate from headers.
    #[must_use]
    pub fn index_aliases(&self) -> &[IndexTensorAlias] {
        &self.index_aliases
    }

    /// Adds exact family-owned exceptions and equivalences to load policy.
    ///
    /// Existing resource bounds, dtype conversion, and caller exceptions are
    /// preserved. Duplicate matchers are not added.
    pub fn configure_load_options(&self, options: &mut LoadOptions) {
        for matcher in &self.allow_unexpected {
            if !options.allow_unexpected.contains(matcher) {
                options.allow_unexpected.push(matcher.clone());
            }
        }
        for alias in &self.index_aliases {
            if !options.index_aliases.contains(alias) {
                options.index_aliases.push(alias.clone());
            }
        }
    }

    /// Validates an already discovered manifest without reading tensor payloads.
    ///
    /// Validation is strict: every expected parameter must be produced and every
    /// observed checkpoint key must be consumed unless the caller supplied an
    /// explicit exception through [`LoadOptions`].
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
                    "T5 parameter `{}` must be floating point, planned dtype is {}",
                    tensor.target, tensor.dtype
                ),
            });
        }
        Ok(plan)
    }

    /// Discovers local SafeTensors headers and compiles a validated pass-two plan.
    ///
    /// The returned object keeps the manifest beside the plan so execution cannot
    /// accidentally pair validated offsets with a different repository root.
    pub fn plan_local(
        &self,
        root: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> crate::checkpoint::Result<T5CheckpointPlan> {
        let mut options = options.clone();
        self.configure_load_options(&mut options);
        let manifest = discover_checkpoint(root, &options)?;
        let plan = self.build_load_plan(&manifest, &options)?;
        Ok(T5CheckpointPlan { manifest, plan })
    }
}

/// A pass-one T5 manifest paired with its strictly validated execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T5CheckpointPlan {
    /// Discovered artifact inventory whose offsets the execution plan references.
    manifest: CheckpointManifest,
    /// Validated streaming operations for the paired artifact inventory.
    plan: LoadPlan,
}

impl T5CheckpointPlan {
    /// Returns the validated local artifact inventory used by this plan.
    #[must_use]
    pub const fn manifest(&self) -> &CheckpointManifest {
        &self.manifest
    }

    /// Returns the validated streaming operations for pass two.
    #[must_use]
    pub const fn load_plan(&self) -> &LoadPlan {
        &self.plan
    }

    /// Decomposes the paired plan for callers that need owned generic values.
    #[must_use]
    pub fn into_parts(self) -> (CheckpointManifest, LoadPlan) {
        (self.manifest, self.plan)
    }
}

impl T5Config {
    /// Derives the exact official SafeTensors inventory from architecture metadata.
    ///
    /// Expected shapes describe Burn's executable parameter layout. Embeddings,
    /// norms, and relative-position tables preserve their serialized axes, while
    /// every independent linear projection maps official `[output, input]`
    /// storage into Burn's gradient-safe `[input, output]` layout through an
    /// auditable [`MappingPlan::transpose_2d`] operation.
    pub fn checkpoint_contract(&self) -> Result<T5CheckpointContract, ConfigError> {
        Ok(self.contract_for(self.checked_dimensions()?))
    }

    /// Discovers and strictly plans a local SafeTensors checkpoint for this config.
    ///
    /// Every configuration error, including an attention width that does not
    /// fit a checkpoint shape, is reported first, as by
    /// [`Self::checkpoint_contract`]. Discovery then runs with the family's
    /// index aliases, and the checkpoint must hold at least one tensor per
    /// encoder and decoder block before the contract (one entry per parameter
    /// of every block) is built. A configuration far deeper than its
    /// checkpoint therefore fails with
    /// [`crate::checkpoint::CheckpointError::TooFewTensors`] without
    /// allocating that contract. The bound is skipped when
    /// [`LoadOptions::allow_missing`] can excuse missing tensors.
    ///
    /// # Errors
    ///
    /// [`super::T5CheckpointLoadError::Config`] for an invalid configuration,
    /// and [`super::T5CheckpointLoadError::Checkpoint`] for a discovery,
    /// tensor-budget, or strict-planning failure.
    pub fn plan_checkpoint(
        &self,
        root: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> Result<T5CheckpointPlan, super::T5CheckpointLoadError> {
        let dimensions = self.checked_dimensions()?;
        let mut options = options.clone();
        for alias in self.index_aliases() {
            if !options.index_aliases.contains(&alias) {
                options.index_aliases.push(alias);
            }
        }
        let manifest = discover_checkpoint(root, &options)?;
        // Validation bounds both depths by `MAX_LAYERS`, so the sum cannot overflow.
        require_source_tensors(
            &manifest,
            &options,
            self.num_layers.saturating_add(self.decoder_layers()),
        )?;
        let plan = self
            .contract_for(dimensions)
            .build_load_plan(&manifest, &options)?;
        Ok(T5CheckpointPlan { manifest, plan })
    }

    /// Validates the topology and converts its extents to checkpoint shapes.
    ///
    /// Both steps take constant time and touch no file, so planning reports
    /// every configuration error before discovery.
    fn checked_dimensions(&self) -> Result<Dimensions, ConfigError> {
        self.validate()?;
        Dimensions::try_from(self)
    }

    /// Builds the inventory of a validated configuration with checked `dimensions`.
    ///
    /// The contract holds one entry per parameter of every block, so its size
    /// grows linearly with `num_layers` plus the decoder depth.
    fn contract_for(&self, dimensions: Dimensions) -> T5CheckpointContract {
        let mut builder = ContractBuilder::new(self.index_aliases());
        for entry in inventory(
            self.num_layers,
            self.decoder_layers(),
            self.feed_forward_proj.is_gated(),
            self.tie_word_embeddings,
        ) {
            match entry {
                Entry::Embedding => {
                    builder.tensor("shared.weight", vec![dimensions.vocab, dimensions.model]);
                }
                Entry::Block {
                    stack,
                    block,
                    tensor,
                } => builder.block_tensor(stack, block, tensor, &dimensions),
                Entry::Norm(stack) => builder.tensor(
                    format!("{}.final_layer_norm.weight", namespace(stack)),
                    vec![dimensions.model],
                ),
                Entry::Head(HeadStorage::Embedding) => {
                    builder.expected.push(ExpectedTensor::new(
                        "lm_head.weight",
                        vec![dimensions.vocab, dimensions.model],
                    ));
                    builder.mappings.alias("shared.weight", "lm_head.weight");
                }
                Entry::Head(HeadStorage::Own) => {
                    builder.linear("lm_head.weight", dimensions.model, dimensions.vocab);
                }
            }
        }
        builder.finish()
    }

    /// Returns the exact embedding equivalences a T5 checkpoint index may deduplicate.
    ///
    /// Both stacks' `embed_tokens` are views of `shared.weight`, and so is the
    /// LM head of an original tied T5. They depend only on the tie, so
    /// discovery can use them before the per-block contract exists.
    fn index_aliases(&self) -> Vec<IndexTensorAlias> {
        let mut aliases = vec![
            IndexTensorAlias::new("encoder.embed_tokens.weight", "shared.weight"),
            IndexTensorAlias::new("decoder.embed_tokens.weight", "shared.weight"),
        ];
        if self.tie_word_embeddings {
            aliases.push(IndexTensorAlias::new("lm_head.weight", "shared.weight"));
        }
        aliases
    }
}

mod dimensions; // Verified attention width and sublayer numbering of the tensor contract.

pub(super) use dimensions::feed_forward_sublayer;
use dimensions::{DimensionInputs, Dimensions, checkpoint_dimensions};

mod inventory; // Verified list of expected tensors, its order, and its length.

use inventory::{BlockTensor, Entry, FeedForwardMatrix, HeadStorage, Projection, Stack, inventory};

impl TryFrom<&T5Config> for Dimensions {
    /// Configuration diagnostic for an unrepresentable attention width.
    type Error = ConfigError;

    /// Converts `usize` runtime extents to SafeTensors' portable `u64` shape
    /// form with the verified [`checkpoint_dimensions`].
    fn try_from(config: &T5Config) -> Result<Self, Self::Error> {
        checkpoint_dimensions(DimensionInputs {
            vocab: config.vocab_size,
            model: config.d_model,
            heads: config.num_heads,
            head_dim: config.d_kv,
            feed_forward: config.d_ff,
            buckets: config.relative_attention_num_buckets,
        })
        .map_err(|_| {
            ConfigError::new(
                FAMILY,
                "num_heads * d_kv",
                "overflows checkpoint tensor dimensions",
            )
        })
    }
}

/// Accumulates one deterministic inventory and its one-to-one source mappings.
struct ContractBuilder {
    /// Logical parameter inventory accumulated in deterministic traversal order.
    expected: Vec<ExpectedTensor>,
    /// Operations converting checkpoint storage into the expected runtime layout.
    mappings: MappingPlan,
    /// Explicit architecture-owned exceptions to strict source-key consumption.
    allow_unexpected: Vec<KeyMatcher>,
    /// Exact shared-embedding equivalences accepted during index discovery.
    index_aliases: Vec<IndexTensorAlias>,
}

impl ContractBuilder {
    /// Creates an empty architecture contract with the family's index aliases.
    fn new(index_aliases: Vec<IndexTensorAlias>) -> Self {
        Self {
            expected: Vec::new(),
            mappings: MappingPlan::new(),
            allow_unexpected: Vec::new(),
            index_aliases,
        }
    }

    /// Finishes construction without changing topology order.
    fn finish(self) -> T5CheckpointContract {
        T5CheckpointContract {
            expected: self.expected,
            mappings: self.mappings,
            allow_unexpected: self.allow_unexpected,
            index_aliases: self.index_aliases,
        }
    }

    /// Adds one identity-mapped official tensor.
    fn tensor(&mut self, name: impl Into<String>, shape: Vec<u64>) {
        let name = name.into();
        self.expected.push(ExpectedTensor::new(&name, shape));
        self.mappings.map(&name, &name);
    }

    /// Adds one official linear matrix with Burn's runtime `[input, output]` shape.
    ///
    /// SafeTensors stores the same scalar matrix in `[output, input]` order. A
    /// transpose preserves its element count and dtype but changes the stride
    /// interpretation required by Burn's row-layout linear primitive.
    fn linear(&mut self, name: impl Into<String>, input: u64, output: u64) {
        let name = name.into();
        self.expected
            .push(ExpectedTensor::new(&name, vec![input, output]));
        self.mappings.transpose_2d(&name, &name);
    }

    /// Adds one tensor of block `block` of `stack` under its official name.
    ///
    /// Projections map `[output, input]` storage into Burn's `[input, output]`
    /// order; the norms and the `[buckets, heads]` table keep their axes.
    fn block_tensor(
        &mut self,
        stack: Stack,
        block: usize,
        tensor: BlockTensor,
        dimensions: &Dimensions,
    ) {
        let prefix = format!("{}.block.{block}.layer", namespace(stack));
        let feed_forward = feed_forward_sublayer(stack == Stack::Decoder);
        match tensor {
            BlockTensor::SelfAttention(projection) => {
                self.attention(&format!("{prefix}.0.SelfAttention"), projection, dimensions);
            }
            BlockTensor::RelativeBias => self.tensor(
                format!("{prefix}.0.SelfAttention.relative_attention_bias.weight"),
                vec![dimensions.buckets, dimensions.heads],
            ),
            BlockTensor::SelfAttentionNorm => self.tensor(
                format!("{prefix}.0.layer_norm.weight"),
                vec![dimensions.model],
            ),
            BlockTensor::CrossAttention(projection) => {
                self.attention(
                    &format!("{prefix}.1.EncDecAttention"),
                    projection,
                    dimensions,
                );
            }
            BlockTensor::CrossAttentionNorm => self.tensor(
                format!("{prefix}.1.layer_norm.weight"),
                vec![dimensions.model],
            ),
            BlockTensor::FeedForward(matrix) => {
                let (name, input, output) = match matrix {
                    FeedForwardMatrix::Input => ("wi", dimensions.model, dimensions.feed_forward),
                    FeedForwardMatrix::Gate => ("wi_0", dimensions.model, dimensions.feed_forward),
                    FeedForwardMatrix::Value => ("wi_1", dimensions.model, dimensions.feed_forward),
                    FeedForwardMatrix::Output => ("wo", dimensions.feed_forward, dimensions.model),
                };
                self.linear(
                    format!("{prefix}.{feed_forward}.DenseReluDense.{name}.weight"),
                    input,
                    output,
                );
            }
            BlockTensor::FeedForwardNorm => self.tensor(
                format!("{prefix}.{feed_forward}.layer_norm.weight"),
                vec![dimensions.model],
            ),
        }
    }

    /// Adds one matrix of the attention module at `prefix`.
    fn attention(&mut self, prefix: &str, projection: Projection, dimensions: &Dimensions) {
        let (name, input, output) = match projection {
            Projection::Query => ("q", dimensions.model, dimensions.attention),
            Projection::Key => ("k", dimensions.model, dimensions.attention),
            Projection::Value => ("v", dimensions.model, dimensions.attention),
            Projection::Output => ("o", dimensions.attention, dimensions.model),
        };
        self.linear(format!("{prefix}.{name}.weight"), input, output);
    }
}

/// Returns the checkpoint namespace of one stack.
const fn namespace(stack: Stack) -> &'static str {
    match stack {
        Stack::Encoder => "encoder",
        Stack::Decoder => "decoder",
    }
}

#[cfg(test)]
#[path = "checkpoint_tests.rs"]
mod tests;
