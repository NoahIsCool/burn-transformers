//! Exact NVIDIA Nemotron-H SafeTensors inventory and field mapping.
//!
//! The pinned 3.5 Lightning checkpoint stores the base model below `backbone`,
//! an independent `lm_head`, and—because `num_nextn_predict_layers == 1`—a
//! separate `mtp.layers` body. Routed experts remain individual two-dimensional
//! tensors; no loader step stacks all 128 experts or evaluates them densely.
//!
//! Linear checkpoint tensors use `[out_features, in_features]`. The record mapper
//! of a column-layout [`Projection`](crate::projection::Projection) installs that data into
//! runtime `[in, out]` layout. The depthwise convolution remains
//! `[convolution_channels, 1, kernel]`. The pinned artifact stores router
//! correction buffers in FP32. Their explicit contract dtype keeps that storage
//! in FP32 even when dtype-generic projection tensors are cast to F16.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::checkpoint::{
    CheckpointManifest, ExpectedTensor, LoadOptions, LoadPlan, MappingPlan, TensorDType,
    accounting::{
        DecimalLayerTensorSelector, PinnedAccountingTensor, PinnedControlFile,
        PinnedIndexTotalSizePolicy,
    },
    build_load_plan, build_load_plan_with_index_total_size_policy, discover_checkpoint,
    discover_checkpoint_with_index_total_size_policy,
};

use super::{ConfigError, NemotronHBlockType, NemotronHConfig, Validate};

/// Family label attached to checkpoint topology and dimension errors.
const FAMILY: &str = "nemotron_h";

/// Caller-supplied upstream identity for a local Nemotron-H checkpoint.
///
/// Labels do not establish authenticity by themselves. The sole pinned index
/// accounting policy additionally hashes exact `config.json` and shard-index
/// bytes before it accepts NVIDIA's published metadata defect.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NemotronHCheckpointProvenance {
    /// Upstream repository identifier.
    pub repository: String,
    /// Immutable upstream Git or content revision.
    pub revision: String,
}

impl NemotronHCheckpointProvenance {
    /// Creates source labels that will be checked against pinned artifact hashes.
    #[must_use]
    pub fn new(repository: impl Into<String>, revision: impl Into<String>) -> Self {
        Self {
            repository: repository.into(),
            revision: revision.into(),
        }
    }
}

/// Architecture-specific checkpoint controls.
///
/// Without provenance, discovery retains generic strict equality for index
/// totals. Supplying provenance does not generally relax that rule: it merely
/// makes the exact pinned NVIDIA Lightning policy available if—and only if—the
/// index actually exhibits its authenticated 23-router overstatement.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NemotronHCheckpointOptions {
    /// Optional repository and immutable revision used by pinned artifact policy.
    #[serde(default)]
    pub provenance: Option<NemotronHCheckpointProvenance>,
}

impl NemotronHCheckpointOptions {
    /// Attaches source provenance to the otherwise strict family contract.
    #[must_use]
    pub fn with_provenance(mut self, provenance: NemotronHCheckpointProvenance) -> Self {
        self.provenance = Some(provenance);
        self
    }

    /// Discovers headers under the artifact policy these options select.
    ///
    /// Equal to [`NemotronHCheckpointContract::discover_checkpoint`] for a
    /// contract built from these options, because the policy depends only on
    /// the provenance; automatic loading uses it to discover (and bound the
    /// configuration against the discovered tensors) before it builds the
    /// contract.
    pub(crate) fn discover_checkpoint(
        &self,
        root: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> crate::checkpoint::Result<CheckpointManifest> {
        discover_with_policy(root, options, self.total_size_policy().as_ref())
    }

    /// Returns the pinned index-accounting policy the provenance selects, if any.
    fn total_size_policy(&self) -> Option<PinnedIndexTotalSizePolicy> {
        self.provenance.as_ref().map(lightning_total_size_policy)
    }
}

/// Discovers with the generic strict policy, or with `policy` when one is pinned.
fn discover_with_policy(
    root: impl AsRef<Path>,
    options: &LoadOptions,
    policy: Option<&PinnedIndexTotalSizePolicy>,
) -> crate::checkpoint::Result<CheckpointManifest> {
    match policy {
        Some(policy) => discover_checkpoint_with_index_total_size_policy(root, options, policy),
        None => discover_checkpoint(root, options),
    }
}

/// Complete internal tensor inventory plus explicit source renames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemotronHCheckpointContract {
    /// Required internal parameter names, shapes, and dtype constraints.
    expected: Vec<ExpectedTensor>,
    /// Explicit source renames and parameter aliases for the complete graph.
    mappings: MappingPlan,
    /// Authenticated exception for the pinned Lightning index's router overcount.
    total_size_policy: Option<PinnedIndexTotalSizePolicy>,
}

impl NemotronHCheckpointContract {
    /// Returns required internal parameter shapes in deterministic topology order.
    #[must_use]
    pub fn expected_tensors(&self) -> &[ExpectedTensor] {
        &self.expected
    }

    /// Returns every checkpoint-source to internal-field operation.
    #[must_use]
    pub const fn mappings(&self) -> &MappingPlan {
        &self.mappings
    }

    /// Discovers headers under this architecture's strict artifact policy.
    ///
    /// A contract without pinned provenance delegates to generic discovery.
    /// With provenance, only the exact NVIDIA Lightning source, control-file
    /// hashes, totals, and router inventory can use its known accounting quirk.
    pub fn discover_checkpoint(
        &self,
        root: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> crate::checkpoint::Result<CheckpointManifest> {
        discover_with_policy(root, options, self.total_size_policy.as_ref())
    }

    /// Strictly compares a discovered artifact with this complete contract.
    pub fn build_load_plan(
        &self,
        manifest: &CheckpointManifest,
        options: &LoadOptions,
    ) -> crate::checkpoint::Result<LoadPlan> {
        match &self.total_size_policy {
            Some(policy) => build_load_plan_with_index_total_size_policy(
                manifest,
                &self.expected,
                &self.mappings,
                options,
                policy,
            ),
            None => build_load_plan(manifest, &self.expected, &self.mappings, options),
        }
    }
}

impl NemotronHConfig {
    /// Returns the exact length of [`Self::checkpoint_contract`]'s inventory, or `None` on overflow.
    ///
    /// Every block lists its norm and its mixer: a Mamba-2 mixer `7` tensors
    /// (`+2` projection biases with `use_bias`, `+1` with `use_conv_bias`),
    /// attention `4` (`+4` with `attention_bias`), a dense MLP `d = 2`
    /// (`+2` with `mlp_bias`), and an MoE `2 + d·E + d` (router, correction
    /// bias, `E` routed experts, the shared expert; `+d` latent projections
    /// with `moe_latent_size`). The embedding, final norm, and LM head add
    /// `3`, and an enabled MTP stage adds five norms, its fusion projection,
    /// one attention mixer, and one MoE mixer. Validation bounds the total by
    /// [`MAX_CHECKPOINT_TENSORS`](crate::models::config::MAX_CHECKPOINT_TENSORS)
    /// with checked arithmetic before any contract or graph is built.
    pub(crate) fn checkpoint_tensor_count(&self) -> Option<usize> {
        let dense = 2 + 2 * usize::from(self.mlp_bias);
        let attention = 4 + 4 * usize::from(self.attention_bias);
        let mamba = 7 + 2 * usize::from(self.use_bias) + usize::from(self.use_conv_bias);
        let latent = if self.moe_latent_size.is_some() {
            dense
        } else {
            0
        };
        // Evaluated only where an MoE mixer exists: without one, the expert
        // fields are unused (and unvalidated) metadata.
        let moe = self
            .n_routed_experts
            .checked_mul(dense)
            .and_then(|routed| routed.checked_add(2 + dense + latent));
        let mut total: usize = 3;
        for kind in &self.layers_block_type {
            let mixer = match kind {
                NemotronHBlockType::LinearAttention => mamba,
                NemotronHBlockType::FullAttention => attention,
                NemotronHBlockType::Mlp => dense,
                NemotronHBlockType::Moe => moe?,
            };
            total = total.checked_add(mixer)?.checked_add(1)?;
        }
        if self.num_nextn_predict_layers > 0 {
            total = total.checked_add(6 + attention)?.checked_add(moe?)?;
        }
        Some(total)
    }

    /// Derives the exact base and optional MTP parameter contract.
    ///
    /// Validation first bounds the inventory (see
    /// [`MAX_CHECKPOINT_TENSORS`](crate::models::config::MAX_CHECKPOINT_TENSORS)),
    /// so an absurd block or expert count is an error rather than an
    /// allocation proportional to it.
    pub fn checkpoint_contract(
        &self,
        options: NemotronHCheckpointOptions,
    ) -> Result<NemotronHCheckpointContract, ConfigError> {
        self.validate()?;
        let dimensions = Dimensions::try_from(self)?;
        // Validation proved the count fits the artifact limit.
        let mut expected = Vec::with_capacity(self.checkpoint_tensor_count().unwrap_or(0));
        let mut mappings = MappingPlan::new();
        add_mapped(
            &mut expected,
            &mut mappings,
            "backbone.embeddings.weight",
            "model.embed_tokens.weight",
            vec![dimensions.vocab, dimensions.hidden],
        );
        for (layer_index, kind) in self.layers_block_type.iter().copied().enumerate() {
            let source = format!("backbone.layers.{layer_index}");
            let target = format!("model.layers.{layer_index}");
            add_mapped(
                &mut expected,
                &mut mappings,
                &format!("{source}.norm.weight"),
                &format!("{target}.norm.weight"),
                vec![dimensions.hidden],
            );
            match kind {
                NemotronHBlockType::LinearAttention => add_mamba(
                    &mut expected,
                    &mut mappings,
                    &format!("{source}.mixer"),
                    &format!("{target}.mamba"),
                    dimensions,
                    self.use_bias,
                    self.use_conv_bias,
                ),
                NemotronHBlockType::FullAttention => add_attention(
                    &mut expected,
                    &mut mappings,
                    &format!("{source}.mixer"),
                    &format!("{target}.attention"),
                    dimensions,
                    self.attention_bias,
                ),
                NemotronHBlockType::Mlp => add_dense(
                    &mut expected,
                    &mut mappings,
                    &format!("{source}.mixer"),
                    &format!("{target}.mlp"),
                    dimensions.hidden,
                    dimensions.intermediate,
                    self.mlp_bias,
                ),
                NemotronHBlockType::Moe => add_moe(
                    &mut expected,
                    &mut mappings,
                    &format!("{source}.mixer"),
                    &format!("{target}.moe"),
                    dimensions,
                    self,
                ),
            }
        }
        add_mapped(
            &mut expected,
            &mut mappings,
            "backbone.norm_f.weight",
            "model.norm.weight",
            vec![dimensions.hidden],
        );
        expected.push(ExpectedTensor::new(
            "lm_head.weight",
            vec![dimensions.vocab, dimensions.hidden],
        ));
        if self.tie_word_embeddings {
            mappings.alias("model.embed_tokens.weight", "lm_head.weight");
        } else {
            mappings.map("lm_head.weight", "lm_head.weight");
        }
        if self.num_nextn_predict_layers > 0 {
            add_mtp(&mut expected, &mut mappings, dimensions, self)?;
        }
        let total_size_policy = options.total_size_policy();
        Ok(NemotronHCheckpointContract {
            expected,
            mappings,
            total_size_policy,
        })
    }
}

/// Immutable NVIDIA repository whose index contains the reviewed overstatement.
const LIGHTNING_REPOSITORY: &str = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16";
/// Immutable checkpoint revision whose exact control bytes are reviewed.
const LIGHTNING_REVISION: &str = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9";
/// Exact byte length of the pinned raw `config.json`.
const LIGHTNING_CONFIG_BYTES: u64 = 2_352;
/// SHA-256 over the exact pinned raw `config.json`.
const LIGHTNING_CONFIG_SHA256: &str =
    "a3827a0f5e311547b40943dc081e3ff2f8a277466e8c1a3df2291e8db8a7617c";
/// Exact byte length of the pinned raw shard index.
const LIGHTNING_INDEX_BYTES: u64 = 612_207;
/// SHA-256 over the exact pinned raw shard index.
const LIGHTNING_INDEX_SHA256: &str =
    "67f21da80ce245a3e24967f54eef3fa10e67a63eba16ef19a2d0569f06103f50";
/// Physical tensor bytes proven by all fourteen official SafeTensors headers.
const LIGHTNING_PHYSICAL_TENSOR_BYTES: u64 = 65_826_538_624;
/// Defective total serialized by the pinned official shard index.
const LIGHTNING_DECLARED_TOTAL_SIZE: u64 = 65_842_365_568;
/// MoE layer indexes whose base router matrices were counted twice upstream.
const LIGHTNING_BASE_ROUTER_LAYERS: &[usize] = &[
    1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51,
];
/// MTP router that is physical and required but does not contribute to the defect.
const LIGHTNING_MTP_ROUTER: &str = "mtp.layers.1.mixer.gate.weight";

/// Builds the only nonstandard index-accounting policy owned by Nemotron-H.
fn lightning_total_size_policy(
    provenance: &NemotronHCheckpointProvenance,
) -> PinnedIndexTotalSizePolicy {
    let router =
        |name: String| PinnedAccountingTensor::new(name, TensorDType::BF16, vec![128, 2_688]);
    PinnedIndexTotalSizePolicy {
        supplied_repository: provenance.repository.clone(),
        supplied_revision: provenance.revision.clone(),
        expected_repository: LIGHTNING_REPOSITORY.into(),
        expected_revision: LIGHTNING_REVISION.into(),
        config: PinnedControlFile::new(
            "config.json",
            LIGHTNING_CONFIG_BYTES,
            LIGHTNING_CONFIG_SHA256,
        ),
        index: PinnedControlFile::new(
            "model.safetensors.index.json",
            LIGHTNING_INDEX_BYTES,
            LIGHTNING_INDEX_SHA256,
        ),
        expected_physical_tensor_bytes: LIGHTNING_PHYSICAL_TENSOR_BYTES,
        expected_declared_total_size: LIGHTNING_DECLARED_TOTAL_SIZE,
        duplicated_tensor_selector: DecimalLayerTensorSelector::new(
            "backbone.layers.",
            ".mixer.gate.weight",
        ),
        duplicated_tensors: LIGHTNING_BASE_ROUTER_LAYERS
            .iter()
            .map(|layer| router(format!("backbone.layers.{layer}.mixer.gate.weight")))
            .collect(),
        excluded_tensors: vec![router(LIGHTNING_MTP_ROUTER.into())],
    }
}

mod dimensions; // Verified fused-width arithmetic of the tensor contract.

use dimensions::{DimensionInputs, Dimensions, checkpoint_dimensions};

impl TryFrom<&NemotronHConfig> for Dimensions {
    /// Contextual dimension sum or product failure.
    type Error = ConfigError;

    /// Computes every contract width with the verified [`checkpoint_dimensions`].
    fn try_from(config: &NemotronHConfig) -> Result<Self, Self::Error> {
        checkpoint_dimensions(DimensionInputs {
            vocab: config.vocab_size,
            hidden: config.hidden_size,
            intermediate: config.intermediate_size,
            attention_heads: config.num_attention_heads,
            key_value_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            mamba_heads: config.mamba_num_heads,
            mamba_head_dim: config.mamba_head_dim,
            groups: config.n_groups,
            state_size: config.ssm_state_size,
            conv_kernel: config.conv_kernel,
            routed_experts: config.n_routed_experts,
            moe_intermediate: config.moe_intermediate_size,
            shared_intermediate: config.moe_shared_expert_intermediate_size,
            latent: config.moe_latent_size,
        })
        .map_err(|error| ConfigError::new(FAMILY, error.field(), error.reason()))
    }
}

/// Adds one Mamba2 block's fused projections, convolution, scalars, and norm.
#[allow(clippy::too_many_arguments)]
fn add_mamba(
    expected: &mut Vec<ExpectedTensor>,
    mappings: &mut MappingPlan,
    source: &str,
    target: &str,
    dimensions: Dimensions,
    projection_bias: bool,
    convolution_bias: bool,
) {
    for (name, shape) in [
        (
            "in_proj.weight",
            vec![dimensions.mamba_projection, dimensions.hidden],
        ),
        (
            "conv1d.weight",
            vec![dimensions.mamba_convolution, 1, dimensions.mamba_kernel],
        ),
        ("dt_bias", vec![dimensions.mamba_heads]),
        ("A_log", vec![dimensions.mamba_heads]),
        ("D", vec![dimensions.mamba_heads]),
        ("norm.weight", vec![dimensions.mamba_intermediate]),
        (
            "out_proj.weight",
            vec![dimensions.hidden, dimensions.mamba_intermediate],
        ),
    ] {
        let internal = match name {
            "A_log" => "a_log",
            "D" => "d",
            other => other,
        };
        add_mapped(
            expected,
            mappings,
            &format!("{source}.{name}"),
            &format!("{target}.{internal}"),
            shape,
        );
    }
    if projection_bias {
        for (name, shape) in [
            ("in_proj.bias", vec![dimensions.mamba_projection]),
            ("out_proj.bias", vec![dimensions.hidden]),
        ] {
            add_mapped(
                expected,
                mappings,
                &format!("{source}.{name}"),
                &format!("{target}.{name}"),
                shape,
            );
        }
    }
    if convolution_bias {
        add_mapped(
            expected,
            mappings,
            &format!("{source}.conv1d.bias"),
            &format!("{target}.conv1d.bias"),
            vec![dimensions.mamba_convolution],
        );
    }
}

/// Adds one bias-configurable grouped-query attention block.
fn add_attention(
    expected: &mut Vec<ExpectedTensor>,
    mappings: &mut MappingPlan,
    source: &str,
    target: &str,
    dimensions: Dimensions,
    bias: bool,
) {
    for (name, shape) in [
        (
            "q_proj.weight",
            vec![dimensions.attention_query, dimensions.hidden],
        ),
        (
            "k_proj.weight",
            vec![dimensions.attention_kv, dimensions.hidden],
        ),
        (
            "v_proj.weight",
            vec![dimensions.attention_kv, dimensions.hidden],
        ),
        (
            "o_proj.weight",
            vec![dimensions.hidden, dimensions.attention_query],
        ),
    ] {
        add_mapped(
            expected,
            mappings,
            &format!("{source}.{name}"),
            &format!("{target}.{name}"),
            shape,
        );
    }
    if bias {
        for (name, shape) in [
            ("q_proj.bias", vec![dimensions.attention_query]),
            ("k_proj.bias", vec![dimensions.attention_kv]),
            ("v_proj.bias", vec![dimensions.attention_kv]),
            ("o_proj.bias", vec![dimensions.hidden]),
        ] {
            add_mapped(
                expected,
                mappings,
                &format!("{source}.{name}"),
                &format!("{target}.{name}"),
                shape,
            );
        }
    }
}

/// Adds one ordinary non-gated two-projection MLP.
fn add_dense(
    expected: &mut Vec<ExpectedTensor>,
    mappings: &mut MappingPlan,
    source: &str,
    target: &str,
    hidden: u64,
    intermediate: u64,
    bias: bool,
) {
    for (name, shape) in [
        ("up_proj.weight", vec![intermediate, hidden]),
        ("down_proj.weight", vec![hidden, intermediate]),
    ] {
        add_mapped(
            expected,
            mappings,
            &format!("{source}.{name}"),
            &format!("{target}.{name}"),
            shape,
        );
    }
    if bias {
        for (name, shape) in [
            ("up_proj.bias", vec![intermediate]),
            ("down_proj.bias", vec![hidden]),
        ] {
            add_mapped(
                expected,
                mappings,
                &format!("{source}.{name}"),
                &format!("{target}.{name}"),
                shape,
            );
        }
    }
}

/// Adds correction-biased router, independent experts, latent maps, and shared expert.
fn add_moe(
    expected: &mut Vec<ExpectedTensor>,
    mappings: &mut MappingPlan,
    source: &str,
    target: &str,
    dimensions: Dimensions,
    config: &NemotronHConfig,
) {
    add_mapped(
        expected,
        mappings,
        &format!("{source}.gate.weight"),
        &format!("{target}.router.weight"),
        vec![dimensions.routed_experts, dimensions.hidden],
    );
    let correction_source = format!("{source}.gate.e_score_correction_bias");
    let correction_target = format!("{target}.correction_bias");
    expected.push(
        ExpectedTensor::new(&correction_target, vec![dimensions.routed_experts])
            .with_dtype(TensorDType::F32),
    );
    mappings.map(correction_source, correction_target);
    for expert in 0..config.n_routed_experts {
        add_dense(
            expected,
            mappings,
            &format!("{source}.experts.{expert}"),
            &format!("{target}.routed.{expert}"),
            dimensions.expert_input,
            dimensions.moe_intermediate,
            config.mlp_bias,
        );
    }
    add_dense(
        expected,
        mappings,
        &format!("{source}.shared_experts"),
        &format!("{target}.shared"),
        dimensions.hidden,
        dimensions.shared_intermediate,
        config.mlp_bias,
    );
    if config.moe_latent_size.is_some() {
        for (name, shape) in [
            (
                "fc1_latent_proj.weight",
                vec![dimensions.expert_input, dimensions.hidden],
            ),
            (
                "fc2_latent_proj.weight",
                vec![dimensions.hidden, dimensions.expert_input],
            ),
        ] {
            add_mapped(
                expected,
                mappings,
                &format!("{source}.{name}"),
                &format!("{target}.{name}"),
                shape,
            );
        }
        if config.mlp_bias {
            for (name, shape) in [
                ("fc1_latent_proj.bias", vec![dimensions.expert_input]),
                ("fc2_latent_proj.bias", vec![dimensions.hidden]),
            ] {
                add_mapped(
                    expected,
                    mappings,
                    &format!("{source}.{name}"),
                    &format!("{target}.{name}"),
                    shape,
                );
            }
        }
    }
}

/// Adds Lightning's complete 270-tensor single-stage MTP body.
fn add_mtp(
    expected: &mut Vec<ExpectedTensor>,
    mappings: &mut MappingPlan,
    dimensions: Dimensions,
    config: &NemotronHConfig,
) -> Result<(), ConfigError> {
    if config.num_nextn_predict_layers != 1
        || config.mtp_layers_block_type
            != [NemotronHBlockType::FullAttention, NemotronHBlockType::Moe]
    {
        return Err(ConfigError::new(
            FAMILY,
            "mtp_layers_block_type",
            "v1 checkpoint loading supports one [attention, moe] Lightning MTP stage",
        ));
    }
    let double_hidden = dimensions.double_hidden.ok_or_else(|| {
        ConfigError::new(FAMILY, "hidden_size", "dimension product overflows u64")
    })?;
    for (source, target) in [
        (
            "mtp.layers.0.enorm.weight",
            "next_token_head.embedding_norm.weight",
        ),
        (
            "mtp.layers.0.hnorm.weight",
            "next_token_head.hidden_norm.weight",
        ),
        (
            "mtp.layers.0.norm.weight",
            "next_token_head.attention_norm.weight",
        ),
        (
            "mtp.layers.1.norm.weight",
            "next_token_head.moe_norm.weight",
        ),
        (
            "mtp.layers.1.final_layernorm.weight",
            "next_token_head.final_layer_norm.weight",
        ),
    ] {
        add_mapped(expected, mappings, source, target, vec![dimensions.hidden]);
    }
    add_mapped(
        expected,
        mappings,
        "mtp.layers.0.eh_proj.weight",
        "next_token_head.eh_proj.weight",
        vec![dimensions.hidden, double_hidden],
    );
    add_attention(
        expected,
        mappings,
        "mtp.layers.0.mixer",
        "next_token_head.attention",
        dimensions,
        config.attention_bias,
    );
    add_moe(
        expected,
        mappings,
        "mtp.layers.1.mixer",
        "next_token_head.moe",
        dimensions,
        config,
    );
    Ok(())
}

/// Adds one dtype-generic source-to-target mapping.
fn add_mapped(
    expected: &mut Vec<ExpectedTensor>,
    mappings: &mut MappingPlan,
    source: &str,
    target: &str,
    shape: Vec<u64>,
) {
    expected.push(ExpectedTensor::new(target, shape));
    mappings.map(source, target);
}

#[cfg(test)]
#[path = "checkpoint_tests.rs"]
mod tests;
