//! Multi-head latent attention (MLA) projection and mixing kernels.
//!
//! Ordinary multi-head attention caches one key and one value vector per head
//! and token. MLA instead learns a low-rank latent `c_t in R^r` and a single
//! rotary key `k^R_t in R^d_r`. The up-projection can be partitioned per head
//! as `W^K_h in R^(d_n x r)` and `W^V_h in R^(d_v x r)`. Reference prefill
//! expands `k^C_{t,h} = W^K_h c_t` and `v_{t,h} = W^V_h c_t` before ordinary
//! attention. Absorbed decode uses associativity instead:
//!
//! `q^C_h (W^K_h c_t) = (q^C_h W^K_h) c_t`
//!
//! `sum_t p_t (W^V_h c_t) = W^V_h (sum_t p_t c_t)`.
//!
//! Consequently decode never materializes historical per-head keys or values.
//! After absorption every head attends to the *same* cached latents and shared
//! rotary key (multi-query form), so heads fold into the rows of one GEMM per
//! step: the content logits and the latent aggregation each read the `r`
//! cached latent scalars per token once, and the rotary logits read the `d_r`
//! rotary scalars once, independent of the head count. Only the per-head
//! factors `W^K_h` and `W^V_h` remain head-specific. Both paths
//! share the same parameters and are numerically equivalent up to
//! floating-point reassociation.
//!
//! Configuration fields keep the checkpoint vocabulary: `num_heads` is the
//! query-head count, `qk_nope_head_dim`/`qk_rope_head_dim` are the content and
//! rotary widths, `kv_lora_rank`/`q_lora_rank` the latent ranks `r`, and
//! `softmax_scale` the explicit score scale.
//!
//! Latents use `[batch, token, rank]`; content queries use
//! `[batch, head, query_token, content_channel]`, and the shared rotary key has one
//! head. Projection components share dtype/device; explicit exclusion masks hide padded
//! rows. Scores and probabilities of F16 and BF16 components are formed in F32, as
//! PyTorch's `scaled_dot_product_attention` forms them: F16 cannot hold a product
//! `q . k` above 65,504, and BF16 keeps eight bits of it. The reference path then rounds
//! once, to the contexts; the absorbed path also rounds `q^C_h W^K_h` and
//! `sum_t p_t c_t`.
//!
//! # Hooks
//!
//! Both paths compute scores, probabilities, and one context per head, so both emit every
//! attention point ([`MultiLatentAttention::activation_points`]). Absorbed decode forms no
//! keys and values; an action that reads them gets those of the pass's own tokens, which
//! are expanded for it, and the step stays absorbed. An action that *changes* a key or a
//! value, or what one key or value head reads, asks for something no latent expresses. Such
//! a call uses the expanded keys and values in the reference equations. The private
//! `expansion` module has the equations for single heads.
//!
//! # Bounded reference attention
//!
//! The reference path materializes one `[batch, head, query, key]` score plane,
//! so a single long prefill grows quadratically. `PositionalVisibility` (crate-private) describes
//! causal and padding visibility from token positions instead of a materialized
//! mask, which lets the reference path evaluate synchronized query chunks under
//! an [`AttentionExecutionPolicy`]: every chunk still sees its complete causal
//! key prefix (an exact storage bound, not an approximation), and keys past the
//! chunk's last visible position are never scored. A request for the scores or the
//! probabilities evaluates one complete plane instead.

mod expansion;
mod geometry;

use core::ops::Range;

use burn::{
    module::Module,
    nn::{LinearConfig, LinearLayout},
    tensor::{Bool, DType, Int, Tensor, backend::Backend},
};

use crate::{
    Error, Result,
    attention::{
        AttentionExecutionPolicy, AttentionPrecisionMode, bottom_right_causal_mask,
        causal_mask_needed, eager_probabilities, emit_probabilities,
        heads::{emit_head_inputs, emit_head_outputs},
        union_exclusions, widened,
    },
    intervention::{AttentionPoints, Axis, Hooks, PointInfo},
    layout,
    normalization::{RmsNorm, RmsNormConfig},
    operations,
    position::{
        RopeConfig, RotaryAngles, apply_rotary, apply_rotary_to, interleaved_to_split_half,
        rotary_angles,
    },
    projection::{LowRank, Projection, ProjectionRef},
};
pub use expansion::MlaHeadChanges;
pub(crate) use expansion::{EmittedProjection, ExpandedKeys, MlaHistory};
use geometry::{
    MlaAxis, MlaAxisFault, MlaHeads, MlaMatrix, MlaWidthFault, MlaWidths, VisibilityFault,
    broadcasts_over, chunk_key_end, compressed_width, expanded_width, mla_axis_fault, mla_widths,
    projection_matches, qk_head_width, saturating_window, suffix_key_limits, visibility_fault,
};

/// Shape-bearing configuration for one multi-head latent-attention layer.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MultiLatentAttentionConfig {
    /// Residual-stream width accepted and returned by the layer.
    pub hidden_size: usize,
    /// Number of expanded attention heads.
    pub num_heads: usize,
    /// Per-head content query/key width not transformed by RoPE.
    pub qk_nope_head_dim: usize,
    /// Per-head rotary query/key width.
    pub qk_rope_head_dim: usize,
    /// Per-head value width.
    pub value_head_dim: usize,
    /// Width of the cached key/value latent.
    pub kv_lora_rank: usize,
    /// Optional query low-rank bottleneck; absence selects one direct projection.
    pub q_lora_rank: Option<usize>,
    /// RMS epsilon for normalized query and key/value latents.
    pub rms_norm_epsilon: f64,
    /// Whether the first-stage latent projections and output projection use bias.
    pub bias: bool,
    /// Scalar applied to content-plus-rotary attention logits.
    pub softmax_scale: f64,
}

impl MultiLatentAttentionConfig {
    /// Creates an MLA configuration with the standard inverse-root Q/K scale.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        hidden_size: usize,
        num_heads: usize,
        qk_nope_head_dim: usize,
        qk_rope_head_dim: usize,
        value_head_dim: usize,
        kv_lora_rank: usize,
        q_lora_rank: Option<usize>,
    ) -> Self {
        let qk_head_dim = qk_nope_head_dim.saturating_add(qk_rope_head_dim);
        Self {
            hidden_size,
            num_heads,
            qk_nope_head_dim,
            qk_rope_head_dim,
            value_head_dim,
            kv_lora_rank,
            q_lora_rank,
            rms_norm_epsilon: 1e-6,
            bias: false,
            softmax_scale: (qk_head_dim as f64).sqrt().recip(),
        }
    }

    /// Returns the full per-head query/key width.
    ///
    /// Computed by the Verus-verified `qk_head_width`, shared with validation.
    pub fn qk_head_dim(&self) -> Result<usize> {
        qk_head_width(self.qk_nope_head_dim, self.qk_rope_head_dim).map_err(mla_width_error)
    }

    /// Returns the width emitted by the joint KV-A projection.
    ///
    /// Computed by the Verus-verified `compressed_width`, shared with validation.
    pub fn compressed_projection_width(&self) -> Result<usize> {
        compressed_width(self.kv_lora_rank, self.qk_rope_head_dim).map_err(mla_width_error)
    }

    /// Returns the width emitted by the KV-B expansion projection.
    ///
    /// Computed by the Verus-verified `expanded_width`, shared with validation.
    pub fn expanded_kv_width(&self) -> Result<usize> {
        expanded_width(self.num_heads, self.qk_nope_head_dim, self.value_head_dim)
            .map_err(mla_width_error)
    }

    /// Validates projection extents, matrix element counts, and numerical invariants.
    ///
    /// Checks matrix products before Burn's lazy parameters can defer an overflow
    /// to their first materialization. Valid geometry does not guarantee sufficient
    /// backend memory for the requested tensors. The integer checks are the
    /// Verus-verified `mla_axis_fault` and `mla_widths` (`verus/mla.rs`): success
    /// implies exact widths and representable element counts for every projection.
    pub fn validate(&self) -> Result<()> {
        self.validated_widths().map(|_| ())
    }

    /// Validates the configuration and returns the verified projection widths.
    ///
    /// The checks and their order are those documented on [`Self::validate`];
    /// [`Self::init`] allocates every projection from the returned widths.
    fn validated_widths(&self) -> Result<MlaWidths> {
        if let Some(fault) = mla_axis_fault(
            self.hidden_size,
            self.num_heads,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.value_head_dim,
            self.kv_lora_rank,
            self.q_lora_rank,
        ) {
            return Err(match fault {
                MlaAxisFault::Zero(axis) => {
                    let field = match axis {
                        MlaAxis::HiddenSize => "hidden_size",
                        MlaAxis::NumHeads => "num_heads",
                        MlaAxis::QkNopeHeadDim => "qk_nope_head_dim",
                        MlaAxis::QkRopeHeadDim => "qk_rope_head_dim",
                        MlaAxis::ValueHeadDim => "value_head_dim",
                        MlaAxis::KvLoraRank => "kv_lora_rank",
                    };
                    Error::configuration(format!("mla.{field}"), "must be non-zero")
                }
                MlaAxisFault::OddRotary => Error::configuration(
                    "mla.qk_rope_head_dim",
                    "must be even because RoPE rotates channel pairs",
                ),
                MlaAxisFault::ZeroQueryRank => {
                    Error::configuration("mla.q_lora_rank", "must be non-zero when present")
                }
            });
        }
        if !self.rms_norm_epsilon.is_finite() || self.rms_norm_epsilon <= 0.0 {
            return Err(Error::configuration(
                "mla.rms_norm_epsilon",
                "must be finite and positive",
            ));
        }
        if !self.softmax_scale.is_finite() || self.softmax_scale <= 0.0 {
            return Err(Error::configuration(
                "mla.softmax_scale",
                "must be finite and positive",
            ));
        }
        // Burn parameters initialize lazily. Reject impossible widths and matrix
        // element counts here, rather than overflowing when tensors are first read.
        mla_widths(
            self.hidden_size,
            self.num_heads,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.value_head_dim,
            self.kv_lora_rank,
            self.q_lora_rank,
        )
        .map_err(mla_width_error)
    }

    /// Allocates all MLA projections in checkpoint-native column layout.
    ///
    /// Every projection width comes from the verified widths of validation.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Result<MultiLatentAttention<B>> {
        let widths = self.validated_widths()?;
        let query_width = widths.query_width;
        let projection = |input, output, bias| {
            operations::init_linear(
                &LinearConfig::new(input, output)
                    .with_bias(bias)
                    .with_layout(LinearLayout::Col),
                device,
            )
        };
        let (q_proj, q_a_proj, q_a_layernorm, q_b_proj) = match self.q_lora_rank {
            None => (
                Some(projection(self.hidden_size, query_width, false)),
                None,
                None,
                None,
            ),
            Some(rank) => (
                None,
                Some(projection(self.hidden_size, rank, self.bias)),
                Some(
                    RmsNormConfig::new(rank)
                        .with_epsilon(self.rms_norm_epsilon)
                        .with_round_before_scale(true)
                        .init(device)?,
                ),
                Some(projection(rank, query_width, false)),
            ),
        };
        Ok(MultiLatentAttention {
            q_proj,
            q_a_proj,
            q_a_layernorm,
            q_b_proj,
            kv_a_proj_with_mqa: projection(self.hidden_size, widths.compressed_width, self.bias),
            kv_a_layernorm: RmsNormConfig::new(self.kv_lora_rank)
                .with_epsilon(self.rms_norm_epsilon)
                .with_round_before_scale(true)
                .init(device)?,
            kv_b_proj: projection(self.kv_lora_rank, widths.expanded_width, false),
            o_proj: projection(widths.value_width, self.hidden_size, self.bias),
            config: self.clone(),
        })
    }
}

/// Projected current-token components retained before attention mixing.
#[derive(Clone, Debug)]
pub struct MlaProjection<B: Backend> {
    /// Per-head query channels whose dot products use compressed content keys.
    pub query_content: Tensor<B, 4>,
    /// Per-head positional query channels `[batch, head, query, rotary]` in
    /// split-half layout. Unrotated after [`MultiLatentAttention::project`];
    /// rotated once [`MlaProjection::with_rotary`] has been applied.
    pub query_rotary: Tensor<B, 4>,
    /// Normalized token latent `[batch, key, rank]` persisted in the decode cache.
    pub normalized_latent: Tensor<B, 3>,
    /// Single shared positional key `[batch, 1, key, rotary]` in split-half layout.
    ///
    /// Despite its historical name, this key is *unrotated* after
    /// [`MultiLatentAttention::project`] and rotated only once
    /// [`MlaProjection::with_rotary`] has been applied.
    pub rotated_key: Tensor<B, 4>,
    /// What edited head inputs change in the keys and values of single heads.
    ///
    /// Empty unless an action changed what one head reads. A projection that is
    /// assembled by hand uses [`MlaHeadChanges::default`].
    pub head_changes: MlaHeadChanges<B>,
}

impl<B: Backend> MlaProjection<B> {
    /// Rotates the positional channels using independent query and source positions.
    ///
    /// This supports cross-attention with different query and source lengths.
    /// Omitting this operation gives ordinary unrotated attention; an additive
    /// relative-position bias can instead be supplied to attention. Content
    /// channels and the compressed KV latent are unchanged. The keys' positional
    /// changes in [`Self::head_changes`] rotate with the shared key.
    pub fn with_rotary(
        mut self,
        query_positions: Tensor<B, 2, Int>,
        key_positions: Tensor<B, 2, Int>,
        rope: RopeConfig,
        evaluated_context: usize,
    ) -> Result<Self> {
        let query_angles = rotary_angles(rope, query_positions, evaluated_context)?;
        let key_angles = rotary_angles(rope, key_positions, evaluated_context)?;
        self.query_rotary = apply_rotary_to(self.query_rotary, &query_angles)?;
        self.rotated_key = apply_rotary_to(self.rotated_key, &key_angles)?;
        self.head_changes = self.head_changes.rotated(&key_angles)?;
        Ok(self)
    }

    /// Rotates queries and keys of the same tokens with one table, in one joint pass.
    ///
    /// # Errors
    ///
    /// Returns a shape error for tables of other tokens or another rotary width.
    pub(crate) fn with_angles(mut self, angles: &RotaryAngles<B>) -> Result<Self> {
        (self.query_rotary, self.rotated_key) =
            apply_rotary(self.query_rotary, self.rotated_key, angles)?;
        self.head_changes = self.head_changes.rotated(angles)?;
        Ok(self)
    }

    /// Joins the channels of the queries, `[batch, head, query, content + rotary]`.
    fn query(&self) -> Tensor<B, 4> {
        Tensor::cat(
            vec![self.query_content.clone(), self.query_rotary.clone()],
            3,
        )
    }
}

/// Trainable multi-head latent-attention module.
#[derive(Module, Debug)]
pub struct MultiLatentAttention<B: Backend> {
    /// Direct query projection used when `q_lora_rank` is absent.
    pub q_proj: Option<Projection<B>>,
    /// Query down-projection used by low-rank-query checkpoints.
    pub q_a_proj: Option<Projection<B>>,
    /// Normalization applied between the two query projections.
    pub q_a_layernorm: Option<RmsNorm<B>>,
    /// Query up-projection used by low-rank-query checkpoints.
    pub q_b_proj: Option<Projection<B>>,
    /// Joint KV-latent and shared rotary-key projection.
    pub kv_a_proj_with_mqa: Projection<B>,
    /// Normalization applied to the cacheable KV latent.
    pub kv_a_layernorm: RmsNorm<B>,
    /// Expansion into per-head content keys and values.
    pub kv_b_proj: Projection<B>,
    /// Projection from concatenated per-head values to the residual stream.
    pub o_proj: Projection<B>,
    /// Validated shape metadata excluded from parameter records.
    #[module(skip)]
    pub config: MultiLatentAttentionConfig,
}

impl<B: Backend> MultiLatentAttention<B> {
    /// Projects self-attention without applying a positional transformation.
    pub fn project_self(&self, hidden: Tensor<B, 3>) -> Result<MlaProjection<B>> {
        self.project(hidden.clone(), hidden)
    }

    /// Projects independent query and key/value source states.
    ///
    /// Both inputs have the configured residual width; source and query lengths
    /// may differ. The returned compressed latent is normalized before K/V
    /// expansion. Positional channels use split-half layout but remain unrotated;
    /// apply [`MlaProjection::with_rotary`] or edit the projection explicitly.
    pub fn project(
        &self,
        query_hidden: Tensor<B, 3>,
        key_value_hidden: Tensor<B, 3>,
    ) -> Result<MlaProjection<B>> {
        self.project_with_hooks(
            query_hidden,
            key_value_hidden,
            crate::intervention::Layer::decoder(0).self_attention(),
            &mut Hooks::new(),
        )
    }

    /// Projects states and emits what every head reads and the optional query bottleneck.
    ///
    /// Run this inside the same [`Hooks::run`] scope as [`Self::attend_with_hooks`].
    /// It emits [`AttentionPoints::query_input`], [`AttentionPoints::key_input`], and
    /// [`AttentionPoints::value_input`], and then [`AttentionPoints::query_latent`],
    /// before the query up-projection. The KV latent belongs to attention, immediately
    /// before K/V expansion.
    ///
    /// Every head reads the same state, so the three inputs repeat it. The latents
    /// belong to all heads: an edited input changes the queries, the keys, or the
    /// values of its head, as if this head had computed latents of its own, and leaves
    /// [`MlaProjection::normalized_latent`] as it is. The changes of keys and values
    /// are in [`MlaProjection::head_changes`]. Unedited heads and tokens keep their
    /// numbers bit for bit.
    pub fn project_with_hooks(
        &self,
        query_hidden: Tensor<B, 3>,
        key_value_hidden: Tensor<B, 3>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<MlaProjection<B>> {
        let [batch, query_sequence, query_width] = query_hidden.dims();
        let [key_batch, key_sequence, key_width] = key_value_hidden.dims();
        if batch == 0 || query_sequence == 0 || query_width != self.config.hidden_size {
            return Err(Error::shape(
                "mla.query_input",
                format!("[batch>0, query>0, {}]", self.config.hidden_size),
                format!("{:?}", query_hidden.dims()),
            ));
        }
        if key_batch != batch || key_sequence == 0 || key_width != self.config.hidden_size {
            return Err(Error::shape(
                "mla.key_value_input",
                format!("[{batch}, key>0, {}]", self.config.hidden_size),
                format!("{:?}", key_value_hidden.dims()),
            ));
        }
        if query_hidden.dtype() != key_value_hidden.dtype()
            || query_hidden.device() != key_value_hidden.device()
        {
            return Err(Error::configuration(
                "mla.inputs",
                "query and source must share dtype and device",
            ));
        }
        let heads = self.config.num_heads;
        let mut head_inputs =
            |hidden: &Tensor<B, 3>, point| emit_head_inputs(hidden.clone(), heads, point, hooks);
        let query_inputs = head_inputs(&query_hidden, points.query_input())?;
        let key_inputs = head_inputs(&key_value_hidden, points.key_input())?;
        let value_inputs = head_inputs(&key_value_hidden, points.value_input())?;
        let query = self.project_queries(query_hidden, query_inputs, points, hooks)?;
        let query = layout::split_heads(query, heads);
        let query_content = query.clone().narrow(3, 0, self.config.qk_nope_head_dim);
        // Checkpoints interleave each rotary pair's real and imaginary parts;
        // the shared split-half rotation needs them in two contiguous halves.
        let query_rotary = interleaved_to_split_half(query.narrow(
            3,
            self.config.qk_nope_head_dim,
            self.config.qk_rope_head_dim,
        ))?;
        let compressed = operations::linear(key_value_hidden, &self.kv_a_proj_with_mqa)?;
        let normalized_latent =
            self.kv_a_layernorm
                .forward(compressed.clone().narrow(2, 0, self.config.kv_lora_rank));
        let rotary_key =
            compressed.narrow(2, self.config.kv_lora_rank, self.config.qk_rope_head_dim);
        let rotated_key = interleaved_to_split_half(layout::insert_axis(rotary_key, 1))?;
        Ok(MlaProjection {
            query_content,
            query_rotary,
            normalized_latent,
            rotated_key,
            head_changes: self.head_changes(key_inputs, value_inputs)?,
        })
    }

    /// Lists points emitted by projection followed by attention, in emission order.
    ///
    /// The latent has axes `[batch, source_token, latent_channel]`; it is emitted
    /// before expansion, so modifying it changes both expanded keys and values.
    /// Both paths support every point without a precision-mode switch, because
    /// both take the softmax of explicit scores. The entries state the head
    /// count and the widths.
    pub fn activation_points(&self, points: AttentionPoints) -> Vec<PointInfo> {
        let mut catalog = self.projection_points(points);
        catalog.extend(self.attention_points(points));
        catalog
    }

    /// Lists points visited by [`Self::project_with_hooks`] alone.
    ///
    /// They are what every head reads and, if the queries have a low-rank
    /// bottleneck, its latent. A direct query has no such point.
    pub fn projection_points(&self, points: AttentionPoints) -> Vec<PointInfo> {
        let hidden = self.config.hidden_size;
        let mut catalog: Vec<_> = [
            points.query_input(),
            points.key_input(),
            points.value_input(),
        ]
        .into_iter()
        .map(|point| self.sized(point.info(), Some(hidden)))
        .collect();
        if let Some(rank) = self.config.q_lora_rank {
            catalog.push(points.query_latent().with_channels(rank));
        }
        catalog
    }

    /// Lists points visited by [`Self::attend_with_hooks`] alone.
    pub fn attention_points(&self, points: AttentionPoints) -> Vec<PointInfo> {
        let config = &self.config;
        let matched = config.qk_nope_head_dim + config.qk_rope_head_dim;
        let sized = |point: PointInfo, width| self.sized(point, width);
        vec![
            points.kv_latent().with_channels(config.kv_lora_rank),
            sized(points.query().info(), Some(matched)),
            sized(points.key().info(), Some(matched)),
            sized(points.value().info(), Some(config.value_head_dim)),
            sized(points.scores().info(), None),
            sized(points.pattern().info(), None),
            sized(points.head_context().info(), Some(config.value_head_dim)),
            sized(points.head_output().info(), Some(config.hidden_size)),
        ]
    }

    /// States the head count and, for a point with channels, their number.
    fn sized(&self, point: PointInfo, channels: Option<usize>) -> PointInfo {
        let point = point.with_size(Axis::Head, self.config.num_heads);
        match channels {
            Some(channels) => point.with_size(Axis::Channel, channels),
            None => point,
        }
    }

    /// Evaluates stateless MLA, optionally excluding future query-to-key links.
    ///
    /// Query and source lengths may differ. `mask` uses `true == excluded` and
    /// has shape `[batch, head, query, key]`; bias may broadcast along any axis.
    /// Causal alignment is bottom-right, useful when queries form a key suffix.
    /// The graph expands K/V, forms scores and their softmax, and multiplies by V.
    /// It does all that in F32 for F16 and BF16 inputs, whose contexts it rounds once.
    /// Its score-plane memory is quadratic.
    pub fn attend(
        &self,
        projection: MlaProjection<B>,
        mask: Option<Tensor<B, 4, Bool>>,
        bias: Option<Tensor<B, 4>>,
        causal: bool,
    ) -> Result<Tensor<B, 3>> {
        self.attend_with_hooks(
            projection,
            mask,
            bias,
            causal,
            crate::intervention::Layer::decoder(0).self_attention(),
            &mut Hooks::new(),
        )
    }

    /// Evaluates MLA with edits to its compressed latent and attention tensors.
    ///
    /// Emit this operation inside the caller's [`Hooks::run`] scope. The latent
    /// callback runs before its K/V expansion. Q/K/V callbacks receive expanded
    /// heads (Q/K combine content and positional channels), including what an
    /// edited head input changed. Scores follow scaling and precede additive bias
    /// and exclusions. Pattern edits need not remain normalized; exclusions are
    /// restored before every subsequent capture. Head context precedes the output
    /// projection and has `value_head_dim` channels; what each head adds to the
    /// output follows it. Captures alone preserve this explicit reference graph.
    pub fn attend_with_hooks(
        &self,
        projection: MlaProjection<B>,
        mask: Option<Tensor<B, 4, Bool>>,
        bias: Option<Tensor<B, 4>>,
        causal: bool,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        self.validate_projection(&projection, mask.as_ref(), bias.as_ref())?;
        let [batch, heads, query_sequence, _] = projection.query_content.dims();
        let key_sequence = projection.normalized_latent.dims()[1];
        let emitted = self.emit_projection(projection, points, hooks)?;
        let keys = self.expanded(emitted.own_history())?;
        let query = emitted.projection.query();
        // One query row aligned with the final key sees every key, so causality
        // is a no-op there and needs no mask.
        // Verified (`causal_mask_needed`): `query_sequence >= 1` here, so this is `Q > 1`.
        let causal_mask = if causal_mask_needed(causal, query_sequence) {
            Some(bottom_right_causal_mask(
                batch,
                heads,
                query_sequence,
                key_sequence,
                &query.device(),
            )?)
        } else {
            None
        };
        let exclusion = union_exclusions(mask, causal_mask);
        let context =
            self.complete_contexts(query, keys, exclusion.as_ref(), bias, points, hooks)?;
        self.project_contexts(context, points, hooks)
    }

    /// Returns the keys and values of a history, expanding its latents if it has no others.
    fn expanded(&self, history: MlaHistory<B>) -> Result<ExpandedKeys<B>> {
        match history {
            MlaHistory::Latents { latents, rotary } => {
                self.expand_keys(latents, rotary, &MlaHeadChanges::default())
            }
            MlaHistory::Expanded(expanded) => Ok(expanded),
        }
    }

    /// Evaluates the head contexts on one complete score plane, whose scores and pattern it emits.
    ///
    /// F16 and BF16 operands are evaluated in F32, and only the contexts are rounded.
    ///
    /// `query` is `[batch, head, query, content + rotary]` and `exclusion`, if any,
    /// `[batch, head, query, key]` with `true == excluded`.
    fn complete_contexts(
        &self,
        query: Tensor<B, 4>,
        ExpandedKeys { keys, values }: ExpandedKeys<B>,
        exclusion: Option<&Tensor<B, 4, Bool>>,
        bias: Option<Tensor<B, 4>>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 4>> {
        let dtype = query.dtype();
        let scores =
            widened(query).matmul(widened(keys).swap_dims(2, 3)) * self.config.softmax_scale;
        let pattern = emit_probabilities(scores, exclusion, bias.map(widened), points, hooks)?;
        Ok(pattern.matmul(widened(values)).cast(dtype))
    }

    /// Emits the head contexts, projects them, and emits what every head adds to the output.
    ///
    /// `context` is `[batch, head, query, value]`; returns `[batch, query, hidden]`.
    fn project_contexts(
        &self,
        context: Tensor<B, 4>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let context = hooks.apply(points.head_context(), context)?;
        let output = operations::linear(layout::join_heads(context.clone()), &self.o_proj)?;
        emit_head_outputs(&self.o_proj, context, output, points.head_output(), hooks)
    }

    /// Checks latent/query geometry and shared device/dtype before MLA tensor operations.
    ///
    /// The score plane is `[batch, head, query_token, key_token]`; masks and biases must
    /// match it under the supported broadcast rules. Content and rotary widths remain
    /// separate so absorbed and expanded paths share the same validated contract.
    fn validate_projection(
        &self,
        projection: &MlaProjection<B>,
        mask: Option<&Tensor<B, 4, Bool>>,
        bias: Option<&Tensor<B, 4>>,
    ) -> Result<()> {
        let [batch, heads, queries, _] = projection.query_content.dims();
        let keys = projection.normalized_latent.dims()[1];
        let layout = MlaHeads {
            heads: self.config.num_heads,
            content: self.config.qk_nope_head_dim,
            rotary: self.config.qk_rope_head_dim,
            rank: self.config.kv_lora_rank,
        };
        // Verified: exactly the configured, non-empty component extents.
        if !projection_matches(
            layout,
            projection.query_content.dims(),
            projection.query_rotary.dims(),
            projection.normalized_latent.dims(),
            projection.rotated_key.dims(),
        ) {
            return Err(Error::shape(
                "mla.projection",
                "non-empty projections matching the configured head and latent geometry",
                format!(
                    "query={:?}, rotary_query={:?}, latent={:?}, rotary_key={:?}",
                    projection.query_content.dims(),
                    projection.query_rotary.dims(),
                    projection.normalized_latent.dims(),
                    projection.rotated_key.dims()
                ),
            ));
        }
        let shape = [batch, heads, queries, keys];
        let device = projection.query_content.device();
        let dtype = projection.query_content.dtype();
        if projection.query_rotary.device() != device
            || projection.normalized_latent.device() != device
            || projection.rotated_key.device() != device
            || projection.query_rotary.dtype() != dtype
            || projection.normalized_latent.dtype() != dtype
            || projection.rotated_key.dtype() != dtype
        {
            return Err(Error::configuration(
                "mla.projection",
                "all components must share dtype and device",
            ));
        }
        let changes = &projection.head_changes;
        for (name, change, width) in [
            ("content_key", &changes.content_key, layout.content),
            ("rotary_key", &changes.rotary_key, layout.rotary),
            ("value", &changes.value, self.config.value_head_dim),
        ] {
            let Some(change) = change else { continue };
            let expected = [batch, heads, keys, width];
            if change.dims() != expected || change.dtype() != DType::F32 {
                return Err(Error::shape(
                    "mla.head_changes",
                    format!("{name} {expected:?} in F32"),
                    format!("{:?} in {:?}", change.dims(), change.dtype()),
                ));
            }
            if change.device() != device {
                return Err(Error::configuration(
                    "mla.head_changes",
                    format!("{name} must share the query device"),
                ));
            }
        }
        if let Some(mask) = mask {
            if mask.dims() != shape {
                return Err(Error::shape(
                    "mla.attention_mask",
                    format!("{shape:?}"),
                    format!("{:?}", mask.dims()),
                ));
            }
            if mask.device() != device {
                return Err(Error::configuration(
                    "mla.attention_mask",
                    "mask must share the query device",
                ));
            }
        }
        if let Some(bias) = bias {
            if !broadcasts_over(bias.dims(), shape) {
                return Err(Error::shape(
                    "mla.attention_bias",
                    format!("broadcast-compatible with {shape:?}"),
                    format!("{:?}", bias.dims()),
                ));
            }
            if bias.device() != device || bias.dtype() != dtype {
                return Err(Error::configuration(
                    "mla.attention_bias",
                    "bias must share query dtype and device",
                ));
            }
        }
        Ok(())
    }

    /// Projects one self-attention segment and rotates its positional channels.
    ///
    /// Equivalent to [`Self::project`] followed by [`MlaProjection::with_rotary`]
    /// with identical query and key positions, but rotates both in one pass.
    /// Models build their tables once per forward and call
    /// [`Self::project_with_angles_and_hooks`]; this test convenience builds them per call.
    #[cfg(test)]
    pub(crate) fn project_rotary(
        &self,
        hidden: Tensor<B, 3>,
        positions: Tensor<B, 2, Int>,
        rope: RopeConfig,
        evaluated_context: usize,
    ) -> Result<MlaProjection<B>> {
        self.validate_self_input(&hidden)?;
        let [batch, sequence, _] = hidden.dims();
        if positions.dims() != [batch, sequence] {
            return Err(Error::shape(
                "mla.position_ids",
                format!("[{batch}, {sequence}]"),
                format!("{:?}", positions.dims()),
            ));
        }
        let angles = rotary_angles(rope, positions, evaluated_context)?;
        self.project_with_angles(hidden, &angles)
    }

    /// [`Self::project_with_angles_and_hooks`] without hooks.
    #[cfg(test)]
    pub(crate) fn project_with_angles(
        &self,
        hidden: Tensor<B, 3>,
        angles: &RotaryAngles<B>,
    ) -> Result<MlaProjection<B>> {
        self.project_with_angles_and_hooks(
            hidden,
            angles,
            crate::intervention::Layer::decoder(0).self_attention(),
            &mut Hooks::new(),
        )
    }

    /// Projects one self-attention segment and rotates it with precomputed tables.
    ///
    /// `angles` are `[batch, 1, sequence, rotary]` tables for the segment's
    /// positions. Every layer of a model shares one table per forward pass, so
    /// computing it once (and casting it once with [`RotaryAngles::to_dtype`])
    /// removes a frequency evaluation, an upload, and an outer product from
    /// each layer. The query rotary channels and the shared key rotate in one
    /// joint pass.
    ///
    /// Emits the points of [`Self::project_with_hooks`], which come before the
    /// rotation. Call it inside the caller's [`Hooks::run`] scope.
    ///
    /// # Errors
    ///
    /// Returns shape errors for the input and the tables, the errors of the
    /// projections, and those of the registered actions.
    pub(crate) fn project_with_angles_and_hooks(
        &self,
        hidden: Tensor<B, 3>,
        angles: &RotaryAngles<B>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<MlaProjection<B>> {
        self.validate_self_input(&hidden)?;
        // Self-attention projection shares `project`'s code; one joint rotation
        // then applies the same positions to the queries and the shared key.
        self.project_with_hooks(hidden.clone(), hidden, points, hooks)?
            .with_angles(angles)
    }

    /// Requires a non-empty `[batch, sequence, hidden_size]` self-attention input.
    fn validate_self_input(&self, hidden: &Tensor<B, 3>) -> Result<()> {
        let [batch, sequence, hidden_width] = hidden.dims();
        if batch == 0 || sequence == 0 || hidden_width != self.config.hidden_size {
            return Err(Error::shape(
                "mla.input",
                format!("[batch>0, sequence>0, {}]", self.config.hidden_size),
                format!("[{batch}, {sequence}, {hidden_width}]"),
            ));
        }
        Ok(())
    }

    /// Runs the reference path in synchronized query chunks bounded by `policy`.
    ///
    /// Mathematically identical to one complete plane with the mask of
    /// [`PositionalVisibility::exclusion`]: the expanded keys `[batch, head, key,
    /// qk]` and values are formed once, then query rows `rows` attend only to
    /// the key prefix `0..visibility.key_end(rows)` (keys beyond it are
    /// causally invisible to every row of the chunk), so each score, mask, and
    /// F32 softmax plane holds at most `batch * heads * rows * key_end`
    /// elements. Multi-chunk execution synchronizes the backend between chunks
    /// so dropped planes are reclaimed. On autodiff backends the tape retains
    /// every chunk anyway, so one unbounded call is evaluated instead (same
    /// values, no false bound; see [`AttentionExecutionPolicy::effective_on`]);
    /// this keeps training on long sequences working with the default policy.
    ///
    /// An action that reads or changes the scores or the pattern needs their
    /// complete plane, over every key of `history`. Otherwise the chunks stay, and
    /// hooks only learn the shape of the two planes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] for inconsistent history or visibility
    /// extents, [`Error::Configuration`] for a policy with a zero limit (on
    /// every backend), the policy's planning errors, a backend error when a
    /// chunk synchronization fails, and the errors of the registered actions.
    pub(crate) fn mix_unabsorbed(
        &self,
        projection: &MlaProjection<B>,
        history: MlaHistory<B>,
        visibility: &PositionalVisibility<B>,
        policy: AttentionExecutionPolicy,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let [batch, heads, query_sequence, _] = projection.query_content.dims();
        let key_sequence = self.validate_history(batch, &history)?;
        visibility.validate(batch, query_sequence, key_sequence)?;
        let keys = self.expanded(history)?;
        let query = projection.query();
        // Validating first keeps an invalid policy an error on every backend.
        policy.validate()?;
        let planes = [points.scores(), points.pattern()];
        let plane_dtype = AttentionPrecisionMode::BackendDefault.matrix_dtype(query.dtype());
        let context = if planes.iter().any(|point| hooks.needs_point(point.info())) {
            let exclusion = visibility.exclusion(batch, heads, 0..query_sequence, 0..key_sequence);
            self.complete_contexts(query, keys, Some(&exclusion), None, points, hooks)?
        } else {
            for point in planes {
                let shape = [batch, heads, query_sequence, key_sequence];
                hooks.skip_point(point, shape, plane_dtype, &query.device())?;
            }
            self.bounded_contexts(&query, &keys, visibility, policy)?
        };
        self.project_contexts(context, points, hooks)
    }

    /// Evaluates the head contexts of [`Self::mix_unabsorbed`] chunk by chunk.
    ///
    /// F16 and BF16 operands are evaluated in F32, and only the contexts are rounded. The
    /// keys and values are cast once for all chunks.
    fn bounded_contexts(
        &self,
        query: &Tensor<B, 4>,
        ExpandedKeys { keys, values }: &ExpandedKeys<B>,
        visibility: &PositionalVisibility<B>,
        policy: AttentionExecutionPolicy,
    ) -> Result<Tensor<B, 4>> {
        let [batch, heads, query_sequence, _] = query.dims();
        // An autodiff tape keeps every chunk's planes alive until backward, so
        // chunking would cost synchronizations without bounding memory; the
        // shared rule evaluates one unbounded call there.
        let device = query.device();
        let policy = policy.effective_on::<B>(&device);
        let plan = policy.plan(batch, heads, query_sequence, keys.dims()[2])?;
        let chunked = plan.chunk_count() > 1;
        let (keys, values) = (widened(keys.clone()), widened(values.clone()));
        let mut contexts = Vec::with_capacity(plan.chunk_count());
        for rows in plan.query_ranges() {
            let key_end = visibility.key_end(&rows);
            let exclusion = visibility.exclusion(batch, heads, rows.clone(), 0..key_end);
            let scores = widened(query.clone().narrow(2, rows.start, rows.len()))
                .matmul(keys.clone().narrow(2, 0, key_end).swap_dims(2, 3))
                * self.config.softmax_scale;
            let probabilities = eager_probabilities(scores, Some(&exclusion), None, None);
            let context = probabilities.matmul(values.clone().narrow(2, 0, key_end));
            contexts.push(context.cast(query.dtype()));
            if chunked {
                B::sync(&device).map_err(|error| {
                    Error::BackendCapability(format!(
                        "failed to synchronize a bounded MLA attention chunk: {error}"
                    ))
                })?;
                B::memory_cleanup(&device);
            }
        }
        Ok(Tensor::cat(contexts, 2))
    }

    /// Requires a history of this layer's widths and returns its number of keys.
    fn validate_history(&self, batch: usize, history: &MlaHistory<B>) -> Result<usize> {
        let config = &self.config;
        let (heads, rotary) = (config.num_heads, config.qk_rope_head_dim);
        let mismatch = |expected: String, actual: String| {
            Err(Error::shape("mla.unabsorbed_history", expected, actual))
        };
        match history {
            MlaHistory::Latents {
                latents,
                rotary: rotary_keys,
            } => {
                let [latent_batch, keys, rank] = latents.dims();
                if latent_batch != batch
                    || rank != config.kv_lora_rank
                    || rotary_keys.dims() != [batch, 1, keys, rotary]
                {
                    return mismatch(
                        format!(
                            "latents [{batch}, key_sequence, {}], rotary [{batch}, 1, key_sequence, {rotary}]",
                            config.kv_lora_rank
                        ),
                        format!(
                            "latents={:?}, rotary={:?}",
                            latents.dims(),
                            rotary_keys.dims()
                        ),
                    );
                }
                Ok(keys)
            }
            MlaHistory::Expanded(ExpandedKeys { keys, values }) => {
                let count = keys.dims()[2];
                let width = config.qk_nope_head_dim + rotary;
                if keys.dims() != [batch, heads, count, width]
                    || values.dims() != [batch, heads, count, config.value_head_dim]
                {
                    return mismatch(
                        format!(
                            "keys [{batch}, {heads}, key_sequence, {width}], values [{batch}, {heads}, key_sequence, {}]",
                            config.value_head_dim
                        ),
                        format!("keys={:?}, values={:?}", keys.dims(), values.dims()),
                    );
                }
                Ok(count)
            }
        }
    }

    /// Runs the absorbed path over compressed history without expanded K/V tensors.
    ///
    /// `all_latents` is `[batch, key, rank]` and `all_rotary_keys` is
    /// `[batch, 1, key, rotary]`. Heads fold into GEMM rows, so each cached
    /// scalar is read once per call regardless of the head count.
    ///
    /// Each head reads its own columns of `kv_b_proj`. Backends cannot cut a packed
    /// Q4/Q8 matrix that way, so it is unpacked for the duration of the call.
    ///
    /// The scores, the probabilities, the head contexts, and what every head adds to
    /// the output exist here as well and are emitted; the equations do not depend on
    /// whether an action reads them. Keys and values belong to
    /// [`Self::emit_projection`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] for a history, a mask, or an expansion weight that does
    /// not fit, and the errors of the registered actions.
    pub(crate) fn mix_absorbed(
        &self,
        projection: &MlaProjection<B>,
        all_latents: Tensor<B, 3>,
        all_rotary_keys: Tensor<B, 4>,
        mask: Option<Tensor<B, 4, Bool>>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let [batch, heads, query_sequence, content_width] = projection.query_content.dims();
        let [latent_batch, key_sequence, latent_width] = all_latents.dims();
        if latent_batch != batch
            || heads != self.config.num_heads
            || content_width != self.config.qk_nope_head_dim
            || latent_width != self.config.kv_lora_rank
            || all_rotary_keys.dims() != [batch, 1, key_sequence, self.config.qk_rope_head_dim]
        {
            return Err(Error::shape(
                "mla.absorbed_history",
                "projection and compressed history matching the configured MLA geometry",
                format!(
                    "query={:?}, latents={:?}, rotary={:?}",
                    projection.query_content.dims(),
                    all_latents.dims(),
                    all_rotary_keys.dims()
                ),
            ));
        }
        let plane = [batch, heads, query_sequence, key_sequence];
        if let Some(mask) = &mask
            && mask.dims() != plane
        {
            return Err(Error::shape(
                "mla.attention_mask",
                format!("{plane:?}"),
                format!("{:?}", mask.dims()),
            ));
        }
        let per_head = self.config.qk_nope_head_dim + self.config.value_head_dim;
        let weight = self.kv_b_proj.weight.val();
        if weight.dims() != [self.config.kv_lora_rank, heads * per_head] {
            return Err(Error::shape(
                "mla.kv_b_proj.weight",
                format!("[{}, {}]", self.config.kv_lora_rank, heads * per_head),
                format!("{:?}", weight.dims()),
            ));
        }
        let rank = self.config.kv_lora_rank;
        let content = self.config.qk_nope_head_dim;
        let rotary = self.config.qk_rope_head_dim;
        let value_width = self.config.value_head_dim;
        // Per-head factors of the KV-B expansion, as zero-copy views of its
        // weight: W^K_h is [content, rank] and W^V_h is [rank, value].
        let weight = operations::unpack(weight, all_latents.dtype())?;
        let per_head_weight = layout::reshape(weight, [rank, heads, per_head]).swap_dims(0, 1);
        let key_weight = per_head_weight
            .clone()
            .narrow(2, 0, content)
            .swap_dims(1, 2)
            .unsqueeze::<4>()
            .expand([batch, heads, content, rank]);
        let value_weight = per_head_weight
            .narrow(2, content, value_width)
            .unsqueeze::<4>()
            .expand([batch, heads, rank, value_width]);
        // An adapter `s D U` of the expansion adds two thin products to each use of
        // the matrix, `(q U^K_hᵀ) s Dᵀ` here and `(c D) s U^V_h` for the values.
        // They never form a dense update, and the scale may differ per batch row.
        let expansion = ProjectionRef::from(&self.kv_b_proj);
        expansion.fit_adapters(
            &all_latents.device(),
            all_latents.dtype(),
            &[batch, key_sequence, rank],
            heads * per_head,
        )?;
        let adapters: Vec<_> = expansion
            .active_adapters()
            .map(|adapter| {
                (
                    adapter,
                    self.head_factors(adapter, batch, all_latents.dtype()),
                )
            })
            .collect();
        // Absorb W^K into the content queries: q^C_h W^K_h is [b, h, q, rank].
        let mut absorbed_query = projection.query_content.clone().matmul(key_weight);
        for (adapter, factors) in &adapters {
            let inner = projection.query_content.clone().matmul(factors.key.clone());
            absorbed_query = absorbed_query
                + adapter
                    .scaled(inner)
                    .matmul(factors.down.clone().swap_dims(2, 3));
        }
        // All heads now read the same cached latents and shared rotary key, so
        // heads fold into the rows of one GEMM: [b, h*q, rank] x [b, rank, key].
        // Scores and probabilities of F16 and BF16 components are formed in F32.
        let dtype = all_latents.dtype();
        let all_latents = widened(all_latents);
        let rows = heads * query_sequence;
        let content_logits = widened(layout::reshape(absorbed_query, [batch, rows, rank]))
            .matmul(all_latents.clone().swap_dims(1, 2));
        let rotary_queries = projection.query_rotary.clone();
        let rotary_keys = layout::reshape(all_rotary_keys, [batch, key_sequence, rotary]);
        let rotary_logits = widened(layout::reshape(rotary_queries, [batch, rows, rotary]))
            .matmul(widened(rotary_keys).swap_dims(1, 2));
        let logits = (content_logits + rotary_logits) * self.config.softmax_scale;
        let probabilities = emit_probabilities(
            layout::reshape(logits, plane),
            mask.as_ref(),
            None,
            points,
            hooks,
        )?;
        // sum_t p_t c_t for every head, again as one folded GEMM over the cache.
        let aggregated_latent = layout::reshape(probabilities, [batch, rows, key_sequence])
            .matmul(all_latents)
            .cast(dtype);
        let aggregated_latent =
            layout::reshape(aggregated_latent, [batch, heads, query_sequence, rank]);
        let mut contexts = aggregated_latent.clone().matmul(value_weight);
        for (adapter, factors) in adapters {
            let inner = aggregated_latent.clone().matmul(factors.down);
            contexts = contexts + adapter.scaled(inner).matmul(factors.value);
        }
        self.project_contexts(contexts, points, hooks)
    }

    /// Splits an adapter of the KV-B expansion by head, as its matrix is split.
    ///
    /// The adapter must fit `kv_b_proj`. Factors are converted to `dtype`.
    fn head_factors(
        &self,
        adapter: &LowRank<B>,
        batch: usize,
        dtype: DType,
    ) -> ExpansionFactors<B> {
        let (heads, latent) = (self.config.num_heads, self.config.kv_lora_rank);
        let (content, value) = (self.config.qk_nope_head_dim, self.config.value_head_dim);
        let rank = adapter.rank();
        let (down, up) = (adapter.down.val().cast(dtype), adapter.up.val().cast(dtype));
        let up = layout::reshape(up, [rank, heads, content + value]).swap_dims(0, 1);
        let key = up.clone().narrow(2, 0, content).swap_dims(1, 2);
        let value_up = up.narrow(2, content, value);
        ExpansionFactors {
            down: layout::reshape(down, [1, 1, latent, rank]).expand([batch, heads, latent, rank]),
            key: layout::insert_axis::<_, 3, 4, _>(key, 0).expand([batch, heads, content, rank]),
            value: layout::insert_axis::<_, 3, 4, _>(value_up, 0)
                .expand([batch, heads, rank, value]),
        }
    }

    /// Expands normalized latent vectors into ordinary per-head content K/V.
    pub fn expand_latents(&self, latents: Tensor<B, 3>) -> Result<(Tensor<B, 4>, Tensor<B, 4>)> {
        let [batch, sequence, rank] = latents.dims();
        if rank != self.config.kv_lora_rank {
            return Err(Error::shape(
                "mla.latents",
                format!("[batch, sequence, {}]", self.config.kv_lora_rank),
                format!("{:?}", latents.dims()),
            ));
        }
        let per_head = self.config.qk_nope_head_dim + self.config.value_head_dim;
        let expanded = operations::linear(latents, &self.kv_b_proj)?;
        if expanded.dims() != [batch, sequence, self.config.num_heads * per_head] {
            return Err(Error::shape(
                "mla.kv_b_proj.weight",
                format!("{} output channels", self.config.num_heads * per_head),
                format!("{:?}", expanded.dims()),
            ));
        }
        let expanded = layout::split_heads(expanded, self.config.num_heads);
        Ok((
            expanded.clone().narrow(3, 0, self.config.qk_nope_head_dim),
            expanded.narrow(3, self.config.qk_nope_head_dim, self.config.value_head_dim),
        ))
    }
}

/// Factors of one adapter of the KV-B expansion, broadcast over batch and heads.
///
/// `r` is the adapter's rank and `rank` the width of the cached latents.
struct ExpansionFactors<B: Backend> {
    /// Down-projection `D`, `[batch, heads, rank, r]`, shared by the heads.
    down: Tensor<B, 4>,
    /// Transposed key part `U^K_hᵀ` of the up-projection, `[batch, heads, content, r]`.
    key: Tensor<B, 4>,
    /// Value part `U^V_h` of the up-projection, `[batch, heads, r, value]`.
    value: Tensor<B, 4>,
}

/// Causal, sliding-window, and padding visibility of keys, described by token positions.
///
/// Query `i` of row `b` may attend to key `j` exactly when
///
/// * `key_positions[b, j] <= query_positions[b, i]` (causality),
/// * with a window `W`, `query_positions[b, i] - key_positions[b, j] < W`
///   (the `W` newest positions, Hugging Face's `sliding_window` convention),
/// * key `j` is valid (`key_valid[b, j]`, or always when absent), and
/// * query `i` is valid (`query_valid[b, i]`, or always when absent);
///
/// an invalid query row sees nothing and yields a zero context. Positions are
/// indices on one shared token timeline: input columns or valid-token
/// ordinals for stateless self-attention, cache slots for cached attention.
/// Position tensors may have a leading extent of one, which broadcasts over
/// the batch. Building masks from `[batch, tokens]` integer vectors means a
/// chunk materializes only its own `[batch, 1, rows, keys]` Boolean plane,
/// expanded (not copied) over heads. The type is attention-generic: MLA and
/// grouped-query families share it.
///
/// `key_limits[i]` is the number of leading keys that queries `0..=i` may
/// need: every key at index `>= key_limits[i]` is causally invisible to all of
/// them. It holds whenever keys are ordered by position (column order,
/// ordinal order, or slot order of full-history storage), is nondecreasing,
/// and lets bounded attention skip keys a query chunk cannot see. Storage
/// that is not position-ordered (a ring) uses the full key count.
#[derive(Clone, Debug)]
pub(crate) struct PositionalVisibility<B: Backend> {
    /// Query positions `[batch or 1, query]`.
    query_positions: Tensor<B, 2, Int>,
    /// Key positions `[batch or 1, key]`.
    key_positions: Tensor<B, 2, Int>,
    /// Optional query validity `[batch, query]` (`true` = valid).
    query_valid: Option<Tensor<B, 2, Bool>>,
    /// Optional key validity `[batch, key]` (`true` = valid).
    key_valid: Option<Tensor<B, 2, Bool>>,
    /// Host prefix bounds: queries `0..=i` see only keys `0..key_limits[i]`.
    key_limits: Vec<usize>,
    /// Optional sliding window `W > 0` in positions.
    window: Option<usize>,
}

impl<B: Backend> PositionalVisibility<B> {
    /// Describes causal self-attention over `sequence` columns with optional padding.
    ///
    /// Query and key `t` both sit at column `t`, and `mask` (`true` = valid)
    /// excludes padded queries and keys, exactly as a causal mask combined with
    /// a two-sided padding mask.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] when `sequence` exceeds `i64`.
    pub(crate) fn causal_columns(
        sequence: usize,
        mask: Option<Tensor<B, 2, Bool>>,
        device: &B::Device,
    ) -> Result<Self> {
        let end = i64::try_from(sequence)
            .map_err(|_| Error::configuration("mla.visibility", "sequence exceeds i64"))?;
        let positions = Tensor::<B, 1, Int>::arange(0..end, device).reshape([1, sequence]);
        Ok(Self {
            query_positions: positions.clone(),
            key_positions: positions,
            query_valid: mask.clone(),
            key_valid: mask,
            key_limits: suffix_key_limits(sequence, sequence),
            window: None,
        })
    }

    /// Describes causal self-attention whose positions are valid-token ordinals.
    ///
    /// With a `mask` (`true` = valid), query and key positions are each row's
    /// valid-token ordinals `cumsum(valid) - 1`, so padding holes consume no
    /// sliding-window capacity (exactly as a cache that compacts each row);
    /// without one they are columns, as in [`Self::causal_columns`]. Column
    /// order still bounds the causal key prefix, because a later valid column
    /// has a larger ordinal.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] when `sequence` exceeds `i64`.
    pub(crate) fn causal_ordinals(
        sequence: usize,
        mask: Option<&crate::architecture::TokenMask<B>>,
        device: &B::Device,
    ) -> Result<Self> {
        let mut visibility =
            Self::causal_columns(sequence, mask.map(|mask| mask.as_tensor().clone()), device)?;
        if let Some(mask) = mask {
            let ordinals = crate::attention::valid_token_ordinals(mask);
            visibility.query_positions = ordinals.clone();
            visibility.key_positions = ordinals;
        }
        Ok(visibility)
    }

    /// Describes `queries` bottom-right-aligned to the end of `keys` unpadded columns.
    ///
    /// Query `i` sits at position `keys - queries + i`, so a cached suffix sees
    /// its complete history; `queries <= keys` is required.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] for `queries > keys` and
    /// [`Error::Configuration`] for lengths beyond `i64`.
    pub(crate) fn suffix(queries: usize, keys: usize, device: &B::Device) -> Result<Self> {
        let offset = keys.checked_sub(queries).ok_or_else(|| {
            Error::shape(
                "attention.visibility",
                "key sequence at least as long as query sequence",
                format!("query={queries}, key={keys}"),
            )
        })?;
        let end = i64::try_from(keys)
            .map_err(|_| Error::configuration("attention.visibility", "keys exceed i64"))?;
        let start = i64::try_from(offset)
            .map_err(|_| Error::configuration("attention.visibility", "keys exceed i64"))?;
        Ok(Self {
            query_positions: Tensor::<B, 1, Int>::arange(start..end, device).reshape([1, queries]),
            key_positions: Tensor::<B, 1, Int>::arange(0..end, device).reshape([1, keys]),
            query_valid: None,
            key_valid: None,
            key_limits: suffix_key_limits(queries, keys),
            window: None,
        })
    }

    /// Restricts every query to the `window` newest positions up to itself.
    ///
    /// `None` (or no call) keeps unrestricted causal attention; `Some(0)` is
    /// rejected by [`Self::validate`].
    #[must_use]
    pub(crate) const fn with_window(mut self, window: Option<usize>) -> Self {
        self.window = window;
        self
    }

    /// Describes queries at explicit cache slots attending to slot-ordered keys.
    ///
    /// `query_positions` is `[batch, query]` with optional `query_valid`; keys
    /// are `[batch or 1, key]` slots whose validity is `key_valid`, as returned
    /// by a batched cache read. `key_limits` must satisfy the type's prefix
    /// contract; [`PositionalVisibility::validate`] checks its shape and monotonicity.
    pub(crate) const fn cached(
        query_positions: Tensor<B, 2, Int>,
        query_valid: Option<Tensor<B, 2, Bool>>,
        key_positions: Tensor<B, 2, Int>,
        key_valid: Option<Tensor<B, 2, Bool>>,
        key_limits: Vec<usize>,
    ) -> Self {
        Self {
            query_positions,
            key_positions,
            query_valid,
            key_valid,
            key_limits,
            window: None,
        }
    }

    /// Checks every tensor and host bound against one `[batch, query, key]` geometry.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] naming `mla.visibility` on any mismatch.
    pub(crate) fn validate(&self, batch: usize, queries: usize, keys: usize) -> Result<()> {
        // Verified: accepts exactly a non-zero window, matching extents, and
        // one nondecreasing bound in `1..=keys` per query.
        let fault = visibility_fault(
            self.window,
            self.query_positions.dims(),
            self.key_positions.dims(),
            self.query_valid.as_ref().map(Tensor::dims),
            self.key_valid.as_ref().map(Tensor::dims),
            &self.key_limits,
            batch,
            queries,
            keys,
        );
        if fault == Some(VisibilityFault::ZeroWindow) {
            return Err(Error::configuration(
                "attention.visibility.window",
                "must be greater than zero",
            ));
        }
        if fault == Some(VisibilityFault::Shape) {
            return Err(Error::shape(
                "mla.visibility",
                format!(
                    "positions [{batch} or 1, {queries}] and [{batch} or 1, {keys}], \
                     validity [{batch}, tokens], and {queries} nondecreasing key limits in 1..={keys}"
                ),
                format!(
                    "query positions {:?}, key positions {:?}, {} key limits",
                    self.query_positions.dims(),
                    self.key_positions.dims(),
                    self.key_limits.len()
                ),
            ));
        }
        Ok(())
    }

    /// Returns the key prefix length that query rows `rows` (non-empty) may need.
    ///
    /// For validated bounds this covers every row of the chunk (verified).
    pub(crate) fn key_end(&self, rows: &Range<usize>) -> usize {
        chunk_key_end(&self.key_limits, rows.end)
    }

    /// Returns the host prefix bounds: query rows `0..=i` see only keys `0..limits[i]`.
    pub(crate) fn key_limits(&self) -> &[usize] {
        &self.key_limits
    }

    /// Builds `[batch, heads, rows, keys]` exclusions (`true` = excluded) for one chunk.
    ///
    /// Ranges index the full query and key axes and must lie inside them; the
    /// result is an expanded view of one `[batch, 1, rows, keys]` plane.
    pub(crate) fn exclusion(
        &self,
        batch: usize,
        heads: usize,
        rows: Range<usize>,
        keys: Range<usize>,
    ) -> Tensor<B, 4, Bool> {
        let plane = [batch, 1, rows.len(), keys.len()];
        let query = self
            .query_positions
            .clone()
            .narrow(1, rows.start, rows.len());
        let query_rows = query.dims()[0];
        let query = layout::reshape(query, [query_rows, 1, rows.len(), 1]).expand(plane);
        let key = self.key_positions.clone().narrow(1, keys.start, keys.len());
        let key_rows = key.dims()[0];
        let key = layout::reshape(key, [key_rows, 1, 1, keys.len()]).expand(plane);
        let mut excluded = key.clone().greater(query.clone());
        if let Some(window) = self.window {
            // `key + W <= query`: only the `W` newest positions remain visible.
            let width = saturating_window(window);
            excluded = excluded.bool_or(key.add_scalar(width).lower_equal(query));
        }
        if let Some(valid) = &self.key_valid {
            let invalid = valid.clone().narrow(1, keys.start, keys.len()).bool_not();
            let invalid = layout::reshape(invalid, [batch, 1, 1, keys.len()]);
            excluded = excluded.bool_or(invalid.expand(plane));
        }
        if let Some(valid) = &self.query_valid {
            let invalid = valid.clone().narrow(1, rows.start, rows.len()).bool_not();
            let invalid = layout::reshape(invalid, [batch, 1, rows.len(), 1]);
            excluded = excluded.bool_or(invalid.expand(plane));
        }
        excluded.expand([batch, heads, rows.len(), keys.len()])
    }
}

/// Maps a verified width fault to the configuration error naming the failed width.
fn mla_width_error(fault: MlaWidthFault) -> Error {
    match fault {
        MlaWidthFault::QkHeadDim => {
            Error::configuration("mla.qk_head_dim", "dimension sum overflows usize")
        }
        MlaWidthFault::CompressedWidth => Error::configuration(
            "mla.compressed_projection_width",
            "dimension sum overflows usize",
        ),
        MlaWidthFault::ExpandedPerHead => {
            Error::configuration("mla.expanded_kv_width", "per-head sum overflows usize")
        }
        MlaWidthFault::ExpandedHeads => {
            Error::configuration("mla.expanded_kv_width", "head product overflows usize")
        }
        MlaWidthFault::QueryWidth => {
            Error::configuration("mla.query_width", "head product overflows usize")
        }
        MlaWidthFault::Matrix {
            matrix,
            input,
            output,
        } => {
            let projection = match matrix {
                MlaMatrix::Query => "q_proj",
                MlaMatrix::QueryDown => "q_a_proj",
                MlaMatrix::QueryUp => "q_b_proj",
                MlaMatrix::JointKeyValue => "kv_a_proj_with_mqa",
                MlaMatrix::KeyValueExpansion => "kv_b_proj",
                MlaMatrix::Output => "o_proj",
            };
            Error::configuration(
                "mla.projection_shape",
                format!("{projection} matrix element count overflows usize: {input} * {output}"),
            )
        }
    }
}

#[cfg(test)]
#[path = "mla_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "mla/hooks_tests.rs"]
mod hooks_tests;
