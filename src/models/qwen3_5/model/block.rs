//! The Qwen3.5 decoder block, written once for every kind of pass.
//!
//! ```text
//! h' = h  + Mix(N_1(h))
//! h" = h' + SwiGLU(N_2(h'))
//! ```
//!
//! `Mix` is Gated DeltaNet or gated full attention, as the layer schedule says. Both read
//! earlier tokens: a complete pass has them in its input ([`CompletePass`]), a cached one in
//! a decode state. The block asks [`Mixers`] and does not know which it is, so complete,
//! staged, and cached passes evaluate one block and emit the same points in the same order:
//!
//! ```text
//! residual.pre
//!     attention_norm.scale, attention.input, <mixer>, attention.output
//! residual.mid
//!     mlp_norm.scale, mlp.input,
//!     mlp.pre_activation, mlp.activation, mlp.content, mlp.neurons, mlp.output
//! residual.post
//! ```
//!
//! `<mixer>` stands for [`GatedDeltaNet::activation_points`] or
//! [`GroupedQueryAttention::activation_points`]. The block, its mixer, and its feed-forward
//! network run through [`Hooks::around`], so a consumer's own layer can take their place.
//! With an empty [`Hooks`] nothing is emitted, and the block costs what its equations cost.

use burn::tensor::{Bool, DType, Int, Tensor, backend::Backend};

use crate::{
    Error, Result,
    architecture::TokenMask,
    attention::{GroupedQueryAttention, padding_attention_mask},
    delta_net::GatedDeltaNet,
    experiment::ExecutionContext,
    intervention::{Hooks, Layer, PointInfo},
    models::{
        qwen3_5::Qwen3_5LayerType,
        shared::hooked::{branch_points, run_branch},
    },
    position::{
        RopeConfig, RotaryAngles, RotaryFrequencies, apply_rotary, rotary_angles_from_frequencies,
    },
};

use super::Qwen3_5DecoderLayer;

/// Evaluates the sequence mixers of one pass with the history that the pass gives them.
///
/// Inputs and outputs are `[batch, token, d]`. `index` is the block's place in the pass.
pub(super) trait Mixers<B: Backend> {
    /// Runs the recurrence of block `index` over the tokens of the pass.
    fn recur(
        &mut self,
        index: usize,
        mixer: &GatedDeltaNet<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>>;

    /// Lets the tokens of the pass attend to themselves and to earlier ones in block `index`.
    fn attend(
        &mut self,
        index: usize,
        attention: &GroupedQueryAttention<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>>;
}

impl<B: Backend> Qwen3_5DecoderLayer<B> {
    /// Returns the number `d` of residual channels.
    pub(super) fn width(&self) -> usize {
        self.input_layernorm.weight.lazy_shape()[0]
    }

    /// Lists the points of the block as decoder layer `index`, in emission order.
    ///
    /// Every entry states the extents that the block fixes; see the module documentation.
    pub(super) fn activation_points(&self, index: usize) -> Vec<PointInfo> {
        let (layer, width) = (Layer::decoder(index), self.width());
        let mixer = match self.layer_type {
            Qwen3_5LayerType::LinearAttention => self
                .linear_attn
                .as_ref()
                .map(|mixer| mixer.activation_points(layer.recurrence())),
            Qwen3_5LayerType::FullAttention => self
                .self_attn
                .as_ref()
                .map(|attention| attention.activation_points(layer.self_attention())),
        };
        // A block without the mixer that its type names fails before it could emit one.
        let mixer = mixer.unwrap_or_default();
        let mlp = self.mlp.activation_points(layer);
        let mut points = vec![layer.residual_pre().with_channels(width)];
        points.extend(branch_points(layer.attention(), width, mixer));
        points.push(layer.residual_mid().with_channels(width));
        points.extend(branch_points(layer.mlp(), width, mlp));
        points.push(layer.residual_post().with_channels(width));
        points
    }

    /// Evaluates the block on `[batch, token, d]` states as decoder layer `index`.
    ///
    /// # Errors
    ///
    /// Returns the errors of the mixers, of registered actions, and of added layers, and
    /// [`Error::Checkpoint`] for a block without the mixer that its type names.
    pub(super) fn run<'a>(
        &self,
        hidden: Tensor<B, 3>,
        index: usize,
        mixers: &mut impl Mixers<B>,
        hooks: &mut Hooks<'a, B>,
    ) -> Result<Tensor<B, 3>> {
        let layer = Layer::decoder(index);
        let residual = hooks.apply(layer.residual_pre(), hidden)?;
        let hidden = hooks.around(layer.block(), residual, |residual, hooks| {
            let (mixer, norm) = (layer.attention(), &self.input_layernorm);
            let mix = |input, hooks: &mut Hooks<'a, B>| self.mix(input, index, mixers, hooks);
            let mixed = run_branch(mixer, norm, residual.clone(), hooks, mix)?;
            let hidden = hooks.apply(layer.residual_mid(), residual + mixed)?;

            let (network, norm) = (layer.mlp(), &self.post_attention_layernorm);
            let transform =
                |input, hooks: &mut Hooks<'a, B>| self.mlp.forward_with_hooks(input, layer, hooks);
            let transformed = run_branch(network, norm, hidden.clone(), hooks, transform)?;
            Ok(hidden + transformed)
        })?;
        hooks.apply(layer.residual_post(), hidden)
    }

    /// Evaluates the sequence mixer that the block's type names.
    fn mix(
        &self,
        input: Tensor<B, 3>,
        index: usize,
        mixers: &mut impl Mixers<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        match self.layer_type {
            Qwen3_5LayerType::LinearAttention => {
                let mixer = self.linear_attn.as_ref().ok_or_else(|| {
                    Error::Checkpoint("Qwen linear layer has no DeltaNet module".into())
                })?;
                mixers.recur(index, mixer, input, hooks)
            }
            Qwen3_5LayerType::FullAttention => {
                let attention = self.self_attn.as_ref().ok_or_else(|| {
                    Error::Checkpoint("Qwen full-attention layer has no attention module".into())
                })?;
                mixers.attend(index, attention, input, hooks)
            }
        }
    }
}

// Complete passes.

/// The mixers of a complete pass, whose input holds the whole text.
///
/// A recurrence starts from an empty state, and attention sees the tokens of the input that
/// causality, padding, and the caller's policy allow.
pub(super) struct CompletePass<'a, B: Backend> {
    /// Rotary tables and the padding plane, shared by the blocks.
    pub(super) tables: PositionTables<B>,
    /// Rotary configuration of every block.
    pub(super) ropes: &'a [RopeConfig],
    /// Semantic token validity `[batch, sequence]` (`true` = token).
    pub(super) token_mask: Option<&'a TokenMask<B>>,
    /// Connectivity that the caller of a staged pass chose; `None` for causal attention.
    pub(super) context: Option<&'a ExecutionContext<B>>,
}

impl<B: Backend> Mixers<B> for CompletePass<'_, B> {
    /// Runs the recurrence from an empty state.
    fn recur(
        &mut self,
        index: usize,
        mixer: &GatedDeltaNet<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let points = Layer::decoder(index).recurrence();
        mixer.forward_with_hooks(input, self.token_mask, points, hooks)
    }

    /// Attends within the input.
    fn attend(
        &mut self,
        index: usize,
        attention: &GroupedQueryAttention<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let layer = Layer::decoder(index);
        let points = layer.self_attention();
        let rope = self.ropes.get(index);
        let angles = rope.and_then(|rope| self.tables.angles(*rope));
        let angles = angles.ok_or_else(|| {
            Error::configuration(
                "qwen.layer_rope",
                "missing rotary tables for a full-attention block",
            )
        })?;
        let mut projection = attention.project_self_with_hooks(input, points, hooks)?;
        (projection.query, projection.key) =
            apply_rotary(projection.query, projection.key, angles)?;
        let [batch, heads, queries, _] = projection.query.dims();
        let shape = [batch, heads, queries, projection.key.dims()[2]];
        let padding = self.tables.padding.as_ref();
        let mut mask = padding.map(|plane| plane.clone().expand(shape));
        let (mut bias, mut causal) = (None, true);
        if let Some(context) = self.context {
            let policy = context.attention_for(layer, true);
            let device = projection.query.device();
            mask = policy.exclusion_mask(mask, shape, &device)?;
            bias = policy.expanded_bias(shape, &device)?;
            causal = policy.causal;
        }
        attention.attend_with_hooks(projection, mask, bias, causal, points, hooks)
    }
}

/// Rotary tables and the padding plane of one complete pass.
///
/// Every full-attention block of a pass shares the positions, the evaluated context, and the
/// token mask, so their position-dependent tensors are built once: one rotary table per
/// distinct block [`RopeConfig`] (recipes may edit head widths per block; released checkpoints
/// use one), already converted to the activation dtype, and one
/// `[batch, 1, sequence, sequence]` padding exclusion plane that each block expands to its
/// head count without a copy.
///
/// Gated DeltaNet blocks read only the token mask, so a pass (or staged range) without a
/// full-attention block builds neither rotary tables nor the `O(batch * sequence^2)` plane.
pub(super) struct PositionTables<B: Backend> {
    /// Rotary tables `[batch, 1, sequence, rotary]` per distinct configuration.
    pub(super) rotary: Vec<(RopeConfig, RotaryAngles<B>)>,
    /// Padding exclusion plane (`true` = excluded); `None` without a mask or
    /// without a full-attention block to read it.
    pub(super) padding: Option<Tensor<B, 4, Bool>>,
}

impl<B: Backend> PositionTables<B> {
    /// Builds the tables for the full-attention configurations in `ropes`.
    pub(super) fn new(
        ropes: impl IntoIterator<Item = RopeConfig>,
        positions: &Tensor<B, 2, Int>,
        token_mask: Option<&TokenMask<B>>,
        evaluated_context: usize,
        dtype: DType,
    ) -> Result<Self> {
        let mut rotary: Vec<(RopeConfig, RotaryAngles<B>)> = Vec::new();
        for rope in ropes {
            if rotary.iter().any(|(known, _)| *known == rope) {
                continue;
            }
            let frequencies = RotaryFrequencies::new(rope, evaluated_context)?;
            let angles = rotary_angles_from_frequencies(&frequencies, positions.clone())?;
            rotary.push((rope, angles.to_dtype(dtype)));
        }
        // `rotary` is non-empty exactly when a full-attention block will run,
        // and only those blocks read the padding plane.
        let padding = if rotary.is_empty() {
            None
        } else {
            let [batch, sequence] = positions.dims();
            padding_attention_mask(token_mask, token_mask, batch, 1, sequence, sequence)?
        };
        Ok(Self { rotary, padding })
    }

    /// Returns the tables of the configuration `rope`, if a full-attention block asked for it.
    fn angles(&self, rope: RopeConfig) -> Option<&RotaryAngles<B>> {
        let mut tables = self.rotary.iter();
        let (_, angles) = tables.find(|(known, _)| *known == rope)?;
        Some(angles)
    }
}
