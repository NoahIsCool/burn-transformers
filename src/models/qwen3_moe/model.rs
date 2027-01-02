//! Executable Qwen3 sparse mixture-of-experts decoder.
//!
//! Every block is pre-normalized and computes
//! `x' = x + Attention(RMSNorm(x))`, followed by
//! `y = x' + MoE(RMSNorm(x'))`. Qwen3 uses grouped-query attention with
//! per-head Q/K RMSNorm and full-head RoPE. The official 30B-A3B topology puts
//! a bias-free 128-expert SwiGLU router in all 48 blocks, chooses eight experts
//! per token, renormalizes their probabilities, and has no shared expert.
//! Qwen3-MoE RMSNorm evaluates the mean square in FP32, rounds the resulting
//! unit-RMS activation back to the residual dtype, and only then applies the
//! learned scale: `u = x_f32 / sqrt(mean(x_f32^2) + epsilon)` and
//! `y = weight * cast_input_dtype(u)`. That last cast precedes multiplication,
//! which is observable for F16 activations.
//! Expert route weights follow a different rounding boundary: normalized FP32
//! probabilities multiply the reduced-precision expert result in FP32, then
//! each weighted contribution is rounded to the residual dtype immediately
//! before index-add. Router diagnostics expose the raw linear projections, but
//! the optional family loss reproduces Transformers 5.2's unusual stack-wide
//! `softmax(softmax(raw))` objective through
//! [`qwen3_moe_load_balancing_loss`].
//!
//! This module deliberately uses the shared attention, normalization, position,
//! feed-forward, and sparse-dispatch implementations, and the block that this family
//! shares with gpt-oss. It owns only the exact family wiring and output-policy
//! decisions. Cache tensors live in [`Qwen3MoeDecodeState`] rather than this Burn
//! [`Module`].
//!
//! # Activations
//!
//! Complete, staged, and cached passes run the same block code and emit the points that
//! [`Qwen3MoeForCausalLm::activation_points`] lists, in this order:
//!
//! ```text
//! decoder.embedding
//! per layer l: residual.pre, attention_norm.scale, attention.input,
//!              attention.{query_input, key_input, value_input, query, key, value,
//!              scores, pattern, head_context, head_output}, attention.output,
//!              residual.mid, mlp_norm.scale, mlp.input,
//!              dense:  mlp.{pre_activation, activation, content, neurons}
//!              sparse: mlp.{router_logits, expert_ids, router_weights,
//!                      expert_neurons, expert_outputs},
//!              mlp.output, residual.post
//! decoder.final_norm_scale, decoder.final_norm
//! ```
//!
//! With padding, every point that an action reads is zero at padded tokens and takes no
//! edit there. Elsewhere padding keeps what the model computed.
//!
//! Added layers can replace or wrap every block, its attention, and its feed-forward
//! network. Where one runs in place of a router there are no router scores: that layer's
//! diagnostics are empty and the auxiliary loss covers the other layers.

use std::ops::Range;

use burn::{
    module::Module,
    nn::{Embedding, EmbeddingConfig, LinearConfig, LinearLayout},
    tensor::{DType, Int, Tensor, activation::softmax, backend::Backend},
};

use crate::{
    ArchitectureConfig, CausalLmInput, CausalLmOutput, Error, ForwardOptions, Result,
    architecture::{HookedModel, ModelWeights, StagedModel, TokenMask},
    attention::{GroupedQueryAttention, GroupedQueryAttentionConfig},
    experiment::{ExecutionContext, HiddenState, latest_override},
    feed_forward::{GatedFeedForward, GatedFeedForwardConfig},
    intervention::{Component, Hooks, Layer, Point, PointInfo, PointValidity, Stack},
    moe::{
        RoutedWeightingPrecision, SparseMoe, SparseMoeConfig, deterministic_top_k,
        load_balancing_loss,
    },
    normalization::{RmsNorm, RmsNormConfig},
    operations,
    position::{RopeConfig, RotaryAngles, RotaryFrequencies, rotary_angles_from_frequencies},
    projection::Projection,
};

use super::Qwen3MoeConfig;
use crate::models::{
    llama::model::graph::{attention_patterns, decoder_components},
    shared::{
        DeferredChecks, InputContract, InputNames, ValidatedInput, check_nonempty_mask,
        ensure_same_device,
        padding::{padding_validity, run_padded},
        patterns::{reject_nested_attentions, with_attention_patterns},
        routed_decoder::{Diagnostics, MlpOutput, Requested, RoutedLayer, RoutedStack},
        select_hidden, validate_input,
    },
};

mod decode;
mod sequence;
#[cfg(test)]
mod test_support;
mod weights;

pub use decode::Qwen3MoeDecodeState;
use sequence::SequenceKeys;

/// Tensor names reported by Qwen3 MoE input errors.
const INPUT_NAMES: InputNames<'static> = InputNames {
    token_ids: "qwen3_moe.input_ids",
    token_mask: "qwen3_moe.token_mask",
    position_ids: "qwen3_moe.position_ids",
};

/// Owner named when a stateless tensor is on another device than the weights.
const PARAMETERS: &str = "Qwen3 MoE model parameters";

/// Pre-softmax router scores of a sparse layer, `[batch, token, expert]`.
///
/// The same point as [`Layer::router_logits`], which every MoE family shares;
/// [`Qwen3MoeForCausalLm::forward_with_hooks`] emits it for every sparse layer,
/// after the router projection and before routing.
#[deprecated(note = "use `Layer::router_logits`, the point every MoE family shares")]
#[must_use]
pub fn router_logits_point(layer: Layer) -> Point<3> {
    layer.router_logits()
}

/// FP32 mixture weights of the selected experts, `[batch, token, expert_slot]`.
///
/// The same point as [`Layer::router_weights`], which every MoE family shares:
/// slot `j` weights the `j`-th selected expert (ordered by decreasing router
/// score) after Qwen's top-k renormalization.
#[deprecated(note = "use `Layer::router_weights`, the point every MoE family shares")]
#[must_use]
pub fn router_weights_point(layer: Layer) -> Point<3> {
    layer.router_weights()
}

/// One decoder block with GQA and either a routed or dense SwiGLU branch.
#[derive(Module, Debug)]
pub struct Qwen3MoeDecoderLayer<B: Backend> {
    /// Grouped-query self-attention with per-head Q/K normalization.
    pub self_attn: GroupedQueryAttention<B>,
    /// Routed expert bank for sparse layers.
    pub sparse_mlp: Option<SparseMoe<B>>,
    /// Ordinary SwiGLU network for explicitly dense layers.
    pub dense_mlp: Option<GatedFeedForward<B>>,
    /// RMSNorm applied before self-attention.
    pub input_layernorm: RmsNorm<B>,
    /// RMSNorm applied before the feed-forward branch.
    pub post_attention_layernorm: RmsNorm<B>,
}

impl<B: Backend> Qwen3MoeDecoderLayer<B> {
    /// Allocates one layer whose feed-forward kind follows the validated schedule.
    ///
    /// `sparse` is the layer's entry of [`Qwen3MoeConfig::moe_layer_flags`],
    /// computed once for the whole stack.
    fn init(config: &Qwen3MoeConfig, sparse: bool, device: &B::Device) -> Result<Self> {
        let mut attention = GroupedQueryAttentionConfig::new(
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        );
        attention.bias = config.attention_bias;
        attention.query_key_norm_epsilon = Some(config.rms_norm_eps);
        let norm = || {
            RmsNormConfig::new(config.hidden_size)
                .with_epsilon(config.rms_norm_eps)
                .with_round_before_scale(true)
                .init(device)
        };
        let (sparse_mlp, dense_mlp) = if sparse {
            let mut sparse = SparseMoeConfig::new(
                config.hidden_size,
                config.moe_intermediate_size,
                config.num_experts,
                config.num_experts_per_tok,
            );
            sparse.renormalize_selected = config.norm_topk_prob;
            sparse.weighting_precision = RoutedWeightingPrecision::Fp32ThenResidual;
            (Some(sparse.init(device)?), None)
        } else {
            (
                None,
                Some(
                    GatedFeedForwardConfig::new(config.hidden_size, config.intermediate_size)
                        .init(device)?,
                ),
            )
        };
        let mut self_attn = attention.init(device)?;
        // Q/K norms use the same upstream RMSNorm class as the residual-stream
        // norms. The shared attention builder intentionally defaults to late
        // scaling, so select Qwen3-MoE's reduced-precision ordering here.
        for attention_norm in [&mut self_attn.query_norm, &mut self_attn.key_norm] {
            if let Some(attention_norm) = attention_norm.as_mut() {
                attention_norm.round_before_scale = true;
            }
        }
        Ok(Self {
            self_attn,
            sparse_mlp,
            dense_mlp,
            input_layernorm: norm()?,
            post_attention_layernorm: norm()?,
        })
    }
}

impl<B: Backend> RoutedLayer<B> for Qwen3MoeDecoderLayer<B> {
    /// Returns the norm of what attention reads.
    fn attention_norm(&self) -> &RmsNorm<B> {
        &self.input_layernorm
    }

    /// Returns the self-attention with query and key norms.
    fn attention(&self) -> &GroupedQueryAttention<B> {
        &self.self_attn
    }

    /// Returns the norm of what the feed-forward network reads.
    fn mlp_norm(&self) -> &RmsNorm<B> {
        &self.post_attention_layernorm
    }

    /// Returns the number of experts of a sparse layer.
    fn experts(&self) -> Option<usize> {
        self.sparse_mlp.as_ref().map(|moe| moe.routed.len())
    }

    /// Runs the routed or dense network and returns a router's raw pre-softmax scores.
    fn mlp(
        &self,
        input: Tensor<B, 3>,
        tokens: Option<&TokenMask<B>>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<MlpOutput<B>> {
        match (&self.sparse_mlp, &self.dense_mlp) {
            (Some(moe), None) => {
                let output = moe.forward_with_hooks(input, tokens, layer, hooks)?;
                Ok((output.hidden_state, Some(output.router_logits)))
            }
            (None, Some(mlp)) => Ok((mlp.forward_with_hooks(input, layer, hooks)?, None)),
            _ => Err(Error::Checkpoint(
                "Qwen3 MoE layer has an invalid feed-forward topology".into(),
            )),
        }
    }

    /// Lists the points of the routed or dense network.
    fn mlp_points(&self, layer: Layer) -> Vec<PointInfo> {
        match (&self.sparse_mlp, &self.dense_mlp) {
            (Some(moe), _) => moe.activation_points(layer),
            (None, Some(mlp)) => mlp.activation_points(layer),
            (None, None) => Vec::new(),
        }
    }
}

/// Qwen3 token embedding, decoder stack, and final normalization.
///
/// Besides the language model's forward pass, the backbone can run headless
/// ([`Self::forward`] returns final-normalized hidden states for a custom task
/// head) and in explicit stages over a [`HiddenState`]
/// ([`Self::embed`], [`Self::run_layers`], [`Self::normalize`]), with or
/// without activation hooks.
#[derive(Module, Debug)]
pub struct Qwen3MoeModel<B: Backend> {
    /// Token embedding table.
    pub embed_tokens: Embedding<B>,
    /// Ordered decoder layers.
    pub layers: Vec<Qwen3MoeDecoderLayer<B>>,
    /// Final RMSNorm.
    pub norm: RmsNorm<B>,
    /// Validated family configuration excluded from parameter records.
    #[module(skip)]
    pub config: Qwen3MoeConfig,
    /// Validated rotary configuration.
    #[module(skip)]
    pub rope: RopeConfig,
}

/// Headless backbone result.
#[derive(Debug, Clone)]
pub struct Qwen3MoeBackboneOutput<B: Backend> {
    /// Final-normalized decoder states `[batch, sequence, hidden]`.
    pub hidden: Tensor<B, 3>,
    /// Embedding, every block output, and the normalized output, when requested.
    pub hidden_states: Vec<Tensor<B, 3>>,
    /// Raw pre-softmax router scores `[batch, sequence, experts]` of every
    /// sparse layer, in layer order, when requested.
    ///
    /// A layer whose router an [added layer](crate::extension::ExtendedModel) replaced
    /// has no entry.
    pub router_logits: Vec<Tensor<B, 3>>,
}

impl<B: Backend> Qwen3MoeBackboneOutput<B> {
    /// Joins the final states of a pass with what it kept.
    fn new((hidden, kept): (Tensor<B, 3>, Diagnostics<B>)) -> Self {
        Self {
            hidden,
            hidden_states: kept.hidden_states,
            router_logits: kept.router_logits.into_iter().flatten().collect(),
        }
    }
}

impl<B: Backend> Qwen3MoeModel<B> {
    /// Initializes the exact configured dense/MoE schedule.
    pub fn init(config: Qwen3MoeConfig, device: &B::Device) -> Result<Self> {
        ArchitectureConfig::validate(&config)?;
        if config.attention_dropout != 0.0 {
            return Err(Error::BackendCapability(
                "Qwen3 MoE runtime currently supports the released zero-dropout topology only"
                    .into(),
            ));
        }
        let rope = config.rope_config()?;
        // One O(L + M) pass over the schedule; asking `is_moe_layer` per
        // block would rescan `mlp_only_layers` (M entries) L times.
        let layers = config
            .moe_layer_flags()
            .into_iter()
            .map(|sparse| Qwen3MoeDecoderLayer::init(&config, sparse, device))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embed_tokens: EmbeddingConfig::new(config.vocab_size, config.hidden_size).init(device),
            layers,
            norm: RmsNormConfig::new(config.hidden_size)
                .with_epsilon(config.rms_norm_eps)
                .with_round_before_scale(true)
                .init(device)?,
            config,
            rope,
        })
    }

    /// Validates a public input and resolves positions with one readback.
    fn validate_public_input(&self, input: &CausalLmInput<B>) -> Result<ValidatedInput<B>> {
        validate_input(
            input,
            &self.embed_tokens.weight.lazy_device(),
            &InputContract::new(INPUT_NAMES, PARAMETERS, self.config.vocab_size)
                .with_position_limit(self.config.max_position_embeddings),
        )
    }

    /// Evaluates the backbone without projecting into the vocabulary.
    ///
    /// Returns the final-normalized `[batch, sequence, hidden]` states, plus
    /// the hidden-state trace and every sparse layer's raw router logits when
    /// requested.
    pub fn forward(
        &self,
        input: &CausalLmInput<B>,
        retain_hidden_states: bool,
        retain_router_logits: bool,
    ) -> Result<Qwen3MoeBackboneOutput<B>> {
        let requested = Requested {
            hidden_states: retain_hidden_states,
            router_logits: retain_router_logits,
            auxiliary_loss: false,
        };
        self.run(input, requested, &mut Hooks::new())
            .map(Qwen3MoeBackboneOutput::new)
    }

    /// Evaluates the backbone while capturing or replacing selected activations.
    ///
    /// Hooks are validated against [`Self::activation_points`] before the
    /// model runs; replacements affect every later block and stay in the
    /// autodiff graph. Router-logit edits change expert selection. With a token mask,
    /// padded entries of every point that an action reads are zero and stay zero.
    pub fn forward_with_hooks(
        &self,
        input: &CausalLmInput<B>,
        retain_hidden_states: bool,
        retain_router_logits: bool,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Qwen3MoeBackboneOutput<B>> {
        let validity = self.padding_validity(input.token_mask.as_ref(), hooks)?;
        let requested = Requested {
            hidden_states: retain_hidden_states,
            router_logits: retain_router_logits,
            auxiliary_loss: false,
        };
        hooks.run_with_validity(self.activation_points(), validity, |hooks| {
            self.run(input, requested, hooks)
                .map(Qwen3MoeBackboneOutput::new)
        })
    }

    /// Borrows the parts that the shared passes run.
    const fn stack(&self) -> RoutedStack<'_, B, Qwen3MoeDecoderLayer<B>> {
        RoutedStack {
            embedding: &self.embed_tokens,
            layers: self.layers.as_slice(),
            norm: &self.norm,
        }
    }

    /// Declares the padding of the points that an action reads.
    fn padding_validity(
        &self,
        mask: Option<&TokenMask<B>>,
        hooks: &Hooks<'_, B>,
    ) -> Result<Vec<PointValidity<B>>> {
        let device = self.embed_tokens.weight.lazy_device();
        padding_validity(|| self.activation_points(), mask, &device, hooks)
    }

    /// Lists every supported activation point in execution order.
    ///
    /// Each block exposes its residual stream before, between, and after its branches;
    /// each norm's divisor and result; what every attention head reads, its queries and
    /// keys after rotary embedding, its scores, pattern, context, and output; and the
    /// input and output of the feed-forward network. Sparse blocks add the points of
    /// [`SparseMoe::activation_points`]: the router's scores, the experts it chooses,
    /// their weights, neurons, and outputs. Dense blocks add those of
    /// [`GatedFeedForward::activation_points`]. Every entry states the extents that the
    /// model fixes.
    pub fn activation_points(&self) -> Vec<PointInfo> {
        self.stack().activation_points()
    }

    /// Embeds tokens and resolves positions and padding once, before block zero.
    pub fn embed(&self, input: &CausalLmInput<B>) -> Result<HiddenState<B>> {
        let positions = self
            .validate_public_input(input)?
            .require_positions(INPUT_NAMES.position_ids)?;
        let context = ExecutionContext::new(positions, input.token_mask.clone())?;
        HiddenState::new(self.embed_tokens.forward(input.token_ids.clone()), context)
    }

    /// Embeds tokens while applying only the embedding point's scoped actions.
    pub fn embed_with_hooks(
        &self,
        input: &CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let points = vec![self.stack().embedding_point()];
        let device = self.embed_tokens.weight.lazy_device();
        run_padded(points, input.token_mask.clone(), &device, hooks, |hooks| {
            let mut state = self.embed(input)?;
            state.hidden = hooks.apply(Stack::Decoder.embedding(), state.hidden)?;
            Ok(state)
        })
    }

    /// Runs exactly `range`, retaining positions and padding for a later resume.
    ///
    /// An attention policy in the state's context takes the place of causality and of the
    /// sliding window in its block; padding stays hidden. Router diagnostics are not
    /// returned by staged execution.
    pub fn run_layers(&self, state: HiddenState<B>, range: Range<usize>) -> Result<HiddenState<B>> {
        self.run_layers_inner(state, range, &mut Hooks::new())
    }

    /// Runs a block range with actions addressed by their original layer indices.
    pub fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let points = range
            .clone()
            .filter(|&index| index < self.layers.len())
            .flat_map(|index| self.layers[index].points(index))
            .collect();
        let device = self.embed_tokens.weight.lazy_device();
        let mask = state.context.token_mask.clone();
        run_padded(points, mask, &device, hooks, |hooks| {
            self.run_layers_inner(state, range, hooks)
        })
    }

    /// Applies the final norm exactly once at an explicit boundary.
    pub fn normalize(&self, state: HiddenState<B>) -> Result<HiddenState<B>> {
        self.normalize_inner(state, &mut Hooks::new())
    }

    /// Applies the final norm once, in a scope of its divisor and its result.
    pub fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let points = self.stack().final_points().to_vec();
        let device = self.embed_tokens.weight.lazy_device();
        let mask = state.context.token_mask.clone();
        run_padded(points, mask, &device, hooks, |hooks| {
            self.normalize_inner(state, hooks)
        })
    }

    /// Validates a staged state and applies the final norm, emitting its points.
    fn normalize_inner(
        &self,
        mut state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        state.validate(self.config.hidden_size)?;
        if state.normalized || state.next_layer > self.layers.len() {
            return Err(Error::configuration(
                "qwen3_moe.execution.normalize",
                "expected an unnormalized state at a valid block boundary",
            ));
        }
        self.ensure_activation_contract("qwen3_moe.execution.hidden", &state.hidden)?;
        state.hidden = self.stack().normalize(state.hidden, hooks)?;
        state.normalized = true;
        Ok(state)
    }

    /// Requires a latent on the parameters' device in the embedding dtype.
    fn ensure_activation_contract(&self, name: &str, hidden: &Tensor<B, 3>) -> Result<()> {
        ensure_same_device(
            name,
            &hidden.device(),
            &self.embed_tokens.weight.lazy_device(),
            PARAMETERS,
        )?;
        let expected = self.embed_tokens.weight.val().dtype();
        if hidden.dtype() != expected {
            return Err(Error::BackendCapability(format!(
                "{name} dtype must match Qwen3 MoE parameters: expected {expected:?}, found {:?}",
                hidden.dtype()
            )));
        }
        Ok(())
    }

    /// Validates and executes a contiguous block range on a staged state.
    fn run_layers_inner(
        &self,
        mut state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        state.validate(self.config.hidden_size)?;
        state.validate_range(range.clone(), self.layers.len())?;
        self.ensure_activation_contract("qwen3_moe.execution.hidden", &state.hidden)?;
        if state.context.encoder.is_some()
            || state.context.cross_attention.is_some()
            || !state.context.layer_cross_attention.is_empty()
        {
            return Err(Error::configuration(
                "qwen3_moe.execution.encoder",
                "Qwen3 MoE decoder blocks do not define cross-attention",
            ));
        }
        let [batch, sequence, _] = state.hidden.dims();
        // One readback covers the mask rows and both position bounds.
        let mut checks = DeferredChecks::new();
        check_nonempty_mask(
            &mut checks,
            state.context.token_mask.as_ref(),
            batch,
            sequence,
            INPUT_NAMES.token_mask,
        )?;
        let positions = &state.context.positions;
        checks.values_below(
            positions,
            self.config.max_position_embeddings,
            INPUT_NAMES.position_ids,
            "position",
        );
        checks.values_below(
            positions,
            state.context.evaluated_context,
            INPUT_NAMES.position_ids,
            "position",
        );
        checks.run("qwen3_moe.execution")?;
        for (address, _) in &state.context.layer_attention {
            if !(0..self.layers.len()).any(|index| *address == Layer::decoder(index)) {
                return Err(Error::configuration(
                    "qwen3_moe.execution.layer_attention",
                    "override addresses an unavailable Qwen3 MoE decoder layer",
                ));
            }
        }
        let mut policies = vec![None; range.start];
        for index in range.clone() {
            let context = &state.context;
            let policy = latest_override(&context.layer_attention, Layer::decoder(index))
                .or_else(|| context.attention.clone());
            let Some(policy) = policy else {
                policies.push(None);
                continue;
            };
            let heads = self.layers[index].self_attn.query_heads;
            policy.validate([batch, heads, sequence, sequence], &state.hidden.device())?;
            if let Some(bias) = &policy.bias
                && bias.dtype() != state.hidden.dtype()
            {
                return Err(Error::BackendCapability(format!(
                    "qwen3_moe.execution.attention.bias dtype must match the activations: expected {:?}, found {:?}",
                    state.hidden.dtype(),
                    bias.dtype()
                )));
            }
            policies.push(Some(policy));
        }
        let angles = self.rotary_tables(
            state.context.positions.clone(),
            state.context.evaluated_context,
        )?;
        let tokens = state.context.token_mask.as_ref();
        let window = self.config.layer_sliding_window(range.start);
        let mut keys = SequenceKeys::new(angles, window, tokens, [batch, sequence], policies)?;
        for index in range.clone() {
            (state.hidden, _) = self.layers[index].run(state.hidden, index, &mut keys, hooks)?;
        }
        state.next_layer = range.end;
        Ok(state)
    }

    /// Returns the activation dtype, which is the embedding table's dtype.
    fn activation_dtype(&self) -> DType {
        self.embed_tokens.weight.val().dtype()
    }

    /// Builds the rotary tables of one call in the activation dtype.
    ///
    /// Frequencies are evaluated once on the host for `evaluated_context`, angles once on
    /// the device in F32, and the tables rounded once; every block then shares them.
    fn rotary_tables(
        &self,
        positions: Tensor<B, 2, Int>,
        evaluated_context: usize,
    ) -> Result<RotaryAngles<B>> {
        let frequencies = RotaryFrequencies::new(self.rope, evaluated_context)?;
        Ok(rotary_angles_from_frequencies(&frequencies, positions)?
            .to_dtype(self.activation_dtype()))
    }

    /// Runs a complete pass over the input's own tokens inside the caller's hook scope.
    fn run(
        &self,
        input: &CausalLmInput<B>,
        requested: Requested,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Diagnostics<B>)> {
        let validated = self.validate_public_input(input)?;
        let positions = validated.require_positions(INPUT_NAMES.position_ids)?;
        let angles = self.rotary_tables(positions, validated.evaluated_context)?;
        let window = self.config.layer_sliding_window(0);
        let columns = input.token_ids.dims();
        let tokens = input.token_mask.as_ref();
        let mut keys = SequenceKeys::new(angles, window, tokens, columns, Vec::new())?;
        self.stack()
            .run(input.token_ids.clone(), &mut keys, requested, hooks)
    }
}

/// Decoder-only Qwen3 MoE language model.
#[derive(Module, Debug)]
pub struct Qwen3MoeForCausalLm<B: Backend> {
    /// Qwen3 transformer backbone.
    pub model: Qwen3MoeModel<B>,
    /// Independent vocabulary projection, omitted for tied checkpoints.
    pub lm_head: Option<Projection<B>>,
}

impl<B: Backend> Qwen3MoeForCausalLm<B> {
    /// Initializes a validated full-precision graph.
    pub fn init(config: Qwen3MoeConfig, device: &B::Device) -> Result<Self> {
        let hidden = config.hidden_size;
        let vocabulary = config.vocab_size;
        let tied = config.tie_word_embeddings;
        Ok(Self {
            model: Qwen3MoeModel::init(config, device)?,
            lm_head: (!tied).then(|| {
                operations::init_linear(
                    &LinearConfig::new(hidden, vocabulary)
                        .with_bias(false)
                        .with_layout(LinearLayout::Col),
                    device,
                )
            }),
        })
    }

    /// Evaluates differentiable stateless inference or training math.
    ///
    /// `options.attentions` captures every block's attention pattern, which materializes
    /// the attention matrices.
    pub fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        if options.attentions {
            let patterns = attention_patterns(self.model.layers.len());
            return with_attention_patterns(patterns, options, |options, hooks| {
                self.forward_with_hooks(input, options, hooks)
            });
        }
        self.run(input, options, &mut Hooks::new())
    }

    /// Lists the activation points available for experimentation.
    ///
    /// Complete and cached passes emit the same ones. See
    /// [`Qwen3MoeModel::activation_points`].
    pub fn activation_points(&self) -> Vec<PointInfo> {
        self.model.activation_points()
    }

    /// Captures or transforms selected tensors during a stateless forward pass.
    ///
    /// Replacements affect the returned logits, diagnostics, and auxiliary
    /// loss. Unknown points fail before model evaluation. With a token mask, padded
    /// entries of every point that an action reads are zero and stay zero. For cached
    /// passes see [`HookedCausalLanguageModel`](crate::architecture::HookedCausalLanguageModel).
    pub fn forward_with_hooks(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let validity = self
            .model
            .padding_validity(input.token_mask.as_ref(), hooks)?;
        hooks.run_with_validity(self.activation_points(), validity, |hooks| {
            reject_nested_attentions(options)?;
            self.run(input, options, hooks)
        })
    }

    /// Runs the stateless pass inside the caller's hook scope.
    fn run(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let requested = self.requested(options);
        let (hidden, kept) = self.model.run(&input, requested, hooks)?;
        let tokens = input.token_mask.as_ref();
        let logits = self.project_logits(select_hidden(hidden, tokens, &options.logits)?)?;
        kept.into_output(logits, requested, |routers| {
            self.auxiliary_loss(routers, tokens)
        })
    }

    /// Reads what a call returns beside its logits.
    const fn requested(&self, options: &ForwardOptions) -> Requested {
        Requested::new(options, self.model.config.output_router_logits)
    }

    /// Computes the load-balancing loss over the `routers` that ran.
    ///
    /// Their `[batch, token, expert]` scores align with `tokens`, which excludes padding.
    fn auxiliary_loss(
        &self,
        routers: &[Tensor<B, 3>],
        tokens: Option<&TokenMask<B>>,
    ) -> Result<Tensor<B, 1>> {
        qwen3_moe_load_balancing_loss(routers, self.config().num_experts_per_tok, tokens)
    }

    /// Returns the validated checkpoint configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen3MoeConfig {
        &self.model.config
    }

    /// Applies the independent or tied vocabulary projection.
    fn project_logits(&self, hidden: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        self.readout()?.unembed(hidden)
    }
}

impl<B: Backend> HookedModel<B> for Qwen3MoeForCausalLm<B> {
    /// Complete causal-LM input.
    type Input = CausalLmInput<B>;
    /// Logits and requested diagnostics.
    type Output = CausalLmOutput<B>;

    /// Lists the activation points in emission order.
    fn activation_points(&self) -> Result<Vec<PointInfo>> {
        Ok(Qwen3MoeForCausalLm::activation_points(self))
    }

    /// Lists every block and its attention and feed-forward branches.
    fn components(&self) -> Result<Vec<Component>> {
        Ok(decoder_components(self.model.layers.len()))
    }

    /// Runs the stateless forward with hooks; see [`Qwen3MoeForCausalLm::forward_with_hooks`].
    fn forward_with_hooks(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        Qwen3MoeForCausalLm::forward_with_hooks(self, input, options, hooks)
    }
}

impl<B: Backend> StagedModel<B> for Qwen3MoeModel<B> {
    /// Number of decoder blocks.
    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Qwen3 MoE blocks emit decoder-stack points.
    fn stack(&self) -> Stack {
        Stack::Decoder
    }

    /// Embeds tokens; see [`Qwen3MoeModel::embed_with_hooks`].
    fn embed_with_hooks(
        &self,
        input: CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        Qwen3MoeModel::embed_with_hooks(self, &input, hooks)
    }

    /// Runs a block range; see [`Qwen3MoeModel::run_layers_with_hooks`].
    fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        Qwen3MoeModel::run_layers_with_hooks(self, state, range, hooks)
    }

    /// Applies the final norm; see [`Qwen3MoeModel::normalize_with_hooks`].
    fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        Qwen3MoeModel::normalize_with_hooks(self, state, hooks)
    }
}

impl<B: Backend> StagedModel<B> for Qwen3MoeForCausalLm<B> {
    /// Number of decoder blocks of the backbone.
    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    /// Qwen3 MoE blocks emit decoder-stack points.
    fn stack(&self) -> Stack {
        Stack::Decoder
    }

    /// Embeds tokens through the backbone.
    fn embed_with_hooks(
        &self,
        input: CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        self.model.embed_with_hooks(&input, hooks)
    }

    /// Runs a backbone block range.
    fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        self.model.run_layers_with_hooks(state, range, hooks)
    }

    /// Applies the backbone's final norm.
    fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        self.model.normalize_with_hooks(state, hooks)
    }
}

impl Qwen3MoeConfig {
    /// Returns the local-attention window of block `layer_index`, when enabled.
    ///
    /// The pinned Transformers 5.2 reference stores
    /// `sliding_window if use_sliding_window else None`, passes that window to
    /// every `Qwen3MoeAttention`, and builds one sliding-window causal mask for
    /// the whole stack, so the window is the same for every block and
    /// `max_window_layers` has no effect. (Transformers 4.51 instead kept
    /// blocks `0..max_window_layers` on full attention; 5.2 dropped that rule
    /// for this family.) Released Qwen3-30B-A3B disables the feature, so every
    /// block of that checkpoint returns `None`.
    #[must_use]
    pub fn layer_sliding_window(&self, _layer_index: usize) -> Option<usize> {
        self.sliding_window.filter(|_| self.use_sliding_window)
    }
}

/// Computes the pinned Transformers 5.2 Qwen3-MoE stack-wide balance objective.
///
/// The upstream output recorder captures each router *after* its FP32 softmax,
/// despite naming the captured tensor `router_logits`. Its causal-LM wrapper
/// concatenates every layer/token row, applies softmax a second time, recomputes
/// top-k assignments, then evaluates the Switch Transformer balance objective
///
/// `E * sum_(j,e) mean_(l,b,t)(a[l,b,t,j,e]) * mean_(l,b,t)(q[l,b,t,e])`,
///
/// where `p = softmax(raw_logits)`, `q = softmax(p)`, and `a` is the one-hot
/// top-k assignment from `q`. This API accepts the raw logits exposed by this
/// crate and performs both softmax operations explicitly. Padding is replicated
/// across layers exactly as in the pinned reference. The returned scalar is not
/// multiplied by [`Qwen3MoeConfig::router_aux_loss_coef`].
///
/// # Errors
///
/// Returns a contextual error when there are no sparse-layer tensors, tensor
/// shapes/devices differ, `experts_per_token` is invalid, or the optional mask
/// does not match each layer's batch and sequence axes.
pub fn qwen3_moe_load_balancing_loss<B: Backend>(
    raw_router_logits: &[Tensor<B, 3>],
    experts_per_token: usize,
    token_mask: Option<&TokenMask<B>>,
) -> Result<Tensor<B, 1>> {
    let Some(first) = raw_router_logits.first() else {
        return Err(Error::configuration(
            "qwen3_moe.auxiliary_loss.router_logits",
            "requires at least one sparse-layer router tensor",
        ));
    };
    let [batch, sequence, experts] = first.dims();
    if batch == 0 || sequence == 0 || experts == 0 {
        return Err(Error::shape(
            "qwen3_moe.auxiliary_loss.router_logits[0]",
            "non-empty [batch, sequence, experts]",
            format!("{:?}", first.dims()),
        ));
    }
    if experts_per_token == 0 || experts_per_token > experts {
        return Err(Error::configuration(
            "qwen3_moe.auxiliary_loss.experts_per_token",
            format!("must be in 1..={experts}"),
        ));
    }
    if !first.dtype().is_float() {
        return Err(Error::configuration(
            "qwen3_moe.auxiliary_loss.router_logits[0]",
            format!("must have a floating dtype, found {:?}", first.dtype()),
        ));
    }
    let device = first.device();
    if let Some(mask) = token_mask {
        if mask.as_tensor().dims() != [batch, sequence] {
            return Err(Error::shape(
                "qwen3_moe.auxiliary_loss.token_mask",
                format!("[{batch}, {sequence}]"),
                format!("{:?}", mask.as_tensor().dims()),
            ));
        }
        if mask.as_tensor().device() != device {
            return Err(Error::BackendCapability(
                "Qwen3 MoE auxiliary-loss mask and router logits must reside on the same device"
                    .into(),
            ));
        }
    }
    batch.checked_mul(raw_router_logits.len()).ok_or_else(|| {
        Error::shape(
            "qwen3_moe.auxiliary_loss.router_logits",
            "a layer * batch product representable by usize",
            format!("{} * {batch}", raw_router_logits.len()),
        )
    })?;

    let mut recorded_router_outputs = Vec::with_capacity(raw_router_logits.len());
    for (layer, logits) in raw_router_logits.iter().enumerate() {
        if logits.dims() != [batch, sequence, experts] {
            return Err(Error::shape(
                format!("qwen3_moe.auxiliary_loss.router_logits[{layer}]"),
                format!("[{batch}, {sequence}, {experts}]"),
                format!("{:?}", logits.dims()),
            ));
        }
        if logits.device() != device {
            return Err(Error::BackendCapability(format!(
                "Qwen3 MoE auxiliary-loss router tensor {layer} is on a different device"
            )));
        }
        if !logits.dtype().is_float() {
            return Err(Error::configuration(
                format!("qwen3_moe.auxiliary_loss.router_logits[{layer}]"),
                format!("must have a floating dtype, found {:?}", logits.dtype()),
            ));
        }
        recorded_router_outputs.push(softmax(logits.clone().cast(DType::F32), 2));
    }

    let recorded_router_outputs = Tensor::cat(recorded_router_outputs, 0);
    let second_pass = softmax(recorded_router_outputs.clone(), 2);
    let (_, selected_experts) = deterministic_top_k(second_pass, experts_per_token);
    let stacked_mask = token_mask.map(|mask| {
        TokenMask::new(Tensor::cat(
            (0..raw_router_logits.len())
                .map(|_| mask.as_tensor().clone())
                .collect(),
            0,
        ))
    });
    load_balancing_loss(
        recorded_router_outputs,
        selected_experts,
        stacked_mask.as_ref(),
    )
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "reference_tests.rs"]
mod reference_tests;
