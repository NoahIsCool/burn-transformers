//! Executable DeepSeek-V2 and DeepSeek-V3 decoder with MLA and sparse shared-expert blocks.
//!
//! A decoder block is pre-normalized and evaluates
//! `x' = x + MLA(RMSNorm(x))`, then
//! `y = x' + FFN(RMSNorm(x'))`. The pinned Lite checkpoint uses one dense
//! SwiGLU block followed by 26 blocks that add a top-6 routed mixture to one
//! always-active SwiGLU whose intermediate width is exactly twice an expert's
//! width (see [`DeepseekV2Moe`] for the routing policies and balance losses).
//! DeepSeek-V3 runs the same graph and differs in its routing policy.
//!
//! # Positions and attention scale
//!
//! Rotary metadata goes through the shared translator
//! ([`RopeParameters::to_rope_config`](crate::models::config::RopeParameters::to_rope_config))
//! with DeepSeek's reference conventions: the YaRN amplitude is
//! `m(f, mscale) / m(f, mscale_all_dim)` whenever either key is present, and
//! every scaled `rope_type` multiplies the softmax scale
//! `1 / sqrt(qk_nope + qk_rope)` by `m(f, mscale_all_dim)^2`, where
//! `m(s, k) = 1 + 0.1 k ln s`. Only the `qk_rope_head_dim` sub-head rotates
//! and it always rotates completely, so a `partial_rotary_factor` other than
//! one is rejected rather than silently ignored. The cosine/sine tables are
//! built once per forward pass (and cast once to the activation dtype) and
//! shared by every layer.
//!
//! # Bounded prefill
//!
//! Reference (unabsorbed) MLA expands keys and values and forms one
//! `[batch, head, query, key]` score plane per layer. The model's
//! [`AttentionExecutionPolicy`] evaluates that plane in synchronized query
//! chunks, each restricted to its causally visible key prefix, so a long
//! prompt needs `O(chunk * key)` score workspace instead of `O(query * key)`.
//! Attention probabilities, whether as an output (`ForwardOptions::attentions`)
//! or for an action at the scores or the pattern, need the full plane, which
//! they consist of.
//!
//! # One block for every pass
//!
//! [`DeepseekV2DecoderLayer`] implements the two equations once, with its
//! activation points and the parts that an added layer can replace. Complete,
//! staged, and cached passes differ only in where attention finds its keys
//! (`sequence::LayerKeys`). Without hooks every emission is a no-op.

use core::cell::RefCell;

use burn::{
    module::Module,
    nn::{Embedding, EmbeddingConfig, LinearConfig, LinearLayout},
    tensor::{Int, Tensor, backend::Backend},
};

use crate::{
    ArchitectureConfig, CausalLmInput, CausalLmOutput, Error, ForwardOptions, Result,
    architecture::{ModelWeights, RouterDiagnostics, TokenMask},
    attention::AttentionExecutionPolicy,
    feed_forward::{GatedFeedForward, GatedFeedForwardConfig},
    intervention::{Hooks, Layer, Point, PointInfo, Stack},
    normalization::{RmsNorm, RmsNormConfig},
    operations,
    position::{RopeConfig, RotaryAngles, RotaryFrequencies, rotary_angles_from_frequencies},
    projection::Projection,
};

use super::{
    DeepseekV2Config, V3, magnitudes_agree,
    mla::{
        MlaHistory, MlaProjection, MultiLatentAttention, MultiLatentAttentionConfig,
        PositionalVisibility,
    },
};
use crate::models::{
    config::{PartialRotary, RopeContext, RopeType, SoftmaxMscale, YarnMscaleConvention},
    llama::model::graph::attention_patterns,
    shared::{InputContract, InputNames, select_hidden, validate_input},
};

/// External compressed MLA caches and batched transactional prefill/decode execution.
mod decode;
/// Keys and values of the layers whose latents no longer describe them.
mod expanded;
/// Activation hooks and staged execution (`HookedModel`, `StagedModel`).
mod hooks;
/// Routed-plus-shared expert block, router policies, and balance losses.
mod moe;
/// What a block asks of its pass, and the keys of complete passes.
mod sequence;
/// Parameters by their role (`ModelWeights`).
mod weights;

pub use decode::{DeepseekV2DecodeState, MlaExecutionPath};
pub use moe::DeepseekV2Moe;

use moe::{ROUTER_DTYPE, Routes, router_diagnostics};
use sequence::{LayerKeys, SequenceKeys};

/// Returns the tensor names of the model's own generation for errors about an input.
fn input_names(config: &DeepseekV2Config) -> InputNames<'static> {
    if config.family() == V3 {
        InputNames {
            token_ids: "deepseek_v3.input_ids",
            token_mask: "deepseek_v3.token_mask",
            position_ids: "deepseek_v3.position_ids",
        }
    } else {
        InputNames {
            token_ids: "deepseek_v2.input_ids",
            token_mask: "deepseek_v2.token_mask",
            position_ids: "deepseek_v2.position_ids",
        }
    }
}

/// Owner named when a stateless tensor is on another device than the weights.
const PARAMETERS: &str = "DeepSeek model parameters";

/// Builds the rotary-translation context with DeepSeek's reference conventions.
///
/// The rotary sub-head is `qk_rope_head_dim` wide and always fully rotated;
/// the YaRN amplitude and the softmax correction follow DeepSeek's
/// `modeling_deepseek.py` (module documentation).
fn rope_context(config: &DeepseekV2Config) -> RopeContext {
    RopeContext::new(
        config.family(),
        config.qk_rope_head_dim,
        config.max_position_embeddings,
    )
    .with_rope_theta(config.rope_theta)
    .with_partial_rotary(PartialRotary::FullHeadOnly)
    .with_yarn_mscale_convention(YarnMscaleConvention::DeepSeekReference)
    .with_softmax_mscale(SoftmaxMscale::MscaleAllDimSquared)
}

/// Translates the configuration's rotary metadata and attention score scale.
///
/// Returns the executable [`RopeConfig`] and the softmax scale
/// `m(f, mscale_all_dim)^2 / sqrt(qk_nope_head_dim + qk_rope_head_dim)`.
/// Without RoPE metadata this is default RoPE with base 10,000 and
/// `m = 1`. Configuration validation runs this translation too, so a
/// validated configuration always translates.
///
/// DeepSeek's code has no `attention_factor`. Beside `mscale` or
/// `mscale_all_dim` the translator refuses this key, because nothing reads it.
/// A value that only repeats the amplitude of those keys is therefore dropped
/// first.
///
/// # Errors
///
/// Returns the translator's contextual configuration errors at
/// `<model_type>.rope.<field>`.
pub(crate) fn rope_and_softmax_scale(config: &DeepseekV2Config) -> Result<(RopeConfig, f64)> {
    let context = rope_context(config);
    let mut parameters = config.rope_scaling.clone().unwrap_or_default();
    if parameters.rope_type == RopeType::Yarn
        && (parameters.mscale.is_some() || parameters.mscale_all_dim.is_some())
        && magnitudes_agree(&parameters)
    {
        parameters.attention_factor = None;
    }
    let rope = parameters.to_rope_config(&context)?;
    let scale = (config.qk_head_dim() as f64).sqrt().recip()
        * parameters.softmax_scale_multiplier(&context)?;
    Ok((rope, scale))
}

/// One DeepSeek decoder layer.
///
/// With RMS norms `N₁` and `N₂`, latent attention, and a feed-forward network that is
/// dense or routed, it maps the residual stream `x` to `x' + FFN(N₂(x'))`, where
/// `x' = x + MLA(N₁(x))`.
#[derive(Module, Debug)]
pub struct DeepseekV2DecoderLayer<B: Backend> {
    /// Multi-head latent self-attention.
    pub self_attn: MultiLatentAttention<B>,
    /// Routed plus shared experts on sparse layers.
    pub sparse_mlp: Option<DeepseekV2Moe<B>>,
    /// Dense SwiGLU on the initial dense prefix.
    pub dense_mlp: Option<GatedFeedForward<B>>,
    /// RMS normalization before MLA.
    pub input_layernorm: RmsNorm<B>,
    /// RMS normalization before the dense or sparse feed-forward branch.
    pub post_attention_layernorm: RmsNorm<B>,
}

impl<B: Backend> DeepseekV2DecoderLayer<B> {
    /// Allocates one validated layer at its exact dense/MoE schedule position.
    ///
    /// `softmax_scale` is the translated attention score scale shared by
    /// every layer (see [`rope_and_softmax_scale`]).
    fn init(
        config: &DeepseekV2Config,
        layer_index: usize,
        softmax_scale: f64,
        device: &B::Device,
    ) -> Result<Self> {
        let mut attention = MultiLatentAttentionConfig::new(
            config.hidden_size,
            config.num_attention_heads,
            config.qk_nope_head_dim,
            config.qk_rope_head_dim,
            config.v_head_dim,
            config.kv_lora_rank,
            config.q_lora_rank,
        );
        // The norms of the two latents keep their fixed epsilon. The references
        // never pass `rms_norm_eps` to them.
        attention.bias = config.attention_bias;
        attention.softmax_scale = softmax_scale;
        let norm = || {
            RmsNormConfig::new(config.hidden_size)
                .with_epsilon(config.rms_norm_eps)
                .with_round_before_scale(true)
                .init(device)
        };
        let (sparse_mlp, dense_mlp) = if config.is_moe_layer(layer_index) {
            (Some(DeepseekV2Moe::init(config, device)?), None)
        } else {
            (
                None,
                Some(
                    GatedFeedForwardConfig::new(config.hidden_size, config.intermediate_size)
                        .init(device)?,
                ),
            )
        };
        Ok(Self {
            self_attn: attention.init(device)?,
            sparse_mlp,
            dense_mlp,
            input_layernorm: norm()?,
            post_attention_layernorm: norm()?,
        })
    }

    /// Runs block `index` on `[batch, token, hidden]` states over `keys`.
    ///
    /// Emits [`Self::activation_points`] in order. The block and its two branches run
    /// through [`Hooks::around`], so a consumer can replace or wrap each of them. Returns
    /// the new residual stream with the choices of the router. There are none from a dense
    /// block, nor where an added layer ran in place of the experts.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Checkpoint`] for a layer without exactly one feed-forward
    /// network, the errors of the modules and of `keys`, and those of the registered
    /// actions.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        index: usize,
        keys: &mut impl LayerKeys<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Option<Routes<B>>)> {
        let layer = Layer::decoder(index);
        let mut routes = None;
        let residual = hooks.apply(layer.residual_pre(), hidden)?;
        let hidden = hooks.around(layer.block(), residual, |residual, hooks| {
            let attended = self.attention_branch(residual.clone(), index, keys, hooks)?;
            let hidden = hooks.apply(layer.residual_mid(), residual + attended)?;
            let input = self.post_attention_layernorm.forward_with_hooks(
                hidden.clone(),
                layer.mlp_norm_scale(),
                hooks,
            )?;
            let input = hooks.apply(layer.mlp_input(), input)?;
            let output = hooks.around(layer.mlp(), input, |input, hooks| {
                match (&self.sparse_mlp, &self.dense_mlp) {
                    (Some(moe), None) => {
                        let output =
                            moe.forward_with_hooks(input, keys.token_mask(), layer, hooks)?;
                        routes = Some(output.routed.into());
                        Ok(output.hidden_state)
                    }
                    (None, Some(mlp)) => mlp.forward_with_hooks(input, layer, hooks),
                    _ => Err(Error::Checkpoint(
                        "DeepSeek layer has an invalid dense/MoE topology".into(),
                    )),
                }
            })?;
            Ok(hidden + hooks.apply(layer.mlp_output(), output)?)
        })?;
        Ok((hooks.apply(layer.residual_post(), hidden)?, routes))
    }

    /// Computes what the attention of block `index` adds to the residual stream.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward`].
    fn attention_branch(
        &self,
        residual: Tensor<B, 3>,
        index: usize,
        keys: &mut impl LayerKeys<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let layer = Layer::decoder(index);
        let input = self.input_layernorm.forward_with_hooks(
            residual,
            layer.attention_norm_scale(),
            hooks,
        )?;
        let input = hooks.apply(layer.attention_input(), input)?;
        let output = hooks.around(layer.attention(), input, |input, hooks| {
            let points = layer.self_attention();
            let projection = self.self_attn.project_with_angles_and_hooks(
                input,
                keys.angles(),
                points,
                hooks,
            )?;
            keys.attend(index, &self.self_attn, projection, points, hooks)
        })?;
        hooks.apply(layer.attention_output(), output)
    }

    /// Lists the points that the block emits as `layer`, in emission order.
    ///
    /// ```text
    /// residual.pre, attention_norm.scale, attention.input,
    ///   the attention's points (MultiLatentAttention::activation_points),
    ///   attention.output, residual.mid, mlp_norm.scale, mlp.input,
    ///   the points of the dense or the routed network, mlp.output, residual.post
    /// ```
    ///
    /// Every entry states the extents that the block fixes.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        let width = self.self_attn.config.hidden_size;
        let hidden = |point: Point<3>| point.with_channels(width);
        let mut points = vec![
            hidden(layer.residual_pre()),
            layer.attention_norm_scale().with_channels(1),
            hidden(layer.attention_input()),
        ];
        points.extend(self.self_attn.activation_points(layer.self_attention()));
        points.extend([
            hidden(layer.attention_output()),
            hidden(layer.residual_mid()),
            layer.mlp_norm_scale().with_channels(1),
            hidden(layer.mlp_input()),
        ]);
        if let Some(moe) = &self.sparse_mlp {
            points.extend(moe.activation_points(layer));
        }
        if let Some(mlp) = &self.dense_mlp {
            points.extend(mlp.activation_points(layer));
        }
        points.extend([hidden(layer.mlp_output()), hidden(layer.residual_post())]);
        points
    }
}

/// DeepSeek token embedding, decoder stack, and final RMS normalization.
#[derive(Module, Debug)]
pub struct DeepseekV2Model<B: Backend> {
    /// Token embedding table.
    pub embed_tokens: Embedding<B>,
    /// Ordered causal decoder layers.
    pub layers: Vec<DeepseekV2DecoderLayer<B>>,
    /// Final residual-stream RMS normalization.
    pub norm: RmsNorm<B>,
    /// Validated family configuration excluded from parameter records.
    #[module(skip)]
    pub config: DeepseekV2Config,
    /// Validated rotary algorithm shared by every MLA layer.
    #[module(skip)]
    pub rope: RopeConfig,
    /// Peak score-plane policy of the reference attention path.
    #[module(skip)]
    execution_policy: AttentionExecutionPolicy,
}

impl<B: Backend> DeepseekV2Model<B> {
    /// Initializes a full-precision graph from a validated local configuration.
    pub fn init(config: DeepseekV2Config, device: &B::Device) -> Result<Self> {
        ArchitectureConfig::validate(&config)?;
        let (rope, softmax_scale) = rope_and_softmax_scale(&config)?;
        let layers = (0..config.num_hidden_layers)
            .map(|index| DeepseekV2DecoderLayer::init(&config, index, softmax_scale, device))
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
            execution_policy: AttentionExecutionPolicy::default(),
        })
    }

    /// Builds the per-forward cosine/sine tables in the activation dtype.
    ///
    /// Frequencies depend on `evaluated_context` only for context-dependent
    /// scalings (dynamic NTK, LongRoPE); every other policy yields identical
    /// tables for any non-zero context.
    fn rotary_tables(
        &self,
        positions: Tensor<B, 2, Int>,
        evaluated_context: usize,
    ) -> Result<RotaryAngles<B>> {
        let frequencies = RotaryFrequencies::new(self.rope, evaluated_context)?;
        Ok(rotary_angles_from_frequencies(&frequencies, positions)?
            .to_dtype(self.embed_tokens.weight.val().dtype()))
    }

    /// Validates a public input once and resolves its positions and rotary extent.
    ///
    /// One device-to-host transfer covers token, mask, and position values.
    fn validate_public_input(
        &self,
        input: &CausalLmInput<B>,
    ) -> Result<(Tensor<B, 2, Int>, usize)> {
        let names = input_names(&self.config);
        let validated = validate_input(
            input,
            &self.embed_tokens.weight.lazy_device(),
            &InputContract::new(names, PARAMETERS, self.config.vocab_size)
                .with_position_limit(self.config.max_position_embeddings),
        )?;
        Ok((
            validated.require_positions(names.position_ids)?,
            validated.evaluated_context,
        ))
    }

    /// Runs the whole decoder on `[batch, token]` IDs over `keys`.
    ///
    /// Returns the final states and what `options` asks for beside them, all in the layout
    /// of `tokens`. Emits the embedding, the points of every block, and those of the final
    /// norm.
    ///
    /// # Errors
    ///
    /// Returns the errors of the blocks, of `keys`, and of the registered actions.
    fn run(
        &self,
        tokens: Tensor<B, 2, Int>,
        keys: &mut impl LayerKeys<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<BackboneOutput<B>> {
        let embedded = self.embed_tokens.forward(tokens);
        let mut hidden = hooks.apply(Stack::Decoder.embedding(), embedded)?;
        let mut block_states = Vec::new();
        let mut routers = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            if options.hidden_states {
                block_states.push(hidden.clone());
            }
            let (output, routes) = layer.forward(hidden, index, keys, hooks)?;
            hidden = output;
            if layer.sparse_mlp.is_some() && (options.router_logits || options.auxiliary_losses) {
                routers.push(routes);
            }
        }
        if options.hidden_states {
            block_states.push(hidden.clone());
        }
        Ok(BackboneOutput {
            hidden: self.normalize(hidden, hooks)?,
            block_states,
            routers,
        })
    }

    /// Applies the final norm to the residual stream after the last block.
    ///
    /// # Errors
    ///
    /// Returns the errors of the registered actions.
    fn normalize(&self, hidden: Tensor<B, 3>, hooks: &mut Hooks<'_, B>) -> Result<Tensor<B, 3>> {
        let scale = Stack::Decoder.final_norm_scale();
        let hidden = self.norm.forward_with_hooks(hidden, scale, hooks)?;
        hooks.apply(Stack::Decoder.final_norm(), hidden)
    }
}

/// What a pass of the backbone returns, in the layout of its tokens.
struct BackboneOutput<B: Backend> {
    /// States after the final norm, `[batch, token, hidden]`.
    hidden: Tensor<B, 3>,
    /// The embedding and the output of every block, if hidden states were requested.
    block_states: Vec<Tensor<B, 3>>,
    /// Choices of every router, if its scores or its loss were requested.
    ///
    /// An entry is `None` where an added layer ran in place of the experts.
    routers: Vec<Option<Routes<B>>>,
}

/// Decoder-only DeepSeek-V2 or DeepSeek-V3 language model.
#[derive(Module, Debug)]
pub struct DeepseekV2ForCausalLm<B: Backend> {
    /// DeepSeek transformer backbone.
    pub model: DeepseekV2Model<B>,
    /// Independent vocabulary projection, absent for tied embeddings.
    pub lm_head: Option<Projection<B>>,
}

impl<B: Backend> DeepseekV2ForCausalLm<B> {
    /// Initializes the complete causal language model.
    pub fn init(config: DeepseekV2Config, device: &B::Device) -> Result<Self> {
        let hidden = config.hidden_size;
        let vocabulary = config.vocab_size;
        let tied = config.tie_word_embeddings;
        Ok(Self {
            model: DeepseekV2Model::init(config, device)?,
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

    /// Applies one validated reference-attention workspace policy.
    ///
    /// The default is synchronized query chunking, which bounds the
    /// reference path's score planes for long prompts. Selecting
    /// [`AttentionExecutionPolicy::Unbounded`] evaluates each layer in one
    /// call. Autodiff backends always evaluate one call, because their tape
    /// retains every chunk anyway.
    ///
    /// # Errors
    ///
    /// Returns the policy's validation error.
    pub fn with_attention_execution_policy(
        mut self,
        policy: AttentionExecutionPolicy,
    ) -> Result<Self> {
        policy.validate()?;
        self.model.execution_policy = policy;
        Ok(self)
    }

    /// Returns the reference-attention workspace policy.
    #[must_use]
    pub const fn attention_execution_policy(&self) -> AttentionExecutionPolicy {
        self.model.execution_policy
    }

    /// Evaluates differentiable stateless inference or training math.
    ///
    /// `options.attentions` returns the `[batch, head, query, key]` probabilities of every
    /// layer. They are zero for queries and keys that are padding.
    ///
    /// # Errors
    ///
    /// Returns input validation errors and those of the modules.
    pub fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        if options.attentions {
            return self.forward_with_attentions(input, options);
        }
        self.run_sequence(&input, options, &mut Hooks::new())
    }

    /// Runs a complete pass that also returns the attention probabilities of every layer.
    ///
    /// They stay in the gradient graph, so that a loss may depend on them. A capture would
    /// detach them; an edit that changes nothing does not.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward`].
    fn forward_with_attentions(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        let attentions = RefCell::new(Vec::new());
        let mut hooks = Hooks::new();
        for pattern in attention_patterns(self.model.layers.len()) {
            hooks.edit(pattern, |probabilities| {
                attentions.borrow_mut().push(probabilities.clone());
                probabilities
            });
        }
        let options = ForwardOptions {
            attentions: false,
            ..options.clone()
        };
        let mut output = self.forward_with_hooks(input, &options, &mut hooks)?;
        drop(hooks);
        output.attentions = attentions.into_inner();
        Ok(output)
    }

    /// Runs one complete pass inside the caller's hook scope, if there is one.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward`] and of the registered actions.
    fn run_sequence(
        &self,
        input: &CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let mask = input.token_mask.as_ref();
        let (positions, context) = self.model.validate_public_input(input)?;
        let mut keys = SequenceKeys::causal(&self.model, positions, context, mask)?;
        let states = self
            .model
            .run(input.token_ids.clone(), &mut keys, options, hooks)?;
        let selected = select_hidden(states.hidden.clone(), mask, &options.logits)?;
        self.finish(states, selected, mask, options)
    }

    /// Builds the output of a call from `states` in the caller's columns.
    ///
    /// `selected` are the final states whose logits were requested. The balance losses
    /// leave out the columns that `mask` marks as padding.
    ///
    /// # Errors
    ///
    /// Returns the errors of the readout and of the balance losses.
    fn finish(
        &self,
        states: BackboneOutput<B>,
        selected: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        let routers = states.routers.into_iter().map(|routes| match routes {
            Some(routes) => router_diagnostics(routes, mask, options, self.config()),
            None => Ok(RouterDiagnostics {
                logits: None,
                load_balancing_loss: None,
                z_loss: None,
            }),
        });
        let mut hidden_states = states.block_states;
        if options.hidden_states {
            hidden_states.push(states.hidden.clone());
        }
        Ok(CausalLmOutput {
            logits: self.project_logits(selected)?,
            final_hidden_state: options.hidden_states.then_some(states.hidden),
            hidden_states,
            attentions: Vec::new(),
            routers: routers.collect::<Result<_>>()?,
            load_balancing_loss: None,
        })
    }

    /// Returns the validated checkpoint configuration.
    #[must_use]
    pub const fn config(&self) -> &DeepseekV2Config {
        &self.model.config
    }

    /// Applies the independent or tied vocabulary projection, returning F32 logits.
    fn project_logits(&self, hidden: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        self.readout()?.unembed(hidden)
    }
}

#[cfg(test)]
#[path = "model_tests_support.rs"]
/// Deterministic tiny topology and checkpoint weights shared by family tests.
pub(crate) mod tests_support;

#[cfg(test)]
/// Hugging Face Transformers 5.2 goldens for the tiny reference topologies.
mod goldens;

#[cfg(test)]
/// Tiny-model logit and routing parity with Hugging Face DeepSeek-V2 and V3.
mod reference_tests;

#[cfg(test)]
#[path = "model_tests.rs"]
/// Forward diagnostics, reference parity, routing, and input-validation regressions.
mod tests;
