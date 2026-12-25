//! The executable gpt-oss decoder graph.
//!
//! # One block for every path
//!
//! A block (see the [`architecture`](super::GptOssArchitecture) translation
//! table) is
//!
//! ```text
//! a  = Attn(N₁(x))      rotated queries/keys, learned sinks, global or sliding keys
//! x' = x + a
//! y  = x' + MoE(N₂(x'))
//! MoE(u) = Σ_{j ∈ top-K(z)} softmax(z_S)_j · E_j(u),   z = u Wᵣᵀ + bᵣ
//! E_j(u) = down_j((clamp(up_j u, ±7) + 1) · g · σ(1.702 g)),   g = min(gate_j u, 7)
//! ```
//!
//! The code of the first three lines is shared with Qwen3-MoE. This module names the
//! norms, the attention, and the experts that they run. Complete, hooked, staged, and
//! cached passes all use that one block and differ only in where attention finds its keys:
//! the `sequence` submodule attends over the input's own tokens with causal, sliding, and
//! padding masks, and the `decode` submodule over full-storage and sliding-ring KV caches.
//!
//! # Shared components
//!
//! Attention is the crate's [`GroupedQueryAttention`] with learned sinks
//! (native KV heads, fused kernels with the sink folded in as an extra key,
//! or the eager F32-softmax graph); masks come from
//! [`AttentionConnectivity`]; RoPE from the shared translator and
//! [`RotaryFrequencies`]; routing from [`RouterConfig`]
//! (top-k-then-softmax); dispatch from the crate's memory-bounded
//! `dispatch_routed_experts`; and each expert is a
//! [`GatedFeedForward`] evaluated with [`ClampedSwiGlu`].
//!
//! # Tensor axes and precision
//!
//! Tokens and positions are `[batch, token]`, residuals `[batch, token, d]`,
//! queries `[batch, H, token, h]`, keys and values keep their native
//! `[batch, K, token, h]` heads, router logits are `[batch, token, E]`, and
//! logits `[batch, selected, V]`. RMSNorm reduces and scales in F32 and
//! rounds once. Rotary tables are built once per call in F32 and rounded to
//! the activation dtype, as the reference rounds `cos`/`sin` to `x.dtype`.
//! Router logits are projected in the activation dtype and ranked and
//! normalized in F32; the selected weights are rounded to the activation
//! dtype before they scale expert outputs, as the reference's weights are.
//!
//! # Padding
//!
//! Padding never consumes a position: implicit positions are valid-token
//! ordinals, and a padded key is excluded from every query. A padded query
//! still attends to the valid keys up to its ordinal, and the sinks give
//! every row probability mass, so padded outputs stay finite. They are
//! unspecified. In a hooked pass, every point that an action reads is zero there.

use burn::{
    module::Module,
    nn::{Embedding, EmbeddingConfig, LinearConfig, LinearLayout},
    tensor::{DType, Int, Tensor, activation::softmax, backend::Backend},
};

use crate::{
    CausalLmInput, CausalLmOutput, Error, ForwardOptions, Result, TokenMask,
    architecture::{Activation, ModelWeights},
    attention::{AttentionConnectivity, AttentionPrecisionMode, GroupedQueryAttention},
    feed_forward::{ClampedSwiGlu, GatedFeedForward},
    intervention::{Hooks, Layer, PointInfo},
    layout,
    moe::{
        RoutedExpertPrecision, RouterConfig, deterministic_top_k, dispatch_routed_experts,
        experts::GatedExperts,
        hooks::{MoeHooks, route, sized_sparse_points},
        load_balancing_loss, router_logits,
    },
    normalization::RmsNorm,
    operations,
    position::{RotaryAngles, RotaryFrequencies, rotary_angles_from_frequencies},
    projection::{Projection, rows::flattened_rows},
};

use super::architecture::GptOssArchitecture;
use super::config::GptOssConfig;
use crate::models::{
    llama::model::graph::attention_patterns,
    shared::{
        InputContract, InputNames,
        patterns::with_attention_patterns,
        routed_decoder::{Diagnostics, MlpOutput, Requested, RoutedLayer, RoutedStack},
        select_hidden, validate_input,
    },
};

mod decode;
mod experiment;
mod sequence;
#[cfg(test)]
pub(crate) mod test_support;
mod weights;

pub use decode::GptOssDecodeState;
use sequence::SequenceKeys;

/// Tensor names reported by input errors.
pub(super) const INPUT_NAMES: InputNames<'static> = InputNames {
    token_ids: "gpt_oss.input_ids",
    token_mask: "gpt_oss.token_mask",
    position_ids: "gpt_oss.position_ids",
};

/// Owner named when an input lives on another device than the parameters.
const PARAMETERS: &str = "gpt-oss model parameters";

// One block.

/// The routed feed-forward network of one block: a biased router and `E` experts.
///
/// Expert `e` keeps the reference's input-major weights in Burn's row layout:
/// `gate_proj` and `up_proj` are `[d, f]` (the even and odd columns of the
/// checkpoint's `gate_up_proj[e]`) and `down_proj` is `[f, d]`, each with a
/// bias. The experts' `activation` field is unused: [`ClampedSwiGlu`]
/// defines their complete nonlinearity.
#[derive(Module, Debug)]
pub struct GptOssSparseMlp<B: Backend> {
    /// Router projection `[E, d]` (column layout) with bias `[E]`.
    pub router: Projection<B>,
    /// Routed experts in expert-ID order.
    pub experts: Vec<GatedFeedForward<B>>,
    /// Top-k-then-softmax routing policy.
    #[module(skip)]
    pub routing: RouterConfig,
    /// The experts' clamped gated unit.
    #[module(skip)]
    pub glu: ClampedSwiGlu,
}

impl<B: Backend> GptOssSparseMlp<B> {
    /// Allocates the router and experts of a validated architecture.
    fn init(architecture: &GptOssArchitecture, device: &B::Device) -> Result<Self> {
        let (hidden, width) = (architecture.hidden_size, architecture.intermediate_size);
        let expert_projection = |input, output| {
            operations::init_linear(
                &LinearConfig::new(input, output)
                    .with_bias(true)
                    .with_layout(LinearLayout::Row),
                device,
            )
        };
        let experts = (0..architecture.experts)
            .map(|_| GatedFeedForward {
                gate_proj: expert_projection(hidden, width),
                up_proj: expert_projection(hidden, width),
                down_proj: expert_projection(width, hidden),
                activation: Activation::Silu,
            })
            .collect();
        Ok(Self {
            router: operations::init_linear(
                &LinearConfig::new(hidden, architecture.experts)
                    .with_bias(true)
                    .with_layout(LinearLayout::Col),
                device,
            ),
            experts,
            routing: architecture.router_config(),
            glu: architecture.glu,
        })
    }

    /// Lists the points of [`Self::forward_with_hooks`] for `layer`, in emission order.
    ///
    /// They are the router's scores, the experts that it chooses, and their weights,
    /// neurons, and weighted outputs (see [`Layer::router_logits`]). Every entry states
    /// the extents that the module fixes, without drawing a parameter.
    #[must_use]
    pub fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        // The router's matrix has one row of `d` elements per expert.
        let elements = self.router.weight.lazy_shape().num_elements();
        let width = elements.checked_div(self.experts.len()).unwrap_or(0);
        let slots = self.routing.experts_per_token;
        sized_sparse_points(layer, false, &self.bank(), slots, width)
    }

    /// Returns the experts with their clamped unit.
    fn bank(&self) -> GatedExperts<'_, B> {
        GatedExperts {
            experts: &self.experts,
            unit: Some(&self.glu),
        }
    }

    /// Routes and evaluates `[batch, token, d]` states, emitting the expert points of `layer`.
    ///
    /// Returns the `[batch, token, d]` mixture and the raw `[batch, token, E]`
    /// router logits (after any edit at `mlp.router_logits`). Expert outputs
    /// are weighted and accumulated in the activation dtype, in ascending
    /// expert order, as the reference's `index_add_` loop does. With empty
    /// hooks every emission is a no-op.
    ///
    /// Every column counts as a token here. [`GptOssForCausalLm`] also tells its blocks
    /// which columns are padding, so that the experts' points read zero there.
    ///
    /// # Errors
    ///
    /// Returns routing errors (including a non-finite router score, reported
    /// with its token) and expert projection errors.
    pub fn forward_with_hooks(
        &self,
        input: Tensor<B, 3>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Tensor<B, 3>)> {
        self.forward_padded(input, None, layer, hooks)
    }

    /// [`Self::forward_with_hooks`] for a pass whose `token_mask` marks its tokens.
    fn forward_padded(
        &self,
        input: Tensor<B, 3>,
        token_mask: Option<&TokenMask<B>>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Tensor<B, 3>)> {
        let [batch, tokens, hidden] = input.dims();
        let rows = batch * tokens;
        let dtype = input.dtype();
        let token_rows = flattened_rows(&self.experts, [batch, tokens], &input.device());
        let experts = self.routing.experts;
        let mut hooks = MoeHooks::new(hooks, layer, [batch, tokens], token_mask)?;
        let flat = input.clone().reshape([rows, hidden]);
        let logits = router_logits(input, &self.router, self.routing.policy.projection)?;
        let logits = logits.reshape([rows, experts]);
        let (logits, decision) = route(Some(&mut hooks), &self.routing, logits, None)?;
        let dispatch = dispatch_routed_experts(
            flat,
            token_rows.as_ref(),
            decision.weights.cast(dtype),
            decision.experts,
            Some(decision.non_finite_tokens),
            &self.bank(),
            RoutedExpertPrecision::uniform(dtype),
            Some(&mut hooks),
        )?;
        Ok((
            layout::reshape(dispatch.hidden_state, [batch, tokens, hidden]),
            layout::reshape(logits, [batch, tokens, experts]),
        ))
    }
}

/// One gpt-oss decoder block.
#[derive(Module, Debug)]
pub struct GptOssDecoderLayer<B: Backend> {
    /// Grouped-query self-attention with biases and learned sinks.
    pub self_attn: GroupedQueryAttention<B>,
    /// Routed clamped-SwiGLU experts.
    pub mlp: GptOssSparseMlp<B>,
    /// RMSNorm before attention.
    pub input_layernorm: RmsNorm<B>,
    /// RMSNorm before the routed experts.
    pub post_attention_layernorm: RmsNorm<B>,
    /// Which earlier keys a query may see, on top of causality and padding.
    #[module(skip)]
    pub connectivity: AttentionConnectivity,
}

impl<B: Backend> GptOssDecoderLayer<B> {
    /// Allocates block `index` of a validated architecture.
    fn init(architecture: &GptOssArchitecture, index: usize, device: &B::Device) -> Result<Self> {
        Ok(Self {
            self_attn: architecture.attention_config().init(device)?,
            mlp: GptOssSparseMlp::init(architecture, device)?,
            input_layernorm: architecture
                .rms_norm(architecture.hidden_size)
                .init(device)?,
            post_attention_layernorm: architecture
                .rms_norm(architecture.hidden_size)
                .init(device)?,
            connectivity: architecture.layers[index],
        })
    }

    /// Lists the points this block emits as block `index`, in emission order.
    ///
    /// They follow the residual stream through both branches: each norm's divisor and
    /// result, the points of [`GroupedQueryAttention::activation_points`] with the
    /// probability of the sinks, those of [`GptOssSparseMlp::activation_points`], and what
    /// each branch adds. The pattern leaves out the sink, so its rows sum to `1 - p_sink`.
    /// Every entry states the extents that the block fixes.
    #[must_use]
    pub fn activation_points(&self, index: usize) -> Vec<PointInfo> {
        RoutedLayer::points(self, index)
    }
}

impl<B: Backend> RoutedLayer<B> for GptOssDecoderLayer<B> {
    /// Returns the norm of what attention reads.
    fn attention_norm(&self) -> &RmsNorm<B> {
        &self.input_layernorm
    }

    /// Returns the self-attention with learned sinks.
    fn attention(&self) -> &GroupedQueryAttention<B> {
        &self.self_attn
    }

    /// Returns the norm of what the experts read.
    fn mlp_norm(&self) -> &RmsNorm<B> {
        &self.post_attention_layernorm
    }

    /// Returns the number of experts, which every block has.
    fn experts(&self) -> Option<usize> {
        Some(self.mlp.experts.len())
    }

    /// Runs the routed experts and returns the router's raw scores.
    fn mlp(
        &self,
        input: Tensor<B, 3>,
        tokens: Option<&TokenMask<B>>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<MlpOutput<B>> {
        let (output, logits) = self.mlp.forward_padded(input, tokens, layer, hooks)?;
        Ok((output, Some(logits)))
    }

    /// Lists the points of the routed experts.
    fn mlp_points(&self, layer: Layer) -> Vec<PointInfo> {
        self.mlp.activation_points(layer)
    }
}

// The backbone.

/// Token embedding, decoder blocks, and final RMSNorm.
#[derive(Module, Debug)]
pub struct GptOssModel<B: Backend> {
    /// Token embedding table `[V, d]`.
    pub embed_tokens: Embedding<B>,
    /// Decoder blocks in order.
    pub layers: Vec<GptOssDecoderLayer<B>>,
    /// Final RMSNorm.
    pub norm: RmsNorm<B>,
    /// Checkpoint configuration, excluded from parameter records.
    #[module(skip)]
    pub config: GptOssConfig,
    /// Validated executable topology derived from `config`.
    #[module(skip)]
    pub architecture: GptOssArchitecture,
}

impl<B: Backend> GptOssModel<B> {
    /// Allocates a randomly initialized backbone for a validated configuration.
    fn init(config: GptOssConfig, device: &B::Device) -> Result<Self> {
        let architecture = config.architecture()?;
        let layers = (0..architecture.num_layers())
            .map(|index| GptOssDecoderLayer::init(&architecture, index, device))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embed_tokens: EmbeddingConfig::new(architecture.vocab_size, architecture.hidden_size)
                .init(device),
            layers,
            norm: architecture
                .rms_norm(architecture.hidden_size)
                .init(device)?,
            config,
            architecture,
        })
    }

    /// Returns the stateless input contract: valid-token ordinal positions below the trained context.
    fn input_contract(&self) -> InputContract<'static> {
        InputContract::new(INPUT_NAMES, PARAMETERS, self.architecture.vocab_size)
            .with_position_limit(self.architecture.max_position_embeddings)
    }

    /// Returns the activation dtype, which is the embedding table's dtype.
    pub(super) fn activation_dtype(&self) -> DType {
        self.embed_tokens.weight.val().dtype()
    }

    /// Builds the rotary tables of one call in the activation dtype.
    ///
    /// Frequencies are evaluated once on the host for `evaluated_context`,
    /// angles once on the device in F32, and the tables rounded once to the
    /// activation dtype; every block then shares them.
    pub(super) fn rotary_tables(
        &self,
        positions: Tensor<B, 2, Int>,
        evaluated_context: usize,
    ) -> Result<RotaryAngles<B>> {
        let frequencies = RotaryFrequencies::new(self.architecture.rope, evaluated_context)?;
        Ok(rotary_angles_from_frequencies(&frequencies, positions)?
            .to_dtype(self.activation_dtype()))
    }

    /// Borrows the parts that the shared passes run.
    const fn stack(&self) -> RoutedStack<'_, B, GptOssDecoderLayer<B>> {
        RoutedStack {
            embedding: &self.embed_tokens,
            layers: self.layers.as_slice(),
            norm: &self.norm,
        }
    }

    /// Runs a complete pass over the input's own tokens inside the caller's hook scope.
    fn run(
        &self,
        input: &CausalLmInput<B>,
        requested: Requested,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Diagnostics<B>)> {
        let device = self.embed_tokens.weight.lazy_device();
        let validated = validate_input(input, &device, &self.input_contract())?;
        let positions = validated.require_positions(INPUT_NAMES.position_ids)?;
        let angles = self.rotary_tables(positions, validated.evaluated_context)?;
        // A mask proven all-valid is dropped: global layers then keep the
        // fused causal path and build no plane.
        let padding = input.token_mask.as_ref().filter(|_| !validated.fully_valid);
        let mut keys = SequenceKeys::new(self, angles, padding, input.token_ids.dims())?;
        self.stack()
            .run(input.token_ids.clone(), &mut keys, requested, hooks)
    }
}

// The causal language model.

/// An OpenAI gpt-oss decoder-only mixture-of-experts language model.
#[derive(Module, Debug)]
pub struct GptOssForCausalLm<B: Backend> {
    /// Embedding, blocks, and final norm.
    pub model: GptOssModel<B>,
    /// Independent vocabulary projection `[V, d]`; `None` when tied to the embedding.
    pub lm_head: Option<Projection<B>>,
}

impl<B: Backend> GptOssForCausalLm<B> {
    /// Validates `config` and allocates a randomly initialized model.
    ///
    /// Load weights with [`Self::load_checkpoint`] or the automatic registry.
    ///
    /// # Errors
    ///
    /// Returns the configuration's validation error or a parameter
    /// allocation error.
    pub fn init(config: GptOssConfig, device: &B::Device) -> Result<Self> {
        let model = GptOssModel::init(config, device)?;
        let architecture = &model.architecture;
        let lm_head = (!architecture.tie_word_embeddings).then(|| {
            operations::init_linear(
                &LinearConfig::new(architecture.hidden_size, architecture.vocab_size)
                    .with_bias(false)
                    .with_layout(LinearLayout::Col),
                device,
            )
        });
        Ok(Self { model, lm_head })
    }

    /// Returns the checkpoint configuration.
    #[must_use]
    pub const fn config(&self) -> &GptOssConfig {
        &self.model.config
    }

    /// Returns the validated executable topology.
    #[must_use]
    pub const fn architecture(&self) -> &GptOssArchitecture {
        &self.model.architecture
    }

    /// Selects the attention operation graph of every layer.
    ///
    /// [`AttentionPrecisionMode::EagerFp32Softmax`] materializes scores and runs
    /// softmax (with the sink column) in F32 as the eager reference does. The default
    /// backend graph uses fused kernels with the sink folded in as an extra key. It
    /// materializes the scores of a layer only when an action, or
    /// [`ForwardOptions::attentions`], reads them, the pattern, or the sinks' probability.
    #[must_use]
    pub fn with_attention_precision(mut self, mode: AttentionPrecisionMode) -> Self {
        for layer in &mut self.model.layers {
            layer.self_attn.precision_mode = mode;
        }
        self
    }

    /// Evaluates the stateless, differentiable forward pass.
    ///
    /// Implicit positions are valid-token ordinals, so left padding does not
    /// shift rotary phases. `options.router_logits` (or the configuration's
    /// `output_router_logits`) returns every block's raw router logits;
    /// `options.auxiliary_losses` returns the reference's stack-wide
    /// load-balancing objective, without its training coefficient.
    /// `options.attentions` captures every block's attention pattern, which
    /// materializes the attention matrices.
    ///
    /// # Errors
    ///
    /// Returns input validation errors (see `models::shared`) and routing errors.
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
        Requested::new(options, self.config().output_router_logits)
    }

    /// Computes the load-balancing loss over the `routers` that ran.
    ///
    /// Their `[batch, token, E]` scores align with `tokens`, which excludes padding.
    fn auxiliary_loss(
        &self,
        routers: &[Tensor<B, 3>],
        tokens: Option<&TokenMask<B>>,
    ) -> Result<Tensor<B, 1>> {
        gpt_oss_load_balancing_loss(routers, self.architecture().experts_per_token, tokens)
    }

    /// Applies the independent or tied vocabulary projection to `[batch, token, d]`.
    pub(super) fn project_logits(&self, hidden: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        self.readout()?.unembed(hidden)
    }
}

/// Computes the reference's load-balancing objective over every block.
///
/// Transformers' `load_balancing_loss_func` concatenates the raw router
/// logits of all blocks, applies one softmax `p = softmax(z)`, re-selects the
/// top `K` experts of `p`, and returns
/// `E · Σ_{j,e} mean_t(a[t,j,e]) · mean_t(p[t,e])` with the token mask
/// excluding padding from both means (the shared
/// [`load_balancing_loss`]). The training coefficient
/// `router_aux_loss_coef` is left to the caller.
///
/// # Errors
///
/// Returns a configuration error without router logits, and the shape or
/// device errors of [`load_balancing_loss`].
pub fn gpt_oss_load_balancing_loss<B: Backend>(
    router_logits: &[Tensor<B, 3>],
    experts_per_token: usize,
    token_mask: Option<&TokenMask<B>>,
) -> Result<Tensor<B, 1>> {
    if router_logits.is_empty() {
        return Err(Error::configuration(
            "gpt_oss.auxiliary_loss.router_logits",
            "requires at least one block's router logits",
        ));
    }
    let [_, _, experts] = router_logits[0].dims();
    if experts_per_token == 0 || experts_per_token > experts {
        return Err(Error::configuration(
            "gpt_oss.auxiliary_loss.experts_per_token",
            format!("must be in 1..={experts}"),
        ));
    }
    let stacked = Tensor::cat(
        router_logits
            .iter()
            .map(|logits| logits.clone().cast(DType::F32))
            .collect(),
        0,
    );
    let (_, selected) = deterministic_top_k(softmax(stacked.clone(), 2), experts_per_token);
    let stacked_mask = token_mask.map(|mask| {
        TokenMask::new(Tensor::cat(
            vec![mask.as_tensor().clone(); router_logits.len()],
            0,
        ))
    });
    load_balancing_loss(stacked, selected, stacked_mask.as_ref())
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
