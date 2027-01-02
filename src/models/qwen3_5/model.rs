//! Burn implementation of the Qwen3.5/Qwen3.8 text decoder.
//!
//! The architecture is a pre-normalized residual decoder. Three Gated DeltaNet
//! layers normally alternate with one gated full-attention layer, while every
//! layer shares the same dense SwiGLU feed-forward topology. Qwen3.8 stores
//! zero-centered RMSNorm parameters (`scale = 1 + weight`) throughout the text
//! decoder and rotates only a prefix of each full-attention head.
//!
//! This module owns exact family wiring. Projection, rotary, attention,
//! DeltaNet, feed-forward, and normalization mathematics remain in shared
//! modules so custom experiments can recombine them without model-name checks.
//!
//! # Hooks
//!
//! Complete, staged, and cached passes run the same block (`block.rs`), so all of them emit
//! the points of [`Qwen3_5TextModel::activation_points`], and all of them run the layers
//! that a consumer put in the place of a block, a mixer, or a feed-forward network. The
//! multi-token-prediction head and the speculative decoder have no hooks: the head is a
//! model of its own beside the decoder, and a drafted token may be taken back.

use std::ops::Range;

use burn::{
    module::{Module, Param},
    nn::{Embedding, EmbeddingConfig, LinearConfig, LinearLayout},
    tensor::{DType, Int, Tensor, backend::Backend},
};

use crate::{
    ArchitectureConfig, CausalLmInput, CausalLmOutput, Error, ForwardOptions, Result,
    architecture::{HookedModel, ModelWeights, StagedModel, TokenMask},
    attention::{AttentionOutputGate, GroupedQueryAttention, GroupedQueryAttentionConfig},
    delta_net::{GatedDeltaNet, GatedDeltaNetConfig},
    experiment::{ExecutionContext, HiddenState},
    feed_forward::{GatedFeedForward, GatedFeedForwardConfig},
    intervention::{Component, Hooks, Layer, Point, PointInfo, PointValidity, Stack},
    normalization::{RmsNorm, RmsNormConfig},
    operations,
    position::RopeConfig,
    projection::Projection,
};

use super::{Qwen3_5LayerType, Qwen3_5TextConfig};
use crate::models::{
    llama::model::graph::decoder_components,
    shared::{
        DeferredChecks, InputContract, InputNames, ValidatedInput, check_nonempty_mask,
        ensure_same_device,
        hooked::{final_points, normalize_final},
        padding::{padding_validity, run_padded},
        patterns::{reject_nested_attentions, with_attention_patterns, without_attention},
        select_hidden, validate_input,
    },
};

pub(crate) mod batch;
mod block;
mod decode;
mod mtp;
mod speculative;
mod weights;

use block::{CompletePass, PositionTables};
pub use decode::{Qwen3_5DecodeState, Qwen3_5LayerCache};
pub use mtp::{Qwen3_5Mtp, Qwen3_5MtpOutput, Qwen3_5MtpPrediction};
pub use speculative::{
    Qwen3_5SpeculativeConfig, Qwen3_5SpeculativeDecoder, Qwen3_5SpeculativeOutput,
};

/// Tensor names reported by Qwen3.5 input errors.
const INPUT_NAMES: InputNames<'static> = InputNames {
    token_ids: "qwen.input_ids",
    token_mask: "qwen.token_mask",
    position_ids: "qwen.position_ids",
};

/// Owner named when a stateless tensor is on another device than the weights.
const PARAMETERS: &str = "Qwen3.5 model parameters";

/// One Qwen decoder block with exactly one active sequence mixer.
#[derive(Module, Debug)]
pub struct Qwen3_5DecoderLayer<B: Backend> {
    /// Gated DeltaNet module for a linear-attention layer.
    pub linear_attn: Option<GatedDeltaNet<B>>,
    /// Gated GQA module for a full-attention layer.
    pub self_attn: Option<GroupedQueryAttention<B>>,
    /// Dense SwiGLU feed-forward network.
    pub mlp: GatedFeedForward<B>,
    /// Zero-centered RMSNorm before the sequence mixer.
    pub input_layernorm: RmsNorm<B>,
    /// Zero-centered RMSNorm before the feed-forward network.
    pub post_attention_layernorm: RmsNorm<B>,
    /// Serialized mixer schedule entry; it owns no parameters.
    #[module(skip)]
    pub layer_type: Qwen3_5LayerType,
}

impl<B: Backend> Qwen3_5DecoderLayer<B> {
    /// Initializes the block selected by one schedule entry.
    pub(super) fn init(
        config: &Qwen3_5TextConfig,
        layer_type: Qwen3_5LayerType,
        device: &B::Device,
    ) -> Result<Self> {
        let norm = || {
            RmsNormConfig::new(config.hidden_size)
                .with_epsilon(config.rms_norm_eps)
                .with_zero_centered(true)
                .init(device)
        };
        let (linear_attn, self_attn) = match layer_type {
            Qwen3_5LayerType::LinearAttention => {
                let mut delta = GatedDeltaNetConfig::new(
                    config.hidden_size,
                    config.linear_num_key_heads,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim,
                    config.linear_value_head_dim,
                );
                delta.convolution_kernel = config.linear_conv_kernel_dim;
                delta.normalization_epsilon = config.rms_norm_eps;
                (Some(delta.init(device)?), None)
            }
            Qwen3_5LayerType::FullAttention => {
                let mut attention = GroupedQueryAttentionConfig::new(
                    config.hidden_size,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                );
                attention.bias = config.attention_bias;
                attention.query_key_norm_epsilon = Some(config.rms_norm_eps);
                attention.query_key_norm_zero_centered = true;
                attention.output_gate = if config.attn_output_gate {
                    AttentionOutputGate::Sigmoid
                } else {
                    AttentionOutputGate::None
                };
                (None, Some(attention.init(device)?))
            }
        };
        Ok(Self {
            linear_attn,
            self_attn,
            mlp: GatedFeedForwardConfig::new(config.hidden_size, config.intermediate_size)
                .init(device)?,
            input_layernorm: norm()?,
            post_attention_layernorm: norm()?,
            layer_type,
        })
    }

    /// Evaluates one stateless residual block from an existing hidden tensor.
    ///
    /// This can be used to run a prefix or splice custom processing between
    /// blocks. `hidden` is `[batch, sequence, hidden_size]`; `positions` is
    /// `[batch, sequence]`. Positions, padding, and rotary conventions must be
    /// consistent with the surrounding blocks. `evaluated_context` must exceed
    /// every position ID and remain consistent across blocks for rotary scaling.
    /// DeltaNet and full attention both preserve the family's causal behavior.
    /// Hooks do not run here; [`Qwen3_5TextModel::run_layers_with_hooks`] runs one
    /// block of a decoder with them.
    pub fn forward(
        &self,
        hidden: Tensor<B, 3>,
        positions: Tensor<B, 2, Int>,
        token_mask: Option<&TokenMask<B>>,
        rope: RopeConfig,
        evaluated_context: usize,
    ) -> Result<Tensor<B, 3>> {
        let [batch, sequence, width] = hidden.dims();
        let expected_width = self.width();
        if batch == 0 || sequence == 0 || width != expected_width {
            return Err(Error::shape(
                "qwen.block.hidden",
                format!("non-empty [batch, sequence, {expected_width}]"),
                format!("{:?}", hidden.dims()),
            ));
        }
        if positions.dims() != [batch, sequence] {
            return Err(Error::shape(
                "qwen.block.positions",
                format!("[{batch}, {sequence}]"),
                format!("{:?}", positions.dims()),
            ));
        }
        let device = self.input_layernorm.weight.lazy_device();
        ensure_same_device("qwen.block.hidden", &hidden.device(), &device, PARAMETERS)?;
        let projection_dtype = self.mlp.gate_proj.weight.val().dtype();
        if !matches!(projection_dtype, DType::QFloat(_)) {
            ensure_model_dtype("qwen.block.hidden", hidden.dtype(), projection_dtype)?;
        }
        ensure_same_device(
            "qwen.block.positions",
            &positions.device(),
            &device,
            PARAMETERS,
        )?;
        if let Some(mask) = token_mask {
            ensure_same_device(
                "qwen.block.token_mask",
                &mask.as_tensor().device(),
                &device,
                PARAMETERS,
            )?;
        }
        let mut checks = DeferredChecks::new();
        check_nonempty_mask(
            &mut checks,
            token_mask,
            batch,
            sequence,
            INPUT_NAMES.token_mask,
        )?;
        checks.values_below(
            &positions,
            evaluated_context,
            INPUT_NAMES.position_ids,
            "position",
        );
        checks.run("qwen.block")?;
        let full_attention = self.layer_type == Qwen3_5LayerType::FullAttention;
        let tables = PositionTables::new(
            full_attention.then_some(rope),
            &positions,
            token_mask,
            evaluated_context,
            hidden.dtype(),
        )?;
        let mut pass = CompletePass {
            tables,
            ropes: &[rope],
            token_mask,
            context: None,
        };
        self.run(hidden, 0, &mut pass, &mut Hooks::new())
    }
}

/// Parameterized Qwen text backbone without the vocabulary projection.
#[derive(Module, Debug)]
pub struct Qwen3_5TextModel<B: Backend> {
    /// Token embedding table.
    pub embed_tokens: Embedding<B>,
    /// Ordered hybrid decoder blocks.
    pub layers: Vec<Qwen3_5DecoderLayer<B>>,
    /// Final zero-centered RMSNorm.
    pub norm: RmsNorm<B>,
    /// Validated family configuration excluded from parameter records.
    #[module(skip)]
    pub config: Qwen3_5TextConfig,
    /// Validated partial rotary configuration, which cached passes use for every block.
    #[module(skip)]
    pub rope: RopeConfig,
    /// Rotary configuration for each block, allowing edited attention head widths.
    ///
    /// Stateless passes use it. Cached passes refuse a model in which that of a full-attention
    /// block differs from [`Self::rope`].
    #[module(skip)]
    pub layer_rope: Vec<RopeConfig>,
    /// Whether this backbone was built for the homogeneous family cache layout.
    #[module(skip)]
    pub(crate) supports_family_cache: bool,
}

impl<B: Backend> Qwen3_5TextModel<B> {
    /// Validates a public input and resolves Qwen's valid-token-ordinal positions.
    ///
    /// Token IDs, the mask, and positions are checked against the vocabulary
    /// and the declared context with a single device-to-host readback.
    fn validate_public_input(&self, input: &CausalLmInput<B>) -> Result<ValidatedInput<B>> {
        validate_input(
            input,
            &self.embed_tokens.weight.lazy_device(),
            &InputContract::new(INPUT_NAMES, PARAMETERS, self.config.vocab_size)
                .with_position_limit(self.config.max_position_embeddings),
        )
    }

    /// Initializes lazy parameters for the exact configured hybrid schedule.
    pub fn init(config: Qwen3_5TextConfig, device: &B::Device) -> Result<Self> {
        ArchitectureConfig::validate(&config)?;
        let rope = config.rope_config()?;
        let layers = config
            .resolved_layer_types()
            .into_iter()
            .map(|layer_type| Qwen3_5DecoderLayer::init(&config, layer_type, device))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embed_tokens: EmbeddingConfig::new(config.vocab_size, config.hidden_size).init(device),
            layers,
            norm: RmsNormConfig::new(config.hidden_size)
                .with_epsilon(config.rms_norm_eps)
                .with_zero_centered(true)
                .init(device)?,
            layer_rope: vec![rope; config.num_hidden_layers],
            supports_family_cache: true,
            config,
            rope,
        })
    }

    /// Returns the RoPE configuration of every full-attention block in `range`.
    fn full_attention_ropes(&self, range: Range<usize>) -> impl Iterator<Item = RopeConfig> + '_ {
        range
            .filter(|&index| self.layers[index].layer_type == Qwen3_5LayerType::FullAttention)
            .map(|index| self.layer_rope[index])
    }

    /// Embeds tokens and resolves positions and padding once, before block zero.
    ///
    /// Edit `state.context` to select attention connectivity, then pass the state
    /// through explicit block ranges. This method never applies final normalization.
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
        let points = vec![self.embedding_point()];
        let device = self.embed_tokens.weight.lazy_device();
        run_padded(points, input.token_mask.clone(), &device, hooks, |hooks| {
            let mut state = self.embed(input)?;
            state.hidden = hooks.apply(Stack::Decoder.embedding(), state.hidden)?;
            Ok(state)
        })
    }

    /// Describes the residual stream before block zero.
    fn embedding_point(&self) -> PointInfo {
        Stack::Decoder
            .embedding()
            .with_channels(self.config.hidden_size)
    }

    /// Runs exactly `range`, retaining positions and padding for a later resume.
    ///
    /// For example, run `0..3`, transform `state.hidden` with a registered module,
    /// then resume `3..model.layers.len()`. Neither embeddings nor final norm are
    /// reapplied. Full attention accepts context policies; DeltaNet requires its
    /// original causal recurrence and rejects arbitrary attention masks/biases.
    pub fn run_layers(&self, state: HiddenState<B>, range: Range<usize>) -> Result<HiddenState<B>> {
        self.run_layers_inner(state, range, &mut Hooks::new())
    }

    /// Runs a block range with actions addressed by their original layer indices.
    /// Requests outside this range fail before any callback or block executes.
    pub fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let blocks = self.layers.iter().enumerate();
        let points = blocks
            .filter(|(index, _)| range.contains(index))
            .flat_map(|(index, block)| block.activation_points(index))
            .collect();
        let device = self.embed_tokens.weight.lazy_device();
        let mask = state.context.token_mask.clone();
        run_padded(points, mask, &device, hooks, |hooks| {
            self.run_layers_inner(state, range, hooks)
        })
    }

    /// Validates and executes a contiguous Qwen block range on `[batch, token, hidden]`.
    ///
    /// All policies and model dtype/device/position contracts are checked before
    /// execution. Full attention accepts custom connectivity; DeltaNet requires
    /// its causal recurrence. The returned cursor names the first unexecuted block.
    fn run_layers_inner(
        &self,
        mut state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        state.validate(self.config.hidden_size)?;
        state.validate_range(range.clone(), self.layers.len())?;
        ensure_same_device(
            "qwen.execution.hidden",
            &state.hidden.device(),
            &self.embed_tokens.weight.lazy_device(),
            PARAMETERS,
        )?;
        ensure_model_dtype(
            "qwen.execution.hidden",
            state.hidden.dtype(),
            self.embed_tokens.weight.val().dtype(),
        )?;
        if state.context.encoder.is_some()
            || state.context.cross_attention.is_some()
            || !state.context.layer_cross_attention.is_empty()
        {
            return Err(Error::configuration(
                "qwen.execution.encoder",
                "Qwen decoder blocks do not define cross-attention",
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
        let names = INPUT_NAMES.position_ids;
        checks.values_below(
            positions,
            self.config.max_position_embeddings,
            names,
            "position",
        );
        checks.values_below(
            positions,
            state.context.evaluated_context,
            names,
            "position",
        );
        checks.run("qwen.execution")?;
        if self.layer_rope.len() != self.layers.len() {
            return Err(Error::configuration(
                "qwen.layer_rope",
                "one rotary configuration is required per block",
            ));
        }
        for (address, _) in &state.context.layer_attention {
            if !(0..self.layers.len()).any(|index| *address == Layer::decoder(index)) {
                return Err(Error::configuration(
                    "qwen.execution.layer_attention",
                    "override addresses an unavailable Qwen decoder layer",
                ));
            }
        }
        for index in range.clone() {
            let block = &self.layers[index];
            let policy = state.context.attention_for(Layer::decoder(index), true);
            match block.layer_type {
                Qwen3_5LayerType::LinearAttention
                    if !policy.causal || policy.allowed.is_some() || policy.bias.is_some() =>
                {
                    return Err(Error::BackendCapability(format!(
                        "Qwen DeltaNet layer {index} requires its causal recurrence and does not support custom softmax connectivity or score bias"
                    )));
                }
                Qwen3_5LayerType::FullAttention => {
                    let attention = block.self_attn.as_ref().ok_or_else(|| {
                        Error::Checkpoint("full-attention block lacks its mixer".into())
                    })?;
                    policy.validate(
                        [batch, attention.query_heads, sequence, sequence],
                        &state.hidden.device(),
                    )?;
                    if let Some(bias) = &policy.bias {
                        ensure_model_dtype(
                            "qwen.execution.attention.bias",
                            bias.dtype(),
                            state.hidden.dtype(),
                        )?;
                    }
                }
                _ => {}
            }
        }
        let tables = PositionTables::new(
            self.full_attention_ropes(range.clone()),
            &state.context.positions,
            state.context.token_mask.as_ref(),
            state.context.evaluated_context,
            state.hidden.dtype(),
        )?;
        let mut pass = CompletePass {
            tables,
            ropes: &self.layer_rope,
            token_mask: state.context.token_mask.as_ref(),
            context: Some(&state.context),
        };
        for index in range.clone() {
            state.hidden = self.layers[index].run(state.hidden, index, &mut pass, hooks)?;
        }
        state.next_layer = range.end;
        Ok(state)
    }

    /// Applies the backbone's final norm exactly once at an explicit boundary.
    /// This may terminate a prefix; resuming blocks requires an unnormalized state.
    pub fn normalize(&self, state: HiddenState<B>) -> Result<HiddenState<B>> {
        self.normalize_inner(state, &mut Hooks::new())
    }

    /// Checks a state at a block boundary and applies the final norm with its points.
    fn normalize_inner(
        &self,
        mut state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        state.validate(self.config.hidden_size)?;
        if state.normalized || state.next_layer > self.layers.len() {
            return Err(Error::configuration(
                "qwen.execution.normalize",
                "expected an unnormalized state at a valid block boundary",
            ));
        }
        ensure_same_device(
            "qwen.execution.hidden",
            &state.hidden.device(),
            &self.norm.weight.lazy_device(),
            PARAMETERS,
        )?;
        ensure_model_dtype(
            "qwen.execution.hidden",
            state.hidden.dtype(),
            self.embed_tokens.weight.val().dtype(),
        )?;
        state.hidden = normalize_final(&self.norm, state.hidden, hooks)?;
        state.normalized = true;
        Ok(state)
    }

    /// Applies final normalization in a scope of the norm's divisor and its result.
    pub fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let points = final_points(self.config.hidden_size).to_vec();
        let device = self.embed_tokens.weight.lazy_device();
        let mask = state.context.token_mask.clone();
        run_padded(points, mask, &device, hooks, |hooks| {
            self.normalize_inner(state, hooks)
        })
    }

    /// Projects hidden states through the live embedding table without a second parameter.
    /// This reproduces a tied Qwen vocabulary head; for an originally untied checkpoint,
    /// choosing this method deliberately changes its readout.
    ///
    /// The readout `logits[b, t, v] = Σ_i hidden[b, t, i] · E[v, i]` multiplies by
    /// the transposed *view* of the `[vocabulary, hidden]` table through
    /// [`operations::matmul_transposed`], so the table is never copied (Burn's
    /// `module::linear` copies it on Flex on every call).
    pub fn tied_vocabulary_projection(&self, hidden: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let [batch, sequence, width] = hidden.dims();
        if batch == 0 || sequence == 0 || width != self.config.hidden_size {
            return Err(Error::shape(
                "qwen.tied_vocabulary_projection",
                format!("non-empty [batch, token, {}]", self.config.hidden_size),
                format!("{:?}", hidden.dims()),
            ));
        }
        ensure_same_device(
            "qwen.tied_vocabulary_projection",
            &hidden.device(),
            &self.embed_tokens.weight.lazy_device(),
            PARAMETERS,
        )?;
        ensure_model_dtype(
            "qwen.tied_vocabulary_projection",
            hidden.dtype(),
            self.embed_tokens.weight.val().dtype(),
        )?;
        operations::matmul_transposed(hidden, self.embed_tokens.weight.val())
    }

    /// Makes an independent readout initialized from the embedding table.
    /// The new parameter has a distinct identity and autodiff leaf, so future
    /// updates to this head and the embedding are independent. Own it in your
    /// experiment's `Module` tree to include it in saving and optimization.
    ///
    /// The `[hidden, vocabulary]` weight is `Eᵀ`. On backends that multiply
    /// single rows faster by contiguous matrices (inference Flex) it is copied
    /// once into contiguous storage, so the head never shares the table's
    /// buffer and its readout avoids a strided right-hand side; elsewhere it is
    /// the zero-copy transposed view. Values are identical either way.
    pub fn independent_vocabulary_head(&self) -> Projection<B> {
        Projection::new(
            Param::from_tensor(operations::contiguous_where_preferred(
                self.embed_tokens.weight.val().transpose().detach(),
            )),
            None,
        )
    }

    /// Evaluates the text backbone without projecting into the vocabulary.
    ///
    /// The first returned tensor is the normalized `[batch, sequence, hidden]`
    /// representation, suitable for a classifier or custom task head. When
    /// requested, the second return value contains embedding, block outputs,
    /// and final normalization output, in that order.
    pub fn forward(
        &self,
        input: &CausalLmInput<B>,
        retain_hidden_states: bool,
    ) -> Result<(Tensor<B, 3>, Vec<Tensor<B, 3>>)> {
        self.forward_inner(input, retain_hidden_states, &mut Hooks::new())
    }

    /// Lists every activation point in emission order, with the sizes the model fixes.
    ///
    /// Complete, staged, and cached passes emit the same points. `attention.input` and
    /// `attention.output` surround the sequence mixer of a block, whether it is full
    /// attention or DeltaNet, and the points of [`GroupedQueryAttention::activation_points`]
    /// or [`GatedDeltaNet::activation_points`] lie between them. Queries and keys are
    /// observed after their rotary transform, and keys and values with their native heads.
    /// The MLP shows its gate branch before and after SiLU, the content that the gate
    /// multiplies, and the product, which is the value of each neuron. Every norm shows the
    /// divisor of each token.
    ///
    /// Attention scores and patterns are listed whatever kernel is configured. A pass whose
    /// hooks read neither keeps its fused kernel.
    pub fn activation_points(&self) -> Vec<PointInfo> {
        let mut points = vec![self.embedding_point()];
        for (index, block) in self.layers.iter().enumerate() {
            points.extend(block.activation_points(index));
        }
        points.extend(final_points(self.config.hidden_size));
        points
    }

    /// Lists the computations that a consumer's own layer can replace or wrap.
    ///
    /// These are every block, its sequence mixer, and its feed-forward network, see
    /// [`ExtendedModel`](crate::extension::ExtendedModel). A layer that takes the place of a
    /// mixer keeps its own history; the decode state then holds nothing for that block that
    /// anyone reads.
    pub fn components(&self) -> Vec<Component> {
        decoder_components(self.layers.len())
    }

    /// Returns the attention pattern of every full-attention block, in order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendCapability`] for a schedule of DeltaNet blocks only.
    fn attention_patterns(&self) -> Result<Vec<Point<4>>> {
        let blocks = self.layers.iter().enumerate();
        let patterns = blocks
            .filter(|(_, block)| block.layer_type == Qwen3_5LayerType::FullAttention)
            .map(|(index, _)| Layer::decoder(index).self_attention().pattern())
            .collect::<Vec<_>>();
        if patterns.is_empty() {
            return Err(without_attention("Qwen3.5"));
        }
        Ok(patterns)
    }

    /// Evaluates the backbone while capturing or replacing selected activations.
    ///
    /// Replacements participate in subsequent blocks and remain in the
    /// autodiff graph. Hooks are validated against [`Self::activation_points`]
    /// before evaluating the model. With a token mask, padded entries of every
    /// point that an action reads are zero and stay zero. This stateless method
    /// does not read or update decode caches.
    pub fn forward_with_hooks(
        &self,
        input: &CausalLmInput<B>,
        retain_hidden_states: bool,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Vec<Tensor<B, 3>>)> {
        let validity = self.padding_validity(input, hooks)?;
        hooks.run_with_validity(self.activation_points(), validity, |hooks| {
            self.forward_inner(input, retain_hidden_states, hooks)
        })
    }

    /// Declares the padding of the points that an action reads in a pass over `input`.
    fn padding_validity(
        &self,
        input: &CausalLmInput<B>,
        hooks: &Hooks<'_, B>,
    ) -> Result<Vec<PointValidity<B>>> {
        let device = self.embed_tokens.weight.lazy_device();
        let mask = input.token_mask.as_ref();
        padding_validity(|| self.activation_points(), mask, &device, hooks)
    }

    /// Evaluates a complete pass; without actions and added layers, no point is emitted.
    fn forward_inner(
        &self,
        input: &CausalLmInput<B>,
        retain_hidden_states: bool,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Vec<Tensor<B, 3>>)> {
        let validated = self.validate_public_input(input)?;
        let positions = validated.require_positions(INPUT_NAMES.position_ids)?;
        let evaluated_context = validated.evaluated_context;
        let hidden = self.embed_tokens.forward(input.token_ids.clone());
        let mut hidden = hooks.apply(Stack::Decoder.embedding(), hidden)?;
        let mut hidden_states = Vec::with_capacity(if retain_hidden_states {
            self.layers.len() + 2
        } else {
            0
        });
        if retain_hidden_states {
            hidden_states.push(hidden.clone());
        }
        if self.layer_rope.len() != self.layers.len() {
            return Err(Error::configuration(
                "qwen.layer_rope",
                "one rotary configuration is required per block",
            ));
        }
        // Rotary tables (one per distinct layer configuration) and the padding
        // plane are built once and shared by every block.
        let tables = PositionTables::new(
            self.full_attention_ropes(0..self.layers.len()),
            &positions,
            input.token_mask.as_ref(),
            evaluated_context,
            hidden.dtype(),
        )?;
        let mut pass = CompletePass {
            tables,
            ropes: &self.layer_rope,
            token_mask: input.token_mask.as_ref(),
            context: None,
        };
        for (index, layer) in self.layers.iter().enumerate() {
            hidden = layer.run(hidden, index, &mut pass, hooks)?;
            if retain_hidden_states {
                hidden_states.push(hidden.clone());
            }
        }
        hidden = normalize_final(&self.norm, hidden, hooks)?;
        if retain_hidden_states {
            hidden_states.push(hidden.clone());
        }
        Ok((hidden, hidden_states))
    }
}

/// Decoder-only Qwen language model with a tied or independent output head.
#[derive(Module, Debug)]
pub struct Qwen3_5ForCausalLm<B: Backend> {
    /// Hybrid text backbone.
    pub model: Qwen3_5TextModel<B>,
    /// Independent vocabulary projection, absent when the embedding is tied.
    ///
    /// Tied checkpoints reuse `model.embed_tokens.weight` directly during the
    /// forward pass. Keeping that case parameter-free guarantees one physical
    /// allocation instead of relying on two differently mapped Burn parameters.
    pub lm_head: Option<Projection<B>>,
    /// Optional official multi-token-prediction auxiliary graph.
    pub mtp: Option<Qwen3_5Mtp<B>>,
}

impl<B: Backend> Qwen3_5ForCausalLm<B> {
    /// Initializes a validated inference/training graph with lazy parameters.
    pub fn init(config: Qwen3_5TextConfig, device: &B::Device) -> Result<Self> {
        ArchitectureConfig::validate(&config)?;
        let hidden_size = config.hidden_size;
        let vocabulary_size = config.vocab_size;
        let tie_word_embeddings = config.tie_word_embeddings;
        Ok(Self {
            mtp: (config.mtp_num_hidden_layers > 0)
                .then(|| Qwen3_5Mtp::init(&config, device))
                .transpose()?,
            model: Qwen3_5TextModel::init(config, device)?,
            lm_head: (!tie_word_embeddings).then(|| {
                operations::init_linear(
                    &LinearConfig::new(hidden_size, vocabulary_size)
                        .with_bias(false)
                        .with_layout(LinearLayout::Col),
                    device,
                )
            }),
        })
    }

    /// Evaluates stateless Qwen inference with selective vocabulary projection.
    ///
    /// With `options.attentions` the output holds the probabilities
    /// `[batch, head, token, token]` of every full-attention block, in order. DeltaNet blocks
    /// have none, and a model without a full-attention block reports
    /// [`Error::BackendCapability`].
    pub fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        if options.attentions {
            let patterns = self.model.attention_patterns()?;
            return with_attention_patterns(patterns, options, |options, hooks| {
                self.forward_with_hooks(input, options, hooks)
            });
        }
        let (hidden, hidden_states) = self.model.forward(&input, options.hidden_states)?;
        self.finish_forward(input, options, hidden, hidden_states)
    }

    /// Lists the activations of the backbone, see [`Qwen3_5TextModel::activation_points`].
    pub fn activation_points(&self) -> Vec<PointInfo> {
        self.model.activation_points()
    }

    /// Lists the replaceable computations of the backbone, see [`Qwen3_5TextModel::components`].
    pub fn components(&self) -> Vec<Component> {
        self.model.components()
    }

    /// Captures or transforms selected tensors during a stateless forward pass.
    ///
    /// Hook replacements affect the returned logits and hidden states. With a token
    /// mask, padded entries of every point that an action reads are zero and stay zero.
    /// Unknown points fail before model evaluation. Cached passes take hooks through
    /// [`HookedCausalLanguageModel`](crate::architecture::HookedCausalLanguageModel); the
    /// optional MTP graph never runs them.
    ///
    /// # Errors
    ///
    /// Returns hook registration errors before computation, input errors, callback errors,
    /// and [`Error::BackendCapability`] for `options.attentions`: capture the
    /// `attention.pattern` points instead.
    pub fn forward_with_hooks(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let validity = self.model.padding_validity(&input, hooks)?;
        hooks.run_with_validity(self.activation_points(), validity, |hooks| {
            reject_nested_attentions(options)?;
            let (hidden, hidden_states) =
                self.model
                    .forward_inner(&input, options.hidden_states, hooks)?;
            self.finish_forward(input, options, hidden, hidden_states)
        })
    }

    /// Projects the requested positions after all backbone interventions.
    fn finish_forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hidden: Tensor<B, 3>,
        hidden_states: Vec<Tensor<B, 3>>,
    ) -> Result<CausalLmOutput<B>> {
        let selected = select_hidden(hidden.clone(), input.token_mask.as_ref(), &options.logits)?;
        let logits = self.project_hidden(selected)?;
        Ok(CausalLmOutput {
            logits,
            final_hidden_state: options.hidden_states.then_some(hidden),
            hidden_states,
            attentions: Vec::new(),
            routers: Vec::new(),
            load_balancing_loss: None,
        })
    }

    /// Returns the exact validated checkpoint configuration.
    pub fn config(&self) -> &Qwen3_5TextConfig {
        &self.model.config
    }

    /// Runs the shifted MTP graph and the base model's shared LM head.
    ///
    /// `next_token_ids[b,t]` is paired with the target final hidden state at the
    /// preceding autoregressive position: `x_(t+1)` combines with `h_t` to
    /// predict `x_(t+2)`. Incremental callers must preserve this one-token shift.
    /// Hooks and added layers do not run here.
    pub fn forward_mtp(
        &self,
        next_token_ids: Tensor<B, 2, Int>,
        target_hidden_state: Tensor<B, 3>,
        position_ids: Tensor<B, 2, Int>,
        step: usize,
    ) -> Result<Qwen3_5MtpPrediction<B>> {
        let mtp = self.mtp.as_ref().ok_or_else(|| {
            Error::configuration(
                "qwen3_5.mtp_num_hidden_layers",
                "model was initialized without the MTP graph",
            )
        })?;
        let [batch, sequence] = next_token_ids.dims();
        if batch == 0 || sequence == 0 {
            return Err(Error::shape(
                "qwen.mtp.next_token_ids",
                "non-empty [batch, sequence]",
                format!("[{batch}, {sequence}]"),
            ));
        }
        let model_device = self.model.embed_tokens.weight.lazy_device();
        ensure_same_device(
            "qwen.mtp.next_token_ids",
            &next_token_ids.device(),
            &model_device,
            PARAMETERS,
        )?;
        ensure_same_device(
            "qwen.mtp.target_hidden_state",
            &target_hidden_state.device(),
            &model_device,
            PARAMETERS,
        )?;
        ensure_same_device(
            "qwen.mtp.position_ids",
            &position_ids.device(),
            &model_device,
            PARAMETERS,
        )?;
        // Token and position ranges share one readback; the context is `1 + max p`.
        let mut checks = DeferredChecks::new();
        checks.values_below(
            &next_token_ids,
            self.config().vocab_size,
            INPUT_NAMES.token_ids,
            "token",
        );
        let range = checks.values_below(
            &position_ids,
            self.config().max_position_embeddings,
            INPUT_NAMES.position_ids,
            "position",
        );
        let context = checks
            .run("qwen.mtp")?
            .context(range, INPUT_NAMES.position_ids)?;
        let embedding = self.model.embed_tokens.forward(next_token_ids);
        let output = mtp.forward(
            embedding,
            target_hidden_state,
            position_ids,
            step,
            self.model.rope,
            context,
        )?;
        let logits = self.project_hidden(output.hidden_state.clone())?;
        Ok(Qwen3_5MtpPrediction {
            logits,
            hidden_state: output.hidden_state,
        })
    }

    /// Projects normalized hidden states with the shared base-model LM head.
    pub(crate) fn project_hidden(&self, hidden: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        self.readout()?.unembed(hidden)
    }
}

impl<B: Backend> HookedModel<B> for Qwen3_5ForCausalLm<B> {
    /// Complete causal-LM input.
    type Input = CausalLmInput<B>;
    /// Logits and requested diagnostics.
    type Output = CausalLmOutput<B>;

    /// Lists the backbone's activation points in emission order.
    fn activation_points(&self) -> Result<Vec<PointInfo>> {
        Ok(Qwen3_5ForCausalLm::activation_points(self))
    }

    /// Lists every block, its sequence mixer, and its feed-forward network.
    fn components(&self) -> Result<Vec<Component>> {
        Ok(Qwen3_5ForCausalLm::components(self))
    }

    /// Runs the stateless forward with hooks; see [`Qwen3_5ForCausalLm::forward_with_hooks`].
    fn forward_with_hooks(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        Qwen3_5ForCausalLm::forward_with_hooks(self, input, options, hooks)
    }
}

impl<B: Backend> StagedModel<B> for Qwen3_5TextModel<B> {
    /// Number of hybrid decoder blocks.
    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Qwen blocks emit decoder-stack points.
    fn stack(&self) -> Stack {
        Stack::Decoder
    }

    /// Embeds tokens; see [`Qwen3_5TextModel::embed_with_hooks`].
    fn embed_with_hooks(
        &self,
        input: CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        Qwen3_5TextModel::embed_with_hooks(self, &input, hooks)
    }

    /// Runs a block range; see [`Qwen3_5TextModel::run_layers_with_hooks`].
    fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        Qwen3_5TextModel::run_layers_with_hooks(self, state, range, hooks)
    }

    /// Applies the final norm; see [`Qwen3_5TextModel::normalize_with_hooks`].
    fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        Qwen3_5TextModel::normalize_with_hooks(self, state, hooks)
    }
}

impl<B: Backend> StagedModel<B> for Qwen3_5ForCausalLm<B> {
    /// Number of hybrid decoder blocks of the backbone.
    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    /// Qwen blocks emit decoder-stack points.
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

/// Check public latent boundaries before mixed-dtype operations reach the backend.
fn ensure_model_dtype(tensor: &str, actual: DType, expected: DType) -> Result<()> {
    if actual != expected {
        return Err(Error::BackendCapability(format!(
            "{tensor} dtype must match Qwen3.5 parameters: expected {expected:?}, found {actual:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "intervention_tests.rs"]
mod intervention_tests;

#[cfg(test)]
#[path = "execution_tests.rs"]
mod execution_tests;
