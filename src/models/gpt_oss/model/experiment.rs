//! Activation hooks and staged execution of the stateless graph.
//!
//! [`GptOssForCausalLm`] implements [`HookedModel`] and [`StagedModel`]. Both
//! run the same block code as [`GptOssForCausalLm::forward`]. Hooks observe
//! or edit the points listed by [`GptOssForCausalLm::activation_points`], which
//! cached passes emit as well:
//!
//! ```text
//! decoder.embedding
//! per layer l: residual.pre, attention_norm.scale, attention.input,
//!              attention.{query_input, key_input, value_input, query, key, value,
//!              scores, pattern, sink_probability, head_context, head_output},
//!              attention.output, residual.mid, mlp_norm.scale, mlp.input,
//!              mlp.{router_logits, expert_ids, router_weights, expert_neurons,
//!              expert_outputs}, mlp.output, residual.post
//! decoder.final_norm_scale, decoder.final_norm
//! ```
//!
//! Queries and keys are observed after rotation. Keys and values keep their
//! native KV heads. The pattern leaves out the column of the learned sink, so its
//! rows sum to `1 - p_sink`, and `attention.sink_probability` shows the missing
//! part, which no action can edit. The points between `mlp.input` and `mlp.output`
//! are those of every sparse layer (see [`Layer::router_logits`]). Edits of the
//! `[batch, token, E]` scores change which experts run, and the neurons are the
//! outputs of the clamped unit.
//!
//! With padding, every point that an action reads is zero in padded columns, and edits
//! cannot revive them. Elsewhere a padded column keeps what the model computed.
//!
//! Added layers can replace or wrap every block, its attention, and its experts. Where
//! one runs in place of a router there are no router scores: that layer's diagnostics
//! are empty, and the auxiliary loss covers the other layers.
//!
//! Staged execution exchanges [`HiddenState`] values: `embed` validates the
//! input once and records positions, the evaluated rotary context, and the
//! mask; `run_layers` runs any contiguous block range; `normalize` applies the
//! final norm once. An [`AttentionPolicy`](crate::experiment::AttentionPolicy)
//! in the state's context replaces a layer's causal/sliding rule (padding
//! stays excluded and the policy's bias is added); cross-attention contexts
//! are rejected because the family is decoder-only.

use core::ops::Range;

use burn::tensor::backend::Backend;

use crate::{
    CausalLmInput, CausalLmOutput, Error, ForwardOptions, Result,
    architecture::{HookedModel, StagedModel},
    experiment::{ExecutionContext, HiddenState},
    intervention::{Component, Hooks, Layer, PointInfo, Stack},
    models::{
        llama::model::graph::decoder_components,
        shared::{
            padding::{padding_validity, run_padded},
            patterns::reject_nested_attentions,
            routed_decoder::RoutedLayer,
            validate_input,
        },
    },
};

use super::{GptOssForCausalLm, INPUT_NAMES, sequence::SequenceKeys};

impl<B: Backend> GptOssForCausalLm<B> {
    /// Lists every activation point of a pass, in emission order.
    ///
    /// Complete and cached passes emit the same ones. Every entry states the extents that
    /// the model fixes.
    #[must_use]
    pub fn activation_points(&self) -> Vec<PointInfo> {
        self.model.stack().activation_points()
    }

    /// Runs the stateless forward pass inside one hook scope.
    ///
    /// Captures and edits act on the points of [`Self::activation_points`];
    /// edits change every later computation and the returned logits. With a
    /// token mask, padded entries of every point that they read are zero and stay zero.
    /// For cached passes see
    /// [`HookedCausalLanguageModel`](crate::architecture::HookedCausalLanguageModel).
    ///
    /// # Errors
    ///
    /// Returns hook registration errors before computation, input errors, and
    /// [`Error::Intervention`] for failing callbacks.
    pub fn forward_with_hooks(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let device = self.model.embed_tokens.weight.lazy_device();
        let mask = input.token_mask.as_ref();
        let validity = padding_validity(|| self.activation_points(), mask, &device, hooks)?;
        hooks.run_with_validity(self.activation_points(), validity, |hooks| {
            reject_nested_attentions(options)?;
            self.run(input, options, hooks)
        })
    }

    /// Embeds tokens into a raw state before layer zero, in a scope of the embedding point.
    ///
    /// # Errors
    ///
    /// Returns input validation errors.
    pub fn embed_with_hooks(
        &self,
        input: CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let stack = self.model.stack();
        let device = self.model.embed_tokens.weight.lazy_device();
        let (points, mask) = (vec![stack.embedding_point()], input.token_mask.clone());
        run_padded(points, mask, &device, hooks, |hooks| {
            let validated = validate_input(&input, &device, &self.model.input_contract())?;
            let positions = validated.require_positions(INPUT_NAMES.position_ids)?;
            let hidden = stack.embed(input.token_ids, hooks)?;
            let context = ExecutionContext {
                positions,
                token_mask: input.token_mask,
                evaluated_context: validated.evaluated_context,
                attention: None,
                layer_attention: Vec::new(),
                cross_attention: None,
                layer_cross_attention: Vec::new(),
                encoder: None,
            };
            Ok(HiddenState {
                hidden,
                context,
                next_layer: 0,
                normalized: false,
            })
        })
    }

    /// Runs blocks `range`, which must start at `state.next_layer`, in one hook scope.
    ///
    /// # Errors
    ///
    /// Returns state, range, or position errors, and hook errors.
    pub fn run_layers_with_hooks(
        &self,
        mut state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let points = range
            .clone()
            .filter_map(|index| self.model.layers.get(index).map(|layer| (index, layer)))
            .flat_map(|(index, layer)| layer.points(index))
            .collect();
        let device = self.model.embed_tokens.weight.lazy_device();
        let mask = state.context.token_mask.clone();
        run_padded(points, mask, &device, hooks, |hooks| {
            self.validate_staged_state(&state)?;
            state.validate_range(range.clone(), self.model.layers.len())?;
            let context = &state.context;
            let angles = self
                .model
                .rotary_tables(context.positions.clone(), context.evaluated_context)?;
            let policies = (0..self.model.layers.len())
                .map(|index| {
                    let layer = Layer::decoder(index);
                    let overridden = context.attention.is_some()
                        || context
                            .layer_attention
                            .iter()
                            .any(|(target, _)| *target == layer);
                    overridden.then(|| context.attention_for(layer, true))
                })
                .collect::<Vec<_>>();
            let mut keys = SequenceKeys::with_policies(
                &self.model,
                angles,
                context.token_mask.as_ref(),
                &policies,
                context.positions.dims(),
            )?;
            for index in range.clone() {
                (state.hidden, _) =
                    self.model.layers[index].run(state.hidden, index, &mut keys, hooks)?;
            }
            state.next_layer = range.end;
            Ok(state)
        })
    }

    /// Applies the final norm once, in a scope of its divisor and its result.
    ///
    /// # Errors
    ///
    /// Returns state errors and hook errors.
    pub fn normalize_with_hooks(
        &self,
        mut state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let stack = self.model.stack();
        let device = self.model.embed_tokens.weight.lazy_device();
        let points = stack.final_points().to_vec();
        let mask = state.context.token_mask.clone();
        run_padded(points, mask, &device, hooks, |hooks| {
            self.validate_staged_state(&state)?;
            if state.normalized {
                return Err(Error::configuration(
                    "gpt_oss.normalize",
                    "final normalization has already been applied",
                ));
            }
            state.hidden = stack.normalize(state.hidden, hooks)?;
            state.normalized = true;
            Ok(state)
        })
    }

    /// Checks a staged state's width, dtype, device, positions, and decoder-only context.
    ///
    /// [`HiddenState::validate`] reads positions back once and checks
    /// `0 <= p < evaluated_context`, because callers may have edited them;
    /// the host check `evaluated_context <= max_position_embeddings` then
    /// bounds both, exactly as the stateless pass's input contract does.
    fn validate_staged_state(&self, state: &HiddenState<B>) -> Result<()> {
        let architecture = self.architecture();
        state.validate(architecture.hidden_size)?;
        let embedding = self.model.embed_tokens.weight.val();
        if state.hidden.dtype() != embedding.dtype() || state.hidden.device() != embedding.device()
        {
            return Err(Error::configuration(
                "gpt_oss.execution.hidden",
                "hidden states must match the embedding dtype and device",
            ));
        }
        if state.context.encoder.is_some()
            || state.context.cross_attention.is_some()
            || !state.context.layer_cross_attention.is_empty()
        {
            return Err(Error::configuration(
                "gpt_oss.execution.cross_attention",
                "gpt-oss is decoder-only and has no cross-attention",
            ));
        }
        let blocks = self.model.layers.len();
        if state
            .context
            .layer_attention
            .iter()
            .any(|(layer, _)| !layer.is_built_in(Stack::Decoder, blocks))
        {
            return Err(Error::configuration(
                "gpt_oss.execution.layer_attention",
                "attention overrides must address existing decoder layers",
            ));
        }
        if state.context.evaluated_context > architecture.max_position_embeddings {
            return Err(Error::configuration(
                "gpt_oss.execution.evaluated_context",
                format!(
                    "{} exceeds max_position_embeddings {}",
                    state.context.evaluated_context, architecture.max_position_embeddings
                ),
            ));
        }
        Ok(())
    }
}

impl<B: Backend> HookedModel<B> for GptOssForCausalLm<B> {
    /// Token IDs, optional mask, and optional positions.
    type Input = CausalLmInput<B>;
    /// Logits and requested diagnostics.
    type Output = CausalLmOutput<B>;

    /// Delegates to [`GptOssForCausalLm::activation_points`].
    fn activation_points(&self) -> Result<Vec<PointInfo>> {
        Ok(GptOssForCausalLm::activation_points(self))
    }

    /// Lists every block and its attention and expert branches.
    fn components(&self) -> Result<Vec<Component>> {
        Ok(decoder_components(self.model.layers.len()))
    }

    /// Delegates to [`GptOssForCausalLm::forward_with_hooks`].
    fn forward_with_hooks(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        GptOssForCausalLm::forward_with_hooks(self, input, options, hooks)
    }
}

impl<B: Backend> StagedModel<B> for GptOssForCausalLm<B> {
    /// Returns the number of decoder blocks.
    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    /// The family is decoder-only.
    fn stack(&self) -> Stack {
        Stack::Decoder
    }

    /// Delegates to [`GptOssForCausalLm::embed_with_hooks`].
    fn embed_with_hooks(
        &self,
        input: CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        GptOssForCausalLm::embed_with_hooks(self, input, hooks)
    }

    /// Delegates to [`GptOssForCausalLm::run_layers_with_hooks`].
    fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        GptOssForCausalLm::run_layers_with_hooks(self, state, range, hooks)
    }

    /// Delegates to [`GptOssForCausalLm::normalize_with_hooks`].
    fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        GptOssForCausalLm::normalize_with_hooks(self, state, hooks)
    }
}
