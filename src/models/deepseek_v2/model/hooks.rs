//! Activation hooks and staged execution for DeepSeek-V2 and V3.
//!
//! # Activation points
//!
//! [`DeepseekV2ForCausalLm::activation_points`] lists, in emission order:
//!
//! 1. `decoder.embedding`, the token embeddings `[batch, token, channel]`;
//! 2. for every block
//!    - `residual.pre`, the divisor `attention_norm.scale` of the first norm, and
//!      `attention.input`;
//!    - the points of latent attention, which
//!      [`MultiLatentAttention::activation_points`](crate::mla::MultiLatentAttention::activation_points)
//!      describes: what every head reads, the bottleneck `query_latent` of a checkpoint
//!      with low-rank queries, the latent `kv_latent` of keys and values, the queries, keys,
//!      and values expanded from them, scores, pattern, and what every head computes;
//!    - `attention.output`, `residual.mid`, the divisor `mlp_norm.scale` of the second norm,
//!      and `mlp.input`;
//!    - in a dense block both branches of the SwiGLU, their product, and thereby the neurons
//!      (`mlp.pre_activation`, `mlp.activation`, `mlp.content`, `mlp.neurons`);
//!    - in a sparse block `mlp.router_logits` `[batch, token, expert]`, whose edits change
//!      which experts run, per selected expert `mlp.expert_ids`, `mlp.router_weights`,
//!      `mlp.expert_neurons`, and `mlp.expert_outputs` (see [`Layer::expert_outputs`]), and
//!      the two summands `mlp.routed_output` and `mlp.shared_output`;
//!    - `mlp.output` and `residual.post`;
//! 3. the divisor `decoder.final_norm_scale` and `decoder.final_norm`.
//!
//! A pass computes what an action needs and no more: attention forms one full
//! `[batch, head, query, key]` plane only for the scores and the pattern, and keys and values
//! of every head only where they are read or changed. A captured padding token reads zero.
//!
//! Every block, its attention, and its feed-forward network are
//! [`components`](crate::architecture::HookedModel::components), which a consumer can replace
//! or wrap.
//!
//! # Staged execution
//!
//! [`StagedModel`](crate::architecture::StagedModel) runs the stack in resumable stages: `embed` validates the
//! input and builds an [`ExecutionContext`](crate::experiment::ExecutionContext) with its positions, padding, and
//! rotary extent; `run_layers` advances any contiguous block range; and
//! `normalize` applies the final norm once. A context's attention overrides
//! ([`ExecutionContext::attention_for`](crate::experiment::ExecutionContext::attention_for)) replace causal visibility for a
//! layer: `causal` adds bottom-right causality, `allowed` restricts links,
//! and `bias` adds to the scaled scores, always together with padding. Such
//! layers evaluate one full score plane.

use core::ops::Range;

use burn::tensor::backend::Backend;

use crate::{
    CausalLmInput, CausalLmOutput, Error, ForwardOptions, Result,
    architecture::{HookedModel, StagedModel},
    attention::{padding_attention_mask, union_exclusions},
    experiment::{AttentionPolicy, ExecutionContext, HiddenState},
    intervention::{Component, Hooks, Layer, PointInfo, Stack},
    models::{
        llama::model::graph::decoder_components,
        shared::{
            DeferredChecks, check_nonempty_mask, ensure_same_device,
            padding::{padding_validity, run_padded},
            patterns::reject_nested_attentions,
        },
    },
};

use super::{
    DeepseekV2ForCausalLm, DeepseekV2Model, PARAMETERS, SequenceKeys, input_names,
    sequence::Connectivity,
};

impl<B: Backend> DeepseekV2ForCausalLm<B> {
    /// Lists every activation point in emission order, with the extents the model fixes.
    #[must_use]
    pub fn activation_points(&self) -> Vec<PointInfo> {
        let mut points = vec![self.model.embedding_point()];
        for (index, layer) in self.model.layers.iter().enumerate() {
            points.extend(layer.activation_points(Layer::decoder(index)));
        }
        points.extend(self.model.final_points());
        points
    }

    /// Evaluates the stateless model while capturing or editing activations.
    ///
    /// Edits participate in every later computation and stay in the autodiff
    /// graph. Hooks are validated against [`Self::activation_points`] before
    /// any computation. With a token mask, padded entries of every point that an
    /// action reads are zero and stay zero.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward`], hook-scope validation errors,
    /// the errors of registered actions, and a capability error for
    /// `options.attentions`: capture the pattern of every layer instead.
    pub fn forward_with_hooks(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let validity = padding_validity(
            || self.activation_points(),
            input.token_mask.as_ref(),
            &self.model.embed_tokens.weight.lazy_device(),
            hooks,
        )?;
        hooks.run_with_validity(self.activation_points(), validity, |hooks| {
            reject_nested_attentions(options)?;
            self.run_sequence(&input, options, hooks)
        })
    }
}

impl<B: Backend> HookedModel<B> for DeepseekV2ForCausalLm<B> {
    /// Complete causal-language-model input.
    type Input = CausalLmInput<B>;
    /// Complete causal-language-model output.
    type Output = CausalLmOutput<B>;

    /// Delegates to [`DeepseekV2ForCausalLm::activation_points`].
    fn activation_points(&self) -> Result<Vec<PointInfo>> {
        Ok(Self::activation_points(self))
    }

    /// Lists every block, its attention, and its feed-forward network.
    fn components(&self) -> Result<Vec<Component>> {
        Ok(decoder_components(self.model.layers.len()))
    }

    /// Delegates to [`DeepseekV2ForCausalLm::forward_with_hooks`].
    fn forward_with_hooks(
        &self,
        input: Self::Input,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Self::Output> {
        Self::forward_with_hooks(self, input, options, hooks)
    }
}

impl<B: Backend> StagedModel<B> for DeepseekV2ForCausalLm<B> {
    /// Number of decoder blocks.
    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    /// DeepSeek blocks live in the decoder stack.
    fn stack(&self) -> Stack {
        Stack::Decoder
    }

    /// Validates the input, embeds its tokens, and emits the embedding point.
    fn embed_with_hooks(
        &self,
        input: CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let device = self.model.embed_tokens.weight.lazy_device();
        let (points, mask) = (vec![self.model.embedding_point()], input.token_mask.clone());
        run_padded(points, mask, &device, hooks, |hooks| {
            let (positions, _) = self.model.validate_public_input(&input)?;
            let context = ExecutionContext::new(positions, input.token_mask.clone())?;
            let hidden = hooks.apply(
                Stack::Decoder.embedding(),
                self.model.embed_tokens.forward(input.token_ids),
            )?;
            HiddenState::new(hidden, context)
        })
    }

    /// Runs blocks `range` with the points of exactly those blocks in scope.
    fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        state.validate_range(range.clone(), self.model.layers.len())?;
        let points = range
            .clone()
            .flat_map(|index| self.model.layers[index].activation_points(Layer::decoder(index)))
            .collect();
        let device = self.model.embed_tokens.weight.lazy_device();
        let mask = state.context.token_mask.clone();
        run_padded(points, mask, &device, hooks, |hooks| {
            self.model.run_layers(state, range, hooks)
        })
    }

    /// Applies the final RMS norm once and emits its divisor and its result.
    fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let device = self.model.embed_tokens.weight.lazy_device();
        let points = self.model.final_points().to_vec();
        let mask = state.context.token_mask.clone();
        run_padded(points, mask, &device, hooks, |hooks| {
            let mut state = state;
            self.model.check_staged_hidden(&state)?;
            if state.normalized {
                return Err(Error::configuration(
                    self.model.execution_field("normalize"),
                    "the state is already normalized",
                ));
            }
            state.hidden = self.model.normalize(state.hidden, hooks)?;
            state.normalized = true;
            Ok(state)
        })
    }
}

impl<B: Backend> DeepseekV2Model<B> {
    /// Describes the residual stream before the first block.
    fn embedding_point(&self) -> PointInfo {
        Stack::Decoder
            .embedding()
            .with_channels(self.config.hidden_size)
    }

    /// Lists the points of the final norm, in emission order.
    fn final_points(&self) -> [PointInfo; 2] {
        [
            Stack::Decoder.final_norm_scale().with_channels(1),
            Stack::Decoder
                .final_norm()
                .with_channels(self.config.hidden_size),
        ]
    }

    /// Names a part of the staged execution in an error about this model.
    fn execution_field(&self, part: &str) -> String {
        format!("{}.execution.{part}", self.config.family())
    }

    /// Requires a staged state on the model's device and activation dtype.
    fn check_staged_hidden(&self, state: &HiddenState<B>) -> Result<()> {
        state.validate(self.config.hidden_size)?;
        ensure_same_device(
            &self.execution_field("hidden"),
            &state.hidden.device(),
            &self.embed_tokens.weight.lazy_device(),
            PARAMETERS,
        )?;
        let expected = self.embed_tokens.weight.val().dtype();
        if state.hidden.dtype() != expected {
            return Err(Error::configuration(
                self.execution_field("hidden"),
                format!(
                    "hidden states must use the model dtype {expected:?}, found {:?}",
                    state.hidden.dtype()
                ),
            ));
        }
        Ok(())
    }

    /// Validates a staged state and policies, then executes blocks `range`.
    ///
    /// Every check (layout, devices, dtype, padding rows, the position limit,
    /// attention-policy extents, and encoder absence) completes before any
    /// block runs. The returned cursor names the first unexecuted block.
    fn run_layers(
        &self,
        mut state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        self.check_staged_hidden(&state)?;
        state.validate_range(range.clone(), self.layers.len())?;
        let context = &state.context;
        if context.encoder.is_some()
            || context.cross_attention.is_some()
            || !context.layer_cross_attention.is_empty()
        {
            return Err(Error::configuration(
                self.execution_field("encoder"),
                "DeepSeek decoder blocks do not define cross-attention",
            ));
        }
        for (address, _) in &context.layer_attention {
            if !(0..self.layers.len()).any(|index| *address == Layer::decoder(index)) {
                return Err(Error::configuration(
                    self.execution_field("layer_attention"),
                    "override addresses an unavailable DeepSeek decoder layer",
                ));
            }
        }
        let [batch, sequence, _] = state.hidden.dims();
        let device = state.hidden.device();
        let heads = self.config.num_attention_heads;
        let names = input_names(&self.config);
        let mut checks = DeferredChecks::new();
        check_nonempty_mask(
            &mut checks,
            context.token_mask.as_ref(),
            batch,
            sequence,
            names.token_mask,
        )?;
        checks.values_below(
            &context.positions,
            self.config.max_position_embeddings,
            names.position_ids,
            "position",
        );
        checks.run(&format!("{}.execution", self.config.family()))?;
        let mut connectivity = Vec::new();
        for index in range.clone() {
            let policy = context.attention_for(Layer::decoder(index), true);
            policy.validate([batch, heads, sequence, sequence], &device)?;
            let own = custom_connectivity(policy, context, batch, heads, sequence)?;
            connectivity.extend(own.map(|own| (index, own)));
        }
        let mut keys = SequenceKeys::causal(
            self,
            context.positions.clone(),
            context.evaluated_context,
            context.token_mask.as_ref(),
        )?
        .with_connectivity(connectivity);
        for index in range.clone() {
            (state.hidden, _) =
                self.layers[index].forward(state.hidden, index, &mut keys, hooks)?;
        }
        state.next_layer = range.end;
        Ok(state)
    }
}

/// Translates a layer's attention policy into custom connectivity.
///
/// The default causal policy returns `None` (bounded causal attention).
/// Otherwise padding exclusions `[batch, head, query, key]` are combined with
/// the complement of `allowed`, and `bias` is passed through for the scores.
fn custom_connectivity<B: Backend>(
    policy: AttentionPolicy<B>,
    context: &ExecutionContext<B>,
    batch: usize,
    heads: usize,
    sequence: usize,
) -> Result<Option<Connectivity<B>>> {
    if policy.causal && policy.allowed.is_none() && policy.bias.is_none() {
        return Ok(None);
    }
    let shape = [batch, heads, sequence, sequence];
    let padding = padding_attention_mask(
        context.token_mask.as_ref(),
        context.token_mask.as_ref(),
        batch,
        heads,
        sequence,
        sequence,
    )?;
    // `allowed` broadcasts over singleton axes; the expansion is a view.
    let disallowed = policy
        .allowed
        .map(|allowed| allowed.bool_not().expand(shape));
    Ok(Some(Connectivity {
        causal: policy.causal,
        exclusion: union_exclusions(padding, disallowed),
        bias: policy.bias,
    }))
}

#[cfg(test)]
#[path = "hooks_tests.rs"]
/// Identity-hook parity, interventions, staged execution, and policy validation.
mod tests;
