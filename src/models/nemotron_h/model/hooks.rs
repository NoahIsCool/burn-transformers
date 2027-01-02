//! Activation hooks and staged execution of complete Nemotron-H passes.
//!
//! # Activation points
//!
//! Every Nemotron-H block computes `x + Mixer(RMSNorm(x))` with exactly one
//! mixer, so its points depend on the block kind. With `L = Layer::decoder(i)`:
//!
//! | block | points between `L.residual_pre()` and `L.residual_post()` |
//! | --- | --- |
//! | Mamba-2 | `L.attention_norm_scale()`, `L.mixer_input()`, the points of [`NemotronMamba2::activation_points`], `L.mixer_output()` |
//! | attention | `L.attention_norm_scale()`, `L.mixer_input()`, the points of [`GroupedQueryAttention::activation_points`], `L.mixer_output()` |
//! | dense MLP | `L.mlp_norm_scale()`, `L.mlp_input()`, the points of [`DenseFeedForward::activation_points`], `L.mlp_output()` |
//! | sparse MoE | `L.mlp_norm_scale()`, `L.mlp_input()`, the points of [`NemotronHMoe::activation_points`], `L.mlp_output()` |
//!
//! `mixer_*` are the crate's `attention.input`/`attention.output` points,
//! used for every sequence mixer. A Mamba-2 block shows what each token writes into its
//! state, lets decay, and reads ([`Layer::recurrence`]). A MoE block shows its
//! router, every selected expert, and the routed and shared branches before
//! their sum. A block has one branch and therefore no `residual.mid`. The stack adds
//! `Stack::Decoder.embedding()` before block zero, and
//! `Stack::Decoder.final_norm_scale()` and `Stack::Decoder.final_norm()` after the last
//! block.
//!
//! Attention lists its scores and its pattern whatever kernel is configured. A pass in
//! which nothing reads them keeps the fused kernel, which never computes them.
//!
//! With a token mask, padded entries of every point that an action reads are zero and stay
//! zero. The other points keep what the model computed there.
//!
//! Cached passes emit the same points for the tokens that they append; see
//! [`HookedCausalLanguageModel`](crate::architecture::HookedCausalLanguageModel). The MTP
//! stage and speculative decoding never run hooks or added layers.
//!
//! # Added layers
//!
//! [`NemotronHModel::components`] lists every block and its mixer. A consumer's own layer
//! can replace or wrap each of them, in complete, staged, and cached passes; see
//! [`ExtendedModel`](crate::extension::ExtendedModel).
//!
//! # Staged execution
//!
//! [`NemotronHModel::embed`], [`NemotronHModel::run_layers`], and
//! [`NemotronHModel::normalize`] split the stateless stack at block
//! boundaries, exchanging a [`HiddenState`]. Attention blocks honor the
//! context's attention policies (custom connectivity and additive bias,
//! intersected with padding and the sliding window). Mamba-2 blocks are
//! causal recurrences and reject non-default policies; dense and MoE blocks
//! mix no tokens and ignore them. Token positions are carried for the shared
//! context contract but do not enter Nemotron-H's position-free mathematics.
//!
//! [`DenseFeedForward::activation_points`]: crate::feed_forward::DenseFeedForward::activation_points
//! [`GroupedQueryAttention::activation_points`]: crate::attention::GroupedQueryAttention::activation_points
//! [`NemotronHMoe::activation_points`]: super::NemotronHMoe::activation_points
//! [`NemotronMamba2::activation_points`]: super::NemotronMamba2::activation_points

use core::ops::Range;

use burn::tensor::backend::Backend;

use crate::{
    CausalLmInput, CausalLmOutput, Error, ForwardOptions, Result,
    architecture::{HookedModel, StagedModel},
    experiment::{ExecutionContext, HiddenState},
    intervention::{Component, Hooks, Layer, Point, PointInfo, Stack},
    models::shared::{
        DeferredChecks, ImplicitPositions, InputContract, check_nonempty_mask, ensure_same_device,
        hooked::{final_points, normalize_final},
        padding::{padding_validity, run_padded},
        patterns::{reject_nested_attentions, without_attention},
        validate_input,
    },
};

use super::{
    BlockMixer, CompletePass, INPUT_NAMES, NemotronHBlock, NemotronHBlockType,
    NemotronHForCausalLm, NemotronHModel, PARAMETERS, RouterLog,
};

impl<B: Backend> NemotronHModel<B> {
    /// Lists every activation point in emission order, with the extents the model fixes.
    ///
    /// Complete, staged, and cached passes emit the same points. See the module
    /// documentation for those of each block kind.
    #[must_use]
    pub fn activation_points(&self) -> Vec<PointInfo> {
        let width = self.config.hidden_size;
        let mut points = vec![Stack::Decoder.embedding().with_channels(width)];
        for (index, block) in self.layers.iter().enumerate() {
            points.extend(block.activation_points(index));
        }
        points.extend(final_points(width));
        points
    }

    /// Lists the computations that a consumer's own layer can replace or wrap.
    ///
    /// These are every block and its mixer: the attention of a Mamba-2 or attention block,
    /// and the MLP of a dense or sparse one. A layer that takes the place of a sequence
    /// mixer keeps its own history; the decode state then holds nothing for that block that
    /// anyone reads.
    #[must_use]
    pub fn components(&self) -> Vec<Component> {
        let blocks = self.layers.iter().enumerate();
        let of_block = |(index, block): (usize, &NemotronHBlock<B>)| {
            let layer = Layer::decoder(index);
            [layer.block(), block.component(layer)]
        };
        blocks.flat_map(of_block).collect()
    }

    /// Returns the attention pattern of every attention block, in order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendCapability`] for a schedule without an attention block.
    pub(super) fn attention_patterns(&self) -> Result<Vec<Point<4>>> {
        let blocks = self.layers.iter().enumerate();
        let patterns = blocks
            .filter(|(_, block)| block.block_type == NemotronHBlockType::FullAttention)
            .map(|(index, _)| Layer::decoder(index).self_attention().pattern())
            .collect::<Vec<_>>();
        if patterns.is_empty() {
            return Err(without_attention("Nemotron-H"));
        }
        Ok(patterns)
    }

    /// Embeds tokens and resolves the execution context before block zero.
    ///
    /// Positions default to each row's valid-token ordinals. They accompany
    /// the state for generic experiments; Nemotron-H's mixers do not read
    /// them. Final normalization is never applied here.
    ///
    /// # Errors
    ///
    /// Returns the input-contract errors of the stateless forward pass.
    pub fn embed(&self, input: &CausalLmInput<B>) -> Result<HiddenState<B>> {
        let positions = validate_input(
            input,
            &self.embed_tokens.weight.lazy_device(),
            &InputContract::new(INPUT_NAMES, PARAMETERS, self.config.vocab_size)
                .with_position_limit(self.config.max_position_embeddings)
                .with_implicit_positions(ImplicitPositions::ValidTokenOrdinals),
        )?
        .require_positions(INPUT_NAMES.position_ids)?;
        let context = ExecutionContext::new(positions, input.token_mask.clone())?;
        HiddenState::new(self.embed_tokens.forward(input.token_ids.clone()), context)
    }

    /// Embeds tokens while applying only the embedding point's scoped actions.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::embed`] and of the hook scope.
    pub fn embed_with_hooks(
        &self,
        input: &CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let embedding = Stack::Decoder.embedding();
        let points = vec![embedding.with_channels(self.config.hidden_size)];
        let device = self.embed_tokens.weight.lazy_device();
        run_padded(points, input.token_mask.clone(), &device, hooks, |hooks| {
            let mut state = self.embed(input)?;
            state.hidden = hooks.apply(Stack::Decoder.embedding(), state.hidden)?;
            Ok(state)
        })
    }

    /// Runs exactly the blocks `range`, which must start at `state.next_layer`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a normalized state, a range that
    /// skips or repeats blocks, an encoder context, a policy that a Mamba-2
    /// block cannot honor, or an override addressing a missing block; shape
    /// and device errors for an incompatible state; and execution errors.
    pub fn run_layers(&self, state: HiddenState<B>, range: Range<usize>) -> Result<HiddenState<B>> {
        self.run_layers_inner(state, range, &mut Hooks::new())
    }

    /// Runs a block range with actions addressed by the blocks' original indices.
    ///
    /// Requests for points outside `range` fail before any block executes.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::run_layers`] and of the hook scope.
    pub fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let prefixes = range
            .clone()
            .map(|index| format!("decoder.layers.{index}."))
            .collect::<Vec<_>>();
        let points = self
            .activation_points()
            .into_iter()
            .filter(|point| prefixes.iter().any(|prefix| point.name.starts_with(prefix)))
            .collect();
        let device = self.embed_tokens.weight.lazy_device();
        let mask = state.context.token_mask.clone();
        run_padded(points, mask, &device, hooks, |hooks| {
            self.run_layers_inner(state, range, hooks)
        })
    }

    /// Validates a staged state and policies, then executes `range`.
    fn run_layers_inner(
        &self,
        mut state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        self.validate_state(&state)?;
        state.validate_range(range.clone(), self.layers.len())?;
        let [batch, sequence, _] = state.hidden.dims();
        let mut checks = DeferredChecks::new();
        check_nonempty_mask(
            &mut checks,
            state.context.token_mask.as_ref(),
            batch,
            sequence,
            INPUT_NAMES.token_mask,
        )?;
        checks.run("nemotron_h.execution")?;
        for (address, _) in &state.context.layer_attention {
            if !(0..self.layers.len()).any(|index| *address == Layer::decoder(index)) {
                return Err(Error::configuration(
                    "nemotron_h.execution.layer_attention",
                    "override addresses an unavailable Nemotron-H decoder layer",
                ));
            }
        }
        let device = state.hidden.device();
        for index in range.clone() {
            let policy = state.context.attention_for(Layer::decoder(index), true);
            match self.layers[index].mixer()? {
                BlockMixer::Mamba2(_)
                    if !policy.causal || policy.allowed.is_some() || policy.bias.is_some() =>
                {
                    return Err(Error::BackendCapability(format!(
                        "Nemotron-H Mamba-2 block {index} is a causal recurrence and supports no custom attention connectivity or score bias"
                    )));
                }
                BlockMixer::Attention(attention) => {
                    policy.validate([batch, attention.query_heads, sequence, sequence], &device)?;
                    if policy
                        .bias
                        .as_ref()
                        .is_some_and(|bias| bias.dtype() != state.hidden.dtype())
                    {
                        return Err(Error::BackendCapability(
                            "Nemotron-H attention bias must use the activation dtype".into(),
                        ));
                    }
                }
                _ => {}
            }
        }
        let mut pass = CompletePass {
            token_mask: state.context.token_mask.as_ref(),
            attention_window: self.config.attention_window,
            context: Some(&state.context),
            routers: RouterLog::new(&ForwardOptions::default(), &self.layers),
        };
        for index in range.clone() {
            state.hidden = self.layers[index].run(state.hidden, index, &mut pass, hooks)?;
        }
        state.next_layer = range.end;
        Ok(state)
    }

    /// Applies the final normalization once, at an explicit block boundary.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an already normalized state or a
    /// cursor beyond the stack, and the state-compatibility errors of
    /// [`Self::run_layers`].
    pub fn normalize(&self, state: HiddenState<B>) -> Result<HiddenState<B>> {
        self.normalize_inner(state, &mut Hooks::new())
    }

    /// Checks a state at a block boundary and applies the final norm with its points.
    fn normalize_inner(
        &self,
        mut state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        if state.normalized || state.next_layer > self.layers.len() {
            return Err(Error::configuration(
                "nemotron_h.execution.normalize",
                "expected an unnormalized state at a valid block boundary",
            ));
        }
        self.validate_state(&state)?;
        state.hidden = normalize_final(&self.norm, state.hidden, hooks)?;
        state.normalized = true;
        Ok(state)
    }

    /// Applies the final normalization in a scope of the norm's divisor and its result.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::normalize`] and of the hook scope.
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

    /// Checks a staged state's width, context, device, dtype, and position range.
    fn validate_state(&self, state: &HiddenState<B>) -> Result<()> {
        state.validate(self.config.hidden_size)?;
        ensure_same_device(
            "nemotron_h.execution.hidden",
            &state.hidden.device(),
            &self.embed_tokens.weight.lazy_device(),
            PARAMETERS,
        )?;
        let dtype = self.embed_tokens.weight.val().dtype();
        if state.hidden.dtype() != dtype {
            return Err(Error::BackendCapability(format!(
                "Nemotron-H staged states must use the model dtype {dtype:?}, found {:?}",
                state.hidden.dtype()
            )));
        }
        if state.context.encoder.is_some()
            || state.context.cross_attention.is_some()
            || !state.context.layer_cross_attention.is_empty()
        {
            return Err(Error::configuration(
                "nemotron_h.execution.encoder",
                "Nemotron-H decoder blocks do not define cross-attention",
            ));
        }
        if state.context.evaluated_context > self.config.max_position_embeddings {
            return Err(Error::configuration(
                "nemotron_h.execution.positions",
                format!(
                    "positions must lie below max_position_embeddings {}",
                    self.config.max_position_embeddings
                ),
            ));
        }
        Ok(())
    }
}

impl<B: Backend> NemotronHForCausalLm<B> {
    /// Lists the activations of the backbone, see [`NemotronHModel::activation_points`].
    #[must_use]
    pub fn activation_points(&self) -> Vec<PointInfo> {
        self.model.activation_points()
    }

    /// Lists the replaceable computations of the backbone, see [`NemotronHModel::components`].
    #[must_use]
    pub fn components(&self) -> Vec<Component> {
        self.model.components()
    }

    /// Runs the stateless forward pass while capturing or editing activations.
    ///
    /// Edits change every later activation, the returned hidden states, and
    /// the logits, and remain in the autodiff graph. With a token mask, padded entries of
    /// every point that an action reads are zero and stay zero. Unknown points fail
    /// before the model runs. Cached passes take hooks through
    /// [`HookedCausalLanguageModel`](crate::architecture::HookedCausalLanguageModel).
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward`] and of the hook scope, and
    /// [`Error::BackendCapability`] for `options.attentions`: capture the
    /// `attention.pattern` points instead.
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
            let backbone = self.model.forward(&input, options, hooks)?;
            self.finish_forward(&input, options, backbone)
        })
    }
}

impl<B: Backend> HookedModel<B> for NemotronHForCausalLm<B> {
    /// Token IDs with optional validity and positions.
    type Input = CausalLmInput<B>;
    /// Logits and requested diagnostics.
    type Output = CausalLmOutput<B>;

    /// Delegates to [`NemotronHForCausalLm::activation_points`].
    fn activation_points(&self) -> Result<Vec<PointInfo>> {
        Ok(NemotronHForCausalLm::activation_points(self))
    }

    /// Lists every block and its mixer; see [`NemotronHModel::components`].
    fn components(&self) -> Result<Vec<Component>> {
        Ok(NemotronHForCausalLm::components(self))
    }

    /// Delegates to [`NemotronHForCausalLm::forward_with_hooks`].
    fn forward_with_hooks(
        &self,
        input: Self::Input,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Self::Output> {
        NemotronHForCausalLm::forward_with_hooks(self, input, options, hooks)
    }
}

impl<B: Backend> StagedModel<B> for NemotronHForCausalLm<B> {
    /// Number of hybrid blocks.
    fn num_layers(&self) -> usize {
        self.model.layers.len()
    }

    /// Decoder-only stack.
    fn stack(&self) -> Stack {
        Stack::Decoder
    }

    /// Delegates to [`NemotronHModel::embed_with_hooks`].
    fn embed_with_hooks(
        &self,
        input: CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        self.model.embed_with_hooks(&input, hooks)
    }

    /// Delegates to [`NemotronHModel::run_layers_with_hooks`].
    fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        self.model.run_layers_with_hooks(state, range, hooks)
    }

    /// Delegates to [`NemotronHModel::normalize_with_hooks`].
    fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        self.model.normalize_with_hooks(state, hooks)
    }
}

#[cfg(test)]
#[path = "hooks_tests.rs"]
mod tests;
