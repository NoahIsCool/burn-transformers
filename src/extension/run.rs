//! Running an extended model: every trait of the original model, with the layers in place.
//!
//! Each call binds copies of the layers to the call's hooks and then runs the
//! original model, which reaches them through its activation points and
//! [`Hooks::around`]. A cached call also binds a copy of every layer's state. The
//! copies become the new states only after the model has accepted the pass:
//!
//! ```text
//! s' ← copy(s)
//! y, c' ← model(x, c; layers with s')
//! on success   (c, s) ← (c', s')
//! on failure   (c, s) stay
//! ```

use core::{cell::RefCell, ops::Range};
use std::rc::Rc;

use burn::{
    module::{Module, ModuleDisplay, ModuleVisitor, Param},
    tensor::{DType, Tensor, backend::Backend},
};

use crate::{
    CausalLmInput, CausalLmOutput, DecodeInput, Error, ForwardOptions, Result,
    architecture::{
        CausalLanguageModel, DecodeState, HookedCausalLanguageModel, HookedModel, MaskedInput,
        StagedModel,
    },
    cache::CacheConfig,
    experiment::HiddenState,
    intervention::{
        AddedLayer, CallTokens, Component, Hooks, LayerGroup, LayerSlot, LayerStep, Point,
        PointInfo, RunLayer, Stack, convert,
    },
    models::shared::patterns::with_attention_patterns,
};

use super::{ExtendedModel, LayerState, SequenceLayer};

// Binding layers to one call.

/// A copy of an added layer with the state it works on during one call.
struct BoundLayer<L: SequenceLayer> {
    /// The layer; its parameters are those of the extended model.
    layer: L,
    /// Floating-point type of the layer's parameters, if it has any.
    precision: Option<DType>,
    /// Working copy of the layer's state; `None` in a pass without a cache.
    state: Option<Rc<RefCell<L::State>>>,
}

impl<B: Backend, L: SequenceLayer<Backend = B>> RunLayer<B> for BoundLayer<L> {
    /// Converts the states to the layer's precision and runs it.
    fn run(
        &mut self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let hidden = match self.precision {
            Some(precision) => convert(hidden, precision),
            None => hidden,
        };
        let mut state = self.state.as_ref().map(|state| state.borrow_mut());
        SequenceLayer::forward(&self.layer, hidden, state.as_deref_mut(), step)
    }
}

/// Finds the floating-point type of a module's first parameter.
///
/// The visit also creates parameters whose initialization is still pending. A copy
/// of a pending parameter would draw values of its own.
#[derive(Default)]
struct FirstPrecision(
    /// Type of the first full-precision parameter visited so far.
    Option<DType>,
);

impl<B: Backend> ModuleVisitor<B> for FirstPrecision {
    /// Records the type of a floating-point parameter; packed weights have none.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        let dtype = param.val().dtype();
        if self.0.is_none() && dtype.is_float() {
            self.0 = Some(dtype);
        }
    }
}

impl<B, M, L> ExtendedModel<B, M, L>
where
    B: Backend,
    M: Module<B> + ModuleDisplay,
    L: SequenceLayer<Backend = B>,
{
    /// Runs one call of the original model with every added layer in place.
    ///
    /// `states` holds one working state per layer, or nothing without a cache;
    /// `partial` marks a stage of the model.
    fn run<T>(
        &self,
        tokens: CallTokens<B>,
        states: &[Rc<RefCell<L::State>>],
        partial: bool,
        hooks: &mut Hooks<'_, B>,
        call: impl FnOnce(&M, &mut Hooks<'_, B>) -> Result<T>,
    ) -> Result<T> {
        let slots = self.layers.iter().zip(&self.places).enumerate();
        let slots = slots
            .map(|(index, (layer, added))| {
                let mut precision = FirstPrecision::default();
                layer.visit(&mut precision);
                let bound = BoundLayer {
                    layer: layer.clone(),
                    precision: precision.0,
                    state: states.get(index).cloned(),
                };
                let points = SequenceLayer::activation_points(layer, added.layer);
                LayerSlot::new(added.clone(), points, Box::new(bound))
            })
            .collect();
        let group = LayerGroup::new(slots, tokens, partial);
        hooks.with_layers(group, |hooks| call(&self.model, hooks))
    }

    /// Runs one cached pass and keeps the layers' new states when it succeeds.
    fn run_cached<S: DecodeState<B>, T>(
        &self,
        state: &mut ExtendedDecodeState<S, L::State>,
        hooks: &mut Hooks<'_, B>,
        pass: impl FnOnce(&M, &mut S, &mut Hooks<'_, B>) -> Result<T>,
    ) -> Result<T> {
        if state.places != self.places {
            return Err(Error::Cache(
                "the decode state belongs to a model with other added layers; allocate it after adding them"
                    .into(),
            ));
        }
        let working = state
            .layers
            .iter()
            .map(|layer| Rc::new(RefCell::new(layer.clone())))
            .collect::<Vec<_>>();
        // The pass's own layout says where its tokens are.
        let tokens = CallTokens {
            encoder: None,
            decoder: None,
        };
        let model_state = &mut state.model;
        let output = self.run(tokens, &working, false, hooks, |model, hooks| {
            pass(model, model_state, hooks)
        })?;
        state.layers = working
            .into_iter()
            .map(|layer| Rc::unwrap_or_clone(layer).into_inner())
            .collect();
        Ok(output)
    }
}

// The stateless traits.

impl<B, M, L> HookedModel<B> for ExtendedModel<B, M, L>
where
    B: Backend,
    M: HookedModel<B> + Module<B> + ModuleDisplay,
    M::Input: MaskedInput<B>,
    L: SequenceLayer<Backend = B>,
{
    /// The original model's input.
    type Input = M::Input;
    /// The original model's output.
    type Output = M::Output;

    /// The original points without those of replaced computations, and every added layer's.
    fn activation_points(&self) -> Result<Vec<PointInfo>> {
        Ok(self.extend_catalog(self.model.activation_points()?))
    }

    /// The original computations without those inside a replaced one.
    fn components(&self) -> Result<Vec<Component>> {
        self.offered_components()
    }

    /// The original model's added layers, then this model's.
    fn added_layers(&self) -> Vec<AddedLayer> {
        self.all_layers()
    }

    /// Runs the original model's stateless pass with the added layers.
    fn forward_with_hooks(
        &self,
        input: M::Input,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<M::Output> {
        let tokens = CallTokens {
            encoder: input.token_mask(Stack::Encoder).cloned(),
            decoder: input.token_mask(Stack::Decoder).cloned(),
        };
        self.run(tokens, &[], false, hooks, |model, hooks| {
            model.forward_with_hooks(input, options, hooks)
        })
    }
}

/// Describes the tokens of a stage, which all belong to one stack.
fn stage_tokens<B: Backend>(mask: Option<&crate::TokenMask<B>>) -> CallTokens<B> {
    CallTokens {
        encoder: mask.cloned(),
        decoder: mask.cloned(),
    }
}

impl<B, M, L> StagedModel<B> for ExtendedModel<B, M, L>
where
    B: Backend,
    M: StagedModel<B> + Module<B> + ModuleDisplay,
    L: SequenceLayer<Backend = B>,
{
    /// The original model's number of blocks.
    fn num_layers(&self) -> usize {
        self.model.num_layers()
    }

    /// The original model's staged stack.
    fn stack(&self) -> Stack {
        self.model.stack()
    }

    /// Embeds tokens and runs the layers added after the embedding.
    fn embed_with_hooks(
        &self,
        input: CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let tokens = stage_tokens(input.token_mask.as_ref());
        self.run(tokens, &[], true, hooks, |model, hooks| {
            model.embed_with_hooks(input, hooks)
        })
    }

    /// Runs a block range with the layers added in it.
    fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let tokens = stage_tokens(state.context.token_mask.as_ref());
        self.run(tokens, &[], true, hooks, |model, hooks| {
            model.run_layers_with_hooks(state, range, hooks)
        })
    }

    /// Normalizes the final states and runs the layers added after that.
    fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let tokens = stage_tokens(state.context.token_mask.as_ref());
        self.run(tokens, &[], true, hooks, |model, hooks| {
            model.normalize_with_hooks(state, hooks)
        })
    }
}

// Causal models with a decode cache.

impl<B, M, L> ExtendedModel<B, M, L>
where
    B: Backend,
    M: HookedCausalLanguageModel<B> + ModuleDisplay,
    L: SequenceLayer<Backend = B>,
{
    /// Runs `pass` with hooks of its own, which collect the attention patterns if `options` asks.
    ///
    /// Models return patterns themselves only outside a hooked pass, and added
    /// layers need one.
    fn run_plain(
        &self,
        options: &ForwardOptions,
        pass: impl FnOnce(&ForwardOptions, &mut Hooks<'_, B>) -> Result<CausalLmOutput<B>>,
    ) -> Result<CausalLmOutput<B>> {
        if !options.attentions {
            return pass(options, &mut Hooks::new());
        }
        let patterns = self
            .model
            .activation_points()?
            .into_iter()
            .filter(|point| {
                point.name.ends_with(".attention.pattern") && !point.name.contains(".added.")
            })
            .map(Point::try_from)
            .collect::<Result<Vec<Point<4>>>>()?;
        if patterns.is_empty() {
            return Err(Error::BackendCapability(
                "the original model lists no attention patterns, so an extended model cannot return them"
                    .into(),
            ));
        }
        with_attention_patterns(patterns, options, pass)
    }
}

impl<B, M, L> CausalLanguageModel<B> for ExtendedModel<B, M, L>
where
    B: Backend,
    M: HookedCausalLanguageModel<B> + ModuleDisplay,
    L: SequenceLayer<Backend = B>,
{
    /// The original model's configuration.
    type Config = M::Config;
    /// The original model's cache with the added layers' states.
    type State = ExtendedDecodeState<M::State, L::State>;

    /// Runs the original model's stateless pass with the added layers.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.run_plain(options, |options, hooks| {
            self.forward_with_hooks(input, options, hooks)
        })
    }

    /// Allocates the original model's cache and every added layer's state.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        let model = self.model.new_decode_state(config, batch_size, device)?;
        let layers = self
            .layers
            .iter()
            .map(|layer| layer.new_state(&config, device))
            .collect::<Result<_>>()?;
        Ok(ExtendedDecodeState {
            model,
            layers,
            places: self.places.clone(),
        })
    }

    /// Reads a prompt with the added layers.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.run_plain(options, |options, hooks| {
            self.prefill_with_hooks(input, state, options, hooks)
        })
    }

    /// Reads continuation tokens with the added layers.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.run_plain(options, |options, hooks| {
            self.decode_with_hooks(input, state, options, hooks)
        })
    }
}

impl<B, M, L> HookedCausalLanguageModel<B> for ExtendedModel<B, M, L>
where
    B: Backend,
    M: HookedCausalLanguageModel<B> + ModuleDisplay,
    L: SequenceLayer<Backend = B>,
{
    /// The original cached points without those of replaced computations, and every added layer's.
    fn cached_activation_points(&self) -> Result<Vec<PointInfo>> {
        Ok(self.extend_catalog(self.model.cached_activation_points()?))
    }

    /// Runs the original model's prefill with the added layers.
    fn prefill_with_hooks(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        self.run_cached(state, hooks, |model, state, hooks| {
            model.prefill_with_hooks(input, state, options, hooks)
        })
    }

    /// Runs the original model's decode step with the added layers.
    fn decode_with_hooks(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        self.run_cached(state, hooks, |model, state, hooks| {
            model.decode_with_hooks(input, state, options, hooks)
        })
    }
}

/// The decode cache of an [`ExtendedModel`]: the original model's, and one state per added layer.
///
/// Every operation changes all of them or, when it fails, none.
#[derive(Debug)]
pub struct ExtendedDecodeState<S, T> {
    /// The original model's cache.
    model: S,
    /// The added layers' states, in the order of the layers.
    layers: Vec<T>,
    /// Addresses and places of the layers, which every pass must have in common.
    places: Vec<AddedLayer>,
}

impl<S, T> ExtendedDecodeState<S, T> {
    /// The original model's cache.
    pub const fn model(&self) -> &S {
        &self.model
    }

    /// The states of the added layers, in the order of [`ExtendedModel::layers`].
    pub fn layers(&self) -> &[T] {
        &self.layers
    }

    /// Changes copies of the layers' states and then the model's cache.
    ///
    /// The copies become current only when everything succeeded.
    fn update(
        &mut self,
        layer: impl Fn(&mut T) -> Result<()>,
        model: impl FnOnce(&mut S) -> Result<()>,
    ) -> Result<()>
    where
        T: LayerState,
    {
        let mut layers = self.layers.clone();
        layers.iter_mut().try_for_each(layer)?;
        model(&mut self.model)?;
        self.layers = layers;
        Ok(())
    }
}

impl<B: Backend, S: DecodeState<B>, T: LayerState> DecodeState<B> for ExtendedDecodeState<S, T> {
    /// The original cache's number of rows.
    fn batch_size(&self) -> usize {
        self.model.batch_size()
    }

    /// The original cache's capacity.
    fn capacity(&self) -> usize {
        self.model.capacity()
    }

    /// The original cache's tokens per row.
    fn lengths(&self) -> &[usize] {
        self.model.lengths()
    }

    /// Clears the cache and every layer's state.
    fn reset(&mut self) -> Result<()> {
        self.update(LayerState::reset, DecodeState::reset)
    }

    /// Reorders the rows of the cache and of every layer's state.
    fn reorder(&mut self, indices: &[usize]) -> Result<()> {
        let batch = self.batch_size();
        if indices.len() != batch || indices.iter().any(|&row| row >= batch) {
            return Err(Error::Cache(format!(
                "a reorder needs one row below {batch} for each of the {batch} rows, found {indices:?}"
            )));
        }
        self.update(
            |layer| layer.reorder(indices),
            |model| model.reorder(indices),
        )
    }

    /// Rolls the cache and every layer's state back.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        let current = self.lengths();
        if lengths == current {
            return Ok(());
        }
        let longer = |(new, old): (&usize, &usize)| new > old;
        if lengths.len() != current.len() || lengths.iter().zip(current).any(longer) {
            return Err(Error::Cache(format!(
                "a truncation needs one length for each row, none above {current:?}, found {lengths:?}"
            )));
        }
        self.update(
            |layer| layer.truncate(lengths),
            |model| model.truncate(lengths),
        )
    }

    /// The device of the original cache.
    fn device(&self) -> &B::Device {
        self.model.device()
    }
}
