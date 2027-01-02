//! Running an extended model: the traits of the original model, with the layers in place.
//!
//! Each call binds copies of the layers to the call's hooks and then runs the
//! original model, which reaches them through its activation points and
//! [`Hooks::around`]. Without layers it calls the method of the original model that
//! the caller named, so that the model computes, trains, and generates as before
//! whatever its family supports.
//!
//! A cached call also binds a copy of every layer's state. The copies become the new
//! states only after the model has accepted the pass:
//!
//! ```text
//! s' ← copy(s)
//! y, c' ← model(x, c; layers with s')
//! on success   (c, s) ← (c', s')
//! on failure   (c, s) stay
//! ```

use core::{cell::RefCell, ops::Range};
use std::{path::Path, rc::Rc};

use burn::{
    module::{Module, ModuleDisplay, ModuleVisitor, Param},
    tensor::{DType, Int, Tensor, backend::Backend},
};

use crate::{
    CausalLmInput, CausalLmOutput, DecodeInput, Error, ForwardOptions, Result,
    architecture::{
        CausalLanguageModel, DecodeState, HookedCausalLanguageModel, HookedModel, MaskedInput,
        ModelWeights, StagedModel, delegate_model_weights, tensor_bool_values,
    },
    cache::{CacheConfig, RowCopy},
    experiment::{AttentionPolicy, HiddenState},
    intervention::{
        AddedLayer, CallTokens, Component, Hooks, Layer, LayerGroup, LayerSlot, LayerStep, Place,
        Point, PointInfo, RunLayer, Stack, StackTokens, convert,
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
    /// `partial` marks a stage of the model. Without layers this is only the call.
    fn run<T>(
        &self,
        tokens: CallTokens<B>,
        states: &[Rc<RefCell<L::State>>],
        partial: bool,
        hooks: &mut Hooks<'_, B>,
        call: impl FnOnce(&M, &mut Hooks<'_, B>) -> Result<T>,
    ) -> Result<T> {
        if self.layers.is_empty() {
            return call(&self.model, hooks);
        }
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

    /// Runs a stage of the original model, which continues `state`, with every added layer in place.
    ///
    /// A caller may give the address of an added layer an attention policy. The original
    /// model refuses policies for addresses that it does not have, so it gets the state
    /// without those of this model's layers, and the result carries them on to the next
    /// stage. In a chain of extended models each one takes out its own.
    fn run_stage(
        &self,
        mut state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
        stage: impl FnOnce(&M, HiddenState<B>, &mut Hooks<'_, B>) -> Result<HiddenState<B>>,
    ) -> Result<HiddenState<B>> {
        let context = &mut state.context;
        let tokens = tokens_of_one_stack(StackTokens::Stage(Box::new(context.clone())));
        let own = |(layer, _): &mut (Layer, AttentionPolicy<B>)| self.layer(*layer).is_some();
        let attention: Vec<_> = context.layer_attention.extract_if(.., own).collect();
        let cross: Vec<_> = context.layer_cross_attention.extract_if(.., own).collect();
        let mut state = self.run(tokens, &[], true, hooks, |model, hooks| {
            stage(model, state, hooks)
        })?;
        state.context.layer_attention.extend(attention);
        state.context.layer_cross_attention.extend(cross);
        Ok(state)
    }

    /// Runs one cached pass and keeps the layers' new states when it succeeds.
    ///
    /// `positions` are those that the caller gave the pass's `[batch, column]` tokens.
    fn run_cached<S: DecodeState<B>, T>(
        &self,
        positions: Option<Tensor<B, 2, Int>>,
        state: &mut ExtendedDecodeState<S, L::State>,
        hooks: &mut Hooks<'_, B>,
        pass: impl FnOnce(&M, &mut S, &mut Hooks<'_, B>) -> Result<T>,
    ) -> Result<T> {
        state.check_places(&self.places)?;
        let working = state
            .layers
            .iter()
            .map(|layer| Rc::new(RefCell::new(layer.clone())))
            .collect::<Vec<_>>();
        // The pass's own layout says where its tokens are.
        let tokens = StackTokens::Input {
            mask: None,
            positions,
        };
        let tokens = tokens_of_one_stack(tokens);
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
        let tokens = |stack| StackTokens::Input {
            mask: input.token_mask(stack).cloned(),
            positions: input.position_ids(stack).cloned(),
        };
        let tokens = CallTokens {
            encoder: tokens(Stack::Encoder),
            decoder: tokens(Stack::Decoder),
        };
        self.run(tokens, &[], false, hooks, |model, hooks| {
            model.forward_with_hooks(input, options, hooks)
        })
    }
}

/// The original model's parameters.
///
/// They include those of a computation that an added layer replaces, although it no longer
/// runs. The added layers' own parameters are in [`ExtendedModel::layers`].
impl<B, M, L> ModelWeights<B> for ExtendedModel<B, M, L>
where
    B: Backend,
    M: ModelWeights<B> + Module<B> + ModuleDisplay,
    L: SequenceLayer<Backend = B>,
{
    delegate_model_weights!(self => self.model);
}

/// Describes the tokens of a call that runs one stack, whichever it is.
fn tokens_of_one_stack<B: Backend>(tokens: StackTokens<B>) -> CallTokens<B> {
    CallTokens {
        encoder: tokens.clone(),
        decoder: tokens,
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
        let tokens = tokens_of_one_stack(StackTokens::Input {
            mask: input.token_mask.clone(),
            positions: input.position_ids.clone(),
        });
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
        self.run_stage(state, hooks, |model, state, hooks| {
            model.run_layers_with_hooks(state, range, hooks)
        })
    }

    /// Normalizes the final states and runs the layers added after that.
    fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        self.run_stage(state, hooks, |model, state, hooks| {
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
        if options.attentions {
            with_attention_patterns(self.attention_patterns()?, options, pass)
        } else {
            pass(options, &mut Hooks::new())
        }
    }

    /// Lists the attention pattern of every block of the original model.
    ///
    /// A replaced attention has no pattern that the library knows. Its place in the
    /// list would be empty, and the patterns behind it would move to other blocks, so
    /// the model then returns none, however deep the replacing layer is nested. A layer
    /// in the place of a recurrence or of a feed-forward network takes no pattern away.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendCapability`] when a layer replaces an attention, or when
    /// the original model lists no patterns.
    fn attention_patterns(&self) -> Result<Vec<Point<4>>> {
        for added in self.all_layers() {
            if let Place::Replacing(component) = &added.place
                && added.hides_pattern
            {
                return Err(Error::BackendCapability(format!(
                    "ForwardOptions::attentions needs the attention of every block, but {} replaces {component}; capture the attention.pattern points that activation_points() lists instead",
                    added.layer
                )));
            }
        }
        let patterns = block_patterns(self.model.activation_points()?)
            .map(Point::try_from)
            .collect::<Result<Vec<Point<4>>>>()?;
        if patterns.is_empty() {
            return Err(Error::BackendCapability(
                "the original model lists no attention patterns, so an extended model cannot return them"
                    .into(),
            ));
        }
        Ok(patterns)
    }
}

/// Keeps the self-attention patterns of a model's own blocks, without those of added layers.
pub(super) fn block_patterns(catalog: Vec<PointInfo>) -> impl Iterator<Item = PointInfo> {
    catalog.into_iter().filter(|point| {
        point.name.ends_with(".attention.pattern") && !point.name.contains(".added.")
    })
}

/// Whether no row of a decode call holds a token, so that no layer runs.
fn is_idle<B: Backend>(input: &DecodeInput<B>) -> Result<bool> {
    let Some(mask) = &input.token_mask else {
        return Ok(false);
    };
    let valid = tensor_bool_values(mask.as_tensor().clone(), "decode token mask")?;
    Ok(!valid.contains(&true))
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
    ///
    /// # Errors
    ///
    /// Returns the errors of the pass, and [`Error::BackendCapability`] for
    /// [`ForwardOptions::attentions`] when a layer replaces an attention.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        if self.layers.is_empty() {
            return self.model.forward(input, options);
        }
        self.run_plain(options, |options, hooks| {
            self.forward_with_hooks(input, options, hooks)
        })
    }

    /// Allocates the original model's cache and every added layer's state.
    ///
    /// # Errors
    ///
    /// Returns the errors of both, and [`Error::BackendCapability`] when the cached
    /// passes of the original model run no hooks and therefore no layers.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        if !self.layers.is_empty() {
            self.model
                .cached_activation_points()
                .map_err(|error| match error {
                    Error::BackendCapability(reason) => Error::BackendCapability(format!(
                        "layers added to this model do not run in cached passes, which generate text: {reason}"
                    )),
                    error => error,
                })?;
        }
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
    ///
    /// # Errors
    ///
    /// As for [`Self::forward`].
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        if self.layers.is_empty() {
            state.check_places(&self.places)?;
            return self.model.prefill(input, &mut state.model, options);
        }
        self.run_plain(options, |options, hooks| {
            self.prefill_with_hooks(input, state, options, hooks)
        })
    }

    /// Reads continuation tokens with the added layers.
    ///
    /// A call without any token runs no layer and returns what the original model does.
    ///
    /// # Errors
    ///
    /// As for [`Self::forward`].
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        // An idle hooked pass emits no pattern that could be collected.
        let idle = options.attentions && !self.layers.is_empty() && is_idle(&input)?;
        if idle {
            self.attention_patterns()?;
        }
        if idle || self.layers.is_empty() {
            state.check_places(&self.places)?;
            return self.model.decode(input, &mut state.model, options);
        }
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
        let positions = input.position_ids.clone();
        self.run_cached(positions, state, hooks, |model, state, hooks| {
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
        let positions = input.position_ids.clone();
        self.run_cached(positions, state, hooks, |model, state, hooks| {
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

    /// Requires that the state was allocated for the layers at `places`.
    fn check_places(&self, places: &[AddedLayer]) -> Result<()> {
        if self.places == places {
            return Ok(());
        }
        Err(Error::Cache(
            "the decode state belongs to a model with other added layers; allocate it after adding them"
                .into(),
        ))
    }

    /// Changes copies of the layers' states and then the model's cache.
    ///
    /// The copies become current only when everything succeeded. An error of a layer
    /// says which one it is.
    fn update(
        &mut self,
        layer: impl Fn(&mut T) -> Result<()>,
        model: impl FnOnce(&mut S) -> Result<()>,
    ) -> Result<()>
    where
        T: LayerState,
    {
        let mut layers = self.layers.clone();
        for (state, added) in layers.iter_mut().zip(&self.places) {
            layer(state).map_err(|error| match error {
                Error::Cache(reason) => Error::Cache(format!("{}: {reason}", added.layer)),
                error => {
                    let point = added.layer.output().info().name;
                    Error::intervention_caused_by(point, "the added layer's state failed", error)
                }
            })?;
        }
        model(&mut self.model)?;
        self.layers = layers;
        Ok(())
    }

    /// Whether the model's cache is all that depends on tokens.
    fn cache_only(&self) -> bool
    where
        T: LayerState,
    {
        self.layers.iter().all(LayerState::remembers_nothing)
    }

    /// Refuses an operation on single rows if an added layer remembers their tokens.
    fn require_cache_only(&self, operation: &str) -> Result<()>
    where
        T: LayerState,
    {
        if self.cache_only() {
            return Ok(());
        }
        Err(Error::Cache(format!(
            "an added layer remembers earlier tokens, so the decode state cannot {operation}"
        )))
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

    // Rows as separate sessions. Layers without a memory need no part in it.

    /// Copies the cache and every layer's state; copies are independent by contract.
    fn fork(&self) -> Result<Self> {
        Ok(Self {
            model: self.model.fork()?,
            layers: self.layers.clone(),
            places: self.places.clone(),
        })
    }

    /// Copies rows of another cache of the same model and layers.
    fn copy_rows(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()> {
        if source.places != self.places {
            return Err(Error::Cache(
                "rows can only be copied between states of one model with the same added layers"
                    .into(),
            ));
        }
        self.require_cache_only("copy rows from another state")?;
        self.model.copy_rows(&source.model, copies)
    }

    /// Copies rows of the cache.
    fn copy_rows_within(&mut self, copies: &[RowCopy]) -> Result<()> {
        self.require_cache_only("copy rows")?;
        self.model.copy_rows_within(copies)
    }

    /// Empties rows of the cache.
    fn clear_rows(&mut self, rows: &[usize]) -> Result<()> {
        self.require_cache_only("clear single rows")?;
        self.model.clear_rows(rows)
    }

    /// The original cache's answer.
    fn reusable_prefix(&self, row: usize, limit: usize) -> Result<usize> {
        self.require_cache_only("tell which prefixes of a row can be copied")?;
        self.model.reusable_prefix(row, limit)
    }

    /// The original cache's answer, if nothing else remembers tokens.
    fn keeps_every_prefix(&self) -> bool {
        self.cache_only() && self.model.keeps_every_prefix()
    }

    /// The original cache's answer, if nothing else remembers tokens.
    fn decode_matches_prefill(&self) -> bool {
        self.cache_only() && self.model.decode_matches_prefill()
    }

    /// The original cache's allocated rows.
    fn allocated_rows(&self) -> usize {
        self.model.allocated_rows()
    }

    /// The original cache's focus.
    fn focused_rows(&self) -> Range<usize> {
        self.model.focused_rows()
    }

    /// Focuses rows of the cache.
    fn focus_rows(&mut self, rows: Range<usize>) -> Result<()> {
        self.require_cache_only("focus some of its rows")?;
        self.model.focus_rows(rows)
    }

    /// Saves the cache; `identity` should name the added layers, too, which shaped it.
    fn save(&self, path: &Path, identity: &str) -> Result<()> {
        self.require_cache_only("be saved")?;
        self.model.save(path, identity)
    }

    /// Loads the cache.
    fn load(&mut self, path: &Path, identity: &str) -> Result<()> {
        self.require_cache_only("be loaded from a file")?;
        self.model.load(path, identity)
    }
}

#[cfg(all(test, feature = "flex"))]
#[path = "run_tests.rs"]
mod tests;
