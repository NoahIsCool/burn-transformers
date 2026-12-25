//! Layers added to a model, as the hook engine runs them.
//!
//! An [`ExtendedModel`](crate::extension::ExtendedModel) attaches its layers to
//! the [`Hooks`] of each model call. For that call the engine treats them as part
//! of the model:
//!
//! ```text
//! at a point p             x ← validity(activation)
//!                          x ← actions(x)       the experiment's, in registration order
//!                          x ← layer(x)         every layer inserted after p, in insertion order
//! at a component y = c(x)  y ← layer(x)         a layer that replaces c
//!                          y ← layer(x, c)      a layer that wraps c and runs it once
//! ```
//!
//! An experiment therefore sees at `p` what the original model computed and at
//! the layer's own [`output`](Layer::output) point what the layer made of it. The
//! next built-in point reads the latter.
//!
//! # Groups
//!
//! Layers come in groups, one per extended model, because an extended model can be
//! extended again. After a point the innermost model's layers run first. At a
//! component the outermost group's latest layer runs first: the original it wraps
//! is the next layer of the component, whose original is the next one again, and
//! the innermost original is the model's own computation.
//!
//! # Invariants
//!
//! * A complete pass runs every layer exactly once.
//! * A layer returns the shape and device it received; its result takes the
//!   model's floating-point type and is zero wherever no token is.
//! * What a layer receives at padding is whatever the model computed there. It is
//!   zero only where an action read the activation first, or where another layer
//!   returned it.
//! * A layer is detached while it runs, so it never applies to its own points,
//!   while actions and other layers do.
//! * A pass whose layer met an error in the computation it wraps fails, whatever
//!   the layer returns, so that a cache never keeps a pass that was half computed.

use burn::tensor::{Bool, DType, Int, Tensor, TensorData, backend::Backend};

use super::{
    Axis, Component, Hooks, Layer, Padding, Point, PointInfo, PointValidity, SourceAxes, Stack,
};
use crate::{
    Error, Result, TokenMask, architecture::tensor_bool_values, attention::valid_token_ordinals,
    experiment::ExecutionContext,
};

// Where layers go.

/// Where a layer that a consumer added runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    /// After an activation; the model continues with the layer's result.
    After(
        /// The point of the activation, one of the model's own or of another added layer.
        PointInfo,
    ),
    /// Instead of a computation, which no longer runs.
    Replacing(
        /// The computation the layer stands for.
        Component,
    ),
    /// Around a computation, which the layer runs itself.
    Wrapping(
        /// The computation the layer runs.
        Component,
    ),
}

impl Place {
    /// The component that the layer replaces or wraps.
    #[must_use]
    pub const fn component(&self) -> Option<Component> {
        match self {
            Self::After(_) => None,
            Self::Replacing(component) | Self::Wrapping(component) => Some(*component),
        }
    }
}

/// A layer that a consumer added to a model: its address and its place.
///
/// [`HookedModel::added_layers`](crate::architecture::HookedModel::added_layers)
/// lists those of a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddedLayer {
    /// The layer's address, which names its points.
    pub layer: Layer,
    /// Where the layer runs.
    pub place: Place,
}

// What an extended model hands to the engine.

/// An added layer whose type is erased, bound to its state for one call.
pub(crate) trait RunLayer<B: Backend> {
    /// Computes the layer's result for the `[batch, token, channel]` states of one pass.
    fn run(
        &mut self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>>;
}

/// One added layer, ready to run once.
pub(crate) struct LayerSlot<B: Backend> {
    /// The layer's address and place.
    added: AddedLayer,
    /// Points the layer emits itself, besides its output.
    points: Vec<PointInfo>,
    /// The layer's computation.
    runner: Box<dyn RunLayer<B>>,
    /// Whether the pass already ran the layer.
    ran: bool,
}

impl<B: Backend> LayerSlot<B> {
    /// Binds `runner` to its address, its place, and the points it emits.
    pub(crate) fn new(
        added: AddedLayer,
        points: Vec<PointInfo>,
        runner: Box<dyn RunLayer<B>>,
    ) -> Self {
        Self {
            added,
            points,
            runner,
            ran: false,
        }
    }

    /// Whether the layer emits `point`.
    fn emits(&self, point: &PointInfo) -> bool {
        self.points.contains(point) || self.added.layer.output().info == *point
    }
}

/// The padding of one call without a cache, as the caller declared it.
///
/// A cached pass describes its tokens itself, through its
/// [`PassLayout`](super::PassLayout).
#[derive(Clone, Debug)]
pub(crate) struct CallTokens<B: Backend> {
    /// Validity of the source tokens; `None` without padding.
    pub(crate) encoder: Option<TokenMask<B>>,
    /// Validity of the decoder's tokens; `None` without padding.
    pub(crate) decoder: Option<TokenMask<B>>,
}

/// The layers of one extended model during one call.
pub(crate) struct LayerGroup<B: Backend> {
    /// The layers in insertion order; `None` marks one that is running.
    slots: Vec<Option<LayerSlot<B>>>,
    /// The tokens of the call.
    tokens: CallTokens<B>,
    /// Whether the call runs only a stage of the model, which may lack some places.
    partial: bool,
    /// Whether the engine processed a pass for these layers.
    served: bool,
}

impl<B: Backend> LayerGroup<B> {
    /// Groups the layers of one call over `tokens`.
    ///
    /// `partial` marks a staged call, which runs only the layers whose place lies
    /// in the stage.
    pub(crate) fn new(slots: Vec<LayerSlot<B>>, tokens: CallTokens<B>, partial: bool) -> Self {
        Self {
            slots: slots.into_iter().map(Some).collect(),
            tokens,
            partial,
            served: false,
        }
    }

    /// Returns the first layer that a complete pass should have run but did not.
    fn missed(&self) -> Option<&AddedLayer> {
        self.slots
            .iter()
            .flatten()
            .find(|slot| !self.partial && !slot.ran)
            .map(|slot| &slot.added)
    }
}

/// Position of a layer among the attached groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotIndex {
    /// Index of the group, outermost first.
    group: usize,
    /// Index of the layer in its group.
    slot: usize,
}

// What a layer sees while it runs.

/// Which `[batch, slot]` slots of a pass hold a token; `None` when all do.
type Occupied<B> = Option<Tensor<B, 2, Bool>>;

/// The computation that a layer wraps.
type Original<'s, 'h, B> = dyn FnMut(Tensor<B, 3>, &mut Hooks<'h, B>) -> Result<Tensor<B, 3>> + 's;

/// One pass of an added layer: its address, its tokens, and the computation it wraps.
///
/// The library passes it to [`TokenLayer::forward`](crate::extension::TokenLayer::forward)
/// and [`SequenceLayer::forward`](crate::extension::SequenceLayer::forward). When
/// [`Self::original`] or [`Self::apply`] returns an error, the pass fails, even if the
/// layer goes on and returns a result.
pub struct LayerStep<'s, 'h, B: Backend> {
    /// Address of the running layer.
    layer: Layer,
    /// Actions and other layers of the call.
    hooks: &'s mut Hooks<'h, B>,
    /// The wrapped computation; `None` for a layer that wraps nothing.
    original: Option<&'s mut Original<'s, 'h, B>>,
    /// Floating-point type of the model's activation.
    dtype: DType,
    /// Shape of the model's activation, `[batch, slot, channel]`.
    shape: [usize; 3],
    /// The slots that hold a token.
    valid: Occupied<B>,
    /// Tokens of every row before and in the pass; `None` without a cache.
    rows: Option<Vec<RowTokens>>,
    /// Device of the activation.
    device: B::Device,
    /// The first error that the layer met, in words.
    failure: Option<String>,
}

/// Tokens of one row around a cached pass.
#[derive(Clone, Copy, Debug)]
struct RowTokens {
    /// Tokens the cache held before the pass.
    cached: usize,
    /// Tokens the pass adds.
    new: usize,
}

impl<'h, B: Backend> LayerStep<'_, 'h, B> {
    /// The layer's address, under which it names its own points.
    ///
    /// The method that added the layer to its
    /// [`ExtendedModel`](crate::extension::ExtendedModel) returned the same one.
    #[must_use]
    pub const fn layer(&self) -> Layer {
        self.layer
    }

    /// Runs the computation that this layer wraps.
    ///
    /// A layer added with [`ExtendedModel::wrap`](crate::extension::ExtendedModel::wrap)
    /// calls this exactly once per pass, with any input of the shape it received:
    /// change the input, the result, or both, or measure an approximation against it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Intervention`] when the layer wraps no computation, already
    /// ran it, or passes another shape, and the errors of the computation. The pass
    /// then fails and leaves a decode state as it was: a layer that catches the error
    /// cannot finish the pass without the computation.
    pub fn original(&mut self, input: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let output = self.run_original(input);
        self.noting(output)
    }

    /// Keeps the first error, which fails the pass even if the layer drops it.
    fn noting<T>(&mut self, result: Result<T>) -> Result<T> {
        if let Err(error) = &result {
            self.failure.get_or_insert_with(|| error.to_string());
        }
        result
    }

    /// Runs the wrapped computation in the model's floating-point type.
    fn run_original(&mut self, input: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let name = || self.layer.output().info.name;
        let Some(original) = &mut self.original else {
            return Err(Error::intervention(
                name(),
                "the layer wraps no computation; add it with ExtendedModel::wrap to run the original one",
            ));
        };
        if input.dims() != self.shape {
            return Err(Error::intervention(
                name(),
                format!(
                    "the original computation needs an input of shape {:?}, found {:?}",
                    self.shape,
                    input.dims()
                ),
            ));
        }
        let precision = input.dtype();
        let output = original(convert(input, self.dtype), self.hooks)?;
        Ok(convert(output, precision))
    }

    /// Emits a point of the layer's own, so that hooks can observe and edit it.
    ///
    /// List the point in the layer's `activation_points`, and name it with
    /// [`Layer::point`] or an accessor of [`Self::layer`].
    ///
    /// Captures and edits see zero at padding, whatever `tensor` holds there, and
    /// cannot change it. For that the point needs the axis [`Axis::Batch`] first
    /// and then [`Axis::Token`], or [`Axis::Query`] and [`Axis::Key`], over the
    /// tokens of the pass. Without a capture or an edit the tensor returns unchanged.
    ///
    /// # Errors
    ///
    /// Returns the errors of the registered actions.
    pub fn apply<const D: usize>(
        &mut self,
        point: Point<D>,
        tensor: Tensor<B, D>,
    ) -> Result<Tensor<B, D>> {
        let result = self.hooks.apply(point, tensor);
        self.noting(result)
    }

    /// The hooks of the call, for shared operations that emit points themselves.
    ///
    /// Give such an operation the points of [`Self::layer`], for example
    /// `step.layer().self_attention()`, and list them like the points of
    /// [`Self::apply`]. Their padding then reads zero in the same way.
    pub fn hooks(&mut self) -> &mut Hooks<'h, B> {
        self.hooks
    }

    /// Which `[batch, token]` positions of the input hold a token; `None` when all do.
    ///
    /// The others are padding. Their states may hold anything, and the library zeroes
    /// the layer's result there, so only layers that combine several tokens need the
    /// mask.
    #[must_use]
    pub fn valid(&self) -> Option<&Tensor<B, 2, Bool>> {
        self.valid.as_ref()
    }

    /// The place of every token in its own row, `[batch, token]`, counting from zero.
    ///
    /// Padding does not count and reads zero. A cached pass continues where the
    /// previous one ended, so a token has the same position with and without a cache.
    #[must_use]
    pub fn positions(&self) -> Tensor<B, 2, Int> {
        let [batch, slots, _] = self.shape;
        let ordinals = match &self.valid {
            Some(valid) => valid_token_ordinals(&TokenMask::new(valid.clone())),
            None => Tensor::arange(0..slots as i64, &self.device)
                .reshape([1, slots])
                .expand([batch, slots]),
        };
        let Some(rows) = &self.rows else {
            return ordinals;
        };
        if rows.iter().all(|row| row.cached == 0) {
            return ordinals;
        }
        let first = rows.iter().map(|row| row.cached as i64).collect::<Vec<_>>();
        let positions =
            ordinals + Tensor::from_data(TensorData::new(first, [batch, 1]), &self.device);
        match &self.valid {
            // The slot of a finished row would count one past its last token,
            // which for the longest row lies outside the evaluated context.
            Some(valid) => positions.mask_fill(valid.clone().bool_not(), 0),
            None => positions,
        }
    }

    /// The pass as an execution context, for running a [`HiddenTransform`] in the layer.
    ///
    /// It carries [`Self::positions`] and the mask. A transform that lets tokens
    /// see each other computes the wrong thing in a cached pass, which holds only
    /// the new tokens; implement [`SequenceLayer`](crate::extension::SequenceLayer)
    /// for those.
    ///
    /// # Errors
    ///
    /// Returns the errors of reading the padding of a stateless pass from the device.
    ///
    /// [`HiddenTransform`]: crate::experiment::HiddenTransform
    pub fn context(&self) -> Result<ExecutionContext<B>> {
        Ok(ExecutionContext::unchecked(
            self.positions(),
            self.valid.clone().map(TokenMask::new),
            // Padding has position zero even when no row holds a token.
            self.longest_row()?.max(1),
        ))
    }

    /// Returns the largest number of tokens any row has after the pass.
    ///
    /// A cached pass knows it. Without a cache the mask is read from the device.
    fn longest_row(&self) -> Result<usize> {
        let [_, slots, _] = self.shape;
        let longest = match (&self.rows, &self.valid) {
            (Some(rows), _) => rows.iter().map(|row| row.cached + row.new).max(),
            (None, None) => Some(slots),
            (None, Some(valid)) => {
                let valid =
                    tensor_bool_values(valid.clone(), "the padding of an added layer's input")?;
                valid
                    .chunks(slots.max(1))
                    .map(|row| row.iter().filter(|&&valid| valid).count())
                    .max()
            }
        };
        Ok(longest.unwrap_or(0))
    }
}

/// Converts a tensor to `dtype` unless it already has it.
pub(crate) fn convert<B: Backend>(tensor: Tensor<B, 3>, dtype: DType) -> Tensor<B, 3> {
    if tensor.dtype() == dtype {
        tensor
    } else {
        tensor.cast(dtype)
    }
}

/// Emits a layer's result, whose padding is zero and stays zero after every edit.
fn emit_output<B: Backend>(
    hooks: &mut Hooks<'_, B>,
    point: Point<3>,
    output: Tensor<B, 3>,
    valid: Option<Tensor<B, 2, Bool>>,
) -> Result<Tensor<B, 3>> {
    let Some(valid) = valid else {
        return hooks.apply(point, output);
    };
    let padding = valid.bool_not().unsqueeze_dim::<3>(2).expand(output.dims());
    let output = output.mask_fill(padding.clone(), 0.0);
    hooks.apply_constrained(point, output, |edited| {
        Ok(edited.mask_fill(padding.clone(), 0.0))
    })
}

/// Describes `point`, which a layer of `stack` emits, by the axes over the layer's own tokens.
///
/// Every token axis of the result indexes the text that the layer runs over:
///
/// ```text
/// layer in the decoder   source: none   tokens, queries, and keys
///                        source: keys   tokens and queries; the keys are the encoder's
///                        source: all    nothing
/// layer in the encoder   any            tokens, queries, and keys
/// ```
///
/// Returns `None` for a point without such an axis, which has no padding.
fn over_own_tokens(point: &PointInfo, stack: Stack) -> Option<PointInfo> {
    let foreign = |axis: &Axis| match (stack, point.source) {
        (Stack::Encoder, _) | (Stack::Decoder, SourceAxes::None) => false,
        (Stack::Decoder, SourceAxes::Keys) => *axis == Axis::Key,
        (Stack::Decoder, SourceAxes::All) => true,
    };
    let mut own = point.clone();
    own.source = SourceAxes::None;
    let mut tokens = false;
    for axis in &mut own.axes {
        if axis.follows_tokens() || *axis == Axis::Key {
            if foreign(axis) {
                *axis = Axis::Channel;
            } else {
                tokens = true;
            }
        }
    }
    tokens.then_some(own)
}

// The engine's side.

impl<'a, B: Backend> Hooks<'a, B> {
    /// Computes a part of a model that added layers can replace or wrap.
    ///
    /// `original` maps the activation at [`Component::input`] to the one at
    /// [`Component::output`]. A model emits the input, wraps the computation in this
    /// call, and emits the output. Without an added layer at the component, this
    /// only calls `original`.
    ///
    /// ```
    /// use burn::{backend::Flex, tensor::Tensor};
    /// use transformers::intervention::{Hooks, Layer};
    ///
    /// /// A feed-forward branch whose computation consumers may replace.
    /// fn mlp(
    ///     hidden: Tensor<Flex, 3>,
    ///     layer: Layer,
    ///     hooks: &mut Hooks<'_, Flex>,
    /// ) -> transformers::Result<Tensor<Flex, 3>> {
    ///     let hidden = hooks.apply(layer.mlp_input(), hidden)?;
    ///     let output = hooks.around(layer.mlp(), hidden, |hidden, _hooks| Ok(hidden.tanh()))?;
    ///     hooks.apply(layer.mlp_output(), output)
    /// }
    /// # let hidden = Tensor::ones([1, 2, 4], &Default::default());
    /// # assert!(mlp(hidden, Layer::decoder(0), &mut Hooks::new()).is_ok());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of `original` and of the added layers.
    pub fn around(
        &mut self,
        component: Component,
        input: Tensor<B, 3>,
        original: impl FnOnce(Tensor<B, 3>, &mut Self) -> Result<Tensor<B, 3>>,
    ) -> Result<Tensor<B, 3>> {
        let Some((index, wraps)) = self.outermost_at(component) else {
            return original(input, self);
        };
        if !wraps {
            return self.run_layer(index, input, None);
        }
        let mut original = Some(original);
        let mut run_original = |input: Tensor<B, 3>, hooks: &mut Self| {
            let original = original.take().ok_or_else(|| {
                Error::intervention(
                    component.to_string(),
                    "a layer can run the computation it wraps only once per pass",
                )
            })?;
            // The next layer at the component, or the model's own computation.
            hooks.around(component, input, original)
        };
        let output = self.run_layer(index, input, Some(&mut run_original))?;
        if original.is_some() {
            return Err(Error::intervention(
                component.to_string(),
                "the layer that wraps this computation did not run it; add the layer with ExtendedModel::replace to leave the computation out",
            ));
        }
        Ok(output)
    }

    /// Runs one model call with the layers of an extended model in place.
    ///
    /// # Errors
    ///
    /// Returns the errors of `call`, and [`Error::Configuration`] when a layer of
    /// an outer model has the same address, or when the model computed its result
    /// without the hook engine, which would leave the layers out.
    pub(crate) fn with_layers<T>(
        &mut self,
        group: LayerGroup<B>,
        call: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        for added in group.slots.iter().flatten().map(|slot| &slot.added) {
            if self
                .attached()
                .any(|(_, slot)| slot.added.layer == added.layer)
            {
                return Err(Error::configuration(
                    added.layer.output().info().name,
                    "two added layers have this address; add layers only to the outermost extended model",
                ));
            }
        }
        self.layers.push(group);
        let result = call(self);
        let group = self.layers.pop();
        let output = result?;
        if group.is_some_and(|group| !group.served) {
            return Err(Error::configuration(
                "extension.layers",
                "the model computed its result without running its added layers",
            ));
        }
        Ok(output)
    }

    /// Whether an added layer reads the activation at `point`.
    ///
    /// Models use it to declare the padding of an activation where it matters.
    pub(crate) fn holds_layer(&self, point: &PointInfo) -> bool {
        self.attached().any(
            |(_, slot)| match (&slot.added.place, slot.added.place.component()) {
                (Place::After(place), _) => place == point,
                (_, Some(component)) => component.input().info == *point,
                _ => false,
            },
        )
    }

    /// Whether an attached layer emits `point`.
    pub(super) fn emitted_by_layer(&self, point: &PointInfo) -> bool {
        self.attached().any(|(_, slot)| slot.emits(point))
    }

    /// Rejects a point of a computation that an attached layer replaces.
    pub(super) fn check_not_replaced(&self, point: &PointInfo) -> Result<()> {
        for (_, slot) in self.attached() {
            if let Place::Replacing(component) = &slot.added.place
                && component.contains(point)
            {
                return Err(Error::configuration(
                    &point.name,
                    format!("an added layer replaces {component}, which emits this activation"),
                ));
            }
        }
        Ok(())
    }

    /// Records that the engine processed a pass for every attached layer.
    pub(super) fn mark_layers_served(&mut self) {
        for group in &mut self.layers {
            group.served = true;
        }
    }

    /// Requires that a complete pass ran every attached layer.
    pub(super) fn check_layers_ran(&self) -> Result<()> {
        let Some(missed) = self.layers.iter().find_map(LayerGroup::missed) else {
            return Ok(());
        };
        let reason = match &missed.place {
            Place::After(point) => format!(
                "the model did not emit {} in this pass, so the added layer did not run",
                point.name
            ),
            Place::Replacing(component) | Place::Wrapping(component) => format!(
                "the model did not compute {component} in this pass, so the added layer did not run"
            ),
        };
        Err(Error::configuration(
            missed.layer.output().info.name,
            reason,
        ))
    }

    /// Runs the layers inserted after `point` on its activation.
    ///
    /// Layers only follow points of rank three, so the rank conversions hold
    /// whenever a layer matches. `constraint` restores the point's invariant
    /// after each layer, as after an edit.
    pub(super) fn run_layers_after<const D: usize>(
        &mut self,
        point: &PointInfo,
        tensor: Tensor<B, D>,
        mut constraint: impl FnMut(Tensor<B, D>) -> Result<Tensor<B, D>>,
    ) -> Result<Tensor<B, D>> {
        if self.layers.is_empty() {
            return Ok(tensor);
        }
        // The innermost model's layers come first, each model's in insertion order.
        let mut following = self
            .attached()
            .filter(|(_, slot)| matches!(&slot.added.place, Place::After(place) if place == point))
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        following.sort_by_key(|index| core::cmp::Reverse(index.group));
        let mut tensor = tensor;
        for index in following {
            let hidden = Tensor::from_primitive(tensor.into_primitive());
            let hidden = self.run_layer(index, hidden, None)?;
            tensor = constraint(Tensor::from_primitive(hidden.into_primitive()))?;
        }
        Ok(tensor)
    }

    /// Iterates over the attached layers that are not running, outermost group first.
    fn attached(&self) -> impl Iterator<Item = (SlotIndex, &LayerSlot<B>)> {
        self.layers.iter().enumerate().flat_map(|(group, layers)| {
            layers
                .slots
                .iter()
                .enumerate()
                .filter_map(move |(slot, layer)| Some((SlotIndex { group, slot }, layer.as_ref()?)))
        })
    }

    /// Returns the next layer to run at `component`, and whether it wraps the computation.
    ///
    /// That is the outermost group's latest layer there that is not running yet.
    fn outermost_at(&self, component: Component) -> Option<(SlotIndex, bool)> {
        let mut found: Option<(SlotIndex, bool)> = None;
        for (index, slot) in self.attached() {
            if found.is_some_and(|(found, _)| found.group != index.group) {
                break;
            }
            if slot.added.place.component() == Some(component) {
                found = Some((index, matches!(slot.added.place, Place::Wrapping(_))));
            }
        }
        found
    }

    /// Runs one attached layer, restores the activation's invariants, and emits its output.
    fn run_layer(
        &mut self,
        index: SlotIndex,
        hidden: Tensor<B, 3>,
        original: Option<&mut Original<'_, 'a, B>>,
    ) -> Result<Tensor<B, 3>> {
        // Detached while it runs: a layer does not apply to its own points.
        let Some(mut slot) = self.layers[index.group].slots[index.slot].take() else {
            return Ok(hidden);
        };
        let result = self.execute_slot(&mut slot, index.group, hidden, original);
        let point = slot.added.layer.output();
        self.layers[index.group].slots[index.slot] = Some(slot);
        let (output, valid) = result.map_err(|error| match error {
            Error::Intervention { .. } => error,
            error => {
                Error::intervention_caused_by(&point.info.name, "the added layer failed", error)
            }
        })?;
        emit_output(self, point, output, valid)
    }

    /// Computes one detached layer and returns its checked result with the pass's validity.
    fn execute_slot(
        &mut self,
        slot: &mut LayerSlot<B>,
        group: usize,
        hidden: Tensor<B, 3>,
        original: Option<&mut Original<'_, 'a, B>>,
    ) -> Result<(Tensor<B, 3>, Occupied<B>)> {
        let layer = slot.added.layer;
        let name = || layer.output().info.name;
        if core::mem::replace(&mut slot.ran, true) {
            return Err(Error::intervention(
                name(),
                "the model reached the layer's place twice in one pass",
            ));
        }
        let (shape, dtype, device) = (hidden.dims(), hidden.dtype(), hidden.device());
        let (valid, rows) = self.tokens_of(&self.layers[group].tokens, layer.stack());
        if let Some(valid) = &valid
            && valid.dims() != [shape[0], shape[1]]
        {
            return Err(Error::intervention(
                name(),
                format!("the activation {shape:?} does not hold one state per token of the pass"),
            ));
        }
        let padding = self.padding_at(&slot.points, layer.stack(), valid.as_ref())?;
        let declared = self.validity.len();
        self.validity.extend(padding);
        let mut step = LayerStep {
            layer,
            // Reborrowing shortens the closure's lifetime to that of the step.
            original: match original {
                Some(original) => Some(&mut *original),
                None => None,
            },
            dtype,
            shape,
            valid: valid.clone(),
            rows,
            device: device.clone(),
            failure: None,
            hooks: self,
        };
        let output = slot.runner.run(hidden, &mut step);
        let failure = step.failure.take();
        self.validity.truncate(declared);
        let output = output?;
        if let Some(failure) = failure {
            return Err(Error::intervention(
                name(),
                format!("the layer went on after an error, which the pass cannot: {failure}"),
            ));
        }
        if output.dims() != shape || output.device() != device {
            return Err(Error::intervention(
                name(),
                format!(
                    "an added layer must keep the shape {shape:?} and the device of its input, found {:?}",
                    output.dims()
                ),
            ));
        }
        Ok((convert(output, dtype), valid))
    }

    /// Describes the padding of the `points` that a layer of `stack` emits while it runs.
    ///
    /// The engine then zeroes them however the layer emits them, also inside a shared
    /// operation that knows nothing about padding. As at the model's own points, only
    /// what an action reads needs a mask. A cached pass over the decoder's text needs
    /// none: its layout says which slots are padding.
    fn padding_at(
        &self,
        points: &[PointInfo],
        stack: Stack,
        valid: Option<&Tensor<B, 2, Bool>>,
    ) -> Result<Vec<PointValidity<B>>> {
        let laid_out = stack == Stack::Decoder && self.executing_layout().is_some();
        let Some(valid) = valid.filter(|_| !laid_out) else {
            return Ok(Vec::new());
        };
        let padding = Padding::new(valid.clone());
        points
            .iter()
            .filter(|point| self.is_requested((*point).clone()))
            .filter_map(|point| Some((point, over_own_tokens(point, stack)?)))
            .map(|(point, own)| {
                let mut validity = padding.validity(own)?;
                validity.point = point.clone();
                Ok(validity)
            })
            .collect()
    }

    /// Returns which slots of the executing pass hold a token of `stack`, and its rows' tokens.
    ///
    /// The rows are known only in a cached pass, which processes the decoder's sequence.
    fn tokens_of(
        &self,
        tokens: &CallTokens<B>,
        stack: Stack,
    ) -> (Occupied<B>, Option<Vec<RowTokens>>) {
        // A mask may arrive in any Boolean storage; comparing integers normalizes it.
        let normalized = |mask: &TokenMask<B>| mask.as_tensor().clone().int().bool();
        match (stack, self.executing_layout()) {
            (Stack::Encoder, _) => (tokens.encoder.as_ref().map(normalized), None),
            (Stack::Decoder, None) => (tokens.decoder.as_ref().map(normalized), None),
            (Stack::Decoder, Some(layout)) => {
                let rows = layout.lengths().iter().zip(layout.new_tokens());
                let rows = rows.map(|(&cached, new)| RowTokens { cached, new });
                (layout.occupied(), Some(rows.collect()))
            }
        }
    }
}

#[cfg(all(test, feature = "flex"))]
#[path = "layers_tests.rs"]
mod tests;
