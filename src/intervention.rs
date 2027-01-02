//! Select, observe, and change activations while a model runs.
//!
//! Start with a semantic point, rather than a checkpoint parameter name:
//! ```
//! use burn::tensor::backend::Backend;
//! use transformers::{CausalLmInput, ForwardOptions, intervention::{Hooks, Layer}};
//! use transformers::models::custom::ModularCausalLm;
//!
//! # fn inspect<B: Backend>(model: &ModularCausalLm<B>, input: CausalLmInput<B>)
//! # -> transformers::Result<()> {
//! let point = Layer::decoder(0).mlp_activation();
//! let mut hooks = Hooks::<B>::new();
//! let saved = hooks.capture(point.token(0));
//! hooks.edit(point.token(0), |x| x * 0.5);
//! let output = model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
//! let original_first_token = hooks.get(&saved)?;
//! assert_eq!(original_first_token.dims()[1], 1);
//! # Ok(())
//! # }
//! ```
//!
//! Actions execute in registration order. Capture before an edit records the
//! original; capture after it records the edited value. Captures stay on device
//! and detach by default; [`Hooks::capture_with_grad`] explicitly retains the
//! gradient graph. Edits never detach implicitly. A new run clears old captures.
//! Observers ([`Hooks::observe`]) see a detached view and never rewrite the
//! activation, so they add no edit or constraint work to the forward pass.
//!
//! Registration mistakes (unknown points, impossible axes, empty or duplicate
//! selections) fail before any computation as [`Error::Configuration`].
//! Failures while the model runs (an out-of-range selection, a callback error,
//! a shape-changing edit, a violated constraint) are [`Error::Intervention`],
//! which names the point and keeps a callback's original error.
//!
//! Generic tools can turn a discovered [`PointInfo`] back into a typed point
//! with `Point::<D>::try_from(info)`, or capture any point regardless of rank
//! with [`Hooks::capture_dynamic`].
//!
//! # Cached passes and generation
//!
//! The same actions work while a model generates text with its cache.
//! [`generate_causal_with_hooks`](crate::generation::generate_causal_with_hooks)
//! runs a complete generation in one scope: token `i` is the `i`-th column of the
//! prompt followed by the generated tokens, an edit applies to every pass that
//! holds a selected token, and a capture finally holds all of them, exactly as if
//! one stateless pass had read the complete text. This holds for edits that treat
//! each token on its own (see [`Hooks::edit`]) and for models that compute the same
//! with a cache as without. [`NemotronHForCausalLm`] names two cases in which its
//! reference does not. [`Point::tokens`] selects ranges, also open ones:
//!
//! ```
//! use burn::{backend::Flex, tensor::Tensor};
//! use transformers::intervention::{Hooks, Layer};
//!
//! let prompt_columns = 12;
//! let direction = Tensor::<Flex, 3>::zeros([1, 1, 64], &Default::default());
//! let residual = Layer::decoder(8).residual_post();
//! let mut hooks = Hooks::<Flex>::new();
//! // Steer only the generated tokens, and record what the next layer reads.
//! hooks.edit(residual.tokens(prompt_columns..), move |hidden| hidden + direction.clone());
//! let steered = hooks.capture(residual.tokens(prompt_columns..));
//! ```
//!
//! Edited keys and values are what enters the cache, so an edit of an early
//! token keeps acting on every later one. For one pass at a time, call
//! `prefill_with_hooks` and `decode_with_hooks` of
//! [`HookedCausalLanguageModel`](crate::architecture::HookedCausalLanguageModel);
//! your own decoding loop can join its passes with [`Hooks::run_passes`].
//!
//! [`NemotronHForCausalLm`]: crate::models::nemotron_h::NemotronHForCausalLm
//!
//! # Gradients at an activation
//!
//! [`Hooks::capture_with_grad`] keeps a capture in the gradient graph. After
//! `loss.backward()`, [`Hooks::gradient`] returns the gradient of the loss with
//! respect to that activation, the quantity behind attribution patching. No model
//! parameter has to require gradients.
//!
//! # Derived points
//!
//! Attention with learned sinks drops its sink column after the softmax, so
//! an emitted pattern row sums to `1 - p_sink`. The derived, read-only point
//! [`AttentionPoints::sink_probability`] exposes that mass,
//! `p_sink[b, h, q] = 1 - sum_k pattern[b, h, q, k]`, through
//! [`Hooks::apply_sink_probability`]; it is computed only when requested, and
//! edits are rejected because changing it would not change the computation
//! (edit the pattern instead). Built-in attention with learned sinks emits it
//! right after its pattern; custom attention does the same by calling
//! [`Hooks::apply_sink_probability`].
//! [`Layer::expert_ids`] is read-only for the same reason, and
//! [`Hooks::apply_read_only`] emits such points in models of your own.
//!
//! # Mixture-of-experts points
//!
//! Sparse layers also emit what their router decides and what their experts compute.
//! The router chooses `K` of `E` experts for each token, so a token has `K` *slots*,
//! ordered from the best score down:
//!
//! | accessor | axes after batch and token | value |
//! | --- | --- | --- |
//! | [`Layer::router_logits`] | expert | the router's scores, before softmax or sigmoid |
//! | [`Layer::expert_ids`] | slot | which experts run; read-only |
//! | [`Layer::router_weights`] | slot | their mixture weights |
//! | [`Layer::expert_neurons`] | slot, channel | what each expert's output projection reads |
//! | [`Layer::expert_outputs`] | slot, channel | what each expert adds to the layer's output |
//! | [`Layer::routed_output`] | channel | the sum of these, in a layer that also has shared experts |
//! | [`Layer::shared_output`] | channel | what the shared experts add |
//!
//! `Layer::decoder(3).router_logits().slice(Axis::EXPERT, 5..6)` selects one expert's
//! score, and [`Axis::EXPERT_SLOT`] selects slots. `activation_points()` lists exactly
//! what a model emits.
//!
//! # Points inside a recurrent mixer
//!
//! Gated DeltaNet and Mamba-2 keep one matrix per head instead of the keys and values of
//! all earlier tokens. [`Layer::recurrence`] names what each token writes into it, what it
//! lets decay, and what it reads: `Layer::decoder(3).recurrence().decay()` is the factor by
//! which each head keeps its memory at every token. [`RecurrencePoints`] lists the points
//! with their equations, and says which edit does what.
//!
//! # Layers of your own
//!
//! Hooks are temporary: they belong to one experiment, not to the model. To make a
//! computation part of a loaded model, with parameters that train, save, and move
//! with it, add a layer with [`ExtendedModel`](crate::extension::ExtendedModel).
//! Such a layer runs after a point, instead of a [`Component`], or around one, and
//! its own activations are points like any other, addressed through the [`Layer`]
//! it got. The module [`extension`](crate::extension) says which families run it in
//! cached passes.
//!
//! # Custom models
//!
//! Closures may borrow ordinary Burn modules; their owner must register trainable
//! parameters in its `Module` tree. Hooks themselves are temporary execution state.
//! Custom models declare [`Point::custom`] and emit tensors with [`Hooks::apply`]
//! inside one [`Hooks::run`] scope. Built-in model wrappers create that scope for you.
//! Wrap a replaceable computation in [`Hooks::around`] to let consumers put their
//! own layer in its place.
//!
//! A custom model with a cache of its own serves cached passes, and therefore whole
//! generations in [`Hooks::run_passes`], if it follows four rules:
//!
//! 1. Every call runs inside [`Hooks::run_pass`]. Its [`PassLayout`] says which
//!    columns hold a token, and how many tokens each row had in the cache before.
//! 2. Keys and values are emitted *before* they are stored, so that the cache keeps
//!    what an edit made of them.
//! 3. [`Hooks::with_keys`] surrounds every attention. Its [`KeyAxis`] names the
//!    cache position of each key: the number of tokens before it in its row, where
//!    padding does not count.
//! 4. The new cache replaces the old one only when `run_pass` has returned without
//!    an error.
//!
//! [`Hooks::run_pass`] has a complete example.

use std::ops::{Bound, Range, RangeBounds};

use crate::{Error, Result};

mod block;
mod capture;
mod emission;
mod engine;
mod entry;
mod layers;
mod pass;
mod progress;
#[cfg(test)]
pub(crate) mod random_actions;
mod records;
mod recurrence;
mod selection;
mod sequence;
mod slots;
mod validity;
mod window;

pub use engine::{Capture, DynamicActivation, DynamicCapture, Hooks, Unreached};
pub use layers::{AddedLayer, LayerStep, Place};
pub(crate) use layers::{
    CachedPass, CallTokens, LayerGroup, LayerSlot, RunLayer, StackTokens, convert,
};
pub use pass::{KeyAxis, PassLayout, Site};
pub use recurrence::RecurrencePoints;
pub(crate) use recurrence::{RecurrenceHooks, show as show_recurrence};
use selection::unit_range;
pub use sequence::SequencePlan;
pub(crate) use validity::Padding;
pub use validity::PointValidity;
use window::OPEN_END;

// Semantic tensor coordinates and rank-preserving selections.

/// Meaning of an activation dimension; rank alone does not identify its axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Independent examples.
    Batch,
    /// Sequence positions in a hidden state, projection, or head context.
    Token,
    /// Query or native key/value heads, as documented by the point.
    Head,
    /// Residual, neuron, or per-head channels, as documented by the point.
    Channel,
    /// Query positions of an attention score or probability matrix.
    Query,
    /// Key positions of an attention score or probability matrix.
    Key,
    /// An experiment-defined dimension without a built-in selection helper.
    Other(
        /// Stable experiment-defined label for this tensor dimension.
        &'static str,
    ),
}

impl Axis {
    /// Whether the axis indexes the tokens a pass computes: tokens or attention queries.
    pub(crate) fn follows_tokens(&self) -> bool {
        matches!(self, Self::Token | Self::Query)
    }

    /// Routed experts of a sparse mixture-of-experts layer, the last axis of
    /// [`Layer::router_logits`]; select experts with
    /// `point.slice(Axis::EXPERT, first..end)`.
    pub const EXPERT: Self = Self::Other("expert");
    /// Selected-expert slots of one token, the axis after the token in
    /// [`Layer::expert_ids`], [`Layer::router_weights`], [`Layer::expert_neurons`], and
    /// [`Layer::expert_outputs`]: slot `j` holds the `j`-th selected expert in
    /// decreasing router-score order.
    pub const EXPERT_SLOT: Self = Self::Other("expert_slot");
}

/// Which positions of a point index a fixed source instead of the processed sequence.
///
/// An encoder-decoder model works on two texts. The *source* is complete before
/// the decoder starts; the decoder's *sequence* grows with every generated token.
/// Token 3 of an encoder state is a source token, and token 3 of a decoder state
/// is a token of the sequence. In a decoder-only model everything belongs to the
/// sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SourceAxes {
    /// Tokens, queries, and keys all belong to the processed sequence.
    #[default]
    None,
    /// Queries belong to the sequence and keys to the source, as in cross-attention patterns.
    Keys,
    /// Every position belongs to the source, as in encoder states and in the
    /// keys and values that cross attention projects from them.
    All,
}

/// Discoverable description of a computation point, independent of tensor rank.
///
/// Two descriptions are equal when they address the same point: by name, axes, and
/// source. The sizes that a model adds in its catalog do not count, so
/// `catalog.contains(&layer.mlp_neurons().info())` asks whether a model has a point,
/// and [`Self::size`] of the entry it lists tells how wide the point is there:
///
/// ```
/// use transformers::intervention::{Axis, Layer};
///
/// let point = Layer::decoder(3).mlp_neurons().info();
/// let listed = point.clone().with_size(Axis::Channel, 1536);
/// assert_eq!(listed, point);
/// assert_eq!(listed.size(Axis::Channel), Some(1536));
/// assert_eq!(point.size(Axis::Channel), None);
/// ```
#[derive(Clone, Debug)]
pub struct PointInfo {
    /// Stable semantic name, such as `decoder.layers.0.mlp.activation`.
    pub name: String,
    /// Dimension meanings in their actual tensor order.
    pub axes: Vec<Axis>,
    /// Which of these positions belong to a fixed source, such as an encoder's text.
    pub source: SourceAxes,
    /// Extents that do not depend on the input, by axis.
    sizes: Vec<(Axis, usize)>,
}

impl PartialEq for PointInfo {
    /// Whether both descriptions address the same point; sizes do not count.
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.axes == other.axes && self.source == other.source
    }
}

impl Eq for PointInfo {}

impl PointInfo {
    /// Tensor rank of activations emitted at this point.
    pub fn rank(&self) -> usize {
        self.axes.len()
    }

    /// States that every activation of this point has `size` elements along `axis`.
    ///
    /// Catalogs state the extents that the model fixes: heads, channels, experts.
    /// Rows and tokens depend on the input and are never stated. A pass whose
    /// activation differs from the stated size fails. A second statement for the
    /// same axis replaces the first one, and an axis that the point does not have
    /// is ignored.
    #[must_use]
    pub fn with_size(mut self, axis: Axis, size: usize) -> Self {
        self.sizes.retain(|(known, _)| *known != axis);
        if self.axes.contains(&axis) {
            self.sizes.push((axis, size));
        }
        self
    }

    /// Returns how many elements the point has along `axis`, if its catalog states it.
    ///
    /// Points built from an address, such as `Layer::decoder(0).mlp_output().info()`,
    /// belong to no model yet and state nothing.
    pub fn size(&self, axis: Axis) -> Option<usize> {
        self.sizes
            .iter()
            .find(|(known, _)| *known == axis)
            .map(|(_, size)| *size)
    }

    /// Returns the first axis of a tensor of this `shape` that contradicts a stated size.
    ///
    /// The result names the axis, its stated size, and its extent in `shape`.
    fn contradiction(&self, shape: &[usize]) -> Option<(Axis, usize, usize)> {
        self.axes.iter().zip(shape).find_map(|(axis, &extent)| {
            let size = self.size(*axis)?;
            (size != extent).then_some((*axis, size, extent))
        })
    }

    /// Whether this built-in point holds something the model derives and never reads.
    ///
    /// Such a point can be captured and observed. An edit, a replacement, or an
    /// added layer there is an error, because the computation would not notice it.
    /// [`AttentionPoints::sink_probability`] follows from the attention pattern, and
    /// [`Layer::expert_ids`] from the router's scores. Tools that change every point of
    /// a catalog leave these out:
    ///
    /// ```
    /// use transformers::intervention::Layer;
    ///
    /// let layer = Layer::decoder(0);
    /// assert!(layer.expert_ids().info().is_read_only());
    /// assert!(!layer.router_logits().info().is_read_only());
    /// ```
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        READ_ONLY.iter().any(|name| self.name.ends_with(name))
    }
}

/// Endings of the names of built-in points that take no edits.
const READ_ONLY: [&str; 2] = ["attention.sink_probability", "mlp.expert_ids"];

impl<const D: usize> TryFrom<PointInfo> for Point<D> {
    /// A configuration error naming the point when its catalog rank differs from `D`.
    type Error = Error;

    /// Recovers a typed point from a discovered catalog entry of rank `D`.
    ///
    /// ```
    /// use transformers::intervention::{Layer, Point, PointInfo};
    ///
    /// let info: PointInfo = Layer::decoder(0).mlp_activation().info();
    /// let point = Point::<3>::try_from(info.clone())?;
    /// assert_eq!(point, Layer::decoder(0).mlp_activation());
    /// assert!(Point::<4>::try_from(info).is_err());
    /// # Ok::<(), transformers::Error>(())
    /// ```
    fn try_from(info: PointInfo) -> Result<Self> {
        if info.rank() != D {
            return Err(Error::configuration(
                &info.name,
                format!(
                    "point has rank {} with axes {:?}; it cannot be used as a rank-{D} point",
                    info.rank(),
                    info.axes
                ),
            ));
        }
        Ok(Self { info })
    }
}

/// A computation point with a statically known rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Point<const D: usize> {
    /// Runtime point name and semantic axes, constrained to rank `D` at construction.
    info: PointInfo,
}

impl Point<3> {
    /// Returns the catalog entry of a `[batch, token, channel]` activation with `width` channels.
    pub(crate) fn with_channels(&self, width: usize) -> PointInfo {
        self.info().with_size(Axis::Channel, width)
    }
}

impl<const D: usize> Point<D> {
    /// Declare a point in a custom model and include it in that model's catalog.
    /// Names identify computation, not checkpoint keys. Axis declarations must
    /// match the tensor passed to [`Hooks::apply`].
    pub fn custom(name: impl Into<String>, axes: [Axis; D]) -> Self {
        Self {
            info: PointInfo {
                name: name.into(),
                axes: axes.into(),
                source: SourceAxes::None,
                sizes: Vec::new(),
            },
        }
    }

    /// Declares which positions of this point belong to a fixed source.
    ///
    /// Custom models need it only for activations over a second text (or image)
    /// that is complete before generation starts:
    ///
    /// ```
    /// use transformers::intervention::{Axis, Point, SourceAxes};
    ///
    /// let axes = [Axis::Batch, Axis::Token, Axis::Channel];
    /// let patches = Point::custom("vision.hidden", axes).with_source(SourceAxes::All);
    /// assert_eq!(patches.info().source, SourceAxes::All);
    /// ```
    #[must_use]
    pub fn with_source(mut self, source: SourceAxes) -> Self {
        self.info.source = source;
        self
    }

    /// Return the point's semantic name and axis layout for discovery.
    pub fn info(&self) -> PointInfo {
        self.info.clone()
    }

    /// Select one token (one query token of an attention matrix), preserving its length-one dimension.
    pub fn token(&self, index: usize) -> Selection<D> {
        Selection::from(self).token(index)
    }

    /// Select a contiguous range of tokens, such as `2..5`, `..prompt`, or `prompt..`.
    ///
    /// For an attention matrix this selects query tokens. An open end reaches
    /// the last token of the pass or of the generated sequence.
    pub fn tokens(&self, range: impl RangeBounds<usize>) -> Selection<D> {
        Selection::from(self).tokens(range)
    }

    /// Select a contiguous range of attended keys, such as `..prompt`.
    pub fn keys(&self, range: impl RangeBounds<usize>) -> Selection<D> {
        Selection::from(self).keys(range)
    }

    /// Select one attention head while preserving its length-one dimension.
    pub fn head(&self, index: usize) -> Selection<D> {
        Selection::from(self).head(index)
    }

    /// Select one batch row while preserving its length-one dimension.
    pub fn batch(&self, index: usize) -> Selection<D> {
        Selection::from(self).batch(index)
    }

    /// Select a contiguous channel range, which may be open.
    pub fn channels(&self, range: impl RangeBounds<usize>) -> Selection<D> {
        Selection::from(self).channels(range)
    }

    /// Select one query row of an attention matrix.
    pub fn query_token(&self, index: usize) -> Selection<D> {
        Selection::from(self).query_token(index)
    }

    /// Select one key column of an attention matrix.
    pub fn key_token(&self, index: usize) -> Selection<D> {
        Selection::from(self).key_token(index)
    }

    /// Select a contiguous range along a declared semantic axis; it may be open, as in `4..`.
    pub fn slice(&self, axis: Axis, range: impl RangeBounds<usize>) -> Selection<D> {
        Selection::from(self).slice(axis, range)
    }
}

/// A point and optional tensor slices; selections preserve rank and axis order.
#[derive(Clone, Debug)]
pub struct Selection<const D: usize> {
    /// Typed computation point selected by this operation.
    point: Point<D>,
    /// Requested semantic-axis ranges; unspecified axes retain their full extent.
    slices: Vec<(Axis, Range<usize>)>,
    /// Whether the action runs after all others at the point; see [`Self::settled`].
    settled: bool,
}

impl<const D: usize> From<Point<D>> for Selection<D> {
    /// Selects the complete typed point without changing its rank or axis order.
    fn from(point: Point<D>) -> Self {
        Self {
            point,
            slices: Vec::new(),
            settled: false,
        }
    }
}

impl<const D: usize> From<&Point<D>> for Selection<D> {
    /// Clones a borrowed point into a complete, unsliced selection.
    fn from(point: &Point<D>) -> Self {
        Self::from(point.clone())
    }
}

impl<const D: usize> From<&Selection<D>> for Selection<D> {
    /// Clones a borrowed selection with its existing semantic-axis ranges.
    fn from(selection: &Selection<D>) -> Self {
        selection.clone()
    }
}

impl<const D: usize> Selection<D> {
    /// Select a range, which may be open; missing or repeated axes and invalid bounds fail at execution.
    pub fn slice(mut self, axis: Axis, range: impl RangeBounds<usize>) -> Self {
        self.slices.push((axis, half_open(&range)));
        self
    }
    /// Select one token (one query token of an attention matrix).
    pub fn token(self, index: usize) -> Self {
        let axis = self.token_axis();
        self.one(axis, index)
    }
    /// Select a contiguous range of tokens (query tokens of an attention matrix); it may be open.
    pub fn tokens(self, range: impl RangeBounds<usize>) -> Self {
        let axis = self.token_axis();
        self.slice(axis, range)
    }
    /// Returns the axis that lists the tokens this point computes: queries of an attention matrix.
    fn token_axis(&self) -> Axis {
        if self.point.info.axes.contains(&Axis::Query) {
            Axis::Query
        } else {
            Axis::Token
        }
    }
    /// Select a contiguous range of attended keys; it may be open.
    pub fn keys(self, range: impl RangeBounds<usize>) -> Self {
        self.slice(Axis::Key, range)
    }
    /// Select one head.
    pub fn head(self, index: usize) -> Self {
        self.one(Axis::Head, index)
    }
    /// Select one independent example.
    pub fn batch(self, index: usize) -> Self {
        self.one(Axis::Batch, index)
    }
    /// Select neuron, residual, or per-head channels; the range may be open.
    pub fn channels(self, range: impl RangeBounds<usize>) -> Self {
        self.slice(Axis::Channel, range)
    }
    /// Select one query position in an attention matrix.
    pub fn query_token(self, index: usize) -> Self {
        self.one(Axis::Query, index)
    }
    /// Select one key position in an attention matrix.
    pub fn key_token(self, index: usize) -> Self {
        self.one(Axis::Key, index)
    }
    /// Selects a length-one semantic axis without overflowing the upper bound.
    ///
    /// At `usize::MAX` the range is empty and is rejected during scope
    /// validation rather than panicking during registration.
    fn one(self, axis: Axis, index: usize) -> Self {
        self.slice(axis, unit_range(index))
    }
    /// Runs the action after all others at the point, whenever they are registered.
    ///
    /// It then sees the value with which the model continues, as everything
    /// downstream of the point does. Several settled actions keep the order of
    /// their registration.
    ///
    /// This is for reading an activation on behalf of a later place in the
    /// model, such as the first term of a sum of two points: at that place, an
    /// edit of the first point has its effect even if it was registered later.
    pub(crate) const fn settled(mut self) -> Self {
        self.settled = true;
        self
    }
}

/// Converts any range to `start..end`, with [`OPEN_END`] for a missing end only.
///
/// An explicit bound that would reach the marker saturates just below it. No
/// tensor is that long, so such a range is rejected like any other that leaves
/// its axis, instead of silently becoming an open one.
fn half_open(range: &impl RangeBounds<usize>) -> Range<usize> {
    let start = match range.start_bound() {
        Bound::Included(&start) => start,
        Bound::Excluded(&start) => start.saturating_add(1),
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&end) => end.saturating_add(1).min(OPEN_END - 1),
        Bound::Excluded(&end) => end.min(OPEN_END - 1),
        Bound::Unbounded => OPEN_END,
    };
    start..end
}

/// Encoder or decoder stack; decoder-only models use [`Stack::Decoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stack {
    /// Source encoder.
    Encoder,
    /// Target or decoder-only stack.
    Decoder,
}

impl Stack {
    /// Returns the stable stack prefix used by discoverable activation names.
    fn name(self) -> &'static str {
        match self {
            Self::Encoder => "encoder",
            Self::Decoder => "decoder",
        }
    }
    /// Builds a point of this stack; all tokens of an encoder belong to the source.
    fn point<const D: usize>(self, name: &str, axes: [Axis; D]) -> Point<D> {
        let source = match self {
            Self::Encoder => SourceAxes::All,
            Self::Decoder => SourceAxes::None,
        };
        Point::custom(format!("{}.{name}", self.name()), axes).with_source(source)
    }
    /// Embedded tokens entering the stack, `[batch, token, channel]`.
    pub fn embedding(self) -> Point<3> {
        self.point("embedding", HIDDEN)
    }
    /// Final normalized states, before any task head, `[batch, token, channel]`.
    pub fn final_norm(self) -> Point<3> {
        self.point("final_norm", HIDDEN)
    }
    /// Divisor of the final normalization in F32, `[batch, token, 1]`.
    ///
    /// Hold it fixed to attribute logits to parts of the residual; see
    /// [`Layer::attention_norm_scale`] for its definition.
    pub fn final_norm_scale(self) -> Point<3> {
        self.point("final_norm_scale", HIDDEN)
    }

    /// Address layer `index` of this stack; `Stack::Decoder.layer(i) == Layer::decoder(i)`.
    pub const fn layer(self, index: usize) -> Layer {
        Layer::new(self, index)
    }

    /// Address the layer that a consumer added to this stack as number `index`.
    ///
    /// [`ExtendedModel::insert`](crate::extension::ExtendedModel::insert) and its
    /// relatives return this address. Added layers are numbered in the order they
    /// were added, over all stacks, and never share a name with a built-in layer.
    pub const fn added(self, index: usize) -> Layer {
        Layer {
            stack: self,
            index,
            added: true,
        }
    }
}

// Built-in layer and attention point catalogs.

/// Axes of a hidden state.
const HIDDEN: [Axis; 3] = [Axis::Batch, Axis::Token, Axis::Channel];
/// Axes of a projection split into attention heads.
const PER_HEAD: [Axis; 4] = [Axis::Batch, Axis::Head, Axis::Token, Axis::Channel];
/// Axes of an activation in each selected-expert slot.
const PER_SLOT: [Axis; 4] = [Axis::Batch, Axis::Token, Axis::EXPERT_SLOT, Axis::Channel];
/// Axes of attention scores and probabilities.
const LINKS: [Axis; 4] = [Axis::Batch, Axis::Head, Axis::Query, Axis::Key];

/// Address a zero-based layer without knowing its checkpoint parameter names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    /// Encoder or decoder stack containing the layer.
    stack: Stack,
    /// Zero-based layer index within the stack, or number of an added layer.
    index: usize,
    /// Whether a consumer added the layer to a finished model.
    added: bool,
}

/// Generate documented hidden-state accessors with consistent tensor-axis semantics.
macro_rules! hidden_points {
    ($($method:ident => ($suffix:literal, $doc:literal)),* $(,)?) => {$ (
        /// The returned axes are `[batch, token, channel]`; token and channel selections preserve rank.
        #[doc = $doc]
        pub fn $method(self) -> Point<3> { self.point($suffix, HIDDEN) }
    )*};
}

impl Layer {
    /// Return the stack containing this layer.
    pub const fn stack(self) -> Stack {
        self.stack
    }

    /// Return this layer's zero-based index.
    pub const fn index(self) -> usize {
        self.index
    }

    /// Whether a consumer added this layer to a finished model.
    ///
    /// See [`Stack::added`] and [`crate::extension`].
    pub const fn is_added(self) -> bool {
        self.added
    }

    /// Whether this is one of the `count` layers that a model itself has in `stack`.
    ///
    /// Added layers are numbered from zero too, so the index alone would take one for a block.
    pub(crate) fn is_built_in(self, stack: Stack, count: usize) -> bool {
        !self.added && self.stack == stack && self.index < count
    }

    /// Address layer `index` of `stack`, for code generic over encoder and decoder stacks.
    pub const fn new(stack: Stack, index: usize) -> Self {
        Self {
            stack,
            index,
            added: false,
        }
    }

    /// Address an encoder layer.
    pub const fn encoder(index: usize) -> Self {
        Self::new(Stack::Encoder, index)
    }
    /// Address a decoder-only or target decoder layer.
    pub const fn decoder(index: usize) -> Self {
        Self::new(Stack::Decoder, index)
    }

    /// Address a point of your own in this layer, `<layer>.<name>`.
    ///
    /// Layers added to a model name their activations with it, so two copies of
    /// one layer type never emit the same point:
    ///
    /// ```
    /// use transformers::intervention::{Axis, Point, Stack};
    ///
    /// let probe = Stack::Decoder.added(0);
    /// let latents: Point<3> = probe.point("latents", [Axis::Batch, Axis::Token, Axis::Channel]);
    /// assert_eq!(latents.info().name, "decoder.added.0.latents");
    /// ```
    ///
    /// # Points without a token axis
    ///
    /// A text is generated in many passes. A capture joins their activations along the
    /// token axis, [`Axis::Token`] or [`Axis::Query`]. Without one there is nothing to
    /// join, and the capture holds the value of the latest pass, which after the prompt
    /// is that of a single token. An edit acts in every pass.
    ///
    /// So emit a value per token and summarize the capture afterwards. A running total,
    /// which a layer keeps in its state, needs no token axis: its latest value covers
    /// all tokens.
    pub fn point<const D: usize>(self, name: &str, axes: [Axis; D]) -> Point<D> {
        self.stack.point(&self.local_name(name), axes)
    }

    /// Whether the layer emits `point`, judged by the point's name.
    pub(crate) fn owns(self, point: &PointInfo) -> bool {
        point.name.starts_with(&self.point_name(""))
    }

    /// Returns the name of a point in this layer: `<stack>.layers.<index>.<suffix>`.
    ///
    /// Added layers read `<stack>.added.<index>.<suffix>` instead.
    fn point_name(self, suffix: &str) -> String {
        format!("{}.{}", self.stack.name(), self.local_name(suffix))
    }

    /// Returns the name of a point in this layer without its stack.
    fn local_name(self, suffix: &str) -> String {
        let kind = if self.added { "added" } else { "layers" };
        format!("{kind}.{}.{suffix}", self.index)
    }

    /// What an added layer returns, `[batch, token, channel]`.
    ///
    /// Every layer added with [`crate::extension`] emits it. Built-in layers end
    /// in [`Self::residual_post`] instead and do not list this point.
    pub fn output(self) -> Point<3> {
        self.point("output", HIDDEN)
    }

    // Replaceable computations; `HookedModel::components` lists what a model offers.

    /// The sequence mixer: everything from [`Self::attention_input`] to [`Self::attention_output`].
    ///
    /// Self-attention in most families, a recurrent mixer in others. A norm that
    /// the family applies to the branch's output belongs to it.
    pub const fn attention(self) -> Component {
        Component {
            layer: self,
            part: Part::Attention,
        }
    }

    /// The attention to an encoder: everything from [`Self::cross_attention_input`] to
    /// [`Self::cross_attention_output`].
    ///
    /// Only blocks of a decoder that reads an encoder have one. A norm that the family
    /// applies to the branch's output belongs to it.
    pub const fn cross(self) -> Component {
        Component {
            layer: self,
            part: Part::CrossAttention,
        }
    }

    /// The feed-forward network: everything from [`Self::mlp_input`] to [`Self::mlp_output`].
    ///
    /// Dense or mixture-of-experts. A norm that the family applies to the
    /// branch's output belongs to it.
    pub const fn mlp(self) -> Component {
        Component {
            layer: self,
            part: Part::Mlp,
        }
    }

    /// The whole block: everything from [`Self::residual_pre`] to [`Self::residual_post`].
    pub const fn block(self) -> Component {
        Component {
            layer: self,
            part: Part::Block,
        }
    }
    hidden_points! {
        residual_pre => ("residual.pre", "Residual entering this block, before its first normalization."),
        attention_input => ("attention.input", "Input to the configured self-attention or recurrent mixer, after any pre-sublayer normalization."),
        attention_output => ("attention.output", "Configured self-attention or recurrent mixer output, before residual addition."),
        cross_attention_input => ("cross_attention.input", "Query input to decoder cross attention, after any pre-sublayer normalization."),
        cross_attention_output => ("cross_attention.output", "Cross-attention output before its residual addition."),
        residual_mid => ("residual.mid", "Residual after the mixer's output was added, before the next branch reads it. Blocks whose branches read the same residual have no such point."),
        residual_mid_cross => ("residual.mid_cross", "Residual after the cross attention's output was added, before the MLP branch reads it."),
        mlp_input => ("mlp.input", "Input to the feed-forward operation, after any pre-sublayer normalization."),
        mlp_pre_activation => ("mlp.pre_activation", "Dense/gate projection before its nonlinearity; gated MLPs expose the gate branch."),
        mlp_activation => ("mlp.activation", "After the nonlinearity; gated MLPs expose the gate before multiplication, others exactly what [`Self::mlp_neurons`] holds."),
        mlp_content => ("mlp.content", "Second factor of a gated MLP: the projection that the activated gate multiplies. Dense MLPs have no such point."),
        mlp_neurons => ("mlp.neurons", "The MLP's neurons: exactly what its output projection reads, so that `mlp_neurons * W_out` is the branch before any bias and output norm. A gated MLP multiplies [`Self::mlp_activation`] by [`Self::mlp_content`]."),
        mlp_output => ("mlp.output", "Feed-forward output before residual addition."),
        residual_post => ("residual.post", "Residual after the complete block, before the next block or final normalization."),
    }
    /// Input to this layer's sequence mixer; the same point as [`Self::attention_input`].
    ///
    /// Open compositions call this branch the *mixer* ([`crate::experiment::ResidualBlock`]'s
    /// `mixer` field); checkpoint families call it *attention* even for recurrent mixers
    /// such as DeltaNet. Both methods address the one emitted point
    /// `<stack>.layers.<index>.attention.input`, `[batch, token, channel]`.
    pub fn mixer_input(self) -> Point<3> {
        self.attention_input()
    }

    /// Output of this layer's sequence mixer; the same point as [`Self::attention_output`].
    ///
    /// Emitted before the residual addition as `<stack>.layers.<index>.attention.output`.
    pub fn mixer_output(self) -> Point<3> {
        self.attention_output()
    }

    // Normalization divisors. The names of pre-norms lie outside their branch,
    // because the branch starts at its normalized input: a layer that replaces
    // the branch leaves the norm in place.

    /// Divisor of the norm before the sequence mixer in F32, `[batch, token, 1]`.
    ///
    /// A normalization divides each token by one number, the only way in which it
    /// is not linear: `σ = sqrt(mean(x²) + ε)` for RMSNorm, and the same after
    /// subtracting the mean for LayerNorm. It is this number, before the learned
    /// scale. An edited divisor replaces `σ`, so a value from another run freezes
    /// the normalization, and an edit of the residual then acts linearly on
    /// [`Self::attention_input`]. A divisor of zero gives a zero token.
    ///
    /// Blocks without a norm at this place have no such point. Where one norm feeds
    /// several branches, this is it.
    pub fn attention_norm_scale(self) -> Point<3> {
        self.point("attention_norm.scale", HIDDEN)
    }

    /// Divisor of the norm before decoder cross attention in F32, `[batch, token, 1]`.
    ///
    /// See [`Self::attention_norm_scale`].
    pub fn cross_attention_norm_scale(self) -> Point<3> {
        self.point("cross_attention_norm.scale", HIDDEN)
    }

    /// Divisor of the norm before the feed-forward network in F32, `[batch, token, 1]`.
    ///
    /// See [`Self::attention_norm_scale`].
    pub fn mlp_norm_scale(self) -> Point<3> {
        self.point("mlp_norm.scale", HIDDEN)
    }

    /// Divisor of the norm that a block applies to its mixer's output, in F32, `[batch, token, 1]`.
    ///
    /// See [`Self::attention_norm_scale`]. Gemma, OLMo 2 and Muse Glimmer have such norms.
    pub fn attention_post_norm_scale(self) -> Point<3> {
        self.point("attention.post_norm_scale", HIDDEN)
    }

    /// Divisor of the norm that a block applies to its cross attention's output, in F32, `[batch, token, 1]`.
    ///
    /// See [`Self::attention_norm_scale`].
    pub fn cross_attention_post_norm_scale(self) -> Point<3> {
        self.point("cross_attention.post_norm_scale", HIDDEN)
    }

    /// Divisor of the norm that a block applies to its MLP's output, in F32, `[batch, token, 1]`.
    ///
    /// See [`Self::attention_norm_scale`]. Gemma, OLMo 2 and Muse Glimmer have such norms.
    pub fn mlp_post_norm_scale(self) -> Point<3> {
        self.point("mlp.post_norm_scale", HIDDEN)
    }

    // Sparse mixture-of-experts points. Every sparse layer emits those of the router and
    // of the routed experts; the two branches are points only beside shared experts.

    /// Router scores `z` of a sparse MoE layer, `[batch, token, expert]`.
    ///
    /// Emitted after the router projection, before any softmax or sigmoid and before
    /// the choice of experts, so edits change which experts run and their mixture
    /// weights. The last axis is [`Axis::EXPERT`]. The sparse layers of Qwen3-MoE,
    /// gpt-oss, DeepSeek-V2/V3, Nemotron-H, and composed models emit it, and so they do
    /// with [`Self::expert_ids`], [`Self::router_weights`], [`Self::expert_neurons`],
    /// and [`Self::expert_outputs`]. Dense layers have none of these points.
    ///
    /// Most routers rank the scores themselves. DeepSeek-V3 and Nemotron-H rank
    /// `sigmoid(z) + b`, where a fixed bias `b` for each expert evens out how often the
    /// experts run and stays out of their weights. A very low score gives an expert the
    /// weight zero there, but its bias may still win it a slot.
    pub fn router_logits(self) -> Point<3> {
        self.point(
            "mlp.router_logits",
            [Axis::Batch, Axis::Token, Axis::EXPERT],
        )
    }

    /// Which expert runs in each slot, `[batch, token, expert_slot]`, as F32 numbers.
    ///
    /// `e[b, t, j]` is the expert that the router ranks `j`-th for the token, counted
    /// from zero along the last axis of [`Self::router_logits`]. F32 holds every ID
    /// below `2^24` exactly. The same expert may sit in another slot for the next token,
    /// so an experiment on one expert looks here for its slots:
    ///
    /// ```
    /// use std::cell::RefCell;
    /// use burn::backend::Flex;
    /// use transformers::{intervention::{Hooks, Layer}, operations::insert_axis};
    ///
    /// let layer = Layer::decoder(3);
    /// let ids = RefCell::new(None);
    /// let mut hooks = Hooks::<Flex>::new();
    /// // Remove what expert 5 adds, wherever it runs.
    /// hooks.observe(layer.expert_ids(), |x| *ids.borrow_mut() = Some(x));
    /// hooks.edit(layer.expert_outputs(), |outputs| {
    ///     let ids = ids.borrow().clone().expect("a layer emits its IDs first");
    ///     let runs = insert_axis::<_, 3, 4, _>(ids.equal_elem(5.0), 3);
    ///     let shape = outputs.dims();
    ///     outputs.mask_fill(runs.expand(shape), 0.0)
    /// });
    /// ```
    ///
    /// The point is read-only, because the scores decide: to run other experts, edit
    /// [`Self::router_logits`]. Padding reads zero, which is also the ID of an expert.
    pub fn expert_ids(self) -> Point<3> {
        self.point(
            "mlp.expert_ids",
            [Axis::Batch, Axis::Token, Axis::EXPERT_SLOT],
        )
    }

    /// Mixture weights `w` of the selected experts, `[batch, token, expert_slot]`.
    ///
    /// Emitted in F32 after the choice of experts and any renormalization and scaling:
    /// slot `j` weights expert `j` of [`Self::expert_ids`]. Edits rescale what each
    /// selected expert adds without changing which experts run.
    pub fn router_weights(self) -> Point<3> {
        self.point(
            "mlp.router_weights",
            [Axis::Batch, Axis::Token, Axis::EXPERT_SLOT],
        )
    }

    /// Neurons `n` of the expert in each slot, `[batch, token, expert_slot, channel]`.
    ///
    /// They are what the expert's output projection reads, like the neurons of a dense
    /// MLP: `n = act(x W_gate) * x W_up` in a gated expert, the clamped unit of both
    /// branches in gpt-oss, and `n = act(x W_up)` in Nemotron-H. Channel `i` is a
    /// neuron of the expert that [`Self::expert_ids`] names, so two slots share a
    /// neuron only if they run the same expert.
    ///
    /// Computed only on request, because it is `K` times as large as the neurons of a
    /// dense MLP of the same width. Padding reads zero and takes no edit. All experts of
    /// the layer must have the same number of neurons, as in every family listed here.
    pub fn expert_neurons(self) -> Point<4> {
        self.point("mlp.expert_neurons", PER_SLOT)
    }

    /// What the expert in each slot adds, `[batch, token, expert_slot, channel]`.
    ///
    /// `o[j] = w[j] (n[j] W_out + b)`: the mixture weight of [`Self::router_weights`]
    /// times the output of the expert, in the dtype in which the family adds experts
    /// (F32 in DeepSeek and Nemotron-H, else that of the residual stream). The sum over
    /// the slots is the routed output: [`Self::routed_output`] beside shared experts,
    /// and otherwise all that the network computes. Nemotron-H may run its experts in a
    /// narrower space; then so are these outputs, and a common projection takes their
    /// sum back to the residual width.
    ///
    /// Zeroing a slot removes one expert and leaves the others as they are. Lowering
    /// its score in [`Self::router_logits`] lets the next expert run in its place.
    /// Computed only on request; padding reads zero and takes no edit.
    pub fn expert_outputs(self) -> Point<4> {
        self.point("mlp.expert_outputs", PER_SLOT)
    }

    /// Weighted sum of the routed experts, `[batch, token, channel]`.
    ///
    /// Emitted before the output of the shared experts is added, so edits reach only
    /// the routed branch. Only layers that have shared experts emit it: those of
    /// DeepSeek-V2/V3, Nemotron-H, and composed models with shared experts. Elsewhere
    /// this sum is the output of the whole network, [`Self::mlp_output`] unless a norm
    /// follows.
    pub fn routed_output(self) -> Point<3> {
        self.point("mlp.routed_output", HIDDEN)
    }

    /// Output of the shared experts, which run for every token, `[batch, token, channel]`.
    ///
    /// Emitted by the layers that emit [`Self::routed_output`], after any gate on the
    /// shared experts and before the two are added.
    pub fn shared_output(self) -> Point<3> {
        self.point("mlp.shared_output", HIDDEN)
    }

    /// Address projected self-attention tensors in this layer.
    pub const fn self_attention(self) -> AttentionPoints {
        AttentionPoints {
            layer: self,
            cross: false,
        }
    }
    /// Address projected cross-attention tensors in this layer.
    pub const fn cross_attention(self) -> AttentionPoints {
        AttentionPoints {
            layer: self,
            cross: true,
        }
    }
    /// Address what this layer's recurrent mixer writes, forgets, and reads.
    ///
    /// Gated DeltaNet and Mamba-2 emit these points instead of those of
    /// [`Self::self_attention`].
    pub const fn recurrence(self) -> RecurrencePoints {
        RecurrencePoints::new(self)
    }
}

impl core::fmt::Display for Layer {
    /// Writes the layer's name, such as `decoder.layers.3` or `decoder.added.0`.
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(self.point_name("").trim_end_matches('.'))
    }
}

/// A computation of a model that another one can replace.
///
/// It reads the activation at [`Self::input`] and produces the one at
/// [`Self::output`], both `[batch, token, channel]`. Address one with
/// [`Layer::attention`], [`Layer::cross`], [`Layer::mlp`], or [`Layer::block`];
/// [`HookedModel::components`](crate::architecture::HookedModel::components)
/// lists those of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Component {
    /// Layer that owns the computation.
    layer: Layer,
    /// Which computation of the layer.
    part: Part,
}

/// The replaceable computations of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    /// The sequence mixer.
    Attention,
    /// The decoder's attention to an encoder.
    CrossAttention,
    /// The feed-forward network.
    Mlp,
    /// The whole residual block.
    Block,
}

impl Component {
    /// The layer that owns the computation.
    pub const fn layer(self) -> Layer {
        self.layer
    }

    /// Which computation of the layer this is.
    pub(crate) const fn part(self) -> Part {
        self.part
    }

    /// The activation the computation reads.
    pub fn input(self) -> Point<3> {
        match self.part {
            Part::Attention => self.layer.attention_input(),
            Part::CrossAttention => self.layer.cross_attention_input(),
            Part::Mlp => self.layer.mlp_input(),
            Part::Block => self.layer.residual_pre(),
        }
    }

    /// The activation the computation produces.
    pub fn output(self) -> Point<3> {
        match self.part {
            Part::Attention => self.layer.attention_output(),
            Part::CrossAttention => self.layer.cross_attention_output(),
            Part::Mlp => self.layer.mlp_output(),
            Part::Block => self.layer.residual_post(),
        }
    }

    /// The divisor of the norm that belongs to the computation's residual branch, but not to it.
    ///
    /// It normalizes what the computation reads or, in a post-norm block, the sum that
    /// the residual addition gives. `None` for a whole block, whose norms belong to its
    /// branches. A model lists the point only if it has the norm; see
    /// [`Layer::attention_norm_scale`].
    pub fn norm_scale(self) -> Option<Point<3>> {
        match self.part {
            Part::Attention => Some(self.layer.attention_norm_scale()),
            Part::CrossAttention => Some(self.layer.cross_attention_norm_scale()),
            Part::Mlp => Some(self.layer.mlp_norm_scale()),
            Part::Block => None,
        }
    }

    /// The divisor of the norm that ends the computation, or `None` for a whole block.
    ///
    /// Like [`Self::norm_scale`], but for the norm that some models apply to a branch
    /// before they add it to the residual.
    pub fn post_norm_scale(self) -> Option<Point<3>> {
        match self.part {
            Part::Attention => Some(self.layer.attention_post_norm_scale()),
            Part::CrossAttention => Some(self.layer.cross_attention_post_norm_scale()),
            Part::Mlp => Some(self.layer.mlp_post_norm_scale()),
            Part::Block => None,
        }
    }

    /// Whether the computation emits `point` on the way from its input to its output.
    ///
    /// Such a point disappears when a layer replaces the computation. The input
    /// and the output themselves stay.
    pub fn contains(self, point: &PointInfo) -> bool {
        let inner = match self.part {
            Part::Attention => "attention.",
            Part::CrossAttention => "cross_attention.",
            Part::Mlp => "mlp.",
            Part::Block => "",
        };
        point.name.starts_with(&self.layer.point_name(inner))
            && point.name != self.input().info.name
            && point.name != self.output().info.name
    }

    /// Whether `other` is this computation or a part of it.
    pub fn encloses(self, other: Self) -> bool {
        self == other || self.part == Part::Block && self.layer == other.layer
    }
}

impl core::fmt::Display for Component {
    /// Writes the component's name, such as `decoder.layers.3.mlp`.
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let part = match self.part {
            Part::Attention => "attention",
            Part::CrossAttention => "cross_attention",
            Part::Mlp => "mlp",
            Part::Block => "block",
        };
        formatter.write_str(&self.layer.point_name(part))
    }
}

/// Typed attention points; only advertise points the executing model can expose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionPoints {
    /// Layer whose attention computation emits these activations.
    layer: Layer,
    /// Whether names address cross-attention instead of self-attention.
    cross: bool,
}

impl AttentionPoints {
    /// The layer that owns the attention.
    pub const fn layer(self) -> Layer {
        self.layer
    }

    /// Whether this is a decoder's attention to an encoder.
    pub const fn is_cross(self) -> bool {
        self.cross
    }

    /// Builds a point of this attention; `cross` tells which positions cross attention takes from the source.
    fn point<const D: usize>(self, suffix: &str, axes: [Axis; D], cross: SourceAxes) -> Point<D> {
        if self.cross {
            let point = self.layer.point(&format!("cross_attention.{suffix}"), axes);
            point.with_source(cross)
        } else {
            self.layer.point(&format!("attention.{suffix}"), axes)
        }
    }

    /// Normalized compressed key/value states before MLA expansion, `[batch, token, latent]`.
    pub fn kv_latent(self) -> Point<3> {
        self.point("kv_latent", HIDDEN, SourceAxes::All)
    }

    /// Normalized optional query bottleneck before MLA query expansion, `[batch, token, latent]`.
    pub fn query_latent(self) -> Point<3> {
        self.point("query_latent", HIDDEN, SourceAxes::None)
    }

    /// What each query head's projection reads, `[batch, head, token, channel]` in residual width.
    ///
    /// Every head reads the same hidden state, so the unedited activation repeats
    /// it along the head axis without copying. An edit of one head changes only
    /// that head's queries, which is what path patching needs: "what if head 3
    /// alone had seen the other prompt here?". An output gate that shares the
    /// query projection follows.
    pub fn query_input(self) -> Point<4> {
        self.point("query_input", PER_HEAD, SourceAxes::None)
    }
    /// What each key head's projection reads, `[batch, key_value_head, token, channel]`.
    ///
    /// Like [`Self::query_input`], with the native key/value heads: an edit reaches
    /// every query head that shares the key head. Multi-head latent attention has one
    /// entry per query head, because every head expands its own key.
    pub fn key_input(self) -> Point<4> {
        self.point("key_input", PER_HEAD, SourceAxes::All)
    }
    /// What each value head's projection reads, `[batch, key_value_head, token, channel]`.
    ///
    /// Like [`Self::key_input`], with the same heads.
    pub fn value_input(self) -> Point<4> {
        self.point("value_input", PER_HEAD, SourceAxes::All)
    }

    /// Queries entering attention, after caller-applied normalization and position transforms.
    pub fn query(self) -> Point<4> {
        self.point("query", PER_HEAD, SourceAxes::None)
    }
    /// Keys entering attention after caller-applied transforms: native KV heads
    /// for grouped-query attention, expanded heads for multi-head latent attention.
    pub fn key(self) -> Point<4> {
        self.point("key", PER_HEAD, SourceAxes::All)
    }
    /// Values entering attention: native KV heads for grouped-query attention,
    /// expanded heads for multi-head latent attention.
    pub fn value(self) -> Point<4> {
        self.point("value", PER_HEAD, SourceAxes::All)
    }
    /// Scaled/softcapped scores, before additive bias and exclusion masks.
    ///
    /// In F16 and BF16 models scores and patterns are F32, unless the layer runs the
    /// eager graph ([`AttentionPrecisionMode::matrix_dtype`]).
    ///
    /// [`AttentionPrecisionMode::matrix_dtype`]: crate::attention::AttentionPrecisionMode::matrix_dtype
    pub fn scores(self) -> Point<4> {
        self.point("scores", LINKS, SourceAxes::Keys)
    }
    /// Attention probabilities after softmax and exclusions; see the executing method's edit constraints.
    pub fn pattern(self) -> Point<4> {
        self.point("pattern", LINKS, SourceAxes::Keys)
    }
    /// Probability mass each query row assigns to a learned attention sink, `[batch, head, query]`.
    ///
    /// Attention with sinks normalizes each row over the keys plus one sink
    /// column and then drops that column, so `p_sink = 1 - sum_k pattern`:
    /// zero when no mass reaches the sink and one for a row whose keys are
    /// all excluded. The point is derived and read-only; implementations emit
    /// it with [`Hooks::apply_sink_probability`] only where sinks exist and
    /// list it in their catalogs only then.
    pub fn sink_probability(self) -> Point<3> {
        self.point(
            "sink_probability",
            [Axis::Batch, Axis::Head, Axis::Query],
            SourceAxes::None,
        )
    }

    /// Per-query-head context before output gating and output projection.
    pub fn head_context(self) -> Point<4> {
        self.point("head_context", PER_HEAD, SourceAxes::None)
    }

    /// Factor that a gated attention multiplies into [`Self::head_context`], in the same axes.
    ///
    /// The gate after its nonlinearity, such as `sigmoid(g)`. Only attention with
    /// an output gate has this point.
    pub fn output_gate(self) -> Point<4> {
        self.point("output_gate", PER_HEAD, SourceAxes::None)
    }

    /// What each query head adds to the attention output, `[batch, head, token, channel]` in residual width.
    ///
    /// `o[h] = c[h] W_O[h]` with the gated context `c[h]`. The sum over the heads,
    /// plus the bias of the output projection if it has one, is the output before
    /// any output norm. Computed only on request: a complete capture is as large as
    /// one hidden state per head.
    pub fn head_output(self) -> Point<4> {
        self.point("head_output", PER_HEAD, SourceAxes::None)
    }
    /// Catalog the six points between projection and output, without claiming a model supports them.
    ///
    /// [`GroupedQueryAttention::activation_points`](crate::attention::GroupedQueryAttention::activation_points)
    /// lists everything one attention module emits, also the per-head inputs and
    /// outputs and what only some modules have, with the sizes.
    pub fn all(self) -> Vec<PointInfo> {
        vec![
            self.query().info(),
            self.key().info(),
            self.value().info(),
            self.scores().info(),
            self.pattern().info(),
            self.head_context().info(),
        ]
    }
}

#[cfg(test)]
#[path = "intervention_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "intervention/validity_tests.rs"]
mod validity_tests;
