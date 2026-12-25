//! The hook engine: registered actions, the scopes that run them, and their results.
//!
//! A *scope* is one execution the registered actions belong to. There are three:
//!
//! | Scope | Passes | Token index | Key index |
//! |---|---|---|---|
//! | [`Hooks::run`] | one stateless pass | input column | input column |
//! | [`Hooks::run_pass`] | one cached pass | input column of the pass | cache position |
//! | [`Hooks::run_passes`] | a whole generation | column of the sequence | column of the sequence |
//!
//! Emitting an activation works the same way in all of them:
//!
//! 1. Declared validity zeroes elements that stand for no token.
//! 2. Every matching action, in registration order, selects its part of the
//!    activation. In a cached pass the activation is first converted to the
//!    addresses above, and an edit is converted back (see `pass.rs`).
//! 3. An edit re-applies validity and the point's own constraint
//!    (see `emission.rs`).
//! 4. Layers that an extended model added at the point run on the result
//!    (see `layers.rs`).
//! 5. *Settled* actions ([`Selection::settled`]) do the same as the others after
//!    all of that, whenever they were registered. They read the value with which
//!    the model continues, as something downstream of the point does.
//!
//! Nothing happens for points that no action or layer requests.
//!
//! Which pass may begin, which actions it owes an activation, and whether results
//! may be read afterwards is decided by the verified account in `progress.rs`.

use std::{
    borrow::Cow,
    fmt,
    sync::atomic::{AtomicU64, Ordering},
};

use burn::tensor::{
    DType, Tensor,
    backend::{AutodiffBackend, Backend},
};

use super::{
    AttentionPoints, Axis, KeyAxis, PassLayout, Point, PointInfo, PointValidity, Selection,
    SequencePlan, Site, SourceAxes,
    capture::{Finished, JoinPlan, Placement, Saved},
    emission::{AxisConversion, Emission, Frame},
    entry::{Action, CaptureState, Entry, range_text},
    layers::LayerGroup,
    progress::{Progress, Refusal, open_progress},
    sequence::Sequence,
    window::{OPEN_END, is_due},
};
use crate::{Error, Result};

/// Typed handle to a selected capture, owned by the [`Hooks`] that created it.
#[derive(Clone, Debug)]
pub struct Capture<const D: usize> {
    /// Unique hook-collection identity that prevents cross-collection handle reuse.
    owner: u64,
    /// Index of the capture action in its owning collection.
    entry: usize,
}

/// Handle to a capture whose rank is known only at run time.
///
/// Created by [`Hooks::capture_dynamic`] for catalog-driven tools that capture
/// every point a model lists without knowing ranks at compile time.
#[derive(Clone, Debug)]
pub struct DynamicCapture {
    /// Unique hook-collection identity that prevents cross-collection handle reuse.
    owner: u64,
    /// Index of the capture action in its owning collection.
    entry: usize,
    /// Captured point, retained so results can be labeled.
    point: PointInfo,
}

impl DynamicCapture {
    /// The captured point's name and axes.
    pub fn point(&self) -> &PointInfo {
        &self.point
    }
}

/// A captured activation of run-time rank: row-major values plus their shape.
#[derive(Clone, Debug)]
pub struct DynamicActivation<B: Backend> {
    /// Flattened row-major values, on the device that produced them.
    pub values: Tensor<B, 1>,
    /// Original dimensions; `values` holds their product of elements.
    pub shape: Vec<usize>,
}

impl<B: Backend> DynamicActivation<B> {
    /// Restores the original rank-`D` tensor; fails if the activation has another rank.
    pub fn into_tensor<const D: usize>(self) -> Result<Tensor<B, D>> {
        let shape: [usize; D] = self.shape.clone().try_into().map_err(|_| {
            Error::shape(
                "hooks.dynamic_activation",
                format!("rank {D}"),
                format!("{:?}", self.shape),
            )
        })?;
        Ok(self.values.reshape(shape))
    }
}

/// An action whose selected tokens or keys a sequence did not reach; see [`Hooks::unreached`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unreached {
    /// Point at which the action was registered.
    pub point: PointInfo,
    /// Axis on which the sequence ended too early: tokens, queries, or keys.
    pub axis: Axis,
    /// First selected column.
    pub start: usize,
    /// End of the selection, or `None` when it is open, as in `7..`.
    pub end: Option<usize>,
}

impl fmt::Display for Unreached {
    /// Names the point, the axis, and the selection as it was written.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let selection = range_text(&(self.start..self.end.unwrap_or(OPEN_END)));
        write!(
            formatter,
            "{}: {:?} selection {selection}",
            self.point.name, self.axis
        )
    }
}

/// Next hook-collection identity used to reject captures belonging to another owner.
static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

/// State of the execution that registered actions currently belong to.
struct Scope<B: Backend> {
    /// Which passes ran, what they owed the actions, and whether results may be read.
    progress: Progress,
    /// The sequence that several passes process, or `None` for a single pass.
    sequence: Option<Sequence<B>>,
    /// Token layout of the executing pass; `None` when tensors have the input's own layout.
    layout: Option<PassLayout<B>>,
    /// Keys read by the executing attention of a cached pass.
    keys: Option<KeyAxis<B>>,
}

/// Scoped, ordered activation actions. Create one collection per experiment run policy.
/// No `Send` or `'static` bound is imposed on callbacks, so local modules can be borrowed.
pub struct Hooks<'a, B: Backend> {
    /// Collection identity attached to all capture handles issued here.
    owner: u64,
    /// Registered actions in the exact order that execution must apply them.
    entries: Vec<Entry<'a, B>>,
    /// Execution-scoped validity masks, applied even when no action is registered.
    ///
    /// An added layer appends those of its own points while it runs.
    pub(super) validity: Vec<PointValidity<B>>,
    /// The active execution scope, if any.
    scope: Option<Scope<B>>,
    /// Actions of the latest sequence whose selected columns were not all processed.
    unreached: Vec<Unreached>,
    /// Layers added to the model that is running, outermost extended model first.
    pub(super) layers: Vec<LayerGroup<B>>,
}

impl<B: Backend> Default for Hooks<'_, B> {
    /// Creates an empty hook collection with its own capture-handle identity.
    fn default() -> Self {
        Self::new()
    }
}

// Registration: the actions of one experiment.
impl<'a, B: Backend> Hooks<'a, B> {
    /// Create an empty collection. No tensors are retained until requested.
    pub fn new() -> Self {
        Self {
            owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
            entries: Vec::new(),
            validity: Vec::new(),
            scope: None,
            unreached: Vec::new(),
            layers: Vec::new(),
        }
    }

    /// Whether no captures or edits have been registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether an action requests this point in the executing pass.
    ///
    /// Kernels use it to avoid materializing an intermediate nobody reads. In a
    /// generation, an action whose tokens lie outside the pass does not count.
    pub fn is_requested(&self, point: PointInfo) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.point == point && self.is_active(entry))
    }

    /// Keeps the masks of those points that an action reads.
    ///
    /// Elsewhere the padding may hold what the model computed: nobody looks at it, and
    /// an added layer receives its input as the model without hooks would pass it on.
    pub(crate) fn requested_validity(
        &self,
        mut validity: Vec<PointValidity<B>>,
    ) -> Vec<PointValidity<B>> {
        validity.retain(|mask| self.is_requested(mask.point.clone()));
        validity
    }

    /// Whether the executing pass holds any of the entry's selected columns.
    fn is_active(&self, entry: &Entry<'_, B>) -> bool {
        self.scope.as_ref().is_none_or(|scope| scope.holds(entry))
    }

    /// Whether execution must visit a point for an action, scoped validity, or an added layer.
    ///
    /// Model and kernel dispatch should use this predicate when skipping an
    /// intermediate would also skip a declared validity invariant. A kernel that
    /// skips one calls [`Self::skip_point`] instead of [`Self::apply`].
    pub fn needs_point(&self, point: PointInfo) -> bool {
        self.validity.iter().any(|mask| mask.point == point)
            || self.holds_layer(&point)
            || self.is_requested(point)
    }

    /// Whether something may change this point in the executing pass.
    ///
    /// True for an edit or a replacement of tokens that the pass holds, for a
    /// capture that keeps gradients, and for an added layer after the point. A
    /// kernel that *derives* an activation from what it computes anyway, such as
    /// the output of a single head, uses it to keep its own numbers when nobody
    /// changes the derived ones:
    ///
    /// ```
    /// use burn::tensor::{Tensor, backend::Backend};
    /// use transformers::{Result, intervention::{Hooks, Point}};
    ///
    /// /// Emits the `count` terms of a sum, and applies what an edit makes of them.
    /// fn emit_terms<B: Backend>(
    ///     sum: Tensor<B, 2>,
    ///     count: usize,
    ///     terms: impl FnOnce() -> Tensor<B, 3>,
    ///     point: Point<3>,
    ///     hooks: &mut Hooks<'_, B>,
    /// ) -> Result<Tensor<B, 2>> {
    ///     if !hooks.needs_point(point.info()) {
    ///         let [tokens, channels] = sum.dims();
    ///         hooks.skip_point(point, [count, tokens, channels], sum.dtype(), &sum.device())?;
    ///         return Ok(sum);
    ///     }
    ///     let changes = hooks.is_edited(point.info());
    ///     let terms = terms();
    ///     let read = hooks.apply(point, terms.clone())?;
    ///     Ok(if changes { sum + (read - terms).sum_dim(0).squeeze_dim(0) } else { sum })
    /// }
    /// ```
    pub fn is_edited(&self, point: PointInfo) -> bool {
        self.is_followed_by_layer(&point)
            || self.entries.iter().any(|entry| {
                entry.point == point && entry.action.changes_activation() && self.is_active(entry)
            })
    }

    /// Whether this scope has registered actions, active validity invariants, or added layers.
    /// Unlike [`Self::is_empty`], this includes work that no experiment registered.
    pub fn has_work(&self) -> bool {
        !self.entries.is_empty() || !self.validity.is_empty() || !self.layers.is_empty()
    }

    /// Returns the layout of the executing cached pass.
    pub(super) fn executing_layout(&self) -> Option<&PassLayout<B>> {
        self.scope.as_ref()?.layout.as_ref()
    }

    /// Capture the selected tensor on its device, detached from the gradient graph.
    ///
    /// A point emitted repeatedly in one pass retains the latest value;
    /// model-provided points occur once per pass. Over a generation
    /// ([`Self::run_passes`]) the capture grows to every selected token. A point
    /// [without a token axis](super::Layer::point) keeps the value of the latest pass
    /// instead.
    pub fn capture<const D: usize>(&mut self, selection: impl Into<Selection<D>>) -> Capture<D> {
        self.capture_impl(selection.into(), true)
    }

    /// Capture while retaining gradient connectivity, and record the gradient at the activation.
    ///
    /// The captured tensor stays part of the graph, with its associated memory,
    /// so a loss may use it. After `loss.backward()`, [`Self::gradient`] returns
    /// the gradient of the loss with respect to the activation at this place in
    /// the order of actions; no model parameter needs to require gradients.
    ///
    /// The gradient is the first-order effect of an edit at the same place. It is
    /// zero where an edit has no effect: at padding, and at attention links from a
    /// query to keys that it may not attend to. In a generation it equals that of
    /// one stateless pass.
    ///
    /// The model treats the point as edited, also on a backend without gradients. It then
    /// may take another numerical path than with [`Self::capture`], which can change the
    /// last bits of its output.
    pub fn capture_with_grad<const D: usize>(
        &mut self,
        selection: impl Into<Selection<D>>,
    ) -> Capture<D> {
        self.capture_impl(selection.into(), false)
    }

    /// Registers a capture with an explicit graph-retention policy and a collection-bound handle.
    fn capture_impl<const D: usize>(
        &mut self,
        selection: Selection<D>,
        detach: bool,
    ) -> Capture<D> {
        let handle = Capture {
            owner: self.owner,
            entry: self.entries.len(),
        };
        self.register(
            selection,
            Action::Capture {
                detach,
                state: CaptureState::Empty,
            },
        );
        handle
    }

    /// Appends an action for a typed selection.
    fn register<const D: usize>(&mut self, selection: Selection<D>, action: Action<'a, B>) {
        let Selection {
            point,
            slices,
            settled,
        } = selection;
        self.entries.push(Entry {
            settled,
            ..Entry::new(point.info, slices, action)
        });
    }

    /// Capture a complete point of any rank, detached, for catalog-driven tools.
    ///
    /// Read the result with [`Self::get_dynamic`]. For example, capturing every
    /// point a model lists reproduces a full activation cache. Attention scores
    /// and patterns grow with the square of the text; for a long one, leave out
    /// the points whose axes contain [`Axis::Key`].
    ///
    /// ```
    /// use burn::{backend::Flex, tensor::Tensor};
    /// use transformers::intervention::{Hooks, Layer};
    ///
    /// let points = vec![Layer::decoder(0).mlp_output().info()];
    /// let mut hooks = Hooks::<Flex>::new();
    /// let handles = points
    ///     .iter()
    ///     .map(|point| hooks.capture_dynamic(point.clone()))
    ///     .collect::<Vec<_>>();
    /// hooks.run(points, |hooks| {
    ///     let device = Default::default();
    ///     hooks.apply(Layer::decoder(0).mlp_output(), Tensor::ones([1, 2, 4], &device))
    /// })?;
    /// let activation = hooks.get_dynamic(&handles[0])?;
    /// assert_eq!(activation.shape, [1, 2, 4]);
    /// # Ok::<(), transformers::Error>(())
    /// ```
    pub fn capture_dynamic(&mut self, point: PointInfo) -> DynamicCapture {
        let handle = DynamicCapture {
            owner: self.owner,
            entry: self.entries.len(),
            point: point.clone(),
        };
        self.entries.push(Entry::new(
            point,
            Vec::new(),
            Action::Capture {
                detach: true,
                state: CaptureState::Empty,
            },
        ));
        handle
    }

    /// Transform a selected activation. The closure receives a rank-preserving slice.
    ///
    /// In a generation the closure runs once per pass that holds a selected
    /// token, with that pass's part of the selection: the whole prompt, a chunk of
    /// it, or one token. The result equals that of one stateless pass if the edit
    /// treats each token on its own. It may combine rows, heads, and channels, but
    /// a mean over the token axis, for example, would differ from pass to pass;
    /// compute it beforehand and move it into the closure.
    ///
    /// Attention scores need the same care on their key axis. They have a defined
    /// value only for keys to which the query may attend; the other entries depend
    /// on how the text was split into passes, so an edit that compares keys, or
    /// that combines rows of unequal padding, must leave them out.
    pub fn edit<const D: usize>(
        &mut self,
        selection: impl Into<Selection<D>>,
        mut edit: impl FnMut(Tensor<B, D>) -> Tensor<B, D> + 'a,
    ) {
        self.try_edit_at(selection, move |tensor, _| Ok(edit(tensor)));
    }

    /// Transform a selected activation, knowing where in the sequence it lies.
    ///
    /// ```
    /// use burn::{backend::Flex, tensor::Tensor};
    /// use transformers::intervention::{Hooks, Layer};
    ///
    /// // Steer with a strength that decays over the generated tokens.
    /// let prompt = 4;
    /// let direction = Tensor::<Flex, 3>::ones([1, 1, 8], &Default::default());
    /// let mut hooks = Hooks::<Flex>::new();
    /// hooks.edit_at(Layer::decoder(2).residual_post().tokens(prompt..), move |hidden, site| {
    ///     let age = (site.columns.start - prompt) as f32;
    ///     hidden + direction.clone() * (0.9_f32).powf(age)
    /// });
    /// ```
    pub fn edit_at<const D: usize>(
        &mut self,
        selection: impl Into<Selection<D>>,
        mut edit: impl FnMut(Tensor<B, D>, &Site) -> Tensor<B, D> + 'a,
    ) {
        self.try_edit_at(selection, move |tensor, site| Ok(edit(tensor, site)));
    }

    /// Transform a selected activation with an application-defined fallible callback.
    pub fn try_edit<const D: usize>(
        &mut self,
        selection: impl Into<Selection<D>>,
        mut edit: impl FnMut(Tensor<B, D>) -> Result<Tensor<B, D>> + 'a,
    ) {
        self.try_edit_at(selection, move |tensor, _| edit(tensor));
    }

    /// The fallible form of [`Self::edit_at`].
    pub fn try_edit_at<const D: usize>(
        &mut self,
        selection: impl Into<Selection<D>>,
        mut edit: impl FnMut(Tensor<B, D>, &Site) -> Result<Tensor<B, D>> + 'a,
    ) {
        let callback = move |tensor: Tensor<B, 1>, shape: Vec<usize>, site: &Site| {
            let shape: [usize; D] = shape.try_into().map_err(|_| {
                Error::configuration("hooks.rank", "callback rank does not match point")
            })?;
            Ok(Saved::from_tensor(edit(tensor.reshape(shape), site)?))
        };
        self.register(selection.into(), Action::Edit(Box::new(callback)));
    }

    /// Inspect a detached on-device selection without retaining it in this collection.
    ///
    /// Compute a reduction or record your own small result in the callback. The
    /// forward tensor and its gradient connectivity remain unchanged, and no
    /// slice assignment, validity re-application, or point constraint runs for
    /// an observer. Like every action it makes the model compute the point:
    /// observing attention scores or a pattern forms the full quadratic matrix.
    pub fn observe<const D: usize>(
        &mut self,
        selection: impl Into<Selection<D>>,
        mut observe: impl FnMut(Tensor<B, D>) + 'a,
    ) {
        self.observe_at(selection, move |tensor, _| observe(tensor));
    }

    /// Inspect a detached selection, knowing where in the sequence it lies.
    pub fn observe_at<const D: usize>(
        &mut self,
        selection: impl Into<Selection<D>>,
        mut observe: impl FnMut(Tensor<B, D>, &Site) + 'a,
    ) {
        let callback = move |tensor: Tensor<B, 1>, shape: Vec<usize>, site: &Site| {
            let shape: [usize; D] = shape.try_into().map_err(|_| {
                Error::configuration("hooks.rank", "observer rank does not match point")
            })?;
            observe(tensor.reshape(shape), site);
            Ok(())
        };
        self.register(selection.into(), Action::Observe(Box::new(callback)));
    }

    /// Replace a selected activation, for example with a saved clean-run tensor.
    ///
    /// `tensor` covers the whole selection. In a generation every pass takes the
    /// tokens (and attention keys) it holds, so a capture of one generation
    /// can be replayed into another. A donor for an open selection may be longer
    /// than the sequence turns out to be; reaching a token beyond it is an error.
    ///
    /// The donor's first token belongs to the first selected column. A sequence
    /// that continues a filled cache ([`SequencePlan::after`]) therefore requires
    /// an explicit token selection.
    pub fn replace<const D: usize>(
        &mut self,
        selection: impl Into<Selection<D>>,
        tensor: Tensor<B, D>,
    ) {
        self.register(
            selection.into(),
            Action::Replace(Saved::from_tensor(tensor)),
        );
    }
}

// Results of the latest successful scope.
impl<B: Backend> Hooks<'_, B> {
    /// Read a capture from the latest successful run. No implicit host transfer occurs.
    pub fn get<const D: usize>(&self, capture: &Capture<D>) -> Result<Tensor<B, D>> {
        let (point, finished) = self.finished(capture.owner, capture.entry)?;
        finished
            .saved
            .to_tensor()
            .ok_or_else(|| Error::configuration(&point.name, "capture rank mismatch"))
    }

    /// Read a run-time-rank capture from the latest successful run, still on device.
    pub fn get_dynamic(&self, capture: &DynamicCapture) -> Result<DynamicActivation<B>> {
        let (_, finished) = self.finished(capture.owner, capture.entry)?;
        Ok(DynamicActivation {
            values: finished.saved.tensor.clone(),
            shape: finished.saved.shape.clone(),
        })
    }

    /// Actions of the latest generation whose selected tokens or keys were not all processed.
    ///
    /// A generation can stop before it reaches a token that an experiment
    /// selected. Its other results stay valid; this lists the actions that saw
    /// only part of their selection, or none of it. Reading such a capture is an
    /// error. The last generated token is never fed back to the model, so its
    /// column is never processed.
    pub fn unreached(&self) -> &[Unreached] {
        &self.unreached
    }

    /// Looks up a finished capture by owner and entry, rejecting foreign or unrun handles.
    fn finished(&self, owner: u64, entry: usize) -> Result<(&PointInfo, &Finished<B>)> {
        if owner != self.owner {
            return Err(Error::configuration(
                "hooks.capture",
                "capture belongs to another Hooks collection",
            ));
        }
        let entry = self
            .entries
            .get(entry)
            .ok_or_else(|| Error::configuration("hooks.capture", "unknown capture"))?;
        match &entry.action {
            Action::Capture {
                state: CaptureState::Finished(finished),
                ..
            } => Ok((&entry.point, finished)),
            Action::Capture {
                state: CaptureState::Unavailable(reason),
                ..
            } => Err(Error::configuration(&entry.point.name, reason)),
            _ => Err(Error::configuration(
                &entry.point.name,
                "capture is unavailable; complete a successful forward pass first",
            )),
        }
    }
}

impl<B: AutodiffBackend> Hooks<'_, B> {
    /// Read the gradient of a loss with respect to a captured activation.
    ///
    /// The capture must come from [`Self::capture_with_grad`], and `gradients`
    /// from a loss of the same run. The result has the capture's shape and holds
    /// `∂L/∂a`, where `a` is the activation at the capture's place in the order
    /// of actions: every later use counts, the model's as well as your own.
    ///
    /// ```
    /// # #[cfg(feature = "autodiff")] {
    /// use burn::{backend::{Autodiff, Flex}, tensor::Tensor};
    /// use transformers::intervention::{Hooks, Layer};
    ///
    /// type B = Autodiff<Flex>;
    /// let point = Layer::decoder(0).residual_post();
    /// let mut hooks = Hooks::<B>::new();
    /// let saved = hooks.capture_with_grad(&point);
    /// let hidden = Tensor::<B, 3>::from_floats([[[1.0, -2.0]]], &Default::default());
    /// let output = hooks.run(vec![point.info()], |hooks| hooks.apply(point, hidden))?;
    /// let gradients = output.powi_scalar(2).sum().backward();
    /// let gradient = hooks.gradient(&saved, &gradients)?;
    /// assert_eq!(gradient.into_data().to_vec::<f32>().unwrap(), [2.0, -4.0]);
    /// # }
    /// # Ok::<(), transformers::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a capture without gradients, a
    /// handle of another collection, or an unavailable capture. A loss that does
    /// not depend on the activation has a zero gradient there. But if it depends
    /// on no activation captured with gradients in this run, `gradients` most
    /// likely belong to another computation, which is an error, too.
    pub fn gradient<const D: usize>(
        &self,
        capture: &Capture<D>,
        gradients: &B::Gradients,
    ) -> Result<Tensor<B::InnerBackend, D>> {
        let (point, finished) = self.finished(capture.owner, capture.entry)?;
        if let Action::Capture { detach: true, .. } = &self.entries[capture.entry].action {
            return Err(Error::configuration(
                &point.name,
                "no gradient was recorded; register the point with capture_with_grad",
            ));
        }
        let is_reached = |entry: &Entry<'_, B>| match &entry.action {
            Action::Capture {
                state: CaptureState::Finished(finished),
                ..
            } => finished.any_probe(|probe| probe.grad(gradients).is_some()),
            _ => false,
        };
        if finished.has_parts() && !self.entries.iter().any(is_reached) {
            return Err(Error::configuration(
                &point.name,
                "these gradients reach no activation that this run captured with gradients: either they belong to another computation, or the loss depends on none of these activations and every gradient is zero",
            ));
        }
        finished
            .gradient(&point.name, |probe| probe.grad(gradients))?
            .and_then(|gradient| gradient.to_tensor())
            .ok_or_else(|| Error::configuration(&point.name, "capture rank mismatch"))
    }
}

// Scopes: one stateless pass, one cached pass, or all passes of a sequence.
impl<B: Backend> Hooks<'_, B> {
    /// Execute a model's stateless scope, validating requested points before computation.
    /// Missing points, impossible axes, nested scopes, and unvisited points are errors.
    /// A failed run discards partial captures. Actions may be reused for another run.
    /// Register actions before starting the scope; adding actions during execution
    /// is rejected. Side effects in user callbacks are not rolled back on failure.
    pub fn run<T>(
        &mut self,
        points: Vec<PointInfo>,
        forward: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.run_with_validity(points, Vec::new(), forward)
    }

    /// Execute a stateless scope with point-specific activation validity.
    ///
    /// Validity is an execution invariant, independent of captures and edits.
    /// Invalid elements are zero before actions and after each edit, even when
    /// the point has no registered actions. Masks must name catalog points and
    /// are discarded after success or failure; an ordinary [`Self::run`] starts
    /// with no validity masks. Nested scopes remain unsupported.
    pub fn run_with_validity<T>(
        &mut self,
        points: Vec<PointInfo>,
        validity: Vec<PointValidity<B>>,
        forward: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.open(&points, validity, None)?;
        self.execute(None, forward).and_then(|output| {
            self.close()?;
            Ok(output)
        })
    }

    /// Execute one cached pass, addressing tokens by input column and keys by cache position.
    ///
    /// Models call this from their cached forward pass. Outside another scope it
    /// is a scope of its own, like [`Self::run`]; inside [`Self::run_passes`] it
    /// is the next pass of the sequence. `points` lists the pass's catalog, which
    /// registered actions are checked against, and `layout` describes how the pass
    /// stores tokens, which added layers need to know as well. Without an action
    /// `points` is not evaluated, and without actions and
    /// [added layers](crate::extension) neither is `layout`, so that a plain pass
    /// pays nothing.
    ///
    /// This attention of a custom model gives every token the mean of its row so
    /// far. Its cache keeps one slot per column, padding included:
    ///
    /// ```
    /// use burn::{backend::Flex, tensor::{Bool, Int, Tensor, TensorData}};
    /// use transformers::{
    ///     Result,
    ///     intervention::{Hooks, KeyAxis, Layer, PassLayout, SequencePlan},
    ///     operations::insert_axis,
    /// };
    ///
    /// type B = Flex;
    ///
    /// struct Cache {
    ///     /// One `[batch, 1, columns, channels]` tensor per call.
    ///     values: Vec<Tensor<B, 4>>,
    ///     /// One `[batch, columns]` tensor per call: cache positions, or -1 for padding.
    ///     positions: Vec<Tensor<B, 2, Int>>,
    ///     /// Tokens of every row, without padding.
    ///     lengths: Vec<usize>,
    /// }
    ///
    /// fn attend(
    ///     hidden: Tensor<B, 3>,
    ///     valid: &[bool],
    ///     cache: &mut Cache,
    ///     hooks: &mut Hooks<'_, B>,
    /// ) -> Result<Tensor<B, 3>> {
    ///     let [batch, columns, channels] = hidden.dims();
    ///     let device = hidden.device();
    ///     let points = Layer::decoder(0).self_attention();
    ///
    ///     // The cache position of every new token.
    ///     let mut lengths = cache.lengths.clone();
    ///     let positions = valid.iter().enumerate().map(|(index, &valid)| {
    ///         let length = &mut lengths[index / columns];
    ///         *length += usize::from(valid);
    ///         if valid { *length as i64 - 1 } else { -1 }
    ///     });
    ///     let positions = TensorData::new(positions.collect::<Vec<_>>(), [batch, columns]);
    ///     let new = Tensor::<B, 2, Int>::from_data(positions, &device);
    ///     let stored = Tensor::cat([&cache.positions[..], &[new.clone()]].concat(), 1);
    ///
    ///     let (output, value) = hooks.run_pass(
    ///         || vec![points.value().info(), points.pattern().info()],
    ///         || PassLayout::masked(valid, &cache.lengths, &device),
    ///         |hooks| {
    ///             // Emit the values before anything stores or reads them.
    ///             let value = hidden.reshape([batch, 1, columns, channels]);
    ///             let value = hooks.apply(points.value(), value)?;
    ///             let values = Tensor::cat([&cache.values[..], &[value.clone()]].concat(), 2);
    ///             let holds_token = stored.clone().greater_equal_elem(0);
    ///             let keys = || Ok(KeyAxis::stored(stored.clone(), Some(holds_token.clone())));
    ///             let output = hooks.with_keys(keys, |hooks| {
    ///                 // A query reads the keys up to its own position.
    ///                 let keys: Tensor<B, 3, Int> = insert_axis(stored.clone(), 1);
    ///                 let queries = insert_axis(new.clone(), 2);
    ///                 let real: Tensor<B, 3, Bool> = insert_axis(holds_token.clone(), 1);
    ///                 let allowed = (keys.float() - queries.float()).lower_equal_elem(0.0);
    ///                 let allowed = allowed.bool_and(real).float();
    ///                 let count = allowed.clone().sum_dim(2).clamp_min(1.0);
    ///                 let pattern = insert_axis(allowed / count, 1);
    ///                 let pattern = hooks.apply(points.pattern(), pattern)?;
    ///                 Ok(pattern.matmul(values).reshape([batch, columns, channels]))
    ///             })?;
    ///             Ok((output, value))
    ///         },
    ///     )?;
    ///
    ///     // Nothing has failed, so the new tokens may enter the cache.
    ///     cache.values.push(value);
    ///     cache.positions.push(new);
    ///     cache.lengths = lengths;
    ///     Ok(output)
    /// }
    ///
    /// // Row 0 reads `[pad, 4, 2]` and row 1 reads `[1, 3, 8]`: a prompt, then one token.
    /// let prompt = Tensor::<B, 3>::from_floats([[[0.0], [4.0]], [[1.0], [3.0]]], &Default::default());
    /// let token = Tensor::<B, 3>::from_floats([[[2.0]], [[8.0]]], &Default::default());
    /// let mut cache = Cache { values: Vec::new(), positions: Vec::new(), lengths: vec![0; 2] };
    ///
    /// let points = Layer::decoder(0).self_attention();
    /// let mut hooks = Hooks::<B>::new();
    /// // The token in column 1 counts double, also for the token that is read later.
    /// hooks.edit(points.value().tokens(1..2), |value| value * 2.0);
    /// let links = hooks.capture(points.pattern().query_token(2));
    /// let catalog = vec![points.value().info(), points.pattern().info()];
    /// let output = hooks.run_passes(catalog, SequencePlan::new(3), |hooks| {
    ///     attend(prompt, &[false, true, true, true], &mut cache, hooks)?;
    ///     attend(token, &[true, true], &mut cache, hooks)
    /// })?;
    /// // (2·4 + 2) / 2 and (1 + 2·3 + 8) / 3
    /// assert_eq!(output.into_data().to_vec::<f32>().unwrap(), [5.0, 5.0]);
    /// // Keys have the columns of the text, although row 0 stores its token `4` at position 0.
    /// let links = hooks.get(&links)?.into_data().to_vec::<f32>().unwrap();
    /// assert_eq!(links[..3], [0.0, 0.5, 0.5]);
    /// # Ok::<(), transformers::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of `layout` and `forward`, those of [`Self::run`] when
    /// the pass is its own scope, and [`Error::Configuration`] inside a stateless
    /// scope, inside another pass, after a failed pass of the same sequence, or
    /// for a pass that exceeds the planned columns.
    pub fn run_pass<T>(
        &mut self,
        points: impl FnOnce() -> Vec<PointInfo>,
        layout: impl FnOnce() -> Result<PassLayout<B>>,
        forward: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if self.entries.is_empty() && self.layers.is_empty() {
            return forward(self);
        }
        if self.scope.is_some() {
            return self.next_pass(layout, forward);
        }
        // The catalog only serves to check registered actions.
        let points = if self.entries.is_empty() {
            Vec::new()
        } else {
            points()
        };
        self.open(&points, Vec::new(), None)?;
        let layout = match layout() {
            Ok(layout) => layout,
            Err(error) => {
                self.abandon();
                return Err(error);
            }
        };
        self.execute(Some(layout), forward).and_then(|output| {
            self.close()?;
            Ok(output)
        })
    }

    /// Execute one pass of the sequence that the open scope processes.
    fn next_pass<T>(
        &mut self,
        layout: impl FnOnce() -> Result<PassLayout<B>>,
        forward: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let sequence = self.between_passes()?;
        let layout = layout()?;
        let columns = layout.columns();
        sequence.begin(&layout)?;
        let output = self.execute(Some(layout), forward)?;
        self.between_passes()?.advance(columns)?;
        Ok(output)
    }

    /// Execute every pass of one sequence, such as a prompt and its generated tokens.
    ///
    /// Inside `body`, each cached model call with these hooks is one pass that
    /// continues where the previous one ended. Actions address the whole
    /// sequence: token `i` is column `i`, counting the prompt's columns
    /// (padding included) and then one column per generated token. Each pass
    /// applies the part of every selection it holds, and afterwards a capture
    /// holds what one stateless pass over the complete text would have captured.
    /// Only a point [without a token axis](super::Layer::point) keeps the value of the
    /// latest pass.
    ///
    /// Attention keys are addressed by column too. The pattern is zero wherever a
    /// query may not attend: at later keys, at padding, and at keys that a sliding
    /// window has evicted. The *scores* there have no defined value. A pass
    /// computes them for all of its keys before its mask hides some, and reads
    /// zero for keys that it does not hold, such as those of later passes.
    ///
    /// Every pass must use these hooks, and rows must keep their place: a pass
    /// after a model call without hooks is refused, and so is one after a
    /// truncated cache. Do not reorder the rows of the cache inside `body`. A
    /// cache that already holds tokens is declared with [`SequencePlan::after`].
    ///
    /// Generation functions such as
    /// [`generate_causal_with_hooks`](crate::generation::generate_causal_with_hooks)
    /// open this scope themselves; use it directly for your own decoding loop:
    ///
    /// ```
    /// use burn::tensor::{Int, Tensor, backend::Backend};
    /// use transformers::{
    ///     CausalLmInput, DecodeInput, ForwardOptions, architecture::HookedCausalLanguageModel,
    ///     cache::CacheConfig, intervention::{Hooks, SequencePlan},
    /// };
    ///
    /// /// Reads `prompt` and then `continuation`, one token at a time, with hooks throughout.
    /// fn follow<B: Backend, M: HookedCausalLanguageModel<B>>(
    ///     model: &M,
    ///     prompt: Tensor<B, 2, Int>,
    ///     continuation: Vec<Tensor<B, 2, Int>>,
    ///     hooks: &mut Hooks<'_, B>,
    /// ) -> transformers::Result<()> {
    ///     let [batch, tokens] = prompt.dims();
    ///     let columns = tokens + continuation.len();
    ///     let options = ForwardOptions::default();
    ///     let cache = CacheConfig::new(batch, columns)?;
    ///     let mut state = model.new_decode_state_for(cache, &prompt.device())?;
    ///     hooks.run_passes(model.cached_activation_points()?, SequencePlan::new(columns), |hooks| {
    ///         model.prefill_with_hooks(CausalLmInput::new(prompt), &mut state, &options, hooks)?;
    ///         for token in continuation {
    ///             model.decode_with_hooks(DecodeInput::new(token), &mut state, &options, hooks)?;
    ///         }
    ///         Ok(())
    ///     })
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Reports unknown points, malformed selections, and selections beyond the
    /// planned columns before `body` runs. Returns the error of `body` or of a
    /// failed pass, and an error for a pass that did not emit a requested point.
    /// A selection the sequence did not reach is not an error; see
    /// [`Self::unreached`].
    pub fn run_passes<T>(
        &mut self,
        points: Vec<PointInfo>,
        plan: SequencePlan,
        body: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.open(&points, Vec::new(), Some(&plan))?;
        match body(self) {
            Ok(output) => {
                self.close()?;
                Ok(output)
            }
            Err(error) => {
                self.abandon();
                Err(error)
            }
        }
    }

    /// Counts columns of a sequence in which no row holds a token, instead of running a pass.
    ///
    /// Captures read zero there, and added layers do not run. Call it inside
    /// [`Self::run_passes`], between passes. Outside, only a pass without registered
    /// actions may be skipped, and nothing is counted then.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] outside [`Self::run_passes`] when actions are
    /// registered, which would have nothing to act on, and inside during a pass, after a
    /// failed one, or for columns beyond the plan.
    pub fn skip_columns(&mut self, columns: usize) -> Result<()> {
        self.mark_layers_served();
        if self.entries.is_empty() && (self.layers.is_empty() || self.scope.is_none()) {
            return Ok(());
        }
        self.between_passes()?.advance(columns)
    }

    /// Declares the keys that attention reads while `attend` runs in a cached pass.
    ///
    /// Models wrap every attention call of a cached pass in it. `keys` is
    /// evaluated only when an action is registered.
    ///
    /// # Errors
    ///
    /// Returns the errors of `keys` and `attend`.
    pub fn with_keys<T>(
        &mut self,
        keys: impl FnOnce() -> Result<KeyAxis<B>>,
        attend: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if self.entries.is_empty() || self.scope.is_none() {
            return attend(self);
        }
        let keys = keys()?;
        let outer = self
            .scope
            .as_mut()
            .and_then(|scope| scope.keys.replace(keys));
        let result = attend(self);
        if let Some(scope) = &mut self.scope {
            scope.keys = outer;
        }
        result
    }

    /// Releases the results of an earlier scope, unless a scope is open.
    ///
    /// Entry points that validate their input before they open a scope call this
    /// first, so that a failed call never leaves the captures of an earlier one.
    pub(crate) fn discard_results(&mut self) {
        if self.scope.is_none() {
            self.release();
        }
    }

    /// Validates every registration and opens a scope; earlier results are released.
    fn open(
        &mut self,
        points: &[PointInfo],
        validity: Vec<PointValidity<B>>,
        plan: Option<&SequencePlan>,
    ) -> Result<()> {
        if self.scope.is_some() {
            return Err(Error::configuration(
                "hooks.scope",
                "nested hook scopes are unsupported",
            ));
        }
        self.release();
        let sequence = plan.map(Sequence::open).transpose()?;
        for (index, mask) in validity.iter().enumerate() {
            if !points.contains(&mask.point) {
                return Err(Error::configuration(
                    &mask.point.name,
                    "activation validity point is unavailable on this execution path",
                ));
            }
            if validity[..index]
                .iter()
                .any(|previous| previous.point == mask.point)
            {
                return Err(Error::configuration(
                    &mask.point.name,
                    "each activation point may have only one validity mask",
                ));
            }
        }
        let mut listed = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            self.check_not_replaced(&entry.point)?;
            let point = points.iter().find(|point| **point == entry.point);
            let point = point
                .cloned()
                .or_else(|| self.listed_by_layer(&entry.point));
            listed.push(point.ok_or_else(|| {
                Error::configuration(
                    &entry.point.name,
                    "activation point is unavailable on this execution path; inspect activation_points()",
                )
            })?);
        }
        for (entry, listed) in self.entries.iter_mut().zip(listed) {
            // The same address, with the sizes that this model states.
            entry.point = listed;
            if entry.point.axes.is_empty() {
                return Err(Error::configuration(
                    &entry.point.name,
                    "activation rank must be positive",
                ));
            }
            entry.validate_selection()?;
            entry.enter(sequence.as_ref())?;
        }
        self.validity = validity;
        self.scope = Some(Scope {
            progress: open_progress(self.entries.len(), sequence.is_some()),
            sequence,
            layout: None,
            keys: None,
        });
        Ok(())
    }

    /// Runs one model pass of the open scope; a failure releases partial captures.
    ///
    /// The pass must emit every point of which it computes selected elements.
    /// Points outside the sequence, such as the encoder's, may belong to another
    /// pass; [`Self::finish`] looks for them at the end.
    fn execute<T>(
        &mut self,
        layout: Option<PassLayout<B>>,
        forward: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let mut single = true;
        if let Some(scope) = &mut self.scope {
            single = scope.sequence.is_none();
            if let Some(refusal) = scope.progress.begin() {
                return Err(refused(refusal));
            }
            scope.layout = layout;
            for (action, entry) in self.entries.iter().enumerate() {
                if scope.holds(entry) && (single || entry.token.is_some()) {
                    scope.progress.expect(action);
                }
            }
        }
        let result = forward(self).and_then(|output| {
            self.check_registration_count()?;
            let progress = self.scope.as_ref().map(|scope| &scope.progress);
            if let Some(missed) = progress.and_then(Progress::missed) {
                return Err(unvisited(&self.entries[missed].point));
            }
            self.check_layers_ran()?;
            Ok(output)
        });
        self.mark_layers_served();
        let mut counts = false;
        if let Some(scope) = &mut self.scope {
            counts = scope.progress.end(result.is_ok());
            scope.layout = None;
            scope.keys = None;
        }
        if single && !counts {
            self.abandon();
        }
        result
    }

    /// Ends the open scope after its last pass and finishes every capture.
    fn close(&mut self) -> Result<()> {
        let finished = self.finish();
        if finished.is_err() {
            self.abandon();
        } else {
            self.scope = None;
            self.validity.clear();
        }
        finished
    }

    /// Turns recorded parts into captures and lists the actions a sequence did not reach.
    fn finish(&mut self) -> Result<()> {
        self.check_registration_count()?;
        let Some(scope) = &self.scope else {
            return Ok(());
        };
        if !scope.progress.is_complete() {
            return Err(Error::configuration(
                "hooks.scope",
                "a pass of this sequence failed; its results are incomplete",
            ));
        }
        let total = scope.sequence.as_ref().map(Sequence::offset);
        for (action, entry) in self.entries.iter_mut().enumerate() {
            let missed = total.and_then(|total| Some((total, entry.unreached(total)?)));
            if let Some((total, (axis, range))) = missed {
                self.unreached.push(Unreached {
                    point: entry.point.clone(),
                    axis,
                    start: range.start,
                    end: (range.end != OPEN_END).then_some(range.end),
                });
                if let Action::Capture { state, .. } = &mut entry.action {
                    *state = CaptureState::Unavailable(format!(
                        "capture is unavailable; the sequence ended after {total} processed columns, before the end of its {axis:?} selection {}",
                        range_text(&range)
                    ));
                }
                continue;
            }
            // Every pass has checked the tokens of the sequence. A point of the
            // source needs only one pass that emits it.
            if entry.token.is_none() && scope.progress.was_left_out(action) {
                return Err(unvisited(&entry.point));
            }
            let plan = total.map_or_else(JoinPlan::default, |total| entry.join_plan(total));
            if let Action::Capture { detach, state } = &mut entry.action {
                let recording = state.take_recording();
                *state = match recording.finish(&entry.point.name, plan, !*detach)? {
                    Some(finished) => CaptureState::Finished(finished),
                    None => CaptureState::Unavailable(
                        "capture is unavailable; no pass emitted or skipped its point, so its shape is unknown"
                            .into(),
                    ),
                };
            }
        }
        Ok(())
    }

    /// Discards the open scope and everything it recorded.
    fn abandon(&mut self) {
        self.scope = None;
        self.validity.clear();
        self.release();
    }

    /// Releases captured tensors and resets the accounting before a run or after failure.
    fn release(&mut self) {
        self.unreached.clear();
        for entry in &mut self.entries {
            entry.release();
        }
    }

    /// Rejects registrations added during execution because the validated scope must remain fixed.
    fn check_registration_count(&self) -> Result<()> {
        if self
            .scope
            .as_ref()
            .is_some_and(|scope| self.entries.len() != scope.progress.actions())
        {
            Err(Error::configuration(
                "hooks.scope",
                "register captures and edits before starting the forward pass",
            ))
        } else {
            Ok(())
        }
    }

    /// Returns the open sequence, whose previous pass must have ended without failure.
    fn between_passes(&mut self) -> Result<&mut Sequence<B>> {
        let Some(scope) = &mut self.scope else {
            return Err(Error::configuration(
                "hooks.scope",
                "without a token there is no activation to act on; only a sequence processed inside Hooks::run_passes may contain such a pass",
            ));
        };
        match (&mut scope.sequence, scope.progress.refusal()) {
            (Some(sequence), None) => Ok(sequence),
            (_, refusal) => Err(refused(refusal.unwrap_or(Refusal::Nested))),
        }
    }
}

/// Reports why the open scope cannot begin another pass.
fn refused(refusal: Refusal) -> Error {
    let reason = match refusal {
        Refusal::Nested => "nested hook scopes are unsupported",
        Refusal::Failed => "an earlier pass of this sequence failed; start a new sequence",
    };
    Error::configuration("hooks.scope", reason)
}

/// Returns the scope whose pass is running, the only place that may emit activations.
fn executing<B: Backend>(scope: Option<&Scope<B>>) -> Result<&Scope<B>> {
    scope
        .filter(|scope| scope.progress.is_running())
        .ok_or_else(|| Error::configuration("hooks.scope", "emit activations inside Hooks::run"))
}

/// Reports a point that a pass should have emitted.
fn unvisited(point: &PointInfo) -> Error {
    Error::configuration(
        &point.name,
        "requested activation was not visited during this forward pass",
    )
}

// Emission: what model code calls at every computation point.
impl<B: Backend> Hooks<'_, B> {
    /// Emit a typed point from a model implementation. Public model wrappers call
    /// this inside [`Hooks::run`]. Unrequested tensors pass through unchanged.
    pub fn apply<const D: usize>(
        &mut self,
        point: Point<D>,
        tensor: Tensor<B, D>,
    ) -> Result<Tensor<B, D>> {
        self.apply_constrained(point, tensor, Ok)
    }

    /// Emit a point while restoring a model invariant after each edit, before
    /// subsequent actions see the value. For example, attention implementations
    /// reapply excluded links after a pattern edit. The constraint receives the
    /// full tensor after any selected slice has been assigned back; it must
    /// preserve shape, dtype, and device. The incoming tensor must already obey
    /// the invariant. Detached captures alone do not invoke the constraint; those of
    /// [`Self::capture_with_grad`] do, and so does every added layer behind the point.
    ///
    /// In a cached pass the constraint sees the tensor as execution stores it.
    pub fn apply_constrained<const D: usize>(
        &mut self,
        point: Point<D>,
        tensor: Tensor<B, D>,
        constraint: impl FnMut(Tensor<B, D>) -> Result<Tensor<B, D>>,
    ) -> Result<Tensor<B, D>> {
        self.emit(point, tensor, None, constraint)
    }

    /// Applies validity, every matching action, the added layers, and then the settled actions to one activation.
    ///
    /// `read_only` is the reason why the point takes no edits, if it does not.
    pub(super) fn emit<const D: usize>(
        &mut self,
        point: Point<D>,
        tensor: Tensor<B, D>,
        read_only: Option<&'static str>,
        mut constraint: impl FnMut(Tensor<B, D>) -> Result<Tensor<B, D>>,
    ) -> Result<Tensor<B, D>> {
        if !self.has_work() {
            return Ok(tensor);
        }
        self.check_registration_count()?;
        executing(self.scope.as_ref())?;
        let point = point.info;
        if let Some(reason) = read_only
            && self.is_followed_by_layer(&point)
        {
            return Err(Error::intervention(&point.name, reason));
        }
        let stored = match self.validity.iter().find(|mask| mask.point == point) {
            Some(validity) => validity.apply(tensor)?,
            None => tensor,
        };
        let stored = self.act(&point, stored, false, read_only, &mut constraint)?;
        let stored = self.run_layers_after(&point, stored, &mut constraint)?;
        self.act(&point, stored, true, read_only, &mut constraint)
    }

    /// Runs the matching actions that are settled, or those that are not, in registration order.
    ///
    /// Conversions to addresses are computed at most once between two edits.
    fn act<const D: usize>(
        &mut self,
        point: &PointInfo,
        stored: Tensor<B, D>,
        settled: bool,
        read_only: Option<&'static str>,
        constraint: &mut impl FnMut(Tensor<B, D>) -> Result<Tensor<B, D>>,
    ) -> Result<Tensor<B, D>> {
        let takes_part = |entry: &Entry<'_, B>| entry.settled == settled && entry.point == *point;
        if !self.entries.iter().any(takes_part) {
            return Ok(stored);
        }
        let scope = executing(self.scope.as_ref())?;
        let frame = scope.frame(point, stored.dims(), &stored.device())?;
        let mut emission = Emission {
            frame: &frame,
            validity: self.validity.iter().find(|mask| mask.point == *point),
            stored,
            addressed: None,
            read_only,
        };
        for entry in &mut self.entries {
            if takes_part(entry) {
                emission.apply(entry, constraint)?;
            }
        }
        let stored = emission.stored;
        if let Some(scope) = &mut self.scope {
            for (action, entry) in self.entries.iter().enumerate() {
                if takes_part(entry) {
                    scope.progress.visit(action);
                }
            }
        }
        Ok(stored)
    }

    /// Tell the shape of a point that this pass leaves out.
    ///
    /// A kernel that computes a costly activation only where [`Self::needs_point`]
    /// asks for it calls this in every other pass. `shape` and `dtype` are those
    /// that the activation would have had. A capture reads zero in columns that no
    /// pass computes, such as the padding behind the last token, and learns from
    /// this what else its tensor looks like. And a selection that `shape` cannot
    /// hold, such as a head that does not exist, is reported in the first pass
    /// instead of when its tokens come. The models' own attention does it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] outside a pass and [`Error::Intervention`]
    /// for a selection outside `shape`.
    pub fn skip_point<const D: usize>(
        &mut self,
        point: Point<D>,
        shape: [usize; D],
        dtype: DType,
        device: &B::Device,
    ) -> Result<()> {
        let is_news = |entry: &Entry<'_, B>| !entry.described && entry.point == point.info;
        if !self.entries.iter().any(is_news) {
            return Ok(());
        }
        let frame = executing(self.scope.as_ref())?.plain_frame();
        let place = Placement {
            dtype,
            device: device.clone(),
        };
        for entry in &mut self.entries {
            if is_news(entry) {
                frame.skip(entry, shape, &place)?;
            }
        }
        Ok(())
    }

    /// Emits an activation that the model derives from others and does not read itself.
    ///
    /// Captures and observers see `tensor`. Edits, replacements, and added layers
    /// fail with [`Error::Intervention`] and `reason`, because the computation would
    /// not notice them; `reason` should name the point to edit instead. A loss may
    /// use a capture with a gradient, whose graph leads to what the value was
    /// derived from. Unless [`Self::needs_point`] holds, nobody reads the value and only
    /// its shape counts; for one that costs something, call [`Self::skip_point`] then. A
    /// list of points marks such a point with [`PointInfo::is_read_only`] if it is a
    /// built-in one.
    ///
    /// ```
    /// use burn::{backend::Flex, tensor::Tensor};
    /// use transformers::intervention::{Axis, Hooks, Point};
    ///
    /// let norm = Point::custom("probe.norm", [Axis::Batch, Axis::Token]);
    /// let hidden = Tensor::<Flex, 3>::from_floats([[[3.0, 4.0]]], &Default::default());
    /// let mut hooks = Hooks::<Flex>::new();
    /// let captured = hooks.capture(&norm);
    /// hooks.run(vec![norm.info()], |hooks| {
    ///     let length = hidden.powi_scalar(2).sum_dim(2).sqrt().squeeze_dim::<2>(2);
    ///     hooks.apply_read_only(norm, length, "the norm is only a measurement")
    /// })?;
    /// assert_eq!(hooks.get(&captured)?.into_scalar(), 5.0);
    /// # Ok::<(), transformers::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::apply`], and [`Error::Intervention`] when
    /// something would change the value.
    pub fn apply_read_only<const D: usize>(
        &mut self,
        point: Point<D>,
        tensor: Tensor<B, D>,
        reason: &'static str,
    ) -> Result<()> {
        if !self.needs_point(point.info()) {
            return self.skip_point(point, tensor.dims(), tensor.dtype(), &tensor.device());
        }
        self.emit(point, tensor, Some(reason), Ok).map(drop)
    }

    /// Emits the derived sink-probability point of an attention pattern that has just been emitted.
    ///
    /// `pattern` is the effective `[batch, head, query, key]` attention
    /// pattern after any edits (the value [`Hooks::apply_constrained`]
    /// returned for [`AttentionPoints::pattern`]), and `points` addresses the
    /// same attention operation. When the sink point is requested, this
    /// computes `p_sink = 1 - sum_k pattern` in F32 (the subtraction cancels
    /// almost all of the sum, which half precision would lose) and emits it as
    /// `[batch, head, query]`; otherwise it only tells this shape. Captures and
    /// observers see the value; edits fail with [`Error::Intervention`],
    /// because the sink mass is derived and changing it would not change the
    /// attention output. Call it only for attention with learned sinks, inside
    /// the same hook scope as the pattern.
    ///
    /// ```
    /// use burn::{backend::Flex, tensor::Tensor};
    /// use transformers::intervention::{Hooks, Layer};
    ///
    /// let points = Layer::decoder(0).self_attention();
    /// let mut hooks = Hooks::<Flex>::new();
    /// let sink = hooks.capture(points.sink_probability());
    /// let pattern = Tensor::<Flex, 4>::from_floats([[[[0.5, 0.25], [0.0, 0.0]]]], &Default::default());
    /// hooks.run(vec![points.pattern().info(), points.sink_probability().info()], |hooks| {
    ///     let pattern = hooks.apply(points.pattern(), pattern)?;
    ///     hooks.apply_sink_probability(points, &pattern)
    /// })?;
    /// assert_eq!(hooks.get(&sink)?.into_data().to_vec::<f32>().unwrap(), [0.25, 1.0]);
    /// # Ok::<(), transformers::Error>(())
    /// ```
    pub fn apply_sink_probability(
        &mut self,
        points: AttentionPoints,
        pattern: &Tensor<B, 4>,
    ) -> Result<()> {
        let point = points.sink_probability();
        let [batch, heads, queries, _] = pattern.dims();
        if !self.needs_point(point.info()) {
            let shape = [batch, heads, queries];
            return self.skip_point(point, shape, DType::F32, &pattern.device());
        }
        let mass = pattern
            .clone()
            .cast(DType::F32)
            .sum_dim(3)
            .reshape([batch, heads, queries]);
        self.apply_read_only(
            point,
            mass.neg().add_scalar(1.0),
            "the sink probability is derived from the attention pattern and read-only; edit the pattern or the sink logits instead",
        )
    }
}

impl<B: Backend> Scope<B> {
    /// Whether the executing pass computes elements that the entry selects.
    ///
    /// A single pass serves every action. A pass of a sequence serves those whose
    /// tokens it holds, and those of points without such tokens; see [`is_due`].
    fn holds(&self, entry: &Entry<'_, B>) -> bool {
        let (Some(sequence), Some(layout)) = (&self.sequence, &self.layout) else {
            return true;
        };
        let tokens = entry.token.map(|_| &entry.columns);
        let keys = entry.key.map(|_| &entry.keys);
        is_due(tokens, keys, sequence.offset(), layout.columns())
    }

    /// Describes the executing pass for an activation that it stores by address.
    fn plain_frame(&self) -> Frame<'_, B> {
        Frame {
            sequence: self.sequence.is_some(),
            offset: self.sequence.as_ref().map_or(0, Sequence::offset),
            pass: self.progress.finished(),
            columns: self.layout.as_ref().map_or(0, PassLayout::columns),
            tokens: None,
            keys: None,
        }
    }

    /// Relates an activation of the executing pass to the addresses that actions use.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Intervention`] when a cached pass emits an attention
    /// matrix without declaring its keys or an activation of another number of
    /// tokens, or when an axis needs a conversion but the point has no batch
    /// axis, and the errors of [`KeyAxis::check`] and [`KeyAxis::view`].
    fn frame<const D: usize>(
        &self,
        point: &PointInfo,
        shape: [usize; D],
        device: &B::Device,
    ) -> Result<Frame<'_, B>> {
        let mut frame = self.plain_frame();
        let Some(layout) = &self.layout else {
            return Ok(frame);
        };
        let axis = |wanted: &dyn Fn(&Axis) -> bool| {
            let dimension = point.axes.iter().position(wanted)?;
            Some((dimension, shape.get(dimension).copied().unwrap_or(0)))
        };
        let batch = || {
            axis(&|axis| *axis == Axis::Batch)
                .map(|(batch, _)| batch)
                .ok_or_else(|| {
                    Error::intervention(
                        &point.name,
                        "a pass with padded rows needs a batch axis to address this point",
                    )
                })
        };
        if let Some((dimension, tokens)) = axis(&Axis::follows_tokens)
            && point.source != SourceAxes::All
        {
            if let Some(view) = layout.tokens() {
                frame.tokens = Some(AxisConversion {
                    view: Cow::Borrowed(view),
                    batch: batch()?,
                    dimension,
                });
            } else if tokens != layout.columns() {
                return Err(Error::intervention(
                    &point.name,
                    format!(
                        "a pass of {} columns emitted {tokens} tokens of this activation",
                        layout.columns()
                    ),
                ));
            }
        }
        if let Some((dimension, slots)) = axis(&|axis| *axis == Axis::Key)
            && point.source == SourceAxes::None
        {
            let Some(keys) = &self.keys else {
                return Err(Error::intervention(
                    &point.name,
                    "the model did not declare which cached keys this attention reads; it must run inside Hooks::with_keys",
                ));
            };
            keys.check(slots, layout)?;
            let (extent, columns) = match &self.sequence {
                Some(sequence) => (
                    frame.offset + layout.columns(),
                    sequence.key_columns(device),
                ),
                None => (layout.context(), None),
            };
            if let Some(view) = keys.view([layout.rows(), slots], extent, columns, device)? {
                frame.keys = Some(AxisConversion {
                    view: Cow::Owned(view),
                    batch: batch()?,
                    dimension,
                });
            }
        }
        Ok(frame)
    }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;

#[cfg(all(test, feature = "autodiff"))]
#[path = "gradient_tests.rs"]
mod gradient_tests;
