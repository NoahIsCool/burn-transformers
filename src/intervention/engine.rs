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
//!
//! Nothing happens for points that no action requests.

use std::{
    borrow::Cow,
    ops::Range,
    sync::atomic::{AtomicU64, Ordering},
};

use burn::tensor::{
    Tensor,
    backend::{AutodiffBackend, Backend},
};

use super::{
    AttentionPoints, Axis, KeyAxis, PassLayout, Point, PointInfo, PointValidity, Selection,
    SequencePlan, Site,
    capture::{Finished, Saved},
    emission::{AxisConversion, Emission, Frame},
    entry::{Action, CaptureState, Entry},
    window::{OPEN_END, window_part, within_limit},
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

/// Next hook-collection identity used to reject captures belonging to another owner.
static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

/// State of the execution that registered actions currently belong to.
struct Scope<B: Backend> {
    /// Registration count fixed by preflight to detect mid-run additions.
    registered: usize,
    /// The sequence that several passes process, or `None` for a single pass.
    sequence: Option<SequencePlan<B>>,
    /// Whether a model pass is executing.
    executing: bool,
    /// Zero-based number of the executing pass, or of the next one.
    pass: usize,
    /// Columns of the sequence processed or skipped before the executing pass.
    offset: usize,
    /// Token layout of the executing pass; `None` when tensors have the input's own layout.
    layout: Option<PassLayout<B>>,
    /// Keys read by the executing attention of a cached pass.
    keys: Option<KeyAxis<B>>,
    /// Whether a pass failed, after which the sequence cannot continue.
    failed: bool,
}

/// Scoped, ordered activation actions. Create one collection per experiment run policy.
/// No `Send` or `'static` bound is imposed on callbacks, so local modules can be borrowed.
pub struct Hooks<'a, B: Backend> {
    /// Collection identity attached to all capture handles issued here.
    owner: u64,
    /// Registered actions in the exact order that execution must apply them.
    entries: Vec<Entry<'a, B>>,
    /// Execution-scoped validity masks, applied even when no action is registered.
    validity: Vec<PointValidity<B>>,
    /// The active execution scope, if any.
    scope: Option<Scope<B>>,
    /// Actions of the latest sequence whose selected columns were not all processed.
    unreached: Vec<usize>,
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

    /// Whether the executing pass holds any of the entry's selected columns.
    fn is_active(&self, entry: &Entry<'_, B>) -> bool {
        self.scope.as_ref().is_none_or(|scope| scope.holds(entry))
    }

    /// Whether execution must visit a point for an action or scoped validity.
    ///
    /// Model and kernel dispatch should use this predicate when skipping an
    /// intermediate would also skip a declared validity invariant.
    pub fn needs_point(&self, point: PointInfo) -> bool {
        self.validity.iter().any(|mask| mask.point == point) || self.is_requested(point)
    }

    /// Whether this scope has registered actions or active validity invariants.
    /// Unlike [`Self::is_empty`], this includes execution-only validity masks.
    pub fn has_work(&self) -> bool {
        !self.entries.is_empty() || !self.validity.is_empty()
    }

    /// Capture the selected tensor on its device, detached from the gradient graph.
    ///
    /// A point emitted repeatedly in one pass retains the latest value;
    /// model-provided points occur once per pass. Over a generation
    /// ([`Self::run_passes`]) the capture grows to every selected token.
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
    /// On a backend without gradients this is [`Self::capture`].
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
        self.entries
            .push(Entry::new(selection.point.info, selection.slices, action));
    }

    /// Capture a complete point of any rank, detached, for catalog-driven tools.
    ///
    /// Read the result with [`Self::get_dynamic`]. For example, capturing every
    /// point a model lists reproduces a full activation cache:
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
    /// token, with that pass's part of the selection.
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
    /// an observer, so observing an attention pattern adds no quadratic work.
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
    /// can be replayed into another. A donor for an unbounded selection may end
    /// earlier than the sequence; reaching a token beyond it is an error.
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

    /// Actions of the latest generation whose selected tokens were not all processed.
    ///
    /// A generation can stop before it reaches a token that an experiment
    /// selected. Its other results stay valid; this lists the actions that saw
    /// only part of their selection, or none of it, with the selected columns.
    /// Reading such a capture is an error. The last generated token is never fed
    /// back to the model, so its column is never processed.
    pub fn unreached(&self) -> Vec<(PointInfo, Range<usize>)> {
        self.unreached
            .iter()
            .filter_map(|&index| self.entries.get(index))
            .map(|entry| (entry.point.clone(), entry.selected_columns()))
            .collect()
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
    /// handle of another collection, an unavailable capture, or when no gradient
    /// reached the activation because the loss does not depend on it.
    pub fn gradient<const D: usize>(
        &self,
        capture: &Capture<D>,
        gradients: &B::Gradients,
    ) -> Result<Tensor<B::InnerBackend, D>> {
        let (point, finished) = self.finished(capture.owner, capture.entry)?;
        if finished.probes.is_empty() {
            return Err(Error::configuration(
                &point.name,
                "no gradient was recorded; register the point with capture_with_grad",
            ));
        }
        let reached = core::cell::Cell::new(false);
        let plan = self.entries[capture.entry].join_plan();
        let joined = finished.join_probes(&point.name, &plan, |part| {
            let gradient = part.probe.as_ref().and_then(|probe| probe.grad(gradients));
            reached.set(reached.get() || gradient.is_some());
            Ok(gradient)
        })?;
        if !reached.get() {
            return Err(Error::configuration(
                &point.name,
                "no gradient reached the activation; these gradients belong to a loss that does not depend on it",
            ));
        }
        joined
            .and_then(|saved| saved.to_tensor())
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
    /// is the next pass of the sequence. `points` lists the pass's catalog and
    /// `layout` describes how it stores tokens; both are evaluated only when an
    /// action is registered, so passes without hooks pay nothing.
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
        if self.entries.is_empty() {
            return forward(self);
        }
        if self.scope.is_some() {
            return self.next_pass(layout, forward);
        }
        self.open(&points(), Vec::new(), None)?;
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
        self.check_between_passes()?;
        let layout = layout()?;
        let columns = layout.columns();
        self.check_reach(columns)?;
        let output = self.execute(Some(layout), forward)?;
        if let Some(scope) = &mut self.scope {
            scope.offset += columns;
            scope.pass += 1;
        }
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
    ///
    /// Attention keys are addressed by column too. A query never attends to
    /// later keys, evicted keys of a sliding window, or padding; those entries
    /// read zero, although the *scores* of a stateless pass are nonzero there,
    /// before its causal mask.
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
    /// Reports unknown points and malformed selections before `body` runs, and a
    /// selection beyond the planned columns when its point is first emitted.
    /// Returns the error of `body` or of a failed pass, and an error for a
    /// requested point that no pass emitted. A selection the sequence did not
    /// reach is not an error; see [`Self::unreached`].
    pub fn run_passes<T>(
        &mut self,
        points: Vec<PointInfo>,
        plan: SequencePlan<B>,
        body: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.open(&points, Vec::new(), Some(plan))?;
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
    /// Captures read zero there. Call it inside [`Self::run_passes`], between
    /// passes; without registered actions it does nothing.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] outside [`Self::run_passes`], where the
    /// registered actions would have nothing to act on, during a pass, after a
    /// failed one, or for columns beyond the plan.
    pub fn skip_columns(&mut self, columns: usize) -> Result<()> {
        if self.entries.is_empty() {
            return Ok(());
        }
        self.check_between_passes()?;
        self.check_reach(columns)?;
        if let Some(scope) = &mut self.scope {
            scope.offset += columns;
        }
        Ok(())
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
        if let Some(scope) = &mut self.scope {
            scope.keys = Some(keys);
        }
        let result = attend(self);
        if let Some(scope) = &mut self.scope {
            scope.keys = None;
        }
        result
    }

    /// Validates every registration and opens a scope; earlier results are released.
    fn open(
        &mut self,
        points: &[PointInfo],
        validity: Vec<PointValidity<B>>,
        sequence: Option<SequencePlan<B>>,
    ) -> Result<()> {
        if self.scope.is_some() {
            return Err(Error::configuration(
                "hooks.scope",
                "nested hook scopes are unsupported",
            ));
        }
        self.release();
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
        for entry in &self.entries {
            if !points.contains(&entry.point) {
                return Err(Error::configuration(
                    &entry.point.name,
                    "activation point is unavailable on this execution path; inspect activation_points()",
                ));
            }
            if entry.point.axes.is_empty() {
                return Err(Error::configuration(
                    &entry.point.name,
                    "activation rank must be positive",
                ));
            }
            entry.validate_selection()?;
        }
        self.validity = validity;
        self.scope = Some(Scope {
            registered: self.entries.len(),
            sequence,
            executing: false,
            pass: 0,
            offset: 0,
            layout: None,
            keys: None,
            failed: false,
        });
        Ok(())
    }

    /// Runs one model pass of the open scope; a failure releases partial captures.
    fn execute<T>(
        &mut self,
        layout: Option<PassLayout<B>>,
        forward: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let single = self
            .scope
            .as_ref()
            .is_some_and(|scope| scope.sequence.is_none());
        if let Some(scope) = &mut self.scope {
            scope.executing = true;
            scope.layout = layout;
            for entry in &mut self.entries {
                entry.expected |= scope.holds(entry);
            }
        }
        let result = forward(self).and_then(|output| {
            self.check_registration_count()?;
            Ok(output)
        });
        if let Some(scope) = &mut self.scope {
            scope.executing = false;
            scope.layout = None;
            scope.keys = None;
            scope.failed |= result.is_err();
        }
        if single && result.is_err() {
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

    /// Checks that every action was served, and turns recorded parts into captures.
    fn finish(&mut self) -> Result<()> {
        self.check_registration_count()?;
        let Some(scope) = &self.scope else {
            return Ok(());
        };
        if scope.failed {
            return Err(Error::configuration(
                "hooks.scope",
                "a pass of this sequence failed; its results are incomplete",
            ));
        }
        let sequence = scope.sequence.is_some();
        let total = scope.offset;
        for (index, entry) in self.entries.iter_mut().enumerate() {
            let selected = entry.selected_columns();
            if entry.visits == 0 && entry.expected {
                return Err(Error::configuration(
                    &entry.point.name,
                    "requested activation was not visited during this forward pass",
                ));
            }
            // Only a token axis that belongs to the sequence can end too early.
            let reached = !sequence
                || entry.visits > 0 && (entry.token.is_none() || entry.source)
                || within_limit(&selected, total);
            if !reached {
                self.unreached.push(index);
            }
            let plan = entry.join_plan();
            let Action::Capture { state, .. } = &mut entry.action else {
                continue;
            };
            let mut parts = state.take_parts();
            let finished = if sequence {
                Finished::from_parts(&entry.point.name, parts, &plan, total)?
            } else {
                parts.pop().and_then(Finished::from_part)
            };
            *state = match finished {
                Some(finished) => CaptureState::Finished(finished),
                None if reached => CaptureState::Unavailable(
                    "capture is unavailable; the selected columns hold only padding that no pass processed"
                        .into(),
                ),
                None => CaptureState::Unavailable(format!(
                    "capture is unavailable; the sequence ended after {total} processed columns, before the selected {selected:?}"
                )),
            };
        }
        Ok(())
    }

    /// Discards the open scope and everything it recorded.
    fn abandon(&mut self) {
        self.scope = None;
        self.validity.clear();
        self.release();
    }

    /// Releases captured tensors and resets visit counts before a run or after failure.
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
            .is_some_and(|scope| self.entries.len() != scope.registered)
        {
            Err(Error::configuration(
                "hooks.scope",
                "register captures and edits before starting the forward pass",
            ))
        } else {
            Ok(())
        }
    }

    /// Requires an open sequence whose previous pass ended without failure.
    fn check_between_passes(&self) -> Result<()> {
        let reason = match &self.scope {
            Some(scope) if scope.sequence.is_none() || scope.executing => {
                "nested hook scopes are unsupported"
            }
            Some(scope) if scope.failed => {
                "an earlier pass of this sequence failed; start a new sequence"
            }
            Some(_) => return Ok(()),
            None => {
                "without a token there is no activation to act on; only a sequence processed inside Hooks::run_passes may contain such a pass"
            }
        };
        Err(Error::configuration("hooks.scope", reason))
    }

    /// Requires that `columns` more columns stay inside the planned sequence.
    fn check_reach(&self, columns: usize) -> Result<()> {
        let Some(scope) = &self.scope else {
            return Ok(());
        };
        let limit = scope
            .sequence
            .as_ref()
            .map_or(OPEN_END, |plan| plan.columns);
        if scope
            .offset
            .checked_add(columns)
            .is_none_or(|end| end > limit)
        {
            return Err(Error::configuration(
                "hooks.sequence.columns",
                format!(
                    "a pass of {columns} columns after {} exceeds the planned {limit}",
                    scope.offset
                ),
            ));
        }
        Ok(())
    }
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
    /// the invariant. Captures alone do not invoke the constraint.
    ///
    /// In a cached pass the constraint sees the tensor as execution stores it.
    pub fn apply_constrained<const D: usize>(
        &mut self,
        point: Point<D>,
        tensor: Tensor<B, D>,
        constraint: impl FnMut(Tensor<B, D>) -> Result<Tensor<B, D>>,
    ) -> Result<Tensor<B, D>> {
        self.emit(point, tensor, false, constraint)
    }

    /// Emit a point whose tokens belong to a fixed source instead of the processed sequence.
    ///
    /// Cross attention projects its keys and values from the encoder once. Their
    /// token index is a source column in every scope, and a generation captures
    /// them whole.
    pub fn apply_source<const D: usize>(
        &mut self,
        point: Point<D>,
        tensor: Tensor<B, D>,
    ) -> Result<Tensor<B, D>> {
        self.emit(point, tensor, true, Ok)
    }

    /// Applies validity and then every matching action to one activation.
    ///
    /// `source` says that the token axis is a fixed source. Conversions to
    /// addresses are computed at most once between two edits.
    fn emit<const D: usize>(
        &mut self,
        point: Point<D>,
        tensor: Tensor<B, D>,
        source: bool,
        mut constraint: impl FnMut(Tensor<B, D>) -> Result<Tensor<B, D>>,
    ) -> Result<Tensor<B, D>> {
        if self.entries.is_empty() && self.validity.is_empty() {
            return Ok(tensor);
        }
        self.check_registration_count()?;
        let Some(scope) = self.scope.as_ref().filter(|scope| scope.executing) else {
            return Err(Error::configuration(
                "hooks.scope",
                "emit activations inside Hooks::run",
            ));
        };
        let validity = self.validity.iter().find(|mask| mask.point == point.info);
        let stored = match validity {
            Some(validity) => validity.apply(tensor)?,
            None => tensor,
        };
        if !self.entries.iter().any(|entry| entry.point == point.info) {
            return Ok(stored);
        }
        let frame = scope.frame(&point.info, stored.dims(), source)?;
        let mut emission = Emission {
            frame: &frame,
            validity,
            stored,
            addressed: None,
        };
        for entry in &mut self.entries {
            if entry.point == point.info {
                emission.apply(entry, &mut constraint)?;
                entry.visits += 1;
            }
        }
        Ok(emission.stored)
    }

    /// Emits the derived sink-probability point of an attention pattern that has just been emitted.
    ///
    /// `pattern` is the effective `[batch, head, query, key]` attention
    /// pattern after any edits (the value [`Hooks::apply_constrained`]
    /// returned for [`AttentionPoints::pattern`]), and `points` addresses the
    /// same attention operation. When the sink point is requested, this
    /// computes `p_sink = 1 - sum_k pattern` in F32 (the subtraction cancels
    /// almost all of the sum, which half precision would lose) and emits it as
    /// `[batch, head, query]`; otherwise it does no work. Captures and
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
        if !self.needs_point(point.info()) {
            return Ok(());
        }
        let [batch, heads, queries, _] = pattern.dims();
        let mass = pattern
            .clone()
            .cast(burn::tensor::DType::F32)
            .sum_dim(3)
            .reshape([batch, heads, queries]);
        let sink = mass.neg().add_scalar(1.0);
        let name = point.info().name;
        self.apply_constrained(point, sink, |_| {
            Err(Error::intervention(
                &name,
                "the sink probability is derived from the attention pattern and read-only; edit the pattern or the sink logits instead",
            ))
        })
        .map(|_| ())
    }
}

impl<B: Backend> Scope<B> {
    /// Whether the executing pass holds any of the entry's selected columns.
    ///
    /// Outside a sequence, and over a fixed source, every action applies.
    fn holds(&self, entry: &Entry<'_, B>) -> bool {
        match (&self.sequence, &self.layout) {
            (Some(_), Some(layout)) if !layout.is_source() => {
                window_part(&entry.selected_columns(), self.offset, layout.columns()).is_some()
            }
            _ => true,
        }
    }

    /// Relates an activation of the executing pass to the addresses that actions use.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Intervention`] when a cached pass emits an attention
    /// matrix without declaring its keys, or when an axis needs a conversion
    /// but the point has no batch axis.
    fn frame<const D: usize>(
        &self,
        point: &PointInfo,
        shape: [usize; D],
        source: bool,
    ) -> Result<Frame<'_, B>> {
        let token = point.axes.iter().position(Axis::follows_tokens);
        let key = point.axes.iter().position(|axis| *axis == Axis::Key);
        let batch = || {
            let batch = point.axes.iter().position(|axis| *axis == Axis::Batch);
            batch.ok_or_else(|| {
                Error::intervention(
                    &point.name,
                    "a pass with padded rows needs a batch axis to address this point",
                )
            })
        };
        let layout = self.layout.as_ref();
        let source = source || layout.is_some_and(PassLayout::is_source);
        let mut frame = Frame {
            sequence: self.sequence.is_some(),
            offset: self.offset,
            limit: self.sequence.as_ref().map_or(OPEN_END, |plan| plan.columns),
            source_tokens: source,
            source_keys: source,
            pass: self.pass,
            columns: layout.map_or(0, PassLayout::columns),
            tokens: None,
            keys: None,
        };
        let Some(layout) = layout.filter(|layout| !layout.is_source()) else {
            return Ok(frame);
        };
        if let (Some(dimension), Some(view), false) = (token, &layout.tokens, source) {
            frame.tokens = Some(AxisConversion {
                view: Cow::Borrowed(view),
                batch: batch()?,
                dimension,
            });
        }
        if let Some(dimension) = key {
            let Some(keys) = &self.keys else {
                return Err(Error::intervention(
                    &point.name,
                    "the model did not declare which cached keys this attention reads",
                ));
            };
            frame.source_keys = keys.is_source();
            let (extent, columns) = match &self.sequence {
                Some(plan) => (self.offset + layout.columns, plan.key_columns.as_ref()),
                None => (layout.context, None),
            };
            let slots = shape.get(dimension).copied().unwrap_or(0);
            if let Some(view) = keys.view(slots, extent, columns)? {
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
