//! Registered actions: what an experiment asked for, and what it has seen so far.

use std::ops::Range;

use burn::tensor::{Tensor, backend::Backend};

use super::{
    Axis, PointInfo, Site,
    capture::{Finished, JoinPlan, Part, Saved},
    selection::{ResolvedSlice, first_ill_formed_slice, resolve_slice},
    window::OPEN_END,
};
use crate::{Error, Result};

/// Borrowed mutable callback receiving a flattened selection, its runtime shape, and its place.
pub(super) type Edit<'a, B> =
    Box<dyn FnMut(Tensor<B, 1>, Vec<usize>, &Site) -> Result<Saved<B>> + 'a>;
/// Borrowed observer receiving a detached, flattened selection, its runtime shape, and its place.
pub(super) type Observer<'a, B> =
    Box<dyn FnMut(Tensor<B, 1>, Vec<usize>, &Site) -> Result<()> + 'a>;

/// One ordered observer or mutation registered at a computation point.
pub(super) enum Action<'a, B: Backend> {
    /// Retain the selected activation when its point is emitted.
    Capture {
        /// Whether the saved tensor leaves the active gradient graph; otherwise a gradient probe is added.
        detach: bool,
        /// Progress and result of the latest scope.
        state: CaptureState<B>,
    },
    /// Replace a selection through a shape-checked callback.
    Edit(
        /// Rank-erased edit callback invoked in registration order.
        Edit<'a, B>,
    ),
    /// Replace a selection by a donor tensor covering the whole selection.
    Replace(
        /// Donor values; a generation takes each pass's part of them.
        Saved<B>,
    ),
    /// Inspect a detached selection without changing the activation.
    Observe(
        /// Rank-erased observer invoked in registration order.
        Observer<'a, B>,
    ),
}

/// What a capture holds between and during scopes.
pub(super) enum CaptureState<B: Backend> {
    /// No scope has run, or the latest one failed.
    Empty,
    /// Parts recorded so far by the running scope.
    Recording(
        /// Parts in the order of their columns.
        Vec<Part<B>>,
    ),
    /// The latest scope succeeded.
    Finished(
        /// The capture and its gradient probes.
        Finished<B>,
    ),
    /// The latest sequence succeeded without processing every selected column.
    Unavailable(
        /// Why the capture cannot be read.
        String,
    ),
}

impl<B: Backend> CaptureState<B> {
    /// Records one pass's part; a point emitted twice in one pass keeps its latest value.
    ///
    /// A part that belongs to no particular columns replaces the previous one,
    /// so a generation keeps the latest value of such points.
    pub(super) fn record(&mut self, part: Part<B>) {
        let mut parts = self.take_parts();
        let continues = match (parts.last().map(|last| &last.columns), &part.columns) {
            (Some(Some(last)), Some(next)) => last.end <= next.start,
            _ => false,
        };
        if !continues {
            let _replaced = parts.pop();
        }
        parts.push(part);
        *self = Self::Recording(parts);
    }

    /// Takes the recorded parts and leaves the capture empty.
    pub(super) fn take_parts(&mut self) -> Vec<Part<B>> {
        match core::mem::replace(self, Self::Empty) {
            Self::Recording(parts) => parts,
            _ => Vec::new(),
        }
    }
}

/// Registered point selection and action together with scope-local visit accounting.
pub(super) struct Entry<'a, B: Backend> {
    /// Point name and semantic axes used during preflight and execution.
    pub(super) point: PointInfo,
    /// Optional rank-preserving ranges to capture or replace, by semantic axis.
    pub(super) slices: Vec<(Axis, Range<usize>)>,
    /// The same ranges resolved to tensor dimensions for the verified selection core.
    pub(super) resolved: Vec<ResolvedSlice>,
    /// First dimension holding tokens or attention queries, if any.
    pub(super) token: Option<usize>,
    /// First dimension holding attention keys, if any.
    pub(super) key: Option<usize>,
    /// Capture, observer, or edit to perform when the selected point is reached.
    pub(super) action: Action<'a, B>,
    /// Number of emissions seen during the current scoped execution.
    pub(super) visits: usize,
    /// Whether an executed pass held selected columns, so its point must have been emitted.
    pub(super) expected: bool,
    /// Whether the emitted token axis belongs to a fixed source instead of the sequence.
    pub(super) source: bool,
}

impl<'a, B: Backend> Entry<'a, B> {
    /// Registers an action, resolving each semantic axis to its tensor dimension once.
    ///
    /// The verified [`resolve_slice`] picks the first dimension declaring the
    /// axis and counts every declaration. An axis absent from the point resolves
    /// to zero occurrences and is rejected by preflight; its placeholder
    /// dimension is never used.
    pub(super) fn new(
        point: PointInfo,
        slices: Vec<(Axis, Range<usize>)>,
        action: Action<'a, B>,
    ) -> Self {
        let resolved = slices
            .iter()
            .map(|(axis, range)| {
                let matches = point
                    .axes
                    .iter()
                    .map(|candidate| candidate == axis)
                    .collect::<Vec<_>>();
                resolve_slice(&matches, range.clone())
            })
            .collect();
        let token = point.axes.iter().position(Axis::follows_tokens);
        let key = point.axes.iter().position(|axis| *axis == Axis::Key);
        Self {
            point,
            slices,
            resolved,
            token,
            key,
            action,
            visits: 0,
            expected: false,
            source: false,
        }
    }

    /// Rejects ambiguous, missing, duplicate, or empty axis selections before execution.
    pub(super) fn validate_selection(&self) -> Result<()> {
        let Some(index) = first_ill_formed_slice(&self.resolved) else {
            return Ok(());
        };
        let (axis, range) = &self.slices[index];
        let reason = if self.resolved[index].occurrences != 1 {
            format!(
                "selection needs exactly one {axis:?} axis; found {:?}",
                self.point.axes
            )
        } else if range.start >= range.end {
            format!("empty {axis:?} selection {range:?}")
        } else {
            format!("duplicate {axis:?} selection; select each axis at most once")
        };
        Err(Error::configuration(&self.point.name, reason))
    }

    /// Returns the range selected on `dimension`, or everything when it is not sliced.
    pub(super) fn selected(&self, dimension: Option<usize>) -> Range<usize> {
        self.resolved
            .iter()
            .find(|slice| Some(slice.dimension) == dimension)
            .map_or(0..OPEN_END, |slice| slice.range.clone())
    }

    /// Returns the selected columns of the token or query axis.
    pub(super) fn selected_columns(&self) -> Range<usize> {
        self.selected(self.token)
    }

    /// Describes how parts of this selection join after several passes.
    pub(super) fn join_plan(&self) -> JoinPlan {
        JoinPlan {
            token: self.token,
            key: self.key,
            columns: self.selected(self.token),
            keys: self.selected(self.key),
        }
    }

    /// Releases captured tensors and resets the accounting of the previous scope.
    pub(super) fn release(&mut self) {
        self.visits = 0;
        self.expected = false;
        self.source = false;
        if let Action::Capture { state, .. } = &mut self.action {
            *state = CaptureState::Empty;
        }
    }
}
