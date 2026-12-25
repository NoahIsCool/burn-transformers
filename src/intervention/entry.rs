//! Registered actions: what an experiment asked for, and what it has seen so far.

use std::ops::Range;

use burn::tensor::{Tensor, backend::Backend};

use super::{
    Axis, PointInfo, Site, SourceAxes,
    block::{CoverFault, covered_columns},
    capture::{Finished, JoinPlan, Recording, Saved},
    selection::{ResolvedSlice, first_ill_formed_slice, resolve_slice},
    sequence::Sequence,
    window::{OPEN_END, is_plannable, joined_columns},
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

impl<B: Backend> Action<'_, B> {
    /// Whether later computation can depend on the action.
    ///
    /// A capture in the gradient graph counts, because the gradient reaches it
    /// through everything that is computed from the activation.
    pub(super) const fn changes_activation(&self) -> bool {
        match self {
            Self::Edit(_) | Self::Replace(_) => true,
            Self::Capture { detach, .. } => !*detach,
            Self::Observe(_) => false,
        }
    }
}

/// What a capture holds between and during scopes.
pub(super) enum CaptureState<B: Backend> {
    /// No scope has run, or the latest one failed.
    Empty,
    /// The running scope has reached the point.
    Recording(
        /// Parts recorded so far.
        Recording<B>,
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
    /// Returns the running recording, starting one at the first use of a scope.
    pub(super) fn recording(&mut self) -> &mut Recording<B> {
        if !matches!(self, Self::Recording(_)) {
            *self = Self::Recording(Recording::default());
        }
        match self {
            Self::Recording(recording) => recording,
            _ => unreachable!("the state was just set to a recording"),
        }
    }

    /// Takes the recording and leaves the capture empty.
    pub(super) fn take_recording(&mut self) -> Recording<B> {
        match core::mem::replace(self, Self::Empty) {
            Self::Recording(recording) => recording,
            _ => Recording::default(),
        }
    }
}

/// Registered point selection and action together with scope-local accounting.
pub(super) struct Entry<'a, B: Backend> {
    /// Point name and semantic axes used during preflight and execution.
    pub(super) point: PointInfo,
    /// Optional rank-preserving ranges to capture or replace, by semantic axis.
    pub(super) slices: Vec<(Axis, Range<usize>)>,
    /// The same ranges resolved to tensor dimensions for the verified selection core.
    pub(super) resolved: Vec<ResolvedSlice>,
    /// First dimension holding tokens or attention queries, if any.
    pub(super) positions: Option<usize>,
    /// The same dimension when its tokens belong to the processed sequence.
    pub(super) token: Option<usize>,
    /// First dimension holding attention keys of the processed sequence, if any.
    pub(super) key: Option<usize>,
    /// Columns of `token` that the action covers in the current scope.
    pub(super) columns: Range<usize>,
    /// Columns of `key` that the action covers in the current scope.
    pub(super) keys: Range<usize>,
    /// Capture, observer, or edit to perform when the selected point is reached.
    pub(super) action: Action<'a, B>,
    /// Whether it runs after all other actions at the point; see [`Selection::settled`](super::Selection::settled).
    pub(super) settled: bool,
    /// Whether the executing pass computes selected elements, so that it must emit the point.
    pub(super) expected: bool,
    /// Whether the executing pass has emitted the point.
    pub(super) visited: bool,
    /// Whether any pass of the current scope has emitted the point.
    pub(super) seen: bool,
    /// Whether any pass of the current scope has told the point's shape, which must hold the selection.
    pub(super) described: bool,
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
        let positions = point.axes.iter().position(Axis::follows_tokens);
        let key = point.axes.iter().position(|axis| *axis == Axis::Key);
        Self {
            token: positions.filter(|_| point.source != SourceAxes::All),
            key: key.filter(|_| point.source == SourceAxes::None),
            positions,
            point,
            slices,
            resolved,
            columns: 0..OPEN_END,
            keys: 0..OPEN_END,
            action,
            settled: false,
            expected: false,
            visited: false,
            seen: false,
            described: false,
        }
    }

    /// Rejects ambiguous, missing, duplicate, or empty axis selections before execution.
    pub(super) fn validate_selection(&self) -> Result<()> {
        let Some(index) = first_ill_formed_slice(&self.resolved) else {
            return Ok(());
        };
        let (axis, range) = &self.slices[index];
        let range_text = range_text(range);
        let reason = if self.resolved[index].occurrences != 1 {
            format!(
                "selection needs exactly one {axis:?} axis; found {:?}",
                self.point.axes
            )
        } else if range.start >= range.end {
            format!("empty {axis:?} selection {range_text}")
        } else {
            format!("duplicate {axis:?} selection; select each axis at most once")
        };
        Err(Error::configuration(&self.point.name, reason))
    }

    /// Returns the range selected on `dimension`, or `None` when it is not sliced.
    fn sliced(&self, dimension: Option<usize>) -> Option<Range<usize>> {
        self.resolved
            .iter()
            .find(|slice| Some(slice.dimension) == dimension)
            .map(|slice| slice.range.clone())
    }

    /// Works out which columns the action covers in the scope that is about to start.
    ///
    /// In a sequence that continues a filled cache, an action without a token
    /// selection covers the columns that hooked passes compute.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a selection that no pass of the
    /// planned sequence can hold, and there for a replacement without a token
    /// selection: its first token could be meant for the first column of the
    /// text or for the first one after the cache.
    pub(super) fn enter(&mut self, sequence: Option<&Sequence<B>>) -> Result<()> {
        let (tokens, keys) = (self.sliced(self.token), self.sliced(self.key));
        self.columns = tokens.clone().unwrap_or(0..OPEN_END);
        self.keys = keys.unwrap_or(0..OPEN_END);
        let Some(sequence) = sequence else {
            return Ok(());
        };
        let (start, limit) = (sequence.start(), sequence.limit());
        let beyond = format!("lies beyond the {limit} columns this sequence can reach");
        if let Some(dimension) = self.token {
            let donor = matches!(self.action, Action::Replace(_));
            self.columns = match covered_columns(tokens.as_ref(), start, limit, donor) {
                Ok(columns) => columns,
                Err(CoverFault::Beyond) => {
                    return Err(self.misplaced(dimension, &self.columns, beyond));
                }
                Err(CoverFault::Cached) => {
                    return Err(self.misplaced(
                        dimension,
                        &self.columns,
                        format!(
                            "starts among the {start} columns that were cached before the first hooked pass; their activations are not computed again"
                        ),
                    ));
                }
                Err(CoverFault::Unplaced) => {
                    return Err(Error::configuration(
                        &self.point.name,
                        format!(
                            "{start} columns were cached before the first hooked pass, so the replacement must say which tokens it covers; select them, as in tokens({start}..)"
                        ),
                    ));
                }
            };
        }
        match self.key {
            Some(dimension) if !is_plannable(&self.keys, limit) => {
                Err(self.misplaced(dimension, &self.keys, beyond))
            }
            _ => Ok(()),
        }
    }

    /// Reports a selection that the planned sequence cannot serve.
    fn misplaced(&self, dimension: usize, range: &Range<usize>, reason: String) -> Error {
        let (axis, range) = (self.point.axes[dimension], range_text(range));
        Error::configuration(
            &self.point.name,
            format!("{axis:?} selection {range} {reason}"),
        )
    }

    /// Returns the first axis on which a sequence of `total` columns ended before the selection did.
    pub(super) fn unreached(&self, total: usize) -> Option<(Axis, Range<usize>)> {
        [(self.token, &self.columns), (self.key, &self.keys)]
            .into_iter()
            .find_map(|(dimension, range)| {
                let axis = self.point.axes[dimension?];
                let missed = joined_columns(range, total).is_none();
                missed.then(|| (axis, range.clone()))
            })
    }

    /// Describes what a capture covers after a sequence of `total` columns that reached it.
    pub(super) fn join_plan(&self, total: usize) -> JoinPlan {
        let covered = |range| joined_columns(range, total).unwrap_or(0..0);
        let keys = covered(&self.keys);
        JoinPlan {
            tokens: self.token.map(|token| (token, covered(&self.columns))),
            keys: self.key.map(|key| (key, keys.end - keys.start)),
        }
    }

    /// Releases captured tensors and resets the accounting of the previous scope.
    pub(super) fn release(&mut self) {
        self.expected = false;
        self.visited = false;
        self.seen = false;
        self.described = false;
        if let Action::Capture { state, .. } = &mut self.action {
            *state = CaptureState::Empty;
        }
    }
}

/// Prints a selected range the way it was written; an open one has no end.
pub(super) fn range_text(range: &Range<usize>) -> String {
    if range.end == OPEN_END {
        format!("{}..", range.start)
    } else {
        format!("{}..{}", range.start, range.end)
    }
}
