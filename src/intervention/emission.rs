//! One emitted activation: which part of it each action selects, and what the action does.
//!
//! A model emits a tensor as execution stores it. A [`Frame`] relates that
//! *stored* tensor to the *addressed* one that actions select from: it converts
//! token slots to columns and key slots to positions when a cached pass stores
//! them differently, and it restricts a selection of a whole sequence to the
//! columns this pass holds. [`Emission::apply`] then runs one action:
//!
//! ```text
//! a  = expose(x)              addressed activation (a = x without conversion)
//! s  = a[ranges]              what the action receives
//! a' = a with a[ranges] := f(s)
//! x' = constraint(validity(restore(a', x)))
//! ```
//!
//! A capture also notes the extents of every emission, even of one that holds
//! none of the columns it wants: they give the shape of the columns no pass
//! holds. A kernel that leaves an activation out only tells them ([`Frame::skip`]).

use std::{borrow::Cow, ops::Range};

use burn::tensor::{Tensor, backend::Backend};

use super::{
    PointValidity, Site,
    capture::{Geometry, Part, Placement, Saved, Span},
    entry::{Action, Entry, range_text},
    pass::AxisView,
    selection::{ResolvedSlice, selection_ranges},
    window::{OPEN_END, close_range, split_axis, window_part},
};
use crate::{Error, Result};

/// A conversion of one stored axis to its addresses.
pub(super) struct AxisConversion<'s, B: Backend> {
    /// Address of every slot.
    pub(super) view: Cow<'s, AxisView<B>>,
    /// Dimension that indexes rows.
    pub(super) batch: usize,
    /// Converted dimension.
    pub(super) dimension: usize,
}

impl<B: Backend> AxisConversion<'_, B> {
    /// Reads a stored activation by address.
    fn expose<const D: usize>(&self, stored: Tensor<B, D>) -> Result<Tensor<B, D>> {
        self.view.expose(stored, self.batch, self.dimension)
    }

    /// Writes addressed values to their slots; other slots keep `original`.
    fn restore<const D: usize>(
        &self,
        addressed: Tensor<B, D>,
        original: Tensor<B, D>,
    ) -> Result<Tensor<B, D>> {
        self.view
            .restore(addressed, original, self.batch, self.dimension)
    }
}

/// How one emitted activation relates to the addresses that actions use.
pub(super) struct Frame<'s, B: Backend> {
    /// Whether the scope processes a sequence of which this pass holds only a part.
    pub(super) sequence: bool,
    /// Sequence columns before the pass; zero for a single pass.
    pub(super) offset: usize,
    /// Number of the pass within its scope.
    pub(super) pass: usize,
    /// Input columns of the pass, reported for points without a token axis.
    pub(super) columns: usize,
    /// Conversion of the token or query axis.
    pub(super) tokens: Option<AxisConversion<'s, B>>,
    /// Conversion of the key axis.
    pub(super) keys: Option<AxisConversion<'s, B>>,
}

/// What one action selects of one emitted activation.
struct Selected<const D: usize> {
    /// Selected extent of every axis; zero on axes that grow with the sequence.
    extents: Vec<usize>,
    /// The selected elements, or `None` when the pass holds none of them.
    block: Option<Block<D>>,
}

/// A nonempty block of an addressed activation.
struct Block<const D: usize> {
    /// One range per dimension.
    ranges: [Range<usize>; D],
    /// Whether the block is the complete activation.
    whole: bool,
    /// Place of the block.
    site: Site,
}

impl<const D: usize> Block<D> {
    /// Reads the block.
    fn read<B: Backend>(&self, activation: Tensor<B, D>) -> Tensor<B, D> {
        if self.whole {
            activation
        } else {
            activation.slice(self.ranges.clone())
        }
    }

    /// Returns the activation with the block replaced by `values`.
    fn write<B: Backend>(&self, activation: Tensor<B, D>, values: Tensor<B, D>) -> Tensor<B, D> {
        if self.whole {
            values
        } else {
            activation.slice_assign(self.ranges.clone(), values)
        }
    }

    /// Reads the block into a buffer of its own, detached from the gradient graph.
    ///
    /// Backends may return a slice as a view of the complete activation. A
    /// capture that kept such a view would keep the whole activation in memory.
    fn detached_copy<B: Backend>(&self, selected: Tensor<B, D>) -> Tensor<B, D> {
        let selected = selected.detach();
        if self.whole {
            selected
        } else {
            selected.mul_scalar(1.0)
        }
    }
}

impl<B: Backend> Frame<'_, B> {
    /// Whether execution stores this activation in another layout than actions address.
    const fn converts(&self) -> bool {
        self.tokens.is_some() || self.keys.is_some()
    }

    /// Returns the shape that actions select from.
    fn addressed_shape<const D: usize>(&self, mut stored: [usize; D]) -> [usize; D] {
        for conversion in [&self.tokens, &self.keys].into_iter().flatten() {
            stored[conversion.dimension] = conversion.view.extent();
        }
        stored
    }

    /// Converts a stored activation to addresses.
    fn expose<const D: usize>(&self, stored: Tensor<B, D>) -> Result<Tensor<B, D>> {
        [&self.tokens, &self.keys]
            .into_iter()
            .flatten()
            .try_fold(stored, |tensor, conversion| conversion.expose(tensor))
    }

    /// Converts edited values back to slots; slots without an address keep `stored`.
    fn restore<const D: usize>(
        &self,
        addressed: Tensor<B, D>,
        stored: Tensor<B, D>,
    ) -> Result<Tensor<B, D>> {
        let by_token = match (&self.keys, &self.tokens) {
            (Some(keys), Some(tokens)) => {
                keys.restore(addressed, tokens.expose(stored.clone())?)?
            }
            (Some(keys), None) => keys.restore(addressed, stored.clone())?,
            (None, _) => addressed,
        };
        match &self.tokens {
            Some(tokens) => tokens.restore(by_token, stored),
            None => Ok(by_token),
        }
    }

    /// Returns the axes of a selection that grow with the sequence.
    ///
    /// Each comes with the selected columns and the column of the activation's
    /// first index there. A single pass holds complete axes, so none grows.
    fn growing<'e>(&self, entry: &'e Entry<'_, B>) -> Vec<(usize, &'e Range<usize>, usize)> {
        if !self.sequence {
            return Vec::new();
        }
        let tokens = entry
            .token
            .map(|token| (token, &entry.columns, self.offset));
        let keys = entry.key.map(|key| (key, &entry.keys, 0));
        tokens.into_iter().chain(keys).collect()
    }

    /// Finds what this pass holds of an entry's selection in an activation shaped `shape`.
    ///
    /// Axes that do not grow must contain their complete selection, in every
    /// pass. Of the others the pass holds some part, or nothing.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Intervention`] for a selection outside the activation.
    fn select<const D: usize>(
        &self,
        entry: &Entry<'_, B>,
        shape: [usize; D],
    ) -> Result<Selected<D>> {
        let extent = |dimension: usize| shape.get(dimension).copied().unwrap_or(0);
        let growing = self.growing(entry);
        let slices = entry
            .resolved
            .iter()
            .map(|slice| {
                let dimension = slice.dimension;
                let grows = growing.iter().any(|(growing, ..)| *growing == dimension);
                ResolvedSlice {
                    dimension,
                    occurrences: slice.occurrences,
                    range: if grows {
                        0..extent(dimension)
                    } else {
                        close_range(&slice.range, extent(dimension))
                    },
                }
            })
            .collect::<Vec<_>>();
        let ranges = selection_ranges(&shape, &slices)
            .map_err(|index| outside_activation(entry, index, &shape))?;
        let mut ranges: [Range<usize>; D] = ranges.try_into().map_err(|_| {
            Error::intervention(
                &entry.point.name,
                "selection rank differs from the activation",
            )
        })?;
        let mut extents = ranges
            .iter()
            .map(ExactSizeIterator::len)
            .collect::<Vec<_>>();
        let mut present = true;
        for (dimension, selected, first) in growing {
            extents[dimension] = 0;
            match window_part(selected, first, extent(dimension)) {
                Some(part) => ranges[dimension] = part,
                None => present = false,
            }
        }
        let first = if entry.token.is_some() {
            self.offset
        } else {
            0
        };
        let columns = match entry.positions {
            Some(positions) => first + ranges[positions].start..first + ranges[positions].end,
            None => self.offset..self.offset + self.columns,
        };
        let site = Site {
            pass: self.pass,
            columns,
        };
        Ok(Selected {
            extents,
            block: present.then(|| Block {
                whole: ranges
                    .iter()
                    .zip(&shape)
                    .all(|(range, extent)| *range == (0..*extent)),
                ranges,
                site,
            }),
        })
    }

    /// Notes the shape of an activation that this pass does not compute.
    ///
    /// Any action thus learns in the first pass that its selection is impossible,
    /// although its tokens may come much later.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Intervention`] for a selection outside the activation.
    pub(super) fn skip<const D: usize>(
        &self,
        entry: &mut Entry<'_, B>,
        shape: [usize; D],
        place: &Placement<B>,
    ) -> Result<()> {
        self.note(entry, shape, place).map(drop)
    }

    /// Notes an activation's shape for a capture and returns what this pass holds of the selection.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Intervention`] for a selection outside the activation, and
    /// for a shape, dtype, or device that differs from an earlier pass.
    fn note<const D: usize>(
        &self,
        entry: &mut Entry<'_, B>,
        shape: [usize; D],
        place: &Placement<B>,
    ) -> Result<Option<Block<D>>> {
        let Selected { extents, block } = self.select(entry, shape)?;
        entry.described = true;
        let joins = self.joins(entry);
        if let Action::Capture { state, .. } = &mut entry.action {
            let place = place.clone();
            let geometry = Geometry { extents, place };
            state
                .recording()
                .describe(&entry.point.name, geometry, joins)?;
        }
        Ok(block)
    }

    /// Whether the parts that several passes hold of a selection form one tensor.
    const fn joins(&self, entry: &Entry<'_, B>) -> bool {
        self.sequence && entry.token.is_some()
    }

    /// Takes the tokens and keys that one pass holds from a donor covering the whole selection.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Intervention`] when the donor does not cover them.
    fn donor_part<const D: usize>(
        &self,
        entry: &Entry<'_, B>,
        donor: &Saved<B>,
        block: &Block<D>,
    ) -> Result<Saved<B>> {
        let mut part = donor.clone();
        if donor.shape.len() != D {
            return Ok(part);
        }
        for (dimension, selected, first) in self.growing(entry) {
            let held = &block.ranges[dimension];
            let wanted = first + held.start - selected.start..first + held.end - selected.start;
            let [outer, extent, inner] = split_axis(&part.shape, dimension)
                .ok_or_else(|| Error::intervention(&entry.point.name, "donor shape overflows"))?;
            let complete = selected.end == OPEN_END || extent == selected.end - selected.start;
            if !complete || wanted.end > extent {
                let axis = entry.point.axes[dimension];
                return Err(Error::intervention(
                    &entry.point.name,
                    format!(
                        "the replacement has extent {extent} on its {axis:?} axis, but this pass needs its {wanted:?}, and the whole selection is {}",
                        range_text(selected)
                    ),
                ));
            }
            if wanted == (0..extent) {
                continue;
            }
            part.shape[dimension] = wanted.end - wanted.start;
            part.tensor = part
                .tensor
                .reshape([outer, extent, inner])
                .slice([0..outer, wanted, 0..inner])
                .flatten(0, 2);
        }
        Ok(part)
    }
}

/// Reports a slice that exceeds the emitted activation.
fn outside_activation<B: Backend>(entry: &Entry<'_, B>, index: usize, shape: &[usize]) -> Error {
    let (axis, range) = &entry.slices[index];
    let range = range_text(range);
    let dimension = entry.resolved[index].dimension;
    // Preflight resolves every axis to a declared dimension, so the
    // missing-dimension arm only guards a point emitted at the wrong rank.
    let reason = match shape.get(dimension) {
        Some(extent) => format!(
            "{axis:?} selection {range} is outside extent {extent} of the emitted {shape:?} activation"
        ),
        None => format!(
            "{axis:?} selection resolves to dimension {dimension}, which the emitted {shape:?} activation lacks"
        ),
    };
    Error::intervention(&entry.point.name, reason)
}

/// One activation while a model's point runs its registered actions.
pub(super) struct Emission<'f, 's, B: Backend, const D: usize> {
    /// Relation between the stored activation and the addresses of actions.
    pub(super) frame: &'f Frame<'s, B>,
    /// Execution validity of the point, if declared.
    pub(super) validity: Option<&'f PointValidity<B>>,
    /// Activation as execution stores it.
    pub(super) stored: Tensor<B, D>,
    /// The same activation by address, computed at most once between two edits.
    pub(super) addressed: Option<Tensor<B, D>>,
    /// Why edits are refused, for a point that the model derives from another one.
    pub(super) read_only: Option<&'static str>,
}

impl<B: Backend, const D: usize> Emission<'_, '_, B, D> {
    /// Applies one registered action to the activation.
    ///
    /// Captures and observers read their selection. Edits replace it, then
    /// re-apply validity and the point's `constraint`. So do captures with a
    /// gradient, which is therefore zero wherever an edit has no effect. Every
    /// failure names the point as an intervention error.
    pub(super) fn apply(
        &mut self,
        entry: &mut Entry<'_, B>,
        constraint: &mut impl FnMut(Tensor<B, D>) -> Result<Tensor<B, D>>,
    ) -> Result<()> {
        let place = Placement::of(&self.stored);
        let shape = self.frame.addressed_shape(self.stored.dims());
        let Some(block) = self.frame.note(entry, shape, &place)? else {
            return Ok(());
        };
        if let (Some(reason), Action::Edit(_) | Action::Replace(_)) =
            (self.read_only, &entry.action)
        {
            return Err(Error::intervention(&entry.point.name, reason));
        }
        let joins = self.frame.joins(entry);
        let activation = self
            .addressed()
            .map_err(|error| misfit(&entry.point.name, error))?;
        let selected = block.read(activation.clone());
        let extents = selected.dims();
        let changed = match &mut entry.action {
            Action::Observe(observe) => {
                return observe(
                    selected.detach().flatten(0, D - 1),
                    extents.to_vec(),
                    &block.site,
                )
                .map_err(|error| {
                    Error::intervention_caused_by(&entry.point.name, "observer failed", error)
                });
            }
            Action::Capture { detach, state } => {
                let span = Span {
                    shape: extents.to_vec(),
                    columns: joins.then(|| block.site.columns.clone()),
                };
                if *detach || !B::ad_enabled(&place.device) {
                    let values = block.detached_copy(selected).flatten(0, D - 1);
                    let probe = None;
                    let part = Part {
                        span,
                        values,
                        probe,
                    };
                    state.recording().push(part);
                    return Ok(());
                }
                // The model continues with `a + p` for a zero leaf `p`, whose
                // gradient is the gradient at the activation.
                let elements: usize = extents.iter().product();
                let probe =
                    Tensor::<B, 1>::zeros([elements], (&place.device, place.dtype)).require_grad();
                let probed = selected + probe.clone().reshape(extents);
                state.recording().push(Part {
                    span,
                    values: probed.clone().flatten(0, D - 1),
                    probe: Some(probe),
                });
                self.replace(block.write(activation, probed))
                    .map_err(|error| misfit(&entry.point.name, error))?;
                // Adding zero changes no value, but an entry that the invariant
                // sets to zero must not pass a gradient to the probe.
                return self.constrain(entry, &place, constraint);
            }
            Action::Edit(edit) => edit(selected.flatten(0, D - 1), extents.to_vec(), &block.site)
                .map_err(|error| {
                Error::intervention_caused_by(
                    &entry.point.name,
                    "edit callback returned an error",
                    error,
                )
            })?,
            Action::Replace(donor) => {
                let donor = donor.clone();
                self.frame.donor_part(entry, &donor, &block)?
            }
        };
        if changed.shape != extents || !Placement::of(&changed.tensor).matches(&place) {
            return Err(Error::intervention(
                &entry.point.name,
                format!(
                    "replacement must preserve selected shape {extents:?}, dtype {:?}, and device; found shape {:?}, dtype {:?}. Use an explicit module boundary for dimension changes",
                    place.dtype,
                    changed.shape,
                    changed.tensor.dtype()
                ),
            ));
        }
        self.replace(block.write(activation, changed.tensor.reshape(extents)))
            .map_err(|error| misfit(&entry.point.name, error))?;
        self.constrain(entry, &place, constraint)
    }

    /// Returns the activation by address.
    fn addressed(&mut self) -> Result<Tensor<B, D>> {
        if !self.frame.converts() {
            return Ok(self.stored.clone());
        }
        if let Some(activation) = &self.addressed {
            return Ok(activation.clone());
        }
        let activation = self.frame.expose(self.stored.clone())?;
        self.addressed = Some(activation.clone());
        Ok(activation)
    }

    /// Continues with a changed addressed activation.
    fn replace(&mut self, activation: Tensor<B, D>) -> Result<()> {
        self.addressed = None;
        self.stored = if self.frame.converts() {
            self.frame.restore(activation, self.stored.clone())?
        } else {
            activation
        };
        Ok(())
    }

    /// Restores validity and the point's own invariant after a change.
    fn constrain(
        &mut self,
        entry: &Entry<'_, B>,
        place: &Placement<B>,
        constraint: &mut impl FnMut(Tensor<B, D>) -> Result<Tensor<B, D>>,
    ) -> Result<()> {
        let shape = self.stored.dims();
        let mut tensor = self.stored.clone();
        if let Some(validity) = self.validity {
            tensor = validity.apply(tensor)?;
        }
        tensor = constraint(tensor).map_err(|error| {
            Error::intervention_caused_by(&entry.point.name, "activation constraint failed", error)
        })?;
        if tensor.dims() != shape || !Placement::of(&tensor).matches(place) {
            return Err(Error::intervention(
                &entry.point.name,
                "activation constraint must preserve full shape, dtype, and device",
            ));
        }
        self.stored = match self.validity {
            Some(validity) => validity.apply(tensor)?,
            None => tensor,
        };
        Ok(())
    }
}

/// Reports an activation whose shape contradicts the layout that the model declared for its pass.
fn misfit(point: &str, error: Error) -> Error {
    Error::intervention_caused_by(
        point,
        "the activation does not fit the pass's layout",
        error,
    )
}
