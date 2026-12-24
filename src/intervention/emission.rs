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

use std::ops::Range;

use burn::tensor::{DType, Tensor, backend::Backend};

use super::{
    PointValidity, Site,
    capture::{Part, Saved},
    entry::{Action, Entry},
    pass::AxisView,
    selection::{ResolvedSlice, selection_ranges},
    window::{OPEN_END, close_range, split_axis, window_part, within_limit},
};
use crate::{Error, Result};

/// A conversion of one stored axis to its addresses.
pub(super) struct AxisConversion<'s, B: Backend> {
    /// Address of every slot.
    pub(super) view: std::borrow::Cow<'s, AxisView<B>>,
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
    /// Columns the sequence may reach.
    pub(super) limit: usize,
    /// Whether the token axis belongs to a fixed source.
    pub(super) source_tokens: bool,
    /// Whether the key axis belongs to a fixed source.
    pub(super) source_keys: bool,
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
enum Selected<const D: usize> {
    /// The pass holds none of the selected columns.
    Nothing,
    /// The pass holds selected queries, but none of the selected keys exists yet.
    NoKeys {
        /// Selected shape, with a key extent of zero.
        shape: Vec<usize>,
        /// Place of the selection.
        site: Site,
    },
    /// A nonempty block of the addressed activation.
    Block(
        /// Ranges and place of the block.
        Block<D>,
    ),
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

    /// Restricts an entry's selection to what this pass holds of an activation shaped `shape`.
    ///
    /// A selection of a single pass must lie inside the activation. A selection
    /// of a sequence is cut to the pass's columns and to the keys that exist.
    fn select<const D: usize>(
        &self,
        entry: &Entry<'_, B>,
        shape: [usize; D],
    ) -> Result<Selected<D>> {
        let extent = |dimension: usize| shape.get(dimension).copied().unwrap_or(0);
        let first = if self.source_tokens { 0 } else { self.offset };
        let mut columns = first..first + entry.token.map_or(self.columns, extent);
        let mut slices = Vec::with_capacity(entry.resolved.len());
        let mut missing_keys = None;
        for (index, slice) in entry.resolved.iter().enumerate() {
            let dimension = slice.dimension;
            let is_token = entry.token == Some(dimension);
            let moves = if is_token {
                !self.source_tokens
            } else {
                entry.key == Some(dimension) && !self.source_keys
            };
            let range = if self.sequence && moves {
                if !within_limit(&slice.range, self.limit) {
                    return Err(self.beyond_limit(entry, index));
                }
                let start = if is_token { self.offset } else { 0 };
                match window_part(&slice.range, start, extent(dimension)) {
                    Some(part) => part,
                    None if is_token => return Ok(Selected::Nothing),
                    None => {
                        missing_keys = Some(dimension);
                        0..extent(dimension)
                    }
                }
            } else {
                close_range(&slice.range, extent(dimension))
            };
            if is_token {
                columns = first + range.start..first + range.end;
            }
            slices.push(ResolvedSlice {
                dimension,
                occurrences: slice.occurrences,
                range,
            });
        }
        let ranges = selection_ranges(&shape, &slices)
            .map_err(|index| outside_activation(entry, index, &shape))?;
        let ranges: [Range<usize>; D] = ranges.try_into().map_err(|_| {
            Error::intervention(
                &entry.point.name,
                "selection rank differs from the activation",
            )
        })?;
        let site = Site {
            pass: self.pass,
            columns,
        };
        Ok(match missing_keys {
            Some(dimension) => {
                let mut shape: Vec<usize> =
                    ranges.iter().map(|range| range.end - range.start).collect();
                shape[dimension] = 0;
                Selected::NoKeys { shape, site }
            }
            None => Selected::Block(Block {
                whole: slices.is_empty(),
                ranges,
                site,
            }),
        })
    }

    /// Reports a selection that no pass of the planned sequence can hold.
    fn beyond_limit(&self, entry: &Entry<'_, B>, index: usize) -> Error {
        let (axis, range) = &entry.slices[index];
        Error::intervention(
            &entry.point.name,
            format!(
                "{axis:?} selection {range:?} lies beyond the {} columns this sequence can reach",
                self.limit
            ),
        )
    }

    /// Takes the tokens and keys that one pass holds from a donor covering the whole selection.
    fn donor_part(
        &self,
        entry: &Entry<'_, B>,
        donor: &Saved<B>,
        site: &Site,
        shape: &[usize],
    ) -> Result<Saved<B>> {
        let mut part = donor.clone();
        if !self.sequence || donor.shape.len() != shape.len() {
            return Ok(part);
        }
        let selected = entry.selected_columns();
        let columns = site.columns.start.saturating_sub(selected.start)
            ..site.columns.end.saturating_sub(selected.start);
        let axes = [
            (
                entry.token.filter(|_| !self.source_tokens),
                selected,
                columns,
            ),
            (
                entry.key.filter(|_| !self.source_keys),
                entry.selected(entry.key),
                0..entry.key.map_or(0, |key| shape[key]),
            ),
        ];
        for (dimension, selected, wanted) in axes {
            let Some(dimension) = dimension else {
                continue;
            };
            let [outer, extent, inner] = split_axis(&part.shape, dimension)
                .ok_or_else(|| Error::intervention(&entry.point.name, "donor shape overflows"))?;
            let complete = selected.end == OPEN_END || extent == selected.end - selected.start;
            if !complete || wanted.end > extent {
                return Err(Error::intervention(
                    &entry.point.name,
                    format!(
                        "the replacement has extent {extent} on axis {dimension}, but this pass needs its {wanted:?} and the whole selection is {selected:?}"
                    ),
                ));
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
    let dimension = entry.resolved[index].dimension;
    // Preflight resolves every axis to a declared dimension, so the
    // missing-dimension arm only guards a point emitted at the wrong rank.
    let reason = match shape.get(dimension) {
        Some(extent) => format!(
            "{axis:?} selection {range:?} is outside extent {extent} of the emitted {shape:?} activation"
        ),
        None => format!(
            "{axis:?} selection resolves to dimension {dimension}, which the emitted {shape:?} activation lacks"
        ),
    };
    Error::intervention(&entry.point.name, reason)
}

/// Dtype and device that a replacement must share with the activation.
#[derive(Clone)]
struct Placement<B: Backend> {
    /// Element type of the activation.
    dtype: DType,
    /// Device of the activation.
    device: B::Device,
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
}

impl<B: Backend, const D: usize> Emission<'_, '_, B, D> {
    /// Applies one registered action to the activation.
    ///
    /// Captures and observers read their selection. Edits replace it, then
    /// re-apply validity and the point's `constraint`; every failure names the
    /// point as an intervention error.
    pub(super) fn apply(
        &mut self,
        entry: &mut Entry<'_, B>,
        constraint: &mut impl FnMut(Tensor<B, D>) -> Result<Tensor<B, D>>,
    ) -> Result<()> {
        entry.source = self.frame.source_tokens;
        let place = Placement::<B> {
            dtype: self.stored.dtype(),
            device: self.stored.device(),
        };
        let shape = self.frame.addressed_shape(self.stored.dims());
        let part = |values, probe, shape, site: &Site, entry: &Entry<'_, B>| Part {
            values,
            probe,
            shape,
            columns: entry
                .token
                .filter(|_| !self.frame.source_tokens)
                .map(|_| site.columns.clone()),
            growing_keys: !self.frame.source_keys,
            dtype: place.dtype,
            device: place.device.clone(),
        };
        let block = match self.frame.select(entry, shape)? {
            Selected::Nothing => return Ok(()),
            Selected::NoKeys { shape, site } => {
                let part = part(None, None, shape, &site, entry);
                if let Action::Capture { state, .. } = &mut entry.action {
                    state.record(part);
                }
                return Ok(());
            }
            Selected::Block(block) => block,
        };
        let activation = match &self.addressed {
            Some(activation) => activation.clone(),
            None if self.frame.converts() => {
                let activation = self.frame.expose(self.stored.clone())?;
                self.addressed = Some(activation.clone());
                activation
            }
            None => self.stored.clone(),
        };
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
            Action::Capture { detach, .. } => {
                if *detach || !B::ad_enabled(&place.device) {
                    let values = selected.detach().flatten(0, D - 1);
                    let part = part(Some(values), None, extents.to_vec(), &block.site, entry);
                    if let Action::Capture { state, .. } = &mut entry.action {
                        state.record(part);
                    }
                    return Ok(());
                }
                // The model continues with `a + p` for a zero leaf `p`, whose
                // gradient is the gradient at the activation.
                let elements: usize = extents.iter().product();
                let probe =
                    Tensor::<B, 1>::zeros([elements], (&place.device, place.dtype)).require_grad();
                let probed = selected + probe.clone().reshape(extents);
                let values = probed.clone().flatten(0, D - 1);
                let part = part(
                    Some(values),
                    Some(probe),
                    extents.to_vec(),
                    &block.site,
                    entry,
                );
                if let Action::Capture { state, .. } = &mut entry.action {
                    state.record(part);
                }
                // Adding zero cannot violate validity or the point's invariant.
                return self.replace(block.write(activation, probed));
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
                self.frame
                    .donor_part(entry, &donor, &block.site, &extents)?
            }
        };
        if changed.shape != extents
            || changed.tensor.dtype() != place.dtype
            || changed.tensor.device() != place.device
        {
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
        self.replace(block.write(activation, changed.tensor.reshape(extents)))?;
        self.constrain(entry, &place, constraint)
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

    /// Restores validity and the point's own invariant after an edit.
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
        if tensor.dims() != shape
            || tensor.dtype() != place.dtype
            || tensor.device() != place.device
        {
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
