//! Row-level lifecycle of a recurrent group: fork, copy, clear, and focus.
//!
//! A terminal state is the fold of a row's whole history, so a row copy can
//! move the state after *all* of the source row's tokens or start the
//! destination from the zero state, and nothing in between: the state after
//! the first `n` tokens is gone once token `n + 1` was folded in. This is the
//! rewind rule `recurrent_rewind_is_exact` applied to copies.
//!
//! Sharing works as in the KV groups: a fork clones tensor handles and the
//! first write to either side copies the tensor it touches, and copies inside
//! one group detach the rows they read before they write.

use burn::tensor::{Tensor, backend::Backend};

use crate::cache::retention::recurrent_rewind_is_exact;
use crate::cache::tensor::focus::RowFocus;
use crate::cache::tensor::kv::detached;
use crate::cache::tensor::row_copy::ResolvedCopy;
use crate::operations;

use super::{
    RecurrentLayer, RecurrentStateCache, TensorCacheError, TensorCacheResult,
    assign_convolution_row, assign_matrix_row,
};

/// What one row copy does to a recurrent group, for every layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecurrentRowPlan {
    /// The destination row takes the source row's terminal state.
    Move {
        /// Allocated source row.
        source: usize,
        /// Allocated destination row.
        destination: usize,
    },
    /// The destination row returns to the initial zero state.
    Clear {
        /// Allocated destination row.
        destination: usize,
    },
    /// The destination row already holds the requested state.
    Keep,
}

impl<B: Backend> RecurrentStateCache<B> {
    /// Returns an independent group that shares this group's buffers until either writes.
    ///
    /// The owning state forks only outside a transaction, where the snapshot
    /// buffers hold no reachable proposal.
    pub(crate) fn fork(&self) -> Self {
        debug_assert!(!self.staging_active);
        Self {
            config: self.config,
            spec: self.spec,
            device: self.device.clone(),
            layers: self
                .layers
                .iter()
                .map(|layer| RecurrentLayer {
                    matrix: layer.matrix.clone(),
                    convolution: layer.convolution.clone(),
                    staged_matrix: layer.staged_matrix.clone(),
                    staged_convolution: layer.staged_convolution.clone(),
                })
                .collect(),
            staged_lengths: self.staged_lengths.clone(),
            staging_active: false,
            focus: self.focus,
        }
    }

    /// Lets reads and writes address only the focused rows from now on.
    pub(crate) fn set_focus(&mut self, focus: RowFocus) {
        debug_assert_eq!(focus.total(), self.config.sequence_count());
        debug_assert!(!self.staging_active);
        self.focus = focus;
    }

    /// Checks that rows of `source` have the shape and types of this group's rows.
    pub(crate) fn check_row_source(&self, source: &Self) -> Result<(), &'static str> {
        let (own, other) = (self.spec, source.spec);
        if own.layers() != other.layers() {
            Err("the numbers of recurrent layers differ")
        } else if own.matrix_shape(1) != other.matrix_shape(1) {
            Err("the recurrent matrix shapes differ")
        } else if own.convolution_shape(1) != other.convolution_shape(1) {
            Err("the convolution state shapes differ")
        } else if own.matrix_dtype() != other.matrix_dtype()
            || own.convolution_dtype() != other.convolution_dtype()
        {
            Err("the recurrent state dtypes differ")
        } else if self.device != source.device {
            Err("the devices differ")
        } else {
            Ok(())
        }
    }

    /// Plans every row copy, rejecting prefixes that a terminal state cannot represent.
    ///
    /// # Errors
    ///
    /// Returns an error for a copy of some but not all tokens of a source row.
    pub(crate) fn plan_row_copies(
        copies: &[ResolvedCopy],
    ) -> TensorCacheResult<Vec<RecurrentRowPlan>> {
        copies
            .iter()
            .map(|copy| {
                if !recurrent_rewind_is_exact(copy.source_length, copy.tokens) {
                    return Err(TensorCacheError::RecurrentRowPrefix {
                        row: copy.source,
                        requested: copy.tokens,
                        length: copy.source_length,
                    });
                }
                Ok(if copy.tokens > 0 {
                    RecurrentRowPlan::Move {
                        source: copy.source,
                        destination: copy.destination,
                    }
                } else if copy.replaced_length > 0 {
                    RecurrentRowPlan::Clear {
                        destination: copy.destination,
                    }
                } else {
                    // An empty row already holds the initial state.
                    RecurrentRowPlan::Keep
                })
            })
            .collect()
    }

    /// Applies planned copies from another group; the geometry was checked before.
    pub(crate) fn copy_rows(&mut self, source: &Self, plans: &[RecurrentRowPlan]) {
        let spec = self.spec;
        for (layer, state) in self.layers.iter_mut().zip(&source.layers) {
            let rows = read_rows(state, plans);
            write_rows(layer, rows, spec);
        }
        self.clear_planned(plans);
    }

    /// Applies planned copies between rows of this group, reading every row before writing any.
    pub(crate) fn copy_rows_within(&mut self, plans: &[RecurrentRowPlan]) {
        let spec = self.spec;
        let moved: Vec<RecurrentRowPlan> = plans
            .iter()
            .filter(|plan| {
                !matches!(plan, RecurrentRowPlan::Move { source, destination }
                    if source == destination)
            })
            .copied()
            .collect();
        for layer in &mut self.layers {
            let rows = read_rows(layer, &moved)
                .into_iter()
                .map(|row| RowState {
                    row: row.row,
                    matrix: detached(row.matrix),
                    convolution: detached(row.convolution),
                })
                .collect();
            write_rows(layer, rows, spec);
        }
        self.clear_planned(plans);
    }

    /// Returns one row to the initial zero state in every layer.
    pub(crate) fn clear_row(&mut self, row: usize) {
        let spec = self.spec;
        for layer in &mut self.layers {
            operations::zero_region(
                &mut layer.matrix,
                [
                    row..row + 1,
                    0..spec.state_heads(),
                    0..spec.state_rows(),
                    0..spec.state_columns(),
                ],
            );
            operations::zero_region(
                &mut layer.convolution,
                [
                    row..row + 1,
                    0..spec.convolution_channels(),
                    0..spec.convolution_width(),
                ],
            );
        }
    }

    /// Clears the destination rows of every planned [`RecurrentRowPlan::Clear`].
    fn clear_planned(&mut self, plans: &[RecurrentRowPlan]) {
        for plan in plans {
            if let RecurrentRowPlan::Clear { destination } = plan {
                self.clear_row(*destination);
            }
        }
    }
}

/// One row's terminal state on its way to a destination row.
struct RowState<B: Backend> {
    /// Allocated destination row.
    row: usize,
    /// Matrix state `[1, heads, rows, columns]`.
    matrix: Tensor<B, 4>,
    /// Convolution history `[1, channels, width]`.
    convolution: Tensor<B, 3>,
}

/// Slices every moved row out of one layer.
fn read_rows<B: Backend>(
    layer: &RecurrentLayer<B>,
    plans: &[RecurrentRowPlan],
) -> Vec<RowState<B>> {
    let [_, heads, rows, columns] = layer.matrix.dims();
    let [_, channels, width] = layer.convolution.dims();
    plans
        .iter()
        .filter_map(|plan| match *plan {
            RecurrentRowPlan::Move {
                source,
                destination,
            } => Some(RowState {
                row: destination,
                matrix: layer.matrix.clone().slice([
                    source..source + 1,
                    0..heads,
                    0..rows,
                    0..columns,
                ]),
                convolution: layer.convolution.clone().slice([
                    source..source + 1,
                    0..channels,
                    0..width,
                ]),
            }),
            RecurrentRowPlan::Clear { .. } | RecurrentRowPlan::Keep => None,
        })
        .collect()
}

/// Writes moved rows into one layer.
fn write_rows<B: Backend>(
    layer: &mut RecurrentLayer<B>,
    rows: Vec<RowState<B>>,
    spec: super::RecurrentStateSpec,
) {
    for row in rows {
        assign_matrix_row(&mut layer.matrix, row.row, row.matrix, spec);
        assign_convolution_row(&mut layer.convolution, row.row, row.convolution, spec);
    }
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
