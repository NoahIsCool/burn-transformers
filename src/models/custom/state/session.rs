//! Rows of modular decode states as sessions: copy, clear, focus, save, load.
//!
//! A [`ModularDecodeState`] row is its token and position history, from which
//! every step recomputes the model. Copying the first `n` slots of a row is
//! therefore exact for every prefix and every model composition, whatever
//! mixers it contains, and the lengths follow the same planner as the tensor
//! caches ([`resolve_copies`]).
//!
//! # File contents
//!
//! For every row `b` with `L_b > 0` tokens, `tokens.<b>` and `positions.<b>`
//! hold its history as `[L_b]` 64-bit integers. A file is untrusted: the
//! batch size, capacity, vocabulary, and position range must be those of the
//! receiving state, and every token and position must lie in its range, since
//! an embedding table is indexed with them later.

use std::{
    io::{Read, Seek, Write},
    path::Path,
};

use burn::tensor::{DType, Int, Tensor, TensorData, backend::Backend};
use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    cache::{
        ResolvedCopy, RowCopy, RowFocus, SequenceLengths, StateFileError, TensorCacheError,
        host_data, lengths_after_copies, resolve_copies,
        state_file::{
            StateFile, StateFileResult, StoredTensor, header_limit, load_from_path,
            require_equal_geometry, save_atomically, write_state_file,
        },
    },
};

use super::ModularDecodeState;

/// Name of this state type in the file's description.
const KIND: &str = "modular-decode-state";

/// Everything a receiving state needs to know about a saved one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HistoryDescription {
    /// Allocation and value ranges that both states must share.
    geometry: HistoryGeometry,
    /// Committed tokens of each row.
    lengths: Vec<usize>,
}

/// Allocation of a history and the ranges of its values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HistoryGeometry {
    /// Allocated rows.
    rows: usize,
    /// Tokens each row can hold.
    capacity: usize,
    /// Number of token IDs of the model.
    vocabulary: usize,
    /// Number of positions of the model.
    positions: usize,
}

impl<B: Backend> ModularDecodeState<B> {
    /// Returns an independent copy that shares both histories until either side writes.
    pub(super) fn forked(&self) -> Result<Self> {
        self.ensure_all_rows("fork the state")?;
        Ok(Self {
            metadata: SequenceLengths::from_lengths(
                self.metadata.config(),
                self.metadata.lengths(),
            )
            .map_err(TensorCacheError::from)?,
            tokens: self.tokens.clone(),
            positions: self.positions.clone(),
            allocated_integer_elements: self.allocated_integer_elements,
            model_spec: self.model_spec.clone(),
            purpose: self.purpose,
            device: self.device.clone(),
            focus: self.focus,
        })
    }

    /// Replaces rows by rows, or prefixes of rows, of a state of the same model.
    pub(super) fn copy_history(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()> {
        source.ensure_all_rows("copy rows out of the state")?;
        source.validate_model(&self.model_spec, self.purpose)?;
        if source.device != self.device {
            return Err(Error::Cache(
                "custom rows can only be copied between states on one device".into(),
            ));
        }
        let (tokens, positions) = (source.tokens.clone(), source.positions.clone());
        let lengths = source.metadata.lengths().to_vec();
        self.replace_rows(&tokens, &positions, &lengths, copies)
    }

    /// Replaces rows by other rows, or prefixes of rows, of this state, all at once.
    pub(super) fn copy_history_within(&mut self, copies: &[RowCopy]) -> Result<()> {
        // These handles keep the old contents while the rows are written.
        let (tokens, positions) = (self.tokens.clone(), self.positions.clone());
        let lengths = self.metadata.lengths().to_vec();
        self.replace_rows(&tokens, &positions, &lengths, copies)
    }

    /// Copies planned prefixes out of the given histories and publishes the new lengths.
    fn replace_rows(
        &mut self,
        tokens: &Tensor<B, 2, Int>,
        positions: &Tensor<B, 2, Int>,
        lengths: &[usize],
        copies: &[RowCopy],
    ) -> Result<()> {
        self.ensure_all_rows("copy rows into the state")?;
        let own = self.metadata.lengths();
        let copies = resolve_copies(copies, lengths, own, self.metadata.config().capacity())?;
        let next = self
            .metadata
            .plan_replace(&lengths_after_copies(own, &copies), "copy rows")
            .map_err(TensorCacheError::from)?;
        self.tokens = copied(&self.tokens, tokens, &copies);
        self.positions = copied(&self.positions, positions, &copies);
        self.metadata.publish(next);
        Ok(())
    }

    /// Empties rows and zeroes the slots they used.
    pub(super) fn clear_history(&mut self, rows: &[usize]) -> Result<()> {
        // Emptying a row is copying none of its own tokens to it.
        let mut distinct = rows.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        let copies: Vec<RowCopy> = distinct
            .into_iter()
            .map(|row| RowCopy::prefix(row, row, 0))
            .collect();
        self.copy_history_within(&copies)
    }

    /// Returns `min(limit, length)`: every prefix of a history can be copied.
    pub(super) fn history_prefix(&self, row: usize, limit: usize) -> Result<usize> {
        let lengths = self.focused_lengths();
        lengths
            .get(row)
            .map(|&length| length.min(limit))
            .ok_or_else(|| {
                TensorCacheError::SequenceOutOfBounds {
                    sequence: row,
                    batch_size: lengths.len(),
                }
                .into()
            })
    }

    /// Narrows or widens the rows that model calls see.
    pub(super) fn focus(&mut self, rows: core::ops::Range<usize>) -> Result<()> {
        let total = self.focus.total();
        self.focus = RowFocus::narrow(total, &rows).ok_or(TensorCacheError::InvalidFocus {
            start: rows.start,
            end: rows.end,
            rows: total,
        })?;
        Ok(())
    }

    /// Returns the committed lengths of the focused rows.
    pub(super) fn focused_lengths(&self) -> &[usize] {
        &self.metadata.lengths()[self.focus.range()]
    }

    /// Rejects operations on the whole state while only some rows are focused.
    pub(super) fn ensure_all_rows(&self, operation: &'static str) -> Result<()> {
        if self.focus.is_all() {
            return Ok(());
        }
        let rows = self.focus.range();
        Err(TensorCacheError::RowsFocused {
            operation,
            start: rows.start,
            end: rows.end,
            rows: self.focus.total(),
        }
        .into())
    }

    /// Saves every row's history to `path`.
    pub(super) fn save_file(&self, path: &Path, identity: &str) -> Result<()> {
        self.ensure_all_rows("save the state")?;
        save_atomically(path, |writer| self.write_file(writer, identity)).map_err(Into::into)
    }

    /// Restores every row's history from `path`; on error the state is unchanged.
    pub(super) fn load_file(&mut self, path: &Path, identity: &str) -> Result<()> {
        self.ensure_all_rows("load the state")?;
        load_from_path(path, |file| self.read_file(file, identity)).map_err(Into::into)
    }

    /// Writes the bytes of a state file.
    fn write_file(&self, writer: impl Write, identity: &str) -> StateFileResult<()> {
        let described = HistoryDescription {
            geometry: self.geometry(),
            lengths: self.metadata.lengths().to_vec(),
        };
        let planned = plan_tensors(&described.lengths);
        let tensors: Vec<StoredTensor> = planned.iter().map(|(t, ..)| t.clone()).collect();
        write_state_file(writer, KIND, identity, &described, &tensors, |index| {
            let (tensor, history, row, length) = &planned[index];
            let values = match history {
                History::Tokens => &self.tokens,
                History::Positions => &self.positions,
            };
            let row = values.clone().slice([*row..row + 1, 0..*length]);
            let data = host_data(tensor, row.reshape([*length]))?;
            Ok(data.convert::<i64>())
        })
    }

    /// Loads the bytes of a state file; on error the state is unchanged.
    fn read_file(&mut self, reader: impl Read + Seek, identity: &str) -> StateFileResult<()> {
        let rows = self.focus.total();
        let limit = header_limit(2 * rows, rows, 1);
        let mut file = StateFile::open(reader, KIND, identity, limit)?;
        let described: HistoryDescription = file.description()?;
        let geometry = self.geometry();
        require_equal_geometry(&geometry, &described.geometry)?;
        let next = self
            .metadata
            .plan_replace(&described.lengths, "load the state")
            .map_err(|error| StateFileError::malformed(format!("invalid lengths: {error}")))?;
        let planned = plan_tensors(&described.lengths);
        let tensors: Vec<StoredTensor> = planned.iter().map(|(t, ..)| t.clone()).collect();
        file.expect_exactly(&tensors)?;
        // The state holds this many elements itself, so the product fits.
        let mut tokens = vec![0_i64; rows * geometry.capacity];
        let mut positions = tokens.clone();
        for (tensor, history, row, length) in &planned {
            let (values, bound) = match history {
                History::Tokens => (&mut tokens, geometry.vocabulary),
                History::Positions => (&mut positions, geometry.positions),
            };
            let start = row * geometry.capacity;
            values[start..start + length].copy_from_slice(&values_below(
                tensor,
                &file.read(tensor)?,
                bound,
            )?);
        }
        let upload = |values| {
            let data = TensorData::new(values, [rows, geometry.capacity]);
            Tensor::from_data(data, &self.device)
        };
        (self.tokens, self.positions) = (upload(tokens), upload(positions));
        self.metadata.publish(next);
        Ok(())
    }

    /// Describes this state's allocation and the ranges of its values.
    fn geometry(&self) -> HistoryGeometry {
        HistoryGeometry {
            rows: self.focus.total(),
            capacity: self.metadata.config().capacity(),
            vocabulary: self.model_spec.vocabulary_size,
            positions: self.model_spec.max_position_embeddings,
        }
    }
}

/// Which history a stored tensor belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum History {
    /// Token IDs.
    Tokens,
    /// Absolute positions.
    Positions,
}

/// Lists the stored tensors with their history, row, and length, for every row with tokens.
fn plan_tensors(lengths: &[usize]) -> Vec<(StoredTensor, History, usize, usize)> {
    let used = lengths.iter().copied().enumerate();
    used.filter(|&(_, length)| length > 0)
        .flat_map(|(row, length)| {
            [
                ("tokens", History::Tokens),
                ("positions", History::Positions),
            ]
            .map(|(name, history)| {
                let tensor = StoredTensor::new(format!("{name}.{row}"), DType::I64, vec![length]);
                (tensor, history, row, length)
            })
        })
        .collect()
}

/// Returns the stored values, each of which must lie in `0..bound`.
fn values_below(
    tensor: &StoredTensor,
    data: &TensorData,
    bound: usize,
) -> StateFileResult<Vec<i64>> {
    let within = |&value: &i64| usize::try_from(value).is_ok_and(|value| value < bound);
    match data.to_vec::<i64>() {
        Ok(values) if values.iter().all(within) => Ok(values),
        _ => Err(StateFileError::malformed(format!(
            "tensor `{}` holds values outside 0..{bound}",
            tensor.name()
        ))),
    }
}

/// Returns `target` with the planned prefixes of `source` copied and leftover slots zeroed.
fn copied<B: Backend>(
    target: &Tensor<B, 2, Int>,
    source: &Tensor<B, 2, Int>,
    copies: &[ResolvedCopy],
) -> Tensor<B, 2, Int> {
    let mut rows = target.clone();
    for copy in copies {
        let to = copy.destination..copy.destination + 1;
        if copy.tokens > 0 {
            let prefix = source
                .clone()
                .slice([copy.source..copy.source + 1, 0..copy.tokens]);
            rows = rows.slice_assign([to.clone(), 0..copy.tokens], prefix);
        }
        if copy.tokens < copy.replaced_length {
            let stale = copy.tokens..copy.replaced_length;
            let zeros = Tensor::zeros([1, stale.len()], &target.device());
            rows = rows.slice_assign([to, stale], zeros);
        }
    }
    rows
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
