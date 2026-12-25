//! One sequence over several passes: its plan, and the books the engine keeps about it.
//!
//! [`SequencePlan`] says how long a sequence may become and what its cache holds
//! when the first hooked pass starts. Within
//! [`Hooks::run_passes`](super::Hooks::run_passes) each pass then applies the part
//! of every selection it holds, and a capture finally holds what one stateless
//! pass over the whole text would have captured.
//!
//! Padding occupies columns but no cache positions, so the engine records which
//! column every cached token came from. The records serve two purposes:
//!
//! - **Addresses.** An attention key is stored by cache position `p`; an action
//!   addresses it by the column that the records give for `p`.
//! - **Agreement.** Every pass states how many tokens each row has in the cache.
//!   A number that differs from the records means that a pass ran without these
//!   hooks, or that the cache was not empty at the start. Every later address
//!   would then be wrong, so such a pass is refused.

use core::cell::OnceCell;

use burn::tensor::{Int, Tensor, TensorData, backend::Backend};

use super::{
    pass::PassLayout,
    records::{Mismatch, SequenceRecords, open_records},
};
use crate::{Error, Result};

/// One sequence that several passes process from left to right.
///
/// Column `i` is token `i` of the complete text: the prompt's columns (padding
/// included), then one column per generated token. Every pass continues where the
/// previous one ended.
///
/// ```
/// use transformers::intervention::SequencePlan;
///
/// // At most 32 columns, read from the start.
/// let plan = SequencePlan::new(32);
/// // The cache already holds the first ten of them, read without hooks.
/// let continued = SequencePlan::new(32).after(10);
/// # let _ = (plan, continued);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequencePlan {
    /// Largest number of columns, the cached ones included.
    columns: usize,
    /// Columns before the first pass.
    cached: usize,
    /// Row-major `[batch, cached]` mask of those columns, or `None` when each holds a token of every row.
    valid: Option<Vec<bool>>,
}

impl SequencePlan {
    /// Plans at most `columns` columns that start with an empty cache.
    ///
    /// The bound serves to reject selections that no pass can reach before any
    /// computation starts; a sequence may end earlier.
    #[must_use]
    pub const fn new(columns: usize) -> Self {
        Self {
            columns,
            cached: 0,
            valid: None,
        }
    }

    /// Continues a cache that already holds the first `cached` columns, each with a token of every row.
    ///
    /// The hooked passes start at column `cached`. Attention keys of the cached
    /// columns can be selected, but their activations are not computed again:
    /// selecting their tokens is an error, and an action without a token
    /// selection covers the columns from `cached` on.
    #[must_use]
    pub fn after(mut self, cached: usize) -> Self {
        self.cached = cached;
        self.valid = None;
        self
    }

    /// Continues a cache that already holds a padded prompt; see [`Self::after`].
    ///
    /// `valid` is the prompt's row-major `[batch, prompt]` mask, `true` for a token.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] when the mask is empty or not rectangular.
    pub fn after_prompt(mut self, valid: &[bool], batch: usize) -> Result<Self> {
        if batch == 0 || valid.is_empty() || !valid.len().is_multiple_of(batch) {
            return Err(Error::shape(
                "hooks.sequence.prompt",
                format!("a non-empty [{batch}, prompt] mask"),
                format!("{} entries", valid.len()),
            ));
        }
        self.cached = valid.len() / batch;
        self.valid = Some(valid.to_vec());
        Ok(self)
    }
}

/// Progress of a planned sequence.
pub(super) struct Sequence<B: Backend> {
    /// Extent of the sequence and the source column of every cached token.
    records: SequenceRecords,
    /// Device copy of the columns for padded sequences, built when an action first needs it.
    table: OnceCell<ColumnTable<B>>,
}

/// Column of every cache position, on the host and on the device.
struct ColumnTable<B: Backend> {
    /// Row-major `[batch, width]` columns; entries beyond a row's tokens are predictions.
    host: Vec<usize>,
    /// Positions per row.
    width: usize,
    /// The same table on the device.
    device: Tensor<B, 2, Int>,
}

impl<B: Backend> Sequence<B> {
    /// Opens the books of a planned sequence.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] when more columns are cached than planned.
    pub(super) fn open(plan: &SequencePlan) -> Result<Self> {
        // `SequencePlan::after_prompt` has checked that the mask is rectangular and not empty.
        let records = open_records(plan.columns, plan.cached, plan.valid.as_deref());
        let records = records.ok_or_else(|| {
            Error::configuration(
                "hooks.sequence.columns",
                format!(
                    "{} columns are cached already, more than the planned {}",
                    plan.cached, plan.columns
                ),
            )
        })?;
        Ok(Self {
            records,
            table: OnceCell::new(),
        })
    }

    /// Returns the largest number of columns.
    pub(super) fn limit(&self) -> usize {
        self.records.limit()
    }

    /// Returns the first column that hooked passes process.
    pub(super) fn start(&self) -> usize {
        self.records.start()
    }

    /// Returns the number of columns before the executing or next pass.
    pub(super) fn offset(&self) -> usize {
        self.records.offset()
    }

    /// Checks that a pass continues this sequence, and records its tokens.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for more columns than planned, another
    /// batch size, or a cache that does not hold exactly the recorded tokens.
    pub(super) fn begin(&mut self, layout: &PassLayout<B>) -> Result<()> {
        let (lengths, columns) = (layout.lengths(), layout.columns());
        match self.records.begin(lengths, columns, layout.grid()) {
            None => {}
            Some(Mismatch::Reach) => return Err(self.beyond_plan(columns)),
            Some(Mismatch::NoRows) => {
                return Err(Error::configuration(
                    "hooks.sequence.batch",
                    "a pass needs at least one row",
                ));
            }
            Some(Mismatch::Rows { known }) => {
                return Err(Error::configuration(
                    "hooks.sequence.batch",
                    format!(
                        "a pass of {} rows cannot continue a sequence of {known}",
                        lengths.len()
                    ),
                ));
            }
            Some(Mismatch::Tokens { row, cached, known }) => {
                return Err(self.foreign_tokens(row, cached, known));
            }
        }
        let outdated =
            |table: &ColumnTable<B>| !self.records.still_lists(lengths, &table.host, table.width);
        if self.table.get().is_some_and(outdated) {
            let _outdated = self.table.take();
        }
        Ok(())
    }

    /// Explains a cache whose tokens differ from the recorded ones.
    fn foreign_tokens(&self, row: usize, cached: usize, known: usize) -> Error {
        let reason = if self.offset() == self.start() {
            format!(
                "the cache holds {cached} tokens of row {row} before the first hooked pass, but the plan says {known}; declare a cached prompt with SequencePlan::after or SequencePlan::after_prompt"
            )
        } else {
            format!(
                "the cache holds {cached} tokens of row {row}, but the hooked passes of this sequence account for {known}; every pass between them must use the same hooks"
            )
        };
        Error::configuration("hooks.sequence.cache", reason)
    }

    /// Moves past `columns` columns: those of a finished pass, or padding that no pass processes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for more columns than planned.
    pub(super) fn advance(&mut self, columns: usize) -> Result<()> {
        if self.records.advance(columns) {
            Ok(())
        } else {
            Err(self.beyond_plan(columns))
        }
    }

    /// Reports `columns` more columns than the plan has left.
    fn beyond_plan(&self, columns: usize) -> Error {
        Error::configuration(
            "hooks.sequence.columns",
            format!(
                "a pass of {columns} columns after {} exceeds the planned {}",
                self.offset(),
                self.limit()
            ),
        )
    }

    /// Returns the `[batch, positions]` column of every cache position, or `None` where they agree.
    ///
    /// Positions that no token has yet hold arbitrary columns. The table is
    /// uploaded with room for later tokens, so an ordinary generation uploads it
    /// only when its length doubles.
    pub(super) fn key_columns(&self, device: &B::Device) -> Option<&Tensor<B, 2, Int>> {
        if !self.records.is_shifted() {
            return None;
        }
        let table = self.table.get_or_init(|| {
            let longest = self.records.longest();
            let width = longest
                .checked_next_power_of_two()
                .unwrap_or(longest)
                .max(32);
            let host = self.records.table(width);
            let columns = host
                .iter()
                .map(|&column| i64::try_from(column).unwrap_or(i64::MAX))
                .collect::<Vec<_>>();
            let shape = [self.records.rows(), width];
            ColumnTable {
                device: Tensor::from_data(TensorData::new(columns, shape), device),
                host,
                width,
            }
        });
        Some(&table.device)
    }
}

#[cfg(test)]
#[path = "sequence_tests.rs"]
mod tests;
