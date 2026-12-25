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
    window::{RowColumns, column_table},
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
    /// Largest number of columns.
    limit: usize,
    /// First column that hooked passes process.
    start: usize,
    /// Columns before the executing or next pass.
    offset: usize,
    /// Source columns of every row's cached tokens; empty until the batch size is known.
    rows: Vec<RowColumns>,
    /// Device copy of `rows` for padded sequences, built when an action first needs it.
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
        if plan.cached > plan.columns {
            return Err(Error::configuration(
                "hooks.sequence.columns",
                format!(
                    "{} columns are cached already, more than the planned {}",
                    plan.cached, plan.columns
                ),
            ));
        }
        let mut rows = Vec::new();
        if let Some(valid) = &plan.valid {
            for row in valid.chunks(plan.cached) {
                let slots = row
                    .iter()
                    .enumerate()
                    .map(|(column, &valid)| valid.then_some(column))
                    .collect::<Vec<_>>();
                let mut columns = RowColumns::default();
                columns.extend_slots(0, &slots);
                rows.push(columns);
            }
        }
        Ok(Self {
            limit: plan.columns,
            start: plan.cached,
            offset: plan.cached,
            rows,
            table: OnceCell::new(),
        })
    }

    /// Returns the largest number of columns.
    pub(super) const fn limit(&self) -> usize {
        self.limit
    }

    /// Returns the first column that hooked passes process.
    pub(super) const fn start(&self) -> usize {
        self.start
    }

    /// Returns the number of columns before the executing or next pass.
    pub(super) const fn offset(&self) -> usize {
        self.offset
    }

    /// Checks that a pass continues this sequence, and records its tokens.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for more columns than planned, another
    /// batch size, or a cache that does not hold exactly the recorded tokens.
    pub(super) fn begin(&mut self, layout: &PassLayout<B>) -> Result<()> {
        self.check_reach(layout.columns())?;
        let lengths = layout.lengths();
        if lengths.is_empty() {
            return Err(Error::configuration(
                "hooks.sequence.batch",
                "a pass needs at least one row",
            ));
        }
        if self.rows.is_empty() {
            let mut cached = RowColumns::default();
            cached.extend_dense(0, self.start);
            self.rows = vec![cached; lengths.len()];
        }
        if self.rows.len() != lengths.len() {
            return Err(Error::configuration(
                "hooks.sequence.batch",
                format!(
                    "a pass of {} rows cannot continue a sequence of {}",
                    lengths.len(),
                    self.rows.len()
                ),
            ));
        }
        let known = self.rows.iter().map(RowColumns::len);
        if let Some((row, (&cached, known))) = lengths
            .iter()
            .zip(known)
            .enumerate()
            .find(|(_, (cached, known))| *cached != known)
        {
            return Err(self.foreign_tokens(row, cached, known));
        }
        for (row, columns) in self.rows.iter_mut().enumerate() {
            match layout.row_slots(row) {
                Some(slots) => columns.extend_slots(self.offset, slots),
                None => columns.extend_dense(self.offset, layout.columns()),
            }
        }
        let confirmed = self.table.get().is_none_or(|table| {
            let rows = self.rows.iter().zip(table.host.chunks(table.width));
            rows.zip(lengths)
                .all(|((columns, table), &previous)| columns.agrees_from(previous, table))
        });
        if !confirmed {
            let _outdated = self.table.take();
        }
        Ok(())
    }

    /// Explains a cache whose tokens differ from the recorded ones.
    fn foreign_tokens(&self, row: usize, cached: usize, known: usize) -> Error {
        let reason = if self.offset == self.start {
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
        self.check_reach(columns)?;
        self.offset += columns;
        Ok(())
    }

    /// Requires that `columns` more columns stay inside the plan.
    fn check_reach(&self, columns: usize) -> Result<()> {
        if columns > self.limit - self.offset {
            return Err(Error::configuration(
                "hooks.sequence.columns",
                format!(
                    "a pass of {columns} columns after {} exceeds the planned {}",
                    self.offset, self.limit
                ),
            ));
        }
        Ok(())
    }

    /// Returns the `[batch, positions]` column of every cache position, or `None` where they agree.
    ///
    /// Positions that no token has yet hold arbitrary columns. The table is
    /// uploaded with room for later tokens, so an ordinary generation uploads it
    /// only when its length doubles.
    pub(super) fn key_columns(&self, device: &B::Device) -> Option<&Tensor<B, 2, Int>> {
        if !self.rows.iter().any(RowColumns::is_shifted) {
            return None;
        }
        let table = self.table.get_or_init(|| {
            let longest = self.rows.iter().map(RowColumns::len).max().unwrap_or(0);
            let width = longest
                .checked_next_power_of_two()
                .unwrap_or(longest)
                .max(32);
            // The executing pass has recorded its tokens, but `offset` is still its first column.
            let next = self.rows.iter().filter_map(RowColumns::last).max();
            let host = column_table(&self.rows, next.map_or(0, |last| last + 1), width);
            let columns = host
                .iter()
                .map(|&column| i64::try_from(column).unwrap_or(i64::MAX))
                .collect::<Vec<_>>();
            let shape = [self.rows.len(), width];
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
