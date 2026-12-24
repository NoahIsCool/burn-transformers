//! Which adapters every row of a batch uses.

use std::{collections::BTreeMap, sync::Arc};

use crate::{Error, Result};

/// Weights of attached adapters for the rows of a batch.
///
/// Row `b` of the next calls computes `Σ_a w_{a,b} s_a g_a (x_b D_a) U_a`. This
/// table holds the weights `w`: zero unless set, usually one for the adapter that a
/// request asked for. It lives on the host and names adapters, not tensors, so a
/// server can build it when requests join or leave a batch and hand it to
/// [`AdapterTargets::set_row_scales`](super::AdapterTargets::set_row_scales).
///
/// ```
/// use transformers::adapter::RowScales;
///
/// // Three requests: two use an adapter, the last one uses the base model.
/// let mut scales = RowScales::one_each(&[Some("legal"), Some("poetry"), None]);
/// assert_eq!(scales.rows(), 3);
/// assert_eq!(scales.weight(1, "poetry"), 1.0);
/// assert_eq!(scales.weight(2, "poetry"), 0.0);
///
/// // The third request now wants half of an adapter's effect.
/// scales.set(2, "legal", 0.5)?;
/// assert_eq!(scales.weight(2, "legal"), 0.5);
/// # Ok::<(), transformers::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RowScales {
    /// Number of rows of the batch.
    rows: usize,
    /// One weight per row for every adapter that some row mentions.
    weights: BTreeMap<String, Vec<f64>>,
}

impl RowScales {
    /// Creates a table for `rows` rows that use no adapter.
    #[must_use]
    pub const fn new(rows: usize) -> Self {
        Self {
            rows,
            weights: BTreeMap::new(),
        }
    }

    /// Gives every row the adapter named for it, at full strength.
    ///
    /// The number of rows is the length of the list. `None` selects the base model.
    #[must_use]
    pub fn one_each<S: AsRef<str>>(adapters: &[Option<S>]) -> Self {
        let mut scales = Self::new(adapters.len());
        for (row, adapter) in adapters.iter().enumerate() {
            if let Some(adapter) = adapter {
                scales.entry(adapter.as_ref())[row] = 1.0;
            }
        }
        scales
    }

    /// Sets the weight of one adapter in one row.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a row outside the batch and for a weight
    /// that is not finite.
    pub fn set(&mut self, row: usize, adapter: &str, weight: f64) -> Result<()> {
        if row >= self.rows {
            return Err(Error::configuration(
                "adapter.row_scales",
                format!("row {row} is outside a batch of {} rows", self.rows),
            ));
        }
        if !weight.is_finite() {
            return Err(Error::configuration(
                "adapter.row_scales",
                format!("the weight of {adapter} in row {row} must be finite, found {weight}"),
            ));
        }
        self.entry(adapter)[row] = weight;
        Ok(())
    }

    /// Returns the number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the weight of an adapter in a row, zero unless it was set.
    #[must_use]
    pub fn weight(&self, row: usize, adapter: &str) -> f64 {
        self.weights
            .get(adapter)
            .and_then(|weights| weights.get(row))
            .copied()
            .unwrap_or(0.0)
    }

    /// Returns the names of the adapters whose weights were set, in order.
    pub fn adapters(&self) -> impl Iterator<Item = &str> {
        self.weights.keys().map(String::as_str)
    }

    /// Returns the weights of one adapter for all rows.
    pub(super) fn row_weights(&self, adapter: &str) -> Arc<[f64]> {
        match self.weights.get(adapter) {
            Some(weights) => weights.as_slice().into(),
            None => vec![0.0; self.rows].into(),
        }
    }

    /// Returns the row weights of an adapter, zeros at first.
    fn entry(&mut self, adapter: &str) -> &mut Vec<f64> {
        let rows = self.rows;
        self.weights
            .entry(adapter.to_owned())
            .or_insert_with(|| vec![0.0; rows])
    }
}

#[cfg(test)]
#[path = "scales_tests.rs"]
mod tests;
