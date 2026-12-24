//! Row focus: which contiguous rows of an allocation a model step sees.
//!
//! A decode state preallocates `R` rows, but a serving engine rarely has all
//! of them busy, and one row may read a long prompt chunk while the others
//! decode one token each. A model call computes a rectangle of
//! `rows × longest row` tokens, so running every call over all `R` rows would
//! spend most of the work on padding. A [`RowFocus`] narrows the state to the
//! rows `[start, start + len)` for the next calls: every step operation then
//! numbers its rows `0..len`, exactly as on a separate state of `len` rows,
//! while the tensors stay where they are.
//!
//! ```text
//! focused row b   ->   allocated row start + b,   0 <= b < len
//! ```
//!
//! This module holds only that index mapping. The cache groups apply it to
//! the batch axis of their tensors, and the decode state to its length
//! vectors.

use core::ops::Range;

/// A non-empty contiguous range of allocated rows, renumbered from zero.
///
/// Invariant: `len > 0` and `start + len <= total`, where `total` is the
/// number of allocated rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowFocus {
    /// First allocated row that is visible.
    start: usize,
    /// Number of visible rows.
    len: usize,
    /// Number of allocated rows.
    total: usize,
}

impl RowFocus {
    /// Focuses all `total` rows, the state of every newly created cache.
    pub(crate) const fn all(total: usize) -> Self {
        Self {
            start: 0,
            len: total,
            total,
        }
    }

    /// Focuses the rows `rows` of `total` allocated ones.
    ///
    /// Returns `None` for an empty range and for one that ends beyond `total`.
    pub(crate) const fn narrow(total: usize, rows: &Range<usize>) -> Option<Self> {
        if rows.start < rows.end && rows.end <= total {
            Some(Self {
                start: rows.start,
                len: rows.end - rows.start,
                total,
            })
        } else {
            None
        }
    }

    /// Returns the number of visible rows.
    pub(crate) const fn len(self) -> usize {
        self.len
    }

    /// Returns the number of allocated rows.
    pub(crate) const fn total(self) -> usize {
        self.total
    }

    /// Returns the visible rows as a range of allocated rows.
    pub(crate) const fn range(self) -> Range<usize> {
        self.start..self.start + self.len
    }

    /// Returns whether every allocated row is visible.
    pub(crate) const fn is_all(self) -> bool {
        self.len == self.total
    }

    /// Maps a visible row to its allocated row, or `None` when it is not visible.
    pub(crate) const fn allocated(self, row: usize) -> Option<usize> {
        if row < self.len {
            Some(self.start + row)
        } else {
            None
        }
    }

    /// Maps a range of visible rows to allocated rows.
    ///
    /// Requires `rows.end <= self.len()`, which every row run planned over a
    /// validated visible batch satisfies.
    pub(crate) const fn allocated_range(self, rows: &Range<usize>) -> Range<usize> {
        self.start + rows.start..self.start + rows.end
    }

    /// Extends one value per visible row to all allocated rows, with zero elsewhere.
    ///
    /// Requires `values.len() == self.len()`.
    pub(crate) fn spread(self, values: &[usize]) -> Vec<usize> {
        let mut spread = vec![0; self.total];
        spread[self.range()].copy_from_slice(values);
        spread
    }
}

#[cfg(test)]
#[path = "focus_tests.rs"]
mod tests;
