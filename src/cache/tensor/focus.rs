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
//!
//! Verus checks it in place through `verus/cache.rs`: a focus never leaves its
//! allocation, no mapped row or range lies outside the visible rows, and a
//! spread vector is zero for every row that a step does not see.

use core::ops::Range;

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// A non-empty contiguous range of allocated rows, renumbered from zero.
///
/// Proved as a type invariant: `start + len <= total`, where `total` is the
/// number of allocated rows, and `len > 0` unless there are no rows at all.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowFocus {
    /// First allocated row that is visible.
    start: usize,
    /// Number of visible rows.
    len: usize,
    /// Number of allocated rows.
    total: usize,
}

#[cfg(verus_keep_ghost)]
verus! {

impl RowFocus {
    /// The visible rows are allocated, and there are some if any row is.
    ///
    /// As a type invariant it holds for every focus that exists, so callers
    /// owe the functions below no proof of it.
    #[verifier::type_invariant]
    pub closed spec fn well_formed(&self) -> bool {
        &&& self.start + self.len <= self.total
        &&& self.len > 0 || self.total == 0
    }

    /// First visible row, in allocated numbers.
    pub closed spec fn first(self) -> int {
        self.start as int
    }

    /// Number of visible rows.
    pub closed spec fn visible(self) -> int {
        self.len as int
    }

    /// Number of allocated rows.
    pub closed spec fn allocation(self) -> int {
        self.total as int
    }

    /// A model step under this focus sees the allocated row `row`.
    pub open spec fn shows(self, row: int) -> bool {
        self.first() <= row < self.first() + self.visible()
    }
}

} // verus!

/// Focuses all `total` rows.
///
/// A free function, because Verus cannot attach a contract to an associated
/// function without a receiver; [`RowFocus::all`] wraps it.
///
/// Proved: the focus shows exactly the rows `[0, total)`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(focus =>
    ensures
        focus.allocation() == total,
        forall|row: int| #[trigger] focus.shows(row) <==> 0 <= row < total,
))]
const fn whole_allocation(total: usize) -> RowFocus {
    RowFocus {
        start: 0,
        len: total,
        total,
    }
}

/// Focuses the rows `rows` of `total` allocated ones; see [`RowFocus::narrow`].
///
/// Proved: a focus exists exactly for a non-empty range within the allocation,
/// and then shows exactly its rows.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        result is Some <==> rows.start < rows.end && rows.end <= total,
        result matches Some(focus) ==> {
            &&& focus.allocation() == total
            &&& forall|row: int| #[trigger] focus.shows(row) <==> rows.start <= row < rows.end
        },
))]
const fn part_of_allocation(total: usize, rows: &Range<usize>) -> Option<RowFocus> {
    if rows.start < rows.end && rows.end <= total {
        Some(RowFocus {
            start: rows.start,
            len: rows.end - rows.start,
            total,
        })
    } else {
        None
    }
}

impl RowFocus {
    /// Focuses all `total` rows, the state of every newly created cache.
    pub(crate) const fn all(total: usize) -> Self {
        whole_allocation(total)
    }

    /// Focuses the rows `rows` of `total` allocated ones.
    ///
    /// Returns `None` for an empty range and for one that ends beyond `total`.
    pub(crate) const fn narrow(total: usize, rows: &Range<usize>) -> Option<Self> {
        part_of_allocation(total, rows)
    }

    /// Returns the number of visible rows.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(len => ensures len == self.visible()))]
    pub(crate) const fn len(self) -> usize {
        self.len
    }

    /// Returns the number of allocated rows.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(total => ensures total == self.allocation()))]
    pub(crate) const fn total(self) -> usize {
        self.total
    }

    /// Returns the visible rows as a range of allocated rows.
    ///
    /// Proved: exactly the rows that the focus shows, all of them allocated.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(range =>
        ensures
            range.start == self.first(),
            range.end == self.first() + self.visible(),
            range.end <= self.allocation(),
    ))]
    pub(crate) const fn range(self) -> Range<usize> {
        #[cfg(verus_keep_ghost)]
        proof! {
            use_type_invariant(&self);
        }
        self.start..self.start + self.len
    }

    /// Returns whether every allocated row is visible.
    ///
    /// Proved: comparing the two counts decides it, because the visible rows
    /// are allocated ones.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(all =>
        ensures
            all <==> forall|row: int| 0 <= row < self.allocation() ==> #[trigger] self.shows(row),
    ))]
    pub(crate) const fn is_all(self) -> bool {
        #[cfg(verus_keep_ghost)]
        proof! {
            use_type_invariant(&self);
            if self.len != self.total {
                // Either the first row is hidden or the one after the visible rows.
                let hidden = if self.start > 0 { 0int } else { self.len as int };
                assert(0 <= hidden < self.allocation() && !self.shows(hidden));
            }
        }
        self.len == self.total
    }

    /// Maps a visible row to its allocated row, or `None` when it is not visible.
    ///
    /// Proved: exactly the visible rows are mapped, in order, each to a row
    /// that the focus shows.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(result =>
        ensures
            result is Some <==> row < self.visible(),
            result matches Some(allocated) ==> {
                &&& allocated == self.first() + row
                &&& allocated < self.allocation()
                &&& self.shows(allocated as int)
            },
    ))]
    pub(crate) const fn allocated(self, row: usize) -> Option<usize> {
        #[cfg(verus_keep_ghost)]
        proof! {
            use_type_invariant(&self);
        }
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
    ///
    /// Proved: the range keeps its length, and an operation on it touches only
    /// rows that the focus shows.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(range =>
        requires
            rows.start <= rows.end,
            rows.end <= self.visible(),
        ensures
            range.start == self.first() + rows.start,
            range.end == self.first() + rows.end,
            range.end <= self.allocation(),
            forall|row: int| range.start <= row < range.end ==> #[trigger] self.shows(row),
    ))]
    pub(crate) const fn allocated_range(self, rows: &Range<usize>) -> Range<usize> {
        #[cfg(verus_keep_ghost)]
        proof! {
            use_type_invariant(&self);
        }
        self.start + rows.start..self.start + rows.end
    }

    /// Extends one value per visible row to all allocated rows, with zero elsewhere.
    ///
    /// Requires `values.len() == self.len()`.
    ///
    /// Proved: visible row `b` keeps `values[b]` at its allocated row, and every
    /// row that the focus hides gets zero. So lengths advanced by a spread
    /// vector of token counts change for no other row.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(spread =>
        requires
            values.len() == self.visible(),
        ensures
            spread.len() == self.allocation(),
            forall|row: int| 0 <= row < spread.len() ==> #[trigger] spread[row]
                == (if self.shows(row) { values[row - self.first()] } else { 0 }),
    ))]
    pub(crate) fn spread(self, values: &[usize]) -> Vec<usize> {
        #[cfg(verus_keep_ghost)]
        proof! {
            use_type_invariant(&self);
        }
        // The prover checks this as a precondition.
        #[cfg(not(verus_keep_ghost))]
        debug_assert_eq!(values.len(), self.len);
        let mut spread = vec![0; self.total];
        let mut row = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                row <= self.len,
                values.len() == self.len,
                self.start + self.len <= self.total,
                spread.len() == self.total,
                forall|r: int| 0 <= r < spread.len() ==> #[trigger] spread[r]
                    == (if self.start <= r < self.start + row { values[r - self.start] } else { 0 }),
            decreases self.len - row,
        ))]
        while row < self.len {
            spread[self.start + row] = values[row];
            row += 1;
        }
        spread
    }
}

#[cfg(test)]
#[path = "focus_tests.rs"]
mod tests;
