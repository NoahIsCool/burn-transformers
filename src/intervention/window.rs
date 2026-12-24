//! Pure index arithmetic for sequences that several passes process piece by piece.
//!
//! A generation processes one sequence of `T` columns in passes: pass `i` holds
//! the columns `[o_i, o_i + S_i)`. A hook selects columns of the whole sequence,
//! so every pass applies only the part of a selection it holds, and a capture is
//! assembled afterwards from the parts of all passes. This module holds that
//! arithmetic on integers, free of Burn types, so it can be proven on its own.
//!
//! # Definitions
//!
//! With a selection `[a, b)` and a pass window `[o, o + S)`:
//!
//! ```text
//! part(i)   = [a, b) ∩ [o, o + S) − o              what one pass applies
//! joined    = [a, min(b, T))                       what a capture finally holds
//! gap       = columns of `joined` in no pass       skipped padding; reads zero
//! ```
//!
//! An open-ended selection has `b = usize::MAX` ([`OPEN_END`]): it ends where
//! the sequence ends.
//!
//! The cache omits padding, so the token at cache position `p` of row `b` may
//! have come from a later column. [`RowColumns`] records that column for every
//! token a pass adds, and [`column_table`] lists the records of all rows for
//! the device.

use core::ops::Range;

/// End of an open-ended selection, which extends to the end of the sequence.
pub(crate) const OPEN_END: usize = usize::MAX;

/// Returns the part of `selected` inside the window `offset..offset + extent`.
///
/// The result is relative to the window: index `i < extent` lies in it exactly
/// when `selected.start <= offset + i < selected.end` over the integers. `None`
/// means that the window holds no selected position. No addition is performed,
/// so no operand can overflow.
pub(crate) fn window_part(
    selected: &Range<usize>,
    offset: usize,
    extent: usize,
) -> Option<Range<usize>> {
    if selected.end <= offset {
        return None;
    }
    let last = if selected.end - offset < extent {
        selected.end - offset
    } else {
        extent
    };
    let first = selected.start.saturating_sub(offset);
    if first < last {
        Some(first..last)
    } else {
        None
    }
}

/// Ends an open-ended range at `extent`; closed ranges are returned unchanged.
///
/// An open range that starts at or beyond `extent` becomes empty or reversed,
/// which the selection check rejects like any other range outside its extent.
pub(crate) fn close_range(range: &Range<usize>, extent: usize) -> Range<usize> {
    if range.end == OPEN_END {
        range.start..extent
    } else {
        range.start..range.end
    }
}

/// Whether a sequence of at most `limit` columns can hold the selection.
///
/// A closed selection must end by `limit`. An open one may start at `limit`
/// itself: "every token from here on" is then empty, not a mistake, like the
/// generated tokens that a generation of one token reads back.
pub(crate) fn is_plannable(range: &Range<usize>, limit: usize) -> bool {
    if range.end == OPEN_END {
        range.start <= limit
    } else {
        range.start < range.end && range.end <= limit
    }
}

/// Whether the pass `offset..offset + columns` must compute a selection of tokens and keys.
///
/// It must when it holds a selected token and the first selected key exists by
/// its end: a query cannot attend to a key of a later column, so an earlier pass
/// has only zeros to offer.
///
/// With `unseen`, no pass has shown the shape of the selected activation yet.
/// The pass that holds the last column of a closed token selection must then
/// compute it for its shape alone, and so must every later pass, in case that
/// column was padding that no pass processed.
pub(crate) fn is_due(
    tokens: &Range<usize>,
    keys: &Range<usize>,
    offset: usize,
    columns: usize,
    unseen: bool,
) -> bool {
    let end = offset.saturating_add(columns);
    (keys.start < end && window_part(tokens, offset, columns).is_some())
        || (unseen && tokens.end <= end && tokens.end != OPEN_END)
}

/// Returns the columns a finished capture holds, or `None` if the sequence ended before them.
///
/// `total` is the number of processed columns. A closed selection is available
/// only as a whole; an open one ends at `total`.
pub(crate) fn joined_columns(selected: &Range<usize>, total: usize) -> Option<Range<usize>> {
    let end = if selected.end == OPEN_END {
        total
    } else {
        selected.end
    };
    if selected.start < end && end <= total {
        Some(selected.start..end)
    } else {
        None
    }
}

/// One step of joining the parts of a capture along the column axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JoinStep {
    /// `columns` columns that no pass processed; they read zero.
    Gap {
        /// Number of missing columns.
        columns: usize,
    },
    /// The part with this index, as recorded.
    Part {
        /// Index into the recorded parts.
        index: usize,
    },
}

/// Orders recorded parts and the gaps between them so that they cover `joined` exactly.
///
/// `parts[i]` are the absolute columns of part `i`, in recording order. Parts must
/// be disjoint and increasing and lie inside `joined`; otherwise the result is
/// `None`. The returned steps cover `joined.start..joined.end` from left to right:
/// every part once, and one gap for every maximal run of columns in no part.
pub(crate) fn join_steps(joined: &Range<usize>, parts: &[Range<usize>]) -> Option<Vec<JoinStep>> {
    let mut steps = Vec::new();
    let mut next = joined.start;
    let mut index = 0;
    while index < parts.len() {
        let part = &parts[index];
        if part.start < next || part.end <= part.start || part.end > joined.end {
            return None;
        }
        if part.start > next {
            steps.push(JoinStep::Gap {
                columns: part.start - next,
            });
        }
        steps.push(JoinStep::Part { index });
        next = part.end;
        index += 1;
    }
    if next > joined.end {
        return None;
    }
    if next < joined.end {
        steps.push(JoinStep::Gap {
            columns: joined.end - next,
        });
    }
    Some(steps)
}

/// Splits a shape around dimension `dimension`: `[outer, extent, inner]`.
///
/// `outer` is the product of the dimensions before it and `inner` the product of
/// those after it, so a row-major tensor of `shape` has the same element order as
/// `[outer, extent, inner]`. Returns `None` for a dimension outside the shape or
/// an unrepresentable product.
pub(crate) fn split_axis(shape: &[usize], dimension: usize) -> Option<[usize; 3]> {
    if dimension >= shape.len() {
        return None;
    }
    let outer = product(shape, 0, dimension)?;
    let inner = product(shape, dimension + 1, shape.len())?;
    Some([outer, shape[dimension], inner])
}

/// Multiplies `shape[start..end]`, or returns `None` on overflow.
fn product(shape: &[usize], start: usize, end: usize) -> Option<usize> {
    let mut total: usize = 1;
    let mut index = start;
    while index < end {
        total = total.checked_mul(shape[index])?;
        index += 1;
    }
    Some(total)
}

/// The sequence columns of one row's cached tokens, oldest first.
///
/// Entry `p` is the column whose token has cache position `p`. The columns
/// increase strictly, because every pass appends later columns than the previous
/// one, in order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RowColumns {
    /// Column of every cache position.
    columns: Vec<usize>,
    /// Whether an entry differs from its cache position.
    shifted: bool,
}

impl RowColumns {
    /// Returns the number of cached tokens.
    pub(crate) fn len(&self) -> usize {
        self.columns.len()
    }

    /// Returns the column of the newest token.
    pub(crate) fn last(&self) -> Option<usize> {
        if self.columns.is_empty() {
            None
        } else {
            Some(self.columns[self.columns.len() - 1])
        }
    }

    /// Whether some token's cache position is not its column.
    pub(crate) fn is_shifted(&self) -> bool {
        self.shifted
    }

    /// Records a token of `column` at the next cache position.
    pub(crate) fn push(&mut self, column: usize) {
        if column != self.columns.len() {
            self.shifted = true;
        }
        self.columns.push(column);
    }

    /// Records the tokens of columns `offset..offset + count`, one per column.
    ///
    /// The caller has checked that `offset + count` is representable.
    pub(crate) fn extend_dense(&mut self, offset: usize, count: usize) {
        let mut index = 0;
        while index < count {
            self.push(offset + index);
            index += 1;
        }
    }

    /// Records one token per occupied slot; slot `s` with column `c` holds sequence column `offset + c`.
    ///
    /// The caller has checked the slots with [`misplaced_slot`] and that the
    /// pass ends at a representable column.
    pub(crate) fn extend_slots(&mut self, offset: usize, slots: &[Option<usize>]) {
        let mut index = 0;
        while index < slots.len() {
            if let Some(column) = slots[index] {
                self.push(offset + column);
            }
            index += 1;
        }
    }

    /// Whether `table[p]` is the recorded column for every cache position `p >= start`.
    ///
    /// `table` lists the columns of one row by cache position.
    pub(crate) fn agrees_from(&self, start: usize, table: &[usize]) -> bool {
        if self.columns.len() > table.len() {
            return false;
        }
        let mut index = start;
        while index < self.columns.len() {
            if self.columns[index] != table[index] {
                return false;
            }
            index += 1;
        }
        true
    }

    /// Appends `width` table entries of this row: its records, then a prediction.
    ///
    /// The prediction assumes that the row continues with one token per column
    /// from column `next` on, as a generation does. `width` must not be smaller
    /// than the number of records. Predicted columns saturate at `usize::MAX`.
    fn write_table(&self, next: usize, width: usize, table: &mut Vec<usize>) {
        let known = self.columns.len();
        let mut position = 0;
        while position < width {
            table.push(if position < known {
                self.columns[position]
            } else {
                next.saturating_add(position - known)
            });
            position += 1;
        }
    }
}

/// Lists the column of every cache position below `width`, row by row.
///
/// The result is row-major `[rows, width]`. Entries beyond a row's cached tokens
/// predict that the row continues at column `next` with one token per column;
/// they are used only after [`RowColumns::agrees_from`] has confirmed them.
pub(crate) fn column_table(rows: &[RowColumns], next: usize, width: usize) -> Vec<usize> {
    let mut table = Vec::new();
    let mut row = 0;
    while row < rows.len() {
        rows[row].write_table(next, width, &mut table);
        row += 1;
    }
    table
}

/// Returns the first occupied slot whose column is outside the pass or not after the previous one.
///
/// Cache positions follow slot order, so the occupied slots of a row must name
/// strictly increasing columns below `columns`.
pub(crate) fn misplaced_slot(slots: &[Option<usize>], columns: usize) -> Option<usize> {
    let mut next = 0;
    let mut index = 0;
    while index < slots.len() {
        if let Some(column) = slots[index] {
            if column < next || column >= columns {
                return Some(index);
            }
            next = column + 1;
        }
        index += 1;
    }
    None
}

/// Counts the occupied slots of a row.
pub(crate) fn occupied_slots(slots: &[Option<usize>]) -> usize {
    let mut count = 0;
    let mut index = 0;
    while index < slots.len() {
        if slots[index].is_some() {
            count += 1;
        }
        index += 1;
    }
    count
}

#[cfg(test)]
#[path = "window_tests.rs"]
mod tests;
