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

/// Whether a selection can be satisfied by a sequence of at most `limit` columns.
///
/// A closed selection must end by `limit`; an open one must start before it.
pub(crate) fn within_limit(range: &Range<usize>, limit: usize) -> bool {
    if range.end == OPEN_END {
        range.start < limit
    } else {
        range.start < range.end && range.end <= limit
    }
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

/// Lists the sequence column of every cache position of every row, row by row.
///
/// Row `b` of a padded prompt caches only its `n_b` valid columns, in order, and
/// then one generated token per later column. With `valid` the row-major
/// `[batch, prompt]` mask and `columns >= prompt` the length of the sequence, the
/// result has `batch * columns` entries:
///
/// ```text
/// column(b, p) = c_{b,p}                              p <  n_b   (p-th valid column)
///              = min(prompt + (p − n_b), columns − 1) p >= n_b   (generated tokens)
/// ```
///
/// A row cannot cache more than `n_b + columns − prompt` tokens, so clamped
/// entries are never read. Returns `None` when every prompt token is valid, since
/// positions then equal columns, or when the mask does not match the geometry.
pub(crate) fn key_column_table(
    valid: &[bool],
    batch: usize,
    prompt: usize,
    columns: usize,
) -> Option<Vec<usize>> {
    if valid.len() != batch.checked_mul(prompt)? || columns < prompt || columns == 0 {
        return None;
    }
    if valid.iter().all(|&flag| flag) {
        return None;
    }
    let mut table = Vec::with_capacity(batch.checked_mul(columns)?);
    let mut row = 0;
    while row < batch {
        let mut cached = 0;
        let mut column = 0;
        while column < prompt {
            if valid[row * prompt + column] {
                table.push(column);
                cached += 1;
            }
            column += 1;
        }
        let mut position = cached;
        while position < columns {
            let generated = prompt + (position - cached);
            table.push(if generated < columns {
                generated
            } else {
                columns - 1
            });
            position += 1;
        }
        row += 1;
    }
    Some(table)
}

#[cfg(test)]
#[path = "window_tests.rs"]
mod tests;
