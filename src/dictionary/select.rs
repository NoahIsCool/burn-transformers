//! Host-side selection and chunking arithmetic, free of tensor types.
//!
//! # Why selection runs on the host
//!
//! Burn 0.21 has no top-k kernel that works on every backend (`argtopk`
//! panics on Flex), and native kernels leave the order of equal values to the
//! backend. Ranking therefore reads the pre-activations of a bounded chunk of
//! tokens and selects them here: one pass over the `F` values of a token with
//! a heap of `k` entries. A value enters the heap only if it beats the current
//! `k`-th largest, which for values in random order happens about
//! `k (1 + ln(F/k))` times, so the pass costs `O(F + k log k ln(F/k))` rather
//! than the `O(kF)` of repeated maxima.
//!
//! # Order
//!
//! Selected indices are ordered by decreasing value, equal values by increasing
//! index. Among tied candidates for the last place the smallest index wins.
//! PyTorch's `topk` does not specify which tied element it returns, so
//! reference comparisons must avoid exact ties.

use core::{cmp::Ordering, ops::Range};
use std::collections::BinaryHeap;

/// Largest number of elements that one chunk of a dense intermediate may hold.
///
/// `2^26` F32 values are 256 MiB. A dictionary with `F` features is evaluated
/// on `max(1, 2^26 / F)` tokens at a time: 4,096 tokens for 16k features, 64
/// for a million.
///
/// This crate's unit tests use 64 elements instead, so that their small
/// dictionaries run through the chunked paths; the integration tests compare
/// the ordinary limit with the same reference values.
pub(super) const CHUNK_ELEMENTS: usize = if cfg!(test) { 64 } else { 1 << 26 };

/// Number of rows per chunk so that `rows × width` stays within `budget` elements.
///
/// Always at least one, so a row wider than the budget still makes progress.
pub(super) const fn rows_per_chunk(width: usize, budget: usize) -> usize {
    if width == 0 {
        return 1;
    }
    let rows = budget / width;
    if rows == 0 { 1 } else { rows }
}

/// Splits `0..rows` into consecutive nonempty ranges of at most `per_chunk` rows.
///
/// The ranges are disjoint, ordered, and cover every row exactly once; zero
/// rows give no range.
pub(super) fn chunk_ranges(rows: usize, per_chunk: usize) -> Vec<Range<usize>> {
    let step = per_chunk.max(1);
    (0..rows.div_ceil(step))
        .map(|chunk| chunk * step..rows.min((chunk + 1) * step))
        .collect()
}

/// A value the ranking compares: an ordered float that can report NaN.
pub(super) trait Rank: Copy + PartialOrd {
    /// Whether the value cannot be ordered.
    fn is_unordered(self) -> bool;
    /// Whether the value is strictly positive.
    fn is_positive_value(self) -> bool;
}

impl Rank for f32 {
    /// Whether this is NaN.
    fn is_unordered(self) -> bool {
        self.is_nan()
    }
    /// False for both zeros and NaN.
    fn is_positive_value(self) -> bool {
        self > 0.0
    }
}

impl Rank for f64 {
    /// Whether this is NaN.
    fn is_unordered(self) -> bool {
        self.is_nan()
    }
    /// False for both zeros and NaN.
    fn is_positive_value(self) -> bool {
        self > 0.0
    }
}

/// One selected position, ordered so that the *worst* candidate is the greatest.
///
/// `BinaryHeap` pops its greatest element, so the smallest value, and among
/// equal values the largest index, is evicted first.
#[derive(Clone, Copy, Debug)]
struct Candidate<T> {
    /// Ranked value, never NaN.
    value: T,
    /// Position of the value in its row.
    index: usize,
}

impl<T: Rank> Candidate<T> {
    /// Orders by decreasing value, then by increasing index: the output order.
    fn rank(&self, other: &Self) -> Ordering {
        other
            .value
            .partial_cmp(&self.value)
            .unwrap_or(Ordering::Equal)
            .then(self.index.cmp(&other.index))
    }
}

impl<T: Rank> PartialEq for Candidate<T> {
    /// Equality of value and index, consistent with the order.
    fn eq(&self, other: &Self) -> bool {
        self.rank(other) == Ordering::Equal
    }
}

impl<T: Rank> Eq for Candidate<T> {}

impl<T: Rank> PartialOrd for Candidate<T> {
    /// Always defined: candidates never hold NaN.
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T: Rank> Ord for Candidate<T> {
    /// The output order, whose greatest element is evicted first.
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank(other)
    }
}

/// Index of the first NaN of a slice, which cannot be ranked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Unordered(
    /// Position in the slice that was being ranked.
    pub(super) usize,
);

/// Appends the indices of the `k` largest values of `row` to `selected`.
///
/// Exactly `min(k, row.len())` indices are appended, in the order of the
/// module documentation. Infinite values are ranked normally.
///
/// # Errors
///
/// Returns the first NaN position; `selected` is then unchanged.
pub(super) fn top_k<T: Rank>(
    row: &[T],
    k: usize,
    selected: &mut Vec<usize>,
) -> core::result::Result<(), Unordered> {
    let k = k.min(row.len());
    let mut heap = BinaryHeap::with_capacity(k);
    let mut worst: Option<T> = None;
    for (index, &value) in row.iter().enumerate() {
        if value.is_unordered() {
            return Err(Unordered(index));
        }
        if heap.len() < k {
            heap.push(Candidate { value, index });
            if heap.len() == k {
                worst = heap.peek().map(|candidate| candidate.value);
            }
        } else if worst.is_some_and(|worst| value > worst) {
            // A later index never displaces an equal value.
            heap.pop();
            heap.push(Candidate { value, index });
            worst = heap.peek().map(|candidate| candidate.value);
        }
    }
    selected.extend(heap.into_sorted_vec().iter().map(|entry| entry.index));
    Ok(())
}

/// Appends the index of the largest value of each of `groups` equal consecutive groups.
///
/// The smallest index wins among equal values. The caller guarantees that
/// `groups` divides the row length.
///
/// # Errors
///
/// Returns the first NaN position; `selected` may then hold earlier groups.
pub(super) fn group_max<T: Rank>(
    row: &[T],
    groups: usize,
    selected: &mut Vec<usize>,
) -> core::result::Result<(), Unordered> {
    let size = row.len() / groups.max(1);
    for (group, values) in row.chunks_exact(size.max(1)).enumerate() {
        let mut best = 0;
        for (offset, &value) in values.iter().enumerate() {
            if value.is_unordered() {
                return Err(Unordered(group * size + offset));
            }
            if value > values[best] {
                best = offset;
            }
        }
        selected.push(group * size + best);
    }
    Ok(())
}

/// Positions of the `count` largest strictly positive values, in increasing order.
///
/// Fewer positions are returned when fewer values are positive. Among values
/// tied for the last place the smallest positions win. The partial selection
/// is `O(values)` plus sorting the result.
///
/// # Errors
///
/// Returns the first NaN position.
pub(super) fn batch_top_k<T: Rank>(
    values: &[T],
    count: usize,
) -> core::result::Result<Vec<usize>, Unordered> {
    let mut positive = Vec::new();
    for (index, &value) in values.iter().enumerate() {
        if value.is_unordered() {
            return Err(Unordered(index));
        }
        if value.is_positive_value() {
            positive.push(Candidate { value, index });
        }
    }
    if count == 0 {
        positive.clear();
    } else if positive.len() > count {
        positive.select_nth_unstable(count - 1);
        positive.truncate(count);
    }
    let mut selected = positive
        .into_iter()
        .map(|candidate| candidate.index)
        .collect::<Vec<_>>();
    selected.sort_unstable();
    Ok(selected)
}

#[cfg(test)]
#[path = "select_tests.rs"]
mod tests;
