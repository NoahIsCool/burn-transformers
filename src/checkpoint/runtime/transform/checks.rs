//! Shape, size, and payload rules of the planned operations, and the executor's counters.
//!
//! A load plan is a public value that a caller may have changed, and payloads come from an
//! untrusted file. The executor therefore checks both again before a tensor reaches the
//! model. The rules here use only integers and the scalar dtypes, so that Verus can check
//! them in place through `verus/checkpoint.rs`. Their callers turn each fault into a
//! contextual error.
//!
//! # Verified properties
//!
//! - [`is_transposed`] holds exactly for two matrices with exchanged dimensions.
//! - [`check_concatenation`] accepts exactly the plans whose sources share one dtype and
//!   all dimensions but the axis, and whose target has the sum of the axis lengths there.
//!   Each fault names the first source that breaks a rule. The blocks into which
//!   [`crate::checkpoint::layout::slice_block`] places accepted sources hold every target
//!   element exactly once: no two overlap, and nothing stays unwritten
//!   (`lemma_accepted_sources_write_every_element_once`).
//! - [`equivalence_pair`] accepts two payloads exactly when they have the same length and
//!   both fit the memory bound together, and returns their exact size.
//! - [`counters_after_read`] and [`peak_after_staging`] are exact sums and maxima, or name
//!   the first sum that leaves `u64`.
//! - [`first_invalid_bool`] finds the first byte that is no boolean, so memory that is
//!   handed on as `bool` contains only zeros and ones.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::checkpoint::layout::{
    concatenation_writes, lemma_concatenated_blocks_cover_once, other_axes_agree, prefix_sum,
    sliced_shape,
};
use crate::checkpoint::{
    dtype::TensorDType,
    layout::{ConcatError, extend_concatenation},
};

/// Returns whether `target` is the shape of the transposed `source` matrix.
///
/// Verified: true exactly when both have rank two and exchanged dimensions.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(transposed =>
    ensures
        transposed == {
            &&& source@.len() == 2 && target@.len() == 2
            &&& target@[0] == source@[1] && target@[1] == source@[0]
        },
))]
pub(super) fn is_transposed(source: &[u64], target: &[u64]) -> bool {
    source.len() == 2 && target.len() == 2 && target[0] == source[1] && target[1] == source[0]
}

/// Returns whether two shapes are equal.
///
/// Verified: exactly that.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(same =>
    ensures
        same == (first@ == second@),
))]
fn same_shape(first: &[u64], second: &[u64]) -> bool {
    if first.len() != second.len() {
        return false;
    }
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= first@.len(),
            first@.len() == second@.len(),
            forall|i: int| 0 <= i < index ==> #[trigger] first@[i] == second@[i],
        decreases first@.len() - index,
    ))]
    while index < first.len() {
        if first[index] != second[index] {
            return false;
        }
        index += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(first@ =~= second@);
    }
    true
}

/// First reason that a planned concatenation is not one.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ConcatenationFault {
    /// There is no source.
    Empty,
    /// The axis is not below the rank of the first source.
    Axis,
    /// A source has another dtype than the first one.
    Dtype {
        /// Position of the source.
        index: usize,
    },
    /// A source has another rank than the first one, or differs along another axis.
    Shape {
        /// Position of the source.
        index: usize,
    },
    /// The axis lengths up to a source sum past `u64::MAX`.
    Overflow {
        /// Position of the source.
        index: usize,
    },
    /// The target has another shape than the sources give.
    Target {
        /// The shape that the sources give.
        expected: Vec<u64>,
    },
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the summed axis lengths of the first `count` sources.
pub(super) open spec fn axis_sum(
    sources: Seq<(TensorDType, &[u64])>,
    axis: int,
    count: int,
) -> int
    decreases count,
{
    if count <= 0 {
        0
    } else {
        axis_sum(sources, axis, count - 1) + sources[count - 1].1@[axis]
    }
}

/// Specification: source `index` has the first one's rank and its dimensions off the axis.
pub(super) open spec fn joins(
    sources: Seq<(TensorDType, &[u64])>,
    axis: int,
    index: int,
) -> bool {
    let first = sources[0].1@;
    let source = sources[index].1@;
    source.len() == first.len() && other_axes_agree(first, source, axis, first.len() as int)
}

/// Specification: the first `count` sources can be concatenated.
pub(super) open spec fn concatenates(
    sources: Seq<(TensorDType, &[u64])>,
    axis: int,
    count: int,
) -> bool {
    forall|i: int| 0 <= i < count ==> {
        &&& #[trigger] sources[i].0 == sources[0].0
        &&& joins(sources, axis, i)
        &&& axis_sum(sources, axis, i + 1) <= u64::MAX
    }
}

/// Specification: the axis length of every source.
pub(super) open spec fn axis_lengths(
    sources: Seq<(TensorDType, &[u64])>,
    axis: int,
) -> Seq<u64> {
    Seq::new(sources.len(), |k: int| sources[k].1@[axis])
}

/// The summed axis lengths are the offsets at which the sources are placed.
proof fn lemma_axis_sum_is_a_prefix_sum(
    sources: Seq<(TensorDType, &[u64])>,
    axis: int,
    count: int,
)
    requires
        0 <= count <= sources.len(),
    ensures
        axis_sum(sources, axis, count) == prefix_sum(axis_lengths(sources, axis), count),
        axis_sum(sources, axis, count) >= 0,
    decreases count,
{
    if count > 0 {
        lemma_axis_sum_is_a_prefix_sum(sources, axis, count - 1);
    }
}

/// The sources of an accepted concatenation write every target element exactly once.
///
/// `outer` and `inner` are the numbers of elements before and after the axis. The premises
/// are the postcondition of an accepting [`check_concatenation`]. Returns the one
/// `(row, source)` whose block holds `element`.
pub(super) proof fn lemma_accepted_sources_write_every_element_once(
    sources: Seq<(TensorDType, &[u64])>,
    target: Seq<u64>,
    axis: int,
    outer: int,
    inner: int,
    element: int,
) -> (block: (int, int))
    requires
        sources.len() > 0,
        0 <= axis < sources[0].1@.len(),
        concatenates(sources, axis, sources.len() as int),
        sliced_shape(
            sources[0].1@,
            target,
            axis,
            axis_sum(sources, axis, sources.len() as int) as u64,
        ),
        0 <= outer,
        0 <= inner,
        0 <= element < outer * target[axis] * inner,
    ensures
        0 <= block.0 < outer,
        0 <= block.1 < sources.len(),
        concatenation_writes(
            target[axis] as int,
            inner,
            axis_lengths(sources, axis),
            block.0,
            block.1,
            element,
        ),
        forall|row: int, source: int| 0 <= row < outer && 0 <= source < sources.len()
            && #[trigger] concatenation_writes(
                target[axis] as int,
                inner,
                axis_lengths(sources, axis),
                row,
                source,
                element,
            ) ==> row == block.0 && source == block.1,
{
    let count = sources.len() as int;
    lemma_axis_sum_is_a_prefix_sum(sources, axis, count);
    // The running sum behind the last source is the target's axis length and fits `u64`.
    assert(sources[count - 1].0 == sources[0].0);
    lemma_concatenated_blocks_cover_once(
        outer,
        target[axis] as int,
        inner,
        axis_lengths(sources, axis),
        element,
    )
}

} // verus!

/// Checks that `target` is the concatenation of `sources` along `axis`.
///
/// Each source is its dtype and shape. The rules apply in order: there is a source, the axis
/// exists, then for each source in turn its dtype, its other dimensions, and the running
/// sum of the axis lengths, and last the target shape.
///
/// Verified: `Ok` exactly when all of them hold, so that the target's axis is the exact sum
/// of the sources' axes. Each fault names the first rule that does not hold, with every rule
/// before it proved to hold.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(checked =>
    ensures
        ({
            let axis = axis as int;
            let count = sources@.len() as int;
            let first = sources@[0].1@;
            let started = count > 0 && axis < first.len();
            match checked {
                Ok(()) => {
                    &&& started && concatenates(sources@, axis, count)
                    &&& sliced_shape(
                        first,
                        target@,
                        axis,
                        axis_sum(sources@, axis, count) as u64,
                    )
                },
                Err(ConcatenationFault::Empty) => count == 0,
                Err(ConcatenationFault::Axis) => count > 0 && axis >= first.len(),
                Err(ConcatenationFault::Dtype { index }) => {
                    &&& started && index < count && concatenates(sources@, axis, index as int)
                    &&& sources@[index as int].0 != sources@[0].0
                },
                Err(ConcatenationFault::Shape { index }) => {
                    &&& started && index < count && concatenates(sources@, axis, index as int)
                    &&& sources@[index as int].0 == sources@[0].0
                    &&& !joins(sources@, axis, index as int)
                },
                Err(ConcatenationFault::Overflow { index }) => {
                    &&& started && index < count && concatenates(sources@, axis, index as int)
                    &&& sources@[index as int].0 == sources@[0].0
                    &&& joins(sources@, axis, index as int)
                    &&& axis_sum(sources@, axis, index + 1) > u64::MAX
                },
                Err(ConcatenationFault::Target { expected }) => {
                    &&& started && concatenates(sources@, axis, count)
                    &&& sliced_shape(
                        first,
                        expected@,
                        axis,
                        axis_sum(sources@, axis, count) as u64,
                    )
                    &&& target@ != expected@
                },
            }
        }),
))]
pub(super) fn check_concatenation(
    sources: &[(TensorDType, &[u64])],
    target: &[u64],
    axis: usize,
) -> Result<(), ConcatenationFault> {
    if sources.is_empty() {
        return Err(ConcatenationFault::Empty);
    }
    let (dtype, first) = sources[0];
    if axis >= first.len() {
        return Err(ConcatenationFault::Axis);
    }
    let mut expected = Vec::new();
    expected.extend_from_slice(first);
    expected[axis] = 0;
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= sources@.len(),
            sources@.len() > 0,
            dtype == sources@[0].0,
            first == sources@[0].1,
            axis < first@.len(),
            expected@.len() == first@.len(),
            other_axes_agree(first@, expected@, axis as int, first@.len() as int),
            expected@[axis as int] == axis_sum(sources@, axis as int, index as int),
            concatenates(sources@, axis as int, index as int),
        decreases sources@.len() - index,
    ))]
    while index < sources.len() {
        let (source_dtype, source) = sources[index];
        // Discriminant comparison: derived `==` is not available to verified code.
        if source_dtype as u8 != dtype as u8 {
            return Err(ConcatenationFault::Dtype { index });
        }
        match extend_concatenation(&mut expected, source, axis) {
            Ok(()) => {}
            Err(ConcatError::Incompatible) => {
                return Err(ConcatenationFault::Shape { index });
            }
            Err(ConcatError::Overflow) => {
                return Err(ConcatenationFault::Overflow { index });
            }
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(sources@[index as int].0 == sources@[0].0);
            assert(joins(sources@, axis as int, index as int));
            assert(axis_sum(sources@, axis as int, index + 1) <= u64::MAX);
            assert forall|i: int| 0 <= i < index + 1 implies {
                &&& #[trigger] sources@[i].0 == sources@[0].0
                &&& joins(sources@, axis as int, i)
                &&& axis_sum(sources@, axis as int, i + 1) <= u64::MAX
            } by {
                if i < index {
                    assert(sources@[i].0 == sources@[0].0);
                }
            }
        }
        index += 1;
    }
    if !same_shape(target, &expected) {
        return Err(ConcatenationFault::Target { expected });
    }
    Ok(())
}

/// Why an alias and its owner cannot be compared within the memory bound.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PairFault {
    /// The two payloads have different lengths.
    Lengths,
    /// The two lengths sum past `u64::MAX`.
    Overflow,
    /// The two payloads exceed the bound together.
    TooLarge {
        /// Bytes of both payloads.
        bytes: u64,
    },
}

/// Returns the bytes needed to compare an alias with its owner, both held at once.
///
/// Verified: succeeds exactly when the lengths are equal and twice the length is at most
/// `limit`, and returns that size. The faults come in the order lengths, overflow, bound.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(pair =>
    ensures
        match pair {
            Ok(bytes) => {
                &&& alias_bytes == owner_bytes
                &&& bytes == 2 * alias_bytes && bytes <= limit
            },
            Err(PairFault::Lengths) => alias_bytes != owner_bytes,
            Err(PairFault::Overflow) => {
                alias_bytes == owner_bytes && 2 * alias_bytes > u64::MAX
            },
            Err(PairFault::TooLarge { bytes }) => {
                &&& alias_bytes == owner_bytes
                &&& bytes == 2 * alias_bytes && bytes > limit
            },
        }
))]
pub(super) fn equivalence_pair(
    alias_bytes: u64,
    owner_bytes: u64,
    limit: u64,
) -> Result<u64, PairFault> {
    if alias_bytes != owner_bytes {
        return Err(PairFault::Lengths);
    }
    let Some(bytes) = alias_bytes.checked_add(owner_bytes) else {
        return Err(PairFault::Overflow);
    };
    if bytes > limit {
        return Err(PairFault::TooLarge { bytes });
    }
    Ok(bytes)
}

/// Payload reads of one execution so far.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SourceReads {
    /// Number of payloads read.
    pub(super) reads: u64,
    /// Sum of their bytes.
    pub(super) bytes: u64,
    /// Bytes of the largest one.
    pub(super) largest: u64,
}

/// First counter that one more payload would overflow.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReadOverflow {
    /// The number of payloads.
    Reads,
    /// The sum of their bytes.
    Bytes,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the larger of two numbers.
pub(super) open spec fn larger_of(first: int, second: int) -> int {
    if first >= second { first } else { second }
}

} // verus!

/// Counts one payload that was read, and names the first counter that overflows.
///
/// The payload has been read whatever the counters say, so an overflow of the byte sum
/// still counts the read itself.
///
/// Verified: without an overflow, one more read, exactly `payload` more bytes, and the
/// larger maximum. With one, only the counters before it have changed.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(counted =>
    ensures
        match counted.1 {
            None => {
                &&& counted.0.reads == totals.reads + 1
                &&& counted.0.bytes == totals.bytes + payload
                &&& counted.0.largest == larger_of(totals.largest as int, payload as int)
            },
            Some(ReadOverflow::Reads) => totals.reads == u64::MAX && counted.0 == totals,
            Some(ReadOverflow::Bytes) => {
                &&& totals.reads < u64::MAX && totals.bytes + payload > u64::MAX
                &&& counted.0 == (SourceReads { reads: (totals.reads + 1) as u64, ..totals })
            },
        }
))]
pub(super) fn counters_after_read(
    totals: SourceReads,
    payload: u64,
) -> (SourceReads, Option<ReadOverflow>) {
    let Some(reads) = totals.reads.checked_add(1) else {
        return (totals, Some(ReadOverflow::Reads));
    };
    let Some(bytes) = totals.bytes.checked_add(payload) else {
        return (SourceReads { reads, ..totals }, Some(ReadOverflow::Bytes));
    };
    let largest = if payload > totals.largest {
        payload
    } else {
        totals.largest
    };
    (
        SourceReads {
            reads,
            bytes,
            largest,
        },
        None,
    )
}

/// Largest buffers that one execution has held so far.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StagingPeak {
    /// Most bytes of source and output at the same time.
    pub(super) staged: u64,
    /// Bytes of the largest output.
    pub(super) output: u64,
}

/// Returns the high-water marks after `source` and `output` bytes were held together.
///
/// Verified: both exact maxima, or `None` exactly when the sum exceeds `u64::MAX`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(next =>
    ensures
        match next {
            Some(next) => {
                &&& next.staged == larger_of(peak.staged as int, source + output)
                &&& next.output == larger_of(peak.output as int, output as int)
            },
            None => source + output > u64::MAX,
        }
))]
pub(super) fn peak_after_staging(
    peak: StagingPeak,
    source: u64,
    output: u64,
) -> Option<StagingPeak> {
    let staged = source.checked_add(output)?;
    Some(StagingPeak {
        staged: if staged > peak.staged {
            staged
        } else {
            peak.staged
        },
        output: if output > peak.output {
            output
        } else {
            peak.output
        },
    })
}

/// Returns the position of the first byte that is neither zero nor one.
///
/// Verified: `None` exactly when every byte is a valid native `bool`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(invalid =>
    ensures
        match invalid {
            None => forall|i: int| 0 <= i < bytes@.len() ==> #[trigger] bytes@[i] <= 1,
            Some(index) => {
                &&& index < bytes@.len() && bytes@[index as int] > 1
                &&& forall|i: int| 0 <= i < index ==> #[trigger] bytes@[i] <= 1
            },
        }
))]
pub(super) fn first_invalid_bool(bytes: &[u8]) -> Option<usize> {
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= bytes@.len(),
            forall|i: int| 0 <= i < index ==> #[trigger] bytes@[i] <= 1,
        decreases bytes@.len() - index,
    ))]
    while index < bytes.len() {
        if bytes[index] > 1 {
            return Some(index);
        }
        index += 1;
    }
    None
}

#[cfg(test)]
#[path = "checks_tests.rs"]
mod tests;
