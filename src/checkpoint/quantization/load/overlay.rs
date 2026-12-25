//! Dtype and size rules of a packed sidecar, and the counters of its use.
//!
//! A sidecar replaces planned tensors with packed payloads. Before the first source read
//! every entry is compared with the plan: the values it was quantized from must be the
//! planned ones, and its payload must fit the memory bound that the plan promises. During
//! execution the overlay counts what it decoded and what the model accepted.
//!
//! The file depends only on the scalar dtypes, so that Verus can check it in place through
//! `verus/checkpoint.rs`. Its caller turns each fault into a contextual error.
//!
//! # Verified properties
//!
//! - [`recorded_dtype_admitted`] accepts a content-bound entry exactly when its recorded
//!   dtype is the planned target dtype. For a legacy entry it also accepts the dtype that
//!   every checkpoint source of a nonempty list has.
//! - [`staged_payload`] returns the exact payload size exactly when it is at most the
//!   plan's memory bound, and otherwise tells an overflow from a payload that is too large.
//! - [`counters_after_read`] and [`counters_after_install`] add one tensor with its exact
//!   bytes or name the first counter that would overflow. They return new counters and
//!   leave the old ones as they were, so the caller can commit them after the read or the
//!   installation succeeded.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::checkpoint::dtype::TensorDType;

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: every checkpoint source of a nonempty list has the dtype.
pub(super) open spec fn every_source_has(sources: Seq<TensorDType>, dtype: TensorDType) -> bool {
    sources.len() > 0 && forall|i: int| 0 <= i < sources.len() ==> #[trigger] sources[i] == dtype
}

/// Specification: the larger of two byte counts.
pub(super) open spec fn larger_of(first: int, second: int) -> int {
    if first >= second { first } else { second }
}

} // verus!

/// Returns whether an entry was quantized from the values that the plan produces.
///
/// `recorded` is the dtype of the values that were quantized, `None` if SafeTensors has no
/// name for it. `target` is the planned dtype and `sources` lists the dtypes of the
/// checkpoint tensors it is made from. A content-bound artifact (`bound`) records the
/// planned dtype itself. Legacy writers may have quantized the checkpoint tensors before
/// the planned cast, so their dtype is accepted too.
///
/// Verified: a bound entry is admitted exactly when `recorded` is the target dtype, and a
/// legacy entry exactly when it is that or the common dtype of all sources, of which there
/// is at least one.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(admitted =>
    ensures
        admitted == match recorded {
            None => false,
            Some(dtype) => dtype == target || (!bound && every_source_has(sources@, dtype)),
        },
))]
pub(super) fn recorded_dtype_admitted(
    bound: bool,
    recorded: Option<TensorDType>,
    target: TensorDType,
    sources: &[TensorDType],
) -> bool {
    let Some(dtype) = recorded else {
        return false;
    };
    // Discriminant comparisons: derived `==` is not available to verified code.
    if dtype as u8 == target as u8 {
        return true;
    }
    if bound || sources.is_empty() {
        return false;
    }
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            recorded == Some(dtype),
            dtype != target,
            index <= sources@.len(),
            forall|i: int| 0 <= i < index ==> #[trigger] sources@[i] == dtype,
        decreases sources@.len() - index,
    ))]
    while index < sources.len() {
        if sources[index] as u8 != dtype as u8 {
            return false;
        }
        index += 1;
    }
    true
}

/// Why a packed payload cannot be staged within a plan's memory bound.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StagedPayloadFault {
    /// The packed and scale bytes sum past `u64::MAX`.
    Overflow,
    /// The payload is larger than the bound.
    TooLarge {
        /// Bytes of the payload.
        bytes: u64,
    },
}

/// Sums the two regions of a payload and compares it with the plan's memory bound.
///
/// Verified: succeeds exactly when the true sum is at most `limit`, and returns it. The
/// fault for a payload that is too large carries the true sum.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(payload =>
    ensures
        match payload {
            Ok(bytes) => bytes == packed_bytes + scale_bytes && bytes <= limit,
            Err(StagedPayloadFault::Overflow) => packed_bytes + scale_bytes > u64::MAX,
            Err(StagedPayloadFault::TooLarge { bytes }) => {
                bytes == packed_bytes + scale_bytes && bytes > limit
            },
        }
))]
pub(super) fn staged_payload(
    packed_bytes: u64,
    scale_bytes: u64,
    limit: u64,
) -> Result<u64, StagedPayloadFault> {
    let Some(bytes) = packed_bytes.checked_add(scale_bytes) else {
        return Err(StagedPayloadFault::Overflow);
    };
    if bytes > limit {
        return Err(StagedPayloadFault::TooLarge { bytes });
    }
    Ok(bytes)
}

/// Sidecar I/O counters kept separate from ordinary checkpoint source statistics.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Default))]
pub struct PackedLoadStats {
    /// Packed payloads decoded successfully, including a later sink rejection.
    pub tensor_reads: u64,
    /// Sum of packed-value and scale bytes decoded successfully.
    pub payload_bytes: u64,
    /// Largest individual packed-value-plus-scale payload decoded successfully.
    pub largest_payload_bytes: u64,
    /// Packed parameters accepted by the architecture sink.
    pub tensors_applied: usize,
}

/// First counter of the overlay that one more tensor would overflow.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CounterOverflow {
    /// The payload size of this tensor.
    Payload,
    /// The number of decoded or installed tensors.
    Tensors,
    /// The sum of all payload sizes.
    Total,
}

/// Returns the counters after one more payload has been decoded.
///
/// Verified: one more read, exactly `packed_bytes + scale_bytes` more payload bytes, the
/// larger of the old maximum and this payload, and the same number of installed tensors.
/// Otherwise the first overflow in the order payload, reads, total.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(next =>
    ensures
        ({
            let payload = packed_bytes + scale_bytes;
            match next {
                Ok(next) => {
                    &&& next.tensor_reads == stats.tensor_reads + 1
                    &&& next.payload_bytes == stats.payload_bytes + payload
                    &&& next.largest_payload_bytes
                        == larger_of(stats.largest_payload_bytes as int, payload)
                    &&& next.tensors_applied == stats.tensors_applied
                },
                Err(CounterOverflow::Payload) => payload > u64::MAX,
                Err(CounterOverflow::Tensors) => {
                    payload <= u64::MAX && stats.tensor_reads == u64::MAX
                },
                Err(CounterOverflow::Total) => {
                    &&& payload <= u64::MAX
                    &&& stats.tensor_reads < u64::MAX
                    &&& stats.payload_bytes + payload > u64::MAX
                },
            }
        }),
))]
pub(super) fn counters_after_read(
    stats: PackedLoadStats,
    packed_bytes: u64,
    scale_bytes: u64,
) -> Result<PackedLoadStats, CounterOverflow> {
    let Some(payload) = packed_bytes.checked_add(scale_bytes) else {
        return Err(CounterOverflow::Payload);
    };
    let Some(tensor_reads) = stats.tensor_reads.checked_add(1) else {
        return Err(CounterOverflow::Tensors);
    };
    let Some(payload_bytes) = stats.payload_bytes.checked_add(payload) else {
        return Err(CounterOverflow::Total);
    };
    Ok(PackedLoadStats {
        tensor_reads,
        payload_bytes,
        largest_payload_bytes: if payload > stats.largest_payload_bytes {
            payload
        } else {
            stats.largest_payload_bytes
        },
        tensors_applied: stats.tensors_applied,
    })
}

/// Returns the payload size of an installed tensor and the counters after it.
///
/// Verified: the exact size, one more installed tensor, and unchanged read counters.
/// Otherwise the first overflow in the order payload, tensors.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(installed =>
    ensures
        match installed {
            Ok((payload, next)) => {
                &&& payload == packed_bytes + scale_bytes
                &&& next == (PackedLoadStats {
                    tensors_applied: (stats.tensors_applied + 1) as usize,
                    ..stats
                })
                &&& stats.tensors_applied < usize::MAX
            },
            Err(CounterOverflow::Payload) => packed_bytes + scale_bytes > u64::MAX,
            Err(CounterOverflow::Tensors) => {
                &&& packed_bytes + scale_bytes <= u64::MAX
                &&& stats.tensors_applied == usize::MAX
            },
            Err(CounterOverflow::Total) => false,
        }
))]
pub(super) fn counters_after_install(
    stats: PackedLoadStats,
    packed_bytes: u64,
    scale_bytes: u64,
) -> Result<(u64, PackedLoadStats), CounterOverflow> {
    let Some(payload) = packed_bytes.checked_add(scale_bytes) else {
        return Err(CounterOverflow::Payload);
    };
    let Some(tensors_applied) = stats.tensors_applied.checked_add(1) else {
        return Err(CounterOverflow::Tensors);
    };
    Ok((
        payload,
        PackedLoadStats {
            tensors_applied,
            ..stats
        },
    ))
}

#[cfg(test)]
#[path = "overlay_tests.rs"]
mod tests;
