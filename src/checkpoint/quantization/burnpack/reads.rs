//! What a stored payload must look like, and what reading it costs.
//!
//! An artifact stores every quantized payload, and the manifest itself, as a vector of
//! bytes: a rank-one U8 tensor whose length the manifest determines. The file is
//! untrusted, so its descriptor (dtype and shape) is compared with that length before
//! anything is read, and the length of the bytes again afterwards
//! ([`byte_vector_fault`], [`manifest_length`]).
//!
//! The audit of a packed load counts complete payload copies, their bytes, and the
//! largest amount of memory that decoding one payload owned ([`owned_bytes`],
//! [`audit_after_read`]).
//!
//! The module holds only integer logic, free of Burn types and I/O, so that Verus
//! checks these exact bodies through `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! - A stored vector is accepted exactly when its dtype is U8, its shape is
//!   `[expected]`, and its data, once read, has that many bytes; the fault names the
//!   first difference in this order. Nothing longer or shorter than the manifest says
//!   is ever decoded.
//! - Payload lengths, scale counts, and owned capacities are exact, or name the
//!   conversion or sum that overflows.
//! - An audit changes by exactly one read or not at all, and its maxima are those of the
//!   reads that it counted.
//! - If every payload is counted as a complete read before it is counted as valid, which
//!   is the loader's order, an audit never holds more valid payloads than reads
//!   (`lemma_valid_payloads_were_read`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Detailed validation accounting used by audited packed-load entry points.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(not(verus_keep_ghost), derive(Default))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BurnpackValidationAudit {
    /// Payloads copied completely from mapped storage, including a failing payload.
    pub(crate) tensor_reads: u64,
    /// Payloads whose digest, structure, scales, and codes all validated.
    pub(crate) tensors_validated: usize,
    /// Sum of payload bytes copied, including a failing payload when fully copied.
    pub(crate) payload_bytes: u64,
    /// Largest individual payload copied completely from mapped storage.
    pub(crate) largest_payload_bytes: u64,
    /// Maximum simultaneous Rust-owned bytes used to decode one payload.
    pub(crate) peak_owned_payload_bytes: u64,
}

/// Owned-buffer accounting for one packed payload read.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(not(verus_keep_ghost), derive(Default))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BurnpackPayloadReadStats {
    /// Whether the complete mapped payload reached owned memory.
    pub(crate) tensor_reads: u64,
    /// Complete mapped payload bytes copied into owned memory.
    pub(crate) payload_bytes: u64,
    /// Maximum simultaneous capacity of owned payload and scale vectors.
    pub(crate) peak_owned_payload_bytes: u64,
}

/// Counter of an audit that one more read would push past `u64::MAX`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AuditOverflow {
    /// The number of payload reads.
    Reads,
    /// The sum of the payload bytes.
    Bytes,
}

/// Returns the audit extended by one payload read.
///
/// Verified: `Ok` exactly when both sums fit `u64`; then the sums are exact, the two
/// maxima are those of the previous audit and the read, and the count of valid payloads
/// is unchanged. The fault names the first sum that overflows, reads before bytes. The
/// caller keeps the previous audit in that case, so an audit never holds half a read.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(next =>
    ensures
        match next {
            Ok(next) => {
                &&& next.tensor_reads == audit.tensor_reads + read.tensor_reads
                &&& next.payload_bytes == audit.payload_bytes + read.payload_bytes
                &&& next.tensors_validated == audit.tensors_validated
                &&& next.largest_payload_bytes
                    == larger(audit.largest_payload_bytes, read.payload_bytes)
                &&& next.peak_owned_payload_bytes
                    == larger(audit.peak_owned_payload_bytes, read.peak_owned_payload_bytes)
            },
            Err(AuditOverflow::Reads) => audit.tensor_reads + read.tensor_reads > u64::MAX,
            Err(AuditOverflow::Bytes) => audit.tensor_reads + read.tensor_reads <= u64::MAX
                && audit.payload_bytes + read.payload_bytes > u64::MAX,
        }
))]
pub(crate) fn audit_after_read(
    audit: BurnpackValidationAudit,
    read: BurnpackPayloadReadStats,
) -> Result<BurnpackValidationAudit, AuditOverflow> {
    let Some(tensor_reads) = audit.tensor_reads.checked_add(read.tensor_reads) else {
        return Err(AuditOverflow::Reads);
    };
    let Some(payload_bytes) = audit.payload_bytes.checked_add(read.payload_bytes) else {
        return Err(AuditOverflow::Bytes);
    };
    Ok(BurnpackValidationAudit {
        tensor_reads,
        tensors_validated: audit.tensors_validated,
        payload_bytes,
        largest_payload_bytes: larger_of(audit.largest_payload_bytes, read.payload_bytes),
        peak_owned_payload_bytes: larger_of(
            audit.peak_owned_payload_bytes,
            read.peak_owned_payload_bytes,
        ),
    })
}

/// Returns the audit after the payload that it counted last was found valid.
///
/// Verified: the count of valid payloads grows by one and nothing else changes, or
/// `None` exactly when that count is already `usize::MAX`. The caller counts the complete
/// read of the payload first, so valid payloads never outnumber reads
/// (`lemma_valid_payloads_were_read`).
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(next =>
    ensures
        match next {
            Some(next) => {
                &&& next.tensors_validated == audit.tensors_validated + 1
                &&& next == BurnpackValidationAudit {
                    tensors_validated: next.tensors_validated,
                    ..audit
                }
            },
            None => audit.tensors_validated == usize::MAX,
        }
))]
pub(crate) fn audit_after_validation(
    audit: BurnpackValidationAudit,
) -> Option<BurnpackValidationAudit> {
    let tensors_validated = audit.tensors_validated.checked_add(1)?;
    Some(BurnpackValidationAudit {
        tensors_validated,
        ..audit
    })
}

/// Returns the larger of two byte counts.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(largest =>
    ensures
        largest == larger(first, second),
        largest >= first && largest >= second,
))]
fn larger_of(first: u64, second: u64) -> u64 {
    if second > first { second } else { first }
}

/// Part of a decoder's memory use that exceeds `u64::MAX`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OwnedBytesOverflow {
    /// The scale vector alone.
    Scales,
    /// The payload and the scales together.
    Total,
}

/// Counts the bytes that a payload buffer and a vector of F32 scales own together.
///
/// Verified: `Ok` exactly when the scales and the sum fit `u64`, with the exact
/// `payload_capacity + 4 · scale_capacity`; the fault names the first that does not.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(bytes =>
    ensures
        match bytes {
            Ok(bytes) => bytes == payload_capacity + 4 * scale_capacity,
            Err(OwnedBytesOverflow::Scales) => 4 * scale_capacity > u64::MAX,
            Err(OwnedBytesOverflow::Total) => 4 * scale_capacity <= u64::MAX
                && payload_capacity + 4 * scale_capacity > u64::MAX,
        }
))]
pub(crate) fn owned_bytes(
    payload_capacity: usize,
    scale_capacity: usize,
) -> Result<u64, OwnedBytesOverflow> {
    let Some(scales) = (scale_capacity as u64).checked_mul(4) else {
        return Err(OwnedBytesOverflow::Scales);
    };
    match (payload_capacity as u64).checked_add(scales) {
        Some(total) => Ok(total),
        None => Err(OwnedBytesOverflow::Total),
    }
}

/// Returns how many four-byte scales `scale_bytes` hold, or `None` if one is incomplete.
///
/// Verified: `Some(count)` with `4 · count == scale_bytes`, or `None` exactly when four
/// does not divide the length.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
    ensures
        match count {
            Some(count) => 4 * count == scale_bytes,
            None => scale_bytes % 4 != 0,
        }
))]
pub(crate) fn scale_count(scale_bytes: usize) -> Option<usize> {
    if scale_bytes.is_multiple_of(4) {
        Some(scale_bytes / 4)
    } else {
        None
    }
}

/// Step of a payload length that does not fit its integer type.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PayloadLengthFault {
    /// The sum of packed and scale bytes exceeds `u64::MAX`.
    Overflow,
    /// The sum does not fit the host's `usize`.
    Host,
}

/// Returns the host length of a payload of `packed_bytes` codes and `scale_bytes` scales.
///
/// Verified: `Ok` exactly when the sum fits both `u64` and `usize`, with the exact sum;
/// the fault names the first of the two that it does not fit.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(length =>
    ensures
        match length {
            Ok(length) => length == packed_bytes + scale_bytes,
            Err(PayloadLengthFault::Overflow) => packed_bytes + scale_bytes > u64::MAX,
            Err(PayloadLengthFault::Host) => usize::MAX < packed_bytes + scale_bytes <= u64::MAX,
        }
))]
pub(crate) fn payload_length(
    packed_bytes: u64,
    scale_bytes: u64,
) -> Result<usize, PayloadLengthFault> {
    let Some(bytes) = packed_bytes.checked_add(scale_bytes) else {
        return Err(PayloadLengthFault::Overflow);
    };
    if bytes > usize::MAX as u64 {
        return Err(PayloadLengthFault::Host);
    }
    Ok(bytes as usize)
}

/// First way a stored tensor differs from the byte vector that the manifest describes.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ByteVectorFault {
    /// The dtype is not U8.
    Dtype,
    /// The shape is not the one-dimensional expected length.
    Shape,
    /// The data has another number of bytes than the shape says.
    Length {
        /// Bytes of the data that was read.
        bytes: usize,
    },
}

/// Compares a stored tensor with a vector of `expected` bytes.
///
/// `is_u8` tells whether its dtype is U8. `data_bytes` is `None` while only the
/// descriptor is known, before the data is read.
///
/// Verified: `None` exactly when the dtype is U8, the shape is `[expected]`, and any
/// data has `expected` bytes; otherwise the first of these that fails.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        match fault {
            None => {
                &&& is_u8
                &&& shape@ == seq![expected]
                &&& data_bytes is Some ==> data_bytes->Some_0 == expected
            },
            Some(ByteVectorFault::Dtype) => !is_u8,
            Some(ByteVectorFault::Shape) => is_u8 && shape@ != seq![expected],
            Some(ByteVectorFault::Length { bytes }) => {
                &&& is_u8
                &&& shape@ == seq![expected]
                &&& data_bytes == Some(bytes) && bytes != expected
            },
        }
))]
pub(crate) fn byte_vector_fault(
    is_u8: bool,
    shape: &[usize],
    data_bytes: Option<usize>,
    expected: usize,
) -> Option<ByteVectorFault> {
    if !is_u8 {
        return Some(ByteVectorFault::Dtype);
    }
    if shape.len() != 1 || shape[0] != expected {
        return Some(ByteVectorFault::Shape);
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(shape@ =~= seq![expected]);
    }
    match data_bytes {
        Some(bytes) if bytes != expected => Some(ByteVectorFault::Length { bytes }),
        _ => None,
    }
}

/// First reason to refuse the stored manifest before reading it.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ManifestVectorFault {
    /// The dtype is not U8.
    Dtype,
    /// The shape has another rank than one.
    Rank,
    /// The manifest is longer than the caller allows.
    TooLong {
        /// Stored manifest length in bytes.
        bytes: usize,
    },
}

/// Returns the length of the stored manifest from its descriptor alone.
///
/// Verified: `Ok` exactly when the dtype is U8 and the shape is one dimension of at most
/// `limit` bytes, with that dimension, so an untrusted file cannot make the loader read a
/// longer manifest; otherwise the first of the three checks that fails.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(length =>
    ensures
        match length {
            Ok(length) => is_u8 && shape@ == seq![length] && length <= limit,
            Err(ManifestVectorFault::Dtype) => !is_u8,
            Err(ManifestVectorFault::Rank) => is_u8 && shape@.len() != 1,
            Err(ManifestVectorFault::TooLong { bytes }) => is_u8 && shape@ == seq![bytes]
                && bytes > limit,
        }
))]
pub(crate) fn manifest_length(
    is_u8: bool,
    shape: &[usize],
    limit: usize,
) -> Result<usize, ManifestVectorFault> {
    if !is_u8 {
        return Err(ManifestVectorFault::Dtype);
    }
    if shape.len() != 1 {
        return Err(ManifestVectorFault::Rank);
    }
    let bytes = shape[0];
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(shape@ =~= seq![bytes]);
    }
    if bytes > limit {
        return Err(ManifestVectorFault::TooLong { bytes });
    }
    Ok(bytes)
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the larger of two byte counts.
pub open spec fn larger(first: u64, second: u64) -> u64 {
    if second > first {
        second
    } else {
        first
    }
}

/// Counting a complete read and then its valid payload keeps valid payloads within reads.
pub(crate) proof fn lemma_valid_payloads_were_read(
    audit: BurnpackValidationAudit,
    read: BurnpackPayloadReadStats,
)
    requires
        audit.tensors_validated <= audit.tensor_reads,
        read.tensor_reads == 1,
    ensures
        audit.tensors_validated + 1 <= audit.tensor_reads + read.tensor_reads,
{
}

} // verus!

#[cfg(test)]
#[path = "reads_tests.rs"]
mod tests;
