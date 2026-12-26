//! How many bytes one operation of the executor holds at once.
//!
//! An operation reads a source and transforms the *payload* that this gives into the
//! output. For most sources the payload is what the file contains. For a matrix stored as
//! FP8 it is the decoded copy, and while that copy is written, the codes, the scales as
//! stored, and the scales in F32 are held as well ([`decoding_bytes`]). When the output is
//! allocated decides which buffers are in memory together ([`OutputBuffer`]).
//!
//! The memory bound of a load plan, and the check that the executor makes against it before
//! it reads anything, both come from here. Verus proves through `verus/checkpoint.rs` that
//! the sums are exact and never wrap around.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// When the executor allocates the output of an operation.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputBuffer {
    /// Never: the payload itself becomes the output.
    Payload,
    /// Once the payload is complete.
    AfterPayload,
    /// Before the first source is read.
    BeforeSources,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the bytes held while a source is read, and decoded if it is FP8.
pub(super) open spec fn held_while_reading(reading: u64, output: u64, buffer: OutputBuffer) -> int {
    if buffer is BeforeSources {
        reading + output
    } else {
        reading as int
    }
}

/// Specification: the bytes held while the payload becomes the output.
pub(super) open spec fn held_while_transforming(
    payload: u64,
    output: u64,
    buffer: OutputBuffer,
) -> int {
    if buffer is Payload {
        payload as int
    } else {
        payload + output
    }
}

/// Specification: the most bytes held in either phase.
pub(super) open spec fn most_held(
    reading: u64,
    payload: u64,
    output: u64,
    buffer: OutputBuffer,
) -> int {
    let first = held_while_reading(reading, output, buffer);
    let second = held_while_transforming(payload, output, buffer);
    if first >= second {
        first
    } else {
        second
    }
}

/// A source whose payload is what was read counts once: alone, or with the output.
pub(super) proof fn lemma_plain_sources_count_once(source: u64, output: u64, buffer: OutputBuffer)
    ensures
        most_held(source, source, output, buffer) == (if buffer is Payload {
            source as int
        } else {
            source + output
        }),
{
}

} // verus!

/// Returns the most bytes held at once for one source of an operation.
///
/// `reading` is what is held while the source is read and decoded, `payload` what remains
/// of it afterwards, and `output` the size of the output.
///
/// Verified: the exact maximum over the two phases, or `None` exactly when it exceeds
/// `u64::MAX`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(held =>
    ensures
        match held {
            Some(bytes) => bytes == most_held(reading, payload, output, buffer),
            None => most_held(reading, payload, output, buffer) > u64::MAX,
        },
))]
pub(super) fn staged_bytes(
    reading: u64,
    payload: u64,
    output: u64,
    buffer: OutputBuffer,
) -> Option<u64> {
    let first = match buffer {
        OutputBuffer::BeforeSources => reading.checked_add(output)?,
        OutputBuffer::Payload | OutputBuffer::AfterPayload => reading,
    };
    let second = match buffer {
        OutputBuffer::Payload => payload,
        OutputBuffer::AfterPayload | OutputBuffer::BeforeSources => payload.checked_add(output)?,
    };
    if first >= second {
        Some(first)
    } else {
        Some(second)
    }
}

/// Returns the bytes held while a matrix stored as FP8 is decoded.
///
/// `codes` and `scales` are the sizes of the stored tensors, `widened` is that of the
/// scales in F32, and `decoded` that of the copy which the decoder writes.
///
/// Verified: the exact sum, or `None` exactly when it exceeds `u64::MAX`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(held =>
    ensures
        match held {
            Some(bytes) => bytes == codes + scales + widened + decoded,
            None => codes + scales + widened + decoded > u64::MAX,
        },
))]
pub(super) fn decoding_bytes(codes: u64, scales: u64, widened: u64, decoded: u64) -> Option<u64> {
    codes
        .checked_add(scales)?
        .checked_add(widened)?
        .checked_add(decoded)
}

#[cfg(test)]
#[path = "buffers_tests.rs"]
mod tests;
