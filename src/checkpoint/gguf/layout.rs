//! Pure integer arithmetic for GGUF files.
//!
//! A GGUF file is a header followed by one data section. The section begins at
//! the first multiple of the file's alignment `A` after the header, and so does
//! every tensor inside it. With `up(x) = A * ceil(x / A)`, tensor `k` of byte
//! length `b[k]` starts, relative to the section, at
//!
//! ```text
//! o[0] = 0,    o[k] = up(o[k - 1] + b[k - 1]).
//! ```
//!
//! The reference reader (`gguf.cpp`) accepts no other offsets, so a file's
//! tensors are disjoint and in header order. Only the padding after the last
//! tensor may be missing.
//!
//! ggml stores a tensor as rows of its first (fastest) dimension. A row of `n`
//! scalars occupies `n / B` blocks of `S` bytes, where the type fixes the block
//! length `B` and the block size `S`; `n` must be a multiple of `B`. A tensor of
//! `N` scalars therefore occupies `N / B * S` bytes, without padding between
//! rows.
//!
//! The module has no crate, Burn, or allocator dependencies, so its arithmetic
//! can be checked in place by a prover.

/// Bytes in the name suffix `-NNNNN-of-NNNNN.gguf` of one part of a split model.
const SPLIT_SUFFIX_BYTES: usize = 20;

/// Decimal digits of a part number in a split file name.
const SPLIT_DIGITS: usize = 5;

/// Storage geometry of one ggml tensor type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockGeometry {
    /// Scalars stored together in one block (`1` for plain scalar types).
    pub(crate) elements: u64,
    /// Bytes occupied by one block.
    pub(crate) bytes: u64,
}

/// Why a tensor has no valid byte length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorSizeError {
    /// The scalar count or the byte length does not fit the reference's `i64`.
    Overflow,
    /// The first (fastest) dimension is not a whole number of blocks.
    PartialBlock,
}

/// Position of one part within a split model, parsed from its file name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SplitName {
    /// Bytes of the file name before the `-NNNNN-of-NNNNN.gguf` suffix.
    pub(crate) prefix_bytes: usize,
    /// Zero-based part number (the file name counts from one).
    pub(crate) index: u32,
    /// Total number of parts.
    pub(crate) count: u32,
}

/// Whether `alignment` is a value the reference reader accepts: a power of two.
pub(crate) const fn is_valid_alignment(alignment: u64) -> bool {
    alignment != 0 && alignment & (alignment - 1) == 0
}

/// Rounds `position` up to a multiple of `alignment`, or `None` on overflow.
///
/// `alignment` must be a nonzero power of two ([`is_valid_alignment`]); zero
/// yields `None`.
pub(crate) fn align_up(position: u64, alignment: u64) -> Option<u64> {
    let remainder = position.checked_rem(alignment)?;
    if remainder == 0 {
        Some(position)
    } else {
        position.checked_add(alignment - remainder)
    }
}

/// Byte length of a tensor with fastest dimension `row` and `elements` scalars.
///
/// `elements` is the product of all dimensions, so it is a multiple of `row`
/// whenever it is nonzero. The reference keeps both counts in `i64`, hence the
/// bound on the result.
pub(crate) fn tensor_bytes(
    row: u64,
    elements: u64,
    geometry: BlockGeometry,
) -> Result<u64, TensorSizeError> {
    if elements > i64::MAX as u64 {
        return Err(TensorSizeError::Overflow);
    }
    if geometry.elements == 0 || !row.is_multiple_of(geometry.elements) {
        return Err(TensorSizeError::PartialBlock);
    }
    let blocks = elements / geometry.elements;
    match blocks.checked_mul(geometry.bytes) {
        Some(bytes) if bytes <= i64::MAX as u64 => Ok(bytes),
        _ => Err(TensorSizeError::Overflow),
    }
}

/// Absolute byte interval of a tensor, or `None` when it leaves the file.
///
/// `data_start` is the file position of the data section, `offset` the
/// tensor's position inside the section, and `bytes` its length.
pub(crate) fn tensor_interval(
    data_start: u64,
    offset: u64,
    bytes: u64,
    file_bytes: u64,
) -> Option<(u64, u64)> {
    let begin = data_start.checked_add(offset)?;
    let end = begin.checked_add(bytes)?;
    if end <= file_bytes {
        Some((begin, end))
    } else {
        None
    }
}

/// Parses the part number from a file name `<prefix>-NNNNN-of-NNNNN.gguf`.
///
/// Names of llama.cpp's splitter count from one and pad both numbers to five
/// digits. A name without that suffix, with an empty prefix, or with a number
/// outside `1..=count` is not a part of a split model and yields `None`.
pub(crate) fn parse_split_name(name: &[u8]) -> Option<SplitName> {
    let prefix_bytes = name.len().checked_sub(SPLIT_SUFFIX_BYTES)?;
    if prefix_bytes == 0 {
        return None;
    }
    let suffix = &name[prefix_bytes..];
    let first = 1;
    let second = first + SPLIT_DIGITS + b"-of-".len();
    if suffix[0] != b'-'
        || &suffix[first + SPLIT_DIGITS..second] != b"-of-"
        || &suffix[second + SPLIT_DIGITS..] != b".gguf"
    {
        return None;
    }
    let number = parse_decimal(&suffix[first..first + SPLIT_DIGITS])?;
    let count = parse_decimal(&suffix[second..second + SPLIT_DIGITS])?;
    if number == 0 || number > count {
        return None;
    }
    Some(SplitName {
        prefix_bytes,
        index: number - 1,
        count,
    })
}

/// Parses a short run of ASCII decimal digits, rejecting every other byte.
fn parse_decimal(digits: &[u8]) -> Option<u32> {
    let mut value = 0_u32;
    for &digit in digits {
        if !digit.is_ascii_digit() {
            return None;
        }
        value = value
            .checked_mul(10)?
            .checked_add(u32::from(digit - b'0'))?;
    }
    Some(value)
}

#[cfg(test)]
#[path = "layout_tests.rs"]
mod tests;
