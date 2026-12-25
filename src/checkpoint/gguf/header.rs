//! Bounded reader for GGUF headers.
//!
//! A little-endian GGUF file starts with
//!
//! ```text
//! "GGUF"  version: u32  tensors: i64  entries: i64
//! entries times:  key: string  type: i32  value
//! tensors times:  name: string  rank: u32  dimensions: rank * i64  type: i32  offset: u64
//! padding, data section
//! ```
//!
//! where a string is a `u64` length and its bytes. The header does not state its
//! own size, so the reader keeps a running position and checks every length
//! against both the end of the file and the configured header limit *before* it
//! allocates. No count in a file can therefore make the reader allocate more
//! than the smaller of the two.
//!
//! The rules are those of the reference reader (`gguf.cpp`): tensor offsets must
//! be exactly the running sum of aligned tensor sizes (see `layout.rs`), keys and
//! names must be unique, and the rank is at most four. In addition, keys and
//! names must be UTF-8, and a truth value must be 0 or 1. ggml's description of
//! the format (`docs/gguf.md`) demands both, but the reference does not check
//! them.

use std::{
    collections::BTreeMap,
    io::{ErrorKind, Read},
};

use super::{
    GgufArray, GgufError, GgufString, GgufTensorType, GgufValue, GgufValueType,
    layout::{TensorSizeError, align_up, is_valid_alignment, tensor_bytes, tensor_interval},
};
use crate::checkpoint::{ArtifactLimits, layout::element_count};

/// First four bytes of every GGUF file.
pub(super) const MAGIC: [u8; 4] = *b"GGUF";

/// Oldest version read: the first with 64-bit counts.
const OLDEST_VERSION: u32 = 2;

/// Newest version read. Version 3 adds big-endian files, which are refused.
const NEWEST_VERSION: u32 = 3;

/// Metadata key that overrides the default alignment.
const ALIGNMENT_KEY: &str = "general.alignment";

/// Alignment of files that do not store one (`GGUF_DEFAULT_ALIGNMENT`).
const DEFAULT_ALIGNMENT: u64 = 32;

/// Largest rank of a ggml tensor (`GGML_MAX_DIMS`).
const MAX_RANK: usize = 4;

/// Exclusive bound on tensor name bytes (`GGML_MAX_NAME`).
const MAX_NAME_BYTES: u64 = 64;

/// Longest metadata key allowed by the format description.
const MAX_KEY_BYTES: u64 = 65_535;

/// One tensor described by a GGUF header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensor {
    /// Name in llama.cpp's vocabulary, such as `blk.0.attn_q.weight`.
    pub name: String,
    /// Dimensions in row-major order: the reverse of the stored order.
    ///
    /// ggml pads every shape to four dimensions with ones, and files written
    /// by llama.cpp's own tools state the padding. Leading ones therefore carry
    /// no information and are left out, but at least one dimension remains.
    pub shape: Vec<u64>,
    /// Storage type of the payload.
    pub tensor_type: GgufTensorType,
    /// Absolute position of the payload in its file.
    pub file_offset: u64,
    /// Length of the payload in bytes.
    pub byte_len: u64,
}

impl GgufTensor {
    /// Number of scalars in the tensor.
    ///
    /// The header reader proved that the product fits, so it cannot overflow.
    #[must_use]
    pub fn elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// Metadata entries of one GGUF file, in file order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GgufMetadata {
    /// Entries in file order.
    entries: Vec<(String, GgufValue)>,
    /// Position of each key in `entries`.
    positions: BTreeMap<String, usize>,
}

impl GgufMetadata {
    /// Looks up one entry.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.positions.get(key).map(|&index| &self.entries[index].1)
    }

    /// Returns the number of entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether the file has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over all entries in file order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &GgufValue)> {
        self.entries
            .iter()
            .map(|(key, value)| (key.as_str(), value))
    }

    /// Adds an entry, refusing a key that is already present.
    fn insert(&mut self, key: String, value: GgufValue) -> Result<(), GgufError> {
        if self
            .positions
            .insert(key.clone(), self.entries.len())
            .is_some()
        {
            return Err(GgufError::InvalidMetadata {
                key,
                reason: "the key occurs twice".into(),
            });
        }
        self.entries.push((key, value));
        Ok(())
    }
}

/// Everything a GGUF file stores before its tensor payloads.
///
/// [`Self::read`] accepts any reader, so a header can also be inspected from a
/// partial download:
///
/// ```no_run
/// use transformers::checkpoint::{ArtifactLimits, gguf::GgufHeader};
///
/// let file = std::fs::File::open("model.gguf")?;
/// let bytes = file.metadata()?.len();
/// let header = GgufHeader::read(file, bytes, &ArtifactLimits::default())?;
/// for tensor in header.tensors() {
///     println!("{} {:?} {}", tensor.name, tensor.shape, tensor.tensor_type);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GgufHeader {
    /// Format version, 2 or 3.
    version: u32,
    /// Alignment of the data section and of every tensor in it.
    alignment: u64,
    /// Metadata entries.
    metadata: GgufMetadata,
    /// Tensor descriptions in file order.
    tensors: Vec<GgufTensor>,
    /// Bytes before the padding that precedes the data section.
    header_bytes: u64,
    /// Length of the complete file.
    file_bytes: u64,
}

impl GgufHeader {
    /// Reads and validates a header from the start of `input`.
    ///
    /// `file_bytes` is the length of the complete file; every tensor must lie
    /// inside it. No payload is read, so `input` may end after the header.
    ///
    /// # Errors
    ///
    /// Returns an error when the header is malformed, exceeds `limits`, or
    /// describes a tensor outside the file. See [`GgufError`].
    pub fn read(
        input: impl Read,
        file_bytes: u64,
        limits: &ArtifactLimits,
    ) -> Result<Self, GgufError> {
        let mut input = Cursor {
            input: std::io::BufReader::with_capacity(1 << 16, input),
            position: 0,
            file_bytes,
            limit: limits.max_header_bytes,
        };
        let version = read_version(&mut input)?;
        let tensor_count = read_count(&mut input, "tensor count", limits.max_tensors)?;
        let entry_count = read_count(
            &mut input,
            "metadata entry count",
            limits.max_metadata_entries,
        )?;

        let mut metadata = GgufMetadata::default();
        for index in 0..entry_count {
            let (key, value) = read_entry(&mut input, index)?;
            metadata.insert(key, value)?;
        }
        let alignment = read_alignment(&metadata)?;

        let mut names = BTreeMap::new();
        let mut described = Vec::new();
        for index in 0..tensor_count {
            let tensor = read_tensor(&mut input, index, limits.max_rank)?;
            if names.insert(tensor.name.clone(), index).is_some() {
                return Err(GgufError::InvalidTensor {
                    tensor: tensor.name,
                    reason: "the name occurs twice".into(),
                });
            }
            described.push(tensor);
        }
        let header_bytes = input.position;
        let tensors = place_tensors(described, header_bytes, alignment, file_bytes)?;
        Ok(Self {
            version,
            alignment,
            metadata,
            tensors,
            header_bytes,
            file_bytes,
        })
    }

    /// Returns the format version, 2 or 3.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Returns the alignment of the data section and of every tensor in it.
    #[must_use]
    pub const fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Returns the metadata entries.
    #[must_use]
    pub const fn metadata(&self) -> &GgufMetadata {
        &self.metadata
    }

    /// Returns the tensor descriptions in file order.
    #[must_use]
    pub fn tensors(&self) -> &[GgufTensor] {
        &self.tensors
    }

    /// Returns the header length, without the padding before the data section.
    #[must_use]
    pub const fn header_bytes(&self) -> u64 {
        self.header_bytes
    }

    /// Returns the length of the complete file.
    #[must_use]
    pub const fn file_bytes(&self) -> u64 {
        self.file_bytes
    }
}

/// Tensor description before its offset has been checked.
struct DescribedTensor {
    /// Tensor name.
    name: String,
    /// Row-major dimensions.
    shape: Vec<u64>,
    /// Storage type.
    tensor_type: GgufTensorType,
    /// Payload length.
    byte_len: u64,
    /// Offset stored in the file, relative to the data section.
    offset: u64,
}

/// Sequential reader that charges every byte against the file and the limit.
struct Cursor<R> {
    /// Buffered input.
    input: std::io::BufReader<R>,
    /// Bytes consumed so far.
    position: u64,
    /// Length of the complete file.
    file_bytes: u64,
    /// Longest header accepted.
    limit: u64,
}

impl<R: Read> Cursor<R> {
    /// Checks that `bytes` more header bytes exist and are permitted.
    fn require(&self, bytes: u64, context: &'static str) -> Result<(), GgufError> {
        let end = self.position.saturating_add(bytes);
        if end > self.file_bytes {
            return Err(GgufError::Truncated {
                context,
                position: self.position,
                needed: bytes,
            });
        }
        if end > self.limit {
            return Err(GgufError::LimitExceeded {
                kind: "header size in bytes",
                actual: end,
                limit: self.limit,
            });
        }
        Ok(())
    }

    /// Fills `target` completely.
    fn fill(&mut self, target: &mut [u8], context: &'static str) -> Result<(), GgufError> {
        let length = target.len() as u64;
        self.require(length, context)?;
        self.input.read_exact(target).map_err(|source| {
            if source.kind() == ErrorKind::UnexpectedEof {
                GgufError::Truncated {
                    context,
                    position: self.position,
                    needed: length,
                }
            } else {
                GgufError::Read { context, source }
            }
        })?;
        self.position += length;
        Ok(())
    }

    /// Appends `length` bytes to `target` after checking that they exist.
    fn append(
        &mut self,
        target: &mut Vec<u8>,
        length: u64,
        context: &'static str,
    ) -> Result<(), GgufError> {
        self.require(length, context)?;
        let start = target.len();
        // `require` bounded the length by the header limit; a 32-bit host may
        // still be unable to address it.
        let end = usize::try_from(length)
            .ok()
            .and_then(|length| start.checked_add(length))
            .ok_or(GgufError::LimitExceeded {
                kind: context,
                actual: length,
                limit: usize::MAX as u64,
            })?;
        target.resize(end, 0);
        self.fill(&mut target[start..], context)
    }

    /// Reads one fixed-width little-endian number.
    fn bytes<const N: usize>(&mut self, context: &'static str) -> Result<[u8; N], GgufError> {
        let mut bytes = [0; N];
        self.fill(&mut bytes, context)?;
        Ok(bytes)
    }

    /// Reads a `u32`.
    fn u32(&mut self, context: &'static str) -> Result<u32, GgufError> {
        self.bytes(context).map(u32::from_le_bytes)
    }

    /// Reads a `u64`.
    fn u64(&mut self, context: &'static str) -> Result<u64, GgufError> {
        self.bytes(context).map(u64::from_le_bytes)
    }

    /// Reads a length-prefixed string of at most `maximum` bytes.
    fn string(&mut self, maximum: u64, context: &'static str) -> Result<Vec<u8>, GgufError> {
        let length = self.u64(context)?;
        if length > maximum {
            return Err(GgufError::LimitExceeded {
                kind: context,
                actual: length,
                limit: maximum,
            });
        }
        let mut bytes = Vec::new();
        self.append(&mut bytes, length, context)?;
        Ok(bytes)
    }
}

/// Reads the magic bytes and the version.
fn read_version<R: Read>(input: &mut Cursor<R>) -> Result<u32, GgufError> {
    let found = input.bytes("the magic bytes")?;
    if found != MAGIC {
        return Err(GgufError::NotGguf { found });
    }
    let version = input.u32("the format version")?;
    match version {
        OLDEST_VERSION..=NEWEST_VERSION => Ok(version),
        // The reference uses the same test: a small version number written by a
        // big-endian host has its low sixteen bits clear.
        _ if version != 0 && version & 0xFFFF == 0 => Err(GgufError::BigEndian),
        _ => Err(GgufError::UnsupportedVersion { version }),
    }
}

/// Reads a non-negative 64-bit count and compares it with its limit.
fn read_count<R: Read>(
    input: &mut Cursor<R>,
    kind: &'static str,
    limit: usize,
) -> Result<u64, GgufError> {
    let actual = input.u64(kind)?;
    let limit = limit as u64;
    if actual > limit {
        // A negative count reads as a value above every limit.
        return Err(GgufError::LimitExceeded {
            kind,
            actual,
            limit,
        });
    }
    Ok(actual)
}

/// Reads one key and its value.
fn read_entry<R: Read>(
    input: &mut Cursor<R>,
    index: u64,
) -> Result<(String, GgufValue), GgufError> {
    let invalid_key = |reason: &str| GgufError::InvalidMetadata {
        key: format!("#{index}"),
        reason: reason.into(),
    };
    let key = String::from_utf8(input.string(MAX_KEY_BYTES, "a metadata key")?)
        .map_err(|_| invalid_key("the key is not UTF-8"))?;
    if key.is_empty() || key.contains('\0') {
        return Err(invalid_key("the key is empty or contains a NUL byte"));
    }
    let invalid = |reason: String| GgufError::InvalidMetadata {
        key: key.clone(),
        reason,
    };
    let id = input.u32("a metadata type")?;
    let value_type =
        GgufValueType::from_id(id).ok_or_else(|| invalid(format!("unknown value type {id}")))?;
    let value = match value_type {
        GgufValueType::Array => {
            let id = input.u32("a metadata array type")?;
            let element = GgufValueType::from_id(id)
                .ok_or_else(|| invalid(format!("unknown array element type {id}")))?;
            if element == GgufValueType::Array {
                return Err(invalid(
                    "arrays of arrays are not part of the format".into(),
                ));
            }
            GgufValue::Array(read_array(input, element, invalid)?)
        }
        GgufValueType::String => {
            GgufValue::String(GgufString(input.string(u64::MAX, "a metadata string")?))
        }
        scalar => {
            let mut bytes = [0; 8];
            let width = scalar.scalar_bytes().unwrap_or(0);
            input.fill(&mut bytes[..width], "a metadata value")?;
            if scalar == GgufValueType::Bool && bytes[0] > 1 {
                return Err(invalid(not_a_truth_value(bytes[0])));
            }
            GgufValue::from_scalar_bytes(scalar, &bytes[..width])
                .ok_or_else(|| invalid("the value has no scalar representation".into()))?
        }
    };
    Ok((key, value))
}

/// Says that a byte does not encode a truth value.
fn not_a_truth_value(byte: u8) -> String {
    format!("{byte} is not a truth value (0 or 1)")
}

/// Reads the length and the packed elements of an array.
///
/// `invalid` attaches the entry's key to a reason.
fn read_array<R: Read>(
    input: &mut Cursor<R>,
    element: GgufValueType,
    invalid: impl Fn(String) -> GgufError,
) -> Result<GgufArray, GgufError> {
    /// Part of the header named by errors.
    const CONTEXT: &str = "a metadata array";
    let length = input.u64(CONTEXT)?;
    let mut bytes = Vec::new();
    match element.scalar_bytes() {
        Some(width) => {
            let total = length.saturating_mul(width as u64);
            input.append(&mut bytes, total, CONTEXT)?;
            if element == GgufValueType::Bool
                && let Some(byte) = bytes.iter().find(|&&byte| byte > 1)
            {
                return Err(invalid(not_a_truth_value(*byte)));
            }
            Ok(GgufArray::scalars(element, bytes))
        }
        None => {
            // Each string needs at least its length field, which bounds the
            // count before the first allocation.
            input.require(length.saturating_mul(8), CONTEXT)?;
            let mut ends = Vec::new();
            for _ in 0..length {
                let string = input.u64(CONTEXT)?;
                input.append(&mut bytes, string, CONTEXT)?;
                ends.push(bytes.len());
            }
            Ok(GgufArray::strings(bytes, ends))
        }
    }
}

/// Returns the declared or default alignment.
fn read_alignment(metadata: &GgufMetadata) -> Result<u64, GgufError> {
    match metadata.get(ALIGNMENT_KEY) {
        None => Ok(DEFAULT_ALIGNMENT),
        Some(&GgufValue::U32(alignment)) if is_valid_alignment(alignment.into()) => {
            Ok(alignment.into())
        }
        Some(GgufValue::U32(alignment)) => Err(GgufError::InvalidMetadata {
            key: ALIGNMENT_KEY.into(),
            reason: format!("{alignment} is not a power of two"),
        }),
        Some(other) => Err(GgufError::MetadataType {
            key: ALIGNMENT_KEY.into(),
            expected: "u32",
            found: other.value_type(),
        }),
    }
}

/// Reduces stored dimensions, fastest first, to those that are not padding.
///
/// A tensor without dimensions holds one element, as one of the shape `[1]`.
fn remove_padding(stored: &mut Vec<u64>) {
    if stored.is_empty() {
        stored.push(1);
    }
    while stored.len() > 1 && stored.last() == Some(&1) {
        stored.pop();
    }
}

/// Reads one tensor description and computes its payload length.
fn read_tensor<R: Read>(
    input: &mut Cursor<R>,
    index: u64,
    max_rank: usize,
) -> Result<DescribedTensor, GgufError> {
    let invalid_name = |reason: &str| GgufError::InvalidTensor {
        tensor: format!("#{index}"),
        reason: reason.into(),
    };
    let name = String::from_utf8(input.string(MAX_NAME_BYTES - 1, "a tensor name")?)
        .map_err(|_| invalid_name("the name is not UTF-8"))?;
    if name.is_empty() || name.contains('\0') {
        return Err(invalid_name("the name is empty or contains a NUL byte"));
    }
    let invalid = |reason: String| GgufError::InvalidTensor {
        tensor: name.clone(),
        reason,
    };

    /// Part of the header named by errors.
    const SHAPE: &str = "a tensor shape";
    let rank = input.u32(SHAPE)?;
    if rank as usize > MAX_RANK {
        return Err(invalid(format!("rank {rank} exceeds {MAX_RANK}")));
    }
    // Stored order: fastest dimension first.
    let mut stored = Vec::with_capacity(MAX_RANK);
    for _ in 0..rank {
        let dimension = input.u64(SHAPE)?;
        if dimension > i64::MAX as u64 {
            return Err(invalid(format!(
                "dimension {} is negative",
                dimension as i64
            )));
        }
        stored.push(dimension);
    }
    remove_padding(&mut stored);
    if stored.len() > max_rank {
        return Err(invalid(format!("rank {} exceeds {max_rank}", stored.len())));
    }

    let id = input.u32("a tensor type")?;
    let tensor_type = GgufTensorType::from_id(id).ok_or_else(|| {
        invalid(format!(
            "tensor type {id} is unknown to the pinned ggml release or was removed from it"
        ))
    })?;
    let row = stored.first().copied().unwrap_or(1);
    let byte_len = element_count(&stored)
        .ok_or(TensorSizeError::Overflow)
        .and_then(|elements| tensor_bytes(row, elements, tensor_type.geometry()))
        .map_err(|error| {
            invalid(match error {
                TensorSizeError::Overflow => {
                    format!("the size of dimensions {stored:?} overflows")
                }
                TensorSizeError::PartialBlock => format!(
                    "a row of {row} scalars is not a whole number of {tensor_type} blocks \
                     of {}",
                    tensor_type.block_elements()
                ),
            })
        })?;
    let offset = input.u64("a tensor offset")?;
    stored.reverse();
    Ok(DescribedTensor {
        name,
        shape: stored,
        tensor_type,
        byte_len,
        offset,
    })
}

/// Checks every stored offset and turns it into a position in the file.
fn place_tensors(
    described: Vec<DescribedTensor>,
    header_bytes: u64,
    alignment: u64,
    file_bytes: u64,
) -> Result<Vec<GgufTensor>, GgufError> {
    let mut tensors = Vec::with_capacity(described.len());
    let mut expected = Some(0);
    let data_start = align_up(header_bytes, alignment);
    for tensor in described {
        let invalid = |reason: String| GgufError::InvalidTensor {
            tensor: tensor.name.clone(),
            reason,
        };
        let (Some(position), Some(data_start)) = (expected, data_start) else {
            return Err(invalid("its position overflows".into()));
        };
        if tensor.offset != position {
            return Err(invalid(format!(
                "its offset is {}, but the tensors before it end at {position}",
                tensor.offset
            )));
        }
        let (file_offset, end) =
            tensor_interval(data_start, tensor.offset, tensor.byte_len, file_bytes).ok_or_else(
                || {
                    invalid(format!(
                        "its {} bytes at offset {} of the data section (which starts at \
                         {data_start}) leave the file of {file_bytes} bytes",
                        tensor.byte_len, tensor.offset
                    ))
                },
            )?;
        expected = align_up(end - data_start, alignment);
        tensors.push(GgufTensor {
            name: tensor.name,
            shape: tensor.shape,
            tensor_type: tensor.tensor_type,
            file_offset,
            byte_len: tensor.byte_len,
        });
    }
    Ok(tensors)
}

#[cfg(test)]
#[path = "header_tests.rs"]
mod tests;
