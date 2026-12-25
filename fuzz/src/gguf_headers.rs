//! GGUF headers against an independent parser.
//!
//! A GGUF header is binary: it states every count, length, type, extent, and
//! offset as a number of its own. The first input byte selects how a file is
//! made:
//!
//! - **Raw files** consist of a valid magic and version and then the input.
//! - **Written files** contain up to four metadata entries and four tensors of
//!   any type, with a default or custom alignment. Up to three damages follow:
//!   a number becomes a neighbor or a boundary value, a byte changes, or the
//!   end of the file is cut off or extended.
//!
//! [`reference`] parses the same bytes. It restates the format over a slice,
//! with 128-bit numbers instead of overflow checks, and must agree with
//! [`GgufHeader::read`] on whether a file is accepted, under tight and under
//! generous limits, and on everything that an accepted file contains.

use transformers::checkpoint::{ArtifactLimits, gguf::GgufHeader};

use crate::{
    Bytes,
    gguf::{ARRAY, Contents, DEFAULT_ALIGNMENT, SCALAR_BYTES, STRING, Stored, Tensor},
};

/// Number, scalars per block, and bytes per block of every tensor type.
///
/// Copied from `GGML_QUANT_SIZES` in `gguf-py/gguf/constants.py` at the commit
/// that the library names.
const TYPES: [(u32, u64, u64); 37] = [
    (0, 1, 4),
    (1, 1, 2),
    (2, 32, 18),
    (3, 32, 20),
    (6, 32, 22),
    (7, 32, 24),
    (8, 32, 34),
    (9, 32, 36),
    (10, 256, 84),
    (11, 256, 110),
    (12, 256, 144),
    (13, 256, 176),
    (14, 256, 210),
    (15, 256, 292),
    (16, 256, 66),
    (17, 256, 74),
    (18, 256, 98),
    (19, 256, 50),
    (20, 32, 18),
    (21, 256, 110),
    (22, 256, 82),
    (23, 256, 136),
    (24, 1, 1),
    (25, 1, 2),
    (26, 1, 4),
    (27, 1, 8),
    (28, 1, 8),
    (29, 256, 56),
    (30, 1, 2),
    (34, 256, 54),
    (35, 256, 66),
    (39, 32, 17),
    (40, 64, 36),
    (41, 128, 18),
    (42, 64, 18),
    (43, 1, 1),
    (143, 128, 28),
];

/// Values that are special as a count, a length, a type, an extent, or an offset.
const BOUNDARIES: [u64; 16] = [
    0,
    1,
    2,
    4,
    7,
    8,
    9,
    13,
    31,
    33,
    1 << 31,
    (1 << 32) + 1,
    1 << 58,
    i64::MAX as u64,
    1 << 63,
    u64::MAX,
];

/// Names for keys and tensors, with one that both lists are likely to repeat.
const NAMES: [&str; 6] = [
    "blk.0.attn_q.weight",
    "general.architecture",
    "é",
    "a",
    "blk.0.attn_q.weight",
    "",
];

/// Largest payload that is written for one tensor; ordinary extents need less.
const MAX_PAYLOAD: u64 = 1 << 14;

/// Mode bytes from here on select a written file.
const WRITTEN: u8 = 64;

/// What the reference parser reads.
#[derive(Debug, PartialEq, Eq)]
struct Expected {
    /// Version of the format.
    version: u128,
    /// Alignment of the data section and of every tensor.
    alignment: u128,
    /// Bytes before the padding.
    header_bytes: usize,
    /// Keys and values.
    entries: Vec<(String, Stored)>,
    /// Tensors.
    tensors: Vec<ExpectedTensor>,
}

/// A tensor as the reference parser reads it.
#[derive(Debug, PartialEq, Eq)]
struct ExpectedTensor {
    /// Name.
    name: String,
    /// Extents in row-major order.
    shape: Vec<u64>,
    /// Number of the type.
    kind: u32,
    /// Position in the file.
    position: u128,
    /// Length in the file.
    bytes: u128,
}

/// Reads one item after another from a complete file.
struct Slice<'a> {
    /// The part of the file that a header may occupy.
    file: &'a [u8],
    /// Bytes read so far.
    position: usize,
}

impl<'a> Slice<'a> {
    /// Takes the next `length` bytes.
    fn take(&mut self, length: u128) -> Option<&'a [u8]> {
        let rest = &self.file[self.position..];
        if length > rest.len() as u128 {
            return None;
        }
        self.position += length as usize;
        Some(&rest[..length as usize])
    }

    /// Takes a little-endian number.
    fn number(&mut self, width: u128) -> Option<u128> {
        let bytes = self.take(width)?;
        Some(
            bytes
                .iter()
                .rev()
                .fold(0, |value, &byte| value * 256 + u128::from(byte)),
        )
    }

    /// Takes a string behind its length.
    fn string(&mut self) -> Option<&'a [u8]> {
        let length = self.number(8)?;
        self.take(length)
    }

    /// Takes the name of an entry or a tensor.
    fn name(&mut self, longest: usize) -> Option<String> {
        let bytes = self.string()?;
        let valid = !bytes.is_empty() && bytes.len() <= longest && !bytes.contains(&0);
        String::from_utf8(bytes.to_vec()).ok().filter(|_| valid)
    }

    /// Takes a value of the given type, which is not an array.
    fn element(&mut self, kind: u32) -> Option<Vec<u8>> {
        let bytes = if kind == STRING {
            self.string()?
        } else {
            self.take(SCALAR_BYTES[kind as usize] as u128)?
        };
        /// Number of the type for truth values.
        const BOOL: u32 = 7;
        (kind != BOOL || bytes[0] <= 1).then(|| bytes.to_vec())
    }

    /// Takes the number of a type of metadata.
    fn kind(&mut self) -> Option<u32> {
        let kind = self.number(4)?;
        (kind < SCALAR_BYTES.len() as u128).then_some(kind as u32)
    }

    /// Takes the type and the content of an entry.
    fn value(&mut self) -> Option<Stored> {
        let kind = self.kind()?;
        if kind != ARRAY {
            return self.element(kind).map(|bytes| Stored::One(kind, bytes));
        }
        let kind = self.kind().filter(|&kind| kind != ARRAY)?;
        let count = self.number(8)?;
        // Every element takes at least one byte.
        if count > self.file.len() as u128 {
            return None;
        }
        let elements = (0..count).map(|_| self.element(kind));
        elements
            .collect::<Option<_>>()
            .map(|elements| Stored::Many(kind, elements))
    }
}

/// Returns the alignment that the metadata state, unless it is invalid.
fn alignment(entries: &[(String, Stored)]) -> Option<u128> {
    /// Number of the type `u32`.
    const U32: u32 = 4;
    let stated = entries.iter().find(|(key, _)| key == "general.alignment");
    let Some((_, value)) = stated else {
        return Some(DEFAULT_ALIGNMENT as u128);
    };
    let Stored::One(U32, bytes) = value else {
        return None;
    };
    let alignment = u32::from_le_bytes(bytes[..].try_into().ok()?);
    (alignment.count_ones() == 1).then_some(alignment.into())
}

/// Parses a complete file, or returns `None` if it must be refused.
fn reference(file: &[u8], limits: &ArtifactLimits) -> Option<Expected> {
    let longest = file.len().min(limits.max_header_bytes as usize);
    let mut input = Slice {
        file: &file[..longest],
        position: 0,
    };
    if input.take(4)? != b"GGUF" {
        return None;
    }
    let version = input.number(4)?;
    let tensor_count = input.number(8)?;
    let entry_count = input.number(8)?;
    if !(2..=3).contains(&version)
        || tensor_count > limits.max_tensors as u128
        || entry_count > limits.max_metadata_entries as u128
    {
        return None;
    }

    let mut entries: Vec<(String, Stored)> = Vec::new();
    for _ in 0..entry_count {
        let key = input.name(65_535)?;
        if entries.iter().any(|(other, _)| *other == key) {
            return None;
        }
        entries.push((key, input.value()?));
    }
    let alignment = alignment(&entries)?;

    let mut tensors: Vec<ExpectedTensor> = Vec::new();
    let mut offset = 0;
    for _ in 0..tensor_count {
        let name = input.name(63)?;
        if tensors.iter().any(|other| other.name == name) {
            return None;
        }
        let rank = input.number(4)?;
        if rank > 4 {
            return None;
        }
        let mut shape = Vec::new();
        let mut elements = 1;
        for _ in 0..rank {
            let extent = input.number(8)?;
            elements *= extent;
            if extent > i64::MAX as u128 || elements > u64::MAX as u128 {
                return None;
            }
            shape.push(extent as u64);
        }
        let number = input.number(4)?;
        let &(kind, scalars, size) = TYPES
            .iter()
            .find(|(kind, ..)| u128::from(*kind) == number)?;
        let row = shape.first().copied().unwrap_or(1);
        let bytes = elements / u128::from(scalars) * u128::from(size);
        if row % scalars != 0
            || elements > i64::MAX as u128
            || bytes > i64::MAX as u128
            || input.number(8)? != offset
        {
            return None;
        }
        // Dimensions of one behind the others are padding, but one remains.
        let rank = shape.iter().rposition(|&extent| extent != 1);
        shape.resize(rank.unwrap_or(0) + 1, 1);
        if shape.len() > limits.max_rank {
            return None;
        }
        shape.reverse();
        tensors.push(ExpectedTensor {
            name,
            shape,
            kind,
            position: offset,
            bytes,
        });
        offset = (offset + bytes).next_multiple_of(alignment);
    }
    let start = (input.position as u128).next_multiple_of(alignment);
    for tensor in &mut tensors {
        tensor.position += start;
        if tensor.position + tensor.bytes > file.len() as u128 {
            return None;
        }
    }
    Some(Expected {
        version,
        alignment,
        header_bytes: input.position,
        entries,
        tensors,
    })
}

/// Restates what the library has read in the terms of the reference parser.
fn found(header: &GgufHeader) -> Expected {
    let tensors = header.tensors().iter().map(|tensor| ExpectedTensor {
        name: tensor.name.clone(),
        shape: tensor.shape.clone(),
        kind: tensor.tensor_type.id(),
        position: tensor.file_offset.into(),
        bytes: tensor.byte_len.into(),
    });
    Expected {
        version: header.version().into(),
        alignment: header.alignment().into(),
        header_bytes: header.header_bytes() as usize,
        entries: header
            .metadata()
            .iter()
            .map(|(key, value)| (key.to_owned(), Stored::of(value)))
            .collect(),
        tensors: tensors.collect(),
    }
}

/// Reads a file with the library and compares the result with the reference.
///
/// Returns whether the file is accepted.
fn check(file: &[u8], limits: &ArtifactLimits) -> bool {
    let header = GgufHeader::read(file, file.len() as u64, limits);
    let expected = reference(file, limits);
    match (&header, &expected) {
        (Ok(header), Some(expected)) => {
            assert_eq!(found(header), *expected);
            assert_eq!(header.file_bytes(), file.len() as u64);
            // Values are compared by their place or their bytes: NaN differs from itself.
            for (key, value) in header.metadata().iter() {
                let stored = header.metadata().get(key);
                assert!(stored.is_some_and(|stored| std::ptr::eq(stored, value)));
            }
            // The header alone suffices to describe the complete file.
            let start = &file[..expected.header_bytes];
            let again = GgufHeader::read(start, file.len() as u64, limits);
            assert_eq!(found(&again.expect("the same header")), *expected);
        }
        (Err(error), None) => assert!(!error.to_string().is_empty()),
        _ => panic!("the library reads {header:?}, but the reference {expected:?}"),
    }
    expected.is_some()
}

/// Decodes limits that sometimes bind.
fn limits(bytes: &mut Bytes<'_>) -> ArtifactLimits {
    if bytes.byte() < 224 {
        return ArtifactLimits::default();
    }
    ArtifactLimits {
        max_header_bytes: bytes.pick(&[128, 512, 1 << 16]),
        max_tensors: bytes.pick(&[1, 2, 64]),
        max_metadata_entries: bytes.pick(&[1, 2, 64]),
        max_rank: bytes.pick(&[0, 1, 3, 8]),
        ..ArtifactLimits::default()
    }
}

/// Chooses a name, mostly the one that belongs to `index`.
fn name(bytes: &mut Bytes<'_>, index: usize) -> String {
    match bytes.byte() {
        250 => "x".repeat(63),
        251 => "x".repeat(64),
        252.. => bytes.pick(&NAMES).to_owned(),
        _ => NAMES[index].to_owned(),
    }
}

/// Decodes a scalar or a string.
fn element(bytes: &mut Bytes<'_>, kind: u32) -> Vec<u8> {
    /// Number of the type for truth values.
    const BOOL: u32 = 7;
    match kind {
        STRING => {
            let length = bytes.below(9);
            bytes.take(length).to_vec()
        }
        BOOL => vec![u8::from(bytes.flag())],
        _ => {
            let mut value = vec![0; SCALAR_BYTES[kind as usize]];
            value.fill_with(|| bytes.byte());
            value
        }
    }
}

/// Decodes a value of any type.
fn value(bytes: &mut Bytes<'_>) -> Stored {
    /// Numbers of all types except the array.
    const ELEMENTS: [u32; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12];
    let list = bytes.byte() >= 192;
    let kind = bytes.pick(&ELEMENTS);
    if list {
        let count = bytes.below(5);
        Stored::Many(kind, (0..count).map(|_| element(bytes, kind)).collect())
    } else {
        Stored::One(kind, element(bytes, kind))
    }
}

/// Decodes a tensor whose payload fits its description, unless it is too large.
fn tensor(bytes: &mut Bytes<'_>, index: usize) -> Tensor {
    let name = name(bytes, index);
    let (kind, scalars, size) = bytes.pick(&TYPES);
    let rank = bytes.below(5);
    let extents: Vec<u64> = (0..rank)
        .map(|axis| match bytes.byte() {
            250.. => bytes.pick(&BOUNDARIES),
            count if axis == 0 => u64::from(count % 3) * scalars,
            count => u64::from(count % 4),
        })
        .collect();
    let elements = extents
        .iter()
        .fold(1, |product: u64, &extent| product.saturating_mul(extent));
    let length = (elements / scalars).saturating_mul(size).min(MAX_PAYLOAD);
    Tensor {
        name,
        extents,
        kind,
        payload: vec![0xab; length as usize],
    }
}

/// Decodes a position below `bound`, which may exceed 256.
fn position(bytes: &mut Bytes<'_>, bound: usize) -> usize {
    (usize::from(bytes.byte()) * 256 + usize::from(bytes.byte())) % bound
}

/// Writes a file and damages it up to three times.
fn written(bytes: &mut Bytes<'_>) -> Vec<u8> {
    let alignment = bytes.pick(&[DEFAULT_ALIGNMENT, DEFAULT_ALIGNMENT, 1, 8, 256]);
    let count = bytes.below(5);
    let mut entries: Vec<_> = (0..count)
        .map(|index| (name(bytes, index), value(bytes)))
        .collect();
    if alignment != DEFAULT_ALIGNMENT {
        let value = Stored::One(4, (alignment as u32).to_le_bytes().to_vec());
        entries.push(("general.alignment".into(), value));
    }
    let count = bytes.below(5);
    let contents = Contents {
        alignment,
        entries,
        tensors: (0..count).map(|index| tensor(bytes, index)).collect(),
    };
    let file = contents.write(bytes.pick(&[3, 3, 2]));
    let (mut file, numbers) = (file.bytes, file.numbers);
    for _ in 0..bytes.below(4) {
        let kind = bytes.below(6);
        match kind {
            0..=2 => {
                let (start, width) = numbers[position(bytes, numbers.len())];
                // An earlier damage may have cut the number off.
                let Some(stored) = file.get_mut(start..start + width) else {
                    continue;
                };
                let mut old = [0; 8];
                old[..width].copy_from_slice(stored);
                let old = u64::from_le_bytes(old);
                let new = match kind {
                    0 => old.wrapping_add(1),
                    1 => old.wrapping_sub(1),
                    _ => bytes.pick(&BOUNDARIES),
                };
                stored.copy_from_slice(&new.to_le_bytes()[..width]);
            }
            3 if !file.is_empty() => {
                let index = position(bytes, file.len());
                file[index] = bytes.byte();
            }
            4 => {
                let length = position(bytes, file.len() + 1);
                file.truncate(length);
            }
            _ => file.resize(file.len() + bytes.below(65), 0),
        }
    }
    file
}

/// Makes a file from the input and compares both parsers; returns whether they accept it.
///
/// Byte layout: a mode byte (from 64 on a written file), one byte or five for
/// the limits, and then the raw file or the choices of the writer.
pub fn exercise(input: &[u8]) -> bool {
    let mut bytes = Bytes::new(input);
    let mode = bytes.byte();
    let limits = limits(&mut bytes);
    let file = if mode < WRITTEN {
        let mut file = b"GGUF\x03\0\0\0".to_vec();
        file.extend_from_slice(bytes.take(crate::MAX_INPUT_BYTES));
        file
    } else {
        written(&mut bytes)
    };
    check(&file, &limits)
}

#[cfg(test)]
#[path = "gguf_headers_tests.rs"]
mod tests;
