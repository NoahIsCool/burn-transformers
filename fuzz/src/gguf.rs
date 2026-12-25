//! GGUF files as lists of parts, for the harnesses that write and damage them.
//!
//! The layout is that of [`transformers::checkpoint::gguf::GgufHeader`]: the
//! magic, the version, and two counts; the metadata entries; the descriptions
//! of the tensors; and their payloads at aligned offsets.

use transformers::checkpoint::{
    ArtifactLimits,
    gguf::{GgufHeader, GgufValue, GgufValueType},
};

/// Alignment of files that do not state one.
pub(crate) const DEFAULT_ALIGNMENT: usize = 32;

/// Number of the string type.
pub(crate) const STRING: u32 = 8;

/// Number of the array type.
pub(crate) const ARRAY: u32 = 9;

/// Bytes of a scalar by the number of its type; zero for strings and arrays.
pub(crate) const SCALAR_BYTES: [usize; 13] = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];

/// A metadata value as a file stores it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Stored {
    /// A scalar or a string.
    One(
        /// Number of the type.
        u32,
        /// Bytes of the value.
        Vec<u8>,
    ),
    /// An array.
    Many(
        /// Number of the element type.
        u32,
        /// Bytes of every element.
        Vec<Vec<u8>>,
    ),
}

impl Stored {
    /// Takes a value apart that the library has read.
    pub(crate) fn of(value: &GgufValue) -> Self {
        let kind = number(value.value_type());
        let bytes = match value {
            GgufValue::U8(value) => value.to_le_bytes().to_vec(),
            GgufValue::I8(value) => value.to_le_bytes().to_vec(),
            GgufValue::U16(value) => value.to_le_bytes().to_vec(),
            GgufValue::I16(value) => value.to_le_bytes().to_vec(),
            GgufValue::U32(value) => value.to_le_bytes().to_vec(),
            GgufValue::I32(value) => value.to_le_bytes().to_vec(),
            GgufValue::F32(value) => value.to_le_bytes().to_vec(),
            GgufValue::Bool(value) => vec![u8::from(*value)],
            GgufValue::String(value) => value.as_bytes().to_vec(),
            GgufValue::U64(value) => value.to_le_bytes().to_vec(),
            GgufValue::I64(value) => value.to_le_bytes().to_vec(),
            GgufValue::F64(value) => value.to_le_bytes().to_vec(),
            GgufValue::Array(array) => {
                let elements = array.iter().map(|element| match Self::of(&element) {
                    Self::One(_, bytes) => bytes,
                    Self::Many(..) => panic!("an array inside an array"),
                });
                return Self::Many(number(array.element_type()), elements.collect());
            }
            other => panic!("a type that the format does not have: {other:?}"),
        };
        Self::One(kind, bytes)
    }
}

/// Returns the number that stands for a type in a file.
fn number(kind: GgufValueType) -> u32 {
    (0..13)
        .find(|&number| GgufValueType::from_id(number) == Some(kind))
        .expect("every type has a number")
}

/// A tensor with its payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Tensor {
    /// Name.
    pub(crate) name: String,
    /// Extents in the stored order: the fastest dimension first.
    pub(crate) extents: Vec<u64>,
    /// Number of the type.
    pub(crate) kind: u32,
    /// Stored bytes.
    pub(crate) payload: Vec<u8>,
}

/// Everything that a file contains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Contents {
    /// Alignment of the payloads; the metadata state it if it is not the default.
    pub(crate) alignment: usize,
    /// Keys and values in file order.
    pub(crate) entries: Vec<(String, Stored)>,
    /// Tensors in file order.
    pub(crate) tensors: Vec<Tensor>,
}

impl Contents {
    /// Takes a well-formed file apart.
    pub(crate) fn read(file: &[u8]) -> Self {
        let header = GgufHeader::read(file, file.len() as u64, &ArtifactLimits::default())
            .expect("a well-formed file");
        let entries = header
            .metadata()
            .iter()
            .map(|(key, value)| (key.to_owned(), Stored::of(value)));
        let tensors = header.tensors().iter().map(|tensor| {
            let start = tensor.file_offset as usize;
            Tensor {
                name: tensor.name.clone(),
                extents: tensor.shape.iter().rev().copied().collect(),
                kind: tensor.tensor_type.id(),
                payload: file[start..start + tensor.byte_len as usize].to_vec(),
            }
        });
        Self {
            alignment: header.alignment() as usize,
            entries: entries.collect(),
            tensors: tensors.collect(),
        }
    }

    /// Writes a file with the given version.
    pub(crate) fn write(&self, version: u32) -> Written {
        let mut file = Written::default();
        file.bytes.extend_from_slice(b"GGUF");
        file.number(version.into(), 4);
        file.number(self.tensors.len() as u64, 8);
        file.number(self.entries.len() as u64, 8);
        for (key, value) in &self.entries {
            file.text(key.as_bytes());
            file.value(value);
        }
        let mut offset = 0;
        for tensor in &self.tensors {
            file.text(tensor.name.as_bytes());
            file.number(tensor.extents.len() as u64, 4);
            for &extent in &tensor.extents {
                file.number(extent, 8);
            }
            file.number(tensor.kind.into(), 4);
            file.number(offset as u64, 8);
            offset += tensor.payload.len().next_multiple_of(self.alignment);
        }
        for tensor in &self.tensors {
            let padded = file.bytes.len().next_multiple_of(self.alignment);
            file.bytes.resize(padded, 0);
            file.bytes.extend_from_slice(&tensor.payload);
        }
        file
    }
}

/// A written file that remembers where its numbers are.
#[derive(Debug, Clone, Default)]
pub(crate) struct Written {
    /// The complete file.
    pub(crate) bytes: Vec<u8>,
    /// Position and width of every number of the header.
    pub(crate) numbers: Vec<(usize, usize)>,
}

impl Written {
    /// Appends the lowest `width` bytes of a number.
    fn number(&mut self, value: u64, width: usize) {
        self.numbers.push((self.bytes.len(), width));
        self.bytes.extend_from_slice(&value.to_le_bytes()[..width]);
    }

    /// Appends a text behind its length.
    fn text(&mut self, text: &[u8]) {
        self.number(text.len() as u64, 8);
        self.bytes.extend_from_slice(text);
    }

    /// Appends one element, which has a length only if it is a string.
    fn element(&mut self, kind: u32, bytes: &[u8]) {
        if kind == STRING {
            self.text(bytes);
        } else {
            self.bytes.extend_from_slice(bytes);
        }
    }

    /// Appends the type and the content of a value.
    fn value(&mut self, value: &Stored) {
        match value {
            Stored::One(kind, bytes) => {
                self.number((*kind).into(), 4);
                self.element(*kind, bytes);
            }
            Stored::Many(kind, elements) => {
                self.number(ARRAY.into(), 4);
                self.number((*kind).into(), 4);
                self.number(elements.len() as u64, 8);
                for element in elements {
                    self.element(*kind, element);
                }
            }
        }
    }
}

/// Decodes standard base64, the form in which fixtures contain files.
pub(crate) fn from_base64(text: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(text.len() / 4 * 3);
    let (mut buffer, mut bits) = (0_u32, 0);
    for symbol in text.bytes() {
        let digit = match symbol {
            b'A'..=b'Z' => symbol - b'A',
            b'a'..=b'z' => symbol - b'a' + 26,
            b'0'..=b'9' => symbol - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            other => panic!("not base64: {other}"),
        };
        buffer = (buffer << 6) | u32::from(digit);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((buffer >> bits) as u8);
        }
    }
    bytes
}

#[cfg(test)]
#[path = "gguf_tests.rs"]
mod tests;
