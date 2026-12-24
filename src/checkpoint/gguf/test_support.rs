//! Writer for small GGUF files used by the tests of this crate.
//!
//! The writer follows `gguf.cpp`: metadata first, then tensor descriptions,
//! then padding and the payloads at their running aligned offsets. Tests change
//! its fields or the finished bytes to build malformed files.

use super::GgufTensorType;

/// One tensor to be written.
#[derive(Debug, Clone)]
pub(crate) struct TensorEntry {
    /// Tensor name.
    pub(crate) name: String,
    /// Row-major dimensions.
    pub(crate) shape: Vec<u64>,
    /// Number of the storage type.
    pub(crate) type_id: u32,
    /// Payload bytes.
    pub(crate) payload: Vec<u8>,
    /// Offset to store instead of the correct one.
    pub(crate) forged_offset: Option<u64>,
}

/// Collects metadata and tensors and serializes them.
#[derive(Debug, Clone)]
pub(crate) struct GgufBuilder {
    /// Format version to store.
    pub(crate) version: u32,
    /// Alignment used for padding (`general.alignment` is written separately).
    pub(crate) alignment: usize,
    /// Keys with their serialized type and value.
    pub(crate) entries: Vec<(String, Vec<u8>)>,
    /// Tensors in file order.
    pub(crate) tensors: Vec<TensorEntry>,
}

/// Serializes a length-prefixed string.
fn string_bytes(value: &[u8]) -> Vec<u8> {
    let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(value);
    bytes
}

impl GgufBuilder {
    /// Starts an empty version 3 file with the default alignment.
    pub(crate) fn new() -> Self {
        Self {
            version: 3,
            alignment: 32,
            entries: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// Adds an entry from its type number and serialized value.
    pub(crate) fn raw(mut self, key: &str, type_id: u32, value: &[u8]) -> Self {
        let mut bytes = type_id.to_le_bytes().to_vec();
        bytes.extend_from_slice(value);
        self.entries.push((key.to_owned(), bytes));
        self
    }

    /// Adds an array entry from its element type number and packed elements.
    fn array(self, key: &str, element: u32, length: usize, packed: &[u8]) -> Self {
        let mut bytes = element.to_le_bytes().to_vec();
        bytes.extend_from_slice(&(length as u64).to_le_bytes());
        bytes.extend_from_slice(packed);
        self.raw(key, 9, &bytes)
    }

    /// Adds a `u32` entry.
    pub(crate) fn u32(self, key: &str, value: u32) -> Self {
        self.raw(key, 4, &value.to_le_bytes())
    }

    /// Adds an `f32` entry.
    pub(crate) fn f32(self, key: &str, value: f32) -> Self {
        self.raw(key, 6, &value.to_le_bytes())
    }

    /// Adds a truth value.
    pub(crate) fn bool(self, key: &str, value: bool) -> Self {
        self.raw(key, 7, &[u8::from(value)])
    }

    /// Adds a string entry.
    pub(crate) fn string(self, key: &str, value: &str) -> Self {
        self.raw(key, 8, &string_bytes(value.as_bytes()))
    }

    /// Adds an array of strings.
    pub(crate) fn strings<S: AsRef<[u8]>>(self, key: &str, values: &[S]) -> Self {
        let packed: Vec<u8> = values
            .iter()
            .flat_map(|value| string_bytes(value.as_ref()))
            .collect();
        self.array(key, 8, values.len(), &packed)
    }

    /// Adds an array of `i32`.
    pub(crate) fn i32s(self, key: &str, values: &[i32]) -> Self {
        let packed: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.array(key, 5, values.len(), &packed)
    }

    /// Adds an array of `f32`.
    pub(crate) fn f32s(self, key: &str, values: &[f32]) -> Self {
        let packed: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.array(key, 6, values.len(), &packed)
    }

    /// Adds an array of truth values.
    pub(crate) fn bools(self, key: &str, values: &[bool]) -> Self {
        let packed: Vec<u8> = values.iter().map(|&value| u8::from(value)).collect();
        self.array(key, 7, values.len(), &packed)
    }

    /// Adds a tensor with row-major dimensions and an already encoded payload.
    pub(crate) fn tensor(
        mut self,
        name: &str,
        shape: &[u64],
        tensor_type: GgufTensorType,
        payload: Vec<u8>,
    ) -> Self {
        self.tensors.push(TensorEntry {
            name: name.to_owned(),
            shape: shape.to_vec(),
            type_id: tensor_type.id(),
            payload,
            forged_offset: None,
        });
        self
    }

    /// Adds an F32 tensor from its values.
    pub(crate) fn tensor_f32(self, name: &str, shape: &[u64], values: &[f32]) -> Self {
        let payload = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.tensor(name, shape, GgufTensorType::F32, payload)
    }

    /// Serializes the header and the payloads.
    pub(crate) fn build(&self) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&self.version.to_le_bytes());
        bytes.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        for (key, value) in &self.entries {
            bytes.extend_from_slice(&string_bytes(key.as_bytes()));
            bytes.extend_from_slice(value);
        }
        let mut offset = 0;
        for tensor in &self.tensors {
            bytes.extend_from_slice(&string_bytes(tensor.name.as_bytes()));
            bytes.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
            for dimension in tensor.shape.iter().rev() {
                bytes.extend_from_slice(&dimension.to_le_bytes());
            }
            bytes.extend_from_slice(&tensor.type_id.to_le_bytes());
            let stored = tensor.forged_offset.unwrap_or(offset);
            bytes.extend_from_slice(&stored.to_le_bytes());
            offset += tensor.payload.len().next_multiple_of(self.alignment) as u64;
        }
        for tensor in &self.tensors {
            bytes.resize(bytes.len().next_multiple_of(self.alignment), 0);
            bytes.extend_from_slice(&tensor.payload);
        }
        bytes
    }
}
