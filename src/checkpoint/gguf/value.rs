//! Typed metadata values of a GGUF header.
//!
//! A header stores each value as a type number followed by its little-endian
//! bytes; a string is a 64-bit length and that many bytes, and an array is an
//! element type, a 64-bit length, and the packed elements. The reader keeps
//! arrays packed (a tokenizer has several arrays of a few hundred thousand
//! entries) and converts single elements on access.
//!
//! The format calls strings UTF-8, but the reference reader does not check it
//! and some token lists hold raw bytes. [`GgufString`] therefore keeps bytes and
//! converts on request.

use std::fmt;

/// Type number of one metadata value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GgufValueType {
    /// 8-bit unsigned integer (number 0).
    U8,
    /// 8-bit signed integer (number 1).
    I8,
    /// 16-bit unsigned integer (number 2).
    U16,
    /// 16-bit signed integer (number 3).
    I16,
    /// 32-bit unsigned integer (number 4).
    U32,
    /// 32-bit signed integer (number 5).
    I32,
    /// 32-bit float (number 6).
    F32,
    /// Truth value in one byte (number 7).
    Bool,
    /// Byte string with a 64-bit length (number 8).
    String,
    /// Array of one non-array element type (number 9).
    Array,
    /// 64-bit unsigned integer (number 10).
    U64,
    /// 64-bit signed integer (number 11).
    I64,
    /// 64-bit float (number 12).
    F64,
}

impl GgufValueType {
    /// Looks up a value type by the number stored in the file.
    #[must_use]
    pub const fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => return None,
        })
    }

    /// Returns the name used in diagnostics, such as `u32`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::Bool => "bool",
            Self::String => "string",
            Self::Array => "array",
            Self::U64 => "u64",
            Self::I64 => "i64",
            Self::F64 => "f64",
        }
    }

    /// Bytes of one packed element, or `None` for strings and arrays.
    pub(super) const fn scalar_bytes(self) -> Option<usize> {
        match self {
            Self::U8 | Self::I8 | Self::Bool => Some(1),
            Self::U16 | Self::I16 => Some(2),
            Self::U32 | Self::I32 | Self::F32 => Some(4),
            Self::U64 | Self::I64 | Self::F64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

impl fmt::Display for GgufValueType {
    /// Writes the diagnostic name of the type.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A metadata string, kept as the bytes stored in the file.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct GgufString(
    /// Stored bytes, normally UTF-8.
    pub(super) Vec<u8>,
);

impl GgufString {
    /// Returns the stored bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Returns the string when its bytes are UTF-8.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        std::str::from_utf8(&self.0).ok()
    }
}

impl fmt::Debug for GgufString {
    /// Writes the string as text, with a replacement character for invalid bytes.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&String::from_utf8_lossy(&self.0), formatter)
    }
}

/// One value of a GGUF header.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum GgufValue {
    /// 8-bit unsigned integer.
    U8(
        /// The number.
        u8,
    ),
    /// 8-bit signed integer.
    I8(
        /// The number.
        i8,
    ),
    /// 16-bit unsigned integer.
    U16(
        /// The number.
        u16,
    ),
    /// 16-bit signed integer.
    I16(
        /// The number.
        i16,
    ),
    /// 32-bit unsigned integer.
    U32(
        /// The number.
        u32,
    ),
    /// 32-bit signed integer.
    I32(
        /// The number.
        i32,
    ),
    /// 32-bit float.
    F32(
        /// The number.
        f32,
    ),
    /// Truth value.
    Bool(
        /// The truth value.
        bool,
    ),
    /// Byte string, normally UTF-8.
    String(
        /// Stored bytes.
        GgufString,
    ),
    /// Packed array of scalars or strings.
    Array(
        /// Packed elements.
        GgufArray,
    ),
    /// 64-bit unsigned integer.
    U64(
        /// The number.
        u64,
    ),
    /// 64-bit signed integer.
    I64(
        /// The number.
        i64,
    ),
    /// 64-bit float.
    F64(
        /// The number.
        f64,
    ),
}

impl GgufValue {
    /// Returns the value's type.
    #[must_use]
    pub const fn value_type(&self) -> GgufValueType {
        match self {
            Self::U8(_) => GgufValueType::U8,
            Self::I8(_) => GgufValueType::I8,
            Self::U16(_) => GgufValueType::U16,
            Self::I16(_) => GgufValueType::I16,
            Self::U32(_) => GgufValueType::U32,
            Self::I32(_) => GgufValueType::I32,
            Self::F32(_) => GgufValueType::F32,
            Self::Bool(_) => GgufValueType::Bool,
            Self::String(_) => GgufValueType::String,
            Self::Array(_) => GgufValueType::Array,
            Self::U64(_) => GgufValueType::U64,
            Self::I64(_) => GgufValueType::I64,
            Self::F64(_) => GgufValueType::F64,
        }
    }

    /// Returns a non-negative integer of any width.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(value) => Some(value.into()),
            Self::U16(value) => Some(value.into()),
            Self::U32(value) => Some(value.into()),
            Self::U64(value) => Some(value),
            Self::I8(value) => u64::try_from(value).ok(),
            Self::I16(value) => u64::try_from(value).ok(),
            Self::I32(value) => u64::try_from(value).ok(),
            Self::I64(value) => u64::try_from(value).ok(),
            _ => None,
        }
    }

    /// Returns an integer of any width that fits `i64`.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I8(value) => Some(value.into()),
            Self::I16(value) => Some(value.into()),
            Self::I32(value) => Some(value.into()),
            Self::I64(value) => Some(value),
            _ => self.as_u64().and_then(|value| i64::try_from(value).ok()),
        }
    }

    /// Returns a floating-point value; an `f32` widens exactly.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(value) => Some(value.into()),
            Self::F64(value) => Some(value),
            _ => None,
        }
    }

    /// Returns a truth value.
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(value) => Some(value),
            _ => None,
        }
    }

    /// Returns a string whose bytes are UTF-8.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => value.as_str(),
            _ => None,
        }
    }

    /// Returns an array.
    #[must_use]
    pub const fn as_array(&self) -> Option<&GgufArray> {
        match self {
            Self::Array(value) => Some(value),
            _ => None,
        }
    }

    /// Decodes one packed scalar; `bytes` must have the type's exact length.
    pub(super) fn from_scalar_bytes(value_type: GgufValueType, bytes: &[u8]) -> Option<Self> {
        Some(match value_type {
            GgufValueType::U8 => Self::U8(u8::from_le_bytes(bytes.try_into().ok()?)),
            GgufValueType::I8 => Self::I8(i8::from_le_bytes(bytes.try_into().ok()?)),
            GgufValueType::U16 => Self::U16(u16::from_le_bytes(bytes.try_into().ok()?)),
            GgufValueType::I16 => Self::I16(i16::from_le_bytes(bytes.try_into().ok()?)),
            GgufValueType::U32 => Self::U32(u32::from_le_bytes(bytes.try_into().ok()?)),
            GgufValueType::I32 => Self::I32(i32::from_le_bytes(bytes.try_into().ok()?)),
            GgufValueType::F32 => Self::F32(f32::from_le_bytes(bytes.try_into().ok()?)),
            GgufValueType::Bool => Self::Bool(u8::from_le_bytes(bytes.try_into().ok()?) != 0),
            GgufValueType::U64 => Self::U64(u64::from_le_bytes(bytes.try_into().ok()?)),
            GgufValueType::I64 => Self::I64(i64::from_le_bytes(bytes.try_into().ok()?)),
            GgufValueType::F64 => Self::F64(f64::from_le_bytes(bytes.try_into().ok()?)),
            GgufValueType::String | GgufValueType::Array => return None,
        })
    }
}

/// A packed metadata array of scalars or strings.
///
/// The format forbids arrays of arrays, so every element is a scalar or a
/// string of the one [`Self::element_type`].
#[derive(Clone, PartialEq, Eq)]
pub struct GgufArray {
    /// Type of every element.
    element: GgufValueType,
    /// Little-endian scalars, or the concatenated bytes of all strings.
    bytes: Vec<u8>,
    /// Exclusive end of each string in `bytes`; empty for scalar elements.
    ends: Vec<usize>,
}

impl GgufArray {
    /// Wraps packed scalars; `bytes` must be a whole number of elements.
    pub(super) fn scalars(element: GgufValueType, bytes: Vec<u8>) -> Self {
        Self {
            element,
            bytes,
            ends: Vec::new(),
        }
    }

    /// Wraps concatenated strings and the exclusive end of each one.
    pub(super) fn strings(bytes: Vec<u8>, ends: Vec<usize>) -> Self {
        Self {
            element: GgufValueType::String,
            bytes,
            ends,
        }
    }

    /// Returns the type of every element.
    #[must_use]
    pub const fn element_type(&self) -> GgufValueType {
        self.element
    }

    /// Returns the number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        match self.element.scalar_bytes() {
            Some(width) => self.bytes.len() / width,
            None => self.ends.len(),
        }
    }

    /// Returns whether the array has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns one element as a value, or `None` past the end.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<GgufValue> {
        match self.element.scalar_bytes() {
            Some(width) => {
                let start = index.checked_mul(width)?;
                let bytes = self.bytes.get(start..start.checked_add(width)?)?;
                GgufValue::from_scalar_bytes(self.element, bytes)
            }
            None => self
                .string(index)
                .map(|bytes| GgufValue::String(GgufString(bytes.to_vec()))),
        }
    }

    /// Returns the bytes of one string, or `None` past the end or for scalars.
    #[must_use]
    pub fn string(&self, index: usize) -> Option<&[u8]> {
        let end = *self.ends.get(index)?;
        let start = match index.checked_sub(1) {
            Some(previous) => self.ends[previous],
            None => 0,
        };
        self.bytes.get(start..end)
    }

    /// Iterates over all elements as values.
    pub fn iter(&self) -> impl Iterator<Item = GgufValue> + '_ {
        (0..self.len()).filter_map(|index| self.get(index))
    }
}

impl fmt::Debug for GgufArray {
    /// Writes the element type, the length, and the first few elements.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        /// Elements written before the list is cut short.
        const SHOWN: usize = 8;
        write!(formatter, "[{}; {}]", self.element, self.len())?;
        let mut list = formatter.debug_list();
        list.entries(self.iter().take(SHOWN));
        if self.len() > SHOWN {
            list.finish_non_exhaustive()
        } else {
            list.finish()
        }
    }
}

#[cfg(test)]
#[path = "value_tests.rs"]
mod tests;
