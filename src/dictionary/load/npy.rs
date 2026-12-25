//! Headers of NumPy arrays (`.npy`, format versions 1 to 3).
//!
//! An array file is the magic string `\x93NUMPY`, two version bytes, the
//! little-endian length of the header, the header itself, and the elements. The
//! header is a Python dictionary, for example
//!
//! ```text
//! {'descr': '<f4', 'fortran_order': False, 'shape': (16384, 2304), }
//! ```
//!
//! padded with spaces and ended by a newline (`numpy.lib.format`). This parser
//! understands exactly such dictionaries, with the three keys in any order,
//! and evaluates no Python.

use std::io::{self, Read};

use crate::checkpoint::TensorDType;

/// Longest header read. NumPy's own reader refuses longer ones by default.
const MAX_HEADER: usize = 10_000;

/// Element type, extents, and size of the header of one array.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ArrayHeader {
    /// Element type.
    pub(super) dtype: TensorDType,
    /// Extents in row-major order.
    pub(super) shape: Vec<u64>,
    /// Bytes before the first element.
    pub(super) length: u64,
}

/// Reads a header from the start of an array.
///
/// The outer error is one of the reader, the inner one a refused header.
pub(super) fn read_header(mut reader: impl Read) -> io::Result<Result<ArrayHeader, String>> {
    let mut start = [0_u8; 8];
    reader.read_exact(&mut start)?;
    let [b'\x93', b'N', b'U', b'M', b'P', b'Y', major, 0] = start else {
        return Ok(Err("it is not a NumPy array of a known version".to_owned()));
    };
    let mut length = [0_u8; 4];
    let width = match major {
        1 => 2,
        2 | 3 => 4,
        _ => return Ok(Err(format!("NumPy format version {major} is unknown"))),
    };
    reader.read_exact(&mut length[..width])?;
    let length = u32::from_le_bytes(length) as usize;
    if length > MAX_HEADER {
        return Ok(Err(format!(
            "its header has {length} bytes; at most {MAX_HEADER} are read"
        )));
    }
    let mut header = vec![0_u8; length];
    reader.read_exact(&mut header)?;
    let parsed = std::str::from_utf8(&header)
        .ok()
        .and_then(parse_dictionary)
        .ok_or_else(|| "its header is malformed".to_owned());
    Ok(parsed.and_then(|(descr, fortran_order, shape)| {
        // A vector has one order only. Matrices of published dictionaries are
        // all row-major, so a second memory order is not worth supporting.
        if fortran_order && shape.len() > 1 {
            return Err(
                "it is stored in column-major order; save `numpy.ascontiguousarray(array)` instead"
                    .to_owned(),
            );
        }
        Ok(ArrayHeader {
            dtype: element_type(descr)?,
            shape,
            length: (8 + width + length) as u64,
        })
    }))
}

/// Element type of a `descr` string: little-endian floats only.
fn element_type(descr: &str) -> Result<TensorDType, String> {
    match descr {
        "<f2" => Ok(TensorDType::F16),
        "<f4" => Ok(TensorDType::F32),
        "<f8" => Ok(TensorDType::F64),
        _ => Err(format!(
            "its element type `{descr}` is not a little-endian 16-, 32-, or 64-bit float"
        )),
    }
}

/// Parses `{'descr': …, 'fortran_order': …, 'shape': …}` and the padding after it.
fn parse_dictionary(text: &str) -> Option<(&str, bool, Vec<u64>)> {
    let mut literal = Literal(text);
    let (mut descr, mut fortran_order, mut shape) = (None, None, None);
    literal.expect("{")?;
    while literal.expect("}").is_none() {
        let key = literal.string()?;
        literal.expect(":")?;
        // Every key exactly once.
        let repeated = match key {
            "descr" => descr.replace(literal.string()?).is_some(),
            "fortran_order" => fortran_order.replace(literal.boolean()?).is_some(),
            "shape" => shape.replace(literal.tuple()?).is_some(),
            _ => return None,
        };
        if repeated {
            return None;
        }
        if literal.expect(",").is_none() {
            literal.expect("}")?;
            break;
        }
    }
    (literal.0.trim_start_matches(' ') == "\n").then_some((descr?, fortran_order?, shape?))
}

/// Unread rest of a Python literal.
struct Literal<'a>(
    /// Text after the last accepted character.
    &'a str,
);

impl<'a> Literal<'a> {
    /// Consumes `token` after optional spaces.
    fn expect(&mut self, token: &str) -> Option<()> {
        self.0 = self.0.trim_start_matches(' ').strip_prefix(token)?;
        Some(())
    }

    /// Consumes a quoted string without escapes.
    fn string(&mut self) -> Option<&'a str> {
        self.expect("'")?;
        let (text, rest) = self.0.split_once('\'')?;
        self.0 = rest;
        (!text.contains('\\')).then_some(text)
    }

    /// Consumes `True` or `False`.
    fn boolean(&mut self) -> Option<bool> {
        match self.expect("True") {
            Some(()) => Some(true),
            None => self.expect("False").map(|()| false),
        }
    }

    /// Consumes a tuple of nonnegative integers: `()`, `(5,)`, or `(5, 6)`.
    fn tuple(&mut self) -> Option<Vec<u64>> {
        self.expect("(")?;
        let mut extents = Vec::new();
        while self.expect(")").is_none() {
            self.0 = self.0.trim_start_matches(' ');
            let digits = self.0.bytes().take_while(u8::is_ascii_digit).count();
            let (number, rest) = self.0.split_at(digits);
            extents.push(number.parse().ok()?);
            self.0 = rest;
            if self.expect(",").is_none() {
                // `(5)` is a number in Python, not a tuple.
                self.expect(")")?;
                return (extents.len() > 1).then_some(extents);
            }
        }
        Some(extents)
    }
}

#[cfg(test)]
#[path = "npy_tests.rs"]
mod tests;
