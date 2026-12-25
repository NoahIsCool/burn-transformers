//! The ggml tensor types that a GGUF file may name.
//!
//! Numbers, block lengths, and block sizes are those of `ggml_type` and
//! `type_traits` in the pinned `ggml.h` and `ggml.c`. A few retired numbers have
//! no type any more; a file that uses one is refused, as in the reference.

use std::fmt;

use super::layout::BlockGeometry;

/// Storage type of one tensor in a GGUF file.
///
/// The names follow `ggml_type_name`. [`Self::decodes`] tells whether this crate
/// can turn the type into scalars.
#[allow(
    non_camel_case_types,
    reason = "the variants keep ggml's published names"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum GgufTensorType {
    /// Number 0: `f32`, plain scalars of 4 bytes.
    F32,
    /// Number 1: `f16`, plain scalars of 2 bytes.
    F16,
    /// Number 2: `q4_0`, blocks of 32 scalars in 18 bytes.
    Q4_0,
    /// Number 3: `q4_1`, blocks of 32 scalars in 20 bytes.
    Q4_1,
    /// Number 6: `q5_0`, blocks of 32 scalars in 22 bytes.
    Q5_0,
    /// Number 7: `q5_1`, blocks of 32 scalars in 24 bytes.
    Q5_1,
    /// Number 8: `q8_0`, blocks of 32 scalars in 34 bytes.
    Q8_0,
    /// Number 9: `q8_1`, blocks of 32 scalars in 36 bytes.
    Q8_1,
    /// Number 10: `q2_K`, blocks of 256 scalars in 84 bytes.
    Q2_K,
    /// Number 11: `q3_K`, blocks of 256 scalars in 110 bytes.
    Q3_K,
    /// Number 12: `q4_K`, blocks of 256 scalars in 144 bytes.
    Q4_K,
    /// Number 13: `q5_K`, blocks of 256 scalars in 176 bytes.
    Q5_K,
    /// Number 14: `q6_K`, blocks of 256 scalars in 210 bytes.
    Q6_K,
    /// Number 15: `q8_K`, blocks of 256 scalars in 292 bytes.
    Q8_K,
    /// Number 16: `iq2_xxs`, blocks of 256 scalars in 66 bytes.
    IQ2_XXS,
    /// Number 17: `iq2_xs`, blocks of 256 scalars in 74 bytes.
    IQ2_XS,
    /// Number 18: `iq3_xxs`, blocks of 256 scalars in 98 bytes.
    IQ3_XXS,
    /// Number 19: `iq1_s`, blocks of 256 scalars in 50 bytes.
    IQ1_S,
    /// Number 20: `iq4_nl`, blocks of 32 scalars in 18 bytes.
    IQ4_NL,
    /// Number 21: `iq3_s`, blocks of 256 scalars in 110 bytes.
    IQ3_S,
    /// Number 22: `iq2_s`, blocks of 256 scalars in 82 bytes.
    IQ2_S,
    /// Number 23: `iq4_xs`, blocks of 256 scalars in 136 bytes.
    IQ4_XS,
    /// Number 24: `i8`, plain scalars of 1 byte.
    I8,
    /// Number 25: `i16`, plain scalars of 2 bytes.
    I16,
    /// Number 26: `i32`, plain scalars of 4 bytes.
    I32,
    /// Number 27: `i64`, plain scalars of 8 bytes.
    I64,
    /// Number 28: `f64`, plain scalars of 8 bytes.
    F64,
    /// Number 29: `iq1_m`, blocks of 256 scalars in 56 bytes.
    IQ1_M,
    /// Number 30: `bf16`, plain scalars of 2 bytes.
    BF16,
    /// Number 34: `tq1_0`, blocks of 256 scalars in 54 bytes.
    TQ1_0,
    /// Number 35: `tq2_0`, blocks of 256 scalars in 66 bytes.
    TQ2_0,
    /// Number 39: `mxfp4`, blocks of 32 scalars in 17 bytes.
    MXFP4,
    /// Number 40: `nvfp4`, blocks of 64 scalars in 36 bytes.
    NVFP4,
    /// Number 41: `q1_0`, blocks of 128 scalars in 18 bytes.
    Q1_0,
    /// Number 42: `q2_0`, blocks of 64 scalars in 18 bytes.
    Q2_0,
    /// Number 43: `f8_e4m3`, plain scalars of 1 byte.
    F8_E4M3,
    /// Number 143: `ptq1_0`, blocks of 128 scalars in 28 bytes.
    PTQ1_0,
}

/// Constants of one tensor type.
struct TypeRow {
    /// The described type.
    kind: GgufTensorType,
    /// Number stored in files.
    id: u32,
    /// ggml's name.
    name: &'static str,
    /// Block length and size.
    geometry: BlockGeometry,
}

/// Builds one row of [`TYPES`].
const fn row(
    kind: GgufTensorType,
    id: u32,
    name: &'static str,
    elements: u64,
    bytes: u64,
) -> TypeRow {
    TypeRow {
        kind,
        id,
        name,
        geometry: BlockGeometry { elements, bytes },
    }
}

/// One row per type, in declaration order: number, name, block length, block size.
const TYPES: [TypeRow; 37] = [
    row(GgufTensorType::F32, 0, "f32", 1, 4),
    row(GgufTensorType::F16, 1, "f16", 1, 2),
    row(GgufTensorType::Q4_0, 2, "q4_0", 32, 18),
    row(GgufTensorType::Q4_1, 3, "q4_1", 32, 20),
    row(GgufTensorType::Q5_0, 6, "q5_0", 32, 22),
    row(GgufTensorType::Q5_1, 7, "q5_1", 32, 24),
    row(GgufTensorType::Q8_0, 8, "q8_0", 32, 34),
    row(GgufTensorType::Q8_1, 9, "q8_1", 32, 36),
    row(GgufTensorType::Q2_K, 10, "q2_K", 256, 84),
    row(GgufTensorType::Q3_K, 11, "q3_K", 256, 110),
    row(GgufTensorType::Q4_K, 12, "q4_K", 256, 144),
    row(GgufTensorType::Q5_K, 13, "q5_K", 256, 176),
    row(GgufTensorType::Q6_K, 14, "q6_K", 256, 210),
    row(GgufTensorType::Q8_K, 15, "q8_K", 256, 292),
    row(GgufTensorType::IQ2_XXS, 16, "iq2_xxs", 256, 66),
    row(GgufTensorType::IQ2_XS, 17, "iq2_xs", 256, 74),
    row(GgufTensorType::IQ3_XXS, 18, "iq3_xxs", 256, 98),
    row(GgufTensorType::IQ1_S, 19, "iq1_s", 256, 50),
    row(GgufTensorType::IQ4_NL, 20, "iq4_nl", 32, 18),
    row(GgufTensorType::IQ3_S, 21, "iq3_s", 256, 110),
    row(GgufTensorType::IQ2_S, 22, "iq2_s", 256, 82),
    row(GgufTensorType::IQ4_XS, 23, "iq4_xs", 256, 136),
    row(GgufTensorType::I8, 24, "i8", 1, 1),
    row(GgufTensorType::I16, 25, "i16", 1, 2),
    row(GgufTensorType::I32, 26, "i32", 1, 4),
    row(GgufTensorType::I64, 27, "i64", 1, 8),
    row(GgufTensorType::F64, 28, "f64", 1, 8),
    row(GgufTensorType::IQ1_M, 29, "iq1_m", 256, 56),
    row(GgufTensorType::BF16, 30, "bf16", 1, 2),
    row(GgufTensorType::TQ1_0, 34, "tq1_0", 256, 54),
    row(GgufTensorType::TQ2_0, 35, "tq2_0", 256, 66),
    row(GgufTensorType::MXFP4, 39, "mxfp4", 32, 17),
    row(GgufTensorType::NVFP4, 40, "nvfp4", 64, 36),
    row(GgufTensorType::Q1_0, 41, "q1_0", 128, 18),
    row(GgufTensorType::Q2_0, 42, "q2_0", 64, 18),
    row(GgufTensorType::F8_E4M3, 43, "f8_e4m3", 1, 1),
    row(GgufTensorType::PTQ1_0, 143, "ptq1_0", 128, 28),
];

impl GgufTensorType {
    /// Iterates over every type of the pinned ggml release, in the order of its numbers.
    pub fn all() -> impl Iterator<Item = Self> {
        TYPES.iter().map(|row| row.kind)
    }

    /// Returns this type's constants.
    const fn constants(self) -> &'static TypeRow {
        // The enumeration declares its variants in the order of the table.
        &TYPES[self as usize]
    }

    /// Looks up a type by the number stored in the file.
    #[must_use]
    pub fn from_id(id: u32) -> Option<Self> {
        TYPES.iter().find(|row| row.id == id).map(|row| row.kind)
    }

    /// Returns the number that a GGUF file stores for this type.
    #[must_use]
    pub const fn id(self) -> u32 {
        self.constants().id
    }

    /// Returns ggml's name of this type, such as `q4_K`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        self.constants().name
    }

    /// Returns the block length and size used by the layout arithmetic.
    pub(crate) const fn geometry(self) -> BlockGeometry {
        self.constants().geometry
    }

    /// Scalars stored in one block (`1` for plain scalar types).
    #[must_use]
    pub const fn block_elements(self) -> u64 {
        self.geometry().elements
    }

    /// Bytes occupied by one block.
    #[must_use]
    pub const fn block_bytes(self) -> u64 {
        self.geometry().bytes
    }
}

impl fmt::Display for GgufTensorType {
    /// Writes ggml's name of the type.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

#[cfg(test)]
#[path = "tensor_type_tests.rs"]
mod tests;
