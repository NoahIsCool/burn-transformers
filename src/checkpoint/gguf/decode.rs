//! Exact decoding of ggml block types to F32.
//!
//! A block-quantized tensor is a sequence of independent blocks. Every decoder
//! below follows `dequantize_row_*` of the pinned `ggml-quants.c` operation by
//! operation: the same F32 products and differences in the same order, without
//! fused multiply-adds. `gguf-py/gguf/quants.py` does the same, and the tests
//! compare each type bit for bit with its output.
//!
//! With `d` and `m` the block's scale and offset (binary16, widened exactly)
//! and `q` an unsigned code, the families are:
//!
//! | Types | Value |
//! | --- | --- |
//! | `q4_0`, `q5_0`, `q8_0` | `(q - z) d` with `z = 8, 16, 0` (`q8_0` codes are signed) |
//! | `q4_1`, `q5_1` | `q d + m` |
//! | `q2_K`, `q4_K`, `q5_K` | `(d s) q - (m t)`, with integer scales `s`, `t` per group of 16 or 32 |
//! | `q3_K`, `q6_K` | `(d s) q`, with signed codes and one signed integer scale per group of 16 |
//! | `iq4_nl`, `iq4_xs` | `d T[q]`, `(d s) T[q]` with a fixed 16-entry table `T` |
//! | `mxfp4` | `2^(e - 128) T[q]`, with `T` twice the FP4 E2M1 values |
//!
//! Decoding is a pure function of one block, so a tensor is split into runs of
//! whole blocks that worker threads decode independently.

use burn::tensor::{bf16, f16};

use super::{GgufError, GgufTensorType};

/// Fewest input bytes worth a second worker thread.
///
/// Below this a decode takes microseconds and thread start-up would dominate.
const PARALLEL_MIN_BYTES: usize = 1 << 18;

/// Codebook of `iq4_nl` and `iq4_xs` (`kvalues_iq4nl`).
const IQ4_VALUES: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

/// Twice the FP4 E2M1 value of each code (`kvalues_mxfp4`).
///
/// The reference table holds integers, so both zero codes are positive zero.
const MXFP4_VALUES: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

impl GgufTensorType {
    /// Returns whether this crate can decode the type to scalars.
    #[must_use]
    pub const fn decodes(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::BF16
                | Self::F64
                | Self::Q8_0
                | Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q2_K
                | Self::Q3_K
                | Self::Q4_K
                | Self::Q5_K
                | Self::Q6_K
                | Self::IQ4_NL
                | Self::IQ4_XS
                | Self::MXFP4
        )
    }

    /// Lists the names of all decodable types, for diagnostics.
    pub(crate) fn decodable_names() -> String {
        let names: Vec<_> = Self::all()
            .filter(|kind| kind.decodes())
            .map(|kind| kind.name())
            .collect();
        names.join(", ")
    }

    /// Decodes whole blocks of this type to F32.
    ///
    /// Block types, F16, and BF16 are exact; F64 rounds to the nearest F32.
    ///
    /// ```
    /// use transformers::checkpoint::gguf::GgufTensorType;
    ///
    /// // One `q8_0` block: the scale 0.5 as binary16, then 32 signed codes.
    /// let mut block = vec![0x00, 0x38];
    /// block.extend((0..32).map(|code: u8| code));
    /// let values = GgufTensorType::Q8_0.decode(&block)?;
    /// assert_eq!(&values[..4], &[0.0, 0.5, 1.0, 1.5]);
    /// # Ok::<(), transformers::checkpoint::gguf::GgufError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error when the type is not decodable or `bytes` is not a
    /// whole number of blocks.
    pub fn decode(self, bytes: &[u8]) -> Result<Vec<f32>, GgufError> {
        let block = self.block_bytes() as usize;
        if !bytes.len().is_multiple_of(block) {
            return Err(GgufError::InvalidTensor {
                tensor: "(bytes)".into(),
                reason: format!(
                    "{} bytes are not a whole number of {self} blocks of {block} bytes",
                    bytes.len()
                ),
            });
        }
        let elements = bytes.len() / block * self.block_elements() as usize;
        let mut output = vec![0; 4 * elements];
        if !decode_blocks(self, bytes, &mut output) {
            return Err(GgufError::UnsupportedTensorType {
                tensor: "(bytes)".into(),
                tensor_type: self,
                supported: Self::decodable_names(),
            });
        }
        let (scalars, _) = output.as_chunks::<4>();
        Ok(scalars
            .iter()
            .map(|&bytes| f32::from_le_bytes(bytes))
            .collect())
    }
}

/// Decodes whole blocks into little-endian F32 bytes, using all processors.
///
/// `input` must hold whole blocks and `output` four bytes per decoded scalar;
/// surplus bytes on either side are left alone. Returns `false`, without
/// writing, for a type that has no decoder.
pub(super) fn decode_blocks(tensor_type: GgufTensorType, input: &[u8], output: &mut [u8]) -> bool {
    if !tensor_type.decodes() {
        return false;
    }
    let block_bytes = tensor_type.block_bytes() as usize;
    let output_bytes = 4 * tensor_type.block_elements() as usize;
    let blocks = input.len() / block_bytes;
    let threads = if input.len() < PARALLEL_MIN_BYTES {
        1
    } else {
        std::thread::available_parallelism().map_or(1, usize::from)
    };
    let per_thread = blocks.div_ceil(threads).max(1);
    if per_thread >= blocks {
        decode_run(tensor_type, input, output);
        return true;
    }
    std::thread::scope(|scope| {
        let runs = input
            .chunks(per_thread * block_bytes)
            .zip(output.chunks_mut(per_thread * output_bytes));
        for (input, output) in runs {
            scope.spawn(move || decode_run(tensor_type, input, output));
        }
    });
    true
}

/// Decodes one run of blocks on the current thread.
fn decode_run(tensor_type: GgufTensorType, input: &[u8], output: &mut [u8]) {
    use GgufTensorType as T;
    match tensor_type {
        T::F32 => each_block(input, output, |bytes: &[u8; 4], out: &mut [f32; 1]| {
            out[0] = f32::from_le_bytes(*bytes);
        }),
        T::F16 => each_block(input, output, |bytes: &[u8; 2], out: &mut [f32; 1]| {
            out[0] = half(bytes, 0);
        }),
        T::BF16 => each_block(input, output, |bytes: &[u8; 2], out: &mut [f32; 1]| {
            out[0] = bf16::from_le_bytes(*bytes).to_f32();
        }),
        T::F64 => each_block(input, output, |bytes: &[u8; 8], out: &mut [f32; 1]| {
            out[0] = f64::from_le_bytes(*bytes) as f32;
        }),
        T::Q8_0 => each_block(input, output, q8_0),
        T::Q4_0 => each_block(input, output, q4_0),
        T::Q4_1 => each_block(input, output, q4_1),
        T::Q5_0 => each_block(input, output, q5_0),
        T::Q5_1 => each_block(input, output, q5_1),
        T::Q2_K => each_block(input, output, q2_k),
        T::Q3_K => each_block(input, output, q3_k),
        T::Q4_K => each_block(input, output, q4_k),
        T::Q5_K => each_block(input, output, q5_k),
        T::Q6_K => each_block(input, output, q6_k),
        T::IQ4_NL => each_block(input, output, iq4_nl),
        T::IQ4_XS => each_block(input, output, iq4_xs),
        T::MXFP4 => each_block(input, output, mxfp4),
        // `decode_blocks` already refused every other type.
        _ => {}
    }
}

/// Applies `decode` to every block and stores the scalars little-endian.
#[inline(always)]
fn each_block<const BYTES: usize, const SCALARS: usize>(
    input: &[u8],
    output: &mut [u8],
    decode: impl Fn(&[u8; BYTES], &mut [f32; SCALARS]),
) {
    let mut scalars = [0.0; SCALARS];
    let (blocks, _) = input.as_chunks::<BYTES>();
    for (block, target) in blocks.iter().zip(output.chunks_exact_mut(4 * SCALARS)) {
        decode(block, &mut scalars);
        let (target, _) = target.as_chunks_mut::<4>();
        for (bytes, scalar) in target.iter_mut().zip(&scalars) {
            *bytes = scalar.to_le_bytes();
        }
    }
}

/// Widens the little-endian binary16 number at `position`.
#[inline(always)]
fn half(block: &[u8], position: usize) -> f32 {
    f16::from_le_bytes([block[position], block[position + 1]]).to_f32()
}

/// `q8_0`: scale, then 32 signed bytes.
#[inline(always)]
fn q8_0(block: &[u8; 34], out: &mut [f32; 32]) {
    let d = half(block, 0);
    for (value, &code) in out.iter_mut().zip(&block[2..]) {
        *value = f32::from(code as i8) * d;
    }
}

/// `q4_0`: scale, then 16 low and 16 high nibbles centred on 8.
#[inline(always)]
fn q4_0(block: &[u8; 18], out: &mut [f32; 32]) {
    let d = half(block, 0);
    let (low, high) = out.split_at_mut(16);
    for ((low, high), &byte) in low.iter_mut().zip(high).zip(&block[2..]) {
        *low = f32::from((byte & 15) as i8 - 8) * d;
        *high = f32::from((byte >> 4) as i8 - 8) * d;
    }
}

/// `q4_1`: scale and offset, then 16 low and 16 high nibbles.
#[inline(always)]
fn q4_1(block: &[u8; 20], out: &mut [f32; 32]) {
    let (d, m) = (half(block, 0), half(block, 2));
    let (low, high) = out.split_at_mut(16);
    for ((low, high), &byte) in low.iter_mut().zip(high).zip(&block[4..]) {
        *low = f32::from(byte & 15) * d + m;
        *high = f32::from(byte >> 4) * d + m;
    }
}

/// Reads the 32 fifth bits that `q5_0` and `q5_1` store apart from the nibbles.
#[inline(always)]
fn fifth_bits(block: &[u8], position: usize) -> u32 {
    u32::from_le_bytes([
        block[position],
        block[position + 1],
        block[position + 2],
        block[position + 3],
    ])
}

/// `q5_0`: scale, 32 fifth bits, then nibbles; codes are centred on 16.
#[inline(always)]
fn q5_0(block: &[u8; 22], out: &mut [f32; 32]) {
    let d = half(block, 0);
    let bits = fifth_bits(block, 2);
    let (low, high) = out.split_at_mut(16);
    for (i, &byte) in block[6..].iter().enumerate() {
        let first = (byte & 15) | ((((bits >> i) & 1) as u8) << 4);
        let second = (byte >> 4) | ((((bits >> (i + 16)) & 1) as u8) << 4);
        low[i] = f32::from(first as i8 - 16) * d;
        high[i] = f32::from(second as i8 - 16) * d;
    }
}

/// `q5_1`: scale and offset, 32 fifth bits, then nibbles.
#[inline(always)]
fn q5_1(block: &[u8; 24], out: &mut [f32; 32]) {
    let (d, m) = (half(block, 0), half(block, 2));
    let bits = fifth_bits(block, 4);
    let (low, high) = out.split_at_mut(16);
    for (i, &byte) in block[8..].iter().enumerate() {
        let first = (byte & 15) | ((((bits >> i) & 1) as u8) << 4);
        let second = (byte >> 4) | ((((bits >> (i + 16)) & 1) as u8) << 4);
        low[i] = f32::from(first) * d + m;
        high[i] = f32::from(second) * d + m;
    }
}

/// Locates group `g` of 16 two-bit codes: its first byte and its bit shift.
///
/// Each half of a 256-value block interleaves four runs of 32 codes in the
/// four bit pairs of the same 32 bytes.
#[inline(always)]
const fn two_bit_group(group: usize) -> (usize, u32) {
    (
        32 * (group / 8) + 16 * (group % 2),
        2 * ((group % 8) / 2) as u32,
    )
}

/// `q2_K`: 16 groups of 16 two-bit codes with 4-bit scales and offsets.
#[inline(always)]
fn q2_k(block: &[u8; 84], out: &mut [f32; 256]) {
    let (d, m) = (half(block, 80), half(block, 82));
    let (groups, _) = out.as_chunks_mut::<16>();
    for (group, values) in groups.iter_mut().enumerate() {
        let scale = d * f32::from(block[group] & 15);
        let offset = m * f32::from(block[group] >> 4);
        let (start, shift) = two_bit_group(group);
        for (value, &byte) in values.iter_mut().zip(&block[16 + start..][..16]) {
            *value = scale * f32::from((byte >> shift) & 3) - offset;
        }
    }
}

/// `q3_K`: 16 groups of 16 three-bit codes with signed 6-bit scales.
///
/// The high bit of each code sits in a separate mask; a clear bit subtracts 4.
#[inline(always)]
fn q3_k(block: &[u8; 110], out: &mut [f32; 256]) {
    let d = half(block, 108);
    let (groups, _) = out.as_chunks_mut::<16>();
    for (group, values) in groups.iter_mut().enumerate() {
        let packed = block[96 + group % 8];
        let low = if group < 8 { packed & 15 } else { packed >> 4 };
        let high = (block[104 + group % 4] >> (2 * (group / 4))) & 3;
        let scale = d * f32::from((low | (high << 4)) as i8 - 32);
        let (start, shift) = two_bit_group(group);
        let mask = &block[16 * (group % 2)..][..16];
        let codes = &block[32 + start..][..16];
        for ((value, &byte), &mask) in values.iter_mut().zip(codes).zip(mask) {
            let high = ((mask >> (group / 2)) & 1) << 2;
            let code = (((byte >> shift) & 3) | high) as i8 - 4;
            *value = scale * f32::from(code);
        }
    }
}

/// Unpacks the eight 6-bit scales and offsets shared by `q4_K` and `q5_K`.
#[inline(always)]
fn six_bit_scales(packed: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut scales = [0; 8];
    let mut offsets = [0; 8];
    for i in 0..4 {
        scales[i] = packed[i] & 63;
        offsets[i] = packed[4 + i] & 63;
        scales[4 + i] = (packed[8 + i] & 15) | ((packed[i] >> 2) & 48);
        offsets[4 + i] = (packed[8 + i] >> 4) | ((packed[4 + i] >> 2) & 48);
    }
    (scales, offsets)
}

/// `q4_K`: 8 groups of 32 four-bit codes with 6-bit scales and offsets.
#[inline(always)]
fn q4_k(block: &[u8; 144], out: &mut [f32; 256]) {
    let (d, m) = (half(block, 0), half(block, 2));
    let (scales, offsets) = six_bit_scales(&block[4..16]);
    let (groups, _) = out.as_chunks_mut::<32>();
    for (group, values) in groups.iter_mut().enumerate() {
        let scale = d * f32::from(scales[group]);
        let offset = m * f32::from(offsets[group]);
        let shift = 4 * (group % 2) as u32;
        let codes = &block[16 + 32 * (group / 2)..][..32];
        for (value, &byte) in values.iter_mut().zip(codes) {
            *value = scale * f32::from((byte >> shift) & 15) - offset;
        }
    }
}

/// `q5_K`: as `q4_K`, with the fifth bits in a separate 32-byte plane.
#[inline(always)]
fn q5_k(block: &[u8; 176], out: &mut [f32; 256]) {
    let (d, m) = (half(block, 0), half(block, 2));
    let (scales, offsets) = six_bit_scales(&block[4..16]);
    let (groups, _) = out.as_chunks_mut::<32>();
    for (group, values) in groups.iter_mut().enumerate() {
        let scale = d * f32::from(scales[group]);
        let offset = m * f32::from(offsets[group]);
        let shift = 4 * (group % 2) as u32;
        let codes = &block[48 + 32 * (group / 2)..][..32];
        for ((value, &byte), &high) in values.iter_mut().zip(codes).zip(&block[16..48]) {
            let code = ((byte >> shift) & 15) | (((high >> group) & 1) << 4);
            *value = scale * f32::from(code) - offset;
        }
    }
}

/// `q6_K`: 16 groups of 16 six-bit codes, centred on 32, with signed 8-bit scales.
#[inline(always)]
fn q6_k(block: &[u8; 210], out: &mut [f32; 256]) {
    let d = half(block, 208);
    let (runs, _) = out.as_chunks_mut::<32>();
    for (run, values) in runs.iter_mut().enumerate() {
        // Four runs of 32 share each half: two byte rows, low nibbles first.
        let (half, quarter) = (run / 4, run % 4);
        let low = &block[64 * half + 32 * (quarter % 2)..][..32];
        let high = &block[128 + 32 * half..][..32];
        let low_shift = 4 * (quarter / 2) as u32;
        let high_shift = 2 * quarter as u32;
        let scales = [
            d * f32::from(block[192 + 2 * run] as i8),
            d * f32::from(block[193 + 2 * run] as i8),
        ];
        for (i, ((value, &low), &high)) in values.iter_mut().zip(low).zip(high).enumerate() {
            let code = ((low >> low_shift) & 15) | (((high >> high_shift) & 3) << 4);
            *value = scales[i / 16] * f32::from(code as i8 - 32);
        }
    }
}

/// `iq4_nl`: scale, then 16 low and 16 high nibbles that index the codebook.
#[inline(always)]
fn iq4_nl(block: &[u8; 18], out: &mut [f32; 32]) {
    let d = half(block, 0);
    let (low, high) = out.split_at_mut(16);
    for ((low, high), &byte) in low.iter_mut().zip(high).zip(&block[2..]) {
        *low = d * IQ4_VALUES[usize::from(byte & 15)];
        *high = d * IQ4_VALUES[usize::from(byte >> 4)];
    }
}

/// `iq4_xs`: 8 groups of 32 codebook indices with signed 6-bit scales.
#[inline(always)]
fn iq4_xs(block: &[u8; 136], out: &mut [f32; 256]) {
    let d = half(block, 0);
    let high_scales = u16::from_le_bytes([block[2], block[3]]);
    let (groups, _) = out.as_chunks_mut::<32>();
    for (group, values) in groups.iter_mut().enumerate() {
        let low = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
        let high = ((high_scales >> (2 * group)) & 3) as u8;
        let scale = d * f32::from((low | (high << 4)) as i8 - 32);
        let (first, second) = values.split_at_mut(16);
        let codes = &block[8 + 16 * group..][..16];
        for ((first, second), &byte) in first.iter_mut().zip(second).zip(codes) {
            *first = scale * IQ4_VALUES[usize::from(byte & 15)];
            *second = scale * IQ4_VALUES[usize::from(byte >> 4)];
        }
    }
}

/// `mxfp4`: an eight-bit exponent, then 16 low and 16 high nibbles.
///
/// The table holds doubled values, so the factor is `2^(e - 128)`: subnormal in
/// F32 for `e < 2`, otherwise the exponent field `e - 1`.
#[inline(always)]
fn mxfp4(block: &[u8; 17], out: &mut [f32; 32]) {
    let exponent = u32::from(block[0]);
    let d = f32::from_bits(if exponent < 2 {
        0x0020_0000 << exponent
    } else {
        (exponent - 1) << 23
    });
    let (low, high) = out.split_at_mut(16);
    for ((low, high), &byte) in low.iter_mut().zip(high).zip(&block[1..]) {
        *low = d * MXFP4_VALUES[usize::from(byte & 15)];
        *high = d * MXFP4_VALUES[usize::from(byte >> 4)];
    }
}

#[cfg(test)]
#[path = "decode_tests.rs"]
mod tests;
