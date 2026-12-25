//! Exact decoding of MXFP4 (OCP microscaling FP4) checkpoint tensors.
//!
//! # Format
//!
//! The OCP Microscaling Formats (MX) v1.0 element type MXFP4 stores a *block*
//! of 32 values as 32 four-bit FP4 E2M1 codes that share one eight-bit E8M0
//! power-of-two scale. gpt-oss checkpoints store every routed-expert
//! projection as a pair of tensors:
//!
//! * `*_blocks`, `u8 [experts, rows, groups, 16]`: byte `b` of block `g` of row
//!   `r` packs decoded column `32 g + 2 b` in its low nibble and column
//!   `32 g + 2 b + 1` in its high nibble;
//! * `*_scales`, `u8 [experts, rows, groups]` (or the identical `F8_E8M0`
//!   encoding): the scale code `s` shared by block `g` of row `r`.
//!
//! An FP4 E2M1 code `c = 8σ + m` (sign `σ`, magnitude code `m = 0..=7`) is
//! `(-1)^σ · v(m)` with `v = [0, 0.5, 1, 1.5, 2, 3, 4, 6]`: `m = 1` is the
//! subnormal `0.5`, and `m >= 2` is `(1 + (m mod 2)/2) · 2^(⌊m/2⌋ - 1)`. The
//! block value is `fp4(c) · 2^(s - 127)`.
//!
//! # Reference semantics
//!
//! Transformers 5.2.0 (`integrations/mxfp4.py`, `convert_moe_packed_tensors`)
//! decodes rows `[experts, rows, 32 · groups]` and returns them transposed,
//! `[experts, 32 · groups, rows]`: the input-major `[in, out]` expert
//! parameter its MoE multiplies as `x @ W`. [`decode_transposed`] produces
//! exactly that tensor:
//!
//! * every value with `s <= 254` is `fp4(c) · 2^(s - 127)` rounded **once** to
//!   the target dtype (round to nearest, ties to even). Such values are exact
//!   in binary64, so [`exact_value_bits`] encodes them exactly and the caller's
//!   encoder rounds that encoding (F32 and BF16 are exact except overflow to
//!   infinity at `|value| >= 2^128`);
//! * scale code 255 (E8M0 "NaN") follows Transformers, which evaluates the
//!   factor `2^128` as `+inf`: zero codes decode to NaN and every other code
//!   to `±inf`. Every NaN is the positive quiet NaN, which is what PyTorch
//!   writes on aarch64 (and what its BF16/F16 converters canonicalize to).
//!
//! These rules reproduce `convert_moe_packed_tensors(..., dtype=bfloat16)` and
//! `dtype=float32` bit for bit, and `from_pretrained`'s F16 parameters (which
//! Transformers decodes to BF16 and then casts) bit for bit; see
//! `mxfp4_tests.rs`. Calling `convert_moe_packed_tensors(..., dtype=float16)`
//! directly instead rounds the factor `2^(s - 127)` to F16 before multiplying,
//! which differs only for exponents outside `[-24, 15]` or results below
//! `2^-14`; the pinned gpt-oss-20b scales use exponents `-12..=9` only, where
//! all three decodings coincide and every decoded weight is exact in F16.
//!
//! # Verification
//!
//! This module has no crate or Burn dependencies, and Verus verifies it in
//! place through `verus/gpt_oss.rs`: shape validation with overflow-free
//! extents and an exact classification of every rejected shape; the block,
//! scale, and value counts and the payload lengths they require; block, scale,
//! and transposed output offsets; the exact binary64 encoding of every decoded
//! value; the decode table, which holds the dtype encoder's answer to each of
//! them at the entry of its pair; the thread partition of the decode into whole
//! units; and the table-lookup kernel with the loop that one thread runs. The
//! kernel writes, for every row and column of its units, the table entry of the
//! block's scale and the column's nibble and nothing else. Chunks decoded this
//! way hold every unit (`lemma_decoded_chunks_hold_every_unit`), and the units
//! form the transposed tensor (`lemma_decoded_units_form_the_tensor`).
//!
//! What the dtype encoders answer, and the scoped threads that receive the
//! chunks, are ordinary Rust, tested bit for bit against Transformers over
//! every `(scale, code)` pair and on a seeded multi-expert tensor.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Bytes of one MXFP4 block: 16 bytes pack 32 four-bit codes.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const BLOCK_BYTES: usize = 16;

/// Values of one MXFP4 block, all sharing one scale.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const BLOCK_VALUES: usize = 32;

/// Number of E8M0 scale codes.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const SCALE_CODES: usize = 256;

/// Number of FP4 E2M1 codes.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const FP4_CODES: usize = 16;

/// Entries of a decode table, one per `(scale, code)` pair, indexed `16 · scale + code`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const TABLE_ENTRIES: usize = SCALE_CODES * FP4_CODES;

/// Binary64 encoding of the positive quiet NaN Transformers produces for scale code 255.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const CANONICAL_NAN_BITS: u64 = 0x7FF8_0000_0000_0000;

/// Binary64 encoding of `+inf`, the magnitude of nonzero codes under scale code 255.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const INFINITY_BITS: u64 = 0x7FF0_0000_0000_0000;

/// Value of the binary64 sign bit, `2^63`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const SIGN_BIT: u64 = 0x8000_0000_0000_0000;

/// Value of one binary64 exponent step, `2^52`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const EXPONENT_UNIT: u64 = 0x0010_0000_0000_0000;

/// Value of the leading binary64 fraction bit, `2^51` (the mantissa of `1.5`).
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const HALF_FRACTION: u64 = 0x0008_0000_0000_0000;

/// Biased binary64 exponent of `2^(s - 128)`, minus `s`: `1023 - 128`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const EXPONENT_OFFSET: u64 = 895;

/// Fewest decoded values worth a second worker thread.
///
/// Below this a decode takes microseconds and thread start-up would dominate.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const PARALLEL_MIN_VALUES: usize = 1 << 20;

/// Extents of one validated `[experts, rows, groups, 16]` MXFP4 tensor pair.
///
/// Every derived count ([`Self::columns`], [`Self::values`],
/// [`Self::block_bytes`], [`Self::scale_count`]) is representable in `usize`
/// and in `u64`, which [`mxfp4_geometry`] establishes once.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mxfp4Geometry {
    /// Leading (expert) axis `E`.
    pub(crate) experts: usize,
    /// Rows per expert `R`: output features of a projection.
    pub(crate) rows: usize,
    /// Blocks per row `G`; a row decodes to `32 G` columns.
    pub(crate) groups: usize,
    /// Decoded columns per row, `32 G`: input features of a projection.
    pub(crate) columns: usize,
}

/// Why a blocks/scales shape pair is not an MXFP4 tensor this decoder accepts.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mxfp4ShapeError {
    /// Blocks are not rank four with a trailing axis of 16 bytes.
    Blocks,
    /// Scales are not rank three or differ from the blocks' leading three axes.
    Scales,
    /// An axis is zero.
    Empty,
    /// The decoded element count or a byte count overflows `usize` or `u64`.
    Overflow,
}

impl core::fmt::Display for Mxfp4ShapeError {
    /// Completes "blocks `[..]` and scales `[..]` ..." with the violated rule.
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(match self {
            Self::Blocks => "are not rank-4 blocks [experts, rows, groups, 16]",
            Self::Scales => "disagree: scales must be [experts, rows, groups] like the blocks",
            Self::Empty => "have an empty axis",
            Self::Overflow => "decode to more values than this host can address",
        })
    }
}

/// Validates a blocks/scales shape pair and returns the decoded shape `[E, 32 G, R]`.
///
/// Verified: `Ok` exactly for the pairs [`mxfp4_geometry`] accepts, with the
/// transposed shape `[E, 32 G, R]` of the blocks' axes, and otherwise the same
/// first-violated-rule error; the planner and the runtime validator both
/// derive the target shape here.
///
/// # Errors
///
/// Returns the [`Mxfp4ShapeError`] of [`mxfp4_geometry`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(shape =>
    ensures
        shape is Ok <==> accepts(blocks@, scales@),
        shape matches Ok(dimensions)
            ==> dimensions@ == seq![blocks@[0], (32 * blocks@[2]) as u64, blocks@[1]],
        shape matches Err(Mxfp4ShapeError::Blocks) <==> !blocks_shaped(blocks@),
        shape matches Err(Mxfp4ShapeError::Scales) <==>
            blocks_shaped(blocks@) && !scales_match(blocks@, scales@),
        shape matches Err(Mxfp4ShapeError::Empty) <==>
            blocks_shaped(blocks@) && scales_match(blocks@, scales@) && !axes_nonzero(blocks@),
        shape matches Err(Mxfp4ShapeError::Overflow) <==>
            blocks_shaped(blocks@) && scales_match(blocks@, scales@) && axes_nonzero(blocks@)
                && !count_fits(blocks@),
))]
pub(crate) fn decoded_shape(blocks: &[u64], scales: &[u64]) -> Result<Vec<u64>, Mxfp4ShapeError> {
    let geometry = mxfp4_geometry(blocks, scales)?;
    // Every extent fits `u64`: the geometry bounds their product.
    Ok(vec![
        geometry.experts as u64,
        geometry.columns as u64,
        geometry.rows as u64,
    ])
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: blocks are rank four with a trailing axis of 16 bytes.
pub(crate) open spec fn blocks_shaped(blocks: Seq<u64>) -> bool {
    blocks.len() == 4 && blocks[3] == 16
}

/// Specification: scales are rank three and equal the blocks' leading axes.
pub(crate) open spec fn scales_match(blocks: Seq<u64>, scales: Seq<u64>) -> bool {
    &&& scales.len() == 3
    &&& scales[0] == blocks[0] && scales[1] == blocks[1] && scales[2] == blocks[2]
}

/// Specification: the expert, row, and group axes are all nonzero.
pub(crate) open spec fn axes_nonzero(blocks: Seq<u64>) -> bool {
    blocks[0] > 0 && blocks[1] > 0 && blocks[2] > 0
}

/// Specification: the decoded value count `E · R · 32 G` fits `usize` and `u64`.
pub(crate) open spec fn count_fits(blocks: Seq<u64>) -> bool {
    &&& blocks[0] * blocks[1] * (32 * blocks[2]) <= usize::MAX
    &&& blocks[0] * blocks[1] * (32 * blocks[2]) <= u64::MAX
}

/// Specification: the shape pairs [`mxfp4_geometry`] accepts, and no others.
///
/// Blocks `[E, R, G, 16]`, scales `[E, R, G]`, nonzero `E`, `R`, `G`, and a
/// decoded value count `E · R · 32 G` that fits both `usize` and `u64`.
pub(crate) open spec fn accepts(blocks: Seq<u64>, scales: Seq<u64>) -> bool {
    &&& blocks_shaped(blocks)
    &&& scales_match(blocks, scales)
    &&& axes_nonzero(blocks)
    &&& count_fits(blocks)
}

/// Specification: geometry `g` describes `[e, r, q, 16]` blocks and fits every count in `usize`.
pub(crate) open spec fn describes(g: Mxfp4Geometry) -> bool {
    &&& g.experts > 0 && g.rows > 0 && g.groups > 0
    &&& g.columns == 32 * g.groups
    &&& g.experts * g.rows * g.columns <= usize::MAX
    &&& g.experts * g.rows * g.columns <= u64::MAX
}

/// A row-major offset `(i·b + j)·c + k` and its partial products stay below `a·b·c`.
pub proof fn lemma_mul3_bounds(a: int, b: int, c: int, i: int, j: int, k: int)
    requires
        0 <= i < a,
        0 <= j < b,
        0 <= k < c,
    ensures
        (i * b + j) * c + k < a * b * c,
        0 <= (i * b + j) * c + k,
        0 <= i * b <= i * b + j,
        i * b + j < a * b,
        i * b + j <= (i * b + j) * c,
        (i * b + j) * c < a * b * c,
{
    assert(i * b + j <= (i * b + j) * c) by (nonlinear_arith)
        requires 0 <= i, 0 <= j, 0 <= b, c >= 1;
    assert(0 <= i * b) by (nonlinear_arith) requires 0 <= i, 0 <= b;
    assert(i * b + j < a * b) by (nonlinear_arith) requires 0 <= i < a, 0 <= j < b;
    assert((i * b + j) * c + k < (i * b + j + 1) * c) by (nonlinear_arith)
        requires 0 <= k < c, 0 <= i * b + j;
    assert((i * b + j + 1) * c <= a * b * c) by (nonlinear_arith)
        requires i * b + j + 1 <= a * b, 0 <= c;
    assert(0 <= (i * b + j) * c) by (nonlinear_arith) requires 0 <= i * b + j, 0 <= c;
}

} // verus!

/// Validates a blocks/scales shape pair and returns its extents.
///
/// Blocks must be `[E, R, G, 16]` and scales `[E, R, G]` with nonzero axes.
/// The decoded tensor holds `E · R · 32 G` values; the function rejects any
/// pair whose value count (and therefore its byte counts, at most eight bytes
/// per value) does not fit both `usize` and `u64`.
///
/// Verified: the result is `Ok` exactly for accepted pairs, and each error is
/// exactly the first violated rule in the order blocks, scales, empty axis,
/// overflow, so a diagnostic never misnames the defect.
///
/// # Errors
///
/// Returns the first [`Mxfp4ShapeError`] the pair violates.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(geometry =>
    ensures
        geometry matches Ok(_) <==> accepts(blocks@, scales@),
        geometry matches Err(Mxfp4ShapeError::Blocks) <==> !blocks_shaped(blocks@),
        geometry matches Err(Mxfp4ShapeError::Scales) <==>
            blocks_shaped(blocks@) && !scales_match(blocks@, scales@),
        geometry matches Err(Mxfp4ShapeError::Empty) <==>
            blocks_shaped(blocks@) && scales_match(blocks@, scales@) && !axes_nonzero(blocks@),
        geometry matches Err(Mxfp4ShapeError::Overflow) <==>
            blocks_shaped(blocks@) && scales_match(blocks@, scales@) && axes_nonzero(blocks@)
                && !count_fits(blocks@),
        geometry matches Ok(g) ==> {
            &&& describes(g)
            &&& blocks@.len() == 4 && scales@.len() == 3
            &&& g.experts == blocks@[0] && g.rows == blocks@[1] && g.groups == blocks@[2]
            &&& blocks@[3] == 16
            &&& scales@[0] == blocks@[0] && scales@[1] == blocks@[1] && scales@[2] == blocks@[2]
        },
))]
pub(crate) fn mxfp4_geometry(
    blocks: &[u64],
    scales: &[u64],
) -> Result<Mxfp4Geometry, Mxfp4ShapeError> {
    if blocks.len() != 4 || blocks[3] != 16 {
        return Err(Mxfp4ShapeError::Blocks);
    }
    if scales.len() != 3
        || scales[0] != blocks[0]
        || scales[1] != blocks[1]
        || scales[2] != blocks[2]
    {
        return Err(Mxfp4ShapeError::Scales);
    }
    if blocks[0] == 0 || blocks[1] == 0 || blocks[2] == 0 {
        return Err(Mxfp4ShapeError::Empty);
    }
    // Completeness: with nonzero axes every partial product divides the value
    // count, so a count within range overflows none of the checks below.
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(32 * blocks@[2] <= blocks@[0] * blocks@[1] * (32 * blocks@[2])) by (nonlinear_arith)
            requires blocks@[0] >= 1, blocks@[1] >= 1, blocks@[2] >= 1;
        assert(blocks@[0] * blocks@[1] <= blocks@[0] * blocks@[1] * (32 * blocks@[2])) by (nonlinear_arith)
            requires blocks@[0] >= 1, blocks@[1] >= 1, blocks@[2] >= 1;
    }
    let limit = if (usize::MAX as u64) < u64::MAX {
        usize::MAX as u64
    } else {
        u64::MAX
    };
    let Some(columns) = blocks[2].checked_mul(32) else {
        return Err(Mxfp4ShapeError::Overflow);
    };
    let Some(matrix) = blocks[0].checked_mul(blocks[1]) else {
        return Err(Mxfp4ShapeError::Overflow);
    };
    let Some(values) = matrix.checked_mul(columns) else {
        return Err(Mxfp4ShapeError::Overflow);
    };
    if values > limit {
        return Err(Mxfp4ShapeError::Overflow);
    }
    // Every factor divides `values <= limit`, so each fits `usize`.
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(blocks@[0] * blocks@[1] * columns == values);
        assert(blocks@[0] <= values) by (nonlinear_arith)
            requires blocks@[1] >= 1, columns >= 1, values == blocks@[0] * blocks@[1] * columns, blocks@[0] >= 0;
        assert(blocks@[1] <= values) by (nonlinear_arith)
            requires blocks@[0] >= 1, columns >= 1, values == blocks@[0] * blocks@[1] * columns, blocks@[1] >= 0;
        assert(columns <= values) by (nonlinear_arith)
            requires blocks@[0] >= 1, blocks@[1] >= 1, values == blocks@[0] * blocks@[1] * columns, columns >= 0;
    }
    Ok(Mxfp4Geometry {
        experts: blocks[0] as usize,
        rows: blocks[1] as usize,
        groups: blocks[2] as usize,
        columns: columns as usize,
    })
}

impl Mxfp4Geometry {
    /// Returns the decoded value count `E · R · 32 G`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(values =>
        requires
            describes(self),
        ensures
            values == self.experts * self.rows * self.columns,
    ))]
    #[must_use]
    pub(crate) fn values(self) -> usize {
        values_of(self)
    }

    /// Returns the packed block bytes `E · R · G · 16` (half the value count).
    ///
    /// Verified: exactly sixteen bytes for each of the `E · R · G` blocks.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(bytes =>
        requires
            describes(self),
        ensures
            bytes == self.experts * self.rows * self.groups * 16,
    ))]
    #[must_use]
    pub(crate) fn block_bytes(self) -> usize {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_count_factors(self);
        }
        values_of(self) / 2
    }

    /// Returns the scale count `E · R · G` (a 32nd of the value count).
    ///
    /// Verified: exactly one scale for each of the `E · R · G` blocks.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(count =>
        requires
            describes(self),
        ensures
            count == self.experts * self.rows * self.groups,
    ))]
    #[must_use]
    pub(crate) fn scale_count(self) -> usize {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_count_factors(self);
        }
        values_of(self) / BLOCK_VALUES
    }
}

#[cfg(verus_keep_ghost)]
verus! {

/// The value count is 32 values, or 16 block bytes, per scale.
proof fn lemma_count_factors(g: Mxfp4Geometry)
    requires
        describes(g),
    ensures
        g.experts * g.rows * g.columns == 32 * (g.experts * g.rows * g.groups),
        (g.experts * g.rows * g.columns) / 2 == g.experts * g.rows * g.groups * 16,
        (g.experts * g.rows * g.columns) / 32 == g.experts * g.rows * g.groups,
{
    let blocks = g.experts * g.rows * g.groups;
    assert(g.experts * g.rows * g.columns == 32 * blocks) by (nonlinear_arith)
        requires g.columns == 32 * g.groups, blocks == g.experts * g.rows * g.groups;
    assert(blocks * 16 == g.experts * g.rows * g.groups * 16);
}

} // verus!

/// Returns the decoded value count `E · R · 32 G` of a validated geometry.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(values =>
    requires
        describes(geometry),
    ensures
        values == geometry.experts * geometry.rows * geometry.columns,
))]
pub(crate) fn values_of(geometry: Mxfp4Geometry) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(geometry.experts * geometry.rows <= geometry.experts * geometry.rows * geometry.columns)
            by (nonlinear_arith)
            requires geometry.columns >= 1, geometry.experts * geometry.rows >= 0;
    }
    geometry.experts * geometry.rows * geometry.columns
}

/// Splits one block byte into its two FP4 codes `(low, high)`.
///
/// The low nibble is the even decoded column `32 g + 2 b`, the high nibble the
/// odd column `32 g + 2 b + 1`, as Transformers reads `blk & 0x0F` and
/// `blk >> 4`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(codes =>
    ensures
        codes.0 == byte % 16,
        codes.1 == byte / 16,
        codes.0 < 16 && codes.1 < 16,
        codes.0 + 16 * codes.1 == byte,
))]
pub(crate) const fn fp4_codes(byte: u8) -> (u8, u8) {
    (byte % 16, byte / 16)
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the binary64 encoding of `fp4(code) · 2^(scale - 127)`, or the special codes'.
pub(crate) open spec fn value_bits(scale: int, code: int) -> int {
    let sign = (code / 8) * SIGN_BIT;
    let magnitude = code % 8;
    if scale == 255 {
        if magnitude == 0 { CANONICAL_NAN_BITS as int } else { sign + INFINITY_BITS }
    } else if magnitude == 0 {
        sign
    } else if magnitude == 1 {
        sign + (scale + EXPONENT_OFFSET) * EXPONENT_UNIT
    } else {
        sign + (magnitude / 2 + scale + EXPONENT_OFFSET) * EXPONENT_UNIT
            + (code % 2) * HALF_FRACTION
    }
}

} // verus!

/// Returns the binary64 encoding of the decoded value of `code` under `scale`.
///
/// With magnitude code `m = code mod 8` and exponent `e = scale - 127`:
///
/// * `m = 0`: a zero with the code's sign (`+0` or `-0`);
/// * `m = 1`: `±2^(e - 1)`, biased binary64 exponent `scale + 895`, no fraction;
/// * `m >= 2`: `±(1 + (m mod 2)/2) · 2^(⌊m/2⌋ - 1 + e)`, biased exponent
///   `⌊m/2⌋ + scale + 895` and fraction `2^51` exactly when `m` is odd.
///
/// Both exponents lie in `895..=1152`, inside binary64's normal range, so the
/// encoding is exact. Scale code 255 yields the canonical positive quiet NaN
/// for `m = 0` and `±inf` otherwise (see the module documentation).
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(bits =>
    requires
        code < 16,
    ensures
        bits == value_bits(scale as int, code as int),
        scale == 255 && code % 8 == 0 ==> bits == CANONICAL_NAN_BITS,
        scale == 255 && code % 8 != 0 ==> bits == (code / 8) as u64 * SIGN_BIT + INFINITY_BITS,
        scale < 255 && code % 8 == 0 ==> bits == (code / 8) as u64 * SIGN_BIT,
        scale < 255 && code % 8 == 1 ==>
            bits == (code / 8) as u64 * SIGN_BIT + (scale as u64 + EXPONENT_OFFSET) * EXPONENT_UNIT,
        scale < 255 && code % 8 >= 2 ==> bits == (code / 8) as u64 * SIGN_BIT
            + ((code % 8) / 2 + scale as u64 + EXPONENT_OFFSET) * EXPONENT_UNIT
            + (code % 2) as u64 * HALF_FRACTION,
))]
pub(crate) fn exact_value_bits(scale: u8, code: u8) -> u64 {
    let sign = (code / 8) as u64 * SIGN_BIT;
    let magnitude = code % 8;
    if scale == 255 {
        if magnitude == 0 {
            return CANONICAL_NAN_BITS;
        }
        return sign + INFINITY_BITS;
    }
    if magnitude == 0 {
        return sign;
    }
    if magnitude == 1 {
        return sign + (scale as u64 + EXPONENT_OFFSET) * EXPONENT_UNIT;
    }
    let exponent = (magnitude / 2) as u64 + scale as u64 + EXPONENT_OFFSET;
    let fraction = (code % 2) as u64 * HALF_FRACTION;
    sign + exponent * EXPONENT_UNIT + fraction
}

/// Returns the byte offset of block `group` of `row` of `expert` in the blocks tensor.
///
/// The block occupies bytes `[offset, offset + 16)`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(offset =>
    requires
        describes(geometry),
        expert < geometry.experts,
        row < geometry.rows,
        group < geometry.groups,
    ensures
        offset == ((expert * geometry.rows + row) * geometry.groups + group) * 16,
        offset + 16 <= geometry.experts * geometry.rows * geometry.columns / 2,
))]
pub(crate) fn block_offset(
    geometry: Mxfp4Geometry,
    expert: usize,
    row: usize,
    group: usize,
) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_mul3_bounds(
            geometry.experts as int, geometry.rows as int, geometry.groups as int,
            expert as int, row as int, group as int,
        );
        let index = (expert * geometry.rows + row) * geometry.groups + group;
        assert(geometry.experts * geometry.rows * geometry.columns
            == 32 * (geometry.experts * geometry.rows * geometry.groups)) by (nonlinear_arith)
            requires geometry.columns == 32 * geometry.groups;
    }
    scale_offset(geometry, expert, row, group) * BLOCK_BYTES
}

/// Returns the offset of the scale shared by block `group` of `row` of `expert`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(offset =>
    requires
        describes(geometry),
        expert < geometry.experts,
        row < geometry.rows,
        group < geometry.groups,
    ensures
        offset == (expert * geometry.rows + row) * geometry.groups + group,
        offset < geometry.experts * geometry.rows * geometry.groups,
        (offset + 1) * 32 <= geometry.experts * geometry.rows * geometry.columns,
))]
pub(crate) fn scale_offset(
    geometry: Mxfp4Geometry,
    expert: usize,
    row: usize,
    group: usize,
) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_mul3_bounds(
            geometry.experts as int, geometry.rows as int, geometry.groups as int,
            expert as int, row as int, group as int,
        );
        assert(geometry.experts * geometry.rows * geometry.columns
            == 32 * (geometry.experts * geometry.rows * geometry.groups)) by (nonlinear_arith)
            requires geometry.columns == 32 * geometry.groups;
        assert(geometry.experts * geometry.rows * geometry.groups <= usize::MAX);
    }
    (expert * geometry.rows + row) * geometry.groups + group
}

/// Returns the element offset of decoded `(expert, column, row)` in the transposed output.
///
/// The output is `[E, 32 G, R]` row-major, so the value of row `row` at
/// decoded column `column` lands at `(expert · 32 G + column) · R + row`.
///
/// This is the layout specification the decoder implements: production
/// decoding places values through [`unit_coordinates`] and
/// [`unit_value_bytes`], which are proved to reach exactly these offsets, and
/// unit tests compare every decoded element against this formula, so it is
/// compiled only for tests and proofs.
#[cfg(any(test, verus_keep_ghost))]
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(offset =>
    requires
        describes(geometry),
        expert < geometry.experts,
        column < geometry.columns,
        row < geometry.rows,
    ensures
        offset == (expert * geometry.columns + column) * geometry.rows + row,
        offset < geometry.experts * geometry.rows * geometry.columns,
))]
pub(crate) fn transposed_offset(
    geometry: Mxfp4Geometry,
    expert: usize,
    column: usize,
    row: usize,
) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_mul3_bounds(
            geometry.experts as int, geometry.columns as int, geometry.rows as int,
            expert as int, column as int, row as int,
        );
        assert(geometry.experts * geometry.columns * geometry.rows
            == geometry.experts * geometry.rows * geometry.columns) by (nonlinear_arith);
    }
    (expert * geometry.columns + column) * geometry.rows + row
}

/// Returns the decode-table entry of `code` under `scale`: `16 · scale + (code mod 16)`.
///
/// Verified: the index is in bounds of the [`TABLE_ENTRIES`]-entry table and is
/// a bijection with [`table_coordinates`], so every `(scale, code)` pair owns
/// exactly one entry.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(index =>
    ensures
        index == 16 * scale + code % 16,
        index < TABLE_ENTRIES,
))]
const fn table_index(scale: u8, code: u8) -> usize {
    scale as usize * FP4_CODES + (code % 16) as usize
}

/// Returns the `(scale, code)` pair stored at decode-table entry `index`.
///
/// Verified: the inverse of [`table_index`], so filling entries in index order
/// visits every pair once, with scales outer and codes inner.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(pair =>
    requires
        index < TABLE_ENTRIES,
    ensures
        pair.1 < 16,
        16 * pair.0 + pair.1 == index,
))]
const fn table_coordinates(index: usize) -> (u8, u8) {
    ((index / FP4_CODES) as u8, (index % FP4_CODES) as u8)
}

/// A decode table: the target encoding of every `(scale, code)` pair.
///
/// Entry `16 · scale + code` holds the native-endian bytes of the decoded
/// value of `code` under `scale` in a `W`-byte target dtype.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verifier::allow(autoderive_clone_without_spec))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Mxfp4Table<const W: usize> {
    /// [`TABLE_ENTRIES`] encodings indexed `16 · scale + code`.
    entries: Vec<[u8; W]>,
}

impl<const W: usize> Mxfp4Table<W> {
    /// Builds the table by encoding every exact binary64 value with `encode`.
    ///
    /// `encode` receives [`exact_value_bits`] and returns the target dtype's
    /// native-endian bytes: the identity for F64, a cast for F32 (exact up to
    /// overflow), and one round-to-nearest-even step for BF16 and F16.
    pub(crate) fn new(encode: impl FnMut(u64) -> [u8; W]) -> Self {
        encoded_table(encode)
    }

    /// Returns the encoding of `code` under `scale`.
    ///
    /// Verified: entry `16 · scale + code`, which every table has.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(encoding =>
        requires
            self.entries.len() == TABLE_ENTRIES,
            code < 16,
        ensures
            encoding == self.entries@[16 * scale + code],
    ))]
    #[must_use]
    fn get(&self, scale: u8, code: u8) -> [u8; W] {
        self.entries[table_index(scale, code)]
    }
}

/// Encodes the exact value of every `(scale, code)` pair with `encode`, in table order.
///
/// This is [`Mxfp4Table::new`] as a free function, because Verus takes no
/// contract on an associated function without `self`.
///
/// Verified: the table has [`TABLE_ENTRIES`] entries, and entry
/// `16 · scale + code` is an answer of `encode` to the exact value of `code`
/// under `scale`, for every pair. What an encoder answers is not part of the
/// proof; one that always answers a value alike fixes the whole table.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(table =>
    requires
        forall|bits: u64| #[trigger] call_requires(encode, (bits,)),
    ensures
        table.entries.len() == TABLE_ENTRIES,
        forall|scale: int, code: int| 0 <= scale < 256 && 0 <= code < 16 ==>
            call_ensures(
                encode,
                (#[trigger] value_bits(scale, code) as u64,),
                table.entries@[16 * scale + code],
            ),
))]
fn encoded_table<const W: usize, F: FnMut(u64) -> [u8; W]>(encode: F) -> Mxfp4Table<W> {
    #[cfg(verus_keep_ghost)]
    proof_decl! {
        let ghost encoder = encode;
    }
    let mut encode = encode;
    let mut entries: Vec<[u8; W]> = Vec::with_capacity(TABLE_ENTRIES);
    // Entry `i` holds pair `table_coordinates(i)`: scales outer, codes inner.
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= TABLE_ENTRIES,
            entries.len() == index,
            encode == encoder,
            forall|bits: u64| #[trigger] call_requires(encode, (bits,)),
            forall|scale: int, code: int|
                0 <= scale < 256 && 0 <= code < 16 && 16 * scale + code < index ==>
                    call_ensures(
                        encode,
                        (#[trigger] value_bits(scale, code) as u64,),
                        entries@[16 * scale + code],
                    ),
        decreases TABLE_ENTRIES - index,
    ))]
    while index < TABLE_ENTRIES {
        let (scale, code) = table_coordinates(index);
        let entry = encode(exact_value_bits(scale, code));
        entries.push(entry);
        index += 1;
    }
    Mxfp4Table { entries }
}

/// How [`decode_transposed`] splits its `E · G` independent units over threads.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodePartition {
    /// Output bytes of one unit: its `32 · R` values of `W` bytes each.
    pub(crate) unit_bytes: usize,
    /// Units per thread chunk, `⌈(E · G) / threads⌉`.
    pub(crate) units_per_thread: usize,
    /// Output bytes of one full thread chunk, `units_per_thread · unit_bytes`.
    pub(crate) chunk_bytes: usize,
    /// Threads to run the chunks on; one means the caller's thread alone.
    pub(crate) threads: usize,
}

#[cfg(verus_keep_ghost)]
use crate::division::ceiling;

/// Splits a decode of `geometry` into per-thread chunks of whole units.
///
/// `available` is the parallelism the caller may use and `scalar_bytes` the
/// target dtype width `W`. Unit `u = e · G + g` owns the `32 · R` output values
/// of expert `e`, column group `g` (see [`unit_coordinates`]); the output is
/// cut into chunks of `units_per_thread` whole units.
///
/// Verified: the thread count is one below `PARALLEL_MIN_VALUES` values and
/// `min(available, E · G)` otherwise; `units_per_thread` is the exact ceiling
/// of `E · G` over the threads, so the chunks number at most `threads` and
/// cover every unit exactly once (`(n - 1) · k < E · G <= n · k` for `n`
/// chunks of `k` units); the `E · G` units of `unit_bytes` partition the
/// `values · W` output bytes exactly; and every product is overflow-free.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(partition =>
    requires
        describes(geometry),
        available >= 1,
        scalar_bytes >= 1,
        geometry.experts * geometry.rows * geometry.columns * scalar_bytes <= usize::MAX,
    ensures
        partition.threads == (if geometry.experts * geometry.rows * geometry.columns
            < PARALLEL_MIN_VALUES {
            1
        } else if available < geometry.experts * geometry.groups {
            available as int
        } else {
            geometry.experts * geometry.groups
        }),
        1 <= partition.threads <= geometry.experts * geometry.groups,
        partition.threads <= available,
        partition.unit_bytes == 32 * geometry.rows * scalar_bytes,
        partition.unit_bytes >= 1,
        geometry.experts * geometry.groups * partition.unit_bytes
            == geometry.experts * geometry.rows * geometry.columns * scalar_bytes,
        partition.units_per_thread
            == ceiling(geometry.experts * geometry.groups, partition.threads as int),
        1 <= partition.units_per_thread <= geometry.experts * geometry.groups,
        partition.chunk_bytes == partition.units_per_thread * partition.unit_bytes,
        partition.chunk_bytes <= geometry.experts * geometry.rows * geometry.columns
            * scalar_bytes,
        ceiling(geometry.experts * geometry.groups, partition.units_per_thread as int)
            <= partition.threads,
        (ceiling(geometry.experts * geometry.groups, partition.units_per_thread as int) - 1)
            * partition.units_per_thread < geometry.experts * geometry.groups,
        geometry.experts * geometry.groups <= ceiling(
            geometry.experts * geometry.groups,
            partition.units_per_thread as int,
        ) * partition.units_per_thread,
))]
pub(crate) fn decode_partition(
    geometry: Mxfp4Geometry,
    available: usize,
    scalar_bytes: usize,
) -> DecodePartition {
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_unit_sizes(geometry, scalar_bytes);
    }
    let values = values_of(geometry);
    let units = geometry.experts * geometry.groups;
    let unit_bytes = BLOCK_VALUES * geometry.rows * scalar_bytes;
    let threads = if values < PARALLEL_MIN_VALUES {
        1
    } else if available < units {
        available
    } else {
        units
    };
    let quotient = units / threads;
    #[cfg(verus_keep_ghost)]
    proof! {
        // A nonzero remainder needs at least two threads, so `quotient < units`.
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(units as int, threads as int);
        assert(quotient * threads <= units) by (nonlinear_arith)
            requires
                units == threads * quotient + units % threads,
                units % threads >= 0,
        ;
        if units % threads != 0 {
            assert(quotient < units) by (nonlinear_arith)
                requires quotient * threads <= units, threads >= 2, units >= 1;
        }
    }
    // `div_ceil` has no Verus specification; `is_multiple_of` has one.
    let units_per_thread = if units.is_multiple_of(threads) {
        quotient
    } else {
        quotient + 1
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_chunk_cover(units as int, threads as int, units_per_thread as int);
        assert(units_per_thread * unit_bytes <= units * unit_bytes) by (nonlinear_arith)
            requires units_per_thread <= units, unit_bytes >= 0;
    }
    DecodePartition {
        unit_bytes,
        units_per_thread,
        chunk_bytes: units_per_thread * unit_bytes,
        threads,
    }
}

/// Returns the expert and column group of decode unit `unit = e · G + g`.
///
/// Verified: `(e, g)` is in range and recovers `unit`, and unit `u`'s values
/// are exactly the transposed-output elements `[u · 32 R, (u + 1) · 32 R)`:
/// decoded column `32 g + j` of row `r` lies at element `u · 32 R + j · R + r`
/// of the `[E, 32 G, R]` output, so consecutive `unit_bytes` output chunks
/// belong to consecutive units.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(coordinates =>
    requires
        describes(geometry),
        unit < geometry.experts * geometry.groups,
    ensures
        coordinates.0 < geometry.experts,
        coordinates.1 < geometry.groups,
        unit == coordinates.0 * geometry.groups + coordinates.1,
        coordinates.0 == unit / geometry.groups && coordinates.1 == unit % geometry.groups,
        forall|j: int, r: int| 0 <= j < 32 && 0 <= r < geometry.rows ==>
            (coordinates.0 * geometry.columns + 32 * coordinates.1 + j) * geometry.rows + r
                == #[trigger] unit_element(geometry.rows as int, unit as int, j, r),
))]
pub(crate) fn unit_coordinates(geometry: Mxfp4Geometry, unit: usize) -> (usize, usize) {
    let expert = unit / geometry.groups;
    let group = unit % geometry.groups;
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(unit as int, geometry.groups as int);
        assert(unit == expert * geometry.groups + group) by (nonlinear_arith)
            requires unit == geometry.groups * expert + group;
        assert(expert < geometry.experts) by (nonlinear_arith)
            requires
                unit == expert * geometry.groups + group,
                unit < geometry.experts * geometry.groups,
                0 <= group,
                geometry.groups > 0,
        ;
        assert forall|j: int, r: int| 0 <= j < 32 && 0 <= r < geometry.rows implies
            (expert * geometry.columns + 32 * group + j) * geometry.rows + r
                == #[trigger] unit_element(geometry.rows as int, unit as int, j, r)
        by {
            assert((expert * geometry.columns + 32 * group + j) * geometry.rows + r
                == unit * (32 * geometry.rows) + j * geometry.rows + r) by (nonlinear_arith)
                requires
                    geometry.columns == 32 * geometry.groups,
                    unit == expert * geometry.groups + group,
            ;
        }
    }
    (expert, group)
}

/// Returns the byte offsets, within its unit, of the two values packed in block byte `byte_index`.
///
/// Byte `b` of a row's block holds decoded columns `2 b` (low nibble) and
/// `2 b + 1` (high nibble); inside the unit, column `j` of row `r` is element
/// `j · R + r`, stored in `width` bytes.
///
/// Verified: the offsets are exactly `(2 b · R + r) · W` and
/// `((2 b + 1) · R + r) · W`, both values fit inside the unit's `32 · R · W`
/// bytes without overlapping, and (with `lemma_value_slots_injective`) no two
/// `(column, row)` pairs share an element, so each unit element is written once.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(offsets =>
    requires
        row < rows,
        byte_index < BLOCK_BYTES,
        width >= 1,
        BLOCK_VALUES * rows * width <= usize::MAX,
    ensures
        offsets.0 == (2 * byte_index * rows + row) * width,
        offsets.1 == ((2 * byte_index + 1) * rows + row) * width,
        offsets.0 + width <= offsets.1,
        offsets.1 + width <= BLOCK_VALUES * rows * width,
))]
pub(crate) fn unit_value_bytes(
    rows: usize,
    row: usize,
    byte_index: usize,
    width: usize,
) -> (usize, usize) {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(2 * byte_index * rows <= 30 * rows) by (nonlinear_arith)
            requires byte_index < 16;
        assert(32 * rows <= 32 * rows * width) by (nonlinear_arith)
            requires width >= 1;
        assert(row + 2 * byte_index * rows + rows <= 32 * rows) by (nonlinear_arith)
            requires byte_index < 16, row < rows;
        assert((row + 2 * byte_index * rows) * width <= 32 * rows * width) by (nonlinear_arith)
            requires row + 2 * byte_index * rows <= 32 * rows, width >= 1;
        assert(rows * width <= 32 * rows * width) by (nonlinear_arith)
            requires width >= 1;
        assert((row + 2 * byte_index * rows) * width + rows * width
            == (row + 2 * byte_index * rows + rows) * width) by (nonlinear_arith);
        assert((row + 2 * byte_index * rows + rows) * width <= 32 * rows * width)
            by (nonlinear_arith)
            requires row + 2 * byte_index * rows + rows <= 32 * rows, width >= 1;
        assert((2 * byte_index + 1) * rows + row < 32 * rows) by (nonlinear_arith)
            requires byte_index < 16, row < rows;
        assert(((2 * byte_index + 1) * rows + row + 1) * width <= 32 * rows * width)
            by (nonlinear_arith)
            requires (2 * byte_index + 1) * rows + row < 32 * rows, width >= 1;
        assert((2 * byte_index * rows + row) * width + width <= ((2 * byte_index + 1) * rows
            + row) * width) by (nonlinear_arith)
            requires rows >= 1, width >= 1;
        assert(((2 * byte_index + 1) * rows + row) * width
            == (2 * byte_index * rows + row) * width + rows * width) by (nonlinear_arith);
        assert(((2 * byte_index + 1) * rows + row) * width + width
            == ((2 * byte_index + 1) * rows + row + 1) * width) by (nonlinear_arith);
        assert((row + 2 * byte_index * rows) * width == (2 * byte_index * rows + row) * width);
    }
    let even = (row + 2 * byte_index * rows) * width;
    let odd = even + rows * width;
    (even, odd)
}

#[cfg(verus_keep_ghost)]
verus! {

/// Distinct `(column, row)` pairs of a unit occupy distinct elements `column · R + row`.
pub proof fn lemma_value_slots_injective(rows: int, first: (int, int), second: (int, int))
    requires
        rows >= 1,
        0 <= first.1 < rows,
        0 <= second.1 < rows,
        0 <= first.0,
        0 <= second.0,
        first.0 * rows + first.1 == second.0 * rows + second.1,
    ensures
        first == second,
{
    if first.0 < second.0 {
        assert(first.0 * rows + first.1 < second.0 * rows + second.1) by (nonlinear_arith)
            requires first.0 < second.0, first.1 < rows, second.1 >= 0, rows >= 1;
    } else if second.0 < first.0 {
        assert(second.0 * rows + second.1 < first.0 * rows + first.1) by (nonlinear_arith)
            requires second.0 < first.0, second.1 < rows, first.1 >= 0, rows >= 1;
    }
}

/// Specification: element `u · 32 R + j · R + r` of the transposed output.
pub open spec fn unit_element(rows: int, unit: int, j: int, r: int) -> int {
    unit * (32 * rows) + j * rows + r
}

/// The per-unit byte count is positive and the units tile the output bytes.
proof fn lemma_unit_sizes(g: Mxfp4Geometry, scalar_bytes: usize)
    requires
        describes(g),
        scalar_bytes >= 1,
        g.experts * g.rows * g.columns * scalar_bytes <= usize::MAX,
    ensures
        1 <= g.experts * g.groups <= g.experts * g.rows * g.columns,
        32 * g.rows * scalar_bytes <= g.experts * g.rows * g.columns * scalar_bytes,
        32 * g.rows * scalar_bytes >= 1,
        32 * g.rows <= usize::MAX,
        g.experts * g.groups * (32 * g.rows * scalar_bytes)
            == g.experts * g.rows * g.columns * scalar_bytes,
{
    assert(g.experts * g.rows * g.columns == (g.experts * g.groups) * (32 * g.rows))
        by (nonlinear_arith)
        requires g.columns == 32 * g.groups;
    assert(g.experts * g.groups >= 1) by (nonlinear_arith)
        requires g.experts >= 1, g.groups >= 1;
    assert(g.experts * g.groups <= (g.experts * g.groups) * (32 * g.rows)) by (nonlinear_arith)
        requires g.rows >= 1, g.experts * g.groups >= 0;
    assert(32 * g.rows <= (g.experts * g.groups) * (32 * g.rows)) by (nonlinear_arith)
        requires g.experts >= 1, g.groups >= 1, g.rows >= 0;
    assert(32 * g.rows * scalar_bytes <= (g.experts * g.groups) * (32 * g.rows) * scalar_bytes)
        by (nonlinear_arith)
        requires g.experts >= 1, g.groups >= 1, g.rows >= 0, scalar_bytes >= 1;
    assert(32 * g.rows <= 32 * g.rows * scalar_bytes) by (nonlinear_arith)
        requires scalar_bytes >= 1, g.rows >= 0;
    assert(32 * g.rows * scalar_bytes >= 1) by (nonlinear_arith)
        requires scalar_bytes >= 1, g.rows >= 1;
    assert(g.experts * g.groups * (32 * g.rows * scalar_bytes)
        == (g.experts * g.groups) * (32 * g.rows) * scalar_bytes) by (nonlinear_arith);
}

/// Chunks of `k = ⌈units / threads⌉` units number at most `threads` and cover every unit once.
proof fn lemma_chunk_cover(units: int, threads: int, k: int)
    requires
        units >= 1,
        1 <= threads <= units,
        k == ceiling(units, threads),
    ensures
        1 <= k <= units,
        ceiling(units, k) <= threads,
        (ceiling(units, k) - 1) * k < units,
        units <= ceiling(units, k) * k,
{
    let q = units / threads;
    let r = units % threads;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(units, threads);
    assert(units == q * threads + r);
    assert(0 <= r < threads);
    // k * threads >= units, so ceil(units / k) <= threads.
    assert(k * threads >= units) by (nonlinear_arith)
        requires units == q * threads + r, 0 <= r < threads, k == (if r == 0 { q } else { q + 1 });
    assert(q >= 1) by (nonlinear_arith)
        requires units == q * threads + r, 0 <= r < threads, threads <= units, threads >= 1;
    assert(k <= units) by (nonlinear_arith)
        requires
            units == q * threads + r,
            0 <= r < threads,
            k == (if r == 0 { q } else { q + 1 }),
            threads >= 1,
            q >= 1,
    ;
    let n = ceiling(units, k);
    let qq = units / k;
    let rr = units % k;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(units, k);
    assert(units == qq * k + rr);
    assert(n * k >= units) by (nonlinear_arith)
        requires units == qq * k + rr, 0 <= rr < k, n == (if rr == 0 { qq } else { qq + 1 });
    assert((n - 1) * k < units) by (nonlinear_arith)
        requires
            units == qq * k + rr,
            0 <= rr < k,
            n == (if rr == 0 { qq } else { qq + 1 }),
            units >= 1,
    ;
    assert(n <= threads) by (nonlinear_arith)
        requires (n - 1) * k < units, units <= k * threads, k >= 1;
}

} // verus!

/// Returns whether the payload lengths are those of `geometry` in a `width`-byte target.
///
/// Verified: exactly when there are sixteen bytes and one scale per block and
/// `width` output bytes per value, a product beyond `usize` included as a
/// mismatch. Accepted lengths satisfy what [`decode_partition`] and
/// [`decode_units`] require of them.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(matches =>
    requires
        describes(geometry),
    ensures
        matches == (blocks == geometry.experts * geometry.rows * geometry.groups * 16
            && scales == geometry.experts * geometry.rows * geometry.groups
            && output == geometry.experts * geometry.rows * geometry.columns * width),
))]
fn payload_matches(
    geometry: Mxfp4Geometry,
    blocks: usize,
    scales: usize,
    output: usize,
    width: usize,
) -> bool {
    if blocks != geometry.block_bytes() || scales != geometry.scale_count() {
        return false;
    }
    match geometry.values().checked_mul(width) {
        Some(bytes) => bytes == output,
        None => false,
    }
}

/// Decodes a validated blocks/scales pair into Transformers' `[E, 32 G, R]` layout.
///
/// `blocks` holds `geometry.block_bytes()` bytes, `scales` `geometry.scale_count()`
/// codes, and `output` exactly `geometry.values() · W` bytes; every value is
/// written. The work splits into `E · G` independent units, one per expert and
/// column group: unit `(e, g)` owns the contiguous output rows
/// `[e · 32 G + 32 g, e · 32 G + 32 g + 32)` and reads block `g` of every row of
/// expert `e`. Units are distributed over up to
/// [`std::thread::available_parallelism`] scoped threads, so large tensors
/// decode in parallel without synchronization (each thread owns its outputs).
///
/// Verus does not check this function. It cuts the output into the chunks of the
/// verified [`decode_partition`] and has [`decode_units`] decode each of them.
///
/// # Errors
///
/// Returns [`Mxfp4ShapeError::Overflow`] when a slice length disagrees with
/// the geometry, before writing anything.
pub(crate) fn decode_transposed<const W: usize>(
    blocks: &[u8],
    scales: &[u8],
    geometry: Mxfp4Geometry,
    table: &Mxfp4Table<W>,
    output: &mut [u8],
) -> Result<(), Mxfp4ShapeError> {
    if !payload_matches(geometry, blocks.len(), scales.len(), output.len(), W) {
        return Err(Mxfp4ShapeError::Overflow);
    }
    // The partition stays on one thread below the threshold, so skip the system query there.
    let available = if geometry.values() < PARALLEL_MIN_VALUES {
        1
    } else {
        std::thread::available_parallelism().map_or(1, usize::from)
    };
    let partition = decode_partition(geometry, available, W);
    std::thread::scope(|scope| {
        for (chunk, slice) in output.chunks_mut(partition.chunk_bytes).enumerate() {
            // `lemma_chunk_has_whole_units` shows that every chunk holds whole units that exist.
            let first_unit = chunk * partition.units_per_thread;
            let unit_bytes = partition.unit_bytes;
            let mut work = move || {
                decode_units(
                    blocks, scales, geometry, table, first_unit, unit_bytes, slice,
                );
            };
            if partition.threads == 1 {
                work();
            } else {
                scope.spawn(work);
            }
        }
    });
    Ok(())
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the FP4 code of `column` in the 16-byte block at `start`.
///
/// Even columns lie in low nibbles, odd ones in high nibbles.
pub(crate) open spec fn packed_code(blocks: Seq<u8>, start: int, column: int) -> int {
    let byte = blocks[start + column / 2] as int;
    if column % 2 == 0 { byte % 16 } else { byte / 16 }
}

/// Specification: element `column · R + row` of a unit's output holds the decoded value.
///
/// `entries` are the encodings of a decode table, each of `width` bytes. The
/// value is entry `16 · scale + code` for the scale of block `g` of row `row`
/// of expert `e` and the code of `column` in that block, for `unit = e · G + g`.
pub(crate) open spec fn is_decoded<E: View<V = Seq<u8>>>(
    output: Seq<u8>,
    blocks: Seq<u8>,
    scales: Seq<u8>,
    geometry: Mxfp4Geometry,
    entries: Seq<E>,
    width: int,
    unit: int,
    row: int,
    column: int,
) -> bool {
    let expert = unit / (geometry.groups as int);
    let group = unit % (geometry.groups as int);
    let block = (expert * geometry.rows + row) * geometry.groups + group;
    let slot = (column * geometry.rows + row) * width;
    output.subrange(slot, slot + width)
        == entries[16 * scales[block] + packed_code(blocks, block * 16, column)]@
}

/// Once every unit is decoded, the output is the transposed tensor.
///
/// `width` is the target dtype width `W`, and `unit` owns the bytes
/// `[unit · 32 R · W, (unit + 1) · 32 R · W)`. The value of
/// row `row` at decoded column `column` of expert `expert` then lies at element
/// `(expert · 32 G + column) · R + row`, the offset `transposed_offset`, and is
/// the table entry of its block's scale and its own code.
pub(crate) proof fn lemma_decoded_units_form_the_tensor<E: View<V = Seq<u8>>>(
    output: Seq<u8>,
    blocks: Seq<u8>,
    scales: Seq<u8>,
    geometry: Mxfp4Geometry,
    entries: Seq<E>,
    width: int,
    expert: int,
    column: int,
    row: int,
)
    requires
        describes(geometry),
        width >= 1,
        output.len() == geometry.experts * geometry.rows * geometry.columns * width,
        0 <= expert < geometry.experts,
        0 <= column < geometry.columns,
        0 <= row < geometry.rows,
        ({
            let unit = expert * geometry.groups + column / 32;
            let bytes = 32 * geometry.rows * width;
            is_decoded(output.subrange(unit * bytes, unit * bytes + bytes), blocks, scales,
                geometry, entries, width, unit, row, column % 32)
        }),
    ensures
        ({
            let slot = ((expert * geometry.columns + column) * geometry.rows + row) * width;
            let block = (expert * geometry.rows + row) * geometry.groups + column / 32;
            &&& 0 <= slot && slot + width <= output.len()
            &&& output.subrange(slot, slot + width)
                == entries[16 * scales[block] + packed_code(blocks, block * 16, column % 32)]@
        }),
{
    let rows = geometry.rows as int;
    let groups = geometry.groups as int;
    let group = column / 32;
    let inner = column % 32;
    let unit = expert * groups + group;
    let bytes = 32 * geometry.rows * width;
    let element = inner * rows + row;
    let slot = ((expert * geometry.columns + column) * geometry.rows + row) * width;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(unit, groups, expert, group);
    lemma_element_in_unit(rows, row, inner, width);
    assert(expert * groups + groups <= geometry.experts * groups) by (nonlinear_arith)
        requires expert + 1 <= geometry.experts, groups >= 0;
    assert(geometry.experts * groups * bytes == output.len()) by (nonlinear_arith)
        requires
            geometry.columns == 32 * groups,
            bytes == 32 * geometry.rows * width,
            output.len() == geometry.experts * geometry.rows * geometry.columns * width,
    ;
    assert(unit * bytes + bytes <= geometry.experts * groups * bytes) by (nonlinear_arith)
        requires unit + 1 <= geometry.experts * groups, bytes >= 0;
    assert(0 <= unit * bytes) by (nonlinear_arith)
        requires unit == expert * groups + group, expert >= 0, groups >= 0, group >= 0, bytes >= 0;
    assert(slot == unit * bytes + element * width) by (nonlinear_arith)
        requires
            slot == ((expert * geometry.columns + column) * geometry.rows + row) * width,
            geometry.columns == 32 * groups,
            column == 32 * group + inner,
            unit == expert * groups + group,
            bytes == 32 * geometry.rows * width,
            element == inner * rows + row,
            rows == geometry.rows,
    ;
    assert(output.subrange(unit * bytes, unit * bytes + bytes)
        .subrange(element * width, element * width + width) =~= output.subrange(slot, slot + width));
}

/// Specification: `after` is `before` with `value` at `[offset, offset + value.len())`.
pub(crate) open spec fn is_written(
    before: Seq<u8>,
    after: Seq<u8>,
    offset: int,
    value: Seq<u8>,
) -> bool {
    &&& after.len() == before.len()
    &&& after.subrange(offset, offset + value.len()) == value
    &&& forall|index: int| 0 <= index < before.len()
        && !(offset <= index < offset + value.len()) ==> after[index] == #[trigger] before[index]
}

/// Writing element `written` of `width` bytes leaves every other element alone.
proof fn lemma_other_elements_survive(
    before: Seq<u8>,
    after: Seq<u8>,
    written: int,
    other: int,
    width: int,
    value: Seq<u8>,
)
    requires
        width >= 1,
        value.len() == width,
        is_written(before, after, written * width, value),
        0 <= other,
        other * width + width <= before.len(),
        other != written,
    ensures
        after.subrange(other * width, other * width + width)
            == before.subrange(other * width, other * width + width),
{
    assert(other * width >= 0) by (nonlinear_arith) requires other >= 0, width >= 1;
    if other < written {
        assert(other * width + width <= written * width) by (nonlinear_arith)
            requires other + 1 <= written, width >= 1;
    } else {
        assert(written * width + width <= other * width) by (nonlinear_arith)
            requires written + 1 <= other, width >= 1;
    }
    assert(after.subrange(other * width, other * width + width)
        =~= before.subrange(other * width, other * width + width));
}

/// Element `column · R + row` of a unit lies inside its `32 · R` elements of `width` bytes.
proof fn lemma_element_in_unit(rows: int, row: int, column: int, width: int)
    requires
        0 <= row < rows,
        0 <= column < 32,
        width >= 1,
    ensures
        0 <= column * rows + row < 32 * rows,
        0 <= (column * rows + row) * width,
        (column * rows + row) * width + width <= 32 * rows * width,
{
    assert(0 <= column * rows + row < 32 * rows) by (nonlinear_arith)
        requires 0 <= row < rows, 0 <= column < 32;
    assert(0 <= (column * rows + row) * width) by (nonlinear_arith)
        requires 0 <= column * rows + row, width >= 1;
    assert((column * rows + row) * width + width <= 32 * rows * width) by (nonlinear_arith)
        requires column * rows + row + 1 <= 32 * rows, width >= 1;
}

/// Writing the two codes of byte `byte_index` decodes two columns and keeps all earlier elements.
proof fn lemma_two_columns_decoded<E: View<V = Seq<u8>>>(
    before: Seq<u8>,
    between: Seq<u8>,
    after: Seq<u8>,
    blocks: Seq<u8>,
    scales: Seq<u8>,
    geometry: Mxfp4Geometry,
    entries: Seq<E>,
    width: int,
    unit: int,
    row: int,
    byte_index: int,
)
    requires
        describes(geometry),
        width >= 1,
        entries.len() == TABLE_ENTRIES,
        forall|index: int| 0 <= index < entries.len() ==>
            (#[trigger] entries[index])@.len() == width,
        0 <= row < geometry.rows,
        0 <= byte_index < 16,
        before.len() == 32 * geometry.rows * width,
        ({
            let expert = unit / (geometry.groups as int);
            let group = unit % (geometry.groups as int);
            let block = (expert * geometry.rows + row) * geometry.groups + group;
            let byte = blocks[block * 16 + byte_index] as int;
            let scale = scales[block] as int;
            &&& is_written(before, between, (2 * byte_index * geometry.rows + row) * width,
                    entries[16 * scale + byte % 16]@)
            &&& is_written(between, after, ((2 * byte_index + 1) * geometry.rows + row) * width,
                    entries[16 * scale + byte / 16]@)
        }),
    ensures
        after.len() == before.len(),
        is_decoded(after, blocks, scales, geometry, entries, width, unit, row, 2 * byte_index),
        is_decoded(after, blocks, scales, geometry, entries, width, unit, row, 2 * byte_index + 1),
        forall|other: int, column: int|
            0 <= other < geometry.rows && 0 <= column < 32
                && (other != row || column < 2 * byte_index)
                && is_decoded(before, blocks, scales, geometry, entries, width, unit, other, column)
                ==> #[trigger] is_decoded(after, blocks, scales, geometry, entries, width, unit, other, column),
{
    let rows = geometry.rows as int;
    let expert = unit / (geometry.groups as int);
    let group = unit % (geometry.groups as int);
    let block = (expert * geometry.rows + row) * geometry.groups + group;
    let byte = blocks[block * 16 + byte_index] as int;
    let scale = scales[block] as int;
    let low = entries[16 * scale + byte % 16]@;
    let high = entries[16 * scale + byte / 16]@;
    let even = 2 * byte_index * rows + row;
    let odd = (2 * byte_index + 1) * rows + row;
    lemma_element_in_unit(rows, row, 2 * byte_index, width);
    lemma_element_in_unit(rows, row, 2 * byte_index + 1, width);
    assert(odd == even + rows) by (nonlinear_arith)
        requires odd == (2 * byte_index + 1) * rows + row, even == 2 * byte_index * rows + row;
    lemma_other_elements_survive(between, after, odd, even, width, high);
    assert forall|other: int, column: int|
        0 <= other < rows && 0 <= column < 32
            && (other != row || column < 2 * byte_index)
            && is_decoded(before, blocks, scales, geometry, entries, width, unit, other, column) implies
            #[trigger] is_decoded(after, blocks, scales, geometry, entries, width, unit, other, column)
    by {
        let element = column * rows + other;
        lemma_element_in_unit(rows, other, column, width);
        if element == even {
            lemma_value_slots_injective(rows, (column, other), (2 * byte_index, row));
        }
        if element == odd {
            lemma_value_slots_injective(rows, (column, other), (2 * byte_index + 1, row));
        }
        lemma_other_elements_survive(before, between, even, element, width, low);
        lemma_other_elements_survive(between, after, odd, element, width, high);
    }
}

} // verus!

/// Writes the bytes of one decoded value at byte `offset`.
///
/// Verified: `output[offset..offset + W]` then holds `value` and every other
/// byte is unchanged.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        offset + W <= old(output).len(),
    ensures
        is_written(old(output)@, final(output)@, offset as int, value@),
))]
fn write_value<const W: usize>(output: &mut [u8], offset: usize, value: [u8; W]) {
    output[offset..offset + W].copy_from_slice(&value);
}

/// Decodes unit `unit = e · G + g`: block `g` of every row of expert `e`.
///
/// `output` is the unit's `[32, R]` slice of the transposed tensor: decoded
/// column `32 g + j` of row `r` lands at element `j · R + r`, i.e. at
/// `transposed_offset` minus the unit's first element, which
/// [`unit_coordinates`] proves is `u · 32 R`, the start of the unit's output
/// chunk. [`unit_value_bytes`] places the two values of byte `b` of row `r`
/// at elements `2 b · R + r` and `(2 b + 1) · R + r`, proved in bounds and
/// disjoint for `r < R`, which the row loop guarantees.
///
/// Verified: afterwards the unit's `32 · R` elements hold, for every row and
/// column, the table entry of the row's scale and the column's packed code.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        describes(geometry),
        W >= 1,
        unit < geometry.experts * geometry.groups,
        blocks.len() == geometry.experts * geometry.rows * geometry.groups * 16,
        scales.len() == geometry.experts * geometry.rows * geometry.groups,
        table.entries.len() == TABLE_ENTRIES,
        old(output).len() == 32 * geometry.rows * W,
    ensures
        final(output).len() == old(output).len(),
        forall|row: int, column: int| 0 <= row < geometry.rows && 0 <= column < 32 ==>
            #[trigger] is_decoded(final(output)@, blocks@, scales@, geometry, table.entries@, W as int, unit as int, row, column),
))]
fn decode_unit<const W: usize>(
    blocks: &[u8],
    scales: &[u8],
    geometry: Mxfp4Geometry,
    table: &Mxfp4Table<W>,
    unit: usize,
    output: &mut [u8],
) {
    let (expert, group) = unit_coordinates(geometry, unit);
    let rows = geometry.rows;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(1 <= rows * W && 32 * (rows * W) == 32 * rows * W) by (nonlinear_arith)
            requires rows >= 1, W >= 1;
        assert(geometry.experts * geometry.rows * geometry.columns
            == 32 * (geometry.experts * geometry.rows * geometry.groups)) by (nonlinear_arith)
            requires geometry.columns == 32 * geometry.groups;
    }
    let mut row: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            describes(geometry),
            W >= 1,
            rows == geometry.rows,
            row <= rows,
            expert < geometry.experts && group < geometry.groups,
            expert == unit / geometry.groups && group == unit % geometry.groups,
            blocks.len() == geometry.experts * geometry.rows * geometry.groups * 16,
            scales.len() == geometry.experts * geometry.rows * geometry.groups,
            table.entries.len() == TABLE_ENTRIES,
            output.len() == 32 * rows * W,
            output.len() == old(output).len(),
            forall|done: int, column: int| 0 <= done < row && 0 <= column < 32 ==>
                #[trigger] is_decoded(output@, blocks@, scales@, geometry, table.entries@, W as int, unit as int, done, column),
        decreases rows - row,
    ))]
    while row < rows {
        let index = scale_offset(geometry, expert, row, group);
        let scale = scales[index];
        let start = block_offset(geometry, expert, row, group);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(geometry.experts * geometry.rows * geometry.columns
                == 32 * (geometry.experts * geometry.rows * geometry.groups)) by (nonlinear_arith)
                requires geometry.columns == 32 * geometry.groups;
        }
        let block = &blocks[start..start + BLOCK_BYTES];
        let mut byte_index: usize = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                describes(geometry),
                W >= 1,
                rows == geometry.rows,
                row < rows,
                expert < geometry.experts && group < geometry.groups,
                expert == unit / geometry.groups && group == unit % geometry.groups,
                table.entries.len() == TABLE_ENTRIES,
                output.len() == 32 * rows * W,
                output.len() == old(output).len(),
                index == (expert * geometry.rows + row) * geometry.groups + group,
                scale == scales@[index as int],
                start == index * 16,
                start + 16 <= blocks.len(),
                block@ == blocks@.subrange(start as int, start + 16),
                byte_index <= BLOCK_BYTES,
                forall|done: int, column: int| 0 <= done < row && 0 <= column < 32 ==>
                    #[trigger] is_decoded(output@, blocks@, scales@, geometry, table.entries@, W as int, unit as int, done, column),
                forall|column: int| 0 <= column < 2 * byte_index ==>
                    #[trigger] is_decoded(output@, blocks@, scales@, geometry, table.entries@, W as int, unit as int, row as int, column),
            decreases BLOCK_BYTES - byte_index,
        ))]
        while byte_index < BLOCK_BYTES {
            let (low, high) = fp4_codes(block[byte_index]);
            // Verified in-bounds, non-overlapping slots of columns `2 b` and `2 b + 1`.
            let (even, odd) = unit_value_bytes(rows, row, byte_index, W);
            #[cfg(verus_keep_ghost)]
            proof_decl! {
                let ghost before = output@;
            }
            write_value(output, even, table.get(scale, low));
            #[cfg(verus_keep_ghost)]
            proof_decl! {
                let ghost between = output@;
            }
            write_value(output, odd, table.get(scale, high));
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_two_columns_decoded(
                    before, between, output@, blocks@, scales@, geometry, table.entries@,
                    W as int, unit as int, row as int, byte_index as int,
                );
            }
            byte_index += 1;
        }
        row += 1;
    }
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: slice `index` of an output that is cut into slices of `bytes` bytes.
pub(crate) open spec fn unit_slice(output: Seq<u8>, index: int, bytes: int) -> Seq<u8> {
    output.subrange(index * bytes, index * bytes + bytes)
}

/// Specification: `slice` holds the decoded value of every row and column of unit `unit`.
pub(crate) open spec fn holds_unit<E: View<V = Seq<u8>>>(
    slice: Seq<u8>,
    blocks: Seq<u8>,
    scales: Seq<u8>,
    geometry: Mxfp4Geometry,
    entries: Seq<E>,
    width: int,
    unit: int,
) -> bool {
    forall|row: int, column: int| 0 <= row < geometry.rows && 0 <= column < 32 ==>
        #[trigger] is_decoded(slice, blocks, scales, geometry, entries, width, unit, row, column)
}

/// Specification: the first `count` slices of `output` hold the units from `first_unit` on.
pub(crate) open spec fn holds_units<E: View<V = Seq<u8>>>(
    output: Seq<u8>,
    blocks: Seq<u8>,
    scales: Seq<u8>,
    geometry: Mxfp4Geometry,
    entries: Seq<E>,
    width: int,
    first_unit: int,
    count: int,
) -> bool {
    forall|index: int| 0 <= index < count ==> holds_unit(
        #[trigger] unit_slice(output, index, 32 * geometry.rows * width),
        blocks, scales, geometry, entries, width, first_unit + index,
    )
}

} // verus!

/// Decodes the consecutive units whose outputs fill `output`, from unit `first_unit` on.
///
/// `output` is a part of the transposed tensor that starts with the output of
/// `first_unit` and consists of whole units of `unit_bytes` bytes.
///
/// Verified: afterwards the `k`-th `unit_bytes` bytes of `output` hold unit
/// `first_unit + k` as [`decode_unit`] leaves it, for every `k`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        describes(geometry),
        W >= 1,
        unit_bytes == 32 * geometry.rows * W,
        blocks.len() == geometry.experts * geometry.rows * geometry.groups * 16,
        scales.len() == geometry.experts * geometry.rows * geometry.groups,
        table.entries.len() == TABLE_ENTRIES,
        old(output).len() % unit_bytes == 0,
        first_unit + old(output).len() / unit_bytes <= geometry.experts * geometry.groups,
    ensures
        final(output).len() == old(output).len(),
        holds_units(
            final(output)@, blocks@, scales@, geometry, table.entries@, W as int,
            first_unit as int, (old(output).len() / unit_bytes) as int,
        ),
))]
fn decode_units<const W: usize>(
    blocks: &[u8],
    scales: &[u8],
    geometry: Mxfp4Geometry,
    table: &Mxfp4Table<W>,
    first_unit: usize,
    unit_bytes: usize,
    output: &mut [u8],
) {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(unit_bytes >= 1) by (nonlinear_arith)
            requires unit_bytes == 32 * geometry.rows * W, geometry.rows >= 1, W >= 1;
        lemma_unit_sizes(geometry, 1);
    }
    let units = output.len() / unit_bytes;
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            describes(geometry),
            W >= 1,
            unit_bytes == 32 * geometry.rows * W,
            unit_bytes >= 1,
            blocks.len() == geometry.experts * geometry.rows * geometry.groups * 16,
            scales.len() == geometry.experts * geometry.rows * geometry.groups,
            table.entries.len() == TABLE_ENTRIES,
            output.len() == old(output).len(),
            units == old(output).len() / unit_bytes,
            first_unit + units <= geometry.experts * geometry.groups <= usize::MAX,
            index <= units,
            holds_units(
                output@, blocks@, scales@, geometry, table.entries@, W as int,
                first_unit as int, index as int,
            ),
        decreases units - index,
    ))]
    while index < units {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(index * unit_bytes + unit_bytes <= output.len()) by (nonlinear_arith)
                requires index + 1 <= units, units == output.len() / unit_bytes, unit_bytes >= 1;
        }
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = output@;
        }
        let start = index * unit_bytes;
        let slice = &mut output[start..start + unit_bytes];
        decode_unit(blocks, scales, geometry, table, first_unit + index, slice);
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost decoded = slice@;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            let bytes = 32 * geometry.rows * W;
            assert forall|done: int| 0 <= done < index + 1 implies holds_unit(
                #[trigger] unit_slice(output@, done, bytes),
                blocks@, scales@, geometry, table.entries@, W as int, first_unit + done,
            ) by {
                if done == index {
                    assert(unit_slice(output@, done, bytes) =~= decoded);
                } else {
                    assert(0 <= done * bytes && done * bytes + bytes <= index * bytes)
                        by (nonlinear_arith)
                        requires 0 <= done, done + 1 <= index, bytes >= 1;
                    assert(unit_slice(output@, done, bytes) =~= unit_slice(before, done, bytes));
                }
            }
        }
        index += 1;
    }
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: chunk `index` of an output that is cut into chunks of `bytes` bytes.
///
/// As `chunks_mut` cuts it, the last chunk ends with the output.
pub(crate) open spec fn chunk_of(output: Seq<u8>, index: int, bytes: int) -> Seq<u8> {
    let start = index * bytes;
    let end = start + bytes;
    output.subrange(start, if end <= output.len() { end } else { output.len() as int })
}

/// Every chunk of an output holds whole units, as [`decode_units`] requires.
///
/// The output has `units` units of `bytes` bytes and is cut into chunks of
/// `per_chunk` units. Chunk `c` starts with unit `c * per_chunk`; it holds
/// `per_chunk` units, or the remaining ones when they are fewer.
pub(crate) proof fn lemma_chunk_has_whole_units(
    output: Seq<u8>,
    units: int,
    bytes: int,
    per_chunk: int,
    chunk: int,
)
    requires
        bytes >= 1,
        per_chunk >= 1,
        output.len() == units * bytes,
        0 <= chunk,
        chunk * per_chunk < units,
    ensures
        ({
            let part = chunk_of(output, chunk, per_chunk * bytes);
            let count = part.len() as int / bytes;
            &&& part.len() as int % bytes == 0
            &&& count == if units - chunk * per_chunk < per_chunk {
                units - chunk * per_chunk
            } else {
                per_chunk
            }
        }),
{
    let first = chunk * per_chunk;
    let count = if units - first < per_chunk { units - first } else { per_chunk };
    assert(chunk * (per_chunk * bytes) == first * bytes) by (nonlinear_arith)
        requires first == chunk * per_chunk;
    assert(0 <= first) by (nonlinear_arith)
        requires first == chunk * per_chunk, 0 <= chunk, per_chunk >= 1;
    assert(0 <= first * bytes) by (nonlinear_arith) requires 0 <= first, bytes >= 1;
    assert(first * bytes + per_chunk * bytes == (first + per_chunk) * bytes) by (nonlinear_arith);
    assert(first * bytes + count * bytes == (first + count) * bytes) by (nonlinear_arith);
    if units - first < per_chunk {
        assert((first + per_chunk) * bytes > units * bytes) by (nonlinear_arith)
            requires first + per_chunk > units, bytes >= 1;
    } else {
        assert((first + per_chunk) * bytes <= units * bytes) by (nonlinear_arith)
            requires first + per_chunk <= units, bytes >= 1;
    }
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(count * bytes, bytes, count, 0);
}

/// Once every chunk is decoded from its own first unit, the output holds every unit.
///
/// Unit `unit` lies in chunk `unit / per_chunk`, which starts with unit
/// `(unit / per_chunk) * per_chunk`. Together with
/// `lemma_decoded_units_form_the_tensor`, the output is the transposed tensor.
pub(crate) proof fn lemma_decoded_chunks_hold_every_unit<E: View<V = Seq<u8>>>(
    output: Seq<u8>,
    blocks: Seq<u8>,
    scales: Seq<u8>,
    geometry: Mxfp4Geometry,
    entries: Seq<E>,
    width: int,
    per_chunk: int,
    unit: int,
)
    requires
        describes(geometry),
        width >= 1,
        per_chunk >= 1,
        output.len() == geometry.experts * geometry.groups * (32 * geometry.rows * width),
        0 <= unit < geometry.experts * geometry.groups,
        ({
            let bytes = 32 * geometry.rows * width;
            let chunk = unit / per_chunk;
            let part = chunk_of(output, chunk, per_chunk * bytes);
            holds_units(part, blocks, scales, geometry, entries, width, chunk * per_chunk,
                part.len() as int / bytes)
        }),
    ensures
        holds_unit(unit_slice(output, unit, 32 * geometry.rows * width), blocks, scales, geometry,
            entries, width, unit),
{
    let units = geometry.experts * geometry.groups;
    let bytes = 32 * geometry.rows * width;
    let chunk = unit / per_chunk;
    let index = unit % per_chunk;
    let part = chunk_of(output, chunk, per_chunk * bytes);
    assert(bytes >= 1) by (nonlinear_arith)
        requires bytes == 32 * geometry.rows * width, geometry.rows >= 1, width >= 1;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(unit, per_chunk);
    assert(unit == chunk * per_chunk + index) by (nonlinear_arith)
        requires unit == per_chunk * chunk + index;
    assert(0 <= chunk) by (nonlinear_arith)
        requires unit == per_chunk * chunk + index, unit >= 0, index < per_chunk, per_chunk >= 1;
    lemma_chunk_has_whole_units(output, units, bytes, per_chunk, chunk);
    assert(chunk * (per_chunk * bytes) + index * bytes == unit * bytes) by (nonlinear_arith)
        requires unit == chunk * per_chunk + index;
    assert(0 <= index * bytes && index * bytes + bytes <= part.len()) by (nonlinear_arith)
        requires
            0 <= index,
            index + 1 <= part.len() as int / bytes,
            bytes >= 1,
            part.len() as int % bytes == 0,
    ;
    assert(0 <= chunk * (per_chunk * bytes)) by (nonlinear_arith)
        requires 0 <= chunk, per_chunk >= 1, bytes >= 1;
    assert(unit * bytes + bytes <= output.len()) by (nonlinear_arith)
        requires unit + 1 <= units, output.len() == units * bytes, bytes >= 1;
    assert(unit_slice(part, index, bytes) =~= unit_slice(output, unit, bytes));
}

} // verus!

#[cfg(test)]
#[path = "mxfp4_tests.rs"]
mod tests;
