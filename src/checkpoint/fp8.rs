//! Exact decoding of FP8 (E4M3) weight matrices with one scale per block.
//!
//! # Format
//!
//! DeepSeek-V3, V3.1, and R1, Kimi K2, MiniMax-M2, and the `-FP8` editions of Qwen store a
//! weight matrix of `R` rows and `C` columns as two tensors:
//!
//! * the *codes* `X`, `F8_E4M3 [R, C]`: one byte `s eeee mmm` per weight. It stands for
//!   `(-1)^s · 2^-6 · m/8` when `e = 0` and for `(-1)^s · 2^(e - 7) · (1 + m/8)` otherwise.
//!   The largest magnitude is 448. `0x7F` and `0xFF` are NaN, and there is no infinity;
//! * the *scales* `S`, one positive factor for every block of `a × b` weights, in a grid
//!   `[⌈R/a⌉, ⌈C/b⌉]`. The blocks at the lower and right edges may be cut off. A
//!   checkpoint can also use one scale for a whole matrix.
//!
//! The weight is the product `W[r, c] = value(X[r, c]) · S[r div a, c div b]`. The scales
//! are called `weight_scale_inv` in these files because they are the reciprocals of the
//! factors that the quantizer applied; decoding multiplies by them.
//!
//! # Reference semantics
//!
//! Every weight is the exact product rounded **once** to F32, and that value is rounded
//! **once** to the target dtype, both to nearest with ties to even. That is bit for bit
//!
//! * what DeepSeek's converter `inference/fp8_cast_bf16.py` writes: its kernel loads the
//!   codes as F32, multiplies them by the F32 scales, and stores the products as BF16. For
//!   NVIDIA GPUs of compute capability 8.9 and 9.0, Triton 3.1.0 compiles this to an exact
//!   conversion of the codes, one `mul.f32`, and one `cvt.rn.bf16.f32`. The last two round
//!   to nearest even, and none of them flushes subnormal numbers to zero;
//! * what Transformers 5.2.0 computes (`Fp8Dequantize` in
//!   `integrations/finegrained_fp8.py`). It multiplies in the dtype of the scales, which is
//!   the same F32 product when they are F32. Some files (`Qwen3.5-35B-A3B-FP8`) store BF16
//!   scales, for which Transformers multiplies in BF16. The F32 product of a BF16 scale is
//!   exact, so its BF16 rounding is again the same value; only an F32 target keeps more
//!   digits here.
//!
//! No product leaves F32, because larger scales are refused. A product beyond the largest
//! finite value of F16 or BF16 becomes infinite, as any cast to these dtypes makes it.
//!
//! Decoding is only that. The official kernels of these models also round the *activations*
//! to eight bits. This crate does not, so its logits are those of the BF16 copy that
//! DeepSeek's converter writes and not those of an 8-bit kernel.
//!
//! # Verification
//!
//! This module has no Burn dependency and does no I/O. Verus checks it in place through
//! `verus/checkpoint.rs`:
//!
//! * [`fp8_geometry`] accepts exactly the matching shapes and names the first broken rule
//!   otherwise. Blocks that are larger than the matrix act like the matrix itself
//!   (`lemma_larger_blocks_change_nothing`), and every weight has a scale inside the grid
//!   (`lemma_scale_index_in_grid`);
//! * [`product_bits`] returns the F32 pattern nearest to the exact product, ties to even,
//!   for all codes and all finite scales, subnormal ones included;
//! * [`scale_fault`] accepts exactly the scales with which every code has a finite product
//!   (`lemma_usable_scales_keep_every_product_finite`,
//!   `lemma_larger_scales_overflow`), and [`e8m0_scale`] is the power of two of its code;
//! * [`decode_rows`], the loop of one thread, stores for every weight an answer of the
//!   dtype encoder to the product of the weight's own code and its own block's scale, or
//!   returns the first NaN code of its rows;
//! * [`decode_partition`] cuts the rows into chunks for any number of threads, and chunks
//!   decoded that way form the whole matrix (`lemma_decoded_chunks_form_the_matrix`).
//!
//! What the dtype encoders answer and the scoped threads that receive the chunks are
//! ordinary Rust. The tests compare them with PyTorch's `float8_e4m3fn` values, with the
//! host's `f32` products, and with a naive decoder.

use std::sync::{Mutex, PoisonError};

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::checkpoint::runtime::rounding::round_shifted;
#[cfg(verus_keep_ghost)]
use crate::checkpoint::runtime::rounding::{
    binade, binary32, infinity_pattern, lemma_binary32_constants, lemma_binary32_magnitude,
    lemma_huge_magnitude_rounds_to_infinity, lemma_nearest_pattern_is_unique,
    lemma_overflow_threshold, lemma_patterns_increase, lemma_quotient_gives_nearest_pattern,
    lemma_rounded_pattern_is_in_range, lemma_tiny_magnitude_rounds_to_zero, nearest_even_pattern,
    pattern_units, power_of_two, subnormal_unit,
};
use crate::division::ceil_div_usize;
#[cfg(verus_keep_ghost)]
use crate::division::ceiling;

/// Number of FP8 codes, the entries of a decode table.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const CODES: usize = 256;

/// The sign bit of an F32 pattern.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const SIGN_BIT: u32 = 0x8000_0000;

/// The F32 pattern of infinity.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const INFINITY: u32 = 0x7F80_0000;

/// The F32 pattern of the quiet NaN, which stands for the two NaN codes.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const QUIET_NAN: u32 = 0x7FC0_0000;

/// One step of the F32 exponent field, `2^23`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const BINADE: u32 = 0x0080_0000;

/// The F32 pattern of the largest scale whose product with 448 is finite, about `7.6e35`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const LARGEST_SCALE: u32 = 0x7B12_4924;

/// Fewest weights worth a second worker thread.
///
/// One thread decodes this many in less than a millisecond; starting threads for fewer
/// costs more than it saves.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const PARALLEL_MIN_VALUES: usize = 1 << 20;

// Shapes: which matrices, grids, and block sizes belong together.

/// Extents of one validated FP8 matrix and its grid of scales.
///
/// [`fp8_geometry`] is the only constructor. It limits the block to the matrix, which
/// changes neither the grid nor the scale of any weight.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fp8Geometry {
    /// Rows `R` of the matrix.
    pub(crate) rows: usize,
    /// Columns `C` of the matrix.
    pub(crate) columns: usize,
    /// Rows of a full block, at most `R`.
    pub(crate) block_rows: usize,
    /// Columns of a full block, at most `C`.
    pub(crate) block_columns: usize,
    /// Rows of the grid of scales, `⌈R / block_rows⌉`.
    pub(crate) grid_rows: usize,
    /// Columns of the grid of scales, `⌈C / block_columns⌉`.
    pub(crate) grid_columns: usize,
}

/// Why a matrix, its scales, and a block size do not belong together.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fp8ShapeError {
    /// The codes are not a matrix.
    Rank,
    /// The matrix has no rows or no columns.
    Empty,
    /// The block size has a zero.
    Block,
    /// The matrix has more weights than this host can address.
    Overflow,
    /// The scales are not the grid of the blocks.
    Grid,
}

impl core::fmt::Display for Fp8ShapeError {
    /// Completes a sentence about the matrix with the broken rule.
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(match self {
            Self::Rank => "FP8 codes must form a matrix",
            Self::Empty => "the matrix has an empty axis",
            Self::Block => "a block needs at least one row and one column",
            Self::Overflow => "the matrix has more weights than this host can address",
            Self::Grid => "the scales must have one entry for every block",
        })
    }
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the matrix has at least one row and one column.
pub(crate) open spec fn axes_nonzero(matrix: Seq<u64>) -> bool {
    matrix[0] > 0 && matrix[1] > 0
}

/// Specification: a stated block has at least one row and one column.
pub(crate) open spec fn block_nonzero(block: Option<[u64; 2]>) -> bool {
    block matches Some(size) ==> size@[0] > 0 && size@[1] > 0
}

/// Specification: the number of weights fits `usize` and `u64`.
pub(crate) open spec fn weights_fit(matrix: Seq<u64>) -> bool {
    &&& matrix[0] * matrix[1] <= usize::MAX
    &&& matrix[0] * matrix[1] <= u64::MAX
}

/// Specification: the shape of the scales is the grid of the blocks.
///
/// With a block size `[a, b]` it is exactly `[⌈R/a⌉, ⌈C/b⌉]`. Without one, a single scale
/// covers the matrix, and files store it as a scalar, as `[1]`, or as `[1, 1]`.
pub(crate) open spec fn grid_matches(
    matrix: Seq<u64>,
    scales: Seq<u64>,
    block: Option<[u64; 2]>,
) -> bool {
    match block {
        Some(size) => {
            &&& scales.len() == 2
            &&& scales[0] == ceiling(matrix[0] as int, size@[0] as int)
            &&& scales[1] == ceiling(matrix[1] as int, size@[1] as int)
        },
        None => scales.len() <= 2 && forall|axis: int| 0 <= axis < scales.len()
            ==> #[trigger] scales[axis] == 1,
    }
}

/// Specification: the shapes and block sizes [`fp8_geometry`] accepts, and no others.
pub(crate) open spec fn accepts(
    matrix: Seq<u64>,
    scales: Seq<u64>,
    block: Option<[u64; 2]>,
) -> bool {
    &&& matrix.len() == 2
    &&& axes_nonzero(matrix)
    &&& block_nonzero(block)
    &&& weights_fit(matrix)
    &&& grid_matches(matrix, scales, block)
}

/// Specification: the invariant of a validated geometry.
pub(crate) open spec fn describes(g: Fp8Geometry) -> bool {
    &&& 1 <= g.block_rows <= g.rows
    &&& 1 <= g.block_columns <= g.columns
    &&& g.grid_rows == ceiling(g.rows as int, g.block_rows as int)
    &&& g.grid_columns == ceiling(g.columns as int, g.block_columns as int)
    &&& g.rows * g.columns <= usize::MAX
    &&& g.rows * g.columns <= u64::MAX
}

/// Specification: the row of a stated block that `index` lies in; a whole matrix is block zero.
pub(crate) open spec fn block_of(index: int, block: Option<[u64; 2]>, axis: int) -> int {
    match block {
        Some(size) => index / (size@[axis] as int),
        None => 0,
    }
}

/// Specification: the position of a weight's scale in the row-major grid.
pub(crate) open spec fn scale_index(g: Fp8Geometry, row: int, column: int) -> int {
    (row / (g.block_rows as int)) * g.grid_columns + column / (g.block_columns as int)
}

/// Limiting a block to its axis keeps the grid and every index's block.
pub(crate) proof fn lemma_larger_blocks_change_nothing(extent: int, block: int, limited: int)
    requires
        extent >= 1,
        block >= 1,
        limited == if block < extent { block } else { extent },
    ensures
        ceiling(extent, limited) == ceiling(extent, block),
        forall|index: int| 0 <= index < extent ==>
            #[trigger] (index / limited) == index / block,
{
    if block >= extent {
        assert(extent % extent == 0 && extent / extent == 1) by (nonlinear_arith)
            requires extent >= 1;
        if block > extent {
            vstd::arithmetic::div_mod::lemma_small_mod(extent as nat, block as nat);
            vstd::arithmetic::div_mod::lemma_basic_div(extent, block);
        }
        assert forall|index: int| 0 <= index < extent implies
            #[trigger] (index / extent) == index / block by {
            vstd::arithmetic::div_mod::lemma_basic_div(index, extent);
            vstd::arithmetic::div_mod::lemma_basic_div(index, block);
        }
    }
}

/// An index inside an axis lies in a block of that axis.
proof fn lemma_block_in_grid(extent: int, block: int, index: int)
    requires
        block >= 1,
        0 <= index < extent,
    ensures
        0 <= index / block < ceiling(extent, block),
        (index / block) * block <= index < (index / block) * block + block,
{
    crate::division::lemma_ceiling_bounds(extent, block);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(index, block);
    let quotient = index / block;
    assert(index == quotient * block + index % block) by (nonlinear_arith)
        requires index == block * quotient + index % block;
    assert(0 <= quotient) by (nonlinear_arith)
        requires index == block * quotient + index % block, 0 <= index, index % block < block, block >= 1;
    assert(quotient < ceiling(extent, block)) by (nonlinear_arith)
        requires
            quotient * block <= index,
            index < extent,
            extent <= ceiling(extent, block) * block,
            block >= 1;
}

/// Every weight has a scale inside the grid.
pub(crate) proof fn lemma_scale_index_in_grid(g: Fp8Geometry, row: int, column: int)
    requires
        describes(g),
        0 <= row < g.rows,
        0 <= column < g.columns,
    ensures
        0 <= scale_index(g, row, column) < g.grid_rows * g.grid_columns,
{
    lemma_block_in_grid(g.rows as int, g.block_rows as int, row);
    lemma_block_in_grid(g.columns as int, g.block_columns as int, column);
    let above = row / (g.block_rows as int);
    let left = column / (g.block_columns as int);
    assert(0 <= above * g.grid_columns + left < g.grid_rows * g.grid_columns) by (nonlinear_arith)
        requires
            0 <= above,
            above + 1 <= g.grid_rows,
            0 <= left < g.grid_columns;
}

/// The grid never has more scales than the matrix has weights.
proof fn lemma_grid_fits(g: Fp8Geometry)
    requires
        describes(g),
    ensures
        1 <= g.grid_rows <= g.rows,
        1 <= g.grid_columns <= g.columns,
        1 <= g.grid_rows * g.grid_columns <= g.rows * g.columns,
{
    crate::division::lemma_ceiling_bounds(g.rows as int, g.block_rows as int);
    crate::division::lemma_ceiling_bounds(g.columns as int, g.block_columns as int);
    assert(1 <= g.grid_rows * g.grid_columns <= g.rows * g.columns) by (nonlinear_arith)
        requires 1 <= g.grid_rows <= g.rows, 1 <= g.grid_columns <= g.columns;
}

} // verus!

/// Validates an FP8 matrix, its grid of scales, and the block size, and returns the extents.
///
/// `block` is the block size `[a, b]`, or `None` when one scale covers the whole matrix.
///
/// Verified: the result is `Ok` exactly when the codes form a matrix with at least one
/// weight, the block has at least one row and column, the number of weights fits this
/// host, and the scales have exactly one entry per block. Otherwise the error is the first
/// broken rule in that order. In the returned geometry the block is limited to the matrix,
/// and each row and column keeps the block that the stated size gives it.
///
/// # Errors
///
/// Returns the first [`Fp8ShapeError`] of the rules above.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(geometry =>
    ensures
        geometry is Ok <==> accepts(matrix@, scales@, block),
        geometry matches Err(Fp8ShapeError::Rank) <==> matrix@.len() != 2,
        geometry matches Err(Fp8ShapeError::Empty) <==>
            matrix@.len() == 2 && !axes_nonzero(matrix@),
        geometry matches Err(Fp8ShapeError::Block) <==>
            matrix@.len() == 2 && axes_nonzero(matrix@) && !block_nonzero(block),
        geometry matches Err(Fp8ShapeError::Overflow) <==>
            matrix@.len() == 2 && axes_nonzero(matrix@) && block_nonzero(block)
                && !weights_fit(matrix@),
        geometry matches Err(Fp8ShapeError::Grid) <==>
            matrix@.len() == 2 && axes_nonzero(matrix@) && block_nonzero(block)
                && weights_fit(matrix@) && !grid_matches(matrix@, scales@, block),
        geometry matches Ok(g) ==> {
            &&& describes(g)
            &&& g.rows == matrix@[0] && g.columns == matrix@[1]
            &&& forall|row: int| 0 <= row < g.rows ==>
                #[trigger] (row / (g.block_rows as int)) == block_of(row, block, 0)
            &&& forall|column: int| 0 <= column < g.columns ==>
                #[trigger] (column / (g.block_columns as int)) == block_of(column, block, 1)
        },
))]
pub(crate) fn fp8_geometry(
    matrix: &[u64],
    scales: &[u64],
    block: Option<[u64; 2]>,
) -> Result<Fp8Geometry, Fp8ShapeError> {
    if matrix.len() != 2 {
        return Err(Fp8ShapeError::Rank);
    }
    let rows = matrix[0];
    let columns = matrix[1];
    if rows == 0 || columns == 0 {
        return Err(Fp8ShapeError::Empty);
    }
    let whole = block.is_none();
    let size = match block {
        Some(size) => size,
        None => [rows, columns],
    };
    if size[0] == 0 || size[1] == 0 {
        return Err(Fp8ShapeError::Block);
    }
    let Some(weights) = rows.checked_mul(columns) else {
        return Err(Fp8ShapeError::Overflow);
    };
    if weights > usize::MAX as u64 {
        return Err(Fp8ShapeError::Overflow);
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(rows <= weights && columns <= weights) by (nonlinear_arith)
            requires weights == rows * columns, rows >= 1, columns >= 1;
        crate::division::lemma_ceiling_bounds(rows as int, size@[0] as int);
        crate::division::lemma_ceiling_bounds(columns as int, size@[1] as int);
    }
    let block_rows = if size[0] < rows { size[0] } else { rows } as usize;
    let block_columns = if size[1] < columns { size[1] } else { columns } as usize;
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_larger_blocks_change_nothing(rows as int, size@[0] as int, block_rows as int);
        lemma_larger_blocks_change_nothing(
            columns as int, size@[1] as int, block_columns as int);
    }
    let geometry = Fp8Geometry {
        rows: rows as usize,
        columns: columns as usize,
        block_rows,
        block_columns,
        grid_rows: ceil_div_usize(rows as usize, block_rows),
        grid_columns: ceil_div_usize(columns as usize, block_columns),
    };
    let matches = if whole {
        is_single_scale(scales)
    } else {
        scales.len() == 2
            && scales[0] == geometry.grid_rows as u64
            && scales[1] == geometry.grid_columns as u64
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        if whole {
            // A block of the matrix's size has quotient zero everywhere.
            assert forall|row: int| 0 <= row < geometry.rows implies
                #[trigger] (row / (geometry.block_rows as int)) == 0 by {
                vstd::arithmetic::div_mod::lemma_basic_div(row, geometry.block_rows as int);
            }
            assert forall|column: int| 0 <= column < geometry.columns implies
                #[trigger] (column / (geometry.block_columns as int)) == 0 by {
                vstd::arithmetic::div_mod::lemma_basic_div(column, geometry.block_columns as int);
            }
        }
    }
    if matches {
        Ok(geometry)
    } else {
        Err(Fp8ShapeError::Grid)
    }
}

/// Returns whether a shape holds the single scale of a whole matrix: `[]`, `[1]`, or `[1, 1]`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(single =>
    ensures
        single == (scales@.len() <= 2 && forall|axis: int| 0 <= axis < scales@.len()
            ==> #[trigger] scales@[axis] == 1),
))]
fn is_single_scale(scales: &[u64]) -> bool {
    if scales.len() > 2 {
        return false;
    }
    if !scales.is_empty() && scales[0] != 1 {
        return false;
    }
    scales.len() < 2 || scales[1] == 1
}

impl Fp8Geometry {
    /// Returns the number of weights, `R · C`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(values =>
        requires
            describes(self),
        ensures
            values == self.rows * self.columns,
    ))]
    #[must_use]
    pub(crate) fn values(self) -> usize {
        self.rows * self.columns
    }

    /// Returns the number of scales, one for every block.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(count =>
        requires
            describes(self),
        ensures
            count == self.grid_rows * self.grid_columns,
            1 <= count <= self.rows * self.columns,
    ))]
    #[must_use]
    pub(crate) fn scale_count(self) -> usize {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_grid_fits(self);
        }
        self.grid_rows * self.grid_columns
    }
}

// Values: the exact product of a code and a scale, rounded once to F32.

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the code is a number and not one of the two NaN codes.
pub(crate) open spec fn number(code: u8) -> bool {
    code % 128 != 127
}

/// Specification: the magnitude of a code in units of `2^-9`, the smallest FP8 subnormal.
///
/// With exponent field `e` and fraction `m`, field zero holds `2^-6 * m/8 = m * 2^-9`, and
/// every other field `2^(e - 7) * (1 + m/8) = (8 + m) * 2^(e - 1) * 2^-9`.
pub(crate) open spec fn code_units(code: u8) -> nat {
    let field = code as nat % 128 / 8;
    let fraction = code as nat % 8;
    if field == 0 { fraction } else { (8 + fraction) * power_of_two((field - 1) as nat) }
}

/// Specification: the magnitude of an F32 pattern in units of `2^-149`, the smallest subnormal.
pub(crate) open spec fn scale_units(scale: u32) -> nat {
    let field = scale as nat / 0x80_0000;
    let fraction = scale as nat % 0x80_0000;
    if field == 0 { fraction } else { (0x80_0000 + fraction) * power_of_two((field - 1) as nat) }
}

/// Specification: the exact product of a code and a scale in units of `2^-1074`.
///
/// The factors count units of `2^-9` and `2^-149`, whose product `2^-158` is `2^916` of the
/// units in which the rounding rules (`runtime/rounding.rs`) measure every format.
pub(crate) open spec fn product_units(code: u8, scale: u32) -> nat {
    code_units(code) * scale_units(scale) * power_of_two(916)
}

/// Specification: the F32 magnitude nearest to the exact product, an exact tie to the even one.
///
/// `lemma_nearest_pattern_is_unique` proves that at most one pattern qualifies, and
/// [`product_bits`] finds one.
pub(crate) open spec fn product_pattern(code: u8, scale: u32) -> nat {
    choose|pattern: nat| #[trigger]
        nearest_even_pattern(product_units(code, scale), pattern, binary32())
}

/// Specification: the F32 pattern of a decoded weight.
///
/// The sign is that of the code, because no scale is negative. The two NaN codes give the
/// quiet NaN; [`decode_rows`] never stores it.
pub(crate) open spec fn decoded_bits(code: u8, scale: u32) -> u32 {
    let magnitude = if number(code) { product_pattern(code, scale) } else { QUIET_NAN as nat };
    (if code >= 128 { SIGN_BIT + magnitude } else { magnitude as int }) as u32
}

/// A scale's magnitude is the one that the rounding rules give its pattern.
pub(crate) proof fn lemma_scale_units(scale: u32)
    requires
        scale <= INFINITY,
    ensures
        pattern_units(scale as nat, binary32()) == scale_units(scale) * power_of_two(925),
{
    lemma_binary32_magnitude(scale as nat);
    let field = scale as nat / 0x80_0000;
    if field == 0 {
        assert(scale < 0x80_0000);
    } else {
        assert(scale >= 0x80_0000);
    }
}

/// The significand and exponent of a product form its exact magnitude.
///
/// `weight * 2^weight_exponent` is the code and `factor * 2^factor_exponent` the scale. The
/// product of the significands is taken `2^24` times, so that it always has more bits than
/// an F32 significand.
proof fn lemma_product_alignment(
    weight: nat,
    weight_exponent: nat,
    factor: nat,
    factor_exponent: nat,
)
    ensures
        weight * power_of_two(weight_exponent) * (factor * power_of_two(factor_exponent))
            * power_of_two(916)
            == weight * factor * 0x100_0000
                * power_of_two(weight_exponent + factor_exponent + 892),
{
    use vstd::arithmetic::power2::lemma_pow2_adds;
    vstd::arithmetic::power2::lemma2_to64();
    let exponent = weight_exponent + factor_exponent;
    lemma_pow2_adds(weight_exponent, factor_exponent);
    lemma_pow2_adds(24, 892);
    lemma_pow2_adds(exponent, 892);
    lemma_pow2_adds(exponent, 916);
    let (a, b) = (power_of_two(weight_exponent), power_of_two(factor_exponent));
    let rest = power_of_two(892);
    assert(weight * a * (factor * b) * (0x100_0000 * rest)
        == weight * factor * 0x100_0000 * (a * b * rest)) by (nonlinear_arith);
}

/// The number of bits of a nonzero product bounds it from both sides.
proof fn lemma_bit_length(value: u64)
    requires
        value > 0,
    ensures
        ({
            let zeros = vstd::std_specs::bits::u64_leading_zeros(value);
            &&& 0 <= zeros < 64
            &&& power_of_two((63 - zeros) as nat) <= value
            &&& zeros > 0 ==> value < power_of_two((64 - zeros) as nat)
        }),
{
    vstd::std_specs::bits::axiom_u64_leading_zeros(value);
    let zeros = vstd::std_specs::bits::u64_leading_zeros(value);
    let top = (63 - zeros) as u64;
    let amount = value as int;
    let unit = power_of_two(top as nat) as int;
    vstd::bits::lemma_u64_shr_is_div(value, top);
    vstd::arithmetic::power2::lemma_pow2_pos(top as nat);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(amount, unit);
    let shifted = value >> top;
    assert(shifted & 1 != 0);
    assert(shifted & 1 != 0 ==> shifted >= 1) by (bit_vector);
    assert(unit <= amount) by (nonlinear_arith)
        requires
            amount == unit * (amount / unit) + amount % unit,
            amount % unit >= 0,
            amount / unit >= 1,
            unit >= 1;
    if zeros > 0 {
        let next = (64 - zeros) as u64;
        let bound = power_of_two(next as nat) as int;
        vstd::bits::lemma_u64_shr_is_div(value, next);
        vstd::arithmetic::power2::lemma_pow2_pos(next as nat);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(amount, bound);
        assert(amount < bound) by (nonlinear_arith)
            requires
                amount == bound * (amount / bound) + amount % bound,
                amount % bound < bound,
                amount / bound == 0;
    }
}

} // verus!

#[cfg(verus_keep_ghost)]
verus! {

/// A shifted product has between 25 and 52 bits.
proof fn lemma_product_length(product: u64)
    requires
        0x100_0000 <= product < 0x10_0000_0000_0000,
    ensures
        12 <= vstd::std_specs::bits::u64_leading_zeros(product) <= 39,
{
    use vstd::arithmetic::power2::{lemma2_to64, lemma2_to64_rest, lemma_pow2_strictly_increases};
    lemma2_to64();
    lemma2_to64_rest();
    lemma_bit_length(product);
    let zeros = vstd::std_specs::bits::u64_leading_zeros(product);
    if zeros < 12 {
        if zeros < 11 {
            lemma_pow2_strictly_increases(52, (63 - zeros) as nat);
        }
    }
    if zeros > 39 {
        if zeros > 40 {
            lemma_pow2_strictly_increases((64 - zeros) as nat, 24);
        }
    }
}

/// A nearest pattern of a product is the one that [`product_pattern`] chooses.
proof fn lemma_product_pattern_is(code: u8, scale: u32, pattern: nat)
    requires
        nearest_even_pattern(product_units(code, scale), pattern, binary32()),
    ensures
        product_pattern(code, scale) == pattern,
{
    lemma_binary32_constants();
    lemma_nearest_pattern_is_unique(
        product_units(code, scale), pattern, product_pattern(code, scale), binary32());
}

/// A magnitude of zero has the pattern zero.
proof fn lemma_zero_rounds_to_zero()
    ensures
        nearest_even_pattern(0, 0, binary32()),
{
    lemma_binary32_constants();
    vstd::arithmetic::power2::lemma_pow2_pos(925);
    lemma_tiny_magnitude_rounds_to_zero(0, binary32());
}

/// A product beyond the last binade rounds to infinity.
///
/// `length` is the number of bits of the product's significand. Its highest bit then counts
/// at least `2^128`, the power of two after the largest finite F32 value.
proof fn lemma_overflowing_product(product: nat, length: nat, exponent: nat)
    requires
        24 <= length,
        power_of_two((length - 1) as nat) <= product,
        length - 24 + exponent >= 287,
    ensures
        nearest_even_pattern(
            product * power_of_two(exponent + 892), INFINITY as nat, binary32()),
{
    use vstd::arithmetic::power2::{lemma_pow2_adds, lemma_pow2_pos};
    vstd::arithmetic::power2::lemma2_to64();
    lemma_binary32_constants();
    lemma_binary32_magnitude(INFINITY as nat);
    assert(INFINITY as nat % 0x80_0000 == 0 && INFINITY as nat / 0x80_0000 - 1 == 254);
    let scale = power_of_two(exponent + 892);
    let highest = (length - 1 + exponent + 892) as nat;
    lemma_pow2_adds((length - 1) as nat, exponent + 892);
    lemma_pow2_adds(254, 925);
    lemma_pow2_adds(23, 1179);
    lemma_pow2_adds(1202, (highest - 1202) as nat);
    lemma_pow2_pos((highest - 1202) as nat);
    lemma_pow2_pos(1202);
    assert(0x80_0000 * power_of_two(254) * power_of_two(925) == power_of_two(1202))
        by (nonlinear_arith)
        requires
            power_of_two(1202) == 0x80_0000 * power_of_two(1179),
            power_of_two(1179) == power_of_two(254) * power_of_two(925);
    assert(product * scale >= power_of_two(highest)) by (nonlinear_arith)
        requires
            product >= power_of_two((length - 1) as nat),
            power_of_two(highest) == power_of_two((length - 1) as nat) * scale;
    assert(power_of_two(highest) >= power_of_two(1202)) by (nonlinear_arith)
        requires
            power_of_two(highest) == power_of_two(1202) * power_of_two((highest - 1202) as nat),
            power_of_two((highest - 1202) as nat) >= 1;
    lemma_huge_magnitude_rounds_to_infinity(product * scale, binary32());
}

/// The rounded significand and its exponent field form the nearest pattern.
///
/// `length` is the number of bits of the product's significand. The shift keeps 24 of them, or
/// fewer when the exponent field would fall below zero, and `rounded` is what
/// [`round_shifted`] returns for it.
proof fn lemma_rounded_product(
    product: nat,
    length: nat,
    exponent: nat,
    base: nat,
    shift: nat,
    rounded: nat,
)
    requires
        25 <= length,
        power_of_two((length - 1) as nat) <= product < power_of_two(length),
        base == if length - 24 + exponent > 33 { length - 24 + exponent - 33 } else { 0 },
        base <= 253,
        shift == base + 33 - exponent,
        rounded == crate::checkpoint::runtime::rounding::nearest_even_quotient(product, shift),
        product <= rounded * power_of_two(shift) + power_of_two((shift - 1) as nat),
        rounded * power_of_two(shift) <= product + power_of_two((shift - 1) as nat),
        (rounded * power_of_two(shift) + power_of_two((shift - 1) as nat) == product
            || rounded * power_of_two(shift) == product + power_of_two((shift - 1) as nat))
            ==> rounded % 2 == 0,
    ensures
        nearest_even_pattern(
            product * power_of_two(exponent + 892), base * 0x80_0000 + rounded, binary32()),
        base * 0x80_0000 + rounded <= INFINITY,
{
    use vstd::arithmetic::power2::{lemma_pow2_adds, lemma_pow2_pos, lemma_pow2_unfold};
    vstd::arithmetic::power2::lemma2_to64();
    lemma_binary32_constants();
    let step = power_of_two(shift);
    lemma_pow2_pos(exponent + 892);
    lemma_pow2_unfold(shift);
    lemma_pow2_adds(base, 925);
    lemma_pow2_adds(shift, exponent + 892);
    assert(base + 925 == shift + (exponent + 892));
    // At most 24 bits are kept, and a carry gives at most `2^24`.
    let spare = (24 + shift - length) as nat;
    lemma_pow2_adds(24, shift);
    lemma_pow2_adds(length, spare);
    lemma_pow2_pos(spare);
    lemma_pow2_pos(length);
    assert(product < 0x100_0000 * step) by (nonlinear_arith)
        requires
            product < power_of_two(length),
            0x100_0000 * step == power_of_two(length) * power_of_two(spare),
            power_of_two(spare) >= 1;
    assert(rounded <= 0x100_0000) by (nonlinear_arith)
        requires
            rounded * step <= product + power_of_two((shift - 1) as nat),
            step == 2 * power_of_two((shift - 1) as nat),
            product < 0x100_0000 * step,
            step >= 1;
    if base > 0 {
        assert(length - 1 == 23 + shift);
        lemma_pow2_adds(23, shift);
    }
    lemma_rounded_pattern_is_in_range(base, rounded, binary32());
    lemma_quotient_gives_nearest_pattern(
        product, shift, power_of_two(exponent + 892), base, rounded, binary32());
}

} // verus!

/// Splits a number code into a significand and an exponent.
///
/// Verified: the magnitude is `significand · 2^exponent` units of `2^-9`, with a significand of
/// at most four bits.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(parts =>
    requires
        number(code),
    ensures
        parts.0 <= 15,
        parts.1 <= 14,
        code_units(code) == parts.0 as nat * power_of_two(parts.1 as nat),
))]
fn code_parts(code: u8) -> (u32, u32) {
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::arithmetic::power2::lemma2_to64();
    }
    let field = code as u32 % 128 / 8;
    let fraction = code as u32 % 8;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(fraction as nat * power_of_two(0) == fraction) by (nonlinear_arith)
            requires power_of_two(0) == 1;
    }
    if field == 0 {
        (fraction, 0)
    } else {
        (8 + fraction, field - 1)
    }
}

/// Splits the F32 pattern of a finite, nonnegative scale into a significand and an exponent.
///
/// Verified: the scale is `significand · 2^exponent` units of `2^-149`, with a significand of
/// at most 24 bits.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(parts =>
    requires
        scale < INFINITY,
    ensures
        parts.0 <= 0xff_ffff,
        parts.1 <= 253,
        scale_units(scale) == parts.0 as nat * power_of_two(parts.1 as nat),
))]
fn scale_parts(scale: u32) -> (u32, u32) {
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::arithmetic::power2::lemma2_to64();
    }
    let field = scale / BINADE;
    let fraction = scale % BINADE;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(fraction as nat * power_of_two(0) == fraction) by (nonlinear_arith)
            requires power_of_two(0) == 1;
    }
    if field == 0 {
        (fraction, 0)
    } else {
        (BINADE + fraction, field - 1)
    }
}

/// Returns the F32 pattern of a decoded weight, the product of a code and a scale.
///
/// `scale` is the F32 pattern of a finite scale without a minus sign. With the code
/// `cm · 2^cx · 2^-9` and the scale `sm · 2^sx · 2^-149`, whose significands have at most 4 and
/// 24 bits, the exact product is `cm · sm · 2^(cx + sx - 9)` units of `2^-149`, the smallest F32
/// subnormal. The significand of the result keeps its 24 highest bits, or fewer when the result
/// is subnormal, and [`round_shifted`] rounds away the others once. A carry out of the
/// significand moves into the exponent field, and from the last binade to infinity.
///
/// Verified: the F32 pattern nearest to the exact product, an exact tie to the even one, with
/// the sign of the code, and infinity from the midpoint above the largest finite value on. The
/// two NaN codes give the quiet NaN.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(bits =>
    requires
        scale < INFINITY,
    ensures
        bits == decoded_bits(code, scale),
        number(code) ==> {
            &&& nearest_even_pattern(
                product_units(code, scale), bits as nat % 0x8000_0000, binary32())
            &&& bits as nat % 0x8000_0000 <= INFINITY
        },
        (bits >= SIGN_BIT) == (code >= 128),
))]
pub(crate) fn product_bits(code: u8, scale: u32) -> u32 {
    let sign = if code >= 128 { SIGN_BIT } else { 0 };
    if code % 128 == 127 {
        return sign + QUIET_NAN;
    }
    let (weight, weight_exponent) = code_parts(code);
    let (factor, factor_exponent) = scale_parts(scale);
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_product_alignment(
            weight as nat, weight_exponent as nat, factor as nat, factor_exponent as nat);
        assert(weight as nat * factor as nat <= 15 * 0xff_ffff) by (nonlinear_arith)
            requires weight <= 15, factor <= 0xff_ffff;
    }
    // The `2^24` keep more bits than an F32 significand has, also for the smallest factors.
    let product = weight as u64 * factor as u64 * 0x100_0000;
    let exponent = weight_exponent + factor_exponent;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(product_units(code, scale)
            == product as nat * power_of_two(exponent as nat + 892));
    }
    if product == 0 {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(product as nat * power_of_two(exponent as nat + 892) == 0) by (nonlinear_arith)
                requires product == 0;
            lemma_zero_rounds_to_zero();
            lemma_product_pattern_is(code, scale, 0);
        }
        return sign;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_bit_length(product);
        lemma_product_length(product);
    }
    // Exponent field of the result minus one, if the highest bit became the hidden one.
    let highest = 40 - product.leading_zeros() + exponent;
    let base = highest.saturating_sub(33);
    if base > 253 {
        #[cfg(verus_keep_ghost)]
        proof! {
            let length = (64 - vstd::std_specs::bits::u64_leading_zeros(product)) as nat;
            lemma_overflowing_product(product as nat, length, exponent as nat);
            lemma_product_pattern_is(code, scale, INFINITY as nat);
        }
        return sign + INFINITY;
    }
    let shift = base + 33 - exponent;
    let rounded = round_shifted(product, shift);
    #[cfg(verus_keep_ghost)]
    proof! {
        let length = (64 - vstd::std_specs::bits::u64_leading_zeros(product)) as nat;
        lemma_rounded_product(
            product as nat, length, exponent as nat, base as nat, shift as nat, rounded as nat);
        lemma_product_pattern_is(code, scale, (base * BINADE + rounded) as nat);
    }
    sign + base * BINADE + rounded as u32
}

// Checks: the codes and scales that a decoder may use.

/// Why a stored scale cannot be used.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScaleFault {
    /// The scale is NaN.
    NotANumber,
    /// The scale has a minus sign.
    Negative,
    /// The scale is infinite.
    Infinite,
    /// The product of the scale and the largest code is not finite in F32.
    TooLarge,
}

impl core::fmt::Display for ScaleFault {
    /// Completes "the scale ..." with the broken rule.
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str(match self {
            Self::NotANumber => "is NaN",
            Self::Negative => "has a minus sign",
            Self::Infinite => "is infinite",
            Self::TooLarge => "is too large: its product with the largest code, 448, exceeds F32",
        })
    }
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: a scale with which every number code has a finite product.
///
/// `lemma_usable_scales_keep_every_product_finite` and `lemma_larger_scales_overflow` prove
/// that the limit is exactly this.
pub(crate) open spec fn usable(scale: u32) -> bool {
    scale <= LARGEST_SCALE
}

/// Specification: the F32 pattern is a NaN, with either sign.
pub(crate) open spec fn is_nan(bits: u32) -> bool {
    bits % 0x8000_0000 > INFINITY
}

/// Twice a product with the code of 448, and the midpoint above the largest finite F32 value.
///
/// Both are multiples of `2^1176`, so that comparing them compares small integers.
/// `significand` is that of a scale in the binade of [`LARGEST_SCALE`].
proof fn lemma_largest_products(significand: nat)
    ensures
        2 * (0x3_8000 * (significand * power_of_two(245)) * power_of_two(916))
            == 14 * significand * power_of_two(1176),
        pattern_units((INFINITY - 1) as nat, binary32()) + pattern_units(INFINITY as nat, binary32())
            == 0x7ff_fffc * power_of_two(1176),
{
    use vstd::arithmetic::power2::lemma_pow2_adds;
    vstd::arithmetic::power2::lemma2_to64();
    lemma_binary32_magnitude((INFINITY - 1) as nat);
    lemma_binary32_magnitude(INFINITY as nat);
    assert(INFINITY as nat % 0x80_0000 == 0 && INFINITY as nat / 0x80_0000 == 255);
    assert((INFINITY - 1) as nat % 0x80_0000 == 0x7f_ffff
        && (INFINITY - 1) as nat / 0x80_0000 == 254);
    lemma_pow2_adds(245, 916);
    lemma_pow2_adds(15, 1161);
    let product = power_of_two(1161);
    let unit = power_of_two(1176);
    assert(2 * (0x3_8000 * (significand * power_of_two(245)) * power_of_two(916))
        == 14 * significand * unit) by (nonlinear_arith)
        requires product == power_of_two(245) * power_of_two(916), unit == 0x8000 * product;
    lemma_pow2_adds(253, 925);
    lemma_pow2_adds(1, 253);
    lemma_pow2_adds(2, 1176);
    let last = power_of_two(253);
    let small = power_of_two(925);
    assert((0x80_0000 + 0x7f_ffff) * last * small + (0x80_0000 + 0) * (2 * last) * small
        == 0x1ff_ffff * (last * small)) by (nonlinear_arith);
    assert(0x1ff_ffff * (4 * unit) == 0x7ff_fffc * unit) by (nonlinear_arith);
}

/// No number code has a larger magnitude than `0x7E`, which stands for 448.
proof fn lemma_largest_code(code: u8)
    requires
        number(code),
    ensures
        code_units(code) <= 0x3_8000,
        code_units(0x7E) == 0x3_8000,
{
    vstd::arithmetic::power2::lemma2_to64();
    let field = code as nat % 128 / 8;
    let fraction = code as nat % 8;
    if field > 0 {
        if field < 15 {
            vstd::arithmetic::power2::lemma_pow2_strictly_increases((field - 1) as nat, 14);
        }
        assert(field == 15 ==> fraction <= 6);
        assert((8 + fraction) * power_of_two((field - 1) as nat) <= 14 * 0x4000) by (nonlinear_arith)
            requires
                fraction <= 7,
                power_of_two((field - 1) as nat) >= 1,
                field < 15 ==> 2 * power_of_two((field - 1) as nat) <= 0x4000,
                field == 15 ==> power_of_two((field - 1) as nat) == 0x4000 && fraction <= 6,
                field <= 15;
    }
}

/// Larger scale patterns stand for larger scales.
proof fn lemma_scales_increase(lower: u32, upper: u32)
    requires
        lower < upper <= INFINITY,
    ensures
        scale_units(lower) < scale_units(upper),
{
    lemma_binary32_constants();
    lemma_scale_units(lower);
    lemma_scale_units(upper);
    lemma_patterns_increase(lower as nat, upper as nat, binary32());
    vstd::arithmetic::power2::lemma_pow2_pos(925);
    assert(scale_units(lower) < scale_units(upper)) by (nonlinear_arith)
        requires
            scale_units(lower) * power_of_two(925) < scale_units(upper) * power_of_two(925),
            power_of_two(925) >= 1;
}

/// With a usable scale the product of every number code is finite.
///
/// `pattern` is the F32 magnitude nearest to the exact product.
pub(crate) proof fn lemma_usable_scales_keep_every_product_finite(
    code: u8,
    scale: u32,
    pattern: nat,
)
    requires
        number(code),
        usable(scale),
        nearest_even_pattern(product_units(code, scale), pattern, binary32()),
    ensures
        pattern < INFINITY,
{
    lemma_binary32_constants();
    lemma_largest_code(code);
    lemma_largest_products(0x92_4924);
    lemma_overflow_threshold(product_units(code, scale), pattern, binary32());
    if scale < LARGEST_SCALE {
        lemma_scales_increase(scale, LARGEST_SCALE);
    }
    vstd::arithmetic::power2::lemma_pow2_pos(916);
    vstd::arithmetic::power2::lemma_pow2_pos(1176);
    let largest = 0x92_4924 * power_of_two(245);
    assert(LARGEST_SCALE as nat / 0x80_0000 == 246 && LARGEST_SCALE as nat % 0x80_0000 == 0x12_4924);
    assert(scale_units(LARGEST_SCALE) == largest);
    assert(code_units(code) * scale_units(scale) <= 0x3_8000 * largest) by (nonlinear_arith)
        requires code_units(code) <= 0x3_8000, scale_units(scale) <= largest;
    assert(product_units(code, scale) <= 0x3_8000 * largest * power_of_two(916)) by (nonlinear_arith)
        requires
            product_units(code, scale)
                == code_units(code) * scale_units(scale) * power_of_two(916),
            code_units(code) * scale_units(scale) <= 0x3_8000 * largest;
    assert(14 * 0x92_4924 * power_of_two(1176) < 0x7ff_fffc * power_of_two(1176)) by (nonlinear_arith)
        requires power_of_two(1176) >= 1;
}

/// With a larger finite scale the code of 448 has no finite product.
///
/// `pattern` is the F32 magnitude nearest to the exact product.
pub(crate) proof fn lemma_larger_scales_overflow(scale: u32, pattern: nat)
    requires
        LARGEST_SCALE < scale < INFINITY,
        nearest_even_pattern(product_units(0x7E, scale), pattern, binary32()),
    ensures
        pattern == INFINITY,
{
    let next = (LARGEST_SCALE + 1) as u32;
    lemma_binary32_constants();
    lemma_largest_code(0x7E);
    lemma_largest_products(0x92_4925);
    lemma_overflow_threshold(product_units(0x7E, scale), pattern, binary32());
    if next < scale {
        lemma_scales_increase(next, scale);
    }
    vstd::arithmetic::power2::lemma_pow2_pos(916);
    vstd::arithmetic::power2::lemma_pow2_pos(1176);
    let least = 0x92_4925 * power_of_two(245);
    assert(next as nat / 0x80_0000 == 246 && next as nat % 0x80_0000 == 0x12_4925);
    assert(scale_units(next) == least);
    assert(product_units(0x7E, scale) >= 0x3_8000 * least * power_of_two(916)) by (nonlinear_arith)
        requires
            product_units(0x7E, scale) == 0x3_8000 * scale_units(scale) * power_of_two(916),
            scale_units(scale) >= least;
    assert(14 * 0x92_4925 * power_of_two(1176) >= 0x7ff_fffc * power_of_two(1176))
        by (nonlinear_arith)
        requires power_of_two(1176) >= 1;
}

} // verus!

/// Returns why the F32 pattern of a scale cannot be used, or `None` for a usable one.
///
/// A scale of zero is usable: quantizers store it for a block of zeros.
///
/// Verified: `None` exactly for the scales without a minus sign whose product with every
/// number code is finite, which are those up to [`LARGEST_SCALE`]. A fault names NaN before a
/// minus sign, and both before a value that is too large.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        fault is None <==> usable(scale),
        fault == Some(ScaleFault::NotANumber) <==> is_nan(scale),
        fault == Some(ScaleFault::Negative) <==> !is_nan(scale) && scale >= SIGN_BIT,
        fault == Some(ScaleFault::Infinite) <==> scale == INFINITY,
        fault == Some(ScaleFault::TooLarge) <==> LARGEST_SCALE < scale < INFINITY,
))]
pub(crate) fn scale_fault(scale: u32) -> Option<ScaleFault> {
    if scale % SIGN_BIT > INFINITY {
        Some(ScaleFault::NotANumber)
    } else if scale >= SIGN_BIT {
        Some(ScaleFault::Negative)
    } else if scale == INFINITY {
        Some(ScaleFault::Infinite)
    } else if scale > LARGEST_SCALE {
        Some(ScaleFault::TooLarge)
    } else {
        None
    }
}

/// Returns the position of the first scale that cannot be used, with its fault.
///
/// Verified: `None` exactly when every scale is usable. Otherwise the position is the first
/// one with an unusable scale, and the fault is the one that [`scale_fault`] gives it.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(first =>
    ensures
        first is None <==> forall|index: int| 0 <= index < scales.len()
            ==> usable(#[trigger] scales@[index]),
        first matches Some((index, fault)) ==> {
            &&& index < scales.len()
            &&& !usable(scales@[index as int])
            &&& forall|before: int| 0 <= before < index ==> usable(#[trigger] scales@[before])
            &&& call_ensures(scale_fault, (scales@[index as int],), Some(fault))
        },
))]
pub(crate) fn first_scale_fault(scales: &[u32]) -> Option<(usize, ScaleFault)> {
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= scales.len(),
            forall|before: int| 0 <= before < index ==> usable(#[trigger] scales@[before]),
        decreases scales.len() - index,
    ))]
    while index < scales.len() {
        if let Some(fault) = scale_fault(scales[index]) {
            return Some((index, fault));
        }
        index += 1;
    }
    None
}

/// Returns the F32 pattern of an `F8_E8M0` scale, `2^(code - 127)`.
///
/// Code 255 is the NaN of this format and gives a NaN, which [`scale_fault`] refuses.
///
/// Verified: the exact power of two for every other code. Code zero is `2^-127`, which F32
/// stores as a subnormal.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(scale =>
    ensures
        code == 255 ==> is_nan(scale),
        code < 255 ==> {
            &&& scale < INFINITY
            // `2^-127` is `2^22` units of `2^-149`.
            &&& scale_units(scale) == power_of_two((22 + code) as nat)
        },
))]
pub(crate) fn e8m0_scale(code: u8) -> u32 {
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::arithmetic::power2::lemma2_to64();
        if 0 < code < 255 {
            let field = code as nat;
            assert((code * 0x80_0000) as nat / 0x80_0000 == field
                && (code * 0x80_0000) as nat % 0x80_0000 == 0);
            vstd::arithmetic::power2::lemma_pow2_adds(23, (field - 1) as nat);
        }
    }
    if code == 0 {
        BINADE / 2
    } else if code == 255 {
        QUIET_NAN
    } else {
        code as u32 * BINADE
    }
}

/// Returns whether an FP8 code is one of the two NaN codes.
///
/// Verified: exactly for `0x7F` and `0xFF`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        result == !number(code),
        result == (code == 0x7F || code == 0xFF),
))]
const fn is_nan_code(code: u8) -> bool {
    code % 128 == 127
}

/// Returns whether some code is NaN.
///
/// The loop always reads all codes. Without an early exit the compiler tests many of them at
/// once, which takes a small part of the time of decoding them.
///
/// Verified: exactly when some code is one of the two NaN codes.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(found =>
    ensures
        found <==> exists|index: int| 0 <= index < codes.len() && !number(#[trigger] codes@[index]),
))]
fn holds_nan(codes: &[u8]) -> bool {
    let mut found = false;
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= codes.len(),
            found <==> exists|seen: int| 0 <= seen < index && !number(#[trigger] codes@[seen]),
        decreases codes.len() - index,
    ))]
    while index < codes.len() {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = found;
        }
        found |= is_nan_code(codes[index]);
        #[cfg(verus_keep_ghost)]
        proof! {
            if before {
                let seen = choose|seen: int| 0 <= seen < index && !number(#[trigger] codes@[seen]);
                assert(0 <= seen < index + 1 && !number(codes@[seen]));
            } else if found {
                assert(!number(codes@[index as int]));
            }
        }
        index += 1;
    }
    found
}

/// Returns the position of the first NaN code.
///
/// Verified: `None` exactly when every code is a number, and otherwise the first position
/// with a NaN code.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(first =>
    ensures
        first is None <==> forall|index: int| 0 <= index < codes.len()
            ==> number(#[trigger] codes@[index]),
        first matches Some(index) ==> {
            &&& index < codes.len()
            &&& !number(codes@[index as int])
            &&& forall|before: int| 0 <= before < index ==> number(#[trigger] codes@[before])
        },
))]
fn first_nan(codes: &[u8]) -> Option<usize> {
    if !holds_nan(codes) {
        return None;
    }
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= codes.len(),
            forall|before: int| 0 <= before < index ==> number(#[trigger] codes@[before]),
        decreases codes.len() - index,
    ))]
    while index < codes.len() {
        if is_nan_code(codes[index]) {
            return Some(index);
        }
        index += 1;
    }
    None
}

// Decoding: one table of products per block, looked up for every weight of the block.

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the F32 pattern of the weight in `row` and `column`.
///
/// It is the product of the weight's own code and of the scale of its own block.
pub(crate) open spec fn weight_bits(
    codes: Seq<u8>,
    scales: Seq<u32>,
    g: Fp8Geometry,
    row: int,
    column: int,
) -> u32 {
    decoded_bits(codes[row * g.columns + column], scales[scale_index(g, row, column)])
}

/// Specification: an output that starts with `first_row` holds an encoded weight at its place.
///
/// The entry of the weight's row and column is an answer of `encode`, the encoder of the
/// target dtype, to the F32 pattern of the weight.
pub(crate) open spec fn is_decoded<const W: usize, F: Fn(u32) -> [u8; W]>(
    output: Seq<[u8; W]>,
    codes: Seq<u8>,
    scales: Seq<u32>,
    g: Fp8Geometry,
    encode: F,
    first_row: int,
    row: int,
    column: int,
) -> bool {
    call_ensures(
        encode,
        (weight_bits(codes, scales, g, row, column),),
        output[(row - first_row) * g.columns + column],
    )
}

/// Specification: a table holds an encoding of the product of every code with one scale.
pub(crate) open spec fn holds_products<const W: usize, F: Fn(u32) -> [u8; W]>(
    table: Seq<[u8; W]>,
    scale: u32,
    encode: F,
) -> bool {
    forall|code: u8| call_ensures(
        encode, (decoded_bits(code, scale),), #[trigger] table[code as int])
}

/// Specification: the payloads belong to the geometry, and every scale is usable.
pub(crate) open spec fn payloads_fit(codes: Seq<u8>, scales: Seq<u32>, g: Fp8Geometry) -> bool {
    &&& describes(g)
    &&& codes.len() == g.rows * g.columns
    &&& scales.len() == g.grid_rows * g.grid_columns
    &&& forall|index: int| 0 <= index < scales.len() ==> usable(#[trigger] scales[index])
}

/// Specification: a part of a band of rows is decoded.
///
/// The band has `height` rows from `first_row` on. Its columns before `left` are decoded in
/// every row, and those before `right` in the first `lines` rows.
pub(crate) open spec fn band_decoded<const W: usize, F: Fn(u32) -> [u8; W]>(
    output: Seq<[u8; W]>,
    codes: Seq<u8>,
    scales: Seq<u32>,
    g: Fp8Geometry,
    encode: F,
    first_row: int,
    height: int,
    lines: int,
    left: int,
    right: int,
) -> bool {
    forall|row: int, column: int|
        first_row <= row < first_row + height && 0 <= column < g.columns
            && (column < left || (column < right && row < first_row + lines))
            ==> #[trigger] is_decoded(output, codes, scales, g, encode, first_row, row, column)
}

/// Specification: an output that starts with `first_row` holds every weight before row `end`.
pub(crate) open spec fn holds_rows<const W: usize, F: Fn(u32) -> [u8; W]>(
    output: Seq<[u8; W]>,
    codes: Seq<u8>,
    scales: Seq<u32>,
    g: Fp8Geometry,
    encode: F,
    first_row: int,
    end: int,
) -> bool {
    forall|row: int, column: int| first_row <= row < end && 0 <= column < g.columns ==>
        #[trigger] is_decoded(output, codes, scales, g, encode, first_row, row, column)
}

/// Specification: no code from position `start` up to `end` is NaN.
pub(crate) open spec fn numbers_between(codes: Seq<u8>, start: int, end: int) -> bool {
    forall|index: int| start <= index < end ==> number(#[trigger] codes[index])
}

/// The entries of a row before `right` end inside the matrix.
proof fn lemma_line_in_matrix(rows: int, columns: int, row: int, right: int)
    requires
        0 <= row < rows,
        0 <= right <= columns,
    ensures
        0 <= row * columns,
        row * columns + right <= rows * columns,
{
    assert(0 <= row * columns && row * columns + right <= rows * columns) by (nonlinear_arith)
        requires 0 <= row, row + 1 <= rows, 0 <= right <= columns;
}

/// Decoding the columns `left..right` of one more row extends the decoded part of a band.
///
/// `line` is what was written to the columns of row `first_row + lines`, and `block` is the
/// column of the grid that they belong to.
proof fn lemma_line_extends_band<const W: usize, F: Fn(u32) -> [u8; W]>(
    before: Seq<[u8; W]>,
    after: Seq<[u8; W]>,
    line: Seq<[u8; W]>,
    codes: Seq<u8>,
    scales: Seq<u32>,
    g: Fp8Geometry,
    encode: F,
    first_row: int,
    height: int,
    lines: int,
    left: int,
    right: int,
    block: int,
)
    requires
        payloads_fit(codes, scales, g),
        0 <= first_row && first_row + height <= g.rows,
        first_row % (g.block_rows as int) + height <= g.block_rows,
        0 <= lines < height,
        0 <= left < right <= g.columns,
        0 <= block,
        left == block * g.block_columns,
        right <= left + g.block_columns,
        before.len() == height * g.columns,
        after.len() == before.len(),
        line.len() == right - left,
        ({
            let start = lines * g.columns + left;
            let scale = scales[(first_row / (g.block_rows as int)) * g.grid_columns + block];
            &&& forall|index: int| 0 <= index < line.len() ==>
                call_ensures(
                    encode,
                    (decoded_bits(codes[(first_row + lines) * g.columns + left + index], scale),),
                    #[trigger] line[index],
                )
            &&& forall|index: int| 0 <= index < after.len() ==> #[trigger] after[index]
                == if start <= index < start + line.len() { line[index - start] } else { before[index] }
        }),
        band_decoded(before, codes, scales, g, encode, first_row, height, lines, left, right),
    ensures
        band_decoded(after, codes, scales, g, encode, first_row, height, lines + 1, left, right),
{
    let columns = g.columns as int;
    let start = lines * columns + left;
    let above = first_row / (g.block_rows as int);
    assert forall|row: int, column: int|
        first_row <= row < first_row + height && 0 <= column < columns
            && (column < left || (column < right && row < first_row + lines + 1)) implies
            #[trigger] is_decoded(after, codes, scales, g, encode, first_row, row, column)
    by {
        let offset = row - first_row;
        let index = offset * columns + column;
        assert(0 <= index < height * columns) by (nonlinear_arith)
            requires index == offset * columns + column, 0 <= offset, offset + 1 <= height,
                0 <= column < columns;
        if offset == lines && column >= left {
            // One of the new weights: its block is the one whose scale the line used.
            let place = column - left;
            assert(index == start + place);
            assert(after[index] == line[place]);
            assert((first_row + lines) * columns + left + place == row * columns + column)
                by (nonlinear_arith)
                requires row == first_row + lines, column == left + place;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                column, g.block_columns as int, block, column - left);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(first_row, g.block_rows as int);
            assert(g.block_rows * above == above * g.block_rows) by (nonlinear_arith);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                row, g.block_rows as int, above, row - above * g.block_rows);
            assert(scale_index(g, row, column) == above * g.grid_columns + block);
        } else {
            // An older weight lies outside of the written part of the output.
            if offset < lines {
                assert(index < lines * columns) by (nonlinear_arith)
                    requires index == offset * columns + column, offset + 1 <= lines,
                        0 <= column < columns;
            } else if offset > lines {
                assert(index >= lines * columns + columns) by (nonlinear_arith)
                    requires index == offset * columns + column, offset >= lines + 1,
                        column >= 0, columns >= 0;
            }
            assert(after[index] == before[index]);
            assert(is_decoded(before, codes, scales, g, encode, first_row, row, column));
        }
    }
}

} // verus!

/// Stores the encoded value of every code under one scale.
///
/// Verified: entry `code` is an answer of `encode` to the product of `code` and the scale,
/// rounded to F32, for all 256 codes.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        scale < INFINITY,
        forall|bits: u32| #[trigger] call_requires(encode, (bits,)),
    ensures
        holds_products(final(table)@, scale, encode),
))]
fn fill_table<const W: usize, F: Fn(u32) -> [u8; W] + Copy>(
    scale: u32,
    encode: F,
    table: &mut [[u8; W]; CODES],
) {
    let mut code: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            code <= CODES,
            scale < INFINITY,
            forall|bits: u32| #[trigger] call_requires(encode, (bits,)),
            forall|done: u8| done < code ==> call_ensures(
                encode, (decoded_bits(done, scale),), #[trigger] table@[done as int]),
        decreases CODES - code,
    ))]
    while code < CODES {
        table[code] = encode(product_bits(code as u8, scale));
        code += 1;
    }
}

/// Decodes consecutive weights of one row by looking up their codes.
///
/// Verified: every output entry is the table entry of the code at the same position.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        codes.len() == old(output).len(),
    ensures
        final(output).len() == old(output).len(),
        forall|index: int| 0 <= index < codes.len() ==>
            #[trigger] final(output)@[index] == table@[codes@[index] as int],
))]
fn look_up<const W: usize>(codes: &[u8], table: &[[u8; W]; CODES], output: &mut [[u8; W]]) {
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= codes.len(),
            codes.len() == output.len(),
            output.len() == old(output).len(),
            forall|done: int| 0 <= done < index ==>
                #[trigger] output@[done] == table@[codes@[done] as int],
        decreases codes.len() - index,
    ))]
    while index < codes.len() {
        output[index] = table[codes[index] as usize];
        index += 1;
    }
}

/// Decodes consecutive weights of one row without a table.
///
/// A block with fewer weights than a table has entries is decoded this way, so the work per
/// weight stays small for every block size.
///
/// Verified: every output entry is an answer of `encode` to the product of the code at the
/// same position and the scale, rounded to F32.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        scale < INFINITY,
        forall|bits: u32| #[trigger] call_requires(encode, (bits,)),
        codes.len() == old(output).len(),
    ensures
        final(output).len() == old(output).len(),
        forall|index: int| 0 <= index < codes.len() ==> call_ensures(
            encode, (decoded_bits(codes@[index], scale),), #[trigger] final(output)@[index]),
))]
fn compute_each<const W: usize, F: Fn(u32) -> [u8; W] + Copy>(
    codes: &[u8],
    scale: u32,
    encode: F,
    output: &mut [[u8; W]],
) {
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= codes.len(),
            scale < INFINITY,
            forall|bits: u32| #[trigger] call_requires(encode, (bits,)),
            codes.len() == output.len(),
            output.len() == old(output).len(),
            forall|done: int| 0 <= done < index ==> call_ensures(
                encode, (decoded_bits(codes@[done], scale),), #[trigger] output@[done]),
        decreases codes.len() - index,
    ))]
    while index < codes.len() {
        output[index] = encode(product_bits(codes[index], scale));
        index += 1;
    }
}

/// Decodes `height` whole rows from `first_row` on, which lie in one row of blocks.
///
/// Verified: every entry of `output` is an answer of `encode` to its own weight, the product
/// of the code in its row and column and the scale of the block that they lie in.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        payloads_fit(codes@, scales@, geometry),
        forall|bits: u32| #[trigger] call_requires(encode, (bits,)),
        1 <= height,
        first_row + height <= geometry.rows,
        first_row % geometry.block_rows + height <= geometry.block_rows,
        old(output).len() == height * geometry.columns,
    ensures
        final(output).len() == old(output).len(),
        forall|row: int, column: int|
            first_row <= row < first_row + height && 0 <= column < geometry.columns ==>
                #[trigger] is_decoded(
                    final(output)@, codes@, scales@, geometry, encode, first_row as int, row, column),
))]
fn decode_band<const W: usize, F: Fn(u32) -> [u8; W] + Copy>(
    codes: &[u8],
    scales: &[u32],
    geometry: Fp8Geometry,
    first_row: usize,
    height: usize,
    encode: F,
    output: &mut [[u8; W]],
) {
    let columns = geometry.columns;
    let grid_row = first_row / geometry.block_rows;
    let mut table = [[0_u8; W]; CODES];
    let mut block: usize = 0;
    let mut left: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            payloads_fit(codes@, scales@, geometry),
            forall|bits: u32| #[trigger] call_requires(encode, (bits,)),
            columns == geometry.columns,
            grid_row == first_row / geometry.block_rows,
            1 <= height,
            first_row + height <= geometry.rows,
            first_row % geometry.block_rows + height <= geometry.block_rows,
            output.len() == height * columns,
            output.len() == old(output).len(),
            left <= columns,
            block <= left,
            left < columns ==> left == block * geometry.block_columns,
            band_decoded(output@, codes@, scales@, geometry, encode, first_row as int,
                height as int, 0, left as int, left as int),
        decreases columns - left,
    ))]
    while left < columns {
        let width = if geometry.block_columns < columns - left {
            geometry.block_columns
        } else {
            columns - left
        };
        let right = left + width;
        #[cfg(verus_keep_ghost)]
        proof! {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
                left as int, geometry.block_columns as int, block as int, 0);
            lemma_scale_index_in_grid(geometry, first_row as int, left as int);
            lemma_grid_fits(geometry);
            lemma_block_in_grid(geometry.rows as int, geometry.block_rows as int, first_row as int);
            assert(0 <= grid_row * geometry.grid_columns) by (nonlinear_arith)
                requires 0 <= grid_row, 0 <= geometry.grid_columns;
            assert(height * width <= geometry.rows * columns) by (nonlinear_arith)
                requires height <= geometry.rows, width <= columns;
        }
        let scale = scales[grid_row * geometry.grid_columns + block];
        let tabled = height * width >= CODES;
        if tabled {
            fill_table(scale, encode, &mut table);
        }
        let mut line: usize = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                payloads_fit(codes@, scales@, geometry),
                forall|bits: u32| #[trigger] call_requires(encode, (bits,)),
                columns == geometry.columns,
                first_row + height <= geometry.rows,
                first_row % geometry.block_rows + height <= geometry.block_rows,
                output.len() == height * columns,
                output.len() == old(output).len(),
                left == block * geometry.block_columns,
                left < right <= columns,
                right == left + width,
                width <= geometry.block_columns,
                scale == scales@[
                    (first_row / geometry.block_rows) * geometry.grid_columns + block],
                usable(scale),
                tabled ==> holds_products(table@, scale, encode),
                line <= height,
                band_decoded(output@, codes@, scales@, geometry, encode, first_row as int,
                    height as int, line as int, left as int, right as int),
            decreases height - line,
        ))]
        while line < height {
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_line_in_matrix(geometry.rows as int, columns as int, first_row + line,
                    right as int);
                lemma_line_in_matrix(height as int, columns as int, line as int, right as int);
            }
            #[cfg(verus_keep_ghost)]
            proof_decl! {
                let ghost before = output@;
            }
            let source = (first_row + line) * columns + left;
            let target = line * columns + left;
            let run = &codes[source..source + width];
            let part = &mut output[target..target + width];
            if tabled {
                look_up(run, &table, part);
            } else {
                compute_each(run, scale, encode, part);
            }
            #[cfg(verus_keep_ghost)]
            proof_decl! {
                let ghost written = part@;
            }
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_line_extends_band(
                    before, output@, written, codes@, scales@, geometry, encode,
                    first_row as int, height as int, line as int, left as int, right as int,
                    block as int,
                );
            }
            line += 1;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert((block + 1) * geometry.block_columns
                == block * geometry.block_columns + geometry.block_columns) by (nonlinear_arith);
        }
        left = right;
        block += 1;
    }
}

#[cfg(verus_keep_ghost)]
verus! {

/// Codes that are numbers inside of a slice are numbers at their places in the payload.
///
/// `part` starts at position `start` of `codes`, and its first `count` codes are numbers.
proof fn lemma_slice_numbers(codes: Seq<u8>, part: Seq<u8>, first: int, start: int, count: int)
    requires
        0 <= count <= part.len(),
        0 <= start,
        start + part.len() <= codes.len(),
        forall|index: int| 0 <= index < part.len() ==>
            #[trigger] part[index] == codes[start + index],
        forall|index: int| 0 <= index < count ==> number(#[trigger] part[index]),
        numbers_between(codes, first, start),
    ensures
        numbers_between(codes, first, start + count),
{
    assert forall|index: int| first <= index < start + count implies
        number(#[trigger] codes[index])
    by {
        if index >= start {
            assert(part[index - start] == codes[start + (index - start)]);
        }
    }
}

/// Writing the band that follows the decoded rows extends them.
///
/// `band` is what was written for the `height` rows from `first_row + done` on. The rest of the
/// output did not change.
proof fn lemma_band_extends_rows<const W: usize, F: Fn(u32) -> [u8; W]>(
    before: Seq<[u8; W]>,
    after: Seq<[u8; W]>,
    band: Seq<[u8; W]>,
    codes: Seq<u8>,
    scales: Seq<u32>,
    g: Fp8Geometry,
    encode: F,
    first_row: int,
    done: int,
    height: int,
)
    requires
        0 <= done,
        0 <= height,
        band.len() == height * g.columns,
        after.len() == before.len(),
        (done + height) * g.columns <= after.len(),
        forall|index: int| 0 <= index < after.len() ==> #[trigger] after[index]
            == if done * g.columns <= index < done * g.columns + band.len() {
                band[index - done * g.columns]
            } else {
                before[index]
            },
        holds_rows(before, codes, scales, g, encode, first_row, first_row + done),
        forall|row: int, column: int|
            first_row + done <= row < first_row + done + height && 0 <= column < g.columns ==>
                #[trigger] is_decoded(
                    band, codes, scales, g, encode, first_row + done, row, column),
    ensures
        holds_rows(after, codes, scales, g, encode, first_row, first_row + done + height),
{
    let columns = g.columns as int;
    assert forall|row: int, column: int|
        first_row <= row < first_row + done + height && 0 <= column < columns implies
            #[trigger] is_decoded(after, codes, scales, g, encode, first_row, row, column)
    by {
        let offset = row - first_row;
        let index = offset * columns + column;
        lemma_line_in_matrix(done + height, columns, offset, column + 1);
        if offset < done {
            lemma_line_in_matrix(done, columns, offset, column + 1);
            assert(after[index] == before[index]);
            assert(is_decoded(before, codes, scales, g, encode, first_row, row, column));
        } else {
            let line = offset - done;
            lemma_line_in_matrix(height, columns, line, column + 1);
            assert(index == done * columns + (line * columns + column)) by (nonlinear_arith)
                requires index == offset * columns + column, offset == done + line;
            assert(after[index] == band[line * columns + column]);
            assert(is_decoded(
                band, codes, scales, g, encode, first_row + done, row, column));
        }
    }
}

} // verus!

/// Decodes the whole rows whose weights fill `output`, from `first_row` on.
///
/// This is the loop of one thread. It walks over the rows in bands that end where a row of
/// blocks ends, so a thread may start and stop inside of a block.
///
/// Verified: if every code of these rows is a number, the result is `None` and every entry of
/// `output` is an answer of `encode` to its own weight. Otherwise the result is the position of
/// the first NaN code of these rows, counted from the start of the matrix, and the output is
/// unspecified.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(first =>
    requires
        payloads_fit(codes@, scales@, geometry),
        forall|bits: u32| #[trigger] call_requires(encode, (bits,)),
        old(output).len() % geometry.columns == 0,
        first_row + old(output).len() / geometry.columns <= geometry.rows,
    ensures
        final(output).len() == old(output).len(),
        ({
            let end = first_row + old(output).len() / geometry.columns;
            match first {
                None => {
                    &&& holds_rows(final(output)@, codes@, scales@, geometry, encode,
                            first_row as int, end as int)
                    &&& numbers_between(codes@, first_row * geometry.columns,
                            end * geometry.columns)
                },
                Some(index) => {
                    &&& first_row * geometry.columns <= index < end * geometry.columns
                    &&& !number(codes@[index as int])
                    &&& numbers_between(codes@, first_row * geometry.columns, index as int)
                },
            }
        }),
))]
fn decode_rows<const W: usize, F: Fn(u32) -> [u8; W] + Copy>(
    codes: &[u8],
    scales: &[u32],
    geometry: Fp8Geometry,
    first_row: usize,
    encode: F,
    output: &mut [[u8; W]],
) -> Option<usize> {
    let columns = geometry.columns;
    let rows = output.len() / columns;
    let mut done: usize = 0;
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
            output.len() as int, columns as int);
        assert(columns * rows == rows * columns) by (nonlinear_arith);
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            payloads_fit(codes@, scales@, geometry),
            forall|bits: u32| #[trigger] call_requires(encode, (bits,)),
            columns == geometry.columns,
            output.len() == old(output).len(),
            output.len() == rows * columns,
            rows == old(output).len() / geometry.columns,
            first_row + rows <= geometry.rows,
            done <= rows,
            holds_rows(output@, codes@, scales@, geometry, encode, first_row as int,
                first_row + done),
            numbers_between(codes@, first_row * columns, (first_row + done) * columns),
        decreases rows - done,
    ))]
    while done < rows {
        let row = first_row + done;
        let inside = geometry.block_rows - row % geometry.block_rows;
        let height = if inside < rows - done {
            inside
        } else {
            rows - done
        };
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_line_in_matrix(geometry.rows as int, columns as int, row as int, 0);
            assert((first_row + done + height) * columns
                == row * columns + height * columns) by (nonlinear_arith)
                requires row == first_row + done;
            assert((done + height) * columns == done * columns + height * columns)
                by (nonlinear_arith);
            assert((first_row + done + height) * columns <= geometry.rows * columns)
                by (nonlinear_arith)
                requires first_row + done + height <= geometry.rows;
            assert((done + height) * columns <= rows * columns) by (nonlinear_arith)
                requires done + height <= rows;
            assert((first_row + done + height) * columns <= (first_row + rows) * columns)
                by (nonlinear_arith)
                requires done + height <= rows;
            assert(0 <= done * columns && 0 <= height * columns && first_row * columns <= row * columns)
                by (nonlinear_arith)
                requires row == first_row + done;
        }
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = output@;
        }
        let start = row * columns;
        let count = height * columns;
        let band_codes = &codes[start..start + count];
        if let Some(index) = first_nan(band_codes) {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(band_codes@[index as int] == codes@[start + index]);
                lemma_slice_numbers(
                    codes@, band_codes@, first_row * columns, start as int, index as int);
            }
            return Some(start + index);
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_slice_numbers(
                codes@, band_codes@, first_row * columns, start as int, count as int);
        }
        let from = done * columns;
        let part = &mut output[from..from + count];
        decode_band(codes, scales, geometry, row, height, encode, part);
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost band = part@;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_band_extends_rows(
                before, output@, band, codes@, scales@, geometry, encode,
                first_row as int, done as int, height as int,
            );
        }
        done += height;
    }
    None
}

// Threads: chunks of whole rows that together form the matrix.

/// Chunks that every worker thread takes on average.
///
/// The cores of one machine can differ in speed. With several small chunks per thread a fast
/// core takes more of them, instead of waiting for a slow one that has an equal share. On an
/// Apple M3 Max with ten fast and four slow cores, a matrix of 18,432 x 7,168 codes decoded
/// to BF16 at 22 GB of codes per second with eight chunks per thread, and at 19 GB with one
/// (medians of seven runs).
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const CHUNKS_PER_THREAD: usize = 8;

/// How the rows of a matrix are shared among the threads that decode them.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodePartition {
    /// Number of worker threads.
    pub(crate) threads: usize,
    /// Rows of every chunk but the last one, which has the remaining rows.
    pub(crate) chunk_rows: usize,
    /// Weights of a full chunk.
    pub(crate) chunk_values: usize,
}

/// Cuts the rows of a matrix into chunks for at most `available` threads.
///
/// A small matrix is one chunk for one thread. A chunk need not end where a block ends: the
/// threads on both sides then compute the table of that block, which costs less than uneven
/// chunks, and a matrix with a single scale can still use every thread.
///
/// Verified: the number of threads and the size of the chunks; no chunk is empty, every thread
/// finds one, and nothing overflows. `lemma_chunk_has_whole_rows` shows that the chunks satisfy
/// what [`decode_rows`] requires, and `lemma_decoded_chunks_form_the_matrix` that they form
/// the matrix.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(partition =>
    requires
        describes(geometry),
        available >= 1,
    ensures
        partition.threads == (if geometry.rows * geometry.columns < PARALLEL_MIN_VALUES {
            1
        } else if available < geometry.rows {
            available
        } else {
            geometry.rows
        }),
        partition.chunk_rows == (if partition.threads == 1 {
            geometry.rows as int
        } else {
            ceiling(ceiling(geometry.rows as int, partition.threads as int),
                CHUNKS_PER_THREAD as int)
        }),
        1 <= partition.chunk_rows <= geometry.rows,
        partition.chunk_values == partition.chunk_rows * geometry.columns,
        1 <= partition.chunk_values,
        // The last thread, too, finds a chunk.
        (partition.threads - 1) * partition.chunk_rows < geometry.rows,
))]
pub(crate) fn decode_partition(geometry: Fp8Geometry, available: usize) -> DecodePartition {
    let rows = geometry.rows;
    let threads = if geometry.values() < PARALLEL_MIN_VALUES {
        1
    } else if available < rows {
        available
    } else {
        rows
    };
    let chunk_rows = if threads == 1 {
        rows
    } else {
        ceil_div_usize(ceil_div_usize(rows, threads), CHUNKS_PER_THREAD)
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_chunk_rows(rows as int, threads as int, chunk_rows as int);
        assert(1 <= chunk_rows * geometry.columns <= rows * geometry.columns) by (nonlinear_arith)
            requires 1 <= chunk_rows <= rows, 1 <= geometry.columns;
    }
    DecodePartition {
        threads,
        chunk_rows,
        chunk_values: chunk_rows * geometry.columns,
    }
}

#[cfg(verus_keep_ghost)]
verus! {

/// Chunks are not empty, not larger than the matrix, and at least as many as the threads.
proof fn lemma_chunk_rows(rows: int, threads: int, chunk_rows: int)
    requires
        1 <= threads <= rows,
        chunk_rows == if threads == 1 {
            rows
        } else {
            ceiling(ceiling(rows, threads), CHUNKS_PER_THREAD as int)
        },
    ensures
        1 <= chunk_rows <= rows,
        (threads - 1) * chunk_rows < rows,
{
    if threads == 1 {
        assert((threads - 1) * chunk_rows == 0) by (nonlinear_arith)
            requires threads == 1;
    } else {
        let share = ceiling(rows, threads);
        crate::division::lemma_ceiling_bounds(rows, threads);
        crate::division::lemma_ceiling_bounds(share, CHUNKS_PER_THREAD as int);
        assert(share >= 1) by (nonlinear_arith)
            requires share * threads >= rows, rows >= 1, threads >= 1;
        if share == 1 {
            assert(chunk_rows == 1);
            assert((threads - 1) * chunk_rows == threads - 1) by (nonlinear_arith)
                requires chunk_rows == 1;
        } else {
            assert(chunk_rows <= share - 1);
            assert((threads - 1) * chunk_rows < rows) by (nonlinear_arith)
                requires
                    1 <= chunk_rows <= share - 1,
                    (share - 1) * threads < rows,
                    threads >= 1;
        }
    }
}

/// Specification: chunk `index` of an output that is cut into chunks of `count` weights.
///
/// As `chunks_mut` cuts it, the last chunk ends with the output.
pub(crate) open spec fn chunk_of<const W: usize>(
    output: Seq<[u8; W]>,
    index: int,
    count: int,
) -> Seq<[u8; W]> {
    let start = index * count;
    let end = start + count;
    output.subrange(start, if end <= output.len() { end } else { output.len() as int })
}

/// Every chunk of the output holds whole rows, as [`decode_rows`] requires.
///
/// Chunk `chunk` starts with row `chunk * chunk_rows`. It has `chunk_rows` rows, or the
/// remaining ones when they are fewer.
pub(crate) proof fn lemma_chunk_has_whole_rows<const W: usize>(
    output: Seq<[u8; W]>,
    g: Fp8Geometry,
    chunk_rows: int,
    chunk: int,
)
    requires
        describes(g),
        1 <= chunk_rows,
        output.len() == g.rows * g.columns,
        0 <= chunk,
        chunk * chunk_rows < g.rows,
    ensures
        ({
            let first = chunk * chunk_rows;
            let part = chunk_of(output, chunk, chunk_rows * g.columns);
            let count = if g.rows - first < chunk_rows { g.rows - first } else { chunk_rows };
            &&& 0 <= first
            &&& part.len() as int == count * g.columns
            &&& part.len() as int % (g.columns as int) == 0
            &&& part.len() as int / (g.columns as int) == count
            &&& chunk * (chunk_rows * g.columns) == first * g.columns
            &&& forall|index: int| 0 <= index < part.len() ==>
                #[trigger] part[index] == output[first * g.columns + index]
        }),
{
    let columns = g.columns as int;
    let first = chunk * chunk_rows;
    let count = if g.rows - first < chunk_rows { g.rows - first } else { chunk_rows };
    assert(chunk * (chunk_rows * columns) == first * columns) by (nonlinear_arith)
        requires first == chunk * chunk_rows;
    assert(0 <= first) by (nonlinear_arith)
        requires first == chunk * chunk_rows, 0 <= chunk, 1 <= chunk_rows;
    assert(0 <= first * columns) by (nonlinear_arith) requires 0 <= first, columns >= 1;
    assert(first * columns + chunk_rows * columns == (first + chunk_rows) * columns)
        by (nonlinear_arith);
    assert(first * columns + count * columns == (first + count) * columns) by (nonlinear_arith);
    if g.rows - first < chunk_rows {
        assert((first + chunk_rows) * columns > g.rows * columns) by (nonlinear_arith)
            requires first + chunk_rows > g.rows, columns >= 1;
    } else {
        assert((first + chunk_rows) * columns <= g.rows * columns) by (nonlinear_arith)
            requires first + chunk_rows <= g.rows, columns >= 1;
    }
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        count * columns, columns, count, 0);
}

/// Chunks that are decoded from their own first rows on form the decoded matrix.
///
/// Row `r` lies in chunk `r / chunk_rows`, whose first row is `(r / chunk_rows) * chunk_rows`.
/// The chunks are disjoint and cover the output, so every weight is written exactly once.
pub(crate) proof fn lemma_decoded_chunks_form_the_matrix<const W: usize, F: Fn(u32) -> [u8; W]>(
    output: Seq<[u8; W]>,
    codes: Seq<u8>,
    scales: Seq<u32>,
    g: Fp8Geometry,
    encode: F,
    chunk_rows: int,
)
    requires
        payloads_fit(codes, scales, g),
        1 <= chunk_rows,
        output.len() == g.rows * g.columns,
        forall|chunk: int| 0 <= chunk && chunk * chunk_rows < g.rows ==> ({
            let part = #[trigger] chunk_of(output, chunk, chunk_rows * g.columns);
            holds_rows(part, codes, scales, g, encode, chunk * chunk_rows,
                chunk * chunk_rows + part.len() as int / (g.columns as int))
        }),
    ensures
        holds_rows(output, codes, scales, g, encode, 0, g.rows as int),
{
    let columns = g.columns as int;
    assert forall|row: int, column: int| 0 <= row < g.rows && 0 <= column < columns implies
        #[trigger] is_decoded(output, codes, scales, g, encode, 0, row, column)
    by {
        let chunk = row / chunk_rows;
        let first = chunk * chunk_rows;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row, chunk_rows);
        assert(first == chunk_rows * chunk) by (nonlinear_arith)
            requires first == chunk * chunk_rows;
        assert(0 <= chunk) by (nonlinear_arith)
            requires
                row == chunk_rows * chunk + row % chunk_rows,
                0 <= row,
                row % chunk_rows < chunk_rows,
                1 <= chunk_rows;
        lemma_chunk_has_whole_rows(output, g, chunk_rows, chunk);
        let part = chunk_of(output, chunk, chunk_rows * g.columns);
        let count = part.len() as int / columns;
        let index = (row - first) * columns + column;
        lemma_line_in_matrix(count, columns, row - first, column + 1);
        assert(first * columns + index == row * columns + column) by (nonlinear_arith)
            requires index == (row - first) * columns + column;
        assert(part[index] == output[first * columns + index]);
        assert(is_decoded(part, codes, scales, g, encode, first, row, column));
    }
}

} // verus!

/// Returns whether the payloads and the output have the lengths of the geometry.
///
/// Verified: `true` exactly when there is one code and one output entry for every weight and
/// one scale for every block.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(matches =>
    requires
        describes(geometry),
    ensures
        matches == (codes == geometry.rows * geometry.columns
            && scales == geometry.grid_rows * geometry.grid_columns
            && output == geometry.rows * geometry.columns),
))]
fn payload_matches(geometry: Fp8Geometry, codes: usize, scales: usize, output: usize) -> bool {
    codes == geometry.values() && scales == geometry.scale_count() && output == geometry.values()
}

/// Returns the row and the column of a position in a row-major matrix.
///
/// Verified: the position is `row · columns + column`, with a column inside of the row.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(place =>
    requires
        columns >= 1,
    ensures
        place.0 * columns + place.1 == index,
        place.1 < columns,
))]
const fn matrix_position(index: usize, columns: usize) -> (usize, usize) {
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(index as int, columns as int);
        assert((index / columns) * columns == columns * (index / columns)) by (nonlinear_arith);
    }
    (index / columns, index % columns)
}

/// Why the payloads of an FP8 matrix cannot be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fp8Fault {
    /// A payload or the output does not have the length that belongs to the shapes.
    Length,
    /// The scale in this row and column of the grid cannot be used.
    Scale {
        /// Row of the grid.
        row: usize,
        /// Column of the grid.
        column: usize,
        /// The broken rule.
        fault: ScaleFault,
    },
    /// The code in this row and column of the matrix is NaN.
    Code {
        /// Row of the matrix.
        row: usize,
        /// Column of the matrix.
        column: usize,
    },
}

impl core::fmt::Display for Fp8Fault {
    /// Names the entry and the broken rule.
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Length => {
                formatter.write_str("the FP8 payloads do not have their shapes' lengths")
            }
            Self::Scale { row, column, fault } => {
                write!(formatter, "the scale of block [{row}, {column}] {fault}")
            }
            Self::Code { row, column } => {
                write!(formatter, "the FP8 code at [{row}, {column}] is NaN")
            }
        }
    }
}

/// Decodes a matrix of FP8 codes, on several threads when it is large.
///
/// `scales` holds the F32 patterns of the grid in row-major order, and `encode` maps an F32
/// pattern to the bytes of the target dtype. The output has one entry per weight in the
/// matrix's own row-major order.
///
/// The checks and loops are verified; this function only connects them. It cuts the output
/// with `chunks_mut` into the chunks of [`decode_partition`]. The threads take the chunks one
/// after another from a shared list, so a fast thread takes more of them. If the system cannot
/// start another thread, the ones that run take its chunks.
///
/// # Errors
///
/// Returns the first unusable scale, or else the first NaN code. The content of the output is
/// then unspecified. [`Fp8Fault::Length`] stands for slices that do not fit the geometry.
pub(crate) fn decode<const W: usize>(
    codes: &[u8],
    scales: &[u32],
    geometry: Fp8Geometry,
    encode: impl Fn(u32) -> [u8; W] + Copy + Send + Sync,
    output: &mut [[u8; W]],
) -> Result<(), Fp8Fault> {
    if !payload_matches(geometry, codes.len(), scales.len(), output.len()) {
        return Err(Fp8Fault::Length);
    }
    if let Some((index, fault)) = first_scale_fault(scales) {
        let (row, column) = matrix_position(index, geometry.grid_columns);
        return Err(Fp8Fault::Scale { row, column, fault });
    }
    // The partition stays on one thread below the threshold, so skip the system query there.
    let available = if geometry.values() < PARALLEL_MIN_VALUES {
        1
    } else {
        std::thread::available_parallelism().map_or(1, usize::from)
    };
    let partition = decode_partition(geometry, available);
    let chunks = Mutex::new(output.chunks_mut(partition.chunk_values).enumerate());
    // Decodes chunks until none is left, and returns the first NaN code of those it took.
    let work = || {
        let mut first = None;
        loop {
            // The lock is released before the chunk is decoded.
            let next = chunks.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some((chunk, part)) = next else {
                return first;
            };
            let first_row = chunk * partition.chunk_rows;
            let found = decode_rows(codes, scales, geometry, first_row, encode, part);
            first = first.into_iter().chain(found).min();
        }
    };
    let first = std::thread::scope(|scope| {
        let helpers: Vec<_> = (1..partition.threads)
            .map_while(|_| std::thread::Builder::new().spawn_scoped(scope, work).ok())
            .collect();
        let own = work();
        helpers
            .into_iter()
            .filter_map(|helper| {
                helper
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .chain(own)
            .min()
    });
    match first {
        None => Ok(()),
        Some(index) => {
            let (row, column) = matrix_position(index, geometry.columns);
            Err(Fp8Fault::Code { row, column })
        }
    }
}

#[cfg(test)]
#[path = "fp8_tests.rs"]
mod tests;
