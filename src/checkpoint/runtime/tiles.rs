//! Work partition of the loader's cache-tiled, multi-threaded matrix transpose.
//!
//! Transposing a row-major `[rows, columns]` source writes target row `c` (of
//! length `rows`) from source column `c`. Target rows are independent, so the
//! work is cut along the column axis at two granularities:
//!
//! - a *block* is `b = min(columns, TILE_EDGE)` consecutive columns, the unit
//!   of the cache tile walked by one inner loop;
//! - a *band* is `w` consecutive columns handled by one thread. Every band but
//!   the last holds whole blocks, so the threaded walk visits exactly the tiles
//!   of the serial walk.
//!
//! [`transpose_plan`] chooses `t` threads (one below `PARALLEL_MIN_SCALARS`
//! scalars, where start-up would dominate, otherwise at most the available
//! parallelism and at most one per block), then `w = ⌈⌈columns / b⌉ / t⌉ · b`,
//! capped at `columns`, and `n = ⌈columns / w⌉` bands.
//!
//! # Verified planning
//!
//! Verus checks [`transpose_plan`] in place through `verus/perf.rs` (see
//! `verus/README.md`). For every admissible geometry the proofs establish that
//! the plan equals the formulas above exactly (`t`, `w`, and `n` are pinned, so
//! a plan that silently stayed on one thread would fail verification); that
//! its arithmetic cannot overflow; that `1 <= w <= columns` and `w` is a whole
//! number of blocks unless it is the entire width; that the `n` bands cover the
//! columns exactly, `(n - 1) · w < columns <= n · w`, so every band is nonempty
//! and every column lies in exactly one band; that `n <= t <= available`, so
//! no more threads run than requested; and that one band's target slice,
//! `rows · w` scalars, never exceeds the `rows · columns` scalars of the whole
//! matrix.
//!
//! # Verified walk
//!
//! The copy walks the plan in five nested loops: bands of `w` target rows, blocks of
//! `b` target rows, tiles of `TILE_EDGE` source rows, the target rows of the block, and
//! the source rows of the tile. The proofs model one step of these loops by its five
//! counters (`Visit`). In this model exactly one step reads each scalar `(r, c)` of the
//! source (`lemma_every_scalar_is_visited_once`), and that step writes target element
//! `c · rows + r` (`lemma_visits_transpose`). So every target element is written exactly
//! once, no two threads share one, and the result does not depend on the thread count.
//!
//! That the copy, which takes its slices with `chunks_mut` and `chunks_exact`, follows the
//! model is covered by tests: exact-permutation property tests on small shapes, and element-wise
//! checks of a ragged `[1031, 1037]` matrix with injected parallelism budgets
//! of 1, 2, 3, 7, 14 and 64 threads, for identity and dtype-converting copies.
//!
//! The module depends only on the shared, verified
//! [`ceil_div_usize`], with no
//! Burn or allocator dependencies, so that Verus can check it in place.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::division::ceil_div_usize;
#[cfg(verus_keep_ghost)]
use crate::division::ceiling;

/// Maximum tile edge in scalars, independent of byte width.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const TILE_EDGE: usize = 32;

/// Smallest matrix, in scalars, whose transpose is split across threads.
///
/// Below one mebi-scalar (4 MiB of F32) the copy takes well under a millisecond
/// and thread start-up would dominate; above it the work is memory-bound and
/// scales with the number of cores feeding the memory system.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const PARALLEL_MIN_SCALARS: usize = 1 << 20;

/// How one transpose is split into cache blocks and per-thread column bands.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TransposePlan {
    /// Columns per cache block, `min(columns, TILE_EDGE)`.
    pub(crate) block_columns: usize,
    /// Columns per thread band; a whole number of blocks unless it is every column.
    pub(crate) band_columns: usize,
    /// Number of bands, `⌈columns / band_columns⌉`.
    pub(crate) bands: usize,
    /// Threads to run the bands on; one means the caller's thread alone.
    pub(crate) threads: usize,
}

/// Plans the blocks, bands, and threads of one `[rows, columns]` transpose.
///
/// `available` is the parallelism the caller may use (for example
/// [`std::thread::available_parallelism`]). See the module documentation for
/// the formulas and the verified guarantees.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(plan =>
    requires
        rows >= 1,
        columns >= 1,
        available >= 1,
        rows * columns <= usize::MAX,
    ensures
        plan.block_columns == (if columns < TILE_EDGE { columns } else { TILE_EDGE }),
        plan.threads == (if rows * columns < PARALLEL_MIN_SCALARS {
            1
        } else if available < ceiling(columns as int, plan.block_columns as int) {
            available as int
        } else {
            ceiling(columns as int, plan.block_columns as int)
        }),
        plan.band_columns == (if ceiling(
            ceiling(columns as int, plan.block_columns as int),
            plan.threads as int,
        ) >= ceiling(columns as int, plan.block_columns as int) {
            columns as int
        } else {
            ceiling(ceiling(columns as int, plan.block_columns as int), plan.threads as int)
                * plan.block_columns
        }),
        plan.bands == ceiling(columns as int, plan.band_columns as int),
        1 <= plan.band_columns <= columns,
        plan.band_columns == columns || plan.band_columns % plan.block_columns == 0,
        1 <= plan.bands,
        plan.bands <= plan.threads,
        plan.threads <= available,
        rows * columns < PARALLEL_MIN_SCALARS ==> plan.threads == 1,
        (plan.bands - 1) * plan.band_columns < columns,
        columns <= plan.bands * plan.band_columns,
        rows * plan.band_columns <= rows * columns,
))]
pub(crate) fn transpose_plan(rows: usize, columns: usize, available: usize) -> TransposePlan {
    let block_columns = if columns < TILE_EDGE {
        columns
    } else {
        TILE_EDGE
    };
    let blocks = ceil_div_usize(columns, block_columns);
    let threads = if rows * columns < PARALLEL_MIN_SCALARS {
        1
    } else if available < blocks {
        available
    } else {
        blocks
    };
    let blocks_per_band = ceil_div_usize(blocks, threads);
    #[cfg(verus_keep_ghost)]
    proof! {
        band_width_bounds(columns, block_columns, blocks, threads, blocks_per_band);
    }
    let band_columns = if blocks_per_band >= blocks {
        columns
    } else {
        blocks_per_band * block_columns
    };
    let bands = ceil_div_usize(columns, band_columns);
    #[cfg(verus_keep_ghost)]
    proof! {
        band_count_bounds(rows, columns, band_columns, bands, threads, blocks_per_band >= blocks);
    }
    TransposePlan {
        block_columns,
        band_columns,
        bands,
        threads,
    }
}

/// One write of the tiled walk, named by the counters of its nested loops.
#[cfg(verus_keep_ghost)]
#[verus_verify]
pub(crate) struct Visit {
    /// Band of target rows, one per thread.
    pub(crate) band: int,
    /// Block of target rows within the band.
    pub(crate) block: int,
    /// Target row within the block.
    pub(crate) local: int,
    /// Tile of source rows.
    pub(crate) tile: int,
    /// Source row within the tile.
    pub(crate) offset: int,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Bounds the band width: whole blocks strictly inside the width, without overflow.
proof fn band_width_bounds(
    columns: usize,
    block_columns: usize,
    blocks: usize,
    threads: usize,
    blocks_per_band: usize,
)
    requires
        block_columns >= 1,
        threads >= 1,
        columns <= blocks * block_columns,
        blocks == 0 || (blocks - 1) * block_columns < columns,
        blocks <= blocks_per_band * threads,
    ensures
        (blocks_per_band * block_columns) % (block_columns as int) == 0,
        blocks_per_band < blocks ==> blocks_per_band * block_columns < columns,
        blocks_per_band < blocks ==> blocks_per_band * block_columns >= 1,
        blocks_per_band < blocks ==> columns <= threads * (blocks_per_band * block_columns),
{
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(
        blocks_per_band as int,
        block_columns as int,
    );
    if blocks_per_band < blocks {
        assert(columns <= threads * (blocks_per_band * block_columns)) by (nonlinear_arith)
            requires
                columns <= blocks * block_columns,
                blocks <= blocks_per_band * threads,
                block_columns >= 1,
        ;
        assert(blocks_per_band * block_columns <= (blocks - 1) * block_columns)
            by (nonlinear_arith)
            requires
                blocks_per_band <= blocks - 1,
                block_columns >= 1,
        ;
        assert(blocks_per_band >= 1) by (nonlinear_arith)
            requires
                blocks <= blocks_per_band * threads,
                blocks_per_band < blocks,
        ;
        assert(blocks_per_band * block_columns >= 1) by (nonlinear_arith)
            requires
                blocks_per_band >= 1,
                block_columns >= 1,
        ;
    }
}

/// Bounds the band count by the thread count and one band's slice by the matrix.
proof fn band_count_bounds(
    rows: usize,
    columns: usize,
    band_columns: usize,
    bands: usize,
    threads: usize,
    single_band: bool,
)
    requires
        rows >= 1,
        1 <= band_columns <= columns,
        threads >= 1,
        columns <= bands * band_columns,
        bands == 0 || (bands - 1) * band_columns < columns,
        single_band ==> band_columns == columns,
        !single_band ==> columns <= threads * band_columns,
    ensures
        bands <= threads,
        rows * band_columns <= rows * columns,
{
    if single_band {
        assert(bands <= 1) by (nonlinear_arith)
            requires
                bands == 0 || (bands - 1) * band_columns < columns,
                band_columns == columns,
        ;
    } else {
        assert(bands <= threads) by (nonlinear_arith)
            requires
                bands == 0 || (bands - 1) * band_columns < columns,
                columns <= threads * band_columns,
                band_columns >= 1,
        ;
    }
    assert(rows * band_columns <= rows * columns) by (nonlinear_arith)
        requires
            band_columns <= columns,
    ;
}

/// Specification: the source column, and so the target row, that a visit reads.
pub(crate) open spec fn visited_column(plan: TransposePlan, visit: Visit) -> int {
    visit.band * plan.band_columns + visit.block * plan.block_columns + visit.local
}

/// Specification: the source row that a visit reads.
pub(crate) open spec fn visited_row(visit: Visit) -> int {
    visit.tile * TILE_EDGE + visit.offset
}

/// Specification: the target element that a visit writes.
///
/// A band is a chunk of `rows · w` target elements, a block a chunk of `rows · b` elements
/// of the band, and a target row a chunk of `rows` elements of the block.
pub(crate) open spec fn written_element(plan: TransposePlan, rows: int, visit: Visit) -> int {
    visit.band * (rows * plan.band_columns) + visit.block * (rows * plan.block_columns)
        + visit.local * rows + visited_row(visit)
}

/// Specification: the loops of the walk reach a visit.
///
/// The last band, block, and tile may be shorter than the others.
pub(crate) open spec fn reached(
    plan: TransposePlan,
    rows: int,
    columns: int,
    visit: Visit,
) -> bool {
    &&& 0 <= visit.band < plan.bands
    &&& 0 <= visit.block && 0 <= visit.local < plan.block_columns
    &&& visit.block * plan.block_columns + visit.local < plan.band_columns
    &&& visited_column(plan, visit) < columns
    &&& 0 <= visit.tile && 0 <= visit.offset < TILE_EDGE
    &&& visited_row(visit) < rows
}

/// A visit reads source `(row, column)` and writes target `(column, row)`.
pub(crate) proof fn lemma_visits_transpose(plan: TransposePlan, rows: int, visit: Visit)
    ensures
        written_element(plan, rows, visit)
            == visited_column(plan, visit) * rows + visited_row(visit),
{
    assert(visit.band * (rows * plan.band_columns) + visit.block * (rows * plan.block_columns)
        + visit.local * rows == (visit.band * plan.band_columns
        + visit.block * plan.block_columns + visit.local) * rows) by (nonlinear_arith);
}

/// Splitting a number into a multiple of `size` and a rest below it is unique.
proof fn lemma_split_is_unique(value: int, size: int, count: int, rest: int)
    requires
        size > 0,
        value == count * size + rest,
        0 <= rest < size,
    ensures
        count == value / size,
        rest == value % size,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(value, size, count, rest);
}

/// The walk of a planned transpose visits every source scalar exactly once.
///
/// Returns the one visit for `(row, column)`. Different scalars therefore go to different
/// target elements, no element is left unwritten, and the number of threads only decides who
/// writes it. The premises on `plan` are postconditions of [`transpose_plan`].
pub(crate) proof fn lemma_every_scalar_is_visited_once(
    plan: TransposePlan,
    rows: int,
    columns: int,
    row: int,
    column: int,
) -> (visit: Visit)
    requires
        plan.block_columns >= 1,
        plan.band_columns >= 1,
        plan.bands == ceiling(columns, plan.band_columns as int),
        0 <= row < rows,
        0 <= column < columns,
    ensures
        reached(plan, rows, columns, visit),
        visited_row(visit) == row,
        visited_column(plan, visit) == column,
        forall|other: Visit| #[trigger] reached(plan, rows, columns, other)
            && visited_row(other) == row && visited_column(plan, other) == column
            ==> other == visit,
{
    let band_columns = plan.band_columns as int;
    let block_columns = plan.block_columns as int;
    let within = column % band_columns;
    let visit = Visit {
        band: column / band_columns,
        block: within / block_columns,
        local: within % block_columns,
        tile: row / TILE_EDGE as int,
        offset: row % TILE_EDGE as int,
    };
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(column, band_columns);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(within, block_columns);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(row, TILE_EDGE as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(column, band_columns);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(within, block_columns);
    assert(visit.band * band_columns == band_columns * visit.band) by (nonlinear_arith);
    assert(visit.block * block_columns == block_columns * visit.block) by (nonlinear_arith);
    crate::division::lemma_ceiling_bounds(columns, band_columns);
    assert(visit.band < plan.bands) by (nonlinear_arith)
        requires
            visit.band * band_columns <= column,
            column < columns,
            columns <= plan.bands * band_columns,
            band_columns >= 1,
    ;
    assert forall|other: Visit| #[trigger] reached(plan, rows, columns, other)
        && visited_row(other) == row && visited_column(plan, other) == column
        implies other == visit by {
        let other_within = other.block * block_columns + other.local;
        assert(0 <= other_within) by (nonlinear_arith)
            requires
                other_within == other.block * block_columns + other.local,
                0 <= other.block,
                0 <= other.local,
                block_columns >= 1,
        ;
        lemma_split_is_unique(column, band_columns, other.band, other_within);
        lemma_split_is_unique(within, block_columns, other.block, other.local);
        lemma_split_is_unique(row, TILE_EDGE as int, other.tile, other.offset);
    }
    visit
}

} // verus!

#[cfg(test)]
#[path = "tiles_tests.rs"]
mod tests;
