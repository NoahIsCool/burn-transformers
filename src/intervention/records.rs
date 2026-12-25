//! What a sequence has in its cache, and which column every cached token came from.
//!
//! A cached attention key is stored by *cache position*, the number of tokens
//! before it in its row. Padding occupies columns of the text but no cache
//! positions, so position `p` of row `b` may hold the token of a later column
//! `column(b, p) >= p`. [`SequenceRecords`] keeps that column for every token that
//! the passes of a sequence add, checks that each pass continues where the last
//! one ended, and lists the columns as one table for the device:
//!
//! ```text
//! table[b · width + p] = column(b, p)           for the cached tokens of row `b`
//!                      = next + (p − known(b))  a prediction for the tokens to come
//! ```
//!
//! The module holds only integer logic, free of Burn types, so that Verus checks
//! these exact bodies through `verus/experiment.rs` (see `verus/README.md`).
//!
//! # Verified properties
//!
//! - [`SequenceRecords::begin`] accepts a pass exactly when it fits the plan, has the rows
//!   of the sequence, and finds in the cache as many tokens of every row as are on record;
//!   a refusal names the first reason and changes nothing. An accepted pass appends the
//!   columns of its tokens, in order, to the row that they belong to.
//! - Columns therefore increase strictly in every row and lie before the end of the last
//!   pass, so a column is the address of at most one key.
//! - [`SequenceRecords::table`] lists the column of every cached token. As long as
//!   [`SequenceRecords::still_lists`] accepts it after each pass, an earlier table remains
//!   right for the longer cache (`lemma_accepted_table_stays_right`).
//! - [`SequenceRecords::is_shifted`] tells exactly whether some position differs from its
//!   column, which is when hooks need the table at all.

use super::slots::SlotGrid;

#[cfg(verus_keep_ghost)]
use super::slots::{lemma_row_lies_inside, row_in_order, slot_columns, slots_in_order};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// The sequence columns of one row's cached tokens, oldest first.
///
/// Entry `p` is the column whose token has cache position `p`. The columns
/// increase strictly, because every pass appends later columns than the previous
/// one, in order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
struct RowColumns {
    /// Column of every cache position.
    columns: Vec<usize>,
    /// Whether an entry differs from its cache position.
    shifted: bool,
}

impl RowColumns {
    /// Returns the number of cached tokens.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(count =>
        ensures
            count == self.recorded().len(),
    ))]
    fn len(&self) -> usize {
        self.columns.len()
    }

    /// Returns the column of the newest token.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(last =>
        ensures
            last == if self.recorded().len() == 0 { None } else { Some(self.recorded().last()) },
    ))]
    fn last(&self) -> Option<usize> {
        if self.columns.is_empty() {
            None
        } else {
            Some(self.columns[self.columns.len() - 1])
        }
    }

    /// Whether some token's cache position is not its column.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(shifted =>
        requires
            self.flag_is_exact(),
        ensures
            shifted == some_entry_shifted(self.recorded()),
    ))]
    fn is_shifted(&self) -> bool {
        self.shifted
    }

    /// Records a token of `column` at the next cache position.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(ensures
            final(self).recorded() == old(self).recorded().push(column),
            old(self).flag_is_exact() ==> final(self).flag_is_exact(),
    ))]
    fn push(&mut self, column: usize) {
        if column != self.columns.len() {
            self.shifted = true;
        }
        self.columns.push(column);
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_push_moves_flag(old(self).columns@, column);
        }
    }

    /// Records the tokens of columns `offset..offset + count`, one per column.
    ///
    /// The caller has checked that `offset + count` is representable.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(requires
            offset + count <= usize::MAX,
        ensures
            final(self).recorded()
                == old(self).recorded() + Seq::new(count as nat, |index: int| (offset + index) as usize),
            old(self).flag_is_exact() ==> final(self).flag_is_exact(),
    ))]
    fn extend_dense(&mut self, offset: usize, count: usize) {
        let mut index = 0;
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = self.recorded();
            let ghost exact = self.flag_is_exact();
        }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= index <= count,
                offset + count <= usize::MAX,
                self.recorded()
                    =~= before + Seq::new(index as nat, |index: int| (offset + index) as usize),
                exact ==> self.flag_is_exact(),
            decreases count - index,
        ))]
        while index < count {
            self.push(offset + index);
            index += 1;
        }
    }

    /// Records one token per occupied slot; a slot with column `c` holds sequence column `offset + c`.
    ///
    /// The slots of the row are `slots[first..first + count]`. The caller has
    /// checked their order and that the pass ends at a representable column.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(requires
            first + count <= slots.len(),
            forall|slot: int| 0 <= slot < count ==> (
                #[trigger] slots@[first + slot] matches Some(column)
                    ==> offset + column <= usize::MAX),
        ensures
            final(self).recorded() == old(self).recorded()
                + slot_columns(slots@, first as int, offset as int, count as int),
            old(self).flag_is_exact() ==> final(self).flag_is_exact(),
    ))]
    fn extend_slots(&mut self, offset: usize, slots: &[Option<usize>], first: usize, count: usize) {
        let mut index = 0;
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = self.recorded();
            let ghost exact = self.flag_is_exact();
        }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= index <= count,
                first + count <= slots.len(),
                forall|slot: int| 0 <= slot < count ==> (
                    #[trigger] slots@[first + slot] matches Some(column)
                        ==> offset + column <= usize::MAX),
                self.recorded()
                    =~= before + slot_columns(slots@, first as int, offset as int, index as int),
                exact ==> self.flag_is_exact(),
            decreases count - index,
        ))]
        while index < count {
            if let Some(column) = slots[first + index] {
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert(slots@[first + index as int] == Some(column));
                }
                self.push(offset + column);
            }
            index += 1;
        }
    }

    /// Records one token per `true` entry of `valid[first..first + count]`, whose entry `c` is column `c`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(requires
            first + count <= valid.len(),
        ensures
            final(self).recorded() == old(self).recorded()
                + valid_columns(valid@, first as int, count as int),
            old(self).flag_is_exact() ==> final(self).flag_is_exact(),
    ))]
    fn extend_valid(&mut self, valid: &[bool], first: usize, count: usize) {
        let mut index = 0;
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = self.recorded();
            let ghost exact = self.flag_is_exact();
        }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= index <= count,
                first + count <= valid.len(),
                self.recorded() =~= before + valid_columns(valid@, first as int, index as int),
                exact ==> self.flag_is_exact(),
            decreases count - index,
        ))]
        while index < count {
            if valid[first + index] {
                self.push(index);
            }
            index += 1;
        }
    }

    /// Whether `table[first + p]` is the recorded column for every cache position `p >= start`.
    ///
    /// The entries of this row are `table[first..first + width]`; a longer row
    /// does not agree.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(agrees =>
        requires
            first + width <= table.len(),
        ensures
            agrees <==> {
                &&& self.recorded().len() <= width
                &&& forall|position: int| start <= position < self.recorded().len()
                    ==> #[trigger] self.recorded()[position] == table@[first + position]
            },
    ))]
    fn agrees_from(&self, start: usize, table: &[usize], first: usize, width: usize) -> bool {
        if self.columns.len() > width {
            return false;
        }
        let mut index = start;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                start <= index,
                first + width <= table.len(),
                self.recorded().len() <= width,
                forall|position: int| start <= position < index && position < self.recorded().len()
                    ==> #[trigger] self.recorded()[position] == table@[first + position],
            decreases self.columns.len() - index,
        ))]
        while index < self.columns.len() {
            if self.columns[index] != table[first + index] {
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert(self.recorded()[index as int] != table@[first + index as int]);
                }
                return false;
            }
            index += 1;
        }
        true
    }

    /// Appends `width` table entries of this row: its records, then a prediction.
    ///
    /// The prediction assumes that the row continues with one token per column
    /// from column `next` on, as a generation does. `width` must not be smaller
    /// than the number of records. Predicted columns saturate at `usize::MAX`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(ensures
            final(table)@ == old(table)@
                + Seq::new(width as nat, |position: int| self.entry(next, position)),
    ))]
    fn write_table(&self, next: usize, width: usize, table: &mut Vec<usize>) {
        let known = self.columns.len();
        let mut position = 0;
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = table@;
        }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= position <= width,
                known == self.recorded().len(),
                table@ =~= before
                    + Seq::new(position as nat, |position: int| self.entry(next, position)),
            decreases width - position,
        ))]
        while position < width {
            table.push(if position < known {
                self.columns[position]
            } else {
                next.saturating_add(position - known)
            });
            position += 1;
        }
    }
}

/// Lists the column of every cache position below `width`, row by row.
///
/// The result is row-major `[rows, width]`. Entries beyond a row's cached tokens
/// predict that the row continues at column `next` with one token per column;
/// they are used only after [`SequenceRecords::still_lists`] has confirmed them.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(table =>
    ensures
        table.len() == rows.len() * width,
        forall|row: int, position: int| 0 <= row < rows.len() && 0 <= position < width
            ==> table@[row * width + position] == #[trigger] rows@[row].entry(next, position),
))]
fn column_table(rows: &[RowColumns], next: usize, width: usize) -> Vec<usize> {
    let mut table = Vec::new();
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= row <= rows.len(),
            table.len() == row * width,
            forall|earlier: int, position: int| 0 <= earlier < row && 0 <= position < width
                ==> table@[earlier * width + position]
                    == #[trigger] rows@[earlier].entry(next, position),
        decreases rows.len() - row,
    ))]
    while row < rows.len() {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = table@;
        }
        rows[row].write_table(next, width, &mut table);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert((row + 1) * width == row * width + width) by (nonlinear_arith);
            assert forall|earlier: int, position: int|
                0 <= earlier < row + 1 && 0 <= position < width
                implies table@[earlier * width + position]
                    == #[trigger] rows@[earlier].entry(next, position) by {
                if earlier < row {
                    assert(0 <= earlier * width + position < row * width) by (nonlinear_arith)
                        requires
                            0 <= earlier < row,
                            0 <= position < width,
                    ;
                    assert(table@[earlier * width + position]
                        == before[earlier * width + position]);
                } else {
                    assert(table@[before.len() + position] == rows@[row as int].entry(next, position));
                }
            }
        }
        row += 1;
    }
    table
}

/// Returns the records of a row without a token.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(row =>
    ensures
        row.recorded() == Seq::<usize>::empty(),
        row.flag_is_exact(),
))]
fn empty_row() -> RowColumns {
    RowColumns {
        columns: Vec::new(),
        shifted: false,
    }
}

/// Extent of a planned sequence, and the source column of every cached token.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SequenceRecords {
    /// Largest number of columns.
    limit: usize,
    /// First column that hooked passes process.
    start: usize,
    /// Columns before the executing or next pass.
    offset: usize,
    /// Records of every row; empty until the number of rows is known.
    rows: Vec<RowColumns>,
}

/// Why a pass cannot continue a sequence.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Mismatch {
    /// The pass would exceed the planned columns.
    Reach,
    /// The pass has no rows.
    NoRows,
    /// The pass has another number of rows than the sequence.
    Rows {
        /// Rows of the sequence.
        known: usize,
    },
    /// The cache holds another number of tokens than the passes of this sequence have written.
    Tokens {
        /// First row that differs.
        row: usize,
        /// Tokens of that row in the cache.
        cached: usize,
        /// Tokens of that row on record.
        known: usize,
    },
}

/// Opens the records of a sequence of at most `limit` columns whose first `cached` are in the cache.
///
/// `valid` is the row-major `[rows, cached]` mask of the cached columns, `true`
/// for a token; its length is a multiple of a positive `cached`. Without it
/// every row has a token in each of them, and the first pass tells the number of
/// rows. `None` means that more columns are cached than planned.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(records =>
    requires
        valid matches Some(valid) ==> cached > 0 && valid.len() % cached == 0,
    ensures
        records.is_none() == (cached > limit),
        records matches Some(records) ==> {
            &&& records.planned() == limit
            &&& records.first() == cached
            &&& records.reached() == cached
            &&& records.is_sound()
            &&& records.ends_by(cached as int)
            &&& valid.is_none() ==> records.row_count() == 0
            &&& valid matches Some(valid) ==> {
                &&& records.row_count() * cached == valid.len()
                &&& forall|row: int| 0 <= row < records.row_count() ==> #[trigger] records.row(row)
                    == valid_columns(valid@, row * cached, cached as int)
            }
        },
))]
pub(crate) fn open_records(
    limit: usize,
    cached: usize,
    valid: Option<&[bool]>,
) -> Option<SequenceRecords> {
    if cached > limit {
        return None;
    }
    let mut rows: Vec<RowColumns> = Vec::new();
    if let Some(valid) = valid {
        let count = valid.len() / cached;
        #[cfg(verus_keep_ghost)]
        proof! {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(valid.len() as int, cached as int);
            assert(cached * count == count * cached) by (nonlinear_arith);
        }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                rows.len() <= count,
                count * cached == valid.len(),
                forall|row: int| 0 <= row < rows.len() ==> {
                    &&& (#[trigger] rows@[row]).recorded()
                        == valid_columns(valid@, row * cached, cached as int)
                    &&& rows@[row].flag_is_exact()
                    &&& increases_below(rows@[row].recorded(), cached as int)
                },
            decreases count - rows.len(),
        ))]
        while rows.len() < count {
            let mut row = empty_row();
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_row_lies_inside(rows.len() as int, count as int, cached as int);
            }
            let first = rows.len() * cached;
            row.extend_valid(valid, first, cached);
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_valid_columns_increase(valid@, first as int, cached as int);
                assert(row.recorded() =~= valid_columns(valid@, first as int, cached as int));
            }
            rows.push(row);
        }
    }
    Some(SequenceRecords {
        limit,
        start: cached,
        offset: cached,
        rows,
    })
}

impl SequenceRecords {
    /// Returns the largest number of columns.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(limit =>
        ensures
            limit == self.planned(),
    ))]
    pub(crate) fn limit(&self) -> usize {
        self.limit
    }

    /// Returns the first column that hooked passes process.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(start =>
        ensures
            start == self.first(),
    ))]
    pub(crate) fn start(&self) -> usize {
        self.start
    }

    /// Returns the number of columns before the executing or next pass.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(offset =>
        ensures
            offset == self.reached(),
    ))]
    pub(crate) fn offset(&self) -> usize {
        self.offset
    }

    /// Returns the number of rows, or zero before the first pass has told it.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(count =>
        ensures
            count == self.row_count(),
    ))]
    pub(crate) fn rows(&self) -> usize {
        self.rows.len()
    }

    /// Checks that a pass continues this sequence, and records its tokens.
    ///
    /// `lengths` holds each row's number of tokens in the cache before the pass,
    /// which has `columns` input columns. `grid` lists its slots, or is `None`
    /// when every row has a token in each column. A refused pass changes nothing.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(mismatch =>
        requires
            old(self).is_sound(),
            old(self).ends_by(old(self).reached() as int),
            forall|row: int| 0 <= row < lengths.len()
                ==> #[trigger] grid_row_is_ordered(grid, columns as int, row),
        ensures
            match mismatch {
                None => {
                    &&& lengths.len() > 0
                    &&& old(self).reached() + columns <= old(self).planned()
                    &&& old(self).may_have_rows(lengths.len() as nat)
                    &&& final(self).planned() == old(self).planned()
                    &&& final(self).first() == old(self).first()
                    &&& final(self).reached() == old(self).reached()
                    &&& final(self).row_count() == lengths.len()
                    &&& forall|row: int| 0 <= row < lengths.len()
                        ==> #[trigger] lengths@[row] == old(self).known_row(row).len()
                    &&& forall|row: int| 0 <= row < lengths.len()
                        ==> #[trigger] final(self).row(row) == old(self).known_row(row)
                            + pass_columns(old(self).reached() as int, columns as int, grid, row)
                    &&& final(self).is_sound()
                    &&& final(self).ends_by(old(self).reached() + columns)
                },
                Some(mismatch) => {
                    &&& *final(self) == *old(self)
                    &&& match mismatch {
                        Mismatch::Reach => old(self).reached() + columns > old(self).planned(),
                        Mismatch::NoRows => lengths.len() == 0,
                        Mismatch::Rows { known } => {
                            &&& known == old(self).row_count()
                            &&& !old(self).may_have_rows(lengths.len() as nat)
                        },
                        Mismatch::Tokens { row, cached, known } => {
                            &&& old(self).may_have_rows(lengths.len() as nat)
                            &&& row < lengths.len()
                            &&& cached == lengths@[row as int]
                            &&& known == old(self).known_row(row as int).len()
                            &&& cached != known
                            &&& forall|earlier: int| 0 <= earlier < row
                                ==> #[trigger] lengths@[earlier] == old(self).known_row(earlier).len()
                        },
                    }
                },
            },
    ))]
    pub(crate) fn begin(
        &mut self,
        lengths: &[usize],
        columns: usize,
        grid: Option<&SlotGrid>,
    ) -> Option<Mismatch> {
        if columns > self.limit - self.offset {
            return Some(Mismatch::Reach);
        }
        if lengths.is_empty() {
            return Some(Mismatch::NoRows);
        }
        if !self.rows.is_empty() && self.rows.len() != lengths.len() {
            return Some(Mismatch::Rows {
                known: self.rows.len(),
            });
        }
        let mut row = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= row <= lengths.len(),
                *self == *old(self),
                self.may_have_rows(lengths.len() as nat),
                forall|earlier: int| 0 <= earlier < row
                    ==> #[trigger] lengths@[earlier] == self.known_row(earlier).len(),
            decreases lengths.len() - row,
        ))]
        while row < lengths.len() {
            let known = if self.rows.is_empty() {
                self.start
            } else {
                self.rows[row].len()
            };
            if lengths[row] != known {
                return Some(Mismatch::Tokens {
                    row,
                    cached: lengths[row],
                    known,
                });
            }
            row += 1;
        }
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost fresh = self.rows.len() == 0;
            assert forall|row: int| 0 <= row < self.rows.len() implies {
                &&& (#[trigger] self.rows@[row]).recorded() == old(self).known_row(row)
                &&& self.rows@[row].flag_is_exact()
                &&& increases_below(self.rows@[row].recorded(), self.offset as int)
            } by {
                assert(old(self).row_is_sound(row));
                assert(increases_below(old(self).row(row), self.offset as int));
            }
        }
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                self.rows.len() <= lengths.len(),
                fresh == (old(self).rows.len() == 0),
                !fresh ==> *self == *old(self) && self.rows.len() == lengths.len(),
                self.limit == old(self).limit,
                self.start == old(self).start,
                self.offset == old(self).offset,
                self.start <= self.offset,
                old(self).is_sound(),
                old(self).ends_by(self.offset as int),
                forall|row: int| 0 <= row < self.rows.len() ==> {
                    &&& (#[trigger] self.rows@[row]).recorded() == old(self).known_row(row)
                    &&& self.rows@[row].flag_is_exact()
                    &&& increases_below(self.rows@[row].recorded(), self.offset as int)
                },
            decreases lengths.len() - self.rows.len(),
        ))]
        while self.rows.len() < lengths.len() {
            // The first pass tells the number of rows; each has a token in every cached column.
            let mut cached = empty_row();
            cached.extend_dense(0, self.start);
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(cached.recorded() =~= old(self).known_row(self.rows.len() as int));
            }
            self.rows.push(cached);
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(old(self).may_have_rows(lengths.len() as nat));
        }
        let mut row = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= row <= lengths.len(),
                self.rows.len() == lengths.len(),
                self.limit == old(self).limit,
                self.start == old(self).start,
                self.offset == old(self).offset,
                self.start <= self.offset,
                self.offset + columns <= self.limit,
                forall|row: int| 0 <= row < lengths.len()
                    ==> #[trigger] grid_row_is_ordered(grid, columns as int, row),
                forall|earlier: int| 0 <= earlier < row ==> {
                    &&& (#[trigger] self.rows@[earlier]).recorded() == old(self).known_row(earlier)
                        + pass_columns(self.offset as int, columns as int, grid, earlier)
                    &&& self.rows@[earlier].flag_is_exact()
                    &&& increases_below(self.rows@[earlier].recorded(), self.offset + columns)
                },
                forall|later: int| row <= later < lengths.len() ==> {
                    &&& (#[trigger] self.rows@[later]).recorded() == old(self).known_row(later)
                    &&& self.rows@[later].flag_is_exact()
                    &&& increases_below(self.rows@[later].recorded(), self.offset as int)
                },
            decreases lengths.len() - row,
        ))]
        while row < self.rows.len() {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(grid_row_is_ordered(grid, columns as int, row as int));
                lemma_pass_extends_in_order(
                    self.rows@[row as int].recorded(),
                    self.offset as int,
                    columns as int,
                    grid,
                    row as int,
                );
            }
            match grid {
                Some(grid) => {
                    let (slots, per_row) = (grid.slots(), grid.per_row());
                    #[cfg(verus_keep_ghost)]
                    proof! {
                        lemma_row_lies_inside(row as int, row + 1, per_row as int);
                        assert(slots.len() == grid.held().len());
                    }
                    self.rows[row].extend_slots(self.offset, slots, row * per_row, per_row);
                }
                None => self.rows[row].extend_dense(self.offset, columns),
            }
            row += 1;
        }
        None
    }

    /// Moves past `columns` columns, those of a finished pass or skipped padding, if they stay inside the plan.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(advanced =>
        requires
            old(self).is_sound(),
        ensures
            advanced == (old(self).reached() + columns <= old(self).planned()),
            !advanced ==> *final(self) == *old(self),
            advanced ==> {
                &&& final(self).reached() == old(self).reached() + columns
                &&& final(self).planned() == old(self).planned()
                &&& final(self).first() == old(self).first()
                &&& final(self).row_count() == old(self).row_count()
                &&& forall|row: int| 0 <= row < old(self).row_count()
                    ==> #[trigger] final(self).row(row) == old(self).row(row)
                &&& final(self).is_sound()
                &&& old(self).ends_by(old(self).reached() + columns)
                    ==> final(self).ends_by(final(self).reached() as int)
                &&& old(self).ends_by(old(self).reached() as int)
                    ==> final(self).ends_by(final(self).reached() as int)
            },
    ))]
    pub(crate) fn advance(&mut self, columns: usize) -> bool {
        if columns > self.limit - self.offset {
            return false;
        }
        self.offset += columns;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|row: int| 0 <= row < self.row_count()
                implies #[trigger] self.row_is_sound(row) by {
                assert(old(self).row_is_sound(row));
            }
            assert forall|row: int| 0 <= row < self.row_count()
                && old(self).ends_by(old(self).reached() + columns)
                implies increases_below(#[trigger] self.row(row), self.offset as int) by {
                assert(increases_below(old(self).row(row), old(self).reached() + columns));
            }
            assert forall|row: int| 0 <= row < self.row_count()
                && old(self).ends_by(old(self).reached() as int)
                implies increases_below(#[trigger] self.row(row), self.offset as int) by {
                assert(increases_below(old(self).row(row), old(self).reached() as int));
            }
        }
        true
    }

    /// Whether some token's cache position is not its column.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(shifted =>
        requires
            self.is_sound(),
        ensures
            shifted == exists|row: int| 0 <= row < self.row_count()
                && #[trigger] some_entry_shifted(self.row(row)),
    ))]
    pub(crate) fn is_shifted(&self) -> bool {
        let mut row = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= row <= self.rows.len(),
                self.is_sound(),
                forall|earlier: int| 0 <= earlier < row
                    ==> !#[trigger] some_entry_shifted(self.row(earlier)),
            decreases self.rows.len() - row,
        ))]
        while row < self.rows.len() {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(self.row_is_sound(row as int));
            }
            if self.rows[row].is_shifted() {
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert(some_entry_shifted(self.row(row as int)));
                }
                return true;
            }
            row += 1;
        }
        false
    }

    /// Returns the largest number of tokens of any row.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(longest =>
        ensures
            forall|row: int| 0 <= row < self.row_count()
                ==> (#[trigger] self.row(row)).len() <= longest,
            longest > 0 ==> exists|row: int| 0 <= row < self.row_count()
                && (#[trigger] self.row(row)).len() == longest,
    ))]
    pub(crate) fn longest(&self) -> usize {
        let mut longest = 0;
        let mut row = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= row <= self.rows.len(),
                forall|earlier: int| 0 <= earlier < row
                    ==> (#[trigger] self.row(earlier)).len() <= longest,
                longest > 0 ==> exists|earlier: int| 0 <= earlier < row
                    && (#[trigger] self.row(earlier)).len() == longest,
            decreases self.rows.len() - row,
        ))]
        while row < self.rows.len() {
            let tokens = self.rows[row].len();
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(self.row(row as int).len() == tokens);
            }
            if tokens > longest {
                longest = tokens;
            }
            row += 1;
        }
        longest
    }

    /// Returns the first column after every recorded token.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(next =>
        requires
            self.is_sound(),
        ensures
            self.ends_by(next as int),
            next <= self.planned(),
    ))]
    fn next_column(&self) -> usize {
        let mut next = 0;
        let mut row = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= row <= self.rows.len(),
                next <= self.limit,
                self.is_sound(),
                forall|earlier: int| 0 <= earlier < row
                    ==> increases_below(#[trigger] self.row(earlier), next as int),
            decreases self.rows.len() - row,
        ))]
        while row < self.rows.len() {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(self.row_is_sound(row as int));
            }
            if let Some(last) = self.rows[row].last() {
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert(self.row(row as int).last() == last);
                    assert(last < self.limit);
                }
                if last >= next {
                    next = last + 1;
                }
            }
            row += 1;
        }
        next
    }

    /// Lists the column of every cache position below `width`, row by row.
    ///
    /// The result is row-major `[rows, width]`, and `width` is at least
    /// [`Self::longest`]. Entries beyond a row's tokens predict that every row
    /// goes on with one token per column after the last recorded one, as a
    /// generation does; [`Self::still_lists`] tells later whether they came true.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(table =>
        requires
            self.is_sound(),
            forall|row: int| 0 <= row < self.row_count()
                ==> (#[trigger] self.row(row)).len() <= width,
        ensures
            table.len() == self.row_count() * width,
            self.is_listed(table@, width as int),
    ))]
    pub(crate) fn table(&self, width: usize) -> Vec<usize> {
        let next = self.next_column();
        let table = column_table(self.rows.as_slice(), next, width);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|row: int, position: int|
                0 <= row < self.row_count() && 0 <= position < self.row(row).len()
                implies table@[row * width + position] == #[trigger] self.row(row)[position] by {
                assert(self.row(row).len() <= width);
                assert(table@[row * width + position]
                    == self.rows@[row].entry(next, position));
            }
        }
        table
    }

    /// Whether an earlier [`Self::table`] also lists the tokens recorded since then.
    ///
    /// `known[b]` is the number of tokens of row `b` for which `table` is right;
    /// only later ones are compared.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(lists =>
        requires
            known.len() == self.row_count(),
            table.len() == self.row_count() * width,
        ensures
            lists == forall|row: int| 0 <= row < self.row_count()
                ==> #[trigger] self.row_agrees(table@, width as int, row, known@[row] as int),
    ))]
    pub(crate) fn still_lists(&self, known: &[usize], table: &[usize], width: usize) -> bool {
        let mut row = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= row <= self.rows.len(),
                known.len() == self.rows.len(),
                table.len() == self.rows.len() * width,
                forall|earlier: int| 0 <= earlier < row ==> #[trigger] self.row_agrees(
                    table@,
                    width as int,
                    earlier,
                    known@[earlier] as int,
                ),
            decreases self.rows.len() - row,
        ))]
        while row < self.rows.len() {
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_row_lies_inside(row as int, self.rows.len() as int, width as int);
            }
            let agrees = self.rows[row].agrees_from(known[row], table, row * width, width);
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(agrees == self.row_agrees(
                    table@,
                    width as int,
                    row as int,
                    known@[row as int] as int,
                ));
            }
            if !agrees {
                return false;
            }
            row += 1;
        }
        true
    }
}

#[cfg(verus_keep_ghost)]
verus! {

impl RowColumns {
    /// Column of every cache position.
    closed spec fn recorded(&self) -> Seq<usize> {
        self.columns@
    }

    /// Whether the flag tells exactly if some entry differs from its cache position.
    closed spec fn flag_is_exact(&self) -> bool {
        self.shifted <==> some_entry_shifted(self.columns@)
    }

    /// Table entry of a cache position: the recorded column, or the prediction that the row
    /// goes on at column `next` with one token per column, saturating at `usize::MAX`.
    closed spec fn entry(&self, next: usize, position: int) -> usize {
        let known = self.columns@.len();
        if position < known {
            self.columns@[position]
        } else if next + (position - known) > usize::MAX {
            usize::MAX
        } else {
            (next + (position - known)) as usize
        }
    }
}

/// Whether some column differs from its position in the list.
pub(crate) open spec fn some_entry_shifted(columns: Seq<usize>) -> bool {
    exists|position: int| 0 <= position < columns.len() && #[trigger] columns[position] != position
}

/// Another column shifts the list exactly if the list was shifted or the column is.
pub(crate) proof fn lemma_push_moves_flag(columns: Seq<usize>, column: usize)
    ensures
        some_entry_shifted(columns.push(column))
            <==> some_entry_shifted(columns) || column != columns.len(),
{
    let longer = columns.push(column);
    if some_entry_shifted(columns) {
        let position = choose|position: int| 0 <= position < columns.len()
            && #[trigger] columns[position] != position;
        assert(longer[position] != position);
    }
    if column != columns.len() {
        assert(longer[columns.len() as int] != columns.len());
    }
    if some_entry_shifted(longer) {
        let position = choose|position: int| 0 <= position < longer.len()
            && #[trigger] longer[position] != position;
        if position < columns.len() {
            assert(columns[position] != position);
        }
    }
}

/// Whether the columns increase strictly and lie below `bound`.
pub(crate) open spec fn increases_below(columns: Seq<usize>, bound: int) -> bool {
    &&& forall|position: int| 0 <= position < columns.len()
        ==> #[trigger] columns[position] < bound
    &&& forall|position: int, later: int| 0 <= position < later < columns.len()
        ==> #[trigger] columns[position] < #[trigger] columns[later]
}

/// Columns of the `true` entries among the first `count` entries from `first` on.
pub(crate) open spec fn valid_columns(valid: Seq<bool>, first: int, count: int) -> Seq<usize>
    decreases count,
{
    if count <= 0 {
        Seq::empty()
    } else {
        let earlier = valid_columns(valid, first, count - 1);
        if valid[first + count - 1] { earlier.push((count - 1) as usize) } else { earlier }
    }
}

/// The columns of a mask increase strictly.
pub(crate) proof fn lemma_valid_columns_increase(valid: Seq<bool>, first: int, count: int)
    requires
        0 <= count <= usize::MAX,
    ensures
        increases_below(valid_columns(valid, first, count), count),
    decreases count,
{
    if count > 0 {
        lemma_valid_columns_increase(valid, first, count - 1);
    }
}

/// Sequence columns of the tokens that a pass at `offset` adds to row `row`.
pub(crate) open spec fn pass_columns(
    offset: int,
    columns: int,
    grid: Option<&SlotGrid>,
    row: int,
) -> Seq<usize> {
    match grid {
        Some(grid) => slot_columns(
            grid.held(),
            row * grid.width(),
            offset,
            grid.width() as int,
        ),
        None => Seq::new(columns as nat, |index: int| (offset + index) as usize),
    }
}

/// Whether the grid, if there is one, has a row `row` whose slots are in order.
pub(crate) open spec fn grid_row_is_ordered(
    grid: Option<&SlotGrid>,
    columns: int,
    row: int,
) -> bool {
    grid matches Some(grid) ==> {
        &&& (row + 1) * grid.width() <= grid.held().len()
        &&& row_in_order(grid.held(), grid.width() as int, columns, row)
    }
}

/// A pass whose slots are in order keeps the recorded columns strictly increasing.
///
/// `recorded` are the columns of earlier passes, all before this pass's `offset`.
pub(crate) proof fn lemma_slots_extend_in_order(
    recorded: Seq<usize>,
    slots: Seq<Option<usize>>,
    first: int,
    offset: int,
    columns: int,
    count: int,
)
    requires
        0 <= offset,
        0 <= columns,
        offset + columns <= usize::MAX,
        increases_below(recorded, offset),
        slots_in_order(slots, first, columns, count),
    ensures
        increases_below(recorded + slot_columns(slots, first, offset, count), offset + columns),
        forall|bound: int| 0 <= bound && (forall|slot: int| 0 <= slot < count
            ==> (#[trigger] slots[first + slot] matches Some(column) ==> column < bound))
            ==> #[trigger] increases_below(
                recorded + slot_columns(slots, first, offset, count),
                offset + bound,
            ),
    decreases count,
{
    let all = recorded + slot_columns(slots, first, offset, count);
    if count > 0 {
        lemma_slots_extend_in_order(recorded, slots, first, offset, columns, count - 1);
        let earlier = recorded + slot_columns(slots, first, offset, count - 1);
        let newest = slots[first + (count - 1)];
        if let Some(column) = newest {
            assert forall|slot: int| 0 <= slot < count - 1 implies (
                #[trigger] slots[first + slot] matches Some(other) ==> other < column) by {
                assert(slots[first + slot] matches Some(other) ==> {
                    slots[first + (count - 1)] matches Some(next) ==> other < next
                });
            }
            assert(increases_below(earlier, offset + column));
            assert(all =~= earlier.push((offset + column) as usize));
        } else {
            assert(all =~= earlier);
        }
    } else {
        assert(all =~= recorded);
    }
    assert(increases_below(all, offset + columns));
}

/// Every pass, with or without a grid, keeps the recorded columns strictly increasing.
pub(crate) proof fn lemma_pass_extends_in_order(
    recorded: Seq<usize>,
    offset: int,
    columns: int,
    grid: Option<&SlotGrid>,
    row: int,
)
    requires
        0 <= offset,
        0 <= columns,
        offset + columns <= usize::MAX,
        increases_below(recorded, offset),
        grid matches Some(grid) ==> row_in_order(
            grid.held(),
            grid.width() as int,
            columns,
            row,
        ),
    ensures
        increases_below(recorded + pass_columns(offset, columns, grid, row), offset + columns),
{
    if let Some(grid) = grid {
        lemma_slots_extend_in_order(
            recorded,
            grid.held(),
            row * grid.width(),
            offset,
            columns,
            grid.width() as int,
        );
    }
}

impl SequenceRecords {
    /// Largest number of columns.
    pub(crate) closed spec fn planned(&self) -> usize {
        self.limit
    }

    /// First column that hooked passes process.
    pub(crate) closed spec fn first(&self) -> usize {
        self.start
    }

    /// Columns before the executing or next pass.
    pub(crate) closed spec fn reached(&self) -> usize {
        self.offset
    }

    /// Number of rows on record.
    pub(crate) closed spec fn row_count(&self) -> nat {
        self.rows@.len()
    }

    /// Columns of the cached tokens of row `row`, oldest first.
    pub(crate) closed spec fn row(&self, row: int) -> Seq<usize> {
        self.rows@[row].recorded()
    }

    /// Whether row `row` has strictly increasing planned columns and an exact flag.
    pub(crate) closed spec fn row_is_sound(&self, row: int) -> bool {
        &&& self.rows@[row].flag_is_exact()
        &&& increases_below(self.row(row), self.limit as int)
    }

    /// What holds between and during all passes.
    pub(crate) closed spec fn is_sound(&self) -> bool {
        &&& self.start <= self.offset <= self.limit
        &&& forall|row: int| 0 <= row < self.row_count() ==> #[trigger] self.row_is_sound(row)
    }

    /// Whether every recorded column lies before `end`.
    pub(crate) open spec fn ends_by(&self, end: int) -> bool {
        forall|row: int| 0 <= row < self.row_count()
            ==> increases_below(#[trigger] self.row(row), end)
    }

    /// Whether a pass of `rows` rows can belong to the sequence.
    pub(crate) open spec fn may_have_rows(&self, rows: nat) -> bool {
        self.row_count() == 0 || self.row_count() == rows
    }

    /// Columns on record for a row, also before the first pass has told the number of rows.
    pub(crate) open spec fn known_row(&self, row: int) -> Seq<usize> {
        if self.row_count() == 0 {
            Seq::new(self.first() as nat, |index: int| index as usize)
        } else {
            self.row(row)
        }
    }

    /// Whether `table` gives the column of every cached token.
    pub(crate) open spec fn is_listed(&self, table: Seq<usize>, width: int) -> bool {
        &&& forall|row: int| 0 <= row < self.row_count()
            ==> (#[trigger] self.row(row)).len() <= width
        &&& forall|row: int, position: int|
            0 <= row < self.row_count() && 0 <= position < self.row(row).len()
                ==> table[row * width + position] == #[trigger] self.row(row)[position]
    }

    /// Whether `table` has room for a row and gives the columns of its tokens from `known` on.
    pub(crate) open spec fn row_agrees(
        &self,
        table: Seq<usize>,
        width: int,
        row: int,
        known: int,
    ) -> bool {
        &&& self.row(row).len() <= width
        &&& forall|position: int| known <= position < self.row(row).len()
            ==> #[trigger] self.row(row)[position] == table[row * width + position]
    }
}

/// A table that was right before a pass and is accepted after it lists the longer cache.
pub(crate) proof fn lemma_accepted_table_stays_right(
    before: SequenceRecords,
    after: SequenceRecords,
    known: Seq<usize>,
    table: Seq<usize>,
    width: int,
)
    requires
        before.is_listed(table, width),
        before.row_count() == after.row_count(),
        known.len() == after.row_count(),
        forall|row: int| 0 <= row < after.row_count() ==> {
            &&& #[trigger] known[row] == before.row(row).len()
            &&& before.row(row).is_prefix_of(after.row(row))
        },
        forall|row: int| 0 <= row < after.row_count()
            ==> #[trigger] after.row_agrees(table, width, row, known[row] as int),
    ensures
        after.is_listed(table, width),
{
    assert forall|row: int| 0 <= row < after.row_count()
        implies (#[trigger] after.row(row)).len() <= width by {
        assert(after.row_agrees(table, width, row, known[row] as int));
    }
    assert forall|row: int, position: int|
        0 <= row < after.row_count() && 0 <= position < after.row(row).len()
        implies table[row * width + position] == #[trigger] after.row(row)[position] by {
        assert(after.row_agrees(table, width, row, known[row] as int));
        if position < known[row] {
            assert(before.row(row)[position] == after.row(row)[position]);
        }
    }
}

} // verus!

#[cfg(test)]
#[path = "records_tests.rs"]
mod tests;
