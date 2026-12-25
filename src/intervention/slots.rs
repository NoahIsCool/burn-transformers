//! Execution slots of one cached pass: which input column each of them holds.
//!
//! Padding never enters a cache, so a model may skip input columns of a row or
//! compact a ragged batch into fewer *slots* than columns before it runs its
//! blocks. A pass describes that as a row-major grid,
//!
//! ```text
//! slots[row · per_row + s] = Some(c)   slot `s` of the row holds the token of input column `c`
//!                            None      the slot holds no token
//! ```
//!
//! and the hook engine converts between slots and columns
//! ([`PassLayout`](super::PassLayout)):
//!
//! ```text
//! expose   v[c]  = x[s]          for the slot `s` that holds column `c`, else zero
//! restore  x'[s] = v'[column(s)] for a slot with a token, else x[s]
//! ```
//!
//! This module holds the integer logic of that description, free of Burn types,
//! so that Verus checks these exact bodies through `verus/experiment.rs` (see
//! `verus/README.md`).
//!
//! # Verified properties
//!
//! - [`misplaced_slot`] finds the first slot that breaks the rule every grid must
//!   follow: the tokens of a row name strictly increasing columns of the pass.
//! - Under that rule a column has at most one slot, so `restore` undoes `expose`, an
//!   edit reaches exactly the token of its column, and no edit reaches padding
//!   (`lemma_restore_undoes_expose`, `lemma_edits_reach_their_tokens`).
//! - [`slot_grid`] accepts exactly the rectangular, nonempty grids that follow the rule,
//!   and drops a grid exactly when every slot holds the column of its own number.
//! - [`added_tokens`] counts exactly the tokens of a row, and [`token_slots`] lists
//!   exactly their slots, in the order of the text.
//! - [`length_after`] adds exactly the tokens of a row, [`longest_after`] is the maximum
//!   over the rows, and [`other_length`] finds the first row with another length.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Execution slots of a pass that skips or moves input columns.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verifier::allow(autoderive_clone_without_spec))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlotGrid {
    /// Row-major `[rows, per_row]` input column of every slot; `None` holds no token.
    slots: Vec<Option<usize>>,
    /// Slots of each row.
    per_row: usize,
    /// Whether every occupied slot `s` holds column `s`, so that nothing moves.
    in_place: bool,
}

impl SlotGrid {
    /// Returns the row-major `[rows, per_row]` input column of every slot.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(slots =>
        ensures
            slots@ == self.held(),
    ))]
    pub(crate) fn slots(&self) -> &[Option<usize>] {
        self.slots.as_slice()
    }

    /// Returns the number of slots per row.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(per_row =>
        ensures
            per_row == self.width(),
    ))]
    pub(crate) fn per_row(&self) -> usize {
        self.per_row
    }

    /// Whether every occupied slot `s` holds column `s`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(in_place =>
        ensures
            in_place == self.keeps_columns(),
    ))]
    pub(crate) fn is_in_place(&self) -> bool {
        self.in_place
    }
}

/// Why a grid of slots cannot describe a pass.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum GridFault {
    /// The grid has no slots, no rows, no input columns, or rows of different lengths.
    Shape,
    /// The tokens of a row do not name strictly increasing columns of the pass.
    Order {
        /// First row that breaks the rule.
        row: usize,
        /// First slot of that row that breaks it.
        slot: usize,
        /// Column that the slot names.
        column: usize,
    },
}

/// Checks a row-major `[rows, slots]` grid over `columns` input columns.
///
/// `Ok(None)` means that every slot holds the column of its own number, so that
/// the pass needs no grid. Rows are checked in order, and an error names the
/// first misplaced slot.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(grid =>
    ensures
        match grid {
            Err(GridFault::Shape) => !is_grid(slots@, rows as int, columns as int),
            Err(GridFault::Order { row, slot, column }) => {
                let per_row = slots@.len() / rows as nat;
                &&& is_grid(slots@, rows as int, columns as int)
                &&& row < rows
                &&& slot < per_row
                &&& slots@[row * per_row + slot] == Some(column)
                &&& forall|earlier: int| 0 <= earlier < row
                    ==> #[trigger] row_in_order(slots@, per_row as int, columns as int, earlier)
                &&& slots_in_order(slots@, row * per_row, columns as int, slot as int)
                &&& !slots_in_order(slots@, row * per_row, columns as int, slot + 1)
            },
            Ok(None) => {
                &&& is_grid(slots@, rows as int, columns as int)
                &&& slots@.len() == rows * columns
                &&& forall|index: int| 0 <= index < slots@.len()
                    ==> #[trigger] slots@[index] == Some((index % columns as int) as usize)
            },
            Ok(Some(grid)) => {
                &&& is_grid(slots@, rows as int, columns as int)
                &&& grid.held() == slots@
                &&& grid.width() == slots@.len() / rows as nat
                &&& slots@.len() == rows * grid.width()
                &&& forall|row: int| 0 <= row < rows
                    ==> #[trigger] row_in_order(slots@, grid.width() as int, columns as int, row)
                &&& grid.keeps_columns()
                    == (grid.width() == columns && nothing_moves(slots@, columns as int))
                &&& !(grid.keeps_columns() && every_slot_holds(slots@))
            },
        },
))]
pub(crate) fn slot_grid(
    columns: usize,
    slots: Vec<Option<usize>>,
    rows: usize,
) -> Result<Option<SlotGrid>, GridFault> {
    if rows == 0 || columns == 0 || slots.is_empty() || !slots.len().is_multiple_of(rows) {
        return Err(GridFault::Shape);
    }
    let per_row = slots.len() / rows;
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_grid_is_rectangular(slots@.len() as int, rows as int);
    }
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= row <= rows,
            slots.len() == rows * per_row,
            per_row == slots@.len() / rows as nat,
            is_grid(slots@, rows as int, columns as int),
            forall|earlier: int| 0 <= earlier < row
                ==> #[trigger] row_in_order(slots@, per_row as int, columns as int, earlier),
        decreases rows - row,
    ))]
    while row < rows {
        #[cfg(verus_keep_ghost)]
        proof! {
            lemma_row_lies_inside(row as int, rows as int, per_row as int);
        }
        let misplaced = misplaced_slot(slots.as_slice(), row * per_row, per_row, columns);
        if let Some((slot, column)) = misplaced {
            return Err(GridFault::Order { row, slot, column });
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(row_in_order(slots@, per_row as int, columns as int, row as int));
        }
        row += 1;
    }
    let in_place = per_row == columns && moves_nothing(slots.as_slice(), columns);
    if in_place && holds_everywhere(slots.as_slice()) {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|index: int| 0 <= index < slots@.len()
                implies #[trigger] slots@[index] == Some((index % columns as int) as usize) by {
                assert(slots@[index].is_some());
            }
        }
        return Ok(None);
    }
    Ok(Some(SlotGrid {
        slots,
        per_row,
        in_place,
    }))
}

/// Whether every occupied slot of a grid with `columns` slots per row holds the column of its number.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(still =>
    requires
        columns > 0,
    ensures
        still == nothing_moves(slots@, columns as int),
))]
fn moves_nothing(slots: &[Option<usize>], columns: usize) -> bool {
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= index <= slots.len(),
            columns > 0,
            forall|earlier: int| 0 <= earlier < index ==> (
                #[trigger] slots@[earlier] matches Some(column)
                    ==> column == earlier % columns as int),
        decreases slots.len() - index,
    ))]
    while index < slots.len() {
        if let Some(column) = slots[index] {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(slots@[index as int] == Some(column));
            }
            if column != index % columns {
                return false;
            }
        }
        index += 1;
    }
    true
}

/// Whether every slot holds a token.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(full =>
    ensures
        full == every_slot_holds(slots@),
))]
fn holds_everywhere(slots: &[Option<usize>]) -> bool {
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= index <= slots.len(),
            forall|earlier: int| 0 <= earlier < index ==> #[trigger] slots@[earlier] is Some,
        decreases slots.len() - index,
    ))]
    while index < slots.len() {
        if slots[index].is_none() {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(!(slots@[index as int] is Some));
            }
            return false;
        }
        index += 1;
    }
    true
}

/// Returns the first occupied slot whose column is outside the pass or not after the previous one, and that column.
///
/// The slots are `slots[first..first + count]`, and the result counts from
/// `first`. Cache positions follow slot order, so the occupied slots of a row
/// must name strictly increasing columns below `columns`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(misplaced =>
    requires
        first + count <= slots.len(),
    ensures
        match misplaced {
            Some((slot, column)) => {
                &&& slot < count
                &&& slots@[first + slot] == Some(column)
                &&& slots_in_order(slots@, first as int, columns as int, slot as int)
                &&& !slots_in_order(slots@, first as int, columns as int, slot + 1)
            },
            None => slots_in_order(slots@, first as int, columns as int, count as int),
        },
))]
fn misplaced_slot(
    slots: &[Option<usize>],
    first: usize,
    count: usize,
    columns: usize,
) -> Option<(usize, usize)> {
    let mut next = 0;
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= index <= count,
            first + count <= slots.len(),
            next <= columns,
            slots_in_order(slots@, first as int, columns as int, index as int),
            forall|slot: int| 0 <= slot < index
                ==> (#[trigger] slots@[first + slot] matches Some(column) ==> column < next),
            next > 0 ==> exists|slot: int| 0 <= slot < index
                && #[trigger] slots@[first + slot] == Some((next - 1) as usize),
        decreases count - index,
    ))]
    while index < count {
        if let Some(column) = slots[first + index] {
            if column < next || column >= columns {
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert(slots@[first + index as int] == Some(column));
                    if column < next {
                        let slot = choose|slot: int| 0 <= slot < index
                            && #[trigger] slots@[first + slot] == Some((next - 1) as usize);
                        assert(slots@[first + slot] == Some((next - 1) as usize));
                    }
                }
                return Some((index, column));
            }
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(slots@[first + index as int] == Some(column));
            }
            next = column + 1;
        }
        index += 1;
    }
    None
}

/// Counts the occupied slots among `slots[first..first + count]`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(occupied =>
    requires
        first + count <= slots.len(),
    ensures
        occupied == slot_columns(slots@, first as int, 0, count as int).len(),
        occupied <= count,
))]
fn occupied_slots(slots: &[Option<usize>], first: usize, count: usize) -> usize {
    let mut occupied = 0;
    let mut index = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= index <= count,
            first + count <= slots.len(),
            occupied == slot_columns(slots@, first as int, 0, index as int).len(),
            occupied <= index,
        decreases count - index,
    ))]
    while index < count {
        if slots[first + index].is_some() {
            occupied += 1;
        }
        index += 1;
    }
    occupied
}

/// Returns the number of tokens that the pass adds to a row.
///
/// A pass without a grid adds one token per column.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(added =>
    requires
        grid_has_row(grid, row as int),
    ensures
        added == tokens_added(columns, grid, row as int),
))]
pub(crate) fn added_tokens(columns: usize, grid: Option<&SlotGrid>, row: usize) -> usize {
    match grid {
        Some(grid) => {
            #[cfg(verus_keep_ghost)]
            proof! {
                lemma_row_lies_inside(row as int, row + 1, grid.per_row as int);
                assert(grid.slots.len() == grid.held().len());
            }
            occupied_slots(grid.slots.as_slice(), row * grid.per_row, grid.per_row)
        }
        None => columns,
    }
}

/// Lists the slots of a row that hold a token, in the order of the text.
///
/// The slots count from the start of the row. A pass without a grid has a token
/// in every column, whose slot has the same number.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(listed =>
    requires
        grid_has_row(grid, row as int),
    ensures
        listed.len() == tokens_added(columns, grid, row as int),
        lists_token_slots(listed@, columns, grid, row as int),
))]
pub(crate) fn token_slots(columns: usize, grid: Option<&SlotGrid>, row: usize) -> Vec<usize> {
    let per_row = match grid {
        Some(grid) => grid.per_row,
        None => columns,
    };
    let mut listed: Vec<usize> = Vec::new();
    let mut slot = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= slot <= per_row,
            per_row == slots_in_row(columns, grid),
            grid_has_row(grid, row as int),
            listed.len() == first_tokens(columns, grid, row as int, slot as int),
            forall|index: int| 0 <= index < listed.len() ==> #[trigger] listed@[index] < slot,
            forall|index: int, later: int| 0 <= index < later < listed.len()
                ==> #[trigger] listed@[index] < #[trigger] listed@[later],
            forall|index: int| 0 <= index < listed.len()
                ==> has_token(grid, row as int, #[trigger] listed@[index] as int),
            forall|earlier: int| 0 <= earlier < slot && #[trigger] has_token(grid, row as int, earlier)
                ==> exists|index: int| 0 <= index < listed.len()
                    && #[trigger] listed@[index] == earlier,
        decreases per_row - slot,
    ))]
    while slot < per_row {
        let occupied = match grid {
            Some(grid) => {
                #[cfg(verus_keep_ghost)]
                proof! {
                    lemma_row_lies_inside(row as int, row + 1, grid.per_row as int);
                    assert(grid.slots.len() == grid.held().len());
                }
                grid.slots[row * grid.per_row + slot].is_some()
            }
            None => true,
        };
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(occupied == has_token(grid, row as int, slot as int));
        }
        if occupied {
            #[cfg(verus_keep_ghost)]
            proof_decl! {
                let ghost earlier = listed@;
            }
            listed.push(slot);
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(listed@[earlier.len() as int] == slot);
                assert forall|place: int| 0 <= place < slot + 1
                    && #[trigger] has_token(grid, row as int, place) implies exists|index: int|
                    0 <= index < listed.len() && #[trigger] listed@[index] == place by {
                    if place < slot {
                        let index = choose|index: int| 0 <= index < earlier.len()
                            && #[trigger] earlier[index] == place;
                        assert(listed@[index] == place);
                    }
                }
            }
        }
        slot += 1;
    }
    listed
}

/// Returns the number of tokens a row has in the cache after the pass.
///
/// `length` is their number before it. The sum saturates at `usize::MAX`, which
/// no cache can hold.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(after =>
    requires
        grid_has_row(grid, row as int),
    ensures
        after == tokens_after(length, columns, grid, row as int),
))]
fn length_after(length: usize, columns: usize, grid: Option<&SlotGrid>, row: usize) -> usize {
    length.saturating_add(added_tokens(columns, grid, row))
}

/// Returns the largest number of tokens any row has in the cache after the pass.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(longest =>
    requires
        forall|row: int| 0 <= row < lengths.len() ==> #[trigger] grid_has_row(grid, row),
    ensures
        forall|row: int| 0 <= row < lengths.len()
            ==> #[trigger] tokens_after(lengths@[row], columns, grid, row) <= longest,
        longest > 0 ==> exists|row: int| 0 <= row < lengths.len()
            && #[trigger] tokens_after(lengths@[row], columns, grid, row) == longest,
))]
pub(crate) fn longest_after(lengths: &[usize], columns: usize, grid: Option<&SlotGrid>) -> usize {
    let mut longest = 0;
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= row <= lengths.len(),
            forall|row: int| 0 <= row < lengths.len() ==> #[trigger] grid_has_row(grid, row),
            forall|earlier: int| 0 <= earlier < row
                ==> #[trigger] tokens_after(lengths@[earlier], columns, grid, earlier) <= longest,
            longest > 0 ==> exists|earlier: int| 0 <= earlier < row
                && #[trigger] tokens_after(lengths@[earlier], columns, grid, earlier) == longest,
        decreases lengths.len() - row,
    ))]
    while row < lengths.len() {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(grid_has_row(grid, row as int));
        }
        let length = length_after(lengths[row], columns, grid, row);
        if length > longest {
            longest = length;
        }
        row += 1;
    }
    longest
}

/// Returns the first row that has another number of tokens than `expected` after the pass, and that number.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(other =>
    requires
        forall|row: int| 0 <= row < lengths.len() ==> #[trigger] grid_has_row(grid, row),
    ensures
        match other {
            Some((row, length)) => {
                &&& row < lengths.len()
                &&& length == tokens_after(lengths@[row as int], columns, grid, row as int)
                &&& length != expected
                &&& forall|earlier: int| 0 <= earlier < row
                    ==> #[trigger] tokens_after(lengths@[earlier], columns, grid, earlier) == expected
            },
            None => forall|row: int| 0 <= row < lengths.len()
                ==> #[trigger] tokens_after(lengths@[row], columns, grid, row) == expected,
        },
))]
pub(crate) fn other_length(
    lengths: &[usize],
    columns: usize,
    grid: Option<&SlotGrid>,
    expected: usize,
) -> Option<(usize, usize)> {
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            0 <= row <= lengths.len(),
            forall|row: int| 0 <= row < lengths.len() ==> #[trigger] grid_has_row(grid, row),
            forall|earlier: int| 0 <= earlier < row
                ==> #[trigger] tokens_after(lengths@[earlier], columns, grid, earlier) == expected,
        decreases lengths.len() - row,
    ))]
    while row < lengths.len() {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(grid_has_row(grid, row as int));
        }
        let length = length_after(lengths[row], columns, grid, row);
        if length != expected {
            return Some((row, length));
        }
        row += 1;
    }
    None
}

#[cfg(verus_keep_ghost)]
verus! {

/// Whether a slot list is a nonempty `[rows, per_row]` grid over at least one input column.
pub(crate) open spec fn is_grid(slots: Seq<Option<usize>>, rows: int, columns: int) -> bool {
    rows > 0 && columns > 0 && slots.len() > 0 && slots.len() as int % rows == 0
}

/// Whether the first `count` of the slots from `first` on name strictly increasing columns
/// below `columns`.
pub(crate) open spec fn slots_in_order(
    slots: Seq<Option<usize>>,
    first: int,
    columns: int,
    count: int,
) -> bool {
    &&& forall|slot: int| 0 <= slot < count
        ==> (#[trigger] slots[first + slot] matches Some(column) ==> column < columns)
    &&& forall|slot: int, later: int| 0 <= slot < later < count
        ==> (#[trigger] slots[first + slot] matches Some(column)
            ==> (#[trigger] slots[first + later] matches Some(next) ==> column < next))
}

/// Whether the slots of row `row` are in order.
pub(crate) open spec fn row_in_order(
    slots: Seq<Option<usize>>,
    per_row: int,
    columns: int,
    row: int,
) -> bool {
    slots_in_order(slots, row * per_row, columns, per_row)
}

/// Whether every occupied slot holds the column of its number within the row.
pub(crate) open spec fn nothing_moves(slots: Seq<Option<usize>>, columns: int) -> bool {
    forall|index: int| 0 <= index < slots.len()
        ==> (#[trigger] slots[index] matches Some(column) ==> column == index % columns)
}

/// Whether every slot holds a token.
pub(crate) open spec fn every_slot_holds(slots: Seq<Option<usize>>) -> bool {
    forall|index: int| 0 <= index < slots.len() ==> #[trigger] slots[index] is Some
}

/// Sequence columns of the tokens in the first `count` slots from `first` on, for a pass at
/// `offset`.
pub(crate) open spec fn slot_columns(
    slots: Seq<Option<usize>>,
    first: int,
    offset: int,
    count: int,
) -> Seq<usize>
    decreases count,
{
    if count <= 0 {
        Seq::empty()
    } else {
        let earlier = slot_columns(slots, first, offset, count - 1);
        match slots[first + count - 1] {
            Some(column) => earlier.push((offset + column) as usize),
            None => earlier,
        }
    }
}

/// The number of tokens does not depend on where the pass starts.
pub(crate) proof fn lemma_token_count_ignores_offset(
    slots: Seq<Option<usize>>,
    first: int,
    offset: int,
    other: int,
    count: int,
)
    ensures
        slot_columns(slots, first, offset, count).len()
            == slot_columns(slots, first, other, count).len(),
    decreases count,
{
    if count > 0 {
        lemma_token_count_ignores_offset(slots, first, offset, other, count - 1);
    }
}

impl SlotGrid {
    /// Column of every slot, row by row.
    pub(crate) closed spec fn held(&self) -> Seq<Option<usize>> {
        self.slots@
    }

    /// Slots per row.
    pub(crate) closed spec fn width(&self) -> nat {
        self.per_row as nat
    }

    /// What [`Self::is_in_place`] answers.
    pub(crate) closed spec fn keeps_columns(&self) -> bool {
        self.in_place
    }
}

/// Whether the grid, if there is one, has a row `row`.
pub(crate) open spec fn grid_has_row(grid: Option<&SlotGrid>, row: int) -> bool {
    grid matches Some(grid) ==> (row + 1) * grid.width() <= grid.held().len()
}

/// Slots that every row has.
pub(crate) open spec fn slots_in_row(columns: usize, grid: Option<&SlotGrid>) -> int {
    match grid {
        Some(grid) => grid.width() as int,
        None => columns as int,
    }
}

/// Tokens in the first `count` slots of a row.
pub(crate) open spec fn first_tokens(
    columns: usize,
    grid: Option<&SlotGrid>,
    row: int,
    count: int,
) -> int {
    match grid {
        Some(grid) => slot_columns(grid.held(), row * grid.width(), 0, count).len() as int,
        None => count,
    }
}

/// Tokens that the pass adds to a row.
pub(crate) open spec fn tokens_added(columns: usize, grid: Option<&SlotGrid>, row: int) -> int {
    first_tokens(columns, grid, row, slots_in_row(columns, grid))
}

/// Tokens that a row has after the pass, at most `usize::MAX`.
pub(crate) open spec fn tokens_after(
    length: usize,
    columns: usize,
    grid: Option<&SlotGrid>,
    row: int,
) -> int {
    let added = tokens_added(columns, grid, row);
    if length + added > usize::MAX { usize::MAX as int } else { length + added }
}

/// Whether slot `slot` of row `row` holds a token.
pub(crate) open spec fn has_token(grid: Option<&SlotGrid>, row: int, slot: int) -> bool {
    grid matches Some(grid) ==> grid.held()[row * grid.width() + slot] is Some
}

/// Whether `listed` names exactly the slots of row `row` that hold a token, in increasing order.
pub(crate) open spec fn lists_token_slots(
    listed: Seq<usize>,
    columns: usize,
    grid: Option<&SlotGrid>,
    row: int,
) -> bool {
    &&& forall|index: int, later: int| 0 <= index < later < listed.len()
        ==> #[trigger] listed[index] < #[trigger] listed[later]
    &&& forall|index: int| 0 <= index < listed.len()
        ==> #[trigger] listed[index] < slots_in_row(columns, grid)
            && has_token(grid, row, listed[index] as int)
    &&& forall|slot: int| 0 <= slot < slots_in_row(columns, grid)
        && #[trigger] has_token(grid, row, slot)
        ==> exists|index: int| 0 <= index < listed.len() && #[trigger] listed[index] == slot
}

/// A length that `rows` divides is `rows` full rows.
pub(crate) proof fn lemma_grid_is_rectangular(length: int, rows: int)
    requires
        rows > 0,
        length > 0,
        length % rows == 0,
    ensures
        length == rows * (length / rows),
        length / rows > 0,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(length, rows);
    assert(length / rows > 0) by (nonlinear_arith)
        requires
            length == rows * (length / rows),
            length > 0,
            rows > 0,
    ;
}

/// Row `row` of a rectangular grid ends inside it.
pub(crate) proof fn lemma_row_lies_inside(row: int, rows: int, per_row: int)
    requires
        0 <= row < rows,
        0 <= per_row,
    ensures
        0 <= row * per_row,
        row * per_row + per_row == (row + 1) * per_row,
        (row + 1) * per_row <= rows * per_row,
{
    assert(0 <= row * per_row) by (nonlinear_arith)
        requires
            0 <= row,
            0 <= per_row,
    ;
    assert(row * per_row + per_row == (row + 1) * per_row) by (nonlinear_arith);
    assert((row + 1) * per_row <= rows * per_row) by (nonlinear_arith)
        requires
            row + 1 <= rows,
            0 <= per_row,
    ;
}

/// Whether slot `slot` of the row that starts at `first` holds column `column`.
pub(crate) open spec fn holds_column(
    slots: Seq<Option<usize>>,
    first: int,
    slot: int,
    column: int,
) -> bool {
    slots[first + slot] matches Some(held) && held == column
}

/// Value that hooks see at `column` for the activations `stored` of a row's slots.
pub(crate) open spec fn exposed<T>(
    slots: Seq<Option<usize>>,
    first: int,
    stored: Seq<T>,
    zero: T,
    column: int,
) -> T {
    if exists|slot: int| 0 <= slot < stored.len()
        && #[trigger] holds_column(slots, first, slot, column) {
        stored[choose|slot: int| 0 <= slot < stored.len()
            && #[trigger] holds_column(slots, first, slot, column)]
    } else {
        zero
    }
}

/// Activation of `slot` after hooks turned the row's columns into `edited`.
pub(crate) open spec fn restored<T>(
    slots: Seq<Option<usize>>,
    first: int,
    stored: Seq<T>,
    edited: spec_fn(int) -> T,
    slot: int,
) -> T {
    match slots[first + slot] {
        Some(column) => edited(column as int),
        None => stored[slot],
    }
}

/// Two slots of an ordered row never hold the same column.
pub(crate) proof fn lemma_columns_have_one_slot(
    slots: Seq<Option<usize>>,
    first: int,
    columns: int,
    count: int,
    slot: int,
    other: int,
    column: int,
)
    requires
        slots_in_order(slots, first, columns, count),
        0 <= slot < count,
        0 <= other < count,
        holds_column(slots, first, slot, column),
        holds_column(slots, first, other, column),
    ensures
        slot == other,
{
    if slot < other {
        assert(slots[first + slot] matches Some(held) && held == column);
        assert(slots[first + other] matches Some(held) && held == column);
    } else if other < slot {
        assert(slots[first + other] matches Some(held) && held == column);
        assert(slots[first + slot] matches Some(held) && held == column);
    }
}

/// Hooks that change nothing leave every activation as it was.
pub(crate) proof fn lemma_restore_undoes_expose<T>(
    slots: Seq<Option<usize>>,
    first: int,
    columns: int,
    stored: Seq<T>,
    zero: T,
    slot: int,
)
    requires
        slots_in_order(slots, first, columns, stored.len() as int),
        0 <= slot < stored.len(),
    ensures
        restored(slots, first, stored, |column: int| exposed(slots, first, stored, zero, column), slot)
            == stored[slot],
{
    if let Some(column) = slots[first + slot] {
        assert(holds_column(slots, first, slot, column as int));
        let found = choose|found: int| 0 <= found < stored.len()
            && #[trigger] holds_column(slots, first, found, column as int);
        lemma_columns_have_one_slot(
            slots,
            first,
            columns,
            stored.len() as int,
            slot,
            found,
            column as int,
        );
    }
}

/// An edit of one column changes the token of that column and nothing else, and a column
/// without a token has nothing to change.
pub(crate) proof fn lemma_edits_reach_their_tokens<T>(
    slots: Seq<Option<usize>>,
    first: int,
    columns: int,
    stored: Seq<T>,
    zero: T,
    column: int,
    value: T,
    slot: int,
)
    requires
        slots_in_order(slots, first, columns, stored.len() as int),
        0 <= slot < stored.len(),
    ensures
        restored(
            slots,
            first,
            stored,
            |other: int| if other == column {
                value
            } else {
                exposed(slots, first, stored, zero, other)
            },
            slot,
        ) == if holds_column(slots, first, slot, column) { value } else { stored[slot] },
{
    lemma_restore_undoes_expose(slots, first, columns, stored, zero, slot);
}

} // verus!

#[cfg(test)]
#[path = "slots_tests.rs"]
mod tests;
