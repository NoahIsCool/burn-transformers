//! Which hidden columns a logits request reads, decided without Burn.
//!
//! A stateless call asks for every column, for each row's last valid column,
//! or for an explicit list. [`column_read`] picks the tensor program that
//! reads them from `[B, S, d]` hidden states:
//!
//! ```text
//! All                  every column 0, 1, …, S - 1        (no kernel)
//! Last, no mask        column S - 1 of every row          (one slice)
//! Last, with a mask    argmax_t (m[b, t] ? t : -1)        (one gather)
//! Positions(P)         the columns of P, in order         (one select)
//! ```
//!
//! # Verified properties
//!
//! Verus checks [`column_read`] in place through `verus/models.rs` (see
//! `verus/README.md`): for every row, whatever its mask, the chosen program
//! reads exactly the requested columns in the requested order. The masked case
//! rests on `lemma_first_maximum_is_last_valid`: the first maximum of the
//! device scores is the row's last valid column, and column `0` of a row
//! without a valid token. The proof takes for granted that the backend's
//! `argmax` returns a greatest score and, among equal ones, the first. The
//! second part matters only for a row without a valid token: any other row has
//! a single greatest score (`lemma_greatest_score_is_unique`). The tests of
//! [`super`] check both kinds of row on Burn's Flex backend.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Columns whose logits a caller requests; mirrors [`crate::LogitsSelection`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Request<'a> {
    /// Every column.
    All,
    /// Each row's last valid column.
    Last,
    /// An explicit list, already checked against the input length.
    Positions(
        /// Requested columns in output order.
        &'a [usize],
    ),
}

/// Tensor program that reads the requested columns of `[B, S, d]` hidden states,
/// with the mask it needs.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verifier::allow(autoderive_clone_without_spec))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ColumnRead<'a, M> {
    /// Keep the hidden states as they are.
    Every,
    /// Slice one column that all rows share.
    Shared(
        /// The column.
        usize,
    ),
    /// Gather each row's greatest valid column, computed on the device.
    GreatestValid(
        /// Mask that marks the valid columns.
        M,
    ),
    /// Select a list of columns that all rows share.
    Listed(
        /// The columns in output order.
        &'a [usize],
    ),
}

#[cfg(verus_keep_ghost)]
verus! {

/// Device score of a column: its index when valid and `-1` at padding.
pub open spec fn column_score(valid: Seq<bool>, column: int) -> int {
    if valid[column] {
        column
    } else {
        -1
    }
}

/// `column` is the first column that attains the greatest score of the row.
pub open spec fn is_first_maximum(valid: Seq<bool>, column: int) -> bool {
    &&& 0 <= column < valid.len()
    &&& forall|c: int| 0 <= c < valid.len()
        ==> #[trigger] column_score(valid, c) <= column_score(valid, column)
    &&& forall|c: int| 0 <= c < column
        ==> #[trigger] column_score(valid, c) < column_score(valid, column)
}

/// `column` is the last valid column of the row, or column `0` when none is valid.
pub open spec fn is_last_valid_or_first(valid: Seq<bool>, column: int) -> bool {
    if exists|c: int| 0 <= c < valid.len() && #[trigger] valid[c] {
        &&& 0 <= column < valid.len()
        &&& valid[column]
        &&& forall|c: int| column < c < valid.len() ==> !#[trigger] valid[c]
    } else {
        column == 0
    }
}

/// A row with a valid token has one greatest score, that of its last valid column.
///
/// Valid columns score their own index, so no two of them tie. Which of
/// several equal maxima a backend returns is therefore irrelevant here.
pub proof fn lemma_greatest_score_is_unique(valid: Seq<bool>, column: int)
    requires
        exists|c: int| 0 <= c < valid.len() && #[trigger] valid[c],
        0 <= column < valid.len(),
    ensures
        (forall|c: int| 0 <= c < valid.len()
            ==> #[trigger] column_score(valid, c) <= column_score(valid, column))
            == is_last_valid_or_first(valid, column),
{
    let some = choose|c: int| 0 <= c < valid.len() && #[trigger] valid[c];
    assert(column_score(valid, some) == some);
    if forall|c: int| 0 <= c < valid.len()
        ==> #[trigger] column_score(valid, c) <= column_score(valid, column) {
        assert(valid[column]);
        assert forall|c: int| column < c < valid.len() implies !#[trigger] valid[c] by {
            assert(column_score(valid, c) <= column_score(valid, column));
        }
    }
    if is_last_valid_or_first(valid, column) {
        assert forall|c: int| 0 <= c < valid.len() implies #[trigger] column_score(valid, c)
            <= column_score(valid, column) by {
            if c > column {
                assert(!valid[c]);
            }
        }
    }
}

/// Scoring padding `-1` makes the first maximum the row's last valid column.
pub proof fn lemma_first_maximum_is_last_valid(valid: Seq<bool>, column: int)
    requires
        valid.len() > 0,
    ensures
        is_first_maximum(valid, column) == is_last_valid_or_first(valid, column),
{
    if exists|c: int| 0 <= c < valid.len() && #[trigger] valid[c] {
        if 0 <= column < valid.len() {
            lemma_greatest_score_is_unique(valid, column);
        }
    } else {
        assert forall|c: int| 0 <= c < valid.len() implies #[trigger] column_score(valid, c) == -1 by {
            assert(!valid[c]);
        }
        if is_first_maximum(valid, column) && column > 0 {
            assert(column_score(valid, 0) < column_score(valid, column));
        }
    }
}

/// `columns` are the columns that `request` asks of a row with validity `valid`.
pub(super) open spec fn requested(
    request: Request<'_>,
    valid: Seq<bool>,
    columns: Seq<int>,
) -> bool {
    match request {
        Request::All => {
            &&& columns.len() == valid.len()
            &&& forall|k: int| 0 <= k < columns.len() ==> #[trigger] columns[k] == k
        },
        Request::Last => columns.len() == 1 && is_last_valid_or_first(valid, columns[0]),
        Request::Positions(positions) => {
            &&& columns.len() == positions.len()
            &&& forall|k: int| 0 <= k < columns.len() ==> #[trigger] columns[k] == positions[k]
        },
    }
}

/// `columns` are the columns that the program `read` takes from the same row.
pub(super) open spec fn taken<M>(
    read: ColumnRead<'_, M>,
    valid: Seq<bool>,
    columns: Seq<int>,
) -> bool {
    match read {
        ColumnRead::Every => {
            &&& columns.len() == valid.len()
            &&& forall|k: int| 0 <= k < columns.len() ==> #[trigger] columns[k] == k
        },
        ColumnRead::Shared(column) => columns.len() == 1 && columns[0] == column,
        ColumnRead::GreatestValid(_) => columns.len() == 1
            && is_first_maximum(valid, columns[0]),
        ColumnRead::Listed(positions) => {
            &&& columns.len() == positions.len()
            &&& forall|k: int| 0 <= k < columns.len() ==> #[trigger] columns[k] == positions[k]
        },
    }
}

/// Every column is valid.
pub open spec fn dense(valid: Seq<bool>) -> bool {
    forall|c: int| 0 <= c < valid.len() ==> #[trigger] valid[c]
}

} // verus!

/// Chooses the tensor program that reads the requested columns.
///
/// `sequence` is the non-zero input width and `mask` the call's validity mask
/// (or a reference to it); without one every column is valid. Proved: the
/// program takes exactly the requested columns of every such row, slices only
/// columns that exist, and carries the call's own mask.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(read =>
    requires
        sequence > 0,
    ensures
        forall|valid: Seq<bool>, columns: Seq<int>|
            valid.len() == sequence && (mask is Some || dense(valid)) ==>
                #[trigger] taken(read, valid, columns) == requested(request, valid, columns),
        read matches ColumnRead::GreatestValid(carried) ==> mask == Some(carried),
        read matches ColumnRead::Shared(column) ==> column < sequence,
))]
pub(super) fn column_read<'a, M>(
    request: Request<'a>,
    mask: Option<M>,
    sequence: usize,
) -> ColumnRead<'a, M> {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|valid: Seq<bool>, columns: Seq<int>|
            valid.len() == sequence && columns.len() == 1 implies
            is_first_maximum(valid, #[trigger] columns[0])
                == #[trigger] is_last_valid_or_first(valid, columns[0]) by {
            lemma_first_maximum_is_last_valid(valid, columns[0]);
        }
        assert forall|valid: Seq<bool>, column: int|
            valid.len() == sequence && dense(valid) implies
            #[trigger] is_last_valid_or_first(valid, column) == (column == sequence - 1) by {
            assert(valid[sequence - 1]);
        }
    }
    match request {
        Request::All => ColumnRead::Every,
        Request::Last => match mask {
            Some(mask) => ColumnRead::GreatestValid(mask),
            None => ColumnRead::Shared(sequence - 1),
        },
        Request::Positions(positions) => ColumnRead::Listed(positions),
    }
}

#[cfg(test)]
#[path = "columns_tests.rs"]
/// Chosen programs against the requested columns of random rows.
mod tests;
