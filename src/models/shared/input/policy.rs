//! Which positions a stateless call uses, decided without Burn.
//!
//! A call may supply positions `p` and a validity mask `m`. The contract of
//! [`super`] numbers column `t` of row `b` by
//!
//! ```text
//! p[b, t]                     explicit positions, PaddedPositions::Keep
//! m[b, t] ? p[b, t] : 0       explicit positions, PaddedPositions::ZeroFill
//! m[b, t] ? Σ_{u<=t} m - 1 : 0    omitted, ImplicitPositions::ValidTokenOrdinals
//! t                           omitted, ImplicitPositions::PhysicalColumns
//! (none)                      omitted, ImplicitPositions::Unused
//! ```
//!
//! where an absent mask marks every column valid. [`position_source`] picks
//! the cheapest tensor program that computes this rule: without a mask no
//! mask kernel runs, because ordinals of a dense row are its columns and
//! there is no padding to fill.
//!
//! # Verified properties
//!
//! Verus checks [`position_source`] in place through `verus/models.rs` (see
//! `verus/README.md`): for every row of positions and mask flags, the chosen
//! program yields exactly the contract's number at every column. The tensor
//! programs themselves (`mask_fill`, the cumulative sum, the range) are
//! covered by the tests of [`super`].

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Numbering used when the caller omits `position_ids`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImplicitPositions {
    /// `p[b, t] = Σ_{u <= t} m[b, u] - 1` at valid tokens and `0` at padding.
    ValidTokenOrdinals,
    /// `p[b, t] = t` for every column, including padding.
    PhysicalColumns,
    /// No positions are materialized; explicit positions are still validated.
    Unused,
}

/// Treatment of caller-supplied positions at padded columns.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PaddedPositions {
    /// Keep the caller's values; they are validated like any other position.
    Keep,
    /// Replace padded values by `0` before validation, so sentinels are inert.
    ZeroFill,
}

/// Tensor program that yields a call's positions, with the tensors it reads.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verifier::allow(autoderive_clone_without_spec))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PositionSource<P, M> {
    /// The caller's positions, unchanged.
    Explicit(
        /// Explicit positions.
        P,
    ),
    /// The caller's positions with zero at every padded column.
    ZeroFilled(
        /// Explicit positions.
        P,
        /// Mask that marks the padded columns.
        M,
    ),
    /// The ordinal of each valid token within its row, zero at padding.
    ValidTokenOrdinals(
        /// Mask that marks the valid tokens.
        M,
    ),
    /// The column number.
    PhysicalColumns,
    /// No positions.
    Absent,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Number of valid columns among the first `end` columns of a row.
pub(crate) open spec fn valid_before(valid: spec_fn(int) -> bool, end: int) -> int
    decreases end,
{
    if end <= 0 {
        0
    } else {
        valid_before(valid, end - 1) + if valid(end - 1) { 1int } else { 0int }
    }
}

/// Without padding, `end` columns hold `end` valid tokens.
proof fn lemma_dense_row_counts_columns(valid: spec_fn(int) -> bool, end: int)
    requires
        0 <= end,
        forall|column: int| #[trigger] valid(column),
    ensures
        valid_before(valid, end) == end,
    decreases end,
{
    if end > 0 {
        lemma_dense_row_counts_columns(valid, end - 1);
        assert(valid(end - 1));
    }
}

/// Validity of the columns of one row; an absent mask marks every column valid.
pub(crate) open spec fn row_validity<M>(
    mask: Option<M>,
    flags: spec_fn(M, int) -> bool,
) -> spec_fn(int) -> bool {
    match mask {
        Some(mask) => |column: int| flags(mask, column),
        None => |column: int| true,
    }
}

/// The contract's number of `column` in one row (see the module documentation).
///
/// `values` and `flags` read a row of the caller's positions and mask.
pub(crate) open spec fn contract_position<P, M>(
    explicit: Option<P>,
    mask: Option<M>,
    implicit: ImplicitPositions,
    padded: PaddedPositions,
    values: spec_fn(P, int) -> int,
    flags: spec_fn(M, int) -> bool,
    column: int,
) -> Option<int> {
    let valid = row_validity(mask, flags);
    match explicit {
        Some(positions) => Some(
            if padded is ZeroFill && !valid(column) { 0 } else { values(positions, column) },
        ),
        None => match implicit {
            ImplicitPositions::ValidTokenOrdinals => Some(
                if valid(column) { valid_before(valid, column + 1) - 1 } else { 0 },
            ),
            ImplicitPositions::PhysicalColumns => Some(column),
            ImplicitPositions::Unused => None,
        },
    }
}

/// The number that a tensor program computes for `column` of one row.
pub(super) open spec fn source_position<P, M>(
    source: PositionSource<P, M>,
    values: spec_fn(P, int) -> int,
    flags: spec_fn(M, int) -> bool,
    column: int,
) -> Option<int> {
    match source {
        PositionSource::Explicit(positions) => Some(values(positions, column)),
        PositionSource::ZeroFilled(positions, mask) => Some(
            if flags(mask, column) { values(positions, column) } else { 0 },
        ),
        PositionSource::ValidTokenOrdinals(mask) => Some(
            if flags(mask, column) {
                valid_before(|c: int| flags(mask, c), column + 1) - 1
            } else {
                0
            },
        ),
        PositionSource::PhysicalColumns => Some(column),
        PositionSource::Absent => None,
    }
}

} // verus!

/// Chooses the tensor program for a call's positions.
///
/// `explicit` and `mask` are the caller's tensors (or references to them).
/// Proved: for every row and column the chosen program computes exactly the
/// contract's number, and it reads a mask only when one is supplied.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(source =>
    ensures
        forall|values: spec_fn(P, int) -> int, flags: spec_fn(M, int) -> bool, column: int|
            0 <= column ==> #[trigger] source_position(source, values, flags, column)
                == contract_position(explicit, mask, implicit, padded, values, flags, column),
        mask is None ==> !(source is ZeroFilled) && !(source is ValidTokenOrdinals),
))]
pub(super) fn position_source<P, M>(
    explicit: Option<P>,
    mask: Option<M>,
    implicit: ImplicitPositions,
    padded: PaddedPositions,
) -> PositionSource<P, M> {
    #[cfg(verus_keep_ghost)]
    proof! {
        // Ordinals of a dense row are its columns.
        assert forall|flags: spec_fn(M, int) -> bool, column: int|
            0 <= column && mask is None implies
            #[trigger] valid_before(row_validity(mask, flags), column + 1) == column + 1 by {
            lemma_dense_row_counts_columns(row_validity(mask, flags), column + 1);
        }
    }
    match (explicit, mask) {
        (Some(positions), Some(mask)) => match padded {
            PaddedPositions::Keep => PositionSource::Explicit(positions),
            PaddedPositions::ZeroFill => PositionSource::ZeroFilled(positions, mask),
        },
        (Some(positions), None) => PositionSource::Explicit(positions),
        (None, mask) => match (implicit, mask) {
            (ImplicitPositions::ValidTokenOrdinals, Some(mask)) => {
                PositionSource::ValidTokenOrdinals(mask)
            }
            (ImplicitPositions::ValidTokenOrdinals, None)
            | (ImplicitPositions::PhysicalColumns, _) => PositionSource::PhysicalColumns,
            (ImplicitPositions::Unused, _) => PositionSource::Absent,
        },
    }
}

#[cfg(test)]
#[path = "policy_tests.rs"]
/// Chosen programs against the contract's numbering on random rows.
mod tests;
