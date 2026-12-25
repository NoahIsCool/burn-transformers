//! Slots and predicates of one fused validation readback.
//!
//! [`DeferredChecks`](super::DeferredChecks) concatenates its reductions and
//! masks into one vector `v` and reads it once. What the host does with `v` is
//! integer bookkeeping, kept here free of Burn and of error texts:
//!
//! * [`CheckList`] hands out the slots. The `k`-th registration owns
//!   `v[o_k .. o_k + n_k)` with `o_k = Σ_{j<k} n_j`, where `n_k` is two for a
//!   `[minimum, maximum]` pair, one for a row count, and `B·S` for a mask;
//! * [`CheckList::first_failed`] evaluates the registered predicates in
//!   order, so the order in which a family lists its checks is exactly the
//!   precedence of its errors;
//! * [`Readout`] returns the values behind each handle.
//!
//! # Verified properties
//!
//! Verus checks every function here in place through `verus/models.rs` (see
//! `verus/README.md`):
//!
//! - every registration starts at the previous element total and advances it
//!   by its own size, so handles of one list never share a slot and all of
//!   them lie inside a readback of [`CheckList`]'s total length;
//! - the reported check is the first registered one that the readback
//!   violates, and nothing is reported exactly when every check holds;
//! - each handle returns exactly its own values, and a mask handle returns
//!   exactly the strictly increasing valid columns of every row.
//!
//! What the two predicates mean for the reduced tensors is proved as lemmas:
//! `lemma_range_covers_elements` (the attained extremes lie in `0..limit`
//! exactly when every element does) and `lemma_smallest_row_count` (the
//! smallest per-row count is positive exactly when every row has a valid
//! token, and equals the width exactly when no row is padded).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::models::shared::plan::{grid_row, lists_valid_columns, spec_valid_columns};
use crate::models::shared::plan::{range_within, row_valid_columns};

/// Handle to a `[minimum, maximum]` pair recorded by [`DeferredChecks`](super::DeferredChecks).
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RangeId(
    /// Readback slot of the minimum; the maximum occupies the next slot.
    pub(super) usize,
);

/// Handle to the smallest per-row valid-token count recorded by
/// [`DeferredChecks`](super::DeferredChecks).
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowCountId(
    /// Readback slot of the smallest per-row count.
    pub(super) usize,
);

/// Handle to a whole `[batch, sequence]` mask recorded by
/// [`DeferredChecks::mask_columns`](super::DeferredChecks::mask_columns).
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MaskId {
    /// Readback slot of the first flag; the mask occupies `batch * sequence` slots.
    pub(super) slot: usize,
    /// Number of mask rows `B`.
    pub(super) batch: usize,
    /// Number of mask columns `S`.
    pub(super) sequence: usize,
}

/// One host predicate evaluated after the fused readback.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug)]
pub(super) enum Check<'a> {
    /// Requires `0 <= minimum` and `maximum < limit` for slots `slot, slot + 1`.
    Range {
        /// Logical tensor name reported on failure.
        name: &'a str,
        /// Human-readable quantity, such as `token` or `position`.
        quantity: &'static str,
        /// Exclusive upper bound.
        limit: usize,
        /// Index of the minimum; the maximum immediately follows it.
        slot: usize,
    },
    /// Requires the smallest per-row valid count in `slot` to be positive.
    NonEmptyRows {
        /// Logical mask name reported on failure.
        name: &'a str,
        /// Index of the smallest per-row valid-token count.
        slot: usize,
    },
}

/// Slots and predicates of one readback, in registration order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug)]
pub(super) struct CheckList<'a> {
    /// Total element count of the registered tensors, which is also the next free slot.
    slots: usize,
    /// Host predicates over the readback, in error-precedence order.
    checks: Vec<Check<'a>>,
}

/// Host copy of the tensors registered on a [`DeferredChecks`](super::DeferredChecks).
///
/// Its length equals the number of registered elements, so every handle
/// issued by the same check list addresses present values.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verifier::allow(autoderive_clone_without_spec))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Readout {
    /// Registered values, flattened in registration order.
    pub(super) values: Vec<i64>,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The readback satisfies `check`.
pub(super) open spec fn holds(check: Check<'_>, values: Seq<i64>) -> bool {
    match check {
        Check::Range { limit, slot, .. } => {
            &&& 0 <= values[slot as int]
            &&& 0 <= values[slot + 1]
            &&& values[slot + 1] < limit
        },
        Check::NonEmptyRows { slot, .. } => values[slot as int] > 0,
    }
}

/// Every slot that `check` reads lies below `slots`.
pub(super) open spec fn reads_below(check: Check<'_>, slots: int) -> bool {
    match check {
        Check::Range { slot, .. } => slot + 1 < slots,
        Check::NonEmptyRows { slot, .. } => slot < slots,
    }
}

/// Check `index` is the first one, in registration order, that the readback violates.
pub(super) open spec fn first_violation(
    checks: Seq<Check<'_>>,
    values: Seq<i64>,
    index: int,
) -> bool {
    &&& 0 <= index < checks.len()
    &&& !holds(checks[index], values)
    &&& forall|earlier: int| 0 <= earlier < index ==> holds(#[trigger] checks[earlier], values)
}

impl<'a> CheckList<'a> {
    /// Elements registered so far.
    pub(super) closed spec fn total(self) -> int {
        self.slots as int
    }

    /// Predicates registered so far, in order.
    pub(super) closed spec fn registered(self) -> Seq<Check<'a>> {
        self.checks@
    }

    /// Every registered predicate reads slots that belong to the list.
    pub(super) open spec fn addressed(self) -> bool {
        &&& 0 <= self.total()
        &&& forall|index: int| 0 <= index < self.registered().len() ==>
            reads_below(#[trigger] self.registered()[index], self.total())
    }
}

impl Readout {
    /// Validity flags of row `row` of the mask recorded under `id`.
    pub(super) open spec fn mask_row(self, id: MaskId, row: int) -> Seq<bool> {
        Seq::new(
            id.sequence as nat,
            |column: int| self.values@[id.slot + row * id.sequence + column] != 0,
        )
    }
}

/// Number of valid tokens of row `row` of a row-major mask with `sequence` columns.
pub open spec fn row_count(mask: Seq<bool>, sequence: int, row: int) -> int {
    spec_valid_columns(grid_row(mask, sequence, row)).len() as int
}

/// Some column of row `row` is valid, so its attention softmax has a key.
pub open spec fn has_valid_token(mask: Seq<bool>, sequence: int, row: int) -> bool {
    exists|column: int| 0 <= column < sequence && #[trigger] grid_row(mask, sequence, row)[column]
}

/// Every column of row `row` is valid.
pub open spec fn has_no_padding(mask: Seq<bool>, sequence: int, row: int) -> bool {
    forall|column: int| 0 <= column < sequence ==> #[trigger] grid_row(mask, sequence, row)[column]
}

/// The attained extremes of a tensor lie in `0..limit` exactly when every element does.
///
/// This is why `CheckList::range` may replace the elementwise test by the
/// tensor's minimum and maximum.
pub proof fn lemma_range_covers_elements(
    elements: Seq<i64>,
    minimum: i64,
    maximum: i64,
    limit: int,
)
    requires
        forall|i: int| 0 <= i < elements.len() ==> minimum <= #[trigger] elements[i] <= maximum,
        elements.contains(minimum),
        elements.contains(maximum),
    ensures
        (0 <= minimum && 0 <= maximum && maximum < limit) == (forall|i: int|
            0 <= i < elements.len() ==> 0 <= #[trigger] elements[i] < limit),
{
    let low = choose|i: int| 0 <= i < elements.len() && elements[i] == minimum;
    let high = choose|i: int| 0 <= i < elements.len() && elements[i] == maximum;
    if forall|i: int| 0 <= i < elements.len() ==> 0 <= #[trigger] elements[i] < limit {
        assert(0 <= elements[low] < limit);
        assert(0 <= elements[high] < limit);
    }
}

/// A row counts at most its width; none exactly when no column is valid, and
/// the width exactly when every column is.
proof fn lemma_row_count(row: Seq<bool>)
    ensures
        spec_valid_columns(row).len() <= row.len(),
        (spec_valid_columns(row).len() > 0) == (exists|c: int| 0 <= c < row.len() && #[trigger] row[c]),
        (spec_valid_columns(row).len() == row.len()) == (forall|c: int|
            0 <= c < row.len() ==> #[trigger] row[c]),
    decreases row.len(),
{
    if row.len() > 0 {
        let shorter = row.drop_last();
        lemma_row_count(shorter);
        assert forall|c: int| 0 <= c < shorter.len() implies shorter[c] == #[trigger] row[c] by {}
        if row.last() {
            assert(row[row.len() - 1]);
        } else {
            assert(!row[row.len() - 1]);
            if exists|c: int| 0 <= c < row.len() && #[trigger] row[c] {
                let c = choose|c: int| 0 <= c < row.len() && #[trigger] row[c];
                assert(shorter[c]);
            }
        }
        if exists|c: int| 0 <= c < shorter.len() && #[trigger] shorter[c] {
            let c = choose|c: int| 0 <= c < shorter.len() && #[trigger] shorter[c];
            assert(row[c]);
        }
        if forall|c: int| 0 <= c < row.len() ==> #[trigger] row[c] {
            assert forall|c: int| 0 <= c < shorter.len() implies #[trigger] shorter[c] by {
                assert(row[c]);
            }
        }
        if row.last() && forall|c: int| 0 <= c < shorter.len() ==> #[trigger] shorter[c] {
            assert forall|c: int| 0 <= c < row.len() implies #[trigger] row[c] by {
                if c < shorter.len() {
                    assert(shorter[c]);
                }
            }
        }
    }
}

/// The smallest per-row count decides both questions asked of a mask.
///
/// It is positive exactly when every row has a valid token (no softmax without
/// a key), and equal to the width exactly when no row is padded.
pub proof fn lemma_smallest_row_count(mask: Seq<bool>, batch: int, sequence: int, smallest: int)
    requires
        0 < batch,
        0 <= sequence,
        mask.len() == batch * sequence,
        forall|row: int| 0 <= row < batch ==> smallest <= #[trigger] row_count(mask, sequence, row),
        exists|row: int| 0 <= row < batch && #[trigger] row_count(mask, sequence, row) == smallest,
    ensures
        (smallest > 0) == (forall|row: int| 0 <= row < batch ==>
            #[trigger] has_valid_token(mask, sequence, row)),
        (smallest == sequence) == (forall|row: int| 0 <= row < batch ==>
            #[trigger] has_no_padding(mask, sequence, row)),
{
    assert forall|row: int| 0 <= row < batch implies {
        let count = #[trigger] row_count(mask, sequence, row);
        &&& count <= sequence
        &&& (count > 0) == has_valid_token(mask, sequence, row)
        &&& (count == sequence) == has_no_padding(mask, sequence, row)
    } by {
        crate::models::shared::plan::lemma_grid_row_in_bounds(row, batch, sequence);
        assert(grid_row(mask, sequence, row).len() == sequence);
        lemma_row_count(grid_row(mask, sequence, row));
    }
    let least = choose|row: int| 0 <= row < batch && #[trigger] row_count(mask, sequence, row)
        == smallest;
    assert(row_count(mask, sequence, least) == smallest);
    if smallest > 0 {
        assert forall|row: int| 0 <= row < batch implies #[trigger] has_valid_token(
            mask,
            sequence,
            row,
        ) by {
            assert(row_count(mask, sequence, row) >= smallest);
        }
    }
    if smallest == sequence {
        assert forall|row: int| 0 <= row < batch implies #[trigger] has_no_padding(
            mask,
            sequence,
            row,
        ) by {
            assert(row_count(mask, sequence, row) >= smallest);
        }
    }
}

} // verus!

/// Creates a list without registrations.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(list =>
    ensures
        list.total() == 0,
        list.registered().len() == 0,
        list.addressed(),
))]
pub(super) const fn empty_list<'a>() -> CheckList<'a> {
    CheckList {
        slots: 0,
        checks: Vec::new(),
    }
}

impl<'a> CheckList<'a> {
    /// Reserves a `[minimum, maximum]` pair and requires every value to lie in `0..limit`.
    ///
    /// The caller appends exactly those two values to the readback, minimum
    /// first. Verified: the pair takes the next two slots, and the predicate
    /// over them follows every earlier one.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(id =>
        requires
            old(self).addressed(),
            old(self).total() + 2 <= usize::MAX,
        ensures
            id.0 == old(self).total(),
            final(self).total() == old(self).total() + 2,
            final(self).registered()
                == old(self).registered().push(Check::Range { name, quantity, limit, slot: id.0 }),
            final(self).addressed(),
    ))]
    pub(super) fn range(&mut self, name: &'a str, quantity: &'static str, limit: usize) -> RangeId {
        #[cfg(verus_keep_ghost)]
        proof_decl! { let ghost before = *self; }
        let slot = self.slots;
        self.slots += 2;
        self.checks.push(Check::Range {
            name,
            quantity,
            limit,
            slot,
        });
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|index: int| 0 <= index < self.registered().len() implies
                reads_below(#[trigger] self.registered()[index], self.total()) by {
                if index < before.registered().len() {
                    assert(reads_below(before.registered()[index], before.total()));
                }
            }
        }
        RangeId(slot)
    }

    /// Reserves the smallest per-row valid count and requires it to be positive.
    ///
    /// Verified: the count takes the next slot, and the predicate over it
    /// follows every earlier one.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(id =>
        requires
            old(self).addressed(),
            old(self).total() + 1 <= usize::MAX,
        ensures
            id.0 == old(self).total(),
            final(self).total() == old(self).total() + 1,
            final(self).registered()
                == old(self).registered().push(Check::NonEmptyRows { name, slot: id.0 }),
            final(self).addressed(),
    ))]
    pub(super) fn nonempty_rows(&mut self, name: &'a str) -> RowCountId {
        #[cfg(verus_keep_ghost)]
        proof_decl! { let ghost before = *self; }
        let slot = self.slots;
        self.slots += 1;
        self.checks.push(Check::NonEmptyRows { name, slot });
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|index: int| 0 <= index < self.registered().len() implies
                reads_below(#[trigger] self.registered()[index], self.total()) by {
                if index < before.registered().len() {
                    assert(reads_below(before.registered()[index], before.total()));
                }
            }
        }
        RowCountId(slot)
    }

    /// Reserves the `batch * sequence` flags of a whole mask, without a predicate.
    ///
    /// Verified: the flags take the next `batch * sequence` slots, and the
    /// registered predicates stay as they are.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(id =>
        requires
            old(self).addressed(),
            old(self).total() + batch * sequence <= usize::MAX,
        ensures
            id == (MaskId { slot: id.slot, batch, sequence }),
            id.slot == old(self).total(),
            final(self).total() == old(self).total() + batch * sequence,
            final(self).registered() == old(self).registered(),
            final(self).addressed(),
    ))]
    pub(super) fn mask(&mut self, batch: usize, sequence: usize) -> MaskId {
        #[cfg(verus_keep_ghost)]
        proof_decl! { let ghost before = *self; }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(0 <= batch * sequence) by (nonlinear_arith);
        }
        let slot = self.slots;
        self.slots += batch * sequence;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|index: int| 0 <= index < self.registered().len() implies
                reads_below(#[trigger] self.registered()[index], self.total()) by {
                assert(reads_below(before.registered()[index], before.total()));
            }
        }
        MaskId {
            slot,
            batch,
            sequence,
        }
    }

    /// Returns the first registered check that `readout` violates.
    ///
    /// `readout` holds exactly the registered elements, as the readback
    /// checks. Verified: the returned check fails and every earlier one
    /// holds, and `None` means that every check holds.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(failed =>
        requires
            self.addressed(),
            readout.values.len() == self.total(),
        ensures
            match failed {
                Some(check) => exists|index: int|
                    #[trigger] first_violation(self.registered(), readout.values@, index)
                        && *check == self.registered()[index],
                None => forall|index: int| 0 <= index < self.registered().len() ==>
                    holds(#[trigger] self.registered()[index], readout.values@),
            },
    ))]
    pub(super) fn first_failed(&self, readout: &Readout) -> Option<&Check<'a>> {
        let mut index: usize = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                index <= self.checks.len(),
                self.addressed(),
                self.registered() == self.checks@,
                readout.values.len() == self.total(),
                forall|earlier: int| 0 <= earlier < index ==>
                    holds(#[trigger] self.registered()[earlier], readout.values@),
            decreases self.checks.len() - index,
        ))]
        while index < self.checks.len() {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(reads_below(self.registered()[index as int], self.total()));
            }
            let satisfied = match self.checks[index] {
                Check::Range { limit, slot, .. } => {
                    let (minimum, maximum) = readout.range(RangeId(slot));
                    range_within(minimum, maximum, limit)
                }
                Check::NonEmptyRows { slot, .. } => readout.min_row_count(RowCountId(slot)) > 0,
            };
            if !satisfied {
                #[cfg(verus_keep_ghost)]
                proof! {
                    assert(first_violation(self.registered(), readout.values@, index as int));
                }
                return Some(&self.checks[index]);
            }
            index += 1;
        }
        None
    }
}

impl Readout {
    /// Returns the observed `(minimum, maximum)` recorded under `id`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(range =>
        requires
            id.0 + 1 < self.values.len(),
        ensures
            range.0 == self.values@[id.0 as int],
            range.1 == self.values@[id.0 + 1],
    ))]
    pub(crate) fn range(&self, id: RangeId) -> (i64, i64) {
        (self.values[id.0], self.values[id.0 + 1])
    }

    /// Returns the smallest per-row valid-token count recorded under `id`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(count =>
        requires
            id.0 < self.values.len(),
        ensures
            count == self.values@[id.0 as int],
    ))]
    pub(crate) fn min_row_count(&self, id: RowCountId) -> i64 {
        self.values[id.0]
    }

    /// Lists each row's valid columns `c_0 < … < c_{n-1}` of the mask recorded under `id`.
    ///
    /// A zero-width mask yields `B` empty rows. Verified: row `b` lists
    /// exactly the columns whose flag `v[slot + b·S + c]` is nonzero, in
    /// strictly increasing order.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(columns =>
        requires
            id.slot + id.batch * id.sequence <= self.values.len(),
        ensures
            columns.len() == id.batch,
            forall|row: int| 0 <= row < id.batch ==> {
                &&& #[trigger] columns@[row]@ == spec_valid_columns(self.mask_row(id, row))
                &&& lists_valid_columns(self.mask_row(id, row), columns@[row]@)
            },
    ))]
    pub(crate) fn valid_columns(&self, id: MaskId) -> Vec<Vec<usize>> {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(0 <= id.batch * id.sequence) by (nonlinear_arith);
        }
        let cells = id.batch * id.sequence;
        let mut flags: Vec<bool> = Vec::with_capacity(cells);
        let mut cell: usize = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                cell <= cells,
                cells == id.batch * id.sequence,
                id.slot + cells <= self.values.len(),
                flags.len() == cell,
                forall|i: int| 0 <= i < cell ==>
                    #[trigger] flags@[i] == (self.values@[id.slot + i] != 0),
            decreases cells - cell,
        ))]
        while cell < cells {
            flags.push(self.values[id.slot + cell] != 0);
            cell += 1;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|row: int| 0 <= row < id.batch implies
                #[trigger] grid_row(flags@, id.sequence as int, row) == self.mask_row(id, row) by {
                crate::models::shared::plan::lemma_grid_row_in_bounds(
                    row,
                    id.batch as int,
                    id.sequence as int,
                );
                assert(grid_row(flags@, id.sequence as int, row) =~= self.mask_row(id, row));
            }
        }
        row_valid_columns(Some(&flags), id.batch, id.sequence)
    }
}

#[cfg(test)]
#[path = "readback_tests.rs"]
/// Slot layout, first-failure order, and handle reads against direct definitions.
mod tests;
