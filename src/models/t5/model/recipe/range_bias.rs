//! Learned relative-bias tables that a staged range of encoder layers needs.
//!
//! An edited encoder may hold several bias tables, each registered at one
//! layer, its *owner*, and shared by every layer with the same head count.
//! Building a table's score bias costs a device lookup of the whole
//! `[heads, query, key]` plane, so a range builds the bias of each owner that
//! it uses once and lets its layers share it. [`range_biases`] plans that:
//! which owners the range uses, in order of first use, and which of them each
//! layer reads. Every planned owner registers a table in an encoder that a
//! recipe built (`lemma_planned_owners_register_tables`).
//!
//! The lookup clamps displacements to a radius, so it needs a bound on the
//! distance between two positions; [`largest_displacement`] gives the exact
//! one for positions below the evaluated context.
//!
//! Verus checks both functions in place through `verus/t5_gpt.rs` (see
//! `verus/README.md`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Bias tables of one staged range.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(super) struct RangeBiases {
    /// Layers that own the needed tables, each once, in order of first use.
    pub(super) owners: Vec<usize>,
    /// For each layer of the range, the position of its owner in `owners`.
    pub(super) slots: Vec<usize>,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Layer `i` of the range is the first to use table `table`; earlier layers use earlier tables.
pub open spec fn introduces(slots: Seq<usize>, i: int, table: int) -> bool {
    &&& 0 <= i < slots.len()
    &&& slots[i] == table
    &&& forall|j: int| 0 <= j < i ==> slots[j] < table
}

/// Some layer of the range uses table `table`, and tables are numbered by first use.
pub open spec fn introduced(slots: Seq<usize>, table: int) -> bool {
    exists|i: int| #[trigger] introduces(slots, i, table)
}

/// Layers of `start..end` that have a registered owner among `sources`.
pub open spec fn covered(sources: int, start: int, end: int) -> int {
    let last = if end <= sources { end } else { sources };
    if start <= last { last - start } else { 0 }
}

/// Every slot reads the owner of its layer, and every owner serves some layer.
pub(super) open spec fn serves(plan: RangeBiases, sources: Seq<usize>, start: int) -> bool {
    &&& forall|i: int| 0 <= i < plan.slots.len() ==> {
        &&& #[trigger] plan.slots@[i] < plan.owners.len()
        &&& plan.owners@[plan.slots@[i] as int] == sources[start + i]
    }
    &&& forall|table: int| 0 <= table < plan.owners.len()
        ==> #[trigger] introduced(plan.slots@, table)
}

/// Every planned owner is a layer that registers a table, if every entry of
/// `sources` is a layer and owns itself.
///
/// A recipe registers a table exactly at the layers that own themselves, and
/// `bias_owners` proves both conditions. So a range of an encoder that a
/// recipe built never asks for a table that does not exist.
pub(super) proof fn lemma_planned_owners_register_tables(
    plan: RangeBiases,
    sources: Seq<usize>,
    start: int,
)
    requires
        0 <= start,
        start + plan.slots.len() <= sources.len(),
        serves(plan, sources, start),
        forall|i: int| 0 <= i < sources.len() ==> {
            &&& #[trigger] sources[i] < sources.len()
            &&& sources[sources[i] as int] == sources[i]
        },
    ensures
        forall|table: int| 0 <= table < plan.owners.len() ==> {
            &&& #[trigger] plan.owners@[table] < sources.len()
            &&& sources[plan.owners@[table] as int] == plan.owners@[table]
        },
{
    assert forall|table: int| 0 <= table < plan.owners.len() implies {
        &&& #[trigger] plan.owners@[table] < sources.len()
        &&& sources[plan.owners@[table] as int] == plan.owners@[table]
    } by {
        assert(introduced(plan.slots@, table));
        let i = choose|i: int| #[trigger] introduces(plan.slots@, i, table);
        assert(plan.slots@[i] == table);
        assert(plan.owners@[table] == sources[start + i]);
    }
}

/// Position of a key relative to a query, both below some context.
pub open spec fn displacement(query: int, key: int) -> int {
    key - query
}

} // verus!

/// Returns the position of `owner` in `owners`, or their number if it is absent.
///
/// Proved: exactly that, for the first such position.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(slot =>
    ensures
        slot <= owners.len(),
        slot < owners.len() ==> owners@[slot as int] == owner,
        forall|i: int| 0 <= i < slot ==> #[trigger] owners@[i] != owner,
))]
fn slot_of(owners: &[usize], owner: usize) -> usize {
    let mut slot: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            slot <= owners.len(),
            forall|i: int| 0 <= i < slot ==> #[trigger] owners@[i] != owner,
        ensures
            slot <= owners.len(),
            slot < owners.len() ==> owners@[slot as int] == owner,
            forall|i: int| 0 <= i < slot ==> #[trigger] owners@[i] != owner,
        decreases owners.len() - slot,
    ))]
    while slot < owners.len() && owners[slot] != owner {
        slot += 1;
    }
    slot
}

/// Plans the bias tables of layers `start..end`; `sources[i]` is the owner of layer `i`.
///
/// Proved: every layer reads the table of its own owner; no table is planned
/// twice and none that the range does not use; and tables are numbered in the
/// order in which the layers first use them. The plan ends before the first
/// layer without a registered owner, so it has fewer slots than the range has
/// layers exactly when `sources` does not reach the range's end.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(plan =>
    ensures
        plan.slots.len() == covered(sources.len() as int, start as int, end as int),
        serves(plan, sources@, start as int),
        plan.owners@.no_duplicates(),
))]
pub(super) fn range_biases(sources: &[usize], start: usize, end: usize) -> RangeBiases {
    let mut owners: Vec<usize> = Vec::new();
    let mut slots: Vec<usize> = Vec::new();
    let mut layer = start;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            start <= layer,
            slots.len() == layer - start,
            layer > start ==> layer <= end && layer <= sources.len(),
            forall|i: int| 0 <= i < slots.len() ==> {
                &&& #[trigger] slots@[i] < owners.len()
                &&& owners@[slots@[i] as int] == sources@[start + i]
            },
            owners@.no_duplicates(),
            forall|table: int| 0 <= table < owners.len() ==> #[trigger] introduced(slots@, table),
        decreases end - layer,
    ))]
    while layer < end && layer < sources.len() {
        #[cfg(verus_keep_ghost)]
        proof_decl! {
            let ghost before = slots@;
            let ghost tables = owners@;
        }
        let owner = sources[layer];
        let slot = slot_of(&owners, owner);
        if slot == owners.len() {
            owners.push(owner);
        }
        slots.push(slot);
        layer += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|table: int| 0 <= table < owners.len() implies
                #[trigger] introduced(slots@, table) by {
                if table < tables.len() {
                    assert(introduced(before, table));
                    let i = choose|i: int| #[trigger] introduces(before, i, table);
                    assert(introduces(slots@, i, table));
                } else {
                    assert(introduces(slots@, slots.len() - 1, table));
                }
            }
        }
    }
    RangeBiases { owners, slots }
}

/// Largest distance between two positions in `0..context`.
///
/// Proved: no two positions are farther apart, and the first and the last
/// position are exactly that far apart.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(bound =>
    ensures
        forall|query: int, key: int| 0 <= query < context && 0 <= key < context
            ==> -(bound as int) <= #[trigger] displacement(query, key) <= bound,
        context > 0 ==> displacement(0, context - 1) == bound,
        context == 0 ==> bound == 0,
))]
pub(super) const fn largest_displacement(context: usize) -> usize {
    context.saturating_sub(1)
}

#[cfg(test)]
#[path = "range_bias_tests.rs"]
/// Range plans against a per-layer map of owners.
mod tests;
