//! Which mark may end a transaction, and which token every slot holds afterwards.
//!
//! [`check_finishing_mark`] decides whether a mark belongs to the active
//! transaction. The rest of this module is a proof model without executable
//! code: a *bank* of ring caches is described by three lists per batch row,
//!
//! ```text
//! ring      the W committed slots
//! history   every token that the row has committed, oldest first
//! staged    the proposals of the active transaction, outside the ring
//! ```
//!
//! and it *agrees* with a [`LengthLedger`] if every ring holds its history, the
//! history has the committed length, and the staged proposals fill the gap up to
//! the working cursor.
//!
//! # Verified lifecycle
//!
//! `verus/cache.rs` proves that every step of the lifecycle keeps this
//! agreement and what it does to the tokens, for the plans that `ring.rs`
//! returns and the ledgers that `lengths.rs` returns:
//!
//! | Step | Ring slots | History |
//! | --- | --- | --- |
//! | create | anything | empty |
//! | append `x` | the planned copies of `x` | `history + x` |
//! | begin | unchanged | unchanged |
//! | propose `x` | unchanged | unchanged, `staged + x` |
//! | commit `a` | the planned copies of the staged prefix | `history + staged[..a]` |
//! | roll back | unchanged | unchanged |
//! | truncate to `t` | unchanged | `history[..t]`, if the ring still stores what becomes visible |
//! | reorder by `s` | row `i` is row `s_i` | row `i` is row `s_i` |
//! | reset | unchanged | empty |
//!
//! So the bank agrees with its ledger after any sequence of these steps
//! (`lemma_every_sequence_keeps_agreement`), and a read returns the newest
//! tokens of the history (`retention.rs`). A row therefore sees its own
//! accepted tokens, never a rejected proposal, a truncated token, or a token of
//! another row.
//!
//! The copies themselves are Burn tensor operations, which Verus does not see;
//! `tensor/state_model_tests.rs` compares them with a plain token history.
//!
//! [`LengthLedger`]: crate::cache::lengths::LengthLedger

use core::fmt;

#[cfg(verus_keep_ghost)]
use crate::cache::lengths::LengthLedger;
#[cfg(verus_keep_ghost)]
use crate::cache::retention::{
    WorkingWindow, gathered, lemma_append_extends_the_history,
    lemma_read_returns_the_newest_tokens, lemma_safe_rewind_keeps_the_history,
    lemma_working_read_joins_history_and_proposal, ring_holds, ring_rewind_safe, visible_start,
    working_window_correct, written,
};
#[cfg(verus_keep_ghost)]
use crate::cache::ring::{
    RingPlanError, RingReadPlan, RingWritePlan, commit_correct, read_plan_correct,
    write_plan_correct,
};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Invalid transition in a [`TransactionalCache`] lifecycle.
///
/// [`TransactionalCache`]: super::TransactionalCache
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransactionError {
    /// A second mark was requested before finishing the active transaction.
    AlreadyActive,
    /// Commit or rollback was requested without an active transaction.
    NoActiveTransaction,
    /// The supplied mark does not identify the active transaction.
    StaleOrForeignMark,
    /// Ragged commit counts did not match the tracked sequence count.
    SequenceCountMismatch {
        /// Expected number of accepted-prefix counts.
        expected: usize,
        /// Supplied number of counts.
        actual: usize,
    },
    /// A commit attempted to retain more tokens than were appended.
    PrefixExceedsAppended {
        /// Affected sequence index.
        sequence: usize,
        /// Requested accepted-prefix length.
        accepted: usize,
        /// Number of tokens appended since the mark.
        appended: usize,
    },
}

impl fmt::Display for TransactionError {
    /// Formats the rejected transaction transition with sequence/count context when available.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyActive => formatter.write_str("a cache transaction is already active"),
            Self::NoActiveTransaction => formatter.write_str("no cache transaction is active"),
            Self::StaleOrForeignMark => {
                formatter.write_str("cache mark is stale or belongs to another transaction")
            }
            Self::SequenceCountMismatch { expected, actual } => write!(
                formatter,
                "expected {expected} accepted-prefix counts, received {actual}"
            ),
            Self::PrefixExceedsAppended {
                sequence,
                accepted,
                appended,
            } => write!(
                formatter,
                "sequence {sequence} cannot accept {accepted} tokens from an appended suffix of {appended}"
            ),
        }
    }
}

impl std::error::Error for TransactionError {}

/// Checks that a mark may commit or roll back the active transaction.
///
/// `issued_here` is `None` without an active transaction and otherwise tells
/// whether that transaction issued the mark; `committed` are the current
/// committed lengths and `baseline` those that the mark captured.
///
/// Verified: the mark is accepted exactly if the active transaction issued it
/// and the committed lengths still equal its baseline. A missing transaction is
/// reported before a stale or foreign mark. As committed lengths do not move
/// inside a transaction (`lemma_issued_marks_stay_valid`), an issued mark works
/// until its transaction ends.
///
/// # Errors
///
/// [`TransactionError::NoActiveTransaction`] and
/// [`TransactionError::StaleOrForeignMark`], as described above.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        match result {
            Ok(()) => issued_here == Some(true) && committed@ == baseline@,
            Err(TransactionError::NoActiveTransaction) => issued_here is None,
            Err(TransactionError::StaleOrForeignMark) => {
                ||| issued_here == Some(false)
                ||| issued_here == Some(true) && committed@ != baseline@
            },
            Err(_) => false,
        }
))]
pub(super) fn check_finishing_mark(
    issued_here: Option<bool>,
    committed: &[usize],
    baseline: &[usize],
) -> Result<(), TransactionError> {
    match issued_here {
        None => Err(TransactionError::NoActiveTransaction),
        Some(true) if same_lengths(committed, baseline) => Ok(()),
        Some(_) => Err(TransactionError::StaleOrForeignMark),
    }
}

/// Returns whether two length vectors have the same rows and the same entries.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(same => ensures same == (left@ == right@)))]
fn same_lengths(left: &[usize], right: &[usize]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut row = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            row <= left.len(),
            left.len() == right.len(),
            forall|i: int| 0 <= i < row ==> #[trigger] left[i] == right[i],
        decreases left.len() - row,
    ))]
    while row < left.len() {
        if left[row] != right[row] {
            return false;
        }
        row += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(left@ =~= right@);
    }
    true
}

/// The tokens of one ring bank, one entry of every list per batch row.
#[cfg(verus_keep_ghost)]
#[verus_verify]
pub struct Bank<T> {
    /// Committed slots of each row's ring.
    pub rings: Seq<Seq<T>>,
    /// Every token that each row has committed, oldest first.
    pub histories: Seq<Seq<T>>,
    /// Proposals of the active transaction in the order they were appended.
    pub staged: Seq<Seq<T>>,
}

/// One accepted call on a bank, with the tokens, counts, and plans of its rows.
#[cfg(verus_keep_ghost)]
#[verus_verify]
pub enum Step<T> {
    /// Appends each row's chunk outside a transaction.
    Append {
        /// New tokens of each row.
        chunks: Seq<Seq<T>>,
        /// Their number per row, as the ledger receives it.
        counts: Seq<usize>,
        /// Ring writes of each row.
        plans: Seq<RingWritePlan>,
    },
    /// Begins a transaction.
    Begin,
    /// Appends each row's chunk inside a transaction.
    Propose {
        /// Proposed tokens of each row.
        chunks: Seq<Seq<T>>,
        /// Their number per row, as the ledger receives it.
        counts: Seq<usize>,
    },
    /// Keeps a prefix of each row's proposals and ends the transaction.
    Commit {
        /// Length of the prefix per row.
        accepted: Seq<usize>,
        /// Ring writes of each row's prefix.
        plans: Seq<RingWritePlan>,
    },
    /// Drops all proposals and ends the transaction.
    RollBack,
    /// Shortens each row to a requested length.
    Truncate {
        /// Remaining length per row.
        requested: Seq<usize>,
    },
    /// Gives each row the state of a source row.
    Reorder {
        /// Source row per row.
        sources: Seq<usize>,
    },
    /// Empties every row.
    Reset,
}

#[cfg(verus_keep_ghost)]
verus! {

impl<T> Bank<T> {
    /// Row `row` stores what the ledger says it stores.
    pub(crate) open spec fn row_agrees(self, ledger: &LengthLedger, row: int) -> bool {
        &&& ring_holds(self.rings[row], self.histories[row])
        &&& self.histories[row].len() == ledger.committed_view()[row]
        &&& self.staged[row].len() == ledger.cursor_view()[row] - ledger.committed_view()[row]
    }

    /// The bank has one ring, history, and staging buffer per row of the ledger, and each agrees.
    pub(crate) open spec fn agrees(self, ledger: &LengthLedger) -> bool {
        let rows = ledger.committed_view().len();
        &&& self.rings.len() == rows
        &&& self.histories.len() == rows
        &&& self.staged.len() == rows
        &&& ledger.cursor_view().len() == rows
        &&& forall|row: int| 0 <= row < rows ==> #[trigger] self.row_agrees(ledger, row)
    }
}

/// One empty list of tokens per row.
pub open spec fn empty_rows<T>(rows: nat) -> Seq<Seq<T>> {
    Seq::new(rows, |row: int| Seq::empty())
}

/// Each row's ring after the copies of its write plan, taken from its own chunk.
pub open(crate) spec fn written_rows<T>(
    rings: Seq<Seq<T>>,
    plans: Seq<RingWritePlan>,
    chunks: Seq<Seq<T>>,
) -> Seq<Seq<T>> {
    Seq::new(rings.len(), |row: int| written(rings[row], plans[row].segments@, chunks[row]))
}

/// Row `i` of the result is `left[i] + right[i]`.
pub open spec fn joined_rows<T>(left: Seq<Seq<T>>, right: Seq<Seq<T>>) -> Seq<Seq<T>> {
    Seq::new(left.len(), |row: int| left[row] + right[row])
}

/// Row `i` of the result is the first `counts[i]` tokens of row `i`.
pub open spec fn prefix_rows<T>(rows: Seq<Seq<T>>, counts: Seq<usize>) -> Seq<Seq<T>> {
    Seq::new(rows.len(), |row: int| rows[row].take(counts[row] as int))
}

/// Row `i` of the result is row `sources[i]`, as a gather along the batch axis returns it.
pub open spec fn gathered_rows<T>(rows: Seq<Seq<T>>, sources: Seq<usize>) -> Seq<Seq<T>> {
    Seq::new(sources.len(), |row: int| rows[sources[row] as int])
}

/// Row `row`'s plan is what `plan_ring_write` returns for its chunk after its committed tokens.
pub(crate) open spec fn appends_row<T>(
    bank: Bank<T>,
    chunks: Seq<Seq<T>>,
    plans: Seq<RingWritePlan>,
    row: int,
) -> bool {
    &&& bank.rings[row].len() <= usize::MAX
    &&& chunks[row].len() <= usize::MAX
    &&& write_plan_correct(
        plans[row],
        bank.histories[row].len() as usize,
        chunks[row].len() as usize,
        bank.rings[row].len() as usize,
    )
}

/// Row `row`'s plan is what `commit_prefix` returns for `accepted` of its staged proposals.
pub(crate) open spec fn commits_row<T>(
    bank: Bank<T>,
    accepted: Seq<usize>,
    plans: Seq<RingWritePlan>,
    row: int,
) -> bool {
    &&& bank.rings[row].len() <= usize::MAX
    &&& commit_correct(
        bank.histories[row].len() as int,
        bank.staged[row].len() as int,
        accepted[row],
        bank.rings[row].len() as usize,
        Ok::<RingWritePlan, RingPlanError>(plans[row]),
    )
}

/// A new bank agrees with an empty ledger, whatever its slots contain.
pub(crate) proof fn lemma_new_banks_agree<T>(
    rings: Seq<Seq<T>>,
    tracked ledger: &LengthLedger,
)
    requires
        !ledger.active(),
        rings.len() == ledger.committed_view().len(),
        forall|row: int| 0 <= row < rings.len() ==> #[trigger] rings[row].len() > 0,
        forall|row: int| 0 <= row < rings.len() ==> #[trigger] ledger.committed_view()[row] == 0,
    ensures
        (Bank {
            rings,
            histories: empty_rows(rings.len()),
            staged: empty_rows(rings.len()),
        }).agrees(ledger),
{
    ledger.lemma_row_is_bracketed(0);
    let bank = Bank {
        rings,
        histories: empty_rows::<T>(rings.len()),
        staged: empty_rows::<T>(rings.len()),
    };
    assert forall|row: int| 0 <= row < rings.len() implies #[trigger] bank.row_agrees(
        ledger,
        row,
    ) by {
        assert(rings[row].len() > 0);
        assert(ledger.committed_view()[row] == 0);
    }
}

/// Appending outside a transaction adds each row's chunk to its history.
pub(crate) proof fn lemma_append_keeps_agreement<T>(
    bank: Bank<T>,
    tracked before: &LengthLedger,
    chunks: Seq<Seq<T>>,
    counts: Seq<usize>,
    plans: Seq<RingWritePlan>,
    tracked after: &LengthLedger,
)
    requires
        bank.agrees(before),
        !before.active(),
        before.advances_to(counts, after),
        chunks.len() == counts.len(),
        plans.len() == counts.len(),
        forall|row: int| 0 <= row < counts.len() ==> #[trigger] chunks[row].len() == counts[row],
        forall|row: int|
            0 <= row < counts.len() ==> #[trigger] appends_row(bank, chunks, plans, row),
    ensures
        (Bank {
            rings: written_rows(bank.rings, plans, chunks),
            histories: joined_rows(bank.histories, chunks),
            staged: bank.staged,
        }).agrees(after),
{
    before.lemma_row_is_bracketed(0);
    after.lemma_row_is_bracketed(0);
    let result = Bank {
        rings: written_rows(bank.rings, plans, chunks),
        histories: joined_rows(bank.histories, chunks),
        staged: bank.staged,
    };
    assert forall|row: int| 0 <= row < after.committed_view().len() implies #[trigger] result.row_agrees(
        after,
        row,
    ) by {
        assert(bank.row_agrees(before, row));
        assert(appends_row(bank, chunks, plans, row));
        let count = chunks[row].len() as int;
        lemma_append_extends_the_history(
            bank.rings[row],
            bank.histories[row],
            plans[row].segments@,
            chunks[row],
            count,
        );
        assert(chunks[row].take(count) =~= chunks[row]);
        assert(after.cursor_view()[row] == before.cursor_view()[row] + counts[row]);
    }
}

/// Beginning a transaction changes no slot and stages nothing.
pub(crate) proof fn lemma_begin_keeps_agreement<T>(
    bank: Bank<T>,
    tracked before: &LengthLedger,
    tracked after: &LengthLedger,
)
    requires
        bank.agrees(before),
        before.begins_as(after),
    ensures
        bank.agrees(after),
        bank.staged =~= empty_rows(bank.rings.len()),
{
    before.lemma_row_is_bracketed(0);
    after.lemma_row_is_bracketed(0);
    assert forall|row: int| 0 <= row < after.committed_view().len() implies #[trigger] bank.row_agrees(
        after,
        row,
    ) by {
        assert(bank.row_agrees(before, row));
    }
    assert forall|row: int| 0 <= row < bank.staged.len() implies #[trigger] bank.staged[row]
        == empty_rows::<T>(bank.rings.len())[row] by {
        assert(bank.row_agrees(before, row));
        assert(bank.staged[row] =~= Seq::empty());
    }
}

/// Proposing inside a transaction only extends the staging buffers.
///
/// No slot of the ring and no committed length changes, however long the
/// proposal is, so the state before the transaction stays complete.
pub(crate) proof fn lemma_propose_keeps_agreement<T>(
    bank: Bank<T>,
    tracked before: &LengthLedger,
    chunks: Seq<Seq<T>>,
    counts: Seq<usize>,
    tracked after: &LengthLedger,
)
    requires
        bank.agrees(before),
        before.active(),
        before.advances_to(counts, after),
        chunks.len() == counts.len(),
        forall|row: int| 0 <= row < counts.len() ==> #[trigger] chunks[row].len() == counts[row],
    ensures
        (Bank {
            rings: bank.rings,
            histories: bank.histories,
            staged: joined_rows(bank.staged, chunks),
        }).agrees(after),
{
    before.lemma_row_is_bracketed(0);
    after.lemma_row_is_bracketed(0);
    let result = Bank {
        rings: bank.rings,
        histories: bank.histories,
        staged: joined_rows(bank.staged, chunks),
    };
    assert forall|row: int| 0 <= row < after.committed_view().len() implies #[trigger] result.row_agrees(
        after,
        row,
    ) by {
        assert(bank.row_agrees(before, row));
        assert(chunks[row].len() == counts[row]);
        assert(after.cursor_view()[row] == before.cursor_view()[row] + counts[row]);
    }
}

/// Committing keeps exactly the accepted prefix of each row's proposals.
///
/// The result is what appending `staged[row][..accepted[row]]` directly would
/// have given; nothing of a rejected suffix enters a ring or a history.
pub(crate) proof fn lemma_commit_keeps_agreement<T>(
    bank: Bank<T>,
    tracked before: &LengthLedger,
    accepted: Seq<usize>,
    plans: Seq<RingWritePlan>,
    tracked after: &LengthLedger,
)
    requires
        bank.agrees(before),
        before.commits_to(accepted, after),
        plans.len() == accepted.len(),
        forall|row: int|
            0 <= row < accepted.len() ==> #[trigger] commits_row(bank, accepted, plans, row),
    ensures
        (Bank {
            rings: written_rows(bank.rings, plans, bank.staged),
            histories: joined_rows(bank.histories, prefix_rows(bank.staged, accepted)),
            staged: empty_rows(bank.rings.len()),
        }).agrees(after),
{
    after.lemma_row_is_bracketed(0);
    let result = Bank {
        rings: written_rows(bank.rings, plans, bank.staged),
        histories: joined_rows(bank.histories, prefix_rows(bank.staged, accepted)),
        staged: empty_rows(bank.rings.len()),
    };
    assert forall|row: int| 0 <= row < after.committed_view().len() implies #[trigger] result.row_agrees(
        after,
        row,
    ) by {
        assert(bank.row_agrees(before, row));
        assert(commits_row(bank, accepted, plans, row));
        assert(after.committed_view()[row] == before.committed_view()[row] + accepted[row]);
        lemma_append_extends_the_history(
            bank.rings[row],
            bank.histories[row],
            plans[row].segments@,
            bank.staged[row],
            accepted[row] as int,
        );
    }
}

/// Rolling back only drops the staging buffers, which restores the state at the mark.
pub(crate) proof fn lemma_rollback_keeps_agreement<T>(
    bank: Bank<T>,
    tracked before: &LengthLedger,
    tracked after: &LengthLedger,
)
    requires
        bank.agrees(before),
        before.rolls_back_to(after),
    ensures
        (Bank {
            rings: bank.rings,
            histories: bank.histories,
            staged: empty_rows(bank.rings.len()),
        }).agrees(after),
{
    after.lemma_row_is_bracketed(0);
    let result = Bank {
        rings: bank.rings,
        histories: bank.histories,
        staged: empty_rows::<T>(bank.rings.len()),
    };
    assert forall|row: int| 0 <= row < after.committed_view().len() implies #[trigger] result.row_agrees(
        after,
        row,
    ) by {
        assert(bank.row_agrees(before, row));
    }
}

/// Truncating drops the newest tokens of each history without touching a slot.
///
/// It needs what `first_unsafe_ring_rewind` checks: each ring still stores
/// every token that becomes visible again.
pub(crate) proof fn lemma_truncate_keeps_agreement<T>(
    bank: Bank<T>,
    tracked before: &LengthLedger,
    requested: Seq<usize>,
    tracked after: &LengthLedger,
)
    requires
        bank.agrees(before),
        before.truncates_to(requested, after),
        forall|row: int|
            0 <= row < requested.len() ==> ring_rewind_safe(
                before.committed_view()[row] as int,
                #[trigger] requested[row] as int,
                bank.rings[row].len() as int,
            ),
    ensures
        (Bank {
            rings: bank.rings,
            histories: prefix_rows(bank.histories, requested),
            staged: bank.staged,
        }).agrees(after),
{
    before.lemma_row_is_bracketed(0);
    after.lemma_row_is_bracketed(0);
    let result = Bank {
        rings: bank.rings,
        histories: prefix_rows(bank.histories, requested),
        staged: bank.staged,
    };
    assert forall|row: int| 0 <= row < after.committed_view().len() implies #[trigger] result.row_agrees(
        after,
        row,
    ) by {
        assert(bank.row_agrees(before, row));
        assert(requested[row] <= before.committed_view()[row]);
        lemma_safe_rewind_keeps_the_history(
            bank.rings[row],
            bank.histories[row],
            requested[row] as int,
        );
    }
}

/// Reordering gives row `i` the ring and the whole history of row `sources[i]`.
///
/// A source may appear several times, as when beams share a parent, or never.
pub(crate) proof fn lemma_reorder_keeps_agreement<T>(
    bank: Bank<T>,
    tracked before: &LengthLedger,
    sources: Seq<usize>,
    tracked after: &LengthLedger,
)
    requires
        bank.agrees(before),
        before.reorders_to(sources, after),
    ensures
        (Bank {
            rings: gathered_rows(bank.rings, sources),
            histories: gathered_rows(bank.histories, sources),
            staged: gathered_rows(bank.staged, sources),
        }).agrees(after),
{
    before.lemma_row_is_bracketed(0);
    after.lemma_row_is_bracketed(0);
    let result = Bank {
        rings: gathered_rows(bank.rings, sources),
        histories: gathered_rows(bank.histories, sources),
        staged: gathered_rows(bank.staged, sources),
    };
    assert forall|row: int| 0 <= row < after.committed_view().len() implies #[trigger] result.row_agrees(
        after,
        row,
    ) by {
        assert(sources[row] < before.committed_view().len());
        assert(bank.row_agrees(before, sources[row] as int));
    }
}

/// A reset empties every history; slots need no clearing because nothing reads them.
pub(crate) proof fn lemma_reset_keeps_agreement<T>(
    bank: Bank<T>,
    tracked before: &LengthLedger,
    tracked after: &LengthLedger,
)
    requires
        bank.agrees(before),
        before.resets_to(after),
    ensures
        (Bank {
            rings: bank.rings,
            histories: empty_rows(bank.rings.len()),
            staged: bank.staged,
        }).agrees(after),
{
    before.lemma_row_is_bracketed(0);
    after.lemma_row_is_bracketed(0);
    let result = Bank {
        rings: bank.rings,
        histories: empty_rows::<T>(bank.rings.len()),
        staged: bank.staged,
    };
    assert forall|row: int| 0 <= row < after.committed_view().len() implies #[trigger] result.row_agrees(
        after,
        row,
    ) by {
        assert(bank.row_agrees(before, row));
        assert(after.committed_view()[row] == 0);
    }
}

impl<T> Step<T> {
    /// The ledger moves from `before` to `after`, and every plan is the one that `ring.rs` returns.
    pub(crate) open spec fn accepted(
        self,
        bank: Bank<T>,
        before: &LengthLedger,
        after: &LengthLedger,
    ) -> bool {
        match self {
            Step::Append { chunks, counts, plans } => {
                &&& !before.active()
                &&& before.advances_to(counts, after)
                &&& chunks.len() == counts.len()
                &&& plans.len() == counts.len()
                &&& forall|row: int|
                    0 <= row < counts.len() ==> #[trigger] chunks[row].len() == counts[row]
                &&& forall|row: int|
                    0 <= row < counts.len() ==> #[trigger] appends_row(bank, chunks, plans, row)
            },
            Step::Begin => before.begins_as(after),
            Step::Propose { chunks, counts } => {
                &&& before.active()
                &&& before.advances_to(counts, after)
                &&& chunks.len() == counts.len()
                &&& forall|row: int|
                    0 <= row < counts.len() ==> #[trigger] chunks[row].len() == counts[row]
            },
            Step::Commit { accepted, plans } => {
                &&& before.commits_to(accepted, after)
                &&& plans.len() == accepted.len()
                &&& forall|row: int|
                    0 <= row < accepted.len() ==> #[trigger] commits_row(bank, accepted, plans, row)
            },
            Step::RollBack => before.rolls_back_to(after),
            Step::Truncate { requested } => {
                &&& before.truncates_to(requested, after)
                &&& forall|row: int|
                    0 <= row < requested.len() ==> ring_rewind_safe(
                        before.committed_view()[row] as int,
                        #[trigger] requested[row] as int,
                        bank.rings[row].len() as int,
                    )
            },
            Step::Reorder { sources } => before.reorders_to(sources, after),
            Step::Reset => before.resets_to(after),
        }
    }

    /// The bank after the call, line by line the table of this module.
    pub(crate) open spec fn result(self, bank: Bank<T>) -> Bank<T> {
        let Bank { rings, histories, staged } = bank;
        let nothing = empty_rows(rings.len());
        match self {
            Step::Append { chunks, plans, .. } => Bank {
                rings: written_rows(rings, plans, chunks),
                histories: joined_rows(histories, chunks),
                staged,
            },
            Step::Begin => bank,
            Step::Propose { chunks, .. } => Bank {
                rings,
                histories,
                staged: joined_rows(staged, chunks),
            },
            Step::Commit { accepted, plans } => Bank {
                rings: written_rows(rings, plans, staged),
                histories: joined_rows(histories, prefix_rows(staged, accepted)),
                staged: nothing,
            },
            Step::RollBack => Bank { rings, histories, staged: nothing },
            Step::Truncate { requested } => Bank {
                rings,
                histories: prefix_rows(histories, requested),
                staged,
            },
            Step::Reorder { sources } => Bank {
                rings: gathered_rows(rings, sources),
                histories: gathered_rows(histories, sources),
                staged: gathered_rows(staged, sources),
            },
            Step::Reset => Bank { rings, histories: nothing, staged },
        }
    }
}

/// Every accepted call turns an agreeing bank into an agreeing bank.
pub(crate) proof fn lemma_every_step_keeps_agreement<T>(
    step: Step<T>,
    bank: Bank<T>,
    tracked before: &LengthLedger,
    tracked after: &LengthLedger,
)
    requires
        bank.agrees(before),
        step.accepted(bank, before, after),
    ensures
        step.result(bank).agrees(after),
{
    match step {
        Step::Append { chunks, counts, plans } => {
            lemma_append_keeps_agreement(bank, before, chunks, counts, plans, after);
        },
        Step::Begin => lemma_begin_keeps_agreement(bank, before, after),
        Step::Propose { chunks, counts } => {
            lemma_propose_keeps_agreement(bank, before, chunks, counts, after);
        },
        Step::Commit { accepted, plans } => {
            lemma_commit_keeps_agreement(bank, before, accepted, plans, after);
        },
        Step::RollBack => lemma_rollback_keeps_agreement(bank, before, after),
        Step::Truncate { requested } => {
            lemma_truncate_keeps_agreement(bank, before, requested, after);
        },
        Step::Reorder { sources } => {
            lemma_reorder_keeps_agreement(bank, before, sources, after);
        },
        Step::Reset => lemma_reset_keeps_agreement(bank, before, after),
    }
}

/// After any sequence of accepted calls the bank still agrees with its ledger.
///
/// `banks[i]` and `ledgers[i]` are the states before call `i`, and the first
/// pair agrees, for example because it is new (`lemma_new_banks_agree`). A row
/// then reads the newest part of its history
/// (`lemma_agreeing_banks_read_their_history`), and by `Step::result` that
/// history depends only on the tokens of the calls, not on any slot.
pub(crate) proof fn lemma_every_sequence_keeps_agreement<T>(
    steps: Seq<Step<T>>,
    banks: Seq<Bank<T>>,
    tracked ledgers: &Seq<LengthLedger>,
    count: int,
)
    requires
        0 <= count <= steps.len(),
        banks.len() == steps.len() + 1,
        ledgers.len() == steps.len() + 1,
        banks[0].agrees(&ledgers[0]),
        forall|i: int|
            0 <= i < steps.len() ==> #[trigger] steps[i].accepted(
                banks[i],
                &ledgers[i],
                &ledgers[i + 1],
            ),
        forall|i: int|
            0 <= i < steps.len() ==> banks[i + 1] == #[trigger] steps[i].result(banks[i]),
    ensures
        banks[count].agrees(&ledgers[count]),
    decreases count,
{
    if count > 0 {
        let last = count - 1;
        lemma_every_sequence_keeps_agreement(steps, banks, ledgers, last);
        assert(steps[last].accepted(banks[last], &ledgers[last], &ledgers[last + 1]));
        assert(banks[last + 1] == steps[last].result(banks[last]));
        let tracked before = ledgers.tracked_borrow(last);
        let tracked after = ledgers.tracked_borrow(count);
        lemma_every_step_keeps_agreement(steps[last], banks[last], before, after);
    }
}

/// What a row reads from an agreeing bank: its newest committed tokens, oldest first.
pub(crate) proof fn lemma_agreeing_banks_read_their_history<T>(
    bank: Bank<T>,
    ledger: &LengthLedger,
    plan: RingReadPlan,
    window: usize,
    row: int,
)
    requires
        bank.agrees(ledger),
        0 <= row < ledger.committed_view().len(),
        bank.rings[row].len() <= usize::MAX,
        window > 0,
        read_plan_correct(
            plan,
            ledger.committed_view()[row],
            window,
            bank.rings[row].len() as usize,
        ),
    ensures
        gathered(bank.rings[row], plan.segments@) == bank.histories[row].subrange(
            visible_start(bank.histories[row].len() as int, window as int),
            bank.histories[row].len() as int,
        ),
{
    assert(bank.row_agrees(ledger, row));
    lemma_read_returns_the_newest_tokens(
        bank.rings[row],
        bank.histories[row],
        plan.segments@,
        window as int,
    );
}

/// What a row reads inside a transaction: the newest tokens of history and proposals together.
pub(crate) proof fn lemma_agreeing_banks_read_their_proposals<T>(
    bank: Bank<T>,
    ledger: &LengthLedger,
    plan: WorkingWindow,
    row: int,
)
    requires
        bank.agrees(ledger),
        0 <= row < ledger.committed_view().len(),
        working_window_correct(
            plan,
            ledger.committed_view()[row] as int,
            ledger.cursor_view()[row] - ledger.committed_view()[row],
            bank.rings[row].len() as int,
        ),
    ensures
        bank.histories[row].subrange(
            bank.histories[row].len() - plan.committed_keep,
            bank.histories[row].len() as int,
        ) + bank.staged[row].subrange(plan.staged_skip as int, bank.staged[row].len() as int)
            == (bank.histories[row] + bank.staged[row]).subrange(
            visible_start(
                (bank.histories[row] + bank.staged[row]).len() as int,
                bank.rings[row].len() as int,
            ),
            (bank.histories[row] + bank.staged[row]).len() as int,
        ),
{
    assert(bank.row_agrees(ledger, row));
    lemma_working_read_joins_history_and_proposal(
        bank.rings[row],
        bank.histories[row],
        bank.staged[row],
        plan,
    );
}

/// A mark that captured the baseline when its transaction began is valid until the end.
///
/// `began` is the ledger right after `begun`, and `now` the one after any
/// number of advances (`steps`), which never move committed lengths.
pub(crate) proof fn lemma_issued_marks_stay_valid(
    idle: &LengthLedger,
    began: &LengthLedger,
    steps: Seq<LengthLedger>,
    counts: Seq<Seq<usize>>,
)
    requires
        idle.begins_as(began),
        steps.len() == counts.len() + 1,
        steps[0] == *began,
        forall|step: int|
            0 <= step < counts.len() ==> #[trigger] steps[step].advances_to(
                counts[step],
                &steps[step + 1],
            ),
    ensures
        steps.last().active(),
        steps.last().committed_view() == idle.committed_view(),
    decreases counts.len(),
{
    if counts.len() > 0 {
        let shorter = steps.drop_last();
        assert forall|step: int| 0 <= step < counts.len() - 1 implies #[trigger] shorter[step].advances_to(
            counts.drop_last()[step],
            &shorter[step + 1],
        ) by {
            assert(steps[step].advances_to(counts[step], &steps[step + 1]));
        }
        lemma_issued_marks_stay_valid(idle, began, shorter, counts.drop_last());
        let last = counts.len() - 1;
        assert(steps[last].advances_to(counts[last], &steps[last + 1]));
    }
}

} // verus!

#[cfg(test)]
#[path = "lifecycle_tests.rs"]
mod tests;
