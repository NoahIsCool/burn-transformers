//! Mark checks, and random ring lifecycles replayed against plain token histories.

use core::num::NonZeroUsize;
use core::ops::Range;

use proptest::prelude::*;

use super::*;
use crate::cache::lengths::{LengthLedger, LengthViolation};
use crate::cache::retention::{first_unsafe_ring_rewind, ring_working_window};
use crate::cache::ring::{
    RingWritePlan, plan_mirrored_ring_read, plan_mirrored_ring_write, plan_ring_read,
    plan_ring_write, plan_staged_ring_transaction, sliding_window_range,
};

/// A mark is accepted only with the active transaction's identity and its exact baseline.
#[test]
fn only_an_issued_mark_with_its_baseline_ends_a_transaction() {
    let lengths: [&[usize]; 6] = [&[], &[1], &[2], &[1, 2], &[2, 1], &[1, 2, 0]];
    for committed in lengths {
        for baseline in lengths {
            assert_eq!(
                check_finishing_mark(None, committed, baseline),
                Err(TransactionError::NoActiveTransaction)
            );
            assert_eq!(
                check_finishing_mark(Some(false), committed, baseline),
                Err(TransactionError::StaleOrForeignMark)
            );
            let expected = if committed == baseline {
                Ok(())
            } else {
                Err(TransactionError::StaleOrForeignMark)
            };
            assert_eq!(
                check_finishing_mark(Some(true), committed, baseline),
                expected
            );
        }
    }
}

/// One lifecycle step; the numbers are reduced to valid ones when it is applied.
#[derive(Debug, Clone)]
enum Step {
    /// Append per-row chunks, or propose them inside a transaction.
    Append(
        /// Number of new tokens per row.
        Vec<usize>,
    ),
    /// Begin a transaction.
    Begin,
    /// Commit a prefix of each row's proposals.
    Commit(
        /// Per row, reduced modulo one more than the proposal length.
        Vec<usize>,
    ),
    /// Drop all proposals.
    Rollback,
    /// Shorten every row.
    Truncate(
        /// Per row, the number of dropped tokens, reduced to at most the row's length.
        Vec<usize>,
    ),
    /// Gather rows.
    Reorder(
        /// Source row per destination row.
        Vec<usize>,
    ),
    /// Empty every row.
    Reset,
}

/// Storage driven by the real planners, next to the token lists that it should represent.
struct Rings {
    /// Slots of each ring.
    width: NonZeroUsize,
    /// Standard rings, one per row; `None` marks a slot that was never written.
    slots: Vec<Vec<Option<usize>>>,
    /// Doubled rings with the same content, for mirrored plans.
    mirrored: Vec<Vec<Option<usize>>>,
    /// Every committed token of each row.
    histories: Vec<Vec<usize>>,
    /// Proposals of the active transaction.
    staged: Vec<Vec<usize>>,
    /// The verified length ledger.
    ledger: LengthLedger,
    /// The next unused token; every token is unique, so a misplaced one is noticed.
    next_token: usize,
}

/// Executes the copies of a standard plan.
fn copy_segments(ring: &mut [Option<usize>], plan: &RingWritePlan, chunk: &[usize]) {
    for segment in plan.segments() {
        for (input, slot) in segment.input().zip(segment.physical()) {
            ring[slot] = Some(chunk[input]);
        }
    }
}

impl Rings {
    /// Creates empty rings.
    fn new(rows: usize, width: NonZeroUsize, capacity: usize) -> Self {
        Self {
            width,
            slots: vec![vec![None; width.get()]; rows],
            mirrored: vec![vec![None; 2 * width.get()]; rows],
            histories: vec![Vec::new(); rows],
            staged: vec![Vec::new(); rows],
            ledger: LengthLedger::new(capacity, rows),
            next_token: 0,
        }
    }

    /// Writes `chunk` after the committed tokens of `row` through mirrored plans.
    fn append_mirrored(&mut self, row: usize, chunk: &[usize]) {
        let start = self.histories[row].len();
        let segments = plan_mirrored_ring_write(start, chunk.len(), self.width).expect("fits");
        for segment in &segments {
            for destination in [segment.primary(), segment.mirror()] {
                for (input, slot) in segment.input().zip(destination) {
                    self.mirrored[row][slot] = Some(chunk[input]);
                }
            }
        }
    }

    /// Applies one step to ledger, slots, and token lists; a refused step changes nothing.
    fn apply(&mut self, step: &Step) {
        let rows = self.histories.len();
        let active = self.ledger.is_active();
        match step {
            Step::Append(counts) => {
                let Ok(next) = self.ledger.advanced(counts) else {
                    return;
                };
                self.ledger = next;
                for (row, &count) in counts.iter().enumerate() {
                    let chunk: Vec<usize> = (self.next_token..self.next_token + count).collect();
                    self.next_token += count;
                    if active {
                        self.staged[row].extend(chunk);
                        continue;
                    }
                    let start = self.histories[row].len();
                    let plan = plan_ring_write(start, count, self.width).expect("fits");
                    copy_segments(&mut self.slots[row], &plan, &chunk);
                    self.append_mirrored(row, &chunk);
                    self.histories[row].extend(chunk);
                }
            }
            Step::Begin => match self.ledger.begun() {
                Ok(next) => self.ledger = next,
                Err(violation) => assert_eq!(violation, LengthViolation::TransactionActive),
            },
            Step::Commit(raw) => {
                let accepted: Vec<usize> = (0..rows)
                    .map(|row| raw[row] % (self.staged[row].len() + 1))
                    .collect();
                let Ok(next) = self.ledger.committed_prefix(&accepted) else {
                    assert!(!active, "a valid prefix is accepted inside a transaction");
                    return;
                };
                self.ledger = next;
                for (row, &count) in accepted.iter().enumerate() {
                    let staged = core::mem::take(&mut self.staged[row]);
                    let plan =
                        plan_staged_ring_transaction(self.histories[row].len(), staged.len())
                            .expect("fits")
                            .commit_prefix(count, self.width)
                            .expect("the prefix is staged");
                    copy_segments(&mut self.slots[row], &plan, &staged);
                    self.append_mirrored(row, &staged[..count]);
                    self.histories[row].extend(&staged[..count]);
                }
            }
            Step::Rollback => {
                let Ok(next) = self.ledger.rolled_back() else {
                    assert!(!active);
                    return;
                };
                self.ledger = next;
                self.staged.iter_mut().for_each(Vec::clear);
            }
            Step::Truncate(dropped) => {
                let committed = self.ledger.committed().to_vec();
                let requested: Vec<usize> = committed
                    .iter()
                    .zip(dropped)
                    .map(|(&length, &count)| length - count.min(length))
                    .collect();
                let Ok(next) = self.ledger.truncated(&requested) else {
                    assert!(active);
                    return;
                };
                let unsafe_row = first_unsafe_ring_rewind(&committed, &requested, self.width.get());
                if let Some(row) = unsafe_row {
                    // Only the length would change, and the row would then
                    // read a token that it was meant to drop.
                    let shown = self.read(row, requested[row], self.width);
                    assert_ne!(
                        shown,
                        newest(&self.histories[row][..requested[row]], self.width)
                    );
                    return;
                }
                self.ledger = next;
                for (history, &length) in self.histories.iter_mut().zip(&requested) {
                    history.truncate(length);
                }
            }
            Step::Reorder(sources) => {
                let Ok(next) = self.ledger.reordered(sources) else {
                    assert!(active);
                    return;
                };
                self.ledger = next;
                self.slots = sources.iter().map(|&row| self.slots[row].clone()).collect();
                self.mirrored = sources
                    .iter()
                    .map(|&row| self.mirrored[row].clone())
                    .collect();
                self.histories = sources
                    .iter()
                    .map(|&row| self.histories[row].clone())
                    .collect();
            }
            Step::Reset => {
                let Ok(next) = self.ledger.reset() else {
                    assert!(active);
                    return;
                };
                self.ledger = next;
                self.histories.iter_mut().for_each(Vec::clear);
            }
        }
    }

    /// Reads the newest `window` positions below `length` from the ring of `row`.
    fn read(&self, row: usize, length: usize, window: NonZeroUsize) -> Vec<Option<usize>> {
        let plan = plan_ring_read(length, window, self.width).expect("the window fits");
        plan.segments()
            .iter()
            .flat_map(|segment| self.slots[row][segment.physical()].to_vec())
            .collect()
    }

    /// Checks that every read returns the newest tokens of the history and of the proposals.
    fn check(&self) {
        for row in 0..self.histories.len() {
            let history = &self.histories[row];
            let staged = &self.staged[row];
            assert_eq!(self.ledger.committed()[row], history.len());
            assert_eq!(self.ledger.proposal(row), staged.len());
            for window in (1..=self.width.get()).filter_map(NonZeroUsize::new) {
                assert_eq!(
                    self.read(row, history.len(), window),
                    newest(history, window)
                );
            }
            let slice: Range<usize> = plan_mirrored_ring_read(history.len(), self.width)
                .expect("the doubled width fits")
                .physical();
            assert_eq!(self.mirrored[row][slice], newest(history, self.width));

            let window = ring_working_window(history.len(), staged.len(), self.width.get());
            let kept = NonZeroUsize::new(window.committed_keep);
            let mut shown = kept.map_or_else(Vec::new, |kept| self.read(row, history.len(), kept));
            shown.extend(staged[window.staged_skip..].iter().copied().map(Some));
            let joined: Vec<usize> = history.iter().chain(staged).copied().collect();
            assert_eq!(shown, newest(&joined, self.width));
        }
    }
}

/// The last `min(len, window)` tokens, wrapped like ring slots.
fn newest(tokens: &[usize], window: NonZeroUsize) -> Vec<Option<usize>> {
    tokens[sliding_window_range(tokens.len(), window)]
        .iter()
        .copied()
        .map(Some)
        .collect()
}

/// Generates steps for `rows` rows, long enough to wrap small rings several times.
fn step(rows: usize) -> impl Strategy<Value = Step> {
    prop_oneof![
        5 => prop::collection::vec(0_usize..7, rows).prop_map(Step::Append),
        2 => Just(Step::Begin),
        2 => prop::collection::vec(0_usize..12, rows).prop_map(Step::Commit),
        1 => Just(Step::Rollback),
        1 => prop::collection::vec(0_usize..5, rows).prop_map(Step::Truncate),
        1 => prop::collection::vec(0..rows, rows).prop_map(Step::Reorder),
        1 => Just(Step::Reset),
    ]
}

proptest! {
    /// After any lifecycle, each row reads its own accepted tokens in order and nothing else.
    #[test]
    fn rings_hold_each_rows_history_through_random_lifecycles(
        (rows, steps) in (1_usize..4).prop_flat_map(|rows| {
            (Just(rows), prop::collection::vec(step(rows), 0..40))
        }),
        width in 1_usize..6,
        capacity in 1_usize..40,
    ) {
        let width = NonZeroUsize::new(width).expect("the range starts at one");
        let mut rings = Rings::new(rows, width, capacity);
        rings.check();
        for step in &steps {
            rings.apply(step);
            rings.check();
        }
    }
}
