//! Verus harness for the integer decisions of continuous batching.
//!
//! Verifies, in place, the specifications attached to `src/serving/plan.rs`:
//!
//! * `prompt_chunk`: the largest number of prompt tokens within the step's
//!   limit that leaves nothing or at least two tokens (`chunk_allowed`). With a
//!   limit of three or more it is never zero, so every prompt ends, and only a
//!   prompt of one token has a chunk of one.
//! * `plan_calls`: the split of the rows into model calls. The calls are
//!   ascending and disjoint, cover exactly the work, and contain an idle row
//!   only if they compute single tokens (`split_allowed`, `call_allowed`). No
//!   allowed split has a lower cost, and among those of equal cost later calls
//!   are longest (`later_calls_longer`). The proof follows the dynamic
//!   programme: each table entry describes a best split of its prefix
//!   (`entry_optimal`), and ending the search at a range that holds an idle row
//!   and a longer run loses no candidate (`lemma_mixed_ranges_end_the_search`).
//!   Costs above `usize::MAX` count as `usize::MAX`.
//! * `common_prefix`: both lists agree up to the returned length, and there one
//!   of them ends or they differ.
//! * `least_valuable` (with `is_worth_less`): a free row other than the
//!   exception of which no other one is worth less, the lowest of equals, or
//!   `None` exactly if there is no such row.
//! * `place` (with `best_source` and `taken_in_place`) and `place_in`: the row
//!   and the source of a new request follow the documented rule for every table
//!   of offers (`is_best_source`, `placed_from`, `placed_in`), the chosen row is
//!   free, and `None` means that no row is.
//! * `gather` (with `cheapest_range` and `range_cost`): `None` exactly if the
//!   running rows are neighbours. Otherwise the named rows are the first running
//!   one outside and the first free one inside the range that takes the fewest
//!   exchanges, then the fewest tokens to move, then is lowest
//!   (`is_cheapest_range`, `fills_range`). Exchanging them leaves exactly one
//!   exchange less (`lemma_gathering_takes_the_fewest_exchanges`), and no
//!   exchange of two rows can save more (`lemma_an_exchange_saves_at_most_one`),
//!   so carrying them out one after the other takes the fewest exchanges.
//! * `cut_point` (with `cuts_near`): the last point up to the shared length at
//!   which a prompt may pause without a piece of one token (`pause_allowed`), or
//!   `None` exactly if there is none.
//!
//! Not proved here: the scheduler, which holds the requests, prompts, and rows
//! and calls these functions (`src/serving/scheduler.rs`), and the engine with
//! its model calls and token choices (`src/serving/engine.rs`,
//! `src/serving/selection.rs`). The sibling `*_tests.rs` files cover those,
//! among them tests that compare every request with the same request alone.
//!
//! See `verus/README.md` for the method, toolchain, and command.

#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]
#![allow(unused)]

#[path = "../src/serving/plan.rs"]
pub mod plan;
