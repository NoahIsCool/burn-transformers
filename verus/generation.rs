//! Verus harness for the generation coordinators' integer bookkeeping.
//!
//! Verifies, in place, the specifications attached to each included source:
//!
//! - `src/generation/bookkeeping.rs`: longest-suffix stop matching
//!   (`ends_with_stop`, `longest_stop_suffix`, smallest index on ties) and
//!   finish precedence (`stop_decision`: EOS, then the longest stop sequence,
//!   then the length budget); prefill chunk partitioning (`prefill_chunk_end`)
//!   and rectangular row spans (`row_span`, `matrix_row_span`, each error
//!   under its own condition); beam-row group preservation (`beam_row`, whose
//!   row lies in group `source`) and initial expansion
//!   (`fill_beam_expansion`); the beam candidate frontier capacity
//!   (`frontier_capacity`) and its partition into finalized and live ranks
//!   (`partition_frontier`: both strictly increasing, at most `beams` live);
//!   the explicit-position preflight (`next_position_after`) and the per-step
//!   advance of exactly the active positions (`advance_active_positions`); the
//!   cache-capacity preflight (`required_cache_capacity`: the exact sum
//!   `longest_prompt + max_new_tokens - 1`, `None` exactly on overflow); the
//!   accepted-prefix arithmetic of one speculative-decoding cycle
//!   (`speculative_commit`); and prompt-lookup drafting for one n-gram size
//!   (`prompt_lookup_span`, the earliest occurrence with a nonempty
//!   continuation, compared by `windows_equal`) and for the largest matching
//!   size of a range (`prompt_lookup_draft_span`).
//! - `src/generation/layout.rs`: exact valid-entry counts (`count_valid`),
//!   last valid indices (`last_valid`), and any-valid scans (`any_valid`) of
//!   row-major masks, with the first empty row reported (`fill_row_lengths`);
//!   prefill-chunk row activity (`chunk_activity`) and the skip, prefill, or
//!   decode choice (`chunk_call`); the hard-constraint and history-count
//!   scatter layouts (`push_constraint_row`, `push_history_row`: each row in
//!   its own `width`-wide segment, every entry kept, padded with no-op
//!   entries); the logit-bias layout (`repeat_row`: one row repeated exactly,
//!   no padding); the decode-step scatter (`record_scatter`: no-op entries for
//!   inactive rows); the per-step generated-length advance of active rows
//!   (`advance_generated_lengths`); the split of a packed selection readback
//!   into IDs and scores (`deinterleave`); the index of the first token
//!   (`first_outside_vocabulary`) or first active row's token
//!   (`first_active_outside_vocabulary`) outside the vocabulary; and the
//!   conversion of a history value into a vocabulary token ID
//!   (`history_token_id`).
//! - `src/generation/ngram.rs`: the prefix range under which a completed
//!   n-gram is recorded (`completed_ngram_prefix`); the lookup key before the
//!   next token (`ngram_lookup_start`, the same prefix); sorted, deduplicated
//!   follower insertion (`insert_follower`: the list stays strictly increasing
//!   and gains exactly the new token); and their combination: the list under
//!   the lookup key holds exactly the tokens whose n-gram already occurs in the
//!   row (`lemma_lookup_bans_exactly_the_repeats`).
//! - `src/generation/random.rs`: `splitmix64` computes exactly
//!   `mix(seed + gamma * (index + 1) mod 2^64)`; that draw is injective in the
//!   counter for every seed (`lemma_draws_are_distinct`: the finalizer is
//!   inverted round by round and `gamma` by its modular inverse), so a
//!   stream's `2^64` raw draws are pairwise distinct; advancing the counter
//!   adds `gamma` to the Weyl state (`lemma_counter_step_adds_gamma`), as the
//!   classic sequential generator does; `SplitMix64::new` (through
//!   `stream_start`) starts at position zero, `SplitMix64::position` reports
//!   the counter, and `SplitMix64::next_u64` returns the draw at its position
//!   and advances it by one, so the `k`-th draw of a new stream is
//!   `splitmix64(seed, k)`; the bits that a uniform keeps (`top_bits`) number
//!   buckets of equally many raw draws, and the F32 midpoint of a bucket fits
//!   the significand (`lemma_midpoints_fit_the_significand`).
//! - `src/generation/seq2seq/beams.rs`: which beam continues which. The ranked
//!   continuations of a source are split into the finished ranks inside the
//!   beam width and the best live ones (`split_ranked`); a full frontier of
//!   `K * (E + 1)` distinct continuations always fills all `K` beams
//!   (`lemma_full_frontiers_fill_every_beam`). `plan_step` gives row
//!   `source * K + slot` the cached row, token, and position of its successor
//!   and leaves every other row alone, so a parent always belongs to the same
//!   source (`lemma_parents_stay_with_their_source`) and the cache of every
//!   live row holds exactly the tokens of the hypothesis kept there
//!   (`lemma_cached_rows_hold_their_hypotheses`). Both hold for every number of
//!   steps (`lemma_every_search_keeps_hypotheses_with_their_source`,
//!   `lemma_every_search_keeps_caches_and_hypotheses_together`). The stopping rule
//!   (`source_stops`), the live rows (`live_rows`), the order of equal scores
//!   (`tie_order`, that of the flattened score matrix by
//!   `lemma_tie_order_is_the_flat_order`), and the checks of the configuration
//!   (`config_fault`), the cache (`expanded_rows`), and the encoder output
//!   (`encoder_fault`) are exact, each check with its first broken rule.
//! - `src/generation/speculative/cycle.rs`: a greedy verdict emits the target's
//!   choice whether it accepts or rejects (`greedy_verdict`, behind
//!   `Verdict::greedy`), so a greedy cycle publishes exactly the tokens of
//!   greedy decoding for every drafter, and the commit keeps all of them but
//!   the last in the target cache
//!   (`lemma_greedy_cycles_publish_the_greedy_tokens`). Greedy decoding can
//!   resume after any cycle, so a generation of any number of cycles publishes
//!   the greedy text (`lemma_greedy_generations_publish_the_greedy_tokens`).
//!   `prompt_lookup_draft` returns the slice that `prompt_lookup_draft_span`
//!   describes, empty exactly if no size has a match or no token may be drafted.
//!
//! Not proved here: the Burn-driven causal, sequence-to-sequence, and
//! speculative coordinators that call these cores
//! (`src/generation/causal.rs`, `seq2seq.rs`, `speculative.rs`), the per-row
//! token history (`history.rs`) and host metadata readbacks (`metadata.rs`),
//! the floating-point part of a uniform (`interior_unit_f32`, `unit_f64`), the
//! scores of beam search and their ranking, and the floating-point logits
//! processing, sampling, and stochastic acceptance test (`src/generation.rs`,
//! `speculative.rs`). The sibling `*_tests.rs` files,
//! `src/generation_tests.rs`, and the algebraic properties in
//! `tests/generation_properties.rs` cover those.
//!
//! See `verus/README.md` for the method, toolchain, and command.

#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]
#![allow(unused)]

#[path = "../src/generation/bookkeeping.rs"]
pub mod bookkeeping;

#[path = "../src/generation/layout.rs"]
pub mod layout;

#[path = "../src/generation/ngram.rs"]
pub mod ngram;

#[path = "../src/generation/random.rs"]
pub mod random;

#[path = "../src/generation/seq2seq/beams.rs"]
pub mod beams;

#[path = "../src/generation/speculative/cycle.rs"]
pub mod cycle;

/// Mirrors the crate paths `crate::generation::*` used by the nested sources.
pub mod generation {
    pub use crate::{bookkeeping, layout};
}
