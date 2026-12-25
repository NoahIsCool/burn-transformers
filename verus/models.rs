//! Verus harness for model-family glue shared by every architecture.
//!
//! Verifies, in place, the specifications attached to
//! `src/models/shared/plan.rs`:
//!
//! - `valid_columns`: a mask row compacts to exactly the recursive list of
//!   its valid columns (`spec_valid_columns`), which is strictly increasing,
//!   in range, and contains every valid column;
//! - `plan_scatter` and its helpers `is_sorted_unique_below` (its exact
//!   precondition check), `is_single_run`, and `gather_sources`: scatter
//!   plans restore the rectangular layout (identity, one contiguous run, or a
//!   gather map with an appended zero row), and the identity or a single run
//!   is chosen whenever it applies;
//! - `row_valid_columns`, `plan_row_grid`, and `row_last_columns`: every row
//!   of an optional `[batch, sequence]` mask lists exactly its valid columns
//!   (with its count), and reports its last valid column or `sequence - 1`
//!   when empty (dense when no mask);
//! - `row_contexts` and `plan_host_rows` (with `list_lengths` and
//!   `contains_zero`): the host side of every stateful prefill and decode
//!   call returns exactly the specified outcome, with errors in precedence
//!   order (rejected empty row, first impossible append, first row with an
//!   out-of-range valid token, out-of-range valid position, or
//!   unrepresentable extent, where an explicit-position row succeeds only
//!   when `1 + max p` is a positive `usize`, with or without a position
//!   limit) and otherwise the per-row columns, counts, last columns, and
//!   rotary extents `1 + max p` or `L + n`;
//! - `split_readback`: the fused readback splits into its mask, token, and
//!   position segments exactly;
//! - `plan_last_selection`, `positions_within`, and `last_valid_column`:
//!   logits selections are classified and validated exactly;
//! - `count_fills_width`, `signed_indices`, `implicit_positions`,
//!   `context_from_maximum`, `range_within`, `value_range`, and
//!   `plan_appends`: padding detection, signed index conversion, implicit
//!   cached positions `baseline + k`, the rotary extent `max + 1`, attained
//!   value ranges over valid columns, and per-row cache appends against a
//!   capacity are exact and overflow-free;
//! - `active_row_contexts`: the active rows of a stateful call are listed
//!   exactly once each, in order, with their rotary extents.
//!
//! It also verifies `src/models/shared/load_audit.rs`: `payload_totals`
//! returns the exact sum (or reports `u64` overflow) and the attained maximum
//! of quantized payload byte counts, and `equivalence_reads` is exactly `2 n`
//! or reports overflow, as `LoadedModel` audits require.
//!
//! Finally, it verifies `src/models/shared/block_plan.rs`, the host planning
//! of batched stateful blocks shared by DeepSeek-V2 and Muse Glimmer:
//!
//! - `row_maps` gathers exactly the valid columns into the first `n` block
//!   entries (padding entries gather `c_0`, or `0` for an empty row) and
//!   scatters each valid column back to its entry, every other column to the
//!   zero row `T`, so gathering any row and scattering it again keeps its
//!   valid columns and zeroes all others;
//! - `batch_extents` returns exactly the widest row `T = max_b n_b` and the
//!   furthest cache end `E = max_b (L_b + n_b)` (both attained, zero for no
//!   rows), failing only on a length mismatch or an overflowing end;
//! - `key_limits` returns nondecreasing limits in `1..=E` that are exactly
//!   `max(1, max_{j <= i, n_b > j} (L_b + j + 1))`: they cover every active
//!   row's causal key prefix and are attained by one, so bounded attention
//!   reads no key a query prefix cannot see;
//! - `query_slots` places entry `k < n_b` of row `b` at cache slot `L_b + k`
//!   and padding entries at `L_b`, within the key extent;
//! - `identity_layout`, `query_validity`, and `implicit_positions` decide the
//!   identity packing, the validity `k < n_b`, and the implicit positions
//!   `L_b + k` (zero at padding) exactly; `clamp_limits` keeps limits
//!   nondecreasing and in `1..=K`, and `read_limits` never drops a key below
//!   a query's limit: slot-ordered reads keep the clamped limits, ring-ordered
//!   reads keep every key;
//! - `rotary_contexts` returns the first active row's context (at least one),
//!   whether every active context equals it, and each row's own context;
//!   `first_uncacheable_context` names the first active row with cached keys
//!   whose context passes a rotary configuration's cached-context limit.
//!
//! Index conversion for the uploaded block maps reuses the verified
//! `plan::signed_indices` above.
//!
//! It verifies `src/models/shared/decoder_plan.rs`, the planning shared by
//! the dense cached decoders (Llama family, Gemma, gpt-oss):
//!
//! - `cache_slots` numbers each cache group's layers (full storage and
//!   sliding ring) by an order-preserving bijection onto `0..size`, and the
//!   two sizes partition the layers; `group_indices` numbers the allocated
//!   groups densely, full storage first; `truncation_leaves_bytes` is
//!   exactly "some row is shortened to a nonzero length", the condition that
//!   clears a decode state's clean tails;
//! - `widest_context` is the largest active row's context, 1 when no row is
//!   active;
//! - `checkpoint_extent` is `Some(v)` exactly when `v` fits `u64`,
//!   `projection_extent` is exactly `heads · head_dim` or names the `usize`
//!   or `u64` overflow, and `derived_head_dim` is `hidden / heads` (zero
//!   without heads).
//!
//! The Llama, Gemma, and gpt-oss harnesses include the same file at its
//! crate path, because their plans reuse its counting vocabulary, and
//! re-verify it.
//!
//! It verifies the host decisions behind every family's input checks and
//! logits requests, which live next to the Burn code that carries them out:
//!
//! - `src/models/shared/checks/readback.rs`, the bookkeeping of the fused
//!   validation readback: each registration of a `CheckList` takes the next
//!   slots (two for a value range, one for a row count, `B·S` for a mask), so
//!   handles never share a slot and stay inside the readback;
//!   `first_failed` returns the first registered check that the readback
//!   violates and nothing exactly when all hold; `Readout` returns each
//!   handle's own values and exactly the valid columns of every mask row.
//!   Lemmas state what the reductions decide: attained extremes lie in
//!   `0..limit` exactly when every element does, and the smallest row count is
//!   positive exactly when every row has a valid token and equals the width
//!   exactly when no row is padded;
//! - `src/models/shared/checks/layout.rs`: `layout_fault` returns the first
//!   violated rule in the order empty grid, device of the tokens, device then
//!   grid of the mask, device then grid of the positions; without a fault all
//!   supplied tensors cover one non-empty grid on the model's device;
//! - `src/models/shared/input/policy.rs`: `position_source` picks a tensor
//!   program that computes, at every column of every row, the documented
//!   position for any combination of explicit positions, mask, numbering, and
//!   padding policy (ordinals of a dense row are its columns);
//! - `src/models/shared/logits/columns.rs`: `column_read` picks a tensor
//!   program that reads exactly the requested columns of every row, and the
//!   first maximum of the scores `m[t] ? t : -1` is the row's last valid
//!   column (column `0` of a row without a valid token).
//!
//! It verifies `src/models/shared/speculation.rs`, the host decisions of a
//! speculative-decoding cycle that Qwen3.5 and Nemotron-H share:
//!
//! - `staged_tokens` (with `within_vocabulary`) returns the first violated
//!   rule of a cycle's request in the order prompt length, history
//!   vocabulary, lead vocabulary, hidden-state shape, `K + 1` overflow, and
//!   staging capacity, or exactly `K + 1`;
//! - `begin_verification`, `step`, `accept`, and `close`: a caller that
//!   answers every request is asked about the drafts in order and about none
//!   twice, about none after the first rejection or accepted end-of-sequence
//!   token, and for a bonus token exactly when every draft was accepted
//!   without one;
//! - `settle` emits exactly the lead, the accepted drafts, and the target's
//!   own token if there is one. The accepted-prefix arithmetic of
//!   `src/generation/bookkeeping.rs` (whose home harness is
//!   `verus/generation.rs`; it is re-verified here) never refuses the outcome
//!   of a settled cycle with drafts, both caches keep all emitted tokens but
//!   the last, and those are a prefix of the staged tokens;
//! - `lemma_cycles_chain`: across cycles no token is emitted twice or skipped,
//!   the target cache again holds exactly the caller's next history, and the
//!   draft cache one token less; `lemma_greedy_cycle_is_lossless`: every token
//!   that a greedy cycle emits after its lead is the target's choice after all
//!   tokens before it, as when decoding one token at a time, provided that one
//!   pass over the staged tokens makes the choices of one pass per token.
//!
//! It verifies `src/models/shared/staging.rs`: `overridden_layers` refuses the
//! attention overrides of a staged stack exactly when one of them addresses no
//! layer of the stack, and otherwise marks exactly the addressed layers.
//!
//! See `verus/README.md` for the method, toolchain, and command.
//!
//! The planning files are dependency-free, so each is included as a single
//! module. Burn tensor programs driven by these plans (reductions, selection,
//! concatenation, gathers and scatters, cache writes, attention, and the fused
//! validation readback itself) and the shape preconditions established by
//! the unverified callers (`[batch, sequence]` host buffers, one cursor per
//! row, and a readback of one value per registered element, checked there at
//! runtime) remain covered by the Rust tests below `src/models/shared/` and
//! every family's parity suite.
//! `verus/nemotron.rs` includes the same planning file at its crate path and
//! re-verifies it alongside the Nemotron-H plans.

#![allow(unused)]
// Loop invariants are attributes on `while` statements, which Verus parses as
// expression attributes; ordinary builds never see these attributes.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[path = "../src/models/shared/plan.rs"]
pub mod plan;

#[path = "../src/models/shared/load_audit.rs"]
pub mod load_audit;

#[path = "../src/models/shared/block_plan.rs"]
pub mod block_plan;

#[path = "../src/models/shared/decoder_plan.rs"]
pub mod decoder_plan;

/// Mirrors the crate path `crate::models::shared::plan` that the check and
/// selection files use.
pub mod models {
    /// Model-independent family glue.
    pub mod shared {
        pub use crate::plan;
    }
}

#[path = "../src/generation/bookkeeping.rs"]
pub mod bookkeeping;

/// Mirrors the crate path of the commit arithmetic that the speculative cycle uses.
pub mod generation {
    /// Family-independent pieces of speculative decoding.
    pub mod speculative {
        pub use crate::bookkeeping::{SpeculativeCommit, SpeculativeOutcome, speculative_commit};
    }
}

#[path = "../src/models/shared/speculation.rs"]
pub mod speculation;

#[path = "../src/models/shared/staging.rs"]
pub mod staging;

#[path = "../src/models/shared/checks/readback.rs"]
pub mod readback;

#[path = "../src/models/shared/checks/layout.rs"]
pub mod layout;

#[path = "../src/models/shared/input/policy.rs"]
pub mod policy;

#[path = "../src/models/shared/logits/columns.rs"]
pub mod columns;
