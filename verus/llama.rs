//! Verus harness for the Llama family's translation rules, schedule, cache
//! layout, and batched-step planning, and for the resolution of absent
//! configuration extents.
//!
//! Verifies, in place, the specifications attached to
//! `src/models/llama/architecture/rules.rs`, which decides how an untrusted
//! configuration becomes a topology:
//!
//! - `layer_schedule` returns a schedule exactly when no `ScheduleFault`
//!   applies, and otherwise the first one in the documented order. A schedule
//!   has one entry per layer; the layer rotates exactly when the explicit
//!   `no_rope_layers` list or SmolLM3's period says so, and it has a window
//!   exactly when `layer_types` or the variant's default rule makes it slide,
//!   which is then the one positive window that `applied_window` selects;
//! - `lemma_schedule_fits_one_ring`: `plan_ring` accepts the reach of every
//!   accepted schedule at every cache capacity, so the decode cache of a
//!   validated model never meets conflicting windows or a chunked layer;
//! - `attention_bias` and `mlp_bias` give each projection the bias that the
//!   variant's reference gives it, and refuse exactly the serialized flags
//!   that contradict a bias which that reference hard-codes;
//!
//! to `src/models/config/defaults.rs`, shared by the Llama family, Gemma, and
//! gpt-oss: `resolve_extents` applies a constructor default exactly when the
//! key is absent, derives the key/value heads and the head width exactly for an
//! explicit `null` or an absent key without a default, and keeps every stated
//! number, zero included; `lemma_derived_heads_fit` shows that derived heads
//! divide evenly and span at most the residual width;
//!
//! and to `src/models/llama/plan.rs` with the shared planning it re-exports
//! (`src/models/shared/decoder_plan.rs`, and `signed_indices` of
//! `src/models/shared/plan.rs`):
//!
//! - schedules: the SmolLM3 NoPE period rule (`rotary_by_interval`) and the
//!   Qwen sliding-layer rule (`sliding_from_layer`), and the whole-model
//!   schedules built from them: `interval_rotary_flags` equals
//!   `(l + 1) mod k != 0` per layer and has exactly `⌊L / k⌋` NoPE layers;
//!   `listed_rotary_flags` accepts an explicit `no_rope_layers` list exactly
//!   when every entry is 0 or 1; `suffix_sliding_flags` makes Qwen's default
//!   sliding layers the suffix `l >= max_window_layers`;
//!   `nope_sliding_flags` makes SmolLM3's sliding layers its NoPE layers when
//!   enabled; and `first_set` reports the first sliding layer without a
//!   window. `derived_head_dim` is `hidden / heads` (zero without heads); the
//!   checkpoint contract's extents are exact (`checkpoint_extent` is
//!   `Some(v)` exactly when `v` fits `u64`, and `projection_extent` is
//!   exactly `heads · head_dim` or names the `usize` or `u64` overflow);
//! - cache layout: `plan_ring` puts exactly the layers sliding over
//!   `0 < W < capacity` keys in the ring, succeeds exactly when no layer is
//!   chunked and all ring windows agree (reporting the first offending layer
//!   otherwise), and returns the shared window (zero exactly when the ring is
//!   empty); `cache_slots` numbers each group's layers by an
//!   order-preserving bijection onto `0..size`, and the two sizes partition
//!   the layers; `group_indices` numbers the allocated groups densely, full
//!   storage first; `truncation_leaves_bytes` is exactly "some row is
//!   shortened to a nonzero length", the condition that clears clean tails;
//! - rotary sets: `used_rotary_sets` marks set `s` exactly when some layer
//!   rotates with it, so each call evaluates exactly the tables it needs;
//!   `tightest_limit` returns the first used set with the smallest
//!   cached-context limit (`Iterator::min_by_key`'s choice), `None` exactly
//!   when no used set has one; `widest_context` is the largest active row's
//!   context, 1 when no row is active;
//! - batched steps: `plan_step` plans the whole `[batch, Q]` block. It fails
//!   with `NoActiveRow` exactly when no row has a token; otherwise it
//!   succeeds exactly when every row's positions are representable (its end
//!   fits `usize` and its fill position fits `i64`), and else reports the
//!   first unrepresentable row's error. When every row is a run it slices the
//!   minimal input window `[lo, hi)` (some row starts at `lo`, some ends at
//!   `hi`) and places row `b`'s `k`-th valid column at slot `c_b + k` (input
//!   column `lo + c_b + k`); otherwise it gathers into a block as wide as the
//!   longest row with every `c_b = 0`; every row fits (`c_b + n_b <= Q`),
//!   which discharges the contracts of the per-row plans it composes.
//!   `plan_row_step` succeeds exactly when the row's positions are
//!   representable and gives it exactly its slot positions (as `i64`), slot
//!   flags `c_b <= t < c_b + n_b`, restoring gather, compaction gather, and
//!   in-range last-token slot; `signed_indices` converts gather indices to
//!   `i64` exactly or rejects the batch. The per-row plans are the
//!   contiguous-run test (`is_one_run`), the cache positions of a block's
//!   slots (`slot_positions`: exact `start + (t - column)` inside the run,
//!   the fill position elsewhere, and no overflow), the compaction gather of
//!   interior-padded rows (`compaction_sources`), and the two restoring
//!   gathers (`scatter_sources` from a compact row, and `restore_slots` from a
//!   run at any block offset) with their appended zero slot.
//!
//! See `verus/README.md` for the method, toolchain, and command.
//!
//! The family plan reuses the shared decoder planning
//! (`src/models/shared/decoder_plan.rs`: `cache_slots`, `group_indices`,
//! `truncation_leaves_bytes`, `widest_context`, the checkpoint extents,
//! `derived_head_dim`, and the counting vocabulary of their proofs) and the
//! shared `signed_indices` (`src/models/shared/plan.rs`); both are included
//! at their crate paths and re-verified here, and `verus/models.rs` is
//! their home harness. The Burn tensor programs driven by these plans (block slices and
//! gathers, cache write-ahead and ring segments, masks, and the restoring
//! gather) remain covered by `src/models/llama/model/step_tests.rs` and the
//! parity tests in `src/models/llama/model/decode_tests.rs`; the mapping from
//! `AttentionConnectivity` to the plan's `LayerReach` and the cache
//! specifications built from the plan are covered by the decode tests.

#![allow(unused)]
// Loop invariants are attributes on `while` statements, which Verus parses as
// expression attributes; ordinary builds never see these attributes.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[path = "../src/models/shared/decoder_plan.rs"]
pub mod shared_decoder_plan;

#[path = "../src/models/shared/plan.rs"]
pub mod shared_plan;

/// Mirrors the crate paths `crate::models::*` used by the included files.
pub mod models {
    /// Model-independent family glue.
    pub mod shared {
        pub use crate::shared_decoder_plan as decoder_plan;
        pub use crate::shared_plan as plan;
    }
    /// The Llama family.
    pub mod llama {
        pub use crate::plan;
    }
}

#[path = "../src/models/llama/plan.rs"]
pub mod plan;

#[path = "../src/models/llama/architecture/rules.rs"]
pub mod rules;

#[path = "../src/models/config/defaults.rs"]
pub mod defaults;
