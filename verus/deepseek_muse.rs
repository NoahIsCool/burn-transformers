//! Verus harness for DeepSeek-V2 and Muse-Glimmer family logic.
//!
//! Verifies, in place, the specifications attached to
//! `src/models/deepseek_v2/plan.rs`:
//!
//! * `sparse_layer` is exactly the `moe_layer_freq` / `first_k_dense_replace`
//!   rule, `any_sparse_layer` decides whether some layer qualifies, and
//!   `sparse_layer_count` counts exactly the layers that do;
//! * `eligible_experts` is exactly `(experts / groups) * top_groups` or
//!   reports overflow;
//! * `latent_cache_bytes` accepts a latent cache exactly when every
//!   intermediate product (`batch * capacity`, then `* width`, `* layers`,
//!   and `* scalar_bytes`) is representable and one layer's
//!   `batch * capacity * width` elements fit `i32::MAX`, each error naming the
//!   first failing check; it returns the exact total bytes and the per-token
//!   bytes `width * layers * scalar_bytes` (saturated at `usize::MAX`, and
//!   exact with `total = batch * capacity * per_token` whenever the cache has
//!   a row and a slot), which the decode state stores as its byte accessors;
//! * `first_edited_after` and `first_edited_within` keep a lower bound on the
//!   edited slots of a row (`bounds_edits`) through appended passes and removed
//!   tokens, and give it up only when no edited slot is left;
//!
//! the ordered tensor lists of both checkpoint contracts,
//! `src/models/{deepseek_v2,muse_glimmer}/checkpoint/inventory.rs`:
//!
//! * DeepSeek-V2's `inventory` is, for every depth, sparse schedule, expert
//!   count, query bottleneck, projection bias, correction bias, and tie,
//!   exactly the embedding, each layer's norms, latent attention
//!   (`push_attention`), and dense or expert networks (`push_feed_forward`,
//!   every expert once and in order), the final norm, and the head, without a
//!   repeated entry; `tensor_count` returns its exact length without building
//!   it, or `None` exactly when that exceeds `usize::MAX`;
//! * Muse-Glimmer's `inventory` is likewise exact (`push_layer` lists one
//!   layer) and holds `3 + L (12 + 4 b)` distinct entries, `b = 1` with
//!   projection biases;
//! * in both, only the head of a tied model reads another entry's storage;
//!
//! and the specifications attached to `src/models/muse_glimmer/schedule.rs`:
//!
//! * `is_global_layer` is the backward-counted `(n - 1 - i) mod 4 = 0` rule
//!   without underflow, and the last layer is always global;
//!   `derived_global_layers` builds the whole schedule, which holds exactly
//!   `ceil(n / 4)` global layers;
//! * `group_slots` gives every layer the number of earlier layers of its kind,
//!   so each cache group's slots are dense and strictly increasing in layer
//!   order (an injective schedule);
//! * `ring_chunk_keys` returns, for cached sliding attention over
//!   `[ring history | fresh block]`, a key slice that contains every fresh key
//!   visible to the chunk's rows, the whole ring while any row can still see
//!   history, no history otherwise, and at most `H + W - 1 + rows` keys;
//!   every fresh key it covers is visible to some row, so without history
//!   it is exactly the rows' window union, and it leaves the history out
//!   exactly when no row sees its newest entry;
//! * `lemma_chunks_cover_visible_keys`: whatever chunk sizes the policy
//!   chose, each query lies in exactly one chunk, whose key slice holds every
//!   key that the query sees, for the aligned slices of stateless and hooked
//!   passes as well as for ring slices;
//! * `planning_bound` is exactly the saturating per-rule formula clamped to
//!   `K`, and no ring slice (or aligned window union of `rows + W - 1` keys)
//!   of a chunk the policy admits exceeds it;
//! * `prefix_chunk_limit` returns the chunk's last row limit exactly when
//!   the limits cover every query row within `1..=K`, and nondecreasing
//!   limits make it cover every row of the chunk; `plane_elements` is the
//!   exact checked product of a score plane's extents;
//! * `cache_groups` counts each layer kind exactly, allocates the ring
//!   (group `0`) exactly with local layers and a non-zero window and the full
//!   group after it exactly with global layers, and maps every layer to its
//!   kind's existing group and dense slot.
//!
//! The batched-row host plan both families drive their cached steps with,
//! `src/models/shared/block_plan.rs`, is family-independent and verified by
//! `verus/models.rs`. `src/models/config/plan.rs`, whose `moe_inventory` sums
//! DeepSeek-V2's count, is included at its crate path and re-verified here,
//! with `verus/config.rs` as its home harness. See `verus/README.md` for the method, toolchain, and
//! command. Burn tensor programs driven by these plans (gathers, scatters,
//! cache writes, and attention) remain covered by the Rust tests, in
//! particular `batched_rows_match_independent_rows`.

#![allow(unused)]
// Loop invariants are attributes on `while` statements, which Verus parses as
// expression attributes; ordinary builds never see these attributes.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[path = "../src/models/config/plan.rs"]
pub mod config_plan;

#[path = "../src/models/deepseek_v2/plan.rs"]
pub mod deepseek_plan;

/// Mirrors the crate paths that the DeepSeek inventory uses.
pub mod models {
    /// Shared configuration arithmetic.
    pub mod config {
        pub(crate) use crate::config_plan::{MoeInventory, moe_inventory, spec_moe_inventory};
    }
    /// The family's proven schedule.
    pub mod deepseek_v2 {
        pub use crate::deepseek_plan as plan;
    }
}

#[path = "../src/models/deepseek_v2/checkpoint/inventory.rs"]
pub mod deepseek_inventory;

#[path = "../src/models/muse_glimmer/schedule.rs"]
pub mod schedule;

#[path = "../src/models/muse_glimmer/checkpoint/inventory.rs"]
pub mod muse_inventory;
