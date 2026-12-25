//! Verus harness for the Gemma configuration rules, rotary sets, and namespace detection.
//!
//! Verifies, in place, the specifications attached to
//! `src/models/gemma/architecture/rules.rs`, which decides what a serialized
//! configuration means and which of its faults is reported:
//!
//! - `sliding_layers`: a schedule is returned exactly when `layer_types` lists
//!   one known kind per layer or, without a list, the variant's period is
//!   positive; layer `l` then slides exactly when the list says so or
//!   `(l + 1) mod p != 0`. A wrong length is reported before the first unknown
//!   kind;
//! - `unsupported_directive`: the first directive that the graph cannot honor
//!   or the variant's reference never reads. When there is none, at most one
//!   of `rope_parameters` and `rope_scaling` is present and the default period
//!   is positive (`lemma_accepted_directives_have_a_period`), so the default
//!   schedule always exists;
//! - `required_null`: the first required field that a document sets to `null`;
//! - `rope_source`: which RoPE mapping the sliding and the global layers read,
//!   and that a form which the variant's reference would not read is refused.
//!   The global layers read every accepted mapping that can differ from default
//!   RoPE (`lemma_stated_rope_is_read`). Of one mapping per layer type they read
//!   their own entry, which stands for default RoPE when it is missing;
//!
//! and to `src/models/gemma/plan.rs` and the shared checkpoint extents it
//! re-exports (`src/models/shared/decoder_plan.rs`):
//!
//! - `sliding_by_pattern`: the overflow-free default local/global rule equals
//!   the reference's `(l + 1) mod p != 0` for every layer and every positive
//!   period;
//! - `default_period`: the period is 2 for Gemma 2 and the configured
//!   `sliding_window_pattern` (6 when absent) for Gemma 3, positive unless a
//!   configured zero (rejected first);
//! - `sliding_schedule`: the whole default schedule applies that rule to
//!   every layer, so the global layers are the 1-based multiples of the
//!   period and there are exactly `⌊L / p⌋` of them;
//! - `rotary_sets`, `rotary_set_count`, and `rotary_set_table`: every layer
//!   rotates (no NoPE layer) with its type's set, below the number of sets
//!   (one when shared, two otherwise); with shared sets every layer reads
//!   set 0, and otherwise two layers read the same set exactly when they
//!   have the same type; the runtime parameter table has exactly that many
//!   entries and the set a layer reads holds its own type's configuration,
//!   so no layer rotates with the other type's parameters;
//! - `unique_flag`: a checkpoint's namespace is selected exactly when one
//!   namespace's embedding is present, `Absent` and `Ambiguous` otherwise;
//! - `checkpoint_extent` and `projection_extent`: the contract's `u64`
//!   extents are exact, or name the `usize` or `u64` overflow.
//!
//! See `verus/README.md` for the method, toolchain, and command.
//!
//! The checkpoint extents and the counting vocabulary of the schedule proof
//! are the shared decoder planning (`src/models/shared/decoder_plan.rs`),
//! included at its crate path and re-verified here; `verus/models.rs` is its
//! home harness. The tensor code driven by these plans (the per-layer-type rotary
//! tables and sliding masks), the string matching that sets the namespace flags
//! and reads the names in `layer_types`, the error texts, and the mapping of
//! flags to `GemmaLayerType` remain covered by
//! `src/models/gemma/{config,architecture,checkpoint,model}_tests.rs` and the
//! tiny goldens in `tests/tiny_goldens_gemma.rs`.

#![allow(unused)]
// Loop invariants are attributes on `while` statements, which Verus parses as
// expression attributes; ordinary builds never see these attributes.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[path = "../src/models/shared/decoder_plan.rs"]
pub mod shared_decoder_plan;

/// Mirrors the crate paths `crate::models::*` used by the included files.
pub mod models {
    /// Model-independent family glue.
    pub mod shared {
        pub use crate::shared_decoder_plan as decoder_plan;
    }
    /// The Gemma family.
    pub mod gemma {
        pub use crate::plan;
    }
}

#[path = "../src/models/gemma/plan.rs"]
pub mod plan;

#[path = "../src/models/gemma/architecture/rules.rs"]
pub mod rules;
