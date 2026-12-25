//! Verus harness for the integer cores and decisions of model-configuration validation.
//!
//! Verifies, in place, the specifications attached to
//! `src/models/config/geometry.rs`, the verdicts on the extents that a
//! decoder declares:
//!
//! * `geometry_fault`: accepted exactly when every listed extent is positive,
//!   the depth and an optional expert count lie in `1..=maximum`, and the
//!   query heads form equal, non-empty groups over the key/value heads;
//!   otherwise the first zero extent, then the depth, then the experts, then
//!   the head grouping is reported;
//! * `matrix_fault`: accepted exactly when `V · H` and `H · I` fit `usize`, so
//!   (`lemma_token_row_in_table`) every token ID below `V` reads one whole row
//!   inside the embedding table without overflow;
//! * `inventory_fault`: together with `moe_inventory` a checkpoint contract is
//!   accepted exactly when its true length is within the tensor limit
//!   (`lemma_inventory_verdict_is_exact`);
//!
//! and to `src/models/config/plan.rs`:
//!
//! * `mrope_section_fault`: multimodal RoPE sections are accepted exactly when
//!   they are non-empty, positive, and `2 * sum(sections)` equals the rotary
//!   width (an overflowing sum or doubling is a mismatch); empty or zero
//!   sections are reported before a width mismatch;
//! * `divisibility_fault`: grouped heads are accepted exactly when both counts
//!   are non-zero and the remainder is zero, with the exact quotient
//!   `numerator = groups * denominator` and `groups >= 1`; faults follow the
//!   order zero numerator, zero denominator, remainder;
//! * `token_id_fault`: a token-ID field is accepted exactly when it is
//!   non-empty and every ID is below the vocabulary size, emptiness being
//!   reported before an out-of-range ID;
//! * `original_context_fits`: exactly `0 < original <= max_position_embeddings`;
//! * `resolve_original_context`: the trained RoPE context follows the
//!   precedence table (`spec_resolved_original`), is positive, and every
//!   rejection (nested zero, per-layer or flat conflict under the reject
//!   policy, resolved zero) holds exactly in check order with its values;
//! * `infinity_token_starts` (with `infinity_at` and the one-byte automaton
//!   step `lexer_advance`, which equals `lexer_step`): the legacy `Infinity`
//!   lexer lists exactly the token starts outside JSON strings, as defined by
//!   the string/escape automaton `lexer_state` (sound: each listed offset
//!   starts a token outside a string; complete: every such start is listed),
//!   in increasing order and at least eight bytes apart, so the caller's
//!   slices are ordered and non-overlapping;
//! * `count_fault`: a layer or expert count is accepted (`None`) exactly when
//!   `1 <= value <= maximum`; a zero is reported before an excess;
//! * `moe_inventory`: with `L` layers of which `S <= L` are sparse and `E`
//!   experts, the result is
//!   `Some(fixed + L·p_l + S·(p_s + E·p_e) + (L - S)·p_d)` exactly when that
//!   total fits `usize`, and `None` otherwise.
//!
//! and to `src/models/config/rope/rules.rs`, the decisions about serialized
//! RoPE metadata:
//!
//! * `rotary_width`: a mapping is accepted exactly when it violates none of 24
//!   rules, and otherwise the first violated rule is reported. What an accepted
//!   mapping guarantees (`describes_rotation`): an even number of at least two
//!   rotated channels that fits the head, the whole head for proportional RoPE;
//!   multimodal sections that cover them; one usable LongRoPE factor per rotated
//!   pair in both tables; and a trained context in
//!   `1..=max_position_embeddings` for every extrapolating algorithm;
//! * `AlgorithmField::is_read_by` and `first_unread_field`: which algorithm
//!   reads which field equals the table `is_read`, and `None` is returned
//!   exactly when every stated field is read, otherwise the first unread one in
//!   schema order; `first_unread_mrope_field` does the same for the multimodal
//!   fields;
//! * `resolve_sources`: a value stated in two places is refused exactly when
//!   the values differ and the policy says so, and the result is always a
//!   stated one;
//! * `head_rotation`, `conflicting_original`, and `yarn_truncation`: exactly
//!   which partial factor, trained context, and rounding flag has no effect;
//! * `yarn_amplitude_source` and `corrects_softmax`: what sets YaRN's amplitude
//!   under both `mscale` conventions, the first key that this leaves unread, and
//!   when the softmax reads `mscale_all_dim`;
//! * `mapping_shape`: an object holds one mapping per layer type exactly when it
//!   has entries and all of them are objects.
//!
//! Not proved here: serde decoding, floating-point checks (theta, factors, and
//! the partial rotary product, whose verdicts `rotary_width` takes as inputs),
//! the string-keyed per-layer-type lookups, and the `ConfigError`/`Error`
//! construction in the callers, which the unit tests in
//! `src/models/config_tests.rs` and `src/models/config/*_tests.rs` cover.
//!
//! See `verus/README.md` for the method, toolchain, and command.

#![allow(unused)]
// Loop invariants are attributes on `while` statements, which Verus parses as
// expression attributes; ordinary builds never see these attributes.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[path = "../src/models/config/plan.rs"]
pub mod plan;

#[path = "../src/models/config/geometry.rs"]
pub mod geometry;

/// Mirrors the crate paths `crate::models::*` used by the included files.
pub mod models {
    /// Shared configuration machinery.
    pub mod config {
        pub use crate::plan;
    }
}

#[path = "../src/models/config/rope/rules.rs"]
pub mod rope_rules;
