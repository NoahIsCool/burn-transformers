//! Verus harness for position planning: indices, buckets, and context limits.
//!
//! Verifies, in place, the specifications attached to:
//!
//! * `src/position/index_plan.rs`: `mrope_frequency_axis` (multimodal-RoPE
//!   axis selection) equals `spec_mrope_axis` without overflow, and
//!   `lemma_mrope_axis_counts` proves that the first `half` frequencies give
//!   height `min(h, (half + 1) / 3)`, width `min(w, half / 3)`, and temporal
//!   the rest, so sections that sum to `half` within those limits receive
//!   exactly their counts (`lemma_mrope_sections_receive_their_counts`);
//!   `mrope_section_total` is the exact section sum or `None` on overflow;
//!   `rotary_operand_fits` and `split_half_width_fits` are exactly the rotary
//!   shape relations; `relative_table_length` is exactly `Q + K - 1` (`None`
//!   exactly for an empty axis or an unrepresentable length), and
//!   `relative_table_index` equals `spec_relative_table_index` without
//!   overflow and stays inside the table (the bias computes each row start
//!   with it); `lemma_relative_table_entries_are_read` shows every entry is
//!   read by some pair; `plan_relative_table` takes its length from
//!   `relative_table_length`, accepts exactly the representable
//!   `[query, key]` geometries with a query offset (faults in check order),
//!   returns the exact length and anchor, and proves that pair `(i, j)` reads
//!   the entry whose anchor displacement is `j - (offset + i)`;
//!   `relative_bias_shape_fault` reports the first failed learned-table shape
//!   check;
//! * `src/position/t5.rs`: `checked_bucket_geometry` (behind
//!   `T5RelativePositionBuckets::new`) accepts exactly the valid geometries
//!   and otherwise returns the first failed check with its values;
//!   `signed_direction_distance` and `position_direction_distance` return the
//!   direction `key > query` and the exact distance `|key - query|` (including
//!   `i64::MIN` and the whole `usize` range); `combine_bucket` equals the
//!   reference formula `spec_bucket` for any distance and proposed
//!   logarithmic offset, so it is a valid table index on the correct side of
//!   a bidirectional table, exact for short distances, `min(E + offset,
//!   B - 1)` in the logarithmic region, and zero for causal future keys;
//!   `logarithmic_region` asks for the logarithm exactly where the reference
//!   formula reads it, always with `d >= E >= 1`;
//!   `lemma_bucket_monotone` proves buckets are monotone in distance within a
//!   direction for any monotone offset proposal, and
//!   `lemma_anchor_row_serves_every_pair` that the row of the last query holds
//!   the bucket of every `(query, key)` pair at any query offset;
//! * `src/position/ids.rs`: `derive_batched_position_ids` and
//!   `derive_position_ids` (batched and single-row position-ID derivation)
//!   have no overflow or out-of-bounds access, emit `batch * sequence`
//!   outputs, place each valid token at its row start plus the number of
//!   earlier valid tokens and padding at the sentinel, report errors in a
//!   fixed precedence, and report a position overflow at the first
//!   overflowing valid token in row-major order;
//! * `src/position/rope.rs`: `validate_dimensions` accepts exactly a
//!   positive, even rotary width no wider than a non-empty head (first
//!   failure otherwise); `check_scaling_width` adds exactly each policy's
//!   width rule (dynamic NTK above two, one LongRoPE factor per pair,
//!   proportional over the whole head), and `RopeScaling::width_rule` picks
//!   the rule of each policy; `validate_original_context` accepts exactly a
//!   non-zero trained context; `RopeScaling::is_context_dependent`,
//!   `RopeScaling::cached_context_limit`, and
//!   `RopeScaling::leaves_trained_context` agree that dynamic NTK and LongRoPE
//!   use the trained frequencies up to their trained context and select others
//!   for every longer one, and that every other policy always uses the trained
//!   ones, so a cache whose length stays within the limit never mixes keys of
//!   two frequency sets;
//! * `src/position/rope_scaling.rs`: `long_rope_frequency_count` accepts
//!   exactly equal table lengths in `1..=MAX_LONG_ROPE_FREQUENCIES` (the bound
//!   behind the inline-table slices); `LongRopeScaling::factors_for_context`
//!   returns one factor per complex pair, from the short table exactly up to
//!   the trained context; and `clamp_rotated_pairs` is exactly
//!   `min(pairs, head / 2)`;
//! * `src/position/tensor/flex/rows.rs`: `StridedRows::{row_start, at,
//!   contiguous_row}` read exactly the element that a layout's strides name,
//!   without overflow and inside the buffer
//!   (`lemma_layouts_hold_every_element`), and `rotation_partner` is
//!   `rotate_half` channel by channel, an involution on the rotary prefix that
//!   negates one channel of each pair (`lemma_rotation_partners_are_mutual`).
//!
//! Not proved here: the floating-point logarithm that proposes a T5 offset,
//! RoPE frequency arithmetic and validation of floating-point parameters
//! (theta, factors, amplitudes, YaRN correction ranges), the sums and products
//! of the Flex rotary kernel, and Burn tensor construction, which the unit
//! tests cover.
//!
//! See `verus/README.md` for the method, toolchain, and command.

#![allow(unused)]
// Loop invariants are attributes on `while` statements, which Verus parses as
// expression attributes; ordinary builds never see these attributes.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[path = "../src/position/index_plan.rs"]
pub mod index_plan;

#[path = "../src/position/t5.rs"]
pub mod t5;

#[path = "../src/position/ids.rs"]
pub mod ids;

#[path = "../src/position/rope.rs"]
pub mod rope;

#[path = "../src/position/rope_scaling.rs"]
pub mod rope_scaling;

#[path = "../src/position/tensor/flex/rows.rs"]
pub mod rows;
