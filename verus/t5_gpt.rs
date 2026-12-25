//! Verus harness for the T5 and GPT model families' pure planning logic.
//!
//! Verifies, in place, the specifications attached to
//! `src/models/t5/model/packing.rs`, the host plans behind batched T5
//! stateful decoding:
//!
//! - `plan_rows` (which builds every `BatchedRows`): the block width is the
//!   largest row count; the prefix layout is chosen exactly when every row's
//!   valid columns are `0..n_b`; otherwise slot `(b, i)` gathers rectangular
//!   column `c_{b,i}` of row `b` (or column 0 when padded), column `c_{b,k}`
//!   scatters back from slot `(b, k)`, and every other column reads slot
//!   `(b, 0)`. A plan is refused exactly for a row that is not strictly
//!   increasing below `S`, or for an unrepresentable `B * S` when some row is
//!   not a prefix.
//! - `compaction_sources` and `scatter_sources`: every returned entry equals
//!   its formula over the flat column list, and each refusal rule (a count
//!   above the block, too few columns, an unsorted or out-of-range row, or
//!   an unrepresentable extent) holds in both directions.
//! - `padded_slots` and `has_padded_slot`, and the `BatchedRows` methods over
//!   them (`BatchedRows::padded_slots`, `has_padded_slots`, `is_empty`):
//!   exactly the slots `i >= n_b` are padding, and `is_empty` holds exactly
//!   when the block width `Q` is zero (for a `plan_rows` plan, exactly when
//!   no row has a new token).
//! - `row_positions`: every block slot's causal visibility and relative-bias
//!   query position equal their documented formulas (`L + i` for new tokens,
//!   the row's last new position for padding, `L - 1` for inactive rows), so
//!   no slot of an active row sees a key past `L + n - 1`, and no position
//!   overflows `i64`.
//! - `step_positions` (behind the decoder's `StepGeometry`): every slot of
//!   every row carries its `row_positions` entries; the shared committed
//!   length exists exactly when some row is active and every active row has
//!   that length; the largest bias position is attained; and a refusal
//!   names a row with `n_b > Q` or an unrepresentable position.
//!   `displacement_bound` bounds every key-to-query displacement.
//! - `groups_preserved`: exactly characterizes reorders that keep every row
//!   inside its group of `group_size` consecutive rows, which is what lets
//!   beam search leave T5's encoder binding and cross-attention keys in place;
//!   `first_out_of_range` returns the first reorder index outside the batch.
//!
//! It also verifies `src/models/t5/buckets.rs`: `bucket_geometry` accepts
//! exactly layouts with an even count of at least four buckets whose
//! exact-distance region (`B / 4` for the encoder, `B / 2` for a causal
//! decoder) lies below `max_distance`, naming each rejection's cause, and
//! `displacement_table` gives the explicit-position bias table radius
//! `min(bound, max_distance)` (`None` exactly when `r + 1` overflows).
//! `lemma_clamped_index_in_table` states the index arithmetic of the device's
//! clamped lookup (every clamped index lies inside the table's `2r + 1`
//! entries); the device code itself is covered by Rust tests. `bias_owners`
//! gives every encoder layer the first layer with its head count as
//! relative-bias owner, so two layers share a learned table exactly when
//! their head counts agree, and `positions_within` accepts staged positions
//! exactly when they lie in the evaluated context.
//!
//! `src/models/t5/checkpoint/inventory.rs` is the ordered tensor list of the
//! T5 checkpoint contract. For every pair of depths `E` and `D`, dense or gated
//! network (`g = 1`), and tie, `inventory` is exactly the shared embedding,
//! the encoder's blocks (`block_list`, `push_block`, `push_stack`) and norm,
//! the decoder's, and the head: `4 + E (8 + g) + [E > 0] + D (13 + g) +
//! [D > 0]` entries, none repeated. Each nonempty stack owns one
//! relative-position table, in block zero, and only a tied head reads another
//! entry's storage.
//!
//! Three more files hold decisions of the T5 model:
//!
//! - `src/models/t5/model/recipe/range_bias.rs`: `range_biases` (with
//!   `slot_of`) lists the learned-bias owners that a staged range of layers
//!   uses, each once and in order of first use, and gives every layer the
//!   position of its own owner; the plan ends before the first layer without
//!   a registered owner. With the owners of `bias_owners`, every planned owner
//!   registers a table (`lemma_planned_owners_register_tables`).
//!   `largest_displacement` is the attained bound `E - 1` of the distance
//!   between two positions in `0..E`;
//! - `src/models/t5/model/block/topology.rs`: `block_fault` lets a block run
//!   exactly when encoder states, the cross-attention module, and causality
//!   are all present or all absent, and names the first disagreement;
//! - `src/models/t5/generation/tokens.rs`: `single_token` and `token_list`
//!   convert configured token IDs to `u32` without loss, or name an empty
//!   list, a list where one token is wanted, or the first ID that is too large.
//!
//! For the GPT families it verifies `src/models/gpt2/extents.rs`
//! (`first_invalid_extent`: the first extent outside `1..=i32::MAX`;
//! `intermediate_width`: GPT-2's MLP width rule `n_inner` or `4 d`; and
//! `product_fits`: the checked parameter-size product chains of both
//! configurations, exact even when a later factor is zero) and
//! `src/models/gpt_neox/widths.rs` (`layer_widths`: an edited attention
//! layer's projection widths are exact and every invalid geometry is named).
//!
//! See `verus/README.md` for the method, toolchain, and command.
//!
//! The planning files are dependency-free, so each is included as a single
//! module. The Burn tensor programs driven by these plans (token packing,
//! state unpacking, write-ahead cache appends, masks, and the relative bias)
//! remain covered by the Rust tests in `src/models/t5/model/*_tests.rs`,
//! including parity against the per-row reference algorithm and the stateless
//! forward.

#![allow(unused)]
// Loop invariants are attributes on `while` statements, which Verus parses as
// expression attributes; ordinary builds never see these attributes.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[path = "../src/models/t5/model/packing.rs"]
pub mod packing;

#[path = "../src/models/t5/buckets.rs"]
pub mod buckets;

#[path = "../src/models/t5/checkpoint/inventory.rs"]
pub mod t5_inventory;

#[path = "../src/models/t5/model/recipe/range_bias.rs"]
pub mod t5_range_bias;

#[path = "../src/models/t5/model/block/topology.rs"]
pub mod t5_block_topology;

#[path = "../src/models/t5/generation/tokens.rs"]
pub mod t5_tokens;

#[path = "../src/models/gpt2/extents.rs"]
pub mod extents;

#[path = "../src/models/gpt_neox/widths.rs"]
pub mod widths;
