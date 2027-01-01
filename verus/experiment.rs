//! Verus harness for the experiment and architecture interfaces' pure integer
//! logic.
//!
//! Verifies, in place, the specifications attached to:
//!
//! - `src/intervention/selection.rs`: semantic selection ranges.
//!   `resolve_slice` resolves a requested axis to its first declaring
//!   dimension with an exact declaration count, so a singly declared axis
//!   resolves to its unique dimension. `unit_range` never overflows (at
//!   `usize::MAX` it yields an empty range that validation rejects);
//!   and `first_ill_formed_slice` accepts exactly selections that name
//!   distinct, singly declared axes with nonempty ranges, and otherwise names
//!   the first ill-formed slice.
//! - `src/intervention/block.rs`: what one action covers. `covered_columns`
//!   decides exactly which selections a planned sequence can serve. `pass_block`
//!   gives one range per dimension inside the emitted tensor, so slicing cannot
//!   go out of bounds, and an element lies in the block if and only if the action
//!   selects it on every axis (`lemma_block_is_the_selection`), where a growing
//!   axis counts columns of the sequence; a pass without a selected element is
//!   recognized, and the first slice that no pass could hold is named.
//!   `donor_range` lies inside the donor exactly when it is accepted, and gives
//!   each column the element at which a capture stores it
//!   (`lemma_replay_returns_each_column`). Consecutive passes hold each column
//!   exactly once (`lemma_one_pass_holds_each_column`).
//! - `src/intervention/window.rs`: selections over a sequence that several
//!   passes process. `window_part` is exactly the part of a selection that one
//!   pass holds, `is_due` never skips a pass that holds a selected token whose
//!   selected keys a causal attention could read, and `is_plannable` and
//!   `joined_columns` decide exactly which selections a sequence can reach and
//!   has reached. `join_steps` accepts exactly nonempty, increasing, disjoint
//!   parts, tiles the capture with them from left to right, and leaves a gap
//!   exactly where no part has a column (`lemma_gap_holds_no_part`).
//!   `split_axis` keeps the element count and the row-major order
//!   (`lemma_split_keeps_elements`, `lemma_split_keeps_order`).
//! - `src/intervention/slots.rs`: the slots of a cached pass that skips or
//!   compacts padding. `slot_grid` accepts exactly the rectangular grids whose
//!   rows name strictly increasing input columns, names the first slot that
//!   breaks that rule, and drops a grid exactly when every slot holds its own
//!   column. Then a column has at most one slot (`lemma_columns_have_one_slot`),
//!   so writing the columns back undoes reading them, and an edit reaches the
//!   token of its column and never padding (`lemma_restore_undoes_expose`,
//!   `lemma_edits_reach_their_tokens`). `length_after`, `longest_after`, and
//!   `other_length` count exactly the tokens that a pass adds to each row.
//! - `src/intervention/records.rs`: the source column of every cached token of a
//!   sequence. `SequenceRecords::begin` accepts exactly the passes that fit the
//!   plan and continue the recorded cache, names the first reason otherwise,
//!   and a refused pass changes nothing. The columns of a row increase strictly
//!   (`lemma_pass_extends_in_order`), `is_shifted` tells exactly whether one
//!   differs from its position, and a table that `still_lists` accepts after
//!   each pass lists every recorded column (`lemma_accepted_table_stays_right`).
//! - `src/intervention/progress.rs`: the account of a scope and its passes. Every
//!   function of `Progress` does what one event does to the history that `replay`
//!   defines, or refuses it exactly when that history is impossible. So passes
//!   never overlap (`lemma_passes_do_not_overlap`), a pass counts only when every
//!   action was served that it owed something
//!   (`lemma_a_counted_pass_serves_every_action`), nothing follows a failed pass
//!   (`lemma_a_failure_is_final`), and results are read only where every pass has
//!   ended and counts (`lemma_every_pass_of_a_complete_scope_counts`).
//! - `src/experiment/bounds.rs`: positional extents (`extent_after`,
//!   `max + 1` without overflow), position/label range checks
//!   (`range_within`), the exact classification of a position readback
//!   (`position_extrema`: value count, then target range, then source
//!   minimum), broadcast compatibility of masks and attention planes
//!   (`broadcasts_to`: every axis one or equal), and staged block cursors
//!   (`follows_cursor`), whose consecutively accepted ranges run every block
//!   below the cursor exactly once and in order (`lemma_accepted_run_tiles`).
//!   `reduction_rows` is the product of every other extent, so
//!   `rows * width` is exactly the element count and no partial product
//!   overflows. Each pairwise-reduction level (`fold_level`) sends output
//!   column `j` exactly input columns `j` and `partner_start + j`, carries an
//!   odd width's middle column, and sends nothing else (every column is read
//!   exactly once); the whole reduction takes exactly `ceil(log2 w)` levels
//!   (`lemma_fold_depth`).
//! - `src/experiment/precedence.rs`: `last_match` resolves ordered overrides
//!   (per-layer attention policies and initialization path overrides) to
//!   exactly the last matching entry.
//! - `src/architecture/constraints.rs`: the integer rules of specification
//!   validation. Head layouts (`attention_heads`, `delta_net_heads`) are
//!   classified in precedence order (zero dimension, then indivisible
//!   groups), and a valid layout leaves no head over (`size * groups ==
//!   heads`) and maps every head to an in-range group (`lemma_heads_grouped`);
//!   Mamba2 group sizes (`mamba2_dimensions`), routed-expert selection counts
//!   (`expert_counts`, `1 <= k <= experts`), MLA dimensions and query-key
//!   width overflow (`mla_dimensions`, with the saturating builder width
//!   `mla_qk_head_dim`), cross-attention projection sizes
//!   (`cross_projection_fits`), and stack dimensions (`stack_dimensions`, the
//!   first zero extent) are decided exactly. `group_reorder` reports the
//!   first row of a group-preserving decode-state reorder that leaves its
//!   group, and an accepted reorder of a full batch reads only in-bounds rows
//!   (`lemma_same_group_in_bounds`).
//!
//! See `verus/README.md` for the method, toolchain, and command. Tensor
//! slicing, edits, device readbacks, the comparison of semantic axes (which
//! produces the match flags the resolution consumes), error formatting, and
//! floating-point reduction accuracy remain covered by the Rust test suite.

// Loop invariants are attributes on `while` expressions, which needs this
// feature under Verus only; ordinary builds never compile this harness.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]
#![allow(unused)]

#[path = "../src/intervention/selection.rs"]
pub mod selection;

#[path = "../src/intervention/window.rs"]
pub mod window;

#[path = "../src/intervention/block.rs"]
pub mod block;

#[path = "../src/intervention/slots.rs"]
pub mod slots;

#[path = "../src/intervention/records.rs"]
pub mod records;

#[path = "../src/intervention/progress.rs"]
pub mod progress;

#[path = "../src/experiment/bounds.rs"]
pub mod bounds;

#[path = "../src/experiment/precedence.rs"]
pub mod precedence;

#[path = "../src/architecture/constraints.rs"]
pub mod constraints;
