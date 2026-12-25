//! Verus harness for functions that move elements of tensors.
//!
//! These functions call Burn, which Verus cannot check. Their proofs start from the contracts
//! of eight Burn operations in `verus/assumed/burn.rs`: `dims`, `reshape`, `swap_dims`,
//! `slice`, `slice_assign`, and `expand`, and the two terms `sizes` and `at` that describe a
//! tensor. `scripts/verus_assumptions.py` runs this harness and makes the prover list these
//! assumptions; `tests/burn_contracts.rs` checks them against Burn itself.
//!
//! # Verified functions (`src/layout.rs`)
//!
//! All statements hold for every backend, every element type, and every admitted shape.
//!
//! - `is_whole` is true exactly if the ranges select every element.
//! - `read_block` returns the selected elements at their positions relative to the block.
//!   `write_block` replaces exactly the selected elements by the given ones and keeps all
//!   others. Both take their shortcut for a whole tensor only where it changes nothing.
//! - `element_count` is the exact product of the extents, without overflow.
//! - `reshape` keeps every element's row-major place, and calls Burn's `reshape` only within
//!   its contract, which excludes the views that CubeCL's backends misread.
//! - `insert_axis` puts the element at `[…, i, j, …]` at `[…, i, 0, j, …]`.
//! - `split_heads` puts channel `h · w + c` of token `t` at head `h`, token `t`, channel `c`,
//!   and `join_heads` puts it back (`lemma_join_undoes_split`).
//! - `repeat_heads` gives head `h` the elements of shared head `h / count`.
//!
//! # Covered only by Rust tests
//!
//! Everything that the contracts leave out: rounding, data types, devices, gradients, speed,
//! and whether Burn does what the contracts say.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]
#![allow(dead_code)]

#[path = "../src/layout.rs"]
mod layout;
