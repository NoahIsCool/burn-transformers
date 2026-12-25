//! Verus harness for the architecture-owned checkpoint loaders.
//!
//! Verifies, in place, the specifications attached to the pure integer cores
//! that the family checkpoint contracts and tensor sinks call:
//!
//! - `src/models/gpt_neox/load/packed.rs`: the packed query/key/value split.
//!   `packed_rows` accepts exactly the geometries the sink can split and
//!   returns `R = 3 q d` and `q d` rows; `packed_payload` returns the row and
//!   payload byte sizes exactly or reports overflow; `packed_component` never
//!   indexes outside the payload and returns each component's bytes in head
//!   order, byte `o` being payload byte `(3 floor(o / b) + c) b + o mod b`,
//!   and `lemma_packed_source_bijection` proves the three components
//!   partition the payload; `packed_staging_peak` is the exact staging peak
//!   `P + max_i floor(B_i / 3)` or reports `u64` overflow.
//! - `src/models/{qwen3_5,qwen3_moe,deepseek_v2,muse_glimmer,nemotron_h,t5}/
//!   checkpoint/dimensions.rs`: every family's checkpoint tensor widths.
//!   `checkpoint_dimensions` copies each plain extent unchanged and computes
//!   each fused width exactly — Qwen3.5's gated query `2 q d` and DeltaNet
//!   convolution channels `2 Kh Kd + Vh Vd`, DeepSeek-V2's latent-attention
//!   widths `H (n + r)`, `c + r`, `H (n + v)`, `H v` and shared expert `m s`,
//!   Nemotron-H's Mamba split `C_conv = I + 2 G N` and fused input
//!   projection `2 I + 2 G N + H`, the MTP fusion width `2 h`, and every
//!   family's query and key/value widths. Each succeeds exactly when every
//!   term, including intermediates such as DeepSeek-V2's per-head `n + r`
//!   and Nemotron-H's `usize` products `I` and `G N`, fits its
//!   representation; otherwise the error is `first_overflow`, the first term
//!   that does not fit in each contract's original checking order. Qwen3.5's
//!   `query_projection` selects the gated width exactly when the output gate
//!   is fused, and T5's `feed_forward_sublayer` (shared by the contract and
//!   the tensor sink) numbers the feed-forward network after the block's
//!   attention sublayers.
//! - `src/models/qwen3_5/checkpoint/mtp.rs`: `mtp_inventory` rejects exactly
//!   a dedicated-embedding MTP request and otherwise loads the MTP tensors
//!   exactly when requested and declared, exempts the `mtp.` namespace
//!   exactly when declared but not requested, and covers nothing otherwise.
//! - `src/models/auto/load/report.rs`: automatic generation defaults report a
//!   positive `min_new_tokens` exactly when the consumer ignores it or applies
//!   a smaller value (`reported_min_new_tokens`; for causal loads, exactly
//!   when it exceeds `max_new_tokens`, by `lemma_clamped_minimum_reported`),
//!   report a positive `no_repeat_ngram_size` exactly when it is not applied
//!   (`reported_no_repeat_ngram`), and accept at most one padding token
//!   (`single_token`: none for an empty list, the token for one, an error
//!   for two or more).
//!
//! Which tensors the DeepSeek-V2, Muse-Glimmer, Qwen3.5, and T5 contracts list,
//! and in which order, is verified beside each family's schedule, in
//! `verus/{deepseek_muse,qwen,t5_gpt}.rs`.
//!
//! See `verus/README.md` for the method, toolchain, and command. Tensor names
//! and their parsing, Burn tensor construction, dtype sizes, and parameter
//! installation stay in the unverified wrappers and are covered by each
//! family's checkpoint and load tests.

#![allow(unused)]
// Loop invariants are attributes on `while` statements, which Verus parses as
// expression attributes; ordinary builds never see these attributes.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[path = "../src/models/gpt_neox/load/packed.rs"]
pub mod gpt_neox_packed;

#[path = "../src/models/qwen3_5/checkpoint/dimensions.rs"]
pub mod qwen3_5_dimensions;

#[path = "../src/models/qwen3_moe/checkpoint/dimensions.rs"]
pub mod qwen3_moe_dimensions;

#[path = "../src/models/muse_glimmer/checkpoint/dimensions.rs"]
pub mod muse_glimmer_dimensions;

#[path = "../src/models/deepseek_v2/checkpoint/dimensions.rs"]
pub mod deepseek_v2_dimensions;

#[path = "../src/models/nemotron_h/checkpoint/dimensions.rs"]
pub mod nemotron_h_dimensions;

#[path = "../src/models/t5/checkpoint/dimensions.rs"]
pub mod t5_dimensions;

#[path = "../src/models/auto/load/report.rs"]
pub mod auto_report;

#[path = "../src/models/qwen3_5/checkpoint/mtp.rs"]
pub mod qwen3_5_mtp;
