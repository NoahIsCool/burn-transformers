//! Real-checkpoint v0.1 acceptance through the public Qwen loading and generation APIs.
//!
//! The ordinary test run exercises host-side evidence helpers only. The ignored
//! Metal gates require the pinned checkpoint and independently authenticated
//! official oracle; their bodies are shared with the CUDA gates of
//! `tests/qwen35_cuda.rs` and live in `tests/support/qwen35_release.rs`.

#![cfg(all(target_os = "macos", feature = "metal", feature = "chat-templates"))]

use burn::backend::Metal;

#[path = "support/qwen35_release.rs"]
mod qwen35_release;
#[path = "support/qwen35_release_reference.rs"]
mod qwen35_release_reference;

use qwen35_release::sha256_regular_file;

/// Exercises strict Auto loading, chat rendering, tokenization, and streamed generation.
#[test]
#[ignore = "requires authenticated Qwen3.5-0.8B artifacts and serialized Metal execution"]
fn qwen35_public_chat_generation_matches_official_32_tokens() {
    qwen35_release::assert_public_chat_generation::<Metal>(&Default::default());
}

/// Compares padded batch execution with independently evaluated unpadded rows.
#[test]
#[ignore = "requires authenticated Qwen3.5-0.8B artifacts and serialized Metal execution"]
fn qwen35_padded_batch_matches_independent_prefill_decode_and_generation() {
    qwen35_release::assert_padded_batch::<Metal>(&Default::default());
}
