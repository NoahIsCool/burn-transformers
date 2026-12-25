//! DeepSeek-V2 and V3 parity with Transformers 5.2 on tiny random-weight checkpoints.
//!
//! Each fixture under `tests/fixtures/tiny_goldens/<case>` holds a seeded F32
//! checkpoint, its `config.json`, and a `golden.json` produced by
//! `scripts/generate_tiny_goldens.py` with Transformers 5.2.0 and PyTorch
//! 2.10.0 (eager attention, CPU, deterministic). The golden records two rows
//! of 12 tokens (row 1 left-padded by 4) with explicit `cumsum(mask) - 1`
//! positions, their full-vocabulary logits, row 0's per-layer hidden states,
//! and a cached greedy continuation.
//!
//! All cases have four layers, latent keys and values, and an `rms_norm_eps`
//! of `1e-3`. The reference ignores that epsilon in the norms of latent
//! queries and keys, which always use `1e-6`. The first layer is dense, and
//! the experts of the others have sigmoid scores and a correction bias, except
//! where the table says otherwise.
//!
//! | Case | Queries | RoPE | Experts |
//! | --- | --- | --- | --- |
//! | `deepseek-v2` | latent | plain | the best 3 of 8, softmax scores |
//! | `deepseek-v3` | latent | YaRN with a softmax scale | 3 of 8, from 2 of 4 groups |
//! | `deepseek-v3-dense` | direct | YaRN whose correction range is empty | none |
//! | `deepseek-v3-narrow-ramp` | latent | YaRN of Kimi K2, whose correction range is one channel wide | 3 of 8 in one group |
//! | `deepseek-v3-pruned` | latent, biased attention | plain | 4 of 16, from 2 of 4 groups, mostly negative scores |
//! | `moonlight` | direct | plain | 6 of 8 in one group, two shared experts |
//!
//! # Experts of pruned groups
//!
//! Only experts of the best groups may be chosen. DeepSeek's own code
//! (`modeling_deepseek.py`, line 457) enforces this with a score of minus
//! infinity for all others. Transformers 5.2.0 uses zero, so that it prefers
//! a pruned expert to an eligible one whose corrected score is negative. The
//! two agree in every case but `deepseek-v3-pruned`. There the generator
//! replaces that constant of Transformers by DeepSeek's, and records it in
//! `golden.json`; with zero, the logits change by up to `0.59`.
//!
//! Every case is loaded through the strict automatic loader and checked for
//!
//! 1. full-vocabulary logits at every valid position of both rows, also when
//!    attention probabilities are returned, which another path computes;
//! 2. every hidden state of row 0 (Transformers reports the embedding, each
//!    block output but the last, and the final-normalized states);
//! 3. stateless-versus-cached agreement: a batched prefill of the first six
//!    columns followed by six batched single-token decode steps, in which
//!    the rows have different cached lengths (6 versus 2 valid tokens), and
//!    which also matches the golden logits;
//! 4. the cached greedy continuation, compared at every step whose top-2
//!    logit margin exceeds twice the tolerance (the reference's tokens are
//!    fed back, so a closer race, a tie at the backend's precision, is
//!    skipped), at least two steps per case.
//!
//! The checks are generic over the backend (shared helpers live in
//! `tests/support/tiny_goldens.rs`). They run on Flex as ordinary tests and,
//! ignored, on Metal (`--features metal`, macOS) and CUDA (`--features cuda`):
//!
//! ```text
//! cargo test --locked --features metal --test tiny_goldens_deepseek -- --ignored --nocapture --test-threads 1
//! cargo test --locked --features cuda --test tiny_goldens_deepseek -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Burn's CubeCL CPU backend is left out. In Burn 0.21 it copies some of this
//! family's views wrongly (`docs/upstream/15-cubecl-cpu-reshape-copy.md`).
//!
//! # Tolerance
//!
//! Both sides run F32 with different matmul and reduction orders; through
//! four blocks of width 32 the largest observed logit deviation over the
//! six cases is `9.3e-7` (logits have magnitude below `1.8`), and that of a
//! hidden state `1.7e-6`. The F32 tolerance is `1e-5` absolute: far above that
//! noise and far below any architectural error. A wrong choice of experts
//! moves logits by `1e-2` or more, so passing proves every routing decision.
//! Metal is held to the accelerator F32 tolerance of
//! `tests/support/tiny_goldens.rs`, `1e-5` plus `1e-5` of the compared
//! magnitude; on an Apple M3 Max its largest deviations over the six cases
//! are `8.4e-7` for logits and `1.7e-6` for hidden states. A CUDA GPU that
//! rounds F32 matrix inputs to TF32 (compute capability 8.0 or newer) is held
//! to the TF32 bound of `tests/support/backend_numerics.rs`, `1e-2` plus
//! `1e-2` of the compared set's largest magnitude; on an NVIDIA RTX 3090 the
//! largest deviations over the six cases are `2.7e-3` for logits and `6.3e-3`
//! for hidden states. An older GPU multiplies in F32 and meets the accelerator
//! F32 tolerance. The bound is chosen by probing the device.

#![cfg(feature = "flex")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/tiny_goldens.rs"]
mod tiny_goldens;

use backend_numerics::{Bound, host};
use burn::{backend::Flex, tensor::backend::Backend};
use tiny_goldens::{
    F32_TOLERANCE, Golden, all_logits, check_all_logits, check_cached, check_greedy,
    check_stateless, fixture, load,
};
use transformers::{ForwardOptions, models::AutoCausalConfigRef};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Every DeepSeek fixture case.
const CASES: [&str; 6] = [
    "deepseek-v2",
    "deepseek-v3",
    "deepseek-v3-dense",
    "deepseek-v3-narrow-ramp",
    "deepseek-v3-pruned",
    "moonlight",
];

/// Stateless logits and hidden states match the reference at every valid position.
fn stateless_logits_and_hidden_states<A: Backend>(device: &A::Device, bound: Bound) {
    for case in CASES {
        let golden = Golden::case(case);
        let model = load::<A>(&fixture(case), device);
        check_stateless(&model, &golden, bound, device, case);
        assert_eq!(model.config().vocabulary_size(), golden.vocabulary);
        let AutoCausalConfigRef::DeepseekV2(config) = model.config() else {
            panic!("{case}: not registered as the DeepSeek family");
        };
        assert_eq!(config.model_type, golden.model_type);
        assert_eq!(config.rms_norm_eps, 1e-3);
    }
}

/// The path that returns attention probabilities gives the reference's logits, too.
fn logits_beside_attention_probabilities<A: Backend>(device: &A::Device, bound: Bound) {
    for case in CASES {
        let golden = Golden::case(case);
        let model = load::<A>(&fixture(case), device);
        let options = ForwardOptions {
            attentions: true,
            ..all_logits()
        };
        let output = model.forward(golden.input(device), &options).unwrap();
        assert_eq!(output.attentions.len(), 4, "{case}: one plane per layer");
        let gap = check_all_logits(&golden, &host(output.logits), bound, case);
        eprintln!(
            "{case}: largest logit gap beside probabilities {:.2e}",
            gap.deviation
        );
    }
}

/// Batched ragged prefill and decode reproduce the stateless and reference logits.
fn batched_cached_decode<A: Backend>(device: &A::Device, bound: Bound) {
    for case in CASES {
        let golden = Golden::case(case);
        let model = load::<A>(&fixture(case), device);
        check_cached(&model, &golden, 16, bound, device, case);
    }
}

/// The cached greedy continuation matches the reference at every decisive step, at least two per case.
fn cached_greedy_continuation<A: Backend>(device: &A::Device, bound: Bound) {
    for case in CASES {
        let golden = Golden::case(case);
        let model = load::<A>(&fixture(case), device);
        check_greedy(&model, &golden, bound, device, case);
    }
}

/// Stateless logits and hidden states match the reference at every valid position.
#[test]
fn stateless_logits_and_hidden_states_match_transformers() {
    stateless_logits_and_hidden_states::<B>(&Default::default(), F32_TOLERANCE);
}

/// Returning attention probabilities does not change the logits.
#[test]
fn logits_beside_attention_probabilities_match_transformers() {
    logits_beside_attention_probabilities::<B>(&Default::default(), F32_TOLERANCE);
}

/// Batched ragged prefill and decode reproduce the stateless and reference logits.
#[test]
fn batched_cached_decode_matches_stateless_and_reference_logits() {
    batched_cached_decode::<B>(&Default::default(), F32_TOLERANCE);
}

/// The cached greedy continuation matches the reference at every decisive step.
#[test]
fn cached_greedy_continuation_matches_transformers() {
    cached_greedy_continuation::<B>(&Default::default(), F32_TOLERANCE);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    //! Metal/F32 counterparts of the Flex checks, held to the probed bound.

    use burn::backend::Metal;

    use super::tiny_goldens::golden_bound;

    /// Metal/F32: stateless logits and hidden states.
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_stateless_logits_and_hidden_states_match_transformers() {
        let device = Default::default();
        super::stateless_logits_and_hidden_states::<Metal>(&device, golden_bound::<Metal>(&device));
    }

    /// Metal/F32: logits beside attention probabilities.
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_logits_beside_attention_probabilities_match_transformers() {
        let device = Default::default();
        super::logits_beside_attention_probabilities::<Metal>(
            &device,
            golden_bound::<Metal>(&device),
        );
    }

    /// Metal/F32: batched ragged prefill and decode.
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_batched_cached_decode_matches_reference_logits() {
        let device = Default::default();
        super::batched_cached_decode::<Metal>(&device, golden_bound::<Metal>(&device));
    }

    /// Metal/F32: the cached greedy continuation.
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_cached_greedy_continuation_matches_transformers() {
        let device = Default::default();
        super::cached_greedy_continuation::<Metal>(&device, golden_bound::<Metal>(&device));
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    //! CUDA counterparts of the Flex checks, held to the probed bound (F32 or TF32).

    use burn::backend::Cuda;

    use super::tiny_goldens::golden_bound;

    /// CUDA: stateless logits and hidden states.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_stateless_logits_and_hidden_states_match_transformers() {
        let device = Default::default();
        super::stateless_logits_and_hidden_states::<Cuda>(&device, golden_bound::<Cuda>(&device));
    }

    /// CUDA: logits beside attention probabilities.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_logits_beside_attention_probabilities_match_transformers() {
        let device = Default::default();
        super::logits_beside_attention_probabilities::<Cuda>(
            &device,
            golden_bound::<Cuda>(&device),
        );
    }

    /// CUDA: batched ragged prefill and decode.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_batched_cached_decode_matches_reference_logits() {
        let device = Default::default();
        super::batched_cached_decode::<Cuda>(&device, golden_bound::<Cuda>(&device));
    }

    /// CUDA: the cached greedy continuation.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_cached_greedy_continuation_matches_transformers() {
        let device = Default::default();
        super::cached_greedy_continuation::<Cuda>(&device, golden_bound::<Cuda>(&device));
    }
}
