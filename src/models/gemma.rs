//! The Gemma family: Gemma 2 and the Gemma 3 text decoder.
//!
//! Gemma 2 and Gemma 3 are grouped-query decoders with *sandwich* norms
//! (each sublayer's input and output are RMS-normalized), zero-centered
//! `(1 + w)` RMSNorm computed in F32, a `sqrt(d)`-scaled embedding, GeGLU
//! feed-forwards, tied embeddings, and an interleaving of sliding-window
//! (local) and global attention layers:
//!
//! ```text
//! h_0     = Embed(tokens) · round_dtype(sqrt(d))                [batch, token, d]
//! x'      = x + N_post_attn(Attn(N_in(x)))
//! h_{l+1} = x' + N_post_ffw(GeGLU(N_pre_ffw(x')))
//! logits  = softcap_final(N_final(h_L) · Eᵀ)
//! ```
//!
//! | `model_type` | distinctive mechanism | reference |
//! | --- | --- | --- |
//! | `gemma2` | attention-logit and final-logit soft-capping, alternating local/global layers | `models/gemma2/modeling_gemma2.py` |
//! | `gemma3_text` | per-head Q/K RMSNorm, separate local/global RoPE bases with scaling on global layers, 5:1 local/global schedule | `models/gemma3/modeling_gemma3.py` |
//!
//! A Gemma 3 *multimodal* checkpoint (`model_type: "gemma3"`,
//! `Gemma3ForConditionalGeneration`) is accepted by reading its
//! `text_config` and its language-model tensors. Its SigLIP vision tower
//! and multimodal projector are **not executed**: their tensors are
//! explicitly exempted from strict loading and listed in the load report's
//! `allowlisted_ignored`, so image inputs are unsupported while text
//! generation is exactly the text tower's. Because the multimodal
//! reference never applies `final_logit_softcapping`, such a checkpoint
//! with a non-null final soft-cap is refused rather than silently capped
//! (every released multimodal Gemma 3 config sets `null`).
//!
//! # Pinned reference
//!
//! Every translation rule, default, and numerical convention was read from
//! Hugging Face Transformers **5.2.0** (the PyPI release, with PyTorch
//! 2.10.0): `models/gemma2/{configuration,modeling}_gemma2.py`,
//! `models/gemma3/{configuration,modeling}_gemma3.py`,
//! `modeling_rope_utils.py`, `masking_utils.py`, and
//! `utils/output_capturing.py`. The committed tiny goldens
//! (`tests/fixtures/tiny_goldens/{gemma2,gemma3-text}`) were generated with
//! that exact pair by `scripts/generate_tiny_goldens.py`. The real-checkpoint
//! gate (`tests/gemma_artifacts.rs`) uses `google/gemma-3-4b-it` at revision
//! `093f9f388b31de276ce2de164bdc2081324b9767`.
//!
//! # Module map
//!
//! * [`config`](GemmaConfig): the serialized `config.json` schema with
//!   per-`model_type` defaults;
//! * [`architecture`](GemmaArchitecture): the documented translation table
//!   from a config to executable flags, and the single place of validation;
//! * `plan`: Verus-verified integer planning (the default local/global
//!   schedule and the per-layer rotary sets);
//! * `checkpoint` / `load`: the strict tensor contract over the three
//!   published namespaces and the streamed parameter installation;
//! * [`model`]: the sandwich-normalized block and the graph; the stateless,
//!   hooked, staged, and genuinely batched cached passes are the Llama
//!   family's shared dense-decoder engine.
//!
//! # Support status
//!
//! Implemented and validated against the pinned reference on tiny
//! random-weight checkpoints of both types (full-vocabulary logits at every
//! valid position of an unpadded and a left-padded row, per-layer hidden
//! states, cached/uncached and batched-ragged agreement, greedy
//! continuations; largest logit gap `1.5e-6`; the attention soft-cap also
//! in its saturated regime) and, on Flex/F32, against locally generated
//! Transformers 5.2.0 references for the `google/gemma-3-4b-it` text tower
//! (`tests/gemma_artifacts.rs`): strict loading with exactly the 439
//! vision-tower tensors ignored; on short prompts every position's
//! full-vocabulary logits within `1.7e-4`, a left-padded batched prefill
//! within `1.1e-4`, and all 32 cached greedy tokens identical; and on a
//! 1237-token prompt that crosses the 1024-token sliding window, logits on
//! both sides of the window within `1.2e-3` (Transformers' own eager and
//! SDPA graphs differ by `3.2e-3` there), a cached run whose 29 sliding
//! layers wrap their 1024-slot rings within `1.5e-4`, and all 8 greedy
//! tokens identical. Contexts beyond 1237 tokens and Gemma 2 real weights
//! are not yet gated; the gate's Metal/F32 and Flex/BF16 runs are recorded
//! on the model status page, `ARCHITECTURE_COMPATIBILITY.md`.
//!
//! # F16 is refused for Gemma 3
//!
//! The published Gemma 3 checkpoints overflow F16 in their reference
//! implementation too: in gemma-3-4b-it the residual addition after block
//! 5's MLP reaches `73,509.6` at the BOS position, beyond F16's `65,504`, in
//! Transformers' CPU and MPS F16 graphs as in this crate's, and the logits
//! are non-finite (gemma-3-12b-it and 27b-it overflow at blocks 6 and 8).
//! [`GemmaVariant::range_hazards`] therefore declares F16 for `gemma3_text`
//! (which a multimodal `gemma3` checkpoint's `text_config` names) on the
//! contract's mapping plan, and the shared planner
//! ([`build_load_plan`](crate::checkpoint::build_load_plan)), which direct
//! and automatic strict loading both use, refuses a plan whose parameters
//! are F16 with [`CheckpointError::RangeHazard`](crate::checkpoint::CheckpointError::RangeHazard)
//! before any payload is read. Load Gemma 3 in F32, in BF16 where the backend
//! can store it (not Metal on Burn 0.21), or set
//! [`LoadOptions::range_hazards`](crate::checkpoint::LoadOptions::range_hazards)
//! to [`RangeHazardPolicy::Accept`](crate::checkpoint::RangeHazardPolicy::Accept)
//! to evaluate the faithful, overflowing F16 graph for experiments. Gemma 2
//! declares no hazard: no Gemma 2 checkpoint has been measured in F16.

mod adapter;
mod architecture;
mod checkpoint;
mod config;
mod load;
pub mod model;
mod plan;

pub use architecture::{GemmaArchitecture, GemmaLayerSchedule, GemmaLayerType, MAX_LAYERS};
pub use checkpoint::{GemmaCheckpointContract, GemmaCheckpointOptions, GemmaCheckpointSource};
pub use config::{GemmaConfig, GemmaVariant};
pub use load::{GemmaCheckpointLoadError, GemmaLoadError};
pub use model::{GemmaDecodeState, GemmaDecoderLayer, GemmaForCausalLm, GemmaModel};
