#![deny(missing_docs)]
// Every public type must be reachable by a public path, so a public signature
// never returns a type that callers cannot name or match.
#![warn(unnameable_types)]
#![forbid(unsafe_code)]
// docs.rs documents the crate on nightly with `--cfg docsrs` (see
// `[package.metadata.docs.rs]` in Cargo.toml). There, rustdoc labels each item
// that a Cargo feature gates, such as the `tokenizers` and `chat-templates`
// APIs, with the feature it requires. Ordinary builds never set `docsrs`.
#![cfg_attr(docsrs, feature(doc_cfg))]

//! Backend-generic implementations of modern transformer architectures.
//!
//! The crate separates reusable transformer mathematics from checkpoint-family
//! wiring. Models are generic over a [`burn::tensor::backend::Backend`], while
//! autoregressive caches remain external mutable state. This split preserves a
//! stateless, differentiable forward graph for native Burn training without forcing
//! inference sessions into the serialized parameter tree.
//!
//! # Package and library names
//!
//! The Cargo package is `burn-transformers`, because the crates.io name
//! `transformers` belongs to another publisher; this library keeps the name
//! `transformers`. A dependent names the package and imports the library:
//!
//! ```toml
//! [dependencies]
//! burn-transformers = { git = "https://github.com/NoahIsCool/burn-transformers" }
//! ```
//!
//! ```
//! use transformers::{Error, Result};
//! ```
//!
//! # Tensor conventions
//!
//! Unless a type documents a more specific layout, token tensors use
//! `[batch, sequence]`, hidden tensors use `[batch, sequence, hidden]`, and
//! attention tensors use `[batch, heads, query, key]`. Boolean token masks use
//! `true` for a real token and `false` for padding.

pub mod adapter;
pub mod architecture;
pub mod attention;
pub mod cache;
pub mod checkpoint;
pub mod delta_net;
pub mod dictionary;
pub(crate) mod division;
pub mod error;
pub mod experiment;
pub mod extension;
pub mod feed_forward;
pub mod generation;
pub mod initialization;
pub mod intervention;
pub(crate) mod layout;
pub mod loaded;
pub mod mamba2;
pub mod mla;
pub mod models;
pub mod moe;
pub mod normalization;
pub mod operations;
pub mod position;
pub mod projection;
pub mod readout;
pub mod serving;
#[cfg(feature = "tokenizers")]
pub mod tokenization;
pub mod training;
#[cfg(all(test, feature = "autodiff", feature = "flex"))]
mod training_capability_tests;
pub mod transfer;

pub use architecture::{
    ArchitectureConfig, CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput,
    DecodeState, EncoderOutput, ForwardOptions, HookedCausalLanguageModel, HookedModel,
    LogitsSelection, Seq2SeqInput, Seq2SeqLanguageModel, Seq2SeqOutput, StagedModel, TokenMask,
};
pub use error::{Error, Result};
pub use generation::{
    CausalGenerationOutput, CausalGenerationRequest, FinishReason, GeneratedSequence,
    GenerationConfig, GenerationToken, GenerationTracker, LogitsProcessor, PenaltyScope,
    SamplingStrategy, SplitMix64, TokenHistory, TokenSelection, generate_causal,
    generate_causal_streaming, generate_causal_streaming_with_hooks, generate_causal_with_hooks,
    upcast_half_precision,
};
pub use initialization::InitPolicy;
pub use loaded::{
    LoadedModel, LoadedModelParts, ModelSourceMetadata, ModelTokenizer, QuantizedLoadAudit,
};
pub use models::{
    AutoCausalConfig, AutoCausalLm, AutoLoadOptions, AutoSeq2SeqConfig, AutoSeq2SeqLm,
};
#[cfg(feature = "tokenizers")]
pub use tokenization::{
    BatchEncoding, ChatMessage, ChatTemplateOptions, EncodeOptions, LocalTokenizer, Padding,
    PaddingSide, SpecialToken, SpecialTokens, TokenStreamDecoder, TokenizerMetadata,
    TruncationSide,
};
