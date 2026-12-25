//! Public architecture contracts and reusable model specifications.
//!
//! Contracts separate stateless parameterized computation from mutable decode
//! sessions. [`HookedModel`], [`HookedCausalLanguageModel`], and
//! [`StagedModel`] give experiments one interface for activation hooks, with and
//! without a decode cache, and for staged execution across families. Shared
//! specifications describe mixer, normalization, and residual choices without
//! selecting a checkpoint family. [`ModelWeights`] returns a model's matrices by
//! their role, for analyses of what it computes for any input. Input/output types
//! make tensor axes and token-validity semantics explicit; family implementations
//! validate the requested capabilities before applying their numerical graph.

mod constraints;
mod spec;
mod traits;
mod types;
mod weights;

pub use spec::{
    Activation, AttentionOptions, AttentionSpec, ClampedSwiGluSpec, CrossAttentionSpec,
    DecoderLayerSpec, DecoderSpec, DenseFeedForwardSpec, DifferentialAttentionSpec,
    FeedForwardSpec, Mamba2Spec, MixerSpec, MixtureOfExpertsSpec, MlaSpec, NormPlacement,
    NormalizationSpec, OutputGateActivation, PositionEncodingSpec, ResidualTopology, RopeScaling,
    ScoreScale, Seq2SeqSpec, SlidingWindowSpec,
};
pub use traits::{
    ArchitectureConfig, CausalLanguageModel, DecodeState, HookedCausalLanguageModel, HookedModel,
    MaskedInput, Seq2SeqLanguageModel, StagedModel,
};
pub use types::{
    CausalLmInput, CausalLmOutput, DecodeInput, EncoderOutput, ForwardOptions, LogitsSelection,
    RouterDiagnostics, Seq2SeqInput, Seq2SeqOutput, TokenMask,
};
pub(crate) use types::{bool_tensor_from_values, select_bool_tensor, tensor_bool_values};
pub(crate) use weights::delegate_model_weights;
pub use weights::{ComponentNorms, ModelWeights};
