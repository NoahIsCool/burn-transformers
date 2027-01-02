//! Safe, bounded discovery and planning for local checkpoints.
//!
//! Checkpoints are SafeTensors files, described below, or a model in the format
//! of llama.cpp, whose import has its [own documentation](gguf).
//!
//! Model repositories are input data, not trusted code. In particular, a Hugging
//! Face shard index controls filenames and tensor names. This module therefore
//! validates paths before opening them, bounds all metadata allocations, verifies
//! every byte range in each SafeTensors header, and compares the complete observed
//! tensor set with an explicit architecture-owned mapping plan.
//!
//! Discovery is deliberately separate from parameter application. Pass one reads
//! only the index and shard headers and produces a [`CheckpointManifest`]. Pass two
//! is described by a [`LoadPlan`] and executed through [`execute_load_plan`]. The
//! executor stages one operation at a time: one source payload and its
//! transformation output (both sources for an MXFP4 blocks/scales pair, the
//! codes, scales, and decoded copy of an FP8 matrix, or the two payloads of an
//! equivalence comparison), bounded by
//! [`LoadPlan::required_host_staging_bytes`]. It then transfers the resulting
//! [`burn::tensor::TensorData`] into an architecture-owned [`TensorSink`]. That
//! separation makes malformed artifacts fail before expensive model allocations
//! occur and avoids staging the complete checkpoint in host memory.
//!
//! # Where a checkpoint may live
//!
//! A checkpoint root is any local folder, including a snapshot folder of the
//! Hugging Face cache, which [`HubCache`] finds by repository name. All readers
//! share one rule for symbolic links: they may lead anywhere below the root
//! and, in a cache snapshot (`models--…/snapshots/<commit>`), to a file in the
//! `blobs` folder of the same `models--…` folder. Any other target is
//! [`CheckpointError::PathEscapesRoot`].
//!
//! # Weights stored as FP8
//!
//! DeepSeek publishes V3, V3.1, and R1 with matrices of 8-bit floats, and other
//! families have editions whose names end in `-FP8`. Such a matrix is two
//! tensors: one `F8_E4M3` code per weight, and one factor for every block of,
//! usually, 128 × 128 weights. The weights are the products
//! `W[r, c] = value(X[r, c]) · scale[r div a, c div b]` for blocks of `a × b`.
//!
//! These checkpoints load like any other, in every family and also into
//! [packed weights](quantization):
//!
//! - Discovery reads the block size from
//!   `quantization_config.weight_block_size` of `config.json` or of its
//!   `text_config` ([`CheckpointManifest::fp8_block_size`]). It also accepts an
//!   index whose declared total counts two bytes for every element, as published
//!   ones do.
//! - Planning finds the scales of every matrix that a mapping names, as
//!   `<name>_scale_inv` or, for `<stem>.weight`, as `<stem>.scale`, and consumes
//!   them with it ([`PlannedSource::fp8`]). A mapping itself never names them.
//! - Execution decodes a matrix as soon as it is read, before any
//!   transformation. The product is rounded once to F32 and that value once to
//!   the parameter's dtype, each time to the nearest value with ties to even.
//!   [`DTypePolicy::Auto`] and [`DTypePolicy::Preserve`] take the matrix for
//!   BF16, because that is what DeepSeek's converter writes: the same values,
//!   bit for bit. If none of the other weights that the model reads is stored
//!   in BF16, `Auto` converts those to BF16 as well, because the model uses them
//!   together with the matrices.
//! - [`LoadReport::fp8`] says how much was decoded.
//!
//! A matrix without its scales, a grid of scales that does not fit it, a scale
//! or a code that is NaN, and a scale that is negative or makes a product
//! overflow F32 are errors that name the tensor. The logits are those of the
//! BF16 copy. DeepSeek's own kernels also round the activations to 8 bits,
//! which this crate does not do.
//!
//! # Loading a concrete family
//!
//! [`crate::models::AutoCausalLm`] chooses the family from `config.json`. When
//! the family is known, initialize its model from the configuration and call
//! one of the two methods every family model offers:
//!
//! | Method | Use |
//! | --- | --- |
//! | `load_checkpoint(root, &LoadOptions)` | Strictly load a local checkpoint, detecting any parameter layout the family publishes. |
//! | `load_checkpoint_with(root, &LoadOptions, family_options)` | The same with the family's explicit `…CheckpointOptions`, for families that have one. |
//!
//! Both perform no network access and return an [`ExecutionOutcome`] (the
//! audited [`LoadReport`] and [`ExecutionStats`]) or the family's
//! `…CheckpointLoadError`. Every such error has variants for:
//!
//! - an invalid configuration;
//! - a [`CheckpointError`] from discovery or strict planning. Qwen3.5 and Muse
//!   also report a failed layout detection this way, as
//!   [`CheckpointError::LanguageNamespaceNotFound`] or
//!   [`CheckpointError::AmbiguousLanguageNamespace`], and Gemma as
//!   [`CheckpointError::LanguageEmbeddingNotFound`] or
//!   [`CheckpointError::AmbiguousLanguageEmbedding`]. A plan that executes a
//!   dtype the family declares its checkpoints overflow (Gemma 3 in F16) is
//!   [`CheckpointError::RangeHazard`] unless [`LoadOptions::range_hazards`]
//!   accepts it: the family declares the [`RangeHazard`] on its
//!   [`MappingPlan`], and [`build_load_plan`] runs [`check_range_hazards`];
//! - family-specific preconditions: GPT-2 reports a failed layout detection
//!   as `Namespace` and rejects non-floating storage as `NonFloatParameter`,
//!   and Qwen3.5 rejects MTP options that disagree with the model's MTP graph
//!   as `UnloadedMtpGraph` or `MissingMtpGraph`;
//! - an execution failure, whose partial report `execution_failure()` returns.
//!
//! Every variant except the execution failure is raised before any parameter
//! is written; after an execution failure the model must be discarded. The
//! family's `…LoadError` is the per-tensor error its [`TensorSink`] raises
//! inside that execution failure.
//!
//! | Family model | `load_checkpoint` detects | `load_checkpoint_with` options |
//! | --- | --- | --- |
//! | [`Qwen3_5ForCausalLm`](crate::models::qwen3_5::Qwen3_5ForCausalLm) | multimodal or text-only layout; MTP tensors exactly when the model owns an MTP graph | [`Qwen3_5CheckpointOptions`](crate::models::qwen3_5::Qwen3_5CheckpointOptions): layout and MTP |
//! | [`MuseGlimmerForCausalLm`](crate::models::muse_glimmer::MuseGlimmerForCausalLm) | multimodal or text-only layout | [`MuseGlimmerCheckpointOptions`](crate::models::muse_glimmer::MuseGlimmerCheckpointOptions): layout |
//! | [`GemmaForCausalLm`](crate::models::gemma::GemmaForCausalLm) | text-only, multimodal, or original multimodal release | [`GemmaCheckpointOptions`](crate::models::gemma::GemmaCheckpointOptions): layout |
//! | [`NemotronHForCausalLm`](crate::models::nemotron_h::NemotronHForCausalLm) | its one layout | [`NemotronHCheckpointOptions`](crate::models::nemotron_h::NemotronHCheckpointOptions): provenance for reviewed NVIDIA artifacts |
//! | [`LlamaForCausalLm`](crate::models::llama::LlamaForCausalLm), [`Qwen3MoeForCausalLm`](crate::models::qwen3_moe::Qwen3MoeForCausalLm), [`DeepseekV2ForCausalLm`](crate::models::deepseek_v2::DeepseekV2ForCausalLm), [`GptOssForCausalLm`](crate::models::gpt_oss::GptOssForCausalLm) | their one layout (gpt-oss MXFP4 experts decode exactly) | an options type without fields yet |
//! | [`Gpt2ForCausalLm`](crate::models::gpt2::Gpt2ForCausalLm) | backbone or language-model namespace | none |
//! | [`GptNeoXForCausalLm`](crate::models::gpt_neox::GptNeoXForCausalLm), [`T5ForConditionalGeneration`](crate::models::t5::T5ForConditionalGeneration) | their one layout | none |
//!
//! Packed (quantized Burnpack) weights are loaded through
//! [`crate::models::AutoCausalLm`] for the families whose packed path is
//! certified. Every family's sink, certified or not, installs each packed
//! weight exactly or as its exact dequantized values (see
//! [`install_packed_parameter`]), so driving a sink directly through
//! [`quantization::execute_local_quantized_load_plan`] never stores a
//! requantized approximation.

pub(crate) mod accounting;
mod artifact;
mod budget;
pub(crate) mod containment;
mod dtype;
mod error;
mod fp8;
#[cfg(test)]
pub(crate) mod fp8_fixture;
pub mod gguf;
mod hazard;
mod hub;
mod layout;
mod lexical;
mod mapping;
mod mxfp4;
mod namespace;
mod options;
pub mod quantization;
mod report;
mod runtime;

pub use artifact::{
    ArtifactSource, CheckpointManifest, Fp8BlockSize, ResolvedIndexTensorAlias, ShardInventory,
    TensorInventory, discover_checkpoint,
};
pub(crate) use artifact::{automatic_gguf, discover_checkpoint_with_index_total_size_policy};
pub(crate) use budget::require_source_tensors;
pub use dtype::TensorDType;
pub use error::{CheckpointError, Result};
pub use hazard::{RangeHazard, RangeHazardPolicy, check_range_hazards};
pub(crate) use hub::{EnclosingSnapshot, enclosing_snapshot};
pub use hub::{HubCache, HubSnapshot};
pub(crate) use mapping::build_load_plan_with_index_total_size_policy;
pub use mapping::{
    ExpectedTensor, KeyMatcher, LoadPlan, MappingPlan, PlannedFp8, PlannedSource, PlannedTensor,
    PlannedTensorEquivalence, PlannedTransform, TensorOperation, TensorTransform, build_load_plan,
};
pub(crate) use namespace::LanguageNamespace;
pub use options::{
    ArtifactLimits, ArtifactSelection, DTypePolicy, IndexAliasSizeAccounting, IndexTensorAlias,
    LoadOptions,
};
pub use report::{
    AliasRecord, CheckpointEquivalenceRecord, DTypeConversion, Fp8Record, GgufRecord,
    GgufStorageRecord, LoadReport, MemoryEstimate, QuantizationRecord, TransformRecord,
};
#[cfg(test)]
pub(crate) use runtime::packed_sink_support;
pub(crate) use runtime::tensor_data;
pub use runtime::{
    ExecutionFailure, ExecutionFailureCause, ExecutionOutcome, ExecutionResult, ExecutionStats,
    LocalShardSource, PackedInstall, PackedLayoutPolicy, ParameterInstallError, SourceStats,
    SourceTensor, TensorSink, TensorSource, execute_load_plan, execute_local_load_plan,
    install_float_parameter, install_packed_parameter, packed_layout_is_exact,
};
pub(crate) use runtime::{drawn_shape, keeps_transposed_storage};

#[cfg(test)]
#[path = "checkpoint_tests.rs"]
mod tests;
