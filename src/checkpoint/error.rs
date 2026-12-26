//! Errors emitted while inspecting or planning a checkpoint load.

use std::{io, path::PathBuf};

use thiserror::Error;

use super::{LoadReport, RangeHazard, TensorDType, gguf::GgufError};

/// Result type used by the checkpoint subsystem.
pub type Result<T> = std::result::Result<T, CheckpointError>;

/// A contextual failure produced before or during checkpoint load planning.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CheckpointError {
    /// A filesystem operation failed.
    #[error("failed to {operation} `{path}`: {source}")]
    Io {
        /// Human-readable operation, such as `read shard header`.
        operation: &'static str,
        /// Path involved in the failed operation.
        path: PathBuf,
        /// Operating-system error.
        #[source]
        source: io::Error,
    },
    /// The requested repository root is not a directory.
    #[error("checkpoint root `{path}` is not a directory")]
    RootNotDirectory {
        /// Invalid root path.
        path: PathBuf,
    },
    /// No supported weight file was found.
    #[error("no SafeTensors or GGUF checkpoint found below `{root}`")]
    ArtifactNotFound {
        /// Canonical repository root.
        root: PathBuf,
    },
    /// Auto-discovery found multiple equally plausible artifacts.
    #[error(
        "ambiguous checkpoint artifacts, one of which must be selected by name: {candidates:?}"
    )]
    AmbiguousArtifacts {
        /// Candidate filenames, sorted for deterministic diagnostics.
        candidates: Vec<String>,
    },
    /// A checkpoint of a family published in a multimodal (`model.language_model.*`)
    /// and a text-only (`model.embed_tokens.weight`) layout contains neither.
    #[error("{family} checkpoint contains neither official language parameter namespace")]
    LanguageNamespaceNotFound {
        /// Model family whose namespaces were probed, such as `Qwen`.
        family: &'static str,
    },
    /// A checkpoint contains both the multimodal and the text-only language namespace.
    #[error("{family} checkpoint ambiguously contains wrapped and text-only language namespaces")]
    AmbiguousLanguageNamespace {
        /// Model family whose namespaces were probed, such as `Muse`.
        family: &'static str,
    },
    /// A checkpoint of a family whose published layouts are each identified by
    /// the name of their token embedding (Gemma's text-only, multimodal, and
    /// original multimodal releases) contains none of those embeddings.
    #[error("{family} checkpoint contains none of the embeddings {embeddings:?}")]
    LanguageEmbeddingNotFound {
        /// Model family whose layouts were probed, such as `Gemma`.
        family: &'static str,
        /// The identifying embedding of every probed layout, in detection order.
        embeddings: Vec<String>,
    },
    /// A checkpoint contains the identifying token embeddings of more than one
    /// published layout, so its language namespace is ambiguous.
    #[error(
        "{family} checkpoint ambiguously contains the embeddings of several language \
         namespaces: {embeddings:?}"
    )]
    AmbiguousLanguageEmbedding {
        /// Model family whose layouts were probed, such as `Gemma`.
        family: &'static str,
        /// The identifying embeddings present, in detection order.
        embeddings: Vec<String>,
    },
    /// The configuration needs more source tensors than the checkpoint holds.
    ///
    /// Every layer of every family owns at least one checkpoint tensor, so a
    /// configuration's depth (or, for one-to-one contracts, its exact
    /// inventory) bounds the tensors any loadable checkpoint must contain.
    /// Automatic loading and direct T5 planning
    /// ([`crate::models::t5::T5Config::plan_checkpoint`] and
    /// [`crate::models::t5::T5ForConditionalGeneration::load_checkpoint`],
    /// bounded by `num_layers` plus the decoder depth) check that bound
    /// against the discovered tensors and index aliases before they build the
    /// per-tensor contract, whose cost grows with the declared depth and
    /// expert count. It is not checked when
    /// [`super::LoadOptions::allow_missing`] can excuse missing tensors.
    #[error(
        "the configuration needs at least {required} checkpoint tensors, but the checkpoint \
         provides only {available} (tensors plus index aliases)"
    )]
    TooFewTensors {
        /// Lower bound on the distinct source tensors the configuration needs.
        required: usize,
        /// Discovered tensors plus resolved index-only aliases.
        available: usize,
    },
    /// A user- or index-supplied relative path was unsafe.
    #[error("unsafe checkpoint-relative path `{path}`: {reason}")]
    UnsafeRelativePath {
        /// Untrusted path as supplied.
        path: String,
        /// Security rule that rejected it.
        reason: &'static str,
    },
    /// A lexically safe path led, through symbolic links, to a file the checkpoint may not use.
    ///
    /// Links may lead anywhere below the root and, when the root is a Hugging
    /// Face cache snapshot (`models--…/snapshots/<commit>`), to a file in the
    /// `blobs` folder of the same `models--…` folder.
    #[error("checkpoint path `{path}` resolves outside repository root `{root}`")]
    PathEscapesRoot {
        /// Canonical repository root.
        root: PathBuf,
        /// First location outside the permitted folders.
        path: PathBuf,
    },
    /// A configured metadata limit was exceeded.
    #[error("{kind} count/size {actual} exceeds configured limit {limit}")]
    LimitExceeded {
        /// Kind of bounded data.
        kind: &'static str,
        /// Observed count or byte size.
        actual: u64,
        /// Configured maximum.
        limit: u64,
    },
    /// A SafeTensors file was shorter than its mandatory prefix.
    #[error("SafeTensors file `{path}` is too short: {size} bytes")]
    TruncatedFile {
        /// Tensor file path.
        path: PathBuf,
        /// Actual file size.
        size: u64,
    },
    /// The SafeTensors header length was invalid for the file.
    #[error("invalid SafeTensors header length {header_bytes} for `{path}` ({file_bytes} bytes)")]
    InvalidHeaderLength {
        /// Tensor file path.
        path: PathBuf,
        /// Declared JSON header length.
        header_bytes: u64,
        /// Complete file length.
        file_bytes: u64,
    },
    /// A GGUF file was malformed, or its model cannot be represented.
    #[error("GGUF file `{path}`: {source}")]
    Gguf {
        /// Canonical path of the file.
        path: PathBuf,
        /// Violated rule.
        #[source]
        source: Box<GgufError>,
    },
    /// JSON metadata could not be decoded.
    #[error("invalid {kind} JSON in `{path}`: {message}")]
    InvalidJson {
        /// `SafeTensors header`, `checkpoint index`, or `model configuration`.
        kind: &'static str,
        /// Input path.
        path: PathBuf,
        /// Parser diagnostic.
        message: String,
    },
    /// A JSON object repeated a key.
    #[error("duplicate key `{key}` in {kind} `{path}`")]
    DuplicateJsonKey {
        /// Either header or index-map context.
        kind: &'static str,
        /// Input path.
        path: PathBuf,
        /// Repeated key.
        key: String,
    },
    /// A tensor used a dtype outside the SafeTensors vocabulary understood here.
    #[error("unsupported SafeTensors dtype `{dtype}`")]
    UnsupportedDType {
        /// Unrecognized wire spelling.
        dtype: String,
    },
    /// A sub-byte tensor did not end at a whole-byte boundary.
    #[error("{dtype} tensor with {elements} elements does not occupy a whole number of bytes")]
    MisalignedTensorStorage {
        /// Tensor dtype.
        dtype: TensorDType,
        /// Tensor element count.
        elements: u64,
    },
    /// Checked arithmetic overflowed while validating untrusted metadata.
    #[error("integer overflow while {context}")]
    ArithmeticOverflow {
        /// Operation being performed.
        context: &'static str,
    },
    /// A tensor's described data interval was structurally invalid.
    #[error("invalid data offsets for tensor `{tensor}` in `{shard}`: {reason}")]
    InvalidDataOffsets {
        /// Tensor name.
        tensor: String,
        /// Shard filename.
        shard: String,
        /// Violated invariant.
        reason: String,
    },
    /// A tensor shape and dtype disagreed with its described byte interval.
    #[error("tensor `{tensor}` describes {actual} bytes but shape/dtype require {expected}")]
    TensorByteLengthMismatch {
        /// Tensor name.
        tensor: String,
        /// Required byte length.
        expected: u64,
        /// Described byte length.
        actual: u64,
    },
    /// One SafeTensors header entry failed validation; `source` holds the violated rule.
    ///
    /// Header entries are validated independently, so this wrapper names the
    /// shard and tensor that a dtype, element-count, storage-size, or byte-length
    /// failure belongs to. In a many-shard checkpoint, the bare inner error alone
    /// would not identify the offending entry.
    #[error("invalid SafeTensors header entry `{tensor}` in `{shard}`: {source}")]
    InvalidTensorHeader {
        /// Root-relative shard containing the entry.
        shard: String,
        /// Tensor name as written in the header.
        tensor: String,
        /// Underlying dtype, arithmetic, storage, or byte-length violation.
        #[source]
        source: Box<CheckpointError>,
    },
    /// A SafeTensors header used a reserved or empty tensor name.
    #[error("invalid SafeTensors tensor name `{tensor}` in `{shard}`: {reason}")]
    InvalidTensorName {
        /// Root-relative shard containing the name.
        shard: String,
        /// Rejected name.
        tensor: String,
        /// Naming rule that rejected it.
        reason: &'static str,
    },
    /// A tensor key occurred in more than one shard.
    #[error("tensor `{tensor}` appears in both `{first_shard}` and `{second_shard}`")]
    DuplicateTensor {
        /// Repeated tensor name.
        tensor: String,
        /// First declaring shard.
        first_shard: String,
        /// Later declaring shard.
        second_shard: String,
    },
    /// The index and shard headers disagreed.
    #[error("checkpoint index mismatch for tensor `{tensor}`: {reason}")]
    IndexMismatch {
        /// Tensor name.
        tensor: String,
        /// Mismatch description.
        reason: String,
    },
    /// An architecture-authorized index alias was malformed or unsafe.
    #[error("invalid checkpoint index alias `{alias}`: {reason}")]
    InvalidIndexAlias {
        /// Index-only alias key.
        alias: String,
        /// Violated exact-alias invariant.
        reason: String,
    },
    /// A physical checkpoint alias differed from its declared storage owner.
    #[error("checkpoint tensor `{alias}` is not equivalent to owner `{owner}`: {reason}")]
    TensorEquivalenceMismatch {
        /// Redundant physical checkpoint key.
        alias: String,
        /// Canonical physical storage-owner key.
        owner: String,
        /// Shape, dtype, descriptor, or raw-payload mismatch.
        reason: String,
    },
    /// A tensor stored as FP8 (`F8_E4M3`) had no usable scales or did not fit them.
    ///
    /// The planner and the executor raise it before any payload is read. A scale or a code
    /// that cannot be used is found while decoding, as [`Self::InvalidTensorPayload`].
    #[error("FP8 tensor `{tensor}` cannot be decoded: {reason}")]
    InvalidFp8Matrix {
        /// Checkpoint tensor with the codes.
        tensor: String,
        /// Missing or ambiguous scales, or the rule on dtypes and shapes that is broken.
        reason: String,
    },
    /// The index total-size field disagreed with validated physical tensors and aliases.
    ///
    /// For a checkpoint with FP8 matrices, it was not two bytes per element either.
    #[error(
        "checkpoint index declares {declared} tensor bytes, validated index entries describe {observed}"
    )]
    TotalSizeMismatch {
        /// Index metadata value.
        declared: u64,
        /// Sum derived from validated tensors.
        observed: u64,
    },
    /// A family-owned exception did not match its complete pinned provenance.
    #[error("checkpoint index total-size policy mismatch: {reason}")]
    IndexTotalSizePolicyMismatch {
        /// Violated source, control-file, tensor-set, or byte-accounting invariant.
        reason: String,
    },
    /// Public manifest accounting no longer matches its discovery provenance.
    #[error("checkpoint manifest accounting mismatch: {reason}")]
    ManifestAccountingMismatch {
        /// Violated physical, logical, or accounting-policy invariant.
        reason: String,
    },
    /// An explicit mapping operation was malformed.
    #[error("invalid tensor mapping: {message}")]
    InvalidMapping {
        /// Deterministic mapping diagnostic.
        message: String,
    },
    /// A mapping referenced an observed tensor that does not exist.
    #[error("mapping source tensor `{tensor}` does not exist")]
    MissingMappingSource {
        /// Missing observed key.
        tensor: String,
    },
    /// A mapping attempted to construct a target unknown to the model.
    #[error("mapping target tensor `{tensor}` is not in the expected model inventory")]
    UnknownMappingTarget {
        /// Unknown target key.
        tensor: String,
    },
    /// Two operations attempted to provide one model parameter.
    #[error("multiple mapping operations produce target tensor `{tensor}`")]
    MappingTargetCollision {
        /// Colliding target key.
        tensor: String,
    },
    /// Two consuming operations attempted to reuse a checkpoint tensor.
    #[error("checkpoint tensor `{tensor}` is consumed by multiple mapping operations")]
    MappingSourceCollision {
        /// Reused source key.
        tensor: String,
    },
    /// A mapped tensor shape differed from the model parameter shape.
    #[error("shape mismatch for `{tensor}`: mapped {observed:?}, expected {expected:?}")]
    ShapeMismatch {
        /// Model parameter key.
        tensor: String,
        /// Expected shape.
        expected: Vec<u64>,
        /// Shape produced by the mapping.
        observed: Vec<u64>,
    },
    /// A mapped tensor dtype was incompatible with the configured policy.
    #[error("dtype mismatch for `{tensor}`: observed {observed}, expected {expected}")]
    DTypeMismatch {
        /// Model parameter key.
        tensor: String,
        /// Source or post-policy dtype.
        observed: TensorDType,
        /// Required model dtype.
        expected: TensorDType,
    },
    /// A planned parameter takes a dtype the family's checkpoints are measured to overflow.
    ///
    /// Raised by [`super::build_load_plan`] (through
    /// [`super::check_range_hazards`]) after strict planning and before any
    /// payload is read, when the family's [`super::MappingPlan`] declares a
    /// matching [`RangeHazard`] and [`super::LoadOptions::range_hazards`] is
    /// [`super::RangeHazardPolicy::Refuse`] (the default). The message names
    /// the checkpoints, the dtype, the declared evidence, the wider dtypes the
    /// loader can plan instead, whether packed weights with F32 activations
    /// are an alternative, and the [`super::RangeHazardPolicy::Accept`]
    /// opt-in.
    #[error("{}", super::hazard::refusal_message(.hazard, .target, *.parameters))]
    RangeHazard {
        /// The matched declaration: checkpoints, dtype, and measured evidence.
        hazard: RangeHazard,
        /// First planned parameter in the hazard's dtype, in canonical target order.
        target: String,
        /// Number of planned storage-owning parameters in the hazard's dtype.
        parameters: usize,
    },
    /// Strict validation found unexplained missing or unexpected keys.
    ///
    /// The message names the first of them, and `report` lists all.
    #[error("{}", strict_validation_message(*.missing, *.unexpected, .report))]
    StrictValidation {
        /// Number of unexplained expected tensors.
        missing: usize,
        /// Number of unexplained observed tensors.
        unexpected: usize,
        /// Detailed report suitable for user-facing diagnostics.
        report: Box<LoadReport>,
    },
    /// A shard changed after its header was inventoried during pass one.
    #[error("checkpoint artifact `{path}` changed between discovery and loading: {reason}")]
    ArtifactChanged {
        /// Canonical shard path recorded by discovery.
        path: PathBuf,
        /// Metadata invariant that no longer holds.
        reason: String,
    },
    /// A pass-two source descriptor disagreed with the discovered manifest.
    #[error("load plan source `{tensor}` does not match the checkpoint manifest: {reason}")]
    PlanManifestMismatch {
        /// Source tensor named by the plan.
        tensor: String,
        /// Descriptor mismatch.
        reason: String,
    },
    /// Tensor payload bytes were inconsistent with their declared metadata.
    #[error("invalid runtime payload for tensor `{tensor}`: {reason}")]
    InvalidTensorPayload {
        /// Tensor being materialized.
        tensor: String,
        /// Violated payload or shape invariant.
        reason: String,
    },
    /// A valid SafeTensors dtype has no unquantized Burn tensor representation.
    #[error("SafeTensors dtype {dtype} cannot be materialized by the Burn runtime")]
    UnsupportedRuntimeDType {
        /// Source dtype without a matching Burn [`burn::tensor::DType`].
        dtype: TensorDType,
    },
    /// The runtime cannot perform the requested scalar conversion.
    #[error("unsupported runtime dtype conversion from {source_dtype} to {target_dtype}")]
    UnsupportedDTypeConversion {
        /// Stored checkpoint dtype.
        source_dtype: TensorDType,
        /// Requested target dtype.
        target_dtype: TensorDType,
    },
    /// A checked host allocation could not be reserved.
    #[error("failed to reserve {bytes} host bytes while {context}")]
    AllocationFailed {
        /// Requested allocation size.
        bytes: u64,
        /// Operation requiring the allocation.
        context: &'static str,
    },
    /// Runtime staging would exceed the conservative pass-one bound.
    #[error("runtime staging for `{tensor}` requires {required} bytes, plan permits {planned}")]
    MemoryEstimateExceeded {
        /// Model parameter being materialized.
        tensor: String,
        /// Runtime-computed source-plus-output bound.
        required: u64,
        /// Bound recorded in [`super::MemoryEstimate`].
        planned: u64,
    },
}

/// Renders the message of [`CheckpointError::StrictValidation`].
///
/// It states both counts and names up to three tensors of each kind, since a
/// checkpoint can have tens of thousands of them. What the family adds
/// ([`LoadReport::hint`]) comes last.
fn strict_validation_message(missing: usize, unexpected: usize, report: &LoadReport) -> String {
    /// Tensors that are named of each kind.
    const NAMED: usize = 3;
    let mut message = format!(
        "strict checkpoint validation failed: {missing} missing, {unexpected} unexpected tensors"
    );
    for (kind, names) in [
        ("missing", &report.missing),
        ("unexpected", &report.unexpected),
    ] {
        if names.is_empty() {
            continue;
        }
        let named: Vec<_> = names
            .iter()
            .take(NAMED)
            .map(|name| format!("`{name}`"))
            .collect();
        message += &format!("; {kind}: {}", named.join(", "));
        if names.len() > NAMED {
            message += ", ...";
        }
    }
    if let Some(hint) = &report.hint {
        message += &format!(". {hint}");
    }
    message
}

impl CheckpointError {
    /// Wraps an I/O error with its operation and path.
    pub(crate) fn io(operation: &'static str, path: impl Into<PathBuf>, source: io::Error) -> Self {
        Self::Io {
            operation,
            path: path.into(),
            source,
        }
    }
}
