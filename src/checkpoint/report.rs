//! Auditable checkpoint load reports and memory estimates.
//!
//! Reports distinguish planned transformations from successful parameter writes
//! and verified physical equivalences. A partial failure retains the exact
//! successful write set; sorting the report does not imply execution order.
//! Storage estimates distinguish logical aliases from unique parameter owners,
//! and loader staging bounds exclude activations and backend transfer queues.
//! A strictly valid report establishes loading consistency, not reference parity
//! or advertised checkpoint support.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{ResolvedIndexTensorAlias, TensorDType};

/// Origin and storage of weights that were imported from a GGUF model.
///
/// The import undoes what the converter to GGUF changed, so every other part
/// of a [`LoadReport`] speaks of the original tensors. This record says what
/// was actually read. Weights in block types were quantized: they are decoded
/// exactly, but they are not the weights of the original checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufRecord {
    /// Files relative to the checkpoint root, in the order of their parts.
    pub files: Vec<String>,
    /// Version of the file format.
    pub version: u32,
    /// Architecture that the file names (`general.architecture`).
    pub architecture: String,
    /// Number and size of the imported tensors per storage type.
    pub storage: Vec<GgufStorageRecord>,
    /// Dtype that weights get under [`DTypePolicy::Auto`](super::DTypePolicy::Auto):
    /// the half-precision type in which most of them are stored, or else F32.
    pub weight_dtype: TensorDType,
    /// Settings of the original model that neither the metadata nor the tensors
    /// tell, with the values that the import uses.
    ///
    /// A name such as `rope_parameters.rope_type` is a path in the model's
    /// `config.json`, and `null` stands for a setting that is not made. The
    /// values are those with which llama.cpp runs the model. If the original
    /// configuration states another one, the imported model computes something
    /// else than the original: a Mistral model whose attention is limited to a
    /// sliding window is imported with unlimited attention, because the
    /// converter drops the window.
    pub assumed: BTreeMap<String, Value>,
    /// Metadata entries that were not used, such as names and licenses, or
    /// settings that this crate's tokenizer does not have.
    ///
    /// An entry of the architecture that the model here cannot represent is an
    /// error and never listed.
    pub unused_metadata: Vec<String>,
}

/// Imported tensors that are stored in one GGUF tensor type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufStorageRecord {
    /// ggml's name of the type, such as `q4_K`.
    pub tensor_type: String,
    /// Number of tensors in the file, which can each hold several original ones.
    pub tensors: u64,
    /// Bytes that they occupy in the file.
    pub bytes: u64,
}

/// Matrices of a checkpoint that are stored as FP8 and decoded for the model.
///
/// Every weight of such a matrix is one `F8_E4M3` byte times the scale of its block. The
/// product is rounded once to F32 and that value once to the parameter's dtype. In BF16 the
/// model holds the values of the copy that DeepSeek's converter writes. Decoding is no dtype
/// conversion: [`LoadReport::dtype_converted`] does not list these matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fp8Record {
    /// Number of matrices. One that is split into several parameters counts once.
    pub matrices: u64,
    /// Number of weights in them.
    pub elements: u64,
    /// Rows and columns of a block with one scale, or `None` for one scale per matrix.
    pub block_size: Option<[u64; 2]>,
}

/// Conservative memory figures computed before parameter allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MemoryEstimate {
    /// Sum of complete shard file sizes.
    pub artifact_bytes: u64,
    /// Sum of source tensor payload bytes, after decoding if the source is GGUF.
    pub checkpoint_tensor_bytes: u64,
    /// Bytes allocated for unique, non-aliased target parameters.
    pub target_parameter_bytes: u64,
    /// Logical model bytes when tied aliases are counted independently.
    pub logical_model_bytes: u64,
    /// Largest complete shard file size.
    ///
    /// This is an artifact metric, not loader staging: the local source reads
    /// one tensor interval at a time and never maps or buffers a whole shard.
    pub largest_shard_bytes: u64,
    /// Largest source tensor payload.
    pub largest_source_tensor_bytes: u64,
    /// Largest materialized target tensor produced by one operation.
    pub largest_target_tensor_bytes: u64,
    /// Largest pair of raw checkpoint payloads compared for exact equivalence.
    #[serde(default)]
    pub largest_equivalence_pair_bytes: u64,
    /// Conservative pass-two host bound for transforms and equivalence preflight.
    ///
    /// [`crate::checkpoint::build_load_plan`] sets it to the maximum of these
    /// terms: the largest shard plus the largest materialized output, the
    /// largest alias/owner payload pair compared for exact equivalence, and the
    /// largest operation that decodes MXFP4 (`blocks + scales + output`) or FP8
    /// ([`PlannedTensor::staging_bytes`](crate::checkpoint::PlannedTensor::staging_bytes)
    /// lists its buffers). It over-approximates
    /// what the executor stages for any single operation: one source and its
    /// output, only the source for an in-place equal-width cast, the buffers of
    /// a decoding, or one equivalence pair.
    /// [`crate::checkpoint::LoadPlan::required_host_staging_bytes`] computes
    /// that per-operation figure exactly. For a GGUF source a fourth term adds
    /// the buffers in which blocks are decoded to the most expensive operation.
    /// The runtime checks every planned
    /// operation against this field before reading any payload and fails with
    /// [`crate::checkpoint::CheckpointError::MemoryEstimateExceeded`] when an
    /// operation needs more. Architecture loaders may raise it to budget for
    /// staging inside their sinks, such as splitting a packed projection into
    /// components. Backend transfer queues and activations are excluded, so
    /// process-wide usage can be higher.
    pub peak_host_staging_bytes: u64,
}

/// Records a tensor whose key or layout changes during loading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransformRecord {
    /// Target model parameter.
    pub target: String,
    /// Source checkpoint tensors.
    pub sources: Vec<String>,
    /// Human-readable, stable operation name.
    pub operation: String,
}

/// Records one tied parameter alias.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AliasRecord {
    /// Model parameter receiving the alias.
    pub target: String,
    /// Already loaded target parameter that owns storage.
    pub source_target: String,
}

/// Records a floating-point dtype conversion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DTypeConversion {
    /// Target model parameter.
    pub target: String,
    /// Checkpoint dtype.
    pub source: TensorDType,
    /// Materialized model dtype.
    pub target_dtype: TensorDType,
}

/// Records one parameter carried in a packed quantized artifact form.
///
/// Two producers write these records: the Burnpack quantizer, for each payload
/// it stages into a sidecar, and a packed load, for each sidecar payload that
/// the architecture sink accepted. Either way the record describes the
/// artifact, not the model's in-memory storage. A packed load may install a
/// weight as its exact dequantized float values instead (see
/// [`install_packed_parameter`](super::install_packed_parameter) and
/// [`PackedInstall::Dequantized`](super::PackedInstall::Dequantized)); the
/// certified packed families do so wherever
/// [`packed_layout_is_exact`](super::packed_layout_is_exact) is `false`, as on
/// Burn Flex 0.21.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationRecord {
    /// Target model parameter.
    pub target: String,
    /// Stable scheme name of the packed artifact form, such as
    /// `symmetric-q4-g64-axis0`.
    pub scheme: String,
    /// Packed payload bytes (quantized values plus scales) of the artifact form.
    ///
    /// The records of a successful packed load sum to the Burnpack's decoded
    /// payload counters, which [`crate::loaded`] cross-checks. This is not a
    /// model memory figure: a weight installed as exact dequantized float
    /// values occupies its float size instead.
    pub bytes: u64,
}

/// Records one physical checkpoint tensor required to equal a storage owner.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CheckpointEquivalenceRecord {
    /// Redundant physical checkpoint key.
    pub alias: String,
    /// Canonical physical checkpoint key owning the model storage.
    pub owner: String,
}

impl CheckpointEquivalenceRecord {
    /// Creates one exact physical alias-to-owner equivalence record.
    #[must_use]
    pub fn new(alias: impl Into<String>, owner: impl Into<String>) -> Self {
        Self {
            alias: alias.into(),
            owner: owner.into(),
        }
    }
}

/// Exhaustive accounting of a checkpoint load attempt.
///
/// Vectors are sorted and deduplicated by [`LoadReport::finalize`] so reports are
/// reproducible across filesystems and shard-map iteration orders.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LoadReport {
    /// Parameters successfully applied to the model.
    pub applied: Vec<String>,
    /// Key/layout transformations planned or performed.
    pub transformed: Vec<TransformRecord>,
    /// Tied parameter aliases planned or performed.
    pub aliased: Vec<AliasRecord>,
    /// Index-only checkpoint keys resolved to physical storage-owning keys.
    ///
    /// These describe artifact serialization, whereas [`Self::aliased`]
    /// describes logical parameters that share storage in the executable model.
    #[serde(default)]
    pub checkpoint_aliases: Vec<ResolvedIndexTensorAlias>,
    /// Physical checkpoint equivalences that pass two must verify before writes.
    #[serde(default)]
    pub equivalence_planned: Vec<CheckpointEquivalenceRecord>,
    /// Physical checkpoint equivalences already verified byte-for-byte.
    #[serde(default)]
    pub equivalence_verified: Vec<CheckpointEquivalenceRecord>,
    /// Dtype conversions planned or performed.
    pub dtype_converted: Vec<DTypeConversion>,
    /// Parameters carried in a packed quantized artifact form: staged into a
    /// Burnpack sidecar, or read from one and accepted by the sink.
    ///
    /// Each record names the artifact's scheme and payload size; the installed
    /// storage may instead be exact dequantized float values (see
    /// [`QuantizationRecord`]).
    pub quantized: Vec<QuantizationRecord>,
    /// Unexpected source tensors accepted by an explicit allowlist.
    pub allowlisted_ignored: Vec<String>,
    /// Missing model parameters accepted by an explicit allowlist.
    pub allowlisted_missing: Vec<String>,
    /// Expected model parameters with no mapping.
    pub missing: Vec<String>,
    /// Checkpoint tensors not consumed or allowlisted.
    pub unexpected: Vec<String>,
    /// What the model's family adds to a failed strict validation, such as the
    /// setting that explains the unexpected tensors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    /// Pre-allocation memory estimate, when planning reached that stage.
    pub memory: Option<MemoryEstimate>,
    /// Origin of the weights if they were imported from GGUF.
    #[serde(default)]
    pub gguf: Option<GgufRecord>,
    /// Matrices that the model uses and the checkpoint stores as FP8, if there are any.
    ///
    /// The plan counts them before any is decoded. A load with packed weights takes the
    /// matrices that it finds in the packed file from there, and decodes only the others.
    #[serde(default)]
    pub fp8: Option<Fp8Record>,
}

impl LoadReport {
    /// Creates an empty report.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns true when strict validation found no unexplained mismatch.
    #[must_use]
    pub fn is_strictly_valid(&self) -> bool {
        self.missing.is_empty() && self.unexpected.is_empty()
    }

    /// Returns a planned report with every execution-progress category cleared.
    ///
    /// Execution starts from this state: `applied`, `quantized`, and
    /// `equivalence_verified` record only work that actually completes, while the
    /// planned categories are retained. The result is finalized.
    #[must_use]
    pub fn without_progress(&self) -> Self {
        let mut report = self.clone();
        report.applied.clear();
        report.quantized.clear();
        report.equivalence_verified.clear();
        report.finalize();
        report
    }

    /// Records quantized targets and restores deterministic ordering.
    pub fn extend_quantized(&mut self, records: impl IntoIterator<Item = QuantizationRecord>) {
        self.quantized.extend(records);
        self.finalize();
    }

    /// Records a parameter after the runtime has applied it.
    pub fn record_applied(&mut self, target: impl Into<String>) {
        self.applied.push(target.into());
    }

    /// Records a quantized parameter after the runtime has persisted it.
    pub fn record_quantized(&mut self, record: QuantizationRecord) {
        self.quantized.push(record);
    }

    /// Records one successful raw-payload equivalence comparison.
    pub fn record_equivalence_verified(&mut self, record: CheckpointEquivalenceRecord) {
        self.equivalence_verified.push(record);
    }

    /// Sorts and deduplicates all set-like report categories.
    pub fn finalize(&mut self) {
        self.applied.sort();
        self.applied.dedup();
        self.allowlisted_ignored.sort();
        self.allowlisted_ignored.dedup();
        self.allowlisted_missing.sort();
        self.allowlisted_missing.dedup();
        self.missing.sort();
        self.missing.dedup();
        self.unexpected.sort();
        self.unexpected.dedup();
        self.transformed.sort_by(|a, b| a.target.cmp(&b.target));
        self.transformed.dedup();
        self.aliased.sort_by(|a, b| a.target.cmp(&b.target));
        self.aliased.dedup();
        self.checkpoint_aliases.sort();
        self.checkpoint_aliases.dedup();
        self.equivalence_planned.sort();
        self.equivalence_planned.dedup();
        self.equivalence_verified.sort();
        self.equivalence_verified.dedup();
        self.dtype_converted.sort_by(|a, b| a.target.cmp(&b.target));
        self.dtype_converted.dedup();
        self.quantized.sort_by(|a, b| a.target.cmp(&b.target));
        self.quantized.dedup();
    }
}

#[cfg(test)]
#[path = "report_tests.rs"]
mod tests;
