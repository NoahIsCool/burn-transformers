//! Content-integrity binding for Burnpack sidecars.
//!
//! A packed weight has meaning only relative to both the bytes from which it was
//! quantized and the architecture transformation that produced its final tensor.
//! Version-two manifests therefore bind two independent domains:
//!
//! - every complete SafeTensors shard, including its header, is identified by a
//!   SHA-256 digest and exact byte length; and
//! - the complete storage-owning, alias, and physical-equivalence topology of the
//!   validated [`LoadPlan`] is encoded with length-prefixed fields and hashed.
//!
//! Length prefixes make the plan encoding injective without depending on JSON
//! spelling or Rust's unstable debug representation. Hashing is streamed through
//! one fixed [`PROVENANCE_HASH_BUFFER_BYTES`] budget per pass, split evenly among
//! up to eight concurrent shard workers, so checkpoint provenance needs constant
//! host memory while large multi-shard checkpoints hash in parallel. A failure
//! cancels every later shard in manifest order: none is claimed afterwards, and
//! in-flight reads of later shards stop at their next chunk boundary, while
//! earlier shards finish exactly as in a sequential pass.
//!
//! These hashes detect accidental corruption and bind a sidecar to externally
//! trusted checkpoint and manifest contents. They are not signatures and do not
//! establish the origin authenticity of an artifact supplied by a hostile party: it can
//! replace its manifest and payload hashes together. Local pre/post verification
//! additionally assumes ordinary, non-adversarial filesystem concurrency. An
//! attacker able to restore the exact expected bytes between observations (an
//! ABA replacement) remains outside this mechanism's guarantees.

use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::{Component, Path},
    sync::atomic::{AtomicUsize, Ordering},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use super::hash_workers::PROVENANCE_HASH_BUFFER_BYTES;
use super::{
    QuantizationError, Result,
    hash_workers::{hash_worker_count, worker_share},
};
use crate::checkpoint::{
    ArtifactSource, CheckpointManifest, LoadPlan, PlannedSource, PlannedTensor, PlannedTransform,
    artifact::deserialize_unique_map,
    containment::{OpenFault, ReopenFault, reopen_contained},
    lexical::{canonical_components, is_lowercase_sha256, lexical_path_violation, spell_lower_hex},
};

/// Domain separator for the canonical v2 load-plan digest.
const PLAN_DOMAIN: &[u8] = b"transformers.burnpack.load-plan.v2\0";
/// SHA-256 identity and exact length of one complete SafeTensors shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BurnpackShardProvenance {
    /// Complete file length, including SafeTensors header and data section.
    pub file_bytes: u64,
    /// Lowercase hexadecimal SHA-256 over the complete file contents.
    pub sha256: String,
}

impl BurnpackShardProvenance {
    /// Validates the fixed-width lowercase digest representation.
    pub fn validate(&self) -> Result<()> {
        validate_sha256(&self.sha256, "checkpoint shard")
    }
}

/// Content identity of the checkpoint and architecture plan behind a sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BurnpackProvenance {
    /// Lowercase SHA-256 of the canonical, domain-separated [`LoadPlan`].
    pub load_plan_sha256: String,
    /// Complete shard identities keyed by validated root-relative path.
    #[serde(deserialize_with = "deserialize_unique_map")]
    pub checkpoint_shards: BTreeMap<String, BurnpackShardProvenance>,
}

impl BurnpackProvenance {
    /// Validates digest spelling, shard keys, and the non-empty source inventory.
    pub fn validate(&self) -> Result<()> {
        validate_sha256(&self.load_plan_sha256, "load plan")?;
        if self.checkpoint_shards.is_empty() {
            return Err(QuantizationError::InvalidProvenance {
                reason: "checkpoint shard digest map is empty".into(),
            });
        }
        for (relative_path, shard) in &self.checkpoint_shards {
            // Path::components removes internal `.` segments. Check the original
            // spelling as well, so one shard cannot have multiple lexical keys;
            // the verified byte rules reject every empty, `.`, or `..` component.
            if lexical_path_violation(relative_path.as_bytes()).is_some()
                || !canonical_components(relative_path.as_bytes())
                || Path::new(relative_path).is_absolute()
                || Path::new(relative_path)
                    .components()
                    .any(|component| !matches!(component, Component::Normal(_)))
                || !relative_path.ends_with(".safetensors")
            {
                return Err(QuantizationError::InvalidProvenance {
                    reason: format!(
                        "checkpoint shard path `{relative_path}` is not a normalized relative .safetensors path"
                    ),
                });
            }
            if shard.file_bytes == 0 {
                return Err(QuantizationError::InvalidProvenance {
                    reason: format!("checkpoint shard `{relative_path}` has zero length"),
                });
            }
            shard.validate()?;
        }
        Ok(())
    }
}

/// Bounded I/O performed while hashing local checkpoint content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProvenanceHashStats {
    /// Complete hash passes that reached the end of every shard.
    pub passes_completed: u64,
    /// Complete checkpoint shards hashed successfully.
    pub shards_hashed: usize,
    /// Bytes read and fed to SHA-256, including a partial shard on failure.
    pub bytes_hashed: u64,
    /// Hash read-buffer bytes allocated by the pass, summed over its workers.
    ///
    /// Workers split [`PROVENANCE_HASH_BUFFER_BYTES`] evenly and allocate their
    /// share lazily, once, before their first read, so this is zero when no
    /// shard reached its first read and never exceeds the budget. A completed
    /// pass in which every worker read reports exactly the budget. It bounds all
    /// hash-buffer memory live at once and is separate from model staging bounds.
    pub peak_buffer_bytes: usize,
}

/// Provenance hashing performed on the two sides of model execution.
///
/// `None` means that pass was not attempted, as for a v1 load or an earlier
/// contract failure. `Some` retains partial byte and shard progress even when
/// the corresponding pass failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProvenanceExecutionStats {
    /// Hashing completed or attempted before checkpoint execution.
    pub pre_execution: Option<ProvenanceHashStats>,
    /// Hashing completed or attempted after checkpoint execution.
    pub post_execution: Option<ProvenanceHashStats>,
}

impl ProvenanceExecutionStats {
    /// Returns total bytes fed to SHA-256 across both sequential passes.
    #[must_use]
    pub fn bytes_hashed(self) -> u128 {
        u128::from(self.pre_execution.map_or(0, |stats| stats.bytes_hashed))
            + u128::from(self.post_execution.map_or(0, |stats| stats.bytes_hashed))
    }

    /// Returns the maximum additional hash-buffer ownership across either pass.
    #[must_use]
    pub fn peak_buffer_bytes(self) -> usize {
        self.pre_execution
            .map_or(0, |stats| stats.peak_buffer_bytes)
            .max(
                self.post_execution
                    .map_or(0, |stats| stats.peak_buffer_bytes),
            )
    }
}

/// Internal hashing error that retains I/O performed before failure.
pub(crate) struct ProvenanceHashFailure {
    /// Root quantization or filesystem error.
    pub error: QuantizationError,
    /// Hashing counters through the failing read.
    pub stats: ProvenanceHashStats,
}

/// Computes the canonical, domain-separated v2 load-plan SHA-256.
#[must_use]
pub fn load_plan_sha256(plan: &LoadPlan) -> String {
    let mut hasher = Sha256::new();
    hasher.update(PLAN_DOMAIN);

    hash_len(&mut hasher, plan.equivalences.len());
    for equivalence in &plan.equivalences {
        hash_source(&mut hasher, &equivalence.alias);
        hash_source(&mut hasher, &equivalence.owner);
    }

    hash_len(&mut hasher, plan.tensors.len());
    for tensor in &plan.tensors {
        hash_tensor(&mut hasher, tensor);
    }

    hash_len(&mut hasher, plan.aliases.len());
    for alias in &plan.aliases {
        hash_tensor(&mut hasher, alias);
    }

    hex_digest(hasher.finalize())
}

/// Refuses a checkpoint whose files a sidecar cannot be bound to.
///
/// A sidecar identifies the SafeTensors shards that it belongs to and leaves
/// everything that is not packed to them. A GGUF model has no such shards.
pub(super) fn require_safetensors(manifest: &CheckpointManifest) -> Result<()> {
    match &manifest.source {
        ArtifactSource::Gguf { relative_path, .. } => Err(QuantizationError::GgufCheckpoint {
            file: relative_path.clone(),
        }),
        ArtifactSource::Single { .. } | ArtifactSource::Index { .. } => Ok(()),
    }
}

/// Hashes every complete local shard and combines it with the exact load-plan digest.
///
/// A GGUF model is refused before any of it is read.
///
/// Paths and opened files are revalidated against the discovery manifest before
/// bytes enter SHA-256. Callers doing conversion should hash once before and once
/// after quantization and require equality, preventing a checkpoint modification
/// from silently spanning the conversion interval.
pub fn hash_local_checkpoint_provenance(
    manifest: &CheckpointManifest,
    plan: &LoadPlan,
) -> Result<(BurnpackProvenance, ProvenanceHashStats)> {
    hash_local_checkpoint_provenance_audited(manifest, plan).map_err(|failure| failure.error)
}

/// Hashes local provenance while retaining partial I/O counters on failure.
///
/// Shards are hashed concurrently (see [`hash_shards_concurrently`]); results
/// are then combined in manifest order, so the digests do not depend on thread
/// scheduling. A failure at shard `f` cancels only shards after `f`, so every
/// shard before `f` is hashed completely, exactly as in a sequential pass, and
/// the reported error is always the first failure in manifest order. On
/// failure the counters cover exactly the bytes actually hashed: the complete
/// prefix plus any partial reads of later shards that were already in flight.
pub(crate) fn hash_local_checkpoint_provenance_audited(
    manifest: &CheckpointManifest,
    plan: &LoadPlan,
) -> std::result::Result<(BurnpackProvenance, ProvenanceHashStats), ProvenanceHashFailure> {
    let mut checkpoint_shards = BTreeMap::new();
    let mut stats = ProvenanceHashStats::default();
    require_safetensors(manifest).map_err(|error| ProvenanceHashFailure { error, stats })?;
    let mut first_error = None;
    let workers = hash_worker_count(
        manifest.shards.len(),
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
    );
    let outcomes = hash_shards_concurrently(manifest, workers);
    let all_claimed = outcomes.iter().all(Option::is_some);
    let attempted = manifest
        .shards
        .iter()
        .zip(outcomes)
        .filter_map(|(shard, outcome)| Some((shard, outcome?)));
    for (shard, (digest, shard_stats)) in attempted {
        if let Err(error) = accumulate_hash_stats(&mut stats, shard_stats) {
            first_error.get_or_insert(error);
            continue;
        }
        match digest {
            Ok(Some(digest)) => {
                if checkpoint_shards
                    .insert(shard.relative_path.clone(), digest)
                    .is_some()
                {
                    first_error.get_or_insert(QuantizationError::InvalidProvenance {
                        reason: format!(
                            "checkpoint manifest repeats shard `{}`",
                            shard.relative_path
                        ),
                    });
                }
            }
            // Cancelled because an earlier shard failed; that failure is reported.
            Ok(None) => {}
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
    }
    if let Some(error) = first_error {
        return Err(ProvenanceHashFailure { error, stats });
    }
    // Shards go unclaimed or cancelled only after a failure, which returned above.
    if !all_claimed || checkpoint_shards.len() != manifest.shards.len() {
        return Err(ProvenanceHashFailure {
            error: QuantizationError::InvalidProvenance {
                reason: "provenance hash pass ended before hashing every shard".into(),
            },
            stats,
        });
    }
    stats.passes_completed = 1;
    let provenance = BurnpackProvenance {
        load_plan_sha256: load_plan_sha256(plan),
        checkpoint_shards,
    };
    provenance
        .validate()
        .map_err(|error| ProvenanceHashFailure { error, stats })?;
    Ok((provenance, stats))
}

/// One claimed shard's digest, `None` when cancelled, or its failure, plus the
/// counters of that shard's own hash attempt.
type ShardHashOutcome = (Result<Option<BurnpackShardProvenance>>, ProvenanceHashStats);

/// Hashes shards on `workers` threads, returning each shard's outcome by index.
///
/// SHA-256 is sequential within a file, so parallelism is across shards: each
/// worker claims the next unclaimed shard from an atomic counter, in manifest
/// order, and streams it through its own `PROVENANCE_HASH_BUFFER_BYTES /
/// workers` share of the pass budget. A failing shard lowers the shared
/// `first_failure` index; shards after it are no longer claimed, and in-flight
/// reads of shards after it stop at their next chunk. Shards before it are never
/// cancelled, so entries `0..=first_failure` are always present and complete.
/// Entries for shards that were never claimed are `None`. One worker runs on the
/// calling thread.
fn hash_shards_concurrently(
    manifest: &CheckpointManifest,
    workers: usize,
) -> Vec<Option<ShardHashOutcome>> {
    let shard_count = manifest.shards.len();
    // Verified: power-of-two worker counts split the budget exactly.
    let share = worker_share(workers);
    let next = AtomicUsize::new(0);
    let first_failure = AtomicUsize::new(usize::MAX);
    // Claims and hashes shards in order until none remain before a failure.
    let run_worker = || {
        let mut buffer = HashBuffer::new(share);
        let mut claimed = Vec::new();
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= shard_count || index > first_failure.load(Ordering::Relaxed) {
                break claimed;
            }
            let cancellation = Cancellation {
                first_failure: &first_failure,
                index,
            };
            let mut stats = ProvenanceHashStats::default();
            let shard = &manifest.shards[index];
            let digest = hash_shard(manifest, shard, &mut buffer, cancellation, &mut stats);
            if digest.is_err() {
                first_failure.fetch_min(index, Ordering::Relaxed);
            }
            claimed.push((index, (digest, stats)));
        }
    };

    let mut outcomes = (0..shard_count).map(|_| None).collect::<Vec<_>>();
    let mut record = |claimed: Vec<(usize, ShardHashOutcome)>| {
        for (index, outcome) in claimed {
            outcomes[index] = Some(outcome);
        }
    };
    if workers <= 1 || shard_count <= 1 {
        record(run_worker());
    } else {
        std::thread::scope(|scope| {
            let handles = (0..workers)
                .map(|_| scope.spawn(run_worker))
                .collect::<Vec<_>>();
            for handle in handles {
                record(
                    handle
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
                );
            }
        });
    }
    outcomes
}

/// Tells one shard's read loop whether an earlier shard has failed.
#[derive(Debug, Clone, Copy)]
struct Cancellation<'a> {
    /// Smallest failing shard index so far, or `usize::MAX`.
    first_failure: &'a AtomicUsize,
    /// Manifest index of the shard being hashed.
    index: usize,
}

impl Cancellation<'_> {
    /// Returns whether a shard earlier in manifest order has already failed.
    fn is_cancelled(self) -> bool {
        self.first_failure.load(Ordering::Relaxed) < self.index
    }
}

/// One worker's lazily allocated share of a pass's hash-buffer budget.
struct HashBuffer {
    /// Read buffer, empty until the worker's first shard passes its file checks.
    bytes: Vec<u8>,
    /// Bytes this worker may own: the pass budget divided by the worker count.
    share: usize,
}

impl HashBuffer {
    /// Creates an unallocated buffer with a fixed share of the pass budget.
    fn new(share: usize) -> Self {
        Self {
            bytes: Vec::new(),
            share,
        }
    }

    /// Returns the read buffer, allocating it once and charging it to `stats`.
    fn get(&mut self, stats: &mut ProvenanceHashStats) -> Result<&mut [u8]> {
        if self.bytes.is_empty() {
            self.bytes.try_reserve_exact(self.share).map_err(|_| {
                QuantizationError::AllocationFailed {
                    context: "checkpoint provenance hash buffer",
                    requested: self.share,
                }
            })?;
            self.bytes.resize(self.share, 0);
            stats.peak_buffer_bytes = stats.peak_buffer_bytes.saturating_add(self.share);
        }
        Ok(&mut self.bytes)
    }
}

/// Adds one shard's counters to a pass total with overflow checks.
fn accumulate_hash_stats(
    total: &mut ProvenanceHashStats,
    shard: ProvenanceHashStats,
) -> Result<()> {
    total.bytes_hashed = total.bytes_hashed.checked_add(shard.bytes_hashed).ok_or(
        QuantizationError::ByteLengthOverflow {
            context: "provenance checkpoint byte count",
        },
    )?;
    total.shards_hashed = total.shards_hashed.checked_add(shard.shards_hashed).ok_or(
        QuantizationError::ByteLengthOverflow {
            context: "provenance shard count",
        },
    )?;
    // Each worker charges its buffer share once, so shares add up per pass.
    total.peak_buffer_bytes = total
        .peak_buffer_bytes
        .checked_add(shard.peak_buffer_bytes)
        .ok_or(QuantizationError::ByteLengthOverflow {
            context: "provenance hash buffer bytes",
        })?;
    Ok(())
}

/// Verifies an artifact's exact plan binding without accessing checkpoint bytes.
pub fn verify_load_plan_provenance(plan: &LoadPlan, provenance: &BurnpackProvenance) -> Result<()> {
    provenance.validate()?;
    let actual = load_plan_sha256(plan);
    if actual != provenance.load_plan_sha256 {
        return Err(QuantizationError::LoadPlanProvenanceMismatch {
            expected: provenance.load_plan_sha256.clone(),
            actual,
        });
    }
    Ok(())
}

/// Verifies every complete local checkpoint shard against persisted v2 provenance.
pub fn verify_local_checkpoint_provenance(
    manifest: &CheckpointManifest,
    plan: &LoadPlan,
    expected: &BurnpackProvenance,
) -> Result<ProvenanceHashStats> {
    verify_load_plan_provenance(plan, expected)?;
    preflight_local_checkpoint_provenance(manifest, expected)?;
    let (actual, stats) = hash_local_checkpoint_provenance(manifest, plan)?;
    compare_checkpoint_provenance(&actual, expected)?;
    Ok(stats)
}

/// Rejects mismatched shard sets and lengths before allocating a hash buffer.
pub(crate) fn preflight_local_checkpoint_provenance(
    manifest: &CheckpointManifest,
    expected: &BurnpackProvenance,
) -> Result<()> {
    expected.validate()?;
    if manifest.shards.len() != expected.checkpoint_shards.len() {
        return Err(QuantizationError::InvalidProvenance {
            reason: format!(
                "checkpoint shard count {} does not match sidecar count {}",
                manifest.shards.len(),
                expected.checkpoint_shards.len()
            ),
        });
    }

    let mut observed = BTreeMap::new();
    for shard in &manifest.shards {
        if observed.insert(shard.relative_path.as_str(), ()).is_some() {
            return Err(QuantizationError::InvalidProvenance {
                reason: format!(
                    "checkpoint manifest repeats shard `{}`",
                    shard.relative_path
                ),
            });
        }
        let expected_shard = expected
            .checkpoint_shards
            .get(&shard.relative_path)
            .ok_or_else(|| QuantizationError::InvalidProvenance {
                reason: format!(
                    "checkpoint manifest contains shard `{}` absent from sidecar provenance",
                    shard.relative_path
                ),
            })?;
        if shard.file_bytes != expected_shard.file_bytes {
            return Err(QuantizationError::CheckpointProvenanceLengthMismatch {
                shard: shard.relative_path.clone(),
                expected: expected_shard.file_bytes,
                actual: shard.file_bytes,
            });
        }
        let metadata =
            fs::symlink_metadata(&shard.path).map_err(|source| QuantizationError::ArtifactIo {
                operation: "inspect checkpoint shard before provenance hashing",
                path: shard.path.clone(),
                source,
            })?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(QuantizationError::InvalidProvenance {
                reason: format!(
                    "checkpoint shard `{}` is not a regular non-symlink file",
                    shard.relative_path
                ),
            });
        }
        if metadata.len() != expected_shard.file_bytes {
            return Err(QuantizationError::CheckpointProvenanceLengthMismatch {
                shard: shard.relative_path.clone(),
                expected: expected_shard.file_bytes,
                actual: metadata.len(),
            });
        }
    }
    Ok(())
}

/// Compares a freshly hashed complete shard inventory with persisted provenance.
pub(crate) fn compare_checkpoint_provenance(
    actual: &BurnpackProvenance,
    expected: &BurnpackProvenance,
) -> Result<()> {
    if actual.checkpoint_shards.len() != expected.checkpoint_shards.len() {
        return Err(QuantizationError::InvalidProvenance {
            reason: format!(
                "checkpoint shard count {} does not match sidecar count {}",
                actual.checkpoint_shards.len(),
                expected.checkpoint_shards.len()
            ),
        });
    }
    for (relative_path, expected_shard) in &expected.checkpoint_shards {
        let actual_shard = actual.checkpoint_shards.get(relative_path).ok_or_else(|| {
            QuantizationError::InvalidProvenance {
                reason: format!("sidecar references absent checkpoint shard `{relative_path}`"),
            }
        })?;
        if actual_shard.file_bytes != expected_shard.file_bytes {
            return Err(QuantizationError::CheckpointProvenanceLengthMismatch {
                shard: relative_path.clone(),
                expected: expected_shard.file_bytes,
                actual: actual_shard.file_bytes,
            });
        }
        if actual_shard.sha256 != expected_shard.sha256 {
            return Err(QuantizationError::CheckpointProvenanceDigestMismatch {
                shard: relative_path.clone(),
                expected: expected_shard.sha256.clone(),
                actual: actual_shard.sha256.clone(),
            });
        }
    }
    Ok(())
}

/// Hashes a tensor work item including all post-transform and source semantics.
fn hash_tensor(hasher: &mut Sha256, tensor: &PlannedTensor) {
    hash_str(hasher, &tensor.target);
    hash_len(hasher, tensor.sources.len());
    for source in &tensor.sources {
        hash_source(hasher, source);
    }
    match &tensor.transform {
        PlannedTransform::Identity => hasher.update([0]),
        PlannedTransform::Transpose2d => hasher.update([1]),
        PlannedTransform::Slice {
            axis,
            start,
            length,
        } => {
            hasher.update([2]);
            hash_usize(hasher, *axis);
            hasher.update(start.to_le_bytes());
            hasher.update(length.to_le_bytes());
        }
        PlannedTransform::Concatenate { axis } => {
            hasher.update([3]);
            hash_usize(hasher, *axis);
        }
        PlannedTransform::Alias { source_target } => {
            hasher.update([4]);
            hash_str(hasher, source_target);
        }
        PlannedTransform::DequantizeMxfp4 => hasher.update([5]),
    }
    hash_shape(hasher, &tensor.shape);
    hash_str(hasher, tensor.dtype.as_str());
}

/// Hashes one immutable SafeTensors descriptor with unambiguous field boundaries.
///
/// The scales and the block size of an FP8 matrix follow its descriptor, because they decide
/// about its values. The block size comes from `config.json`, which is not hashed itself.
/// Nothing is added for any other source, so the digests of plans without FP8 matrices, and
/// the packed files that record them, stay as they were. The two forms cannot be confused:
/// the executor accepts the dtype `F8_E4M3` only with scales in a tensor's sources, and only
/// without them in a comparison of two stored copies.
fn hash_source(hasher: &mut Sha256, source: &PlannedSource) {
    hash_str(hasher, &source.name);
    hash_str(hasher, &source.shard);
    hash_shape(hasher, &source.shape);
    hash_str(hasher, source.dtype.as_str());
    hasher.update(source.data_offsets[0].to_le_bytes());
    hasher.update(source.data_offsets[1].to_le_bytes());
    if let Some(fp8) = &source.fp8 {
        hash_source(hasher, &fp8.scales);
        hash_shape(hasher, fp8.block_size.as_slice().as_flattened());
    }
}

/// Explains why an inventoried shard could not be opened again for hashing.
fn reopen_error(
    shard: &crate::checkpoint::ShardInventory,
    fault: ReopenFault,
) -> QuantizationError {
    let io = |operation: &'static str, source| QuantizationError::ArtifactIo {
        operation,
        path: shard.path.clone(),
        source,
    };
    let invalid = |problem: &str| QuantizationError::InvalidProvenance {
        reason: format!("checkpoint shard `{}` {problem}", shard.relative_path),
    };
    match fault {
        ReopenFault::Unresolved(source) => {
            io("canonicalize checkpoint shard for provenance", source)
        }
        ReopenFault::Moved { .. } => invalid("resolves outside its discovered canonical path"),
        ReopenFault::Open(OpenFault::Inspect(source)) => {
            io("inspect checkpoint shard for provenance", source)
        }
        ReopenFault::Open(OpenFault::NotRegular | OpenFault::OpenedNotRegular) => {
            invalid("is not a regular non-symlink file")
        }
        ReopenFault::Open(OpenFault::Open(source)) => {
            io("open checkpoint shard for provenance", source)
        }
        ReopenFault::Open(OpenFault::InspectOpened(source)) => {
            io("inspect opened checkpoint shard for provenance", source)
        }
        ReopenFault::Open(OpenFault::Replaced) => {
            invalid("changed between path inspection and open")
        }
    }
}

/// Hashes one complete shard after path, inode, and length revalidation.
///
/// Returns `Ok(None)` when `cancellation` fires before a read: an earlier shard
/// failed, so this partial digest is worthless. The checks before the first read
/// always run, so file faults are still reported; `stats` counts every byte
/// actually hashed.
fn hash_shard(
    manifest: &CheckpointManifest,
    shard: &crate::checkpoint::ShardInventory,
    buffer: &mut HashBuffer,
    cancellation: Cancellation<'_>,
    stats: &mut ProvenanceHashStats,
) -> Result<Option<BurnpackShardProvenance>> {
    let canonical = shard.path.clone();
    let (mut file, opened_metadata) =
        reopen_contained(&manifest.root, &shard.relative_path, &canonical)
            .map_err(|fault| reopen_error(shard, fault))?;
    if opened_metadata.len() != shard.file_bytes {
        return Err(QuantizationError::CheckpointProvenanceLengthMismatch {
            shard: shard.relative_path.clone(),
            expected: shard.file_bytes,
            actual: opened_metadata.len(),
        });
    }

    let mut hasher = Sha256::new();
    let buffer = buffer.get(stats)?;
    let mut bytes_read = 0_u64;
    loop {
        if cancellation.is_cancelled() {
            return Ok(None);
        }
        let count = file
            .read(buffer)
            .map_err(|source| QuantizationError::ArtifactIo {
                operation: "hash checkpoint shard provenance",
                path: canonical.clone(),
                source,
            })?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
        stats.bytes_hashed = stats.bytes_hashed.checked_add(count as u64).ok_or(
            QuantizationError::ByteLengthOverflow {
                context: "provenance checkpoint byte count",
            },
        )?;
        bytes_read =
            bytes_read
                .checked_add(count as u64)
                .ok_or(QuantizationError::ByteLengthOverflow {
                    context: "hashed checkpoint shard bytes",
                })?;
    }
    if bytes_read != shard.file_bytes {
        return Err(QuantizationError::CheckpointProvenanceLengthMismatch {
            shard: shard.relative_path.clone(),
            expected: shard.file_bytes,
            actual: bytes_read,
        });
    }
    stats.shards_hashed =
        stats
            .shards_hashed
            .checked_add(1)
            .ok_or(QuantizationError::ByteLengthOverflow {
                context: "provenance shard count",
            })?;
    Ok(Some(BurnpackShardProvenance {
        file_bytes: shard.file_bytes,
        sha256: hex_digest(hasher.finalize()),
    }))
}

/// Hashes one length-prefixed UTF-8 string.
fn hash_str(hasher: &mut Sha256, value: &str) {
    hash_len(hasher, value.len());
    hasher.update(value.as_bytes());
}

/// Hashes one length-prefixed tensor shape.
fn hash_shape(hasher: &mut Sha256, shape: &[u64]) {
    hash_len(hasher, shape.len());
    for dimension in shape {
        hasher.update(dimension.to_le_bytes());
    }
}

/// Hashes a collection length in a platform-independent width.
fn hash_len(hasher: &mut Sha256, value: usize) {
    hash_usize(hasher, value);
}

/// Hashes a host integer after widening to the v2 wire width.
fn hash_usize(hasher: &mut Sha256, value: usize) {
    hasher.update((value as u64).to_le_bytes());
}

/// Encodes a digest without adding a separate hexadecimal dependency.
///
/// The verified [`spell_lower_hex`] writes two lowercase digits per byte, high nibble first, so a SHA-256
/// digest spells as the 64 lowercase hexadecimal bytes that
/// [`validate_sha256`] accepts.
fn hex_digest(digest: impl AsRef<[u8]>) -> String {
    let bytes = digest.as_ref();
    let mut spelled = vec![0_u8; bytes.len() * 2];
    spell_lower_hex(bytes, &mut spelled);
    spelled.into_iter().map(char::from).collect()
}

/// Computes the digest of a fully materialized packed tensor payload.
pub(crate) fn packed_payload_sha256(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_digest(hasher.finalize())
}

/// Computes the writer-side digest without allocating a combined payload.
///
/// Scales are hashed in the same bounded little-endian chunks that the staging
/// writer emits, so the digest covers exactly the canonical payload bytes.
pub(crate) fn quantized_payload_sha256(packed_values: &[u8], scales: &[f32]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(packed_values);
    let _ = super::reference::for_each_scale_chunk(scales, |chunk| {
        hasher.update(chunk);
        Ok::<(), std::convert::Infallible>(())
    });
    hex_digest(hasher.finalize())
}

/// Writer adapter that SHA-256-hashes exactly the bytes its inner writer accepts.
///
/// Staging a payload through this adapter computes its digest in the same pass
/// as the write, and the digest then describes the staged bytes themselves
/// rather than a separate re-encoding of the in-memory weight.
pub(crate) struct DigestingWriter<W> {
    /// Destination receiving the payload.
    inner: W,
    /// Running digest of every accepted byte, in order.
    hasher: Sha256,
}

impl<W: std::io::Write> DigestingWriter<W> {
    /// Wraps a destination with an empty running digest.
    pub(crate) fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }

    /// Returns the lowercase hexadecimal digest of all accepted bytes.
    pub(crate) fn finish(self) -> String {
        hex_digest(self.hasher.finalize())
    }
}

impl<W: std::io::Write> std::io::Write for DigestingWriter<W> {
    /// Forwards one write and hashes only the prefix the destination accepted.
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buffer)?;
        self.hasher.update(&buffer[..written]);
        Ok(written)
    }

    /// Flushes the destination; the digest holds no buffered bytes.
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Enforces canonical lowercase SHA-256 spelling.
///
/// The verified [`is_lowercase_sha256`] accepts exactly 64 bytes of `0-9a-f`.
pub(crate) fn validate_sha256(digest: &str, subject: &str) -> Result<()> {
    if !is_lowercase_sha256(digest.as_bytes()) {
        return Err(QuantizationError::InvalidProvenance {
            reason: format!("{subject} SHA-256 must be 64 lowercase hexadecimal characters"),
        });
    }
    Ok(())
}

#[cfg(test)]
#[path = "provenance_tests.rs"]
mod tests;
