//! Running totals of a staging session, the limits that bound them, and size estimates.
//!
//! A session counts its tensors, their staged bytes, and the bytes that its JSON
//! manifest will need. An append is admitted against all four limits before anything
//! is written ([`super::super::staging::admit_tensor`] for the first three and
//! [`super::super::staging::bounded_add`] for the manifest), and [`totals_after_append`]
//! gives the totals that the session takes over once the payload is committed.
//!
//! A conversion adds up its whole planned inventory with the same steps before it
//! reads a source, so that a sidecar that cannot fit fails at once. The manifest is
//! estimated from above by [`entry_estimate`] and [`shard_estimate`]; its actual bytes
//! are checked again when it is written.
//!
//! The module holds only integer logic, free of Burn types and I/O, so that Verus
//! checks these exact bodies through `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! - An admitted append changes the totals exactly by its own sizes and leaves every
//!   total within its limit. A new session's manifest estimate already covers the
//!   envelope, so it may exceed a very small manifest limit; such a session admits no
//!   tensor at all.
//! - The step-by-step check accepts a nonempty inventory exactly when the number of
//!   tensors, every payload, the sum of the payloads, and the sum of the manifest
//!   entries fit (`lemma_inventory_fits_by_sums`). The order of the tensors therefore
//!   does not matter (`lemma_inventory_order_is_irrelevant`): an inventory that was
//!   accepted in plan order is never refused in the order in which the executor reads
//!   the checkpoint.
//! - Both estimates are exact sums or report which step overflows `u64`.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Resource limits for an incremental Burnpack conversion session.
///
/// Defaults stay within Burn Store 0.21's public reader bounds: 100,000 total
/// tensors, 10 GiB per tensor on 64-bit hosts (2 GiB on 32-bit hosts), and a
/// 100 GiB artifact. The session reserves one tensor slot for its manifest and
/// extra artifact headroom for Burnpack metadata and 256-byte alignment. On a
/// 32-bit host, total staging defaults to 3 GiB so offsets remain representable.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BurnpackSessionLimits {
    /// Maximum number of quantized model tensors, excluding the reserved manifest.
    pub max_tensors: usize,
    /// Maximum sum of model payload bytes staged on disk.
    pub max_staged_bytes: u64,
    /// Maximum packed-plus-scale bytes for one model tensor.
    pub max_tensor_payload_bytes: u64,
    /// Maximum serialized JSON bytes in the reserved manifest tensor.
    pub max_manifest_bytes: usize,
    /// Maximum UTF-8 bytes in one architecture-owned tensor name.
    pub max_tensor_name_bytes: usize,
}

/// Current bounded-resource accounting for a write session.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(not(verus_keep_ghost), derive(Default))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BurnpackStagingStats {
    /// Number of quantized model tensors staged so far.
    pub tensor_count: usize,
    /// Sum of their packed-value and scale payload bytes.
    pub staged_payload_bytes: u64,
    /// Largest individual staged model payload.
    pub largest_payload_bytes: u64,
    /// Conservative upper estimate used to bound manifest serialization.
    pub estimated_manifest_bytes: u64,
}

/// Pretty-printing indentation added to each line of an entry nested in `tensors`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
const MANIFEST_ENTRY_INDENT: u64 = 4;
/// Key indentation, `": "` separator, and trailing `",\n"` around one entry.
#[cfg_attr(verus_keep_ghost, verus_verify)]
const MANIFEST_ENTRY_FRAMING: u64 = 8;
/// The v2 `"payload_sha256": "<64 hex digits>"` line bound later, with framing.
#[cfg_attr(verus_keep_ghost, verus_verify)]
const MANIFEST_DIGEST_LINE: u64 = 96;
/// Estimated fixed bytes for each provenance shard record.
#[cfg_attr(verus_keep_ghost, verus_verify)]
const MANIFEST_PROVENANCE_SHARD_OVERHEAD: u64 = 512;
/// Worst-case JSON escaping expands one source byte to six ASCII bytes.
#[cfg_attr(verus_keep_ghost, verus_verify)]
const JSON_STRING_ESCAPE_FACTOR: u64 = 6;

/// Returns the totals after committing one admitted `payload_bytes` tensor.
///
/// `staged_payload_bytes` and `estimated_manifest_bytes` are the new totals that the
/// bounded sums admitted.
///
/// Verified: one tensor more, both sums taken over, and the largest payload updated. Given
/// an append that is admissible (`admits`) and its exact new sums, this is `advanced`, and
/// every total is within its limit if the largest payload was.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(next =>
    requires
        stats.tensor_count < usize::MAX,
    ensures
        next.tensor_count == stats.tensor_count + 1,
        next.staged_payload_bytes == staged_payload_bytes,
        next.estimated_manifest_bytes == estimated_manifest_bytes,
        next.largest_payload_bytes >= stats.largest_payload_bytes,
        next.largest_payload_bytes >= payload_bytes,
        next.largest_payload_bytes == stats.largest_payload_bytes
            || next.largest_payload_bytes == payload_bytes,
        forall|limits: BurnpackSessionLimits, entry: nat|
            #[trigger] admits(totals(stats), limits, (payload_bytes as nat, entry))
                && stats.largest_payload_bytes <= limits.max_tensor_payload_bytes
                && staged_payload_bytes == stats.staged_payload_bytes + payload_bytes
                && estimated_manifest_bytes == stats.estimated_manifest_bytes + entry
                ==> totals(next) == advanced(totals(stats), (payload_bytes as nat, entry))
                    && within_limits(totals(next), limits),
))]
pub(crate) fn totals_after_append(
    stats: BurnpackStagingStats,
    payload_bytes: u64,
    staged_payload_bytes: u64,
    estimated_manifest_bytes: u64,
) -> BurnpackStagingStats {
    BurnpackStagingStats {
        tensor_count: stats.tensor_count + 1,
        staged_payload_bytes,
        largest_payload_bytes: if payload_bytes > stats.largest_payload_bytes {
            payload_bytes
        } else {
            stats.largest_payload_bytes
        },
        estimated_manifest_bytes,
    }
}

/// Returns the estimated manifest bytes of one tensor entry, or `None` past `u64::MAX`.
///
/// `lines` and `body_bytes` describe the entry's standalone pretty-printed metadata,
/// every line of which is indented further inside the manifest, and `key_bytes` is the
/// length of its escaped name in quotes. The entry's framing and the digest line that a
/// later provenance binding adds are always charged.
///
/// Verified: the exact sum `4 · lines + body + key + 104`, or `None` exactly when it
/// does not fit `u64`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(estimate =>
    ensures
        match estimate {
            Some(bytes) => bytes == 4 * lines + body_bytes + key_bytes + 104,
            None => 4 * lines + body_bytes + key_bytes + 104 > u64::MAX,
        }
))]
pub(crate) fn entry_estimate(lines: u64, body_bytes: u64, key_bytes: u64) -> Option<u64> {
    let indented = lines
        .checked_mul(MANIFEST_ENTRY_INDENT)?
        .checked_add(body_bytes)?;
    indented
        .checked_add(key_bytes)?
        .checked_add(MANIFEST_ENTRY_FRAMING + MANIFEST_DIGEST_LINE)
}

/// Step of a provenance estimate that exceeds `u64::MAX`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShardEstimateFault {
    /// The escaped shard path alone.
    Path,
    /// The running total with this shard's record.
    Total,
}

/// Adds one checkpoint shard's record to a running provenance estimate.
///
/// The record is charged 512 fixed bytes and six bytes for every byte of its path, the
/// worst case of JSON escaping.
///
/// Verified: `Ok` exactly when both the escaped path and the new total fit `u64`, with
/// the exact total; the fault names the first of the two that does not.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(total =>
    ensures
        match total {
            Ok(total) => total == estimate + 512 + 6 * path_bytes,
            Err(ShardEstimateFault::Path) => 6 * path_bytes > u64::MAX,
            Err(ShardEstimateFault::Total) => 6 * path_bytes <= u64::MAX
                && estimate + 512 + 6 * path_bytes > u64::MAX,
        }
))]
pub(crate) fn shard_estimate(estimate: u64, path_bytes: u64) -> Result<u64, ShardEstimateFault> {
    let Some(escaped_path) = path_bytes.checked_mul(JSON_STRING_ESCAPE_FACTOR) else {
        return Err(ShardEstimateFault::Path);
    };
    let Some(record) = estimate.checked_add(MANIFEST_PROVENANCE_SHARD_OVERHEAD) else {
        return Err(ShardEstimateFault::Total);
    };
    match record.checked_add(escaped_path) {
        Some(total) => Ok(total),
        None => Err(ShardEstimateFault::Total),
    }
}

/// Returns the manifest estimate of a session whose provenance has been bound.
///
/// `bound_estimate` is the previous estimate plus the provenance's, and `manifest_bytes`
/// the size of the manifest that was serialized to validate the binding.
///
/// Verified: the largest of the three values, so the estimate never shrinks, covers the
/// serialized manifest, and stays within any limit that all three respect.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        result >= estimate && result >= bound_estimate && result >= manifest_bytes,
        result == estimate || result == bound_estimate || result == manifest_bytes,
))]
pub(crate) fn estimate_after_binding(
    estimate: u64,
    bound_estimate: u64,
    manifest_bytes: u64,
) -> u64 {
    let planned = if bound_estimate > estimate {
        bound_estimate
    } else {
        estimate
    };
    if manifest_bytes > planned {
        manifest_bytes
    } else {
        planned
    }
}

/// Specification: the running totals as mathematical integers.
#[cfg(verus_keep_ghost)]
#[verus_verify]
pub struct Totals {
    /// Staged tensors.
    pub count: nat,
    /// Staged payload bytes.
    pub staged: nat,
    /// Largest staged payload.
    pub largest: nat,
    /// Estimated manifest bytes.
    pub manifest: nat,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the totals that a session's counters stand for.
pub open spec fn totals(stats: BurnpackStagingStats) -> Totals {
    Totals {
        count: stats.tensor_count as nat,
        staged: stats.staged_payload_bytes as nat,
        largest: stats.largest_payload_bytes as nat,
        manifest: stats.estimated_manifest_bytes as nat,
    }
}

/// Specification: the count and both sums are within their limits.
pub open spec fn sums_within_limits(totals: Totals, limits: BurnpackSessionLimits) -> bool {
    &&& totals.count <= limits.max_tensors
    &&& totals.staged <= limits.max_staged_bytes
    &&& totals.manifest <= limits.max_manifest_bytes
}

/// Specification: every total is within its limit.
pub open spec fn within_limits(totals: Totals, limits: BurnpackSessionLimits) -> bool {
    &&& sums_within_limits(totals, limits)
    &&& totals.largest <= limits.max_tensor_payload_bytes
}

/// Specification: one more tensor of the given `(payload, manifest entry)` bytes fits.
///
/// These are the four checks that `admit_tensor` and the manifest's `bounded_add` decide.
pub open spec fn admits(
    totals: Totals,
    limits: BurnpackSessionLimits,
    tensor: (nat, nat),
) -> bool {
    &&& totals.count + 1 <= limits.max_tensors
    &&& tensor.0 <= limits.max_tensor_payload_bytes
    &&& totals.staged + tensor.0 <= limits.max_staged_bytes
    &&& totals.manifest + tensor.1 <= limits.max_manifest_bytes
}

/// Specification: the totals after one more tensor.
pub open spec fn advanced(totals: Totals, tensor: (nat, nat)) -> Totals {
    Totals {
        count: totals.count + 1,
        staged: totals.staged + tensor.0,
        largest: if tensor.0 > totals.largest { tensor.0 } else { totals.largest },
        manifest: totals.manifest + tensor.1,
    }
}

/// Specification: the tensors of an inventory are admitted one after the other.
pub open spec fn admits_inventory(
    totals: Totals,
    limits: BurnpackSessionLimits,
    inventory: Seq<(nat, nat)>,
) -> bool
    decreases inventory.len(),
{
    inventory.len() == 0 || {
        &&& admits(totals, limits, inventory.first())
        &&& admits_inventory(advanced(totals, inventory.first()), limits, inventory.drop_first())
    }
}

/// Specification: adds one tensor's payload bytes to a sum.
pub open spec fn plus_payload() -> spec_fn((nat, nat), nat) -> nat {
    |tensor: (nat, nat), sum: nat| tensor.0 + sum
}

/// Specification: adds one tensor's manifest entry bytes to a sum.
pub open spec fn plus_entry() -> spec_fn((nat, nat), nat) -> nat {
    |tensor: (nat, nat), sum: nat| tensor.1 + sum
}

/// Specification: the number of tensors, every payload, and both sums fit the limits.
pub open spec fn inventory_fits(
    totals: Totals,
    limits: BurnpackSessionLimits,
    inventory: Seq<(nat, nat)>,
) -> bool {
    &&& totals.count + inventory.len() <= limits.max_tensors
    &&& forall|i: int| 0 <= i < inventory.len()
        ==> (#[trigger] inventory[i]).0 <= limits.max_tensor_payload_bytes
    &&& totals.staged + inventory.fold_right(plus_payload(), 0) <= limits.max_staged_bytes
    &&& totals.manifest + inventory.fold_right(plus_entry(), 0) <= limits.max_manifest_bytes
}

/// A nonempty inventory's sum is its first tensor's part plus the sum of the rest.
proof fn lemma_sum_unfolds(
    inventory: Seq<(nat, nat)>,
    plus: spec_fn((nat, nat), nat) -> nat,
)
    requires
        inventory.len() > 0,
    ensures
        inventory.fold_right(plus, 0)
            == plus(inventory.first(), inventory.drop_first().fold_right(plus, 0)),
{
    inventory.lemma_fold_right_alt(plus, 0);
    inventory.drop_first().lemma_fold_right_alt(plus, 0);
}

/// The step-by-step check accepts an inventory exactly when its number and sums fit.
///
/// Without a tensor there is no step, so an empty inventory is accepted also by a session
/// whose first manifest estimate exceeds its limit.
pub(crate) proof fn lemma_inventory_fits_by_sums(
    totals: Totals,
    limits: BurnpackSessionLimits,
    inventory: Seq<(nat, nat)>,
)
    requires
        inventory.len() > 0 || sums_within_limits(totals, limits),
    ensures
        admits_inventory(totals, limits, inventory) <==> inventory_fits(totals, limits, inventory),
    decreases inventory.len(),
{
    if inventory.len() > 0 {
        let first = inventory.first();
        let rest = inventory.drop_first();
        let next = advanced(totals, first);
        lemma_sum_unfolds(inventory, plus_payload());
        lemma_sum_unfolds(inventory, plus_entry());
        assert(inventory[0] == first);
        assert forall|i: int| 0 <= i < rest.len() implies rest[i] == inventory[i + 1] by {}
        if admits(totals, limits, first) {
            lemma_inventory_fits_by_sums(next, limits, rest);
            if inventory_fits(next, limits, rest) {
                assert forall|i: int| 0 <= i < inventory.len()
                    implies (#[trigger] inventory[i]).0 <= limits.max_tensor_payload_bytes by {
                    if i > 0 {
                        assert(rest[i - 1] == inventory[i]);
                    }
                }
            }
            if inventory_fits(totals, limits, inventory) {
                assert forall|i: int| 0 <= i < rest.len()
                    implies (#[trigger] rest[i]).0 <= limits.max_tensor_payload_bytes by {
                    assert(rest[i] == inventory[i + 1]);
                }
            }
        }
    }
}

/// Whether an inventory is admitted does not depend on the order of its tensors.
///
/// This holds for all totals and limits.
pub(crate) proof fn lemma_inventory_order_is_irrelevant(
    totals: Totals,
    limits: BurnpackSessionLimits,
    planned: Seq<(nat, nat)>,
    executed: Seq<(nat, nat)>,
)
    requires
        planned.to_multiset() == executed.to_multiset(),
    ensures
        admits_inventory(totals, limits, planned) == admits_inventory(totals, limits, executed),
{
    planned.to_multiset_ensures();
    executed.to_multiset_ensures();
    assert(planned.len() == executed.len());
    if planned.len() == 0 {
        return;
    }
    lemma_inventory_fits_by_sums(totals, limits, planned);
    lemma_inventory_fits_by_sums(totals, limits, executed);
    vstd::seq_lib::lemma_fold_right_permutation(planned, executed, plus_payload(), 0nat);
    vstd::seq_lib::lemma_fold_right_permutation(planned, executed, plus_entry(), 0nat);
    assert forall|i: int| inventory_fits(totals, limits, planned) && 0 <= i < executed.len()
        implies (#[trigger] executed[i]).0 <= limits.max_tensor_payload_bytes by {
        assert(executed.contains(executed[i]));
        assert(planned.to_multiset().count(executed[i]) > 0);
        assert(planned.contains(executed[i]));
    }
    assert forall|i: int| inventory_fits(totals, limits, executed) && 0 <= i < planned.len()
        implies (#[trigger] planned[i]).0 <= limits.max_tensor_payload_bytes by {
        assert(planned.contains(planned[i]));
        assert(executed.to_multiset().count(planned[i]) > 0);
        assert(executed.contains(planned[i]));
    }
}

} // verus!

#[cfg(test)]
#[path = "totals_tests.rs"]
mod tests;
