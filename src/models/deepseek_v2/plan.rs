//! Dependency-free DeepSeek-V2 and V3 schedule, routing, and latent-cache arithmetic, verified in place by Verus.
//!
//! # Sparse schedule
//!
//! Layer `i` of a DeepSeek-V2 or V3 checkpoint owns routed experts exactly when
//! `moe_layer_freq != 0`, `i >= first_k_dense_replace`, and
//! `i mod moe_layer_freq = 0` ([`sparse_layer`]). Configuration validation
//! checks the settings of the experts only if some layer qualifies
//! ([`any_sparse_layer`]); otherwise the stack is dense. The size of the
//! checkpoint contract depends on how many layers qualify
//! ([`sparse_layer_count`]).
//!
//! # Group-limited routing
//!
//! Group-limited selection keeps `topk_group` of the `n_group` expert groups
//! of `n_routed_experts / n_group` experts each, so at most
//! `(n_routed_experts / n_group) * topk_group` experts are eligible per token
//! ([`eligible_experts`]).
//!
//! # Latent cache geometry
//!
//! One MLA cache layer is a `[batch, capacity, kv_lora_rank +
//! qk_rope_head_dim]` latent plane; Burn's portable tensor indices are
//! signed 32-bit, and the whole cache must have a representable byte count.
//! [`latent_cache_bytes`] checks both and returns the total and per-token
//! bytes the decode state reports ([`LatentBytes`]).
//!
//! # Edited keys
//!
//! No latent describes a key or a value that an action edited, so a layer with
//! such a token holds the keys and values of all its tokens. For every row of
//! `L` tokens the decode state remembers a slot `f < L` with `f <= s` for every
//! edited slot `s`, or none if no slot is edited. [`first_edited_after`] moves
//! this bound past an appended pass and [`first_edited_within`] past the removal
//! of the last tokens. A layer without a bound in any row holds no edit.
//!
//! Every function is checked through `verus/deepseek_muse.rs`.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {

/// Layer `index` owns routed experts.
pub open spec fn sparse_spec(index: int, first_dense: int, frequency: int) -> bool {
    frequency != 0 && index >= first_dense && index % frequency == 0
}

/// Number of the first `layers` layers that own routed experts.
pub open spec fn sparse_count(layers: int, first_dense: int, frequency: int) -> int
    decreases layers,
{
    if layers <= 0 {
        0
    } else {
        sparse_count(layers - 1, first_dense, frequency)
            + if sparse_spec(layers - 1, first_dense, frequency) { 1int } else { 0int }
    }
}

/// `first` bounds the `edited` slots of a row with `length` tokens.
///
/// All of them hold a token and none lies before `first`, which is a token's slot too.
/// Without a bound there is no edited slot.
pub open spec fn bounds_edits(first: Option<usize>, edited: Set<int>, length: int) -> bool {
    match first {
        Some(first) => {
            &&& first < length
            &&& forall|slot: int| #[trigger] edited.contains(slot) ==> first <= slot < length
        },
        None => forall|slot: int| !#[trigger] edited.contains(slot),
    }
}

} // verus!

/// Returns whether layer `index` owns routed (and shared) experts.
///
/// Proved: exactly `frequency != 0 && index >= first_dense && index mod
/// frequency = 0`, the reference `moe_layer_freq` and
/// `first_k_dense_replace` rule.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(sparse =>
    ensures
        sparse == sparse_spec(index as int, first_dense as int, frequency as int),
))]
pub(crate) fn sparse_layer(index: usize, first_dense: usize, frequency: usize) -> bool {
    frequency != 0 && index >= first_dense && index.is_multiple_of(frequency)
}

/// Returns whether any of the first `layers` layers owns routed experts.
///
/// Evaluates layers in order and stops at the first sparse one. Proved:
/// exactly when some layer `i < layers` satisfies [`sparse_layer`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(any =>
    ensures
        any == (exists|i: int| 0 <= i < layers
            && #[trigger] sparse_spec(i, first_dense as int, frequency as int)),
))]
pub(crate) fn any_sparse_layer(layers: usize, first_dense: usize, frequency: usize) -> bool {
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= layers,
            forall|i: int| 0 <= i < index
                ==> !#[trigger] sparse_spec(i, first_dense as int, frequency as int),
        decreases layers - index,
    ))]
    while index < layers {
        if sparse_layer(index, first_dense, frequency) {
            return true;
        }
        index += 1;
    }
    false
}

/// Returns how many of the first `layers` layers own routed experts.
///
/// Proved: exactly the number of layers `i < layers` that satisfy
/// [`sparse_layer`], hence at most `layers`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
    ensures
        count == sparse_count(layers as int, first_dense as int, frequency as int),
        count <= layers,
))]
pub(crate) fn sparse_layer_count(layers: usize, first_dense: usize, frequency: usize) -> usize {
    let mut count: usize = 0;
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= layers,
            count <= index,
            count == sparse_count(index as int, first_dense as int, frequency as int),
        decreases layers - index,
    ))]
    while index < layers {
        if sparse_layer(index, first_dense, frequency) {
            count += 1;
        }
        index += 1;
    }
    count
}

/// Returns the experts eligible under group-limited routing, `(experts / groups) * top_groups`.
///
/// Proved: exactly that product when it is representable, `None` otherwise.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(eligible =>
    requires
        groups > 0,
    ensures
        match eligible {
            Some(eligible) => eligible == (experts / groups) * top_groups,
            None => (experts / groups) * top_groups > usize::MAX,
        },
))]
pub(crate) fn eligible_experts(experts: usize, groups: usize, top_groups: usize) -> Option<usize> {
    (experts / groups).checked_mul(top_groups)
}

/// Why a latent cache cannot be allocated.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LatentFault {
    /// `batch * capacity` overflows `usize`, or one layer's `batch * capacity * width` elements exceed `i32::MAX`.
    LayerTooLarge,
    /// `elements * layers` or `elements * layers * scalar_bytes` overflows `usize`.
    BytesOverflow,
}

/// Byte accounting of an accepted latent cache, fixed for the state's lifetime.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LatentBytes {
    /// Bytes allocated by every layer's `[batch, capacity, width]` plane.
    pub(crate) total: usize,
    /// Bytes one more token occupies across all layers, `width * layers * scalar_bytes`.
    pub(crate) per_token: usize,
}

/// Returns the byte accounting of `layers` latent planes `[batch, capacity, width]` of `scalar_bytes`-byte scalars.
///
/// The checks run in order: `batch * capacity` and then one layer's element
/// count `elements = batch * capacity * width` must be representable, with
/// `elements <= i32::MAX` (Burn's portable index range), else
/// [`LatentFault::LayerTooLarge`]; then `elements * layers` and
/// `elements * layers * scalar_bytes` must be representable, else
/// [`LatentFault::BytesOverflow`]. Proved: the cache is accepted exactly when
/// every one of those intermediate products is representable and
/// `elements <= i32::MAX`, each error names the first failing check, and an
/// accepted cache reports the exact `total = elements * layers *
/// scalar_bytes` and the per-token bytes `width * layers * scalar_bytes`
/// saturated at `usize::MAX`. Every cache with at least one row and slot (all
/// a decode state can hold) has the exact, unsaturated per-token count, and
/// `total = batch * capacity * per_token`, so the stored values are the
/// state's byte accessors.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(bytes =>
    ensures
        match bytes {
            Ok(bytes) => {
                &&& batch * capacity * width <= i32::MAX
                &&& bytes.total == batch * capacity * width * layers * scalar_bytes
                &&& bytes.per_token == vstd::math::min(
                    width * layers * scalar_bytes, usize::MAX as int)
                &&& (batch >= 1 && capacity >= 1 ==> {
                    &&& bytes.per_token == width * layers * scalar_bytes
                    &&& bytes.total == batch * capacity * bytes.per_token
                })
            },
            Err(LatentFault::LayerTooLarge) =>
                batch * capacity > usize::MAX || batch * capacity * width > i32::MAX,
            Err(LatentFault::BytesOverflow) => {
                &&& batch * capacity * width <= i32::MAX
                &&& (batch * capacity * width * layers > usize::MAX
                    || batch * capacity * width * layers * scalar_bytes > usize::MAX)
            },
        },
))]
pub(crate) fn latent_cache_bytes(
    batch: usize,
    capacity: usize,
    width: usize,
    layers: usize,
    scalar_bytes: usize,
) -> Result<LatentBytes, LatentFault> {
    let per_layer = match batch.checked_mul(capacity) {
        Some(rows) => match rows.checked_mul(width) {
            Some(elements) if elements <= i32::MAX as usize => elements,
            _ => return Err(LatentFault::LayerTooLarge),
        },
        None => return Err(LatentFault::LayerTooLarge),
    };
    let total = match per_layer.checked_mul(layers) {
        Some(elements) => match elements.checked_mul(scalar_bytes) {
            Some(total) => total,
            None => return Err(LatentFault::BytesOverflow),
        },
        None => return Err(LatentFault::BytesOverflow),
    };
    // Saturating `width * layers * scalar_bytes`: only a cache without rows
    // or slots, which no decode state holds, can saturate (see below).
    let per_token = match width.checked_mul(layers) {
        Some(scalars) => match scalars.checked_mul(scalar_bytes) {
            Some(bytes) => bytes,
            None => usize::MAX,
        },
        None => {
            if scalar_bytes == 0 {
                0
            } else {
                usize::MAX
            }
        }
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(batch * capacity * width * layers * scalar_bytes
            == batch * capacity * (width * layers * scalar_bytes)) by (nonlinear_arith);
        if scalar_bytes >= 1 {
            assert(width * layers <= width * layers * scalar_bytes) by (nonlinear_arith)
                requires
                    scalar_bytes >= 1,
                    width * layers >= 0;
        }
        if batch >= 1 && capacity >= 1 {
            assert(width * layers * scalar_bytes
                <= batch * capacity * (width * layers * scalar_bytes)) by (nonlinear_arith)
                requires
                    batch >= 1,
                    capacity >= 1,
                    width * layers * scalar_bytes >= 0;
        }
    }
    Ok(LatentBytes { total, per_token })
}

/// Bounds the edited slots of a row after a pass that may have edited its own tokens.
///
/// `first` is the bound before the pass, which appended `count` tokens from slot `start`
/// on, the number of tokens that the row had. Proved: the result bounds the slots that
/// were edited before together with any of the new ones ([module documentation](self)).
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(after =>
    ensures
        forall|edited: Set<int>, new: Set<int>|
            bounds_edits(first, edited, start as int)
                && (forall|slot: int| #[trigger] new.contains(slot)
                    ==> start <= slot < start + count)
                ==> #[trigger] bounds_edits(after, edited.union(new), start + count),
))]
pub(crate) fn first_edited_after(
    first: Option<usize>,
    start: usize,
    count: usize,
) -> Option<usize> {
    match first {
        None if count > 0 => Some(start),
        bound => bound,
    }
}

/// Bounds the edited slots among the `length` tokens that are left in a row.
///
/// Proved: if `first` bounds the edited slots of a longer row, the result bounds those
/// below `length`. So a missing bound says that none of the tokens that are left is edited.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(within =>
    ensures
        forall|edited: Set<int>, before: int|
            #[trigger] bounds_edits(first, edited, before) && length <= before
                ==> bounds_edits(within, edited.filter(|slot: int| slot < length), length as int),
))]
pub(crate) fn first_edited_within(first: Option<usize>, length: usize) -> Option<usize> {
    match first {
        Some(first) if first < length => Some(first),
        _ => None,
    }
}

#[cfg(test)]
#[path = "plan_tests.rs"]
/// Schedule, routing, and latent-cache arithmetic against reference definitions.
mod tests;
