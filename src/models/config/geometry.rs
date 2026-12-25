//! Verified verdicts on the geometry that an untrusted `config.json` declares.
//!
//! A decoder's configuration names a handful of extents (vocabulary, residual
//! width, depth, heads, positions) from which every later size is computed:
//! matrix shapes, per-layer tables, cache slots, and checkpoint extents. The
//! functions here decide, on plain integers, whether those extents are usable
//! and which fault is reported first; [`super`] translates each verdict into
//! the field-specific [`super::ConfigError`] of the family.
//!
//! * [`geometry_fault`] composes the extent checks of the dense decoders. Once
//!   it returns `None`, every extent is positive, the depth lies in
//!   `1..=maximum`, so does the expert count when there is one, and the query
//!   heads form equal groups over the key/value heads (`sound_geometry`).
//! * [`matrix_fault`] decides whether the embedding table (`V · H` elements)
//!   and the feed-forward projections (`H · I` elements) can be formed at all.
//!   Burn initializes parameters lazily, so an element count beyond `usize`
//!   would otherwise surface as a panic at the first use of the parameter. The
//!   attention projections have their own check
//!   ([`crate::attention::GroupedQueryAttentionConfig::validate`]).
//! * [`inventory_fault`] decides whether a checkpoint contract of a known
//!   length fits the artifact tensor limit; an unrepresentable length never
//!   does.
//!
//! # Verified properties
//!
//! Verus checks this file through `verus/config.rs`. Each verdict holds exactly
//! when its condition does, and the faults follow the documented order. Two
//! lemmas state what the verdicts mean together: `lemma_token_row_in_table`
//! (an accepted token ID reads one whole row inside a formable embedding
//! table) and `lemma_inventory_verdict_is_exact` (an inventory computed with
//! overflow checks is accepted exactly when its true total is within the
//! limit).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use super::plan::{CountFault, DivisibilityFault, count_fault, divisibility_fault};
#[cfg(verus_keep_ghost)]
use super::plan::{MoeInventory, spec_moe_inventory};

#[cfg(verus_keep_ghost)]
verus! {

/// Every extent is positive.
pub(crate) open spec fn all_positive(extents: Seq<usize>) -> bool {
    forall|index: int| 0 <= index < extents.len() ==> #[trigger] extents[index] > 0
}

/// `extents[index]` is zero and every earlier extent is positive.
pub(crate) open spec fn first_zero_at(extents: Seq<usize>, index: int) -> bool {
    &&& 0 <= index < extents.len()
    &&& extents[index] == 0
    &&& forall|earlier: int| 0 <= earlier < index ==> #[trigger] extents[earlier] > 0
}

/// The verdict of a count that must lie in `1..=maximum`.
pub(crate) open spec fn bound_verdict(value: usize, maximum: usize) -> Option<CountFault> {
    if value == 0 {
        Some(CountFault::Zero)
    } else if value > maximum {
        Some(CountFault::AboveMaximum)
    } else {
        None
    }
}

/// The verdict of query heads grouped over key/value heads.
pub(crate) open spec fn grouping_verdict(query_heads: usize, key_value_heads: usize) -> Option<DivisibilityFault> {
    if query_heads == 0 {
        Some(DivisibilityFault::ZeroNumerator)
    } else if key_value_heads == 0 {
        Some(DivisibilityFault::ZeroDenominator)
    } else if query_heads % key_value_heads != 0 {
        Some(DivisibilityFault::Indivisible)
    } else {
        None
    }
}

/// The verdict of an optional count: an absent count has no fault.
pub(crate) open spec fn optional_verdict(value: Option<usize>, maximum: usize) -> Option<CountFault> {
    match value {
        Some(count) => bound_verdict(count, maximum),
        None => None,
    }
}

/// What the code after validation may rely on.
///
/// Every extent is a usable axis, per-layer and per-expert tables have at
/// most the bounded number of entries, and each key/value head serves the same
/// positive number of query heads, with none left over.
pub(crate) open spec fn sound_geometry(
    extents: Seq<usize>,
    layers: usize,
    maximum_layers: usize,
    experts: Option<usize>,
    maximum_experts: usize,
    query_heads: usize,
    key_value_heads: usize,
) -> bool {
    &&& all_positive(extents)
    &&& 1 <= layers <= maximum_layers
    &&& experts is Some ==> 1 <= experts->Some_0 <= maximum_experts
    &&& query_heads >= 1
    &&& key_value_heads >= 1
    &&& query_heads / key_value_heads >= 1
    &&& (query_heads / key_value_heads) * key_value_heads == query_heads
}

/// Whether a checkpoint inventory, `None` beyond `usize`, is within the tensor limit.
pub(crate) open spec fn inventory_accepted(count: Option<usize>, maximum: usize) -> bool {
    count is Some && count->Some_0 <= maximum
}

/// An accepted token ID reads one whole row inside a formable embedding table.
///
/// With `matrix_fault` clear, `V · H` fits `usize`; an ID below `V` then has
/// its row at elements `[id · H, (id + 1) · H)`, whose end neither overflows
/// nor leaves the table.
pub(crate) proof fn lemma_token_row_in_table(token: int, vocab_size: int, hidden_size: int)
    requires
        0 <= token < vocab_size,
        0 <= hidden_size,
        vocab_size * hidden_size <= usize::MAX,
    ensures
        0 <= token * hidden_size,
        token * hidden_size + hidden_size <= vocab_size * hidden_size,
        token * hidden_size + hidden_size <= usize::MAX,
{
    assert(0 <= token * hidden_size) by (nonlinear_arith)
        requires 0 <= token, 0 <= hidden_size;
    assert(token * hidden_size + hidden_size <= vocab_size * hidden_size) by (nonlinear_arith)
        requires token + 1 <= vocab_size, 0 <= hidden_size;
}

/// The overflow-checked inventory is accepted exactly when its true total is within the limit.
///
/// `count` is what `moe_inventory` returns for `shape`: the exact total, or
/// `None` when that total exceeds `usize`. The limit is a `usize`, so an
/// unrepresentable total exceeds it too and no accepted checkpoint contract is
/// longer than the limit.
pub(crate) proof fn lemma_inventory_verdict_is_exact(shape: MoeInventory, count: Option<usize>, maximum: usize)
    requires
        match count {
            Some(total) => total == spec_moe_inventory(shape),
            None => spec_moe_inventory(shape) > usize::MAX,
        },
    ensures
        inventory_accepted(count, maximum) == (spec_moe_inventory(shape) <= maximum),
{
}

} // verus!

/// Returns the position of the first zero extent, or `None` when all are positive.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(first =>
    ensures
        match first {
            Some(index) => first_zero_at(extents@, index as int),
            None => all_positive(extents@),
        },
))]
pub(crate) fn first_zero(extents: &[usize]) -> Option<usize> {
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= extents.len(),
            forall|earlier: int| 0 <= earlier < index ==> #[trigger] extents@[earlier] > 0,
        decreases extents.len() - index,
    ))]
    while index < extents.len() {
        if extents[index] == 0 {
            return Some(index);
        }
        index += 1;
    }
    None
}

/// Checks an optional count against `1..=maximum`; an absent count has no fault.
///
/// Verified: `None` exactly when the count is absent or in `1..=maximum`;
/// otherwise the rejected count with its fault, a zero before an excess.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(rejected =>
    ensures
        match rejected {
            Some((count, fault)) => {
                &&& value == Some(count)
                &&& bound_verdict(count, maximum) == Some(fault)
            },
            None => optional_verdict(value, maximum) is None,
        },
))]
fn optional_count_fault(value: Option<usize>, maximum: usize) -> Option<(usize, CountFault)> {
    // An absent count, like an accepted one, has nothing to report.
    let count = value?;
    let fault = count_fault(count, maximum)?;
    Some((count, fault))
}

/// Why a decoder's declared extents cannot describe a network, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GeometryFault {
    /// An extent that must be positive is zero.
    Zero {
        /// Position of the first zero extent in the caller's list.
        index: usize,
    },
    /// The depth is not in `1..=maximum`.
    Layers(
        /// Whether the depth is zero or above its bound.
        CountFault,
    ),
    /// The routed-expert count is not in `1..=maximum`.
    Experts {
        /// The rejected count.
        count: usize,
        /// Whether the count is zero or above its bound.
        fault: CountFault,
    },
    /// The query heads do not split into equal groups over the key/value heads.
    Heads(
        /// Which head count is zero, or that a remainder is left.
        DivisibilityFault,
    ),
}

/// Checks a decoder's extents, its depth, its expert count, and its head grouping, in that order.
///
/// `extents` lists every size that must be positive, in the order in which the
/// family reports them. `experts` is `None` for a decoder without routed
/// experts.
///
/// Verified: `None` exactly when `sound_geometry` holds; otherwise the first
/// failed check: the first zero extent, then the depth outside
/// `1..=maximum_layers`, then the expert count outside `1..=maximum_experts`,
/// then the head grouping. A per-layer or per-expert table built after an
/// accepted geometry therefore never has more entries than its bound.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        (fault is None) == sound_geometry(
            extents@,
            layers,
            maximum_layers,
            experts,
            maximum_experts,
            query_heads,
            key_value_heads,
        ),
        match fault {
            None => true,
            Some(GeometryFault::Zero { index }) => first_zero_at(extents@, index as int),
            Some(GeometryFault::Layers(count)) => {
                &&& all_positive(extents@)
                &&& bound_verdict(layers, maximum_layers) == Some(count)
            },
            Some(GeometryFault::Experts { count, fault }) => {
                &&& all_positive(extents@)
                &&& bound_verdict(layers, maximum_layers) is None
                &&& experts == Some(count)
                &&& bound_verdict(count, maximum_experts) == Some(fault)
            },
            Some(GeometryFault::Heads(heads)) => {
                &&& all_positive(extents@)
                &&& bound_verdict(layers, maximum_layers) is None
                &&& optional_verdict(experts, maximum_experts) is None
                &&& grouping_verdict(query_heads, key_value_heads) == Some(heads)
            },
        },
))]
pub(crate) fn geometry_fault(
    extents: &[usize],
    layers: usize,
    maximum_layers: usize,
    experts: Option<usize>,
    maximum_experts: usize,
    query_heads: usize,
    key_value_heads: usize,
) -> Option<GeometryFault> {
    if let Some(index) = first_zero(extents) {
        return Some(GeometryFault::Zero { index });
    }
    if let Some(count) = count_fault(layers, maximum_layers) {
        return Some(GeometryFault::Layers(count));
    }
    if let Some((count, fault)) = optional_count_fault(experts, maximum_experts) {
        return Some(GeometryFault::Experts { count, fault });
    }
    // Equal groups and a zero remainder are the same condition.
    #[cfg(verus_keep_ghost)]
    proof! {
        if key_value_heads > 0 {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
                query_heads as int,
                key_value_heads as int,
            );
            assert((query_heads / key_value_heads) * key_value_heads
                == key_value_heads * (query_heads / key_value_heads)) by (nonlinear_arith);
        }
    }
    if let Some(heads) = divisibility_fault(query_heads, key_value_heads) {
        return Some(GeometryFault::Heads(heads));
    }
    None
}

/// Which parameter matrix of a decoder has more elements than `usize` counts.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MatrixFault {
    /// The embedding table, and an untied output head: `V · H` elements.
    Embedding,
    /// Each feed-forward projection: `H · I` elements.
    FeedForward,
}

/// Checks that the embedding table and the feed-forward projections can be formed.
///
/// Verified: `None` exactly when `V · H` and `H · I` both fit `usize`; an
/// overflowing embedding table is reported before an overflowing projection.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        fault == (if vocab_size * hidden_size > usize::MAX {
            Some(MatrixFault::Embedding)
        } else if hidden_size * intermediate_size > usize::MAX {
            Some(MatrixFault::FeedForward)
        } else {
            None
        }),
))]
pub(crate) fn matrix_fault(
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
) -> Option<MatrixFault> {
    if vocab_size.checked_mul(hidden_size).is_none() {
        Some(MatrixFault::Embedding)
    } else if hidden_size.checked_mul(intermediate_size).is_none() {
        Some(MatrixFault::FeedForward)
    } else {
        None
    }
}

/// Why a checkpoint contract is longer than the artifact tensor limit.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InventoryFault {
    /// The contract lists more tensors than the limit.
    AboveMaximum {
        /// The exact number of listed tensors.
        count: usize,
    },
    /// The number of listed tensors does not even fit `usize`.
    Overflow,
}

/// Checks the length of a complete checkpoint contract against the tensor limit.
///
/// `count` is the exact length, or `None` when it exceeds `usize`.
///
/// Verified: `None` exactly when the length is representable and at most
/// `maximum`; an excess carries the exact length.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        (fault is None) == inventory_accepted(count, maximum),
        match fault {
            None => true,
            Some(InventoryFault::AboveMaximum { count: listed }) => {
                &&& count == Some(listed)
                &&& listed > maximum
            },
            Some(InventoryFault::Overflow) => count is None,
        },
))]
pub(crate) fn inventory_fault(count: Option<usize>, maximum: usize) -> Option<InventoryFault> {
    match count {
        Some(count) => {
            if count <= maximum {
                None
            } else {
                Some(InventoryFault::AboveMaximum { count })
            }
        }
        None => Some(InventoryFault::Overflow),
    }
}

#[cfg(test)]
#[path = "geometry_tests.rs"]
mod tests;
