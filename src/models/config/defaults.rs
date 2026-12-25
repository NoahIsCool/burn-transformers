//! Verified resolution of the extents that a `config.json` states or leaves out.
//!
//! A serialized extent has three forms, and each means something else:
//!
//! | `config.json` | in [`StatedExtents`] | value |
//! | --- | --- | --- |
//! | `"head_dim": 64` | `Some(Some(64))` | the stated number |
//! | key absent | `None` | the reference constructor's default, or the derived value when it has none |
//! | `"head_dim": null` | `Some(None)` | the derived value |
//!
//! Only for the key/value head count and the head width does `null` have a
//! meaning of its own. A family refuses it for the other extents, or reads it
//! like an absent key, before it calls [`resolve_extents`]. The derived values
//! are the ones the reference constructors compute: as many key/value heads as
//! query heads, and `hidden_size / num_attention_heads` channels per head. Both
//! are derived from the *resolved* extents, so a document that states its width
//! but not its heads derives consistently.
//!
//! # Verified properties
//!
//! Verus checks this file through `verus/llama.rs`, whose harness also proves
//! the shared [`derived_head_dim`]. Every extent equals its rule
//! (`stated_or`, `nullable_or`): a default applies exactly when the key is
//! absent, never over a stated number, however small.
//! `lemma_derived_heads_fit` adds what the derived values mean for the code
//! after validation: ungrouped heads always divide, and the derived heads
//! together never span more channels than the residual stream, so their
//! product cannot overflow.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::models::shared::decoder_plan::derived_head_dim;

/// The extents that a document states; the module table explains the forms.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct StatedExtents {
    /// `vocab_size`.
    pub(crate) vocab_size: Option<usize>,
    /// `hidden_size`.
    pub(crate) hidden_size: Option<usize>,
    /// `intermediate_size`.
    pub(crate) intermediate_size: Option<usize>,
    /// `num_hidden_layers`.
    pub(crate) layers: Option<usize>,
    /// `num_attention_heads`.
    pub(crate) query_heads: Option<usize>,
    /// `num_key_value_heads`; `Some(None)` is an explicit `null`.
    pub(crate) key_value_heads: Option<Option<usize>>,
    /// `head_dim`; `Some(None)` is an explicit `null`.
    pub(crate) head_dim: Option<Option<usize>>,
    /// `max_position_embeddings`.
    pub(crate) max_positions: Option<usize>,
}

/// The extents of one reference constructor, for keys that a document leaves out.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExtentDefaults {
    /// Default vocabulary size.
    pub(crate) vocab_size: usize,
    /// Default residual width.
    pub(crate) hidden_size: usize,
    /// Default feed-forward width.
    pub(crate) intermediate_size: usize,
    /// Default decoder depth.
    pub(crate) layers: usize,
    /// Default query-head count.
    pub(crate) query_heads: usize,
    /// Default key/value-head count; `None` means as many as query heads.
    pub(crate) key_value_heads: Option<usize>,
    /// Default head width; `None` means `hidden_size / num_attention_heads`.
    pub(crate) head_dim: Option<usize>,
    /// Default trained context.
    pub(crate) max_positions: usize,
}

/// The extents of a model, with every absent key and `null` resolved.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModelExtents {
    /// Vocabulary size `V`.
    pub(crate) vocab_size: usize,
    /// Residual width `H`.
    pub(crate) hidden_size: usize,
    /// Feed-forward width.
    pub(crate) intermediate_size: usize,
    /// Decoder depth `L`.
    pub(crate) layers: usize,
    /// Query heads `q`.
    pub(crate) query_heads: usize,
    /// Key/value heads.
    pub(crate) key_value_heads: usize,
    /// Channels per head `d`.
    pub(crate) head_dim: usize,
    /// Trained context.
    pub(crate) max_positions: usize,
}

#[cfg(verus_keep_ghost)]
verus! {

/// A field that always has a default: the stated value, or the default of an absent key.
pub(crate) open spec fn stated_or(stated: Option<usize>, default: usize) -> usize {
    match stated {
        Some(value) => value,
        None => default,
    }
}

/// A field that may be `null`.
///
/// A stated number always wins, an explicit `null` always derives, and an
/// absent key takes the default when the constructor has one.
pub(crate) open spec fn nullable_or(
    stated: Option<Option<usize>>,
    default: Option<usize>,
    derived: int,
) -> int {
    match stated {
        Some(Some(value)) => value as int,
        Some(None) => derived,
        None => match default {
            Some(value) => value as int,
            None => derived,
        },
    }
}

/// The derived channels per head, zero without heads (which validation rejects).
pub(crate) open spec fn derived_width(hidden_size: int, query_heads: int) -> int {
    if query_heads == 0 {
        0
    } else {
        hidden_size / query_heads
    }
}

/// Derived heads always form equal groups and fit the residual stream.
///
/// With as many key/value heads as query heads, each group has one member and
/// none is left over. With `d = ⌊H / q⌋`, the heads span `q · d <= H`
/// channels, fewer than `q` channels are left over, and `d` is zero exactly
/// when there are more heads than channels, which validation reports at
/// `head_dim`.
pub(crate) proof fn lemma_derived_heads_fit(hidden_size: int, query_heads: int)
    requires
        hidden_size >= 0,
        query_heads >= 1,
    ensures
        query_heads % query_heads == 0,
        query_heads / query_heads == 1,
        query_heads * derived_width(hidden_size, query_heads) <= hidden_size,
        hidden_size - query_heads * derived_width(hidden_size, query_heads) < query_heads,
        (derived_width(hidden_size, query_heads) == 0) == (hidden_size < query_heads),
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(hidden_size, query_heads);
    vstd::arithmetic::div_mod::lemma_mod_self_0(query_heads);
    vstd::arithmetic::div_mod::lemma_div_by_self(query_heads);
    let width = hidden_size / query_heads;
    assert(width >= 0) by (nonlinear_arith)
        requires
            width == hidden_size / query_heads,
            hidden_size >= 0,
            query_heads >= 1,
    ;
    assert(width >= 1 ==> query_heads * width >= query_heads) by (nonlinear_arith)
        requires
            query_heads >= 1,
    ;
    assert(width == 0 ==> query_heads * width == 0) by (nonlinear_arith);
}

} // verus!

/// Resolves every extent of a document against its reference constructor's defaults.
///
/// Verified: each field follows its rule in the module table, and the derived
/// key/value heads and head width use the resolved query heads and residual
/// width.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(extents =>
    ensures
        extents.vocab_size == stated_or(stated.vocab_size, defaults.vocab_size),
        extents.hidden_size == stated_or(stated.hidden_size, defaults.hidden_size),
        extents.intermediate_size
            == stated_or(stated.intermediate_size, defaults.intermediate_size),
        extents.layers == stated_or(stated.layers, defaults.layers),
        extents.query_heads == stated_or(stated.query_heads, defaults.query_heads),
        extents.key_value_heads == nullable_or(
            stated.key_value_heads,
            defaults.key_value_heads,
            extents.query_heads as int,
        ),
        extents.head_dim == nullable_or(
            stated.head_dim,
            defaults.head_dim,
            derived_width(extents.hidden_size as int, extents.query_heads as int),
        ),
        extents.max_positions == stated_or(stated.max_positions, defaults.max_positions),
))]
pub(crate) fn resolve_extents(stated: StatedExtents, defaults: ExtentDefaults) -> ModelExtents {
    let hidden_size = stated.hidden_size.unwrap_or(defaults.hidden_size);
    let query_heads = stated.query_heads.unwrap_or(defaults.query_heads);
    // An absent key takes the constructor's default; an explicit `null`, like
    // an absent key without a default, derives the value.
    let key_value_heads = stated.key_value_heads.unwrap_or(defaults.key_value_heads);
    let head_dim = stated.head_dim.unwrap_or(defaults.head_dim);
    ModelExtents {
        vocab_size: stated.vocab_size.unwrap_or(defaults.vocab_size),
        hidden_size,
        intermediate_size: stated
            .intermediate_size
            .unwrap_or(defaults.intermediate_size),
        layers: stated.layers.unwrap_or(defaults.layers),
        query_heads,
        key_value_heads: key_value_heads.unwrap_or(query_heads),
        head_dim: match head_dim {
            Some(width) => width,
            None => derived_head_dim(hidden_size, query_heads),
        },
        max_positions: stated.max_positions.unwrap_or(defaults.max_positions),
    }
}

#[cfg(test)]
#[path = "defaults_tests.rs"]
mod tests;
