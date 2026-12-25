//! Verified translation rules of the Llama family.
//!
//! [`super`] turns a serialized configuration into an executable topology. The
//! decisions of that translation that need no floating point, no strings, and
//! no tensor types are made here:
//!
//! * [`attention_bias`] and [`mlp_bias`]: which projections carry biases, and
//!   which serialized flags contradict what the variant's reference
//!   hard-codes;
//! * [`applied_window`]: the sliding window that the variant's reference
//!   applies, after its `use_sliding_window` gate;
//! * [`layer_schedule`]: whether each layer rotates its queries and keys and
//!   which window it attends through, from the explicit lists or from the
//!   variant's default rule, or the first reason why no such schedule exists.
//!
//! # The schedule rules
//!
//! With `L` layers, window rule `W` (`window_rule`), and layer index `l`:
//!
//! | | rotates (`rotates`) | slides (`slides`) |
//! | --- | --- | --- |
//! | explicit list | `no_rope_layers[l] == 1` | `layer_types[l]` is `sliding_attention` |
//! | Llama, OLMo 2 | always | never |
//! | Mistral | always | whenever `W` exists |
//! | Qwen2, Qwen3 | always | `W` exists and `l >= max_window_layers` (`L` when absent) |
//! | SmolLM3 | `(l + 1) mod no_rope_layer_interval != 0` | `use_sliding_window`, `W` exists, and `l` does not rotate |
//!
//! A schedule is accepted exactly when no [`ScheduleFault`] applies, and the
//! reported fault is the first one in the order of the enumeration.
//!
//! # Verified properties
//!
//! Verus checks this file through `verus/llama.rs`. An accepted schedule has
//! exactly one entry per layer, each entry follows the table above, and every
//! sliding layer has the same positive window. `lemma_schedule_fits_one_ring`
//! concludes that the decode cache can always store it: for every capacity,
//! [`plan_ring`](crate::models::llama::plan::plan_ring) finds one ring window
//! and reports neither a conflict nor a chunked layer.

#[cfg(not(verus_keep_ghost))]
use serde::{Deserialize, Serialize};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::models::llama::plan::{LayerReach, reach_window, ring_member, storable_prefix};
use crate::models::llama::plan::{
    first_set, interval_rotary_flags, listed_rotary_flags, nope_sliding_flags, suffix_sliding_flags,
};

/// The Hugging Face `model_type` values this family executes.
///
/// Each variant names the pinned Transformers 5.2.0 reference whose defaults
/// and translation rules apply. Variants never reach the numerical graph: the
/// model reads only the flags that
/// [`LlamaFamilyConfig::architecture`](crate::models::llama::LlamaFamilyConfig::architecture)
/// derives, so shared operations stay free of model-name branches.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(not(verus_keep_ghost), derive(Serialize, Deserialize))]
#[cfg_attr(not(verus_keep_ghost), serde(rename_all = "snake_case"))]
pub enum LlamaVariant {
    /// `llama`: Llama 2, Llama 3.x, SmolLM, and other Llama-layout decoders.
    Llama,
    /// `mistral`: Llama layout with an optional sliding window on every layer.
    Mistral,
    /// `qwen2`: Qwen2/Qwen2.5 with biased query, key, and value projections.
    Qwen2,
    /// `qwen3`: Qwen3 dense with per-head query/key RMSNorm.
    Qwen3,
    /// `smollm3`: SmolLM3 with periodic NoPE (no rotary) layers.
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "smollm3"))]
    SmolLm3,
    /// `olmo2`: OLMo 2 with post-sublayer and full-width query/key RMSNorm.
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "olmo2"))]
    Olmo2,
}

// Projection biases.

/// Which attention projections carry an additive bias.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AttentionBias {
    /// The query, key, value, and output projections alike.
    Uniform(
        /// Whether the four projections are biased.
        bool,
    ),
    /// The query, key, and value projections, but not the output projection.
    QueryKeyValue,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Whether the variant's reference reads `attention_bias` at all.
pub(crate) open spec fn reads_attention_bias(variant: LlamaVariant) -> bool {
    !(variant is Mistral || variant is Qwen2)
}

/// Whether the reference biases the query, key, and value projections.
///
/// Mistral never does and Qwen2 always does; the others follow the serialized
/// flag, whose absence means `false`.
pub(crate) open spec fn biases_queries(variant: LlamaVariant, serialized: Option<bool>) -> bool {
    match variant {
        LlamaVariant::Mistral => false,
        LlamaVariant::Qwen2 => true,
        _ => serialized == Some(true),
    }
}

/// Whether the query, key, and value projections of `bias` are biased.
pub(crate) open spec fn query_biased(bias: AttentionBias) -> bool {
    match bias {
        AttentionBias::Uniform(biased) => biased,
        AttentionBias::QueryKeyValue => true,
    }
}

/// Whether the output projection of `bias` is biased.
pub(crate) open spec fn output_biased(bias: AttentionBias) -> bool {
    match bias {
        AttentionBias::Uniform(biased) => biased,
        AttentionBias::QueryKeyValue => false,
    }
}

/// Whether the variant's reference reads `mlp_bias` at all.
pub(crate) open spec fn reads_mlp_bias(variant: LlamaVariant) -> bool {
    variant is Llama || variant is SmolLm3
}

} // verus!

/// Derives the attention biases, or `None` when the serialized flag contradicts the reference.
///
/// Verified: `None` exactly when the reference never reads the flag and the
/// serialized value differs from what it hard-codes. Otherwise the query, key,
/// and value projections follow the reference, and so does the output
/// projection, which only Qwen2 leaves bias-free beside biased queries.
/// An accepted flag is thus never overridden silently: a serialized value
/// equals the bias of the query projection.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(bias =>
    ensures
        (bias is None) == (!reads_attention_bias(variant) && serialized is Some
            && serialized->Some_0 != biases_queries(variant, serialized)),
        bias is Some ==> query_biased(bias->Some_0) == biases_queries(variant, serialized),
        bias is Some ==> output_biased(bias->Some_0)
            == (biases_queries(variant, serialized) && !(variant is Qwen2)),
        bias is Some && serialized is Some
            ==> query_biased(bias->Some_0) == serialized->Some_0,
))]
pub(crate) fn attention_bias(
    variant: LlamaVariant,
    serialized: Option<bool>,
) -> Option<AttentionBias> {
    match variant {
        LlamaVariant::Mistral => match serialized {
            Some(true) => None,
            _ => Some(AttentionBias::Uniform(false)),
        },
        LlamaVariant::Qwen2 => match serialized {
            Some(false) => None,
            _ => Some(AttentionBias::QueryKeyValue),
        },
        LlamaVariant::Llama | LlamaVariant::Qwen3 | LlamaVariant::SmolLm3 | LlamaVariant::Olmo2 => {
            Some(AttentionBias::Uniform(serialized.unwrap_or(false)))
        }
    }
}

/// Derives whether the MLP projections carry biases, or `None` for a flag the reference ignores.
///
/// Verified: `None` exactly when the serialized flag is `true` and the
/// variant's reference never reads it; otherwise the projections are biased
/// exactly when the serialized flag is `true`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(bias =>
    ensures
        (bias is None) == (serialized == Some(true) && !reads_mlp_bias(variant)),
        bias is Some ==> bias->Some_0 == (serialized == Some(true)),
))]
pub(crate) fn mlp_bias(variant: LlamaVariant, serialized: Option<bool>) -> Option<bool> {
    let biased = serialized.unwrap_or(false);
    match variant {
        LlamaVariant::Llama | LlamaVariant::SmolLm3 => Some(biased),
        LlamaVariant::Mistral | LlamaVariant::Qwen2 | LlamaVariant::Qwen3 | LlamaVariant::Olmo2 => {
            if biased {
                None
            } else {
                Some(false)
            }
        }
    }
}

// Layer schedule.

/// The serialized fields that shape a layer schedule.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScheduleFields<'a> {
    /// Decoder depth `L` (`num_hidden_layers`).
    pub(crate) layers: usize,
    /// `sliding_window`; `None` disables it.
    pub(crate) sliding_window: Option<usize>,
    /// `use_sliding_window`, the gate of the Qwen and SmolLM3 references.
    pub(crate) use_sliding_window: bool,
    /// `max_window_layers`, the first sliding layer of the Qwen default rule.
    pub(crate) max_window_layers: Option<usize>,
    /// `layer_types`: `Some(true)` slides, `Some(false)` is global, `None` is an unknown name.
    pub(crate) layer_types: Option<&'a [Option<bool>]>,
    /// `no_rope_layers`: `1` rotates, `0` is a NoPE layer.
    pub(crate) no_rope_layers: Option<&'a [usize]>,
    /// `no_rope_layer_interval`, the period of the SmolLM3 default rule.
    pub(crate) no_rope_layer_interval: Option<usize>,
}

/// Why no layer schedule follows from the serialized fields, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScheduleFault {
    /// `no_rope_layers` does not list one `0` or `1` per layer.
    MalformedRotaryList,
    /// `no_rope_layers` names a NoPE layer, but the reference rotates every layer.
    UnreadNopeLayer,
    /// SmolLM3 without `no_rope_layers` has no positive `no_rope_layer_interval`.
    MissingInterval,
    /// The Mistral reference ignores `layer_types`.
    UnreadLayerTypes,
    /// `layer_types` does not list one entry per layer.
    LayerTypesLength,
    /// `layer_types` names an unknown attention kind.
    UnknownLayerType {
        /// The first layer with an unknown name.
        layer: usize,
    },
    /// `layer_types` names a sliding layer, but the reference has none.
    UnreadSlidingLayer,
    /// The applied window holds no token.
    ZeroWindow,
    /// A layer slides, but no window applies.
    MissingWindow {
        /// The first sliding layer.
        layer: usize,
    },
}

/// Rotation and window of every layer, both indexed by layer.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verifier::allow(autoderive_clone_without_spec))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LayerRules {
    /// Whether the layer rotates its queries and keys.
    pub(crate) rotary: Vec<bool>,
    /// The sliding window that the layer attends through; `None` is global attention.
    pub(crate) windows: Vec<Option<usize>>,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The window that the variant's reference applies to its sliding layers.
pub(crate) open spec fn window_rule(
    variant: LlamaVariant,
    sliding_window: Option<usize>,
    use_sliding_window: bool,
) -> Option<usize> {
    match variant {
        LlamaVariant::Mistral | LlamaVariant::SmolLm3 => sliding_window,
        LlamaVariant::Qwen2 | LlamaVariant::Qwen3 => if use_sliding_window {
            sliding_window
        } else {
            None
        },
        LlamaVariant::Llama | LlamaVariant::Olmo2 => None,
    }
}

/// [`window_rule`] of a configuration's fields.
pub(crate) open spec fn field_window(variant: LlamaVariant, fields: ScheduleFields) -> Option<usize> {
    window_rule(variant, fields.sliding_window, fields.use_sliding_window)
}

/// Whether layer `layer` rotates its queries and keys (see the module table).
pub(crate) open spec fn rotates(variant: LlamaVariant, fields: ScheduleFields, layer: int) -> bool {
    match fields.no_rope_layers {
        Some(listed) => listed@[layer] == 1,
        None => match fields.no_rope_layer_interval {
            Some(interval) => variant is SmolLm3 ==> (layer + 1) % (interval as int) != 0,
            None => true,
        },
    }
}

/// The first layer that slides under the Qwen default rule.
pub(crate) open spec fn first_windowed_layer(fields: ScheduleFields) -> usize {
    match fields.max_window_layers {
        Some(first) => first,
        None => fields.layers,
    }
}

/// Whether layer `layer` attends through a sliding window (see the module table).
pub(crate) open spec fn slides(variant: LlamaVariant, fields: ScheduleFields, layer: int) -> bool {
    match fields.layer_types {
        Some(listed) => listed@[layer] == Some(true),
        None => match variant {
            LlamaVariant::Llama | LlamaVariant::Olmo2 => false,
            LlamaVariant::Mistral => field_window(variant, fields) is Some,
            LlamaVariant::Qwen2 | LlamaVariant::Qwen3 => {
                &&& field_window(variant, fields) is Some
                &&& layer >= first_windowed_layer(fields)
            },
            LlamaVariant::SmolLm3 => {
                &&& fields.use_sliding_window
                &&& field_window(variant, fields) is Some
                &&& !rotates(variant, fields, layer)
            },
        },
    }
}

/// `layer` is the first of `end` layers that slides.
pub(crate) open spec fn first_sliding(
    variant: LlamaVariant,
    fields: ScheduleFields,
    layer: int,
) -> bool {
    &&& 0 <= layer < fields.layers
    &&& slides(variant, fields, layer)
    &&& forall|earlier: int| 0 <= earlier < layer ==> !#[trigger] slides(variant, fields, earlier)
}

/// `layer` is the first entry of `listed` whose name is unknown.
pub(crate) open spec fn first_unknown(listed: Seq<Option<bool>>, layer: int) -> bool {
    &&& 0 <= layer < listed.len()
    &&& listed[layer] is None
    &&& forall|earlier: int| 0 <= earlier < layer ==> #[trigger] listed[earlier] is Some
}

/// Position of a fault in the check order.
pub(crate) open spec fn check_rank(fault: ScheduleFault) -> int {
    match fault {
        ScheduleFault::MalformedRotaryList => 0,
        ScheduleFault::UnreadNopeLayer => 1,
        ScheduleFault::MissingInterval => 2,
        ScheduleFault::UnreadLayerTypes => 3,
        ScheduleFault::LayerTypesLength => 4,
        ScheduleFault::UnknownLayerType { .. } => 5,
        ScheduleFault::UnreadSlidingLayer => 6,
        ScheduleFault::ZeroWindow => 7,
        ScheduleFault::MissingWindow { .. } => 8,
    }
}

/// Whether the fields violate the rule that `fault` names.
///
/// Every rule is stated on its own, without assuming that an earlier check
/// passed, except that it speaks only of list entries that exist.
pub(crate) open spec fn violates(
    variant: LlamaVariant,
    fields: ScheduleFields,
    fault: ScheduleFault,
) -> bool {
    match fault {
        ScheduleFault::MalformedRotaryList => fields.no_rope_layers is Some && {
            let listed = fields.no_rope_layers->Some_0@;
            ||| listed.len() != fields.layers
            ||| exists|l: int| 0 <= l < listed.len() && #[trigger] listed[l] > 1
        },
        ScheduleFault::UnreadNopeLayer => {
            &&& !(variant is SmolLm3)
            &&& fields.no_rope_layers is Some
            &&& exists|l: int| 0 <= l < fields.no_rope_layers->Some_0@.len()
                && #[trigger] fields.no_rope_layers->Some_0@[l] == 0
        },
        ScheduleFault::MissingInterval => {
            &&& variant is SmolLm3
            &&& fields.no_rope_layers is None
            &&& (fields.no_rope_layer_interval is None || fields.no_rope_layer_interval == Some(0usize))
        },
        ScheduleFault::UnreadLayerTypes => variant is Mistral && fields.layer_types is Some,
        ScheduleFault::LayerTypesLength => {
            &&& fields.layer_types is Some
            &&& fields.layer_types->Some_0@.len() != fields.layers
        },
        ScheduleFault::UnknownLayerType { layer } => {
            &&& fields.layer_types is Some
            &&& first_unknown(fields.layer_types->Some_0@, layer as int)
        },
        ScheduleFault::UnreadSlidingLayer => {
            &&& variant is Llama || variant is Olmo2
            &&& fields.layer_types is Some
            &&& exists|l: int| 0 <= l < fields.layer_types->Some_0@.len()
                && #[trigger] fields.layer_types->Some_0@[l] == Some(true)
        },
        ScheduleFault::ZeroWindow => field_window(variant, fields) == Some(0usize),
        ScheduleFault::MissingWindow { layer } => {
            &&& field_window(variant, fields) is None
            &&& first_sliding(variant, fields, layer as int)
        },
    }
}

/// No rule before position `rank` of the check order is violated.
pub(crate) open spec fn passes_before(
    variant: LlamaVariant,
    fields: ScheduleFields,
    rank: int,
) -> bool {
    forall|fault: ScheduleFault| check_rank(fault) < rank ==> !#[trigger] violates(
        variant,
        fields,
        fault,
    )
}

/// `fault` names a violated rule and every rule before it in the check order holds.
pub(crate) open spec fn first_fault(
    variant: LlamaVariant,
    fields: ScheduleFields,
    fault: ScheduleFault,
) -> bool {
    &&& violates(variant, fields, fault)
    &&& passes_before(variant, fields, check_rank(fault))
}

/// No rule is violated, so the fields describe a schedule.
pub(crate) open spec fn faultless(variant: LlamaVariant, fields: ScheduleFields) -> bool {
    forall|fault: ScheduleFault| !#[trigger] violates(variant, fields, fault)
}

/// `window` is what layer `layer` attends through.
///
/// A sliding layer has the one window that applies, which holds at least the
/// query's own token; every other layer has none.
pub(crate) open spec fn layer_window(
    variant: LlamaVariant,
    fields: ScheduleFields,
    layer: int,
    window: Option<usize>,
) -> bool {
    if slides(variant, fields, layer) {
        &&& window is Some
        &&& window == field_window(variant, fields)
        &&& window->Some_0 > 0
    } else {
        window is None
    }
}

/// `rules` has one entry per layer, and each follows the module table.
pub(crate) open spec fn follows_table(
    variant: LlamaVariant,
    fields: ScheduleFields,
    rules: LayerRules,
) -> bool {
    &&& rules.rotary@.len() == fields.layers
    &&& rules.windows@.len() == fields.layers
    &&& forall|l: int| 0 <= l < fields.layers ==>
        #[trigger] rules.rotary@[l] == rotates(variant, fields, l)
    &&& forall|l: int| 0 <= l < fields.layers ==>
        layer_window(variant, fields, l, #[trigger] rules.windows@[l])
}

/// The reach that the decode cache plans with for a layer of window `window`.
pub(crate) open spec fn reach_of(window: Option<usize>) -> LayerReach {
    match window {
        Some(width) => LayerReach::Sliding(width),
        None => LayerReach::Global,
    }
}

/// The decode cache can store every accepted schedule at every capacity.
///
/// All sliding layers share one window, so those that need a ring agree on it,
/// and no layer is chunked. `plan_ring` succeeds exactly when both hold, so it
/// never reports a fault for the reach of an accepted schedule.
pub(crate) proof fn lemma_schedule_fits_one_ring(
    variant: LlamaVariant,
    fields: ScheduleFields,
    rules: LayerRules,
    reach: Seq<LayerReach>,
    capacity: int,
)
    requires
        follows_table(variant, fields, rules),
        reach.len() == fields.layers,
        forall|l: int| 0 <= l < fields.layers ==>
            #[trigger] reach[l] == reach_of(rules.windows@[l]),
    ensures
        storable_prefix(reach, reach.len() as int, capacity),
{
    assert forall|l: int| 0 <= l < reach.len() implies
        #[trigger] reach[l] != LayerReach::Chunked by {
        assert(reach[l] == reach_of(rules.windows@[l]));
    }
    assert forall|i: int, j: int|
        0 <= i < reach.len() && 0 <= j < reach.len() && #[trigger] ring_member(reach[i], capacity)
            && #[trigger] ring_member(reach[j], capacity) implies reach_window(reach[i])
        == reach_window(reach[j]) by {
        assert(layer_window(variant, fields, i, rules.windows@[i]));
        assert(layer_window(variant, fields, j, rules.windows@[j]));
    }
}

} // verus!

/// Returns the window that the variant's reference applies to its sliding layers.
///
/// Mistral and SmolLM3 read `sliding_window` directly, the Qwen references
/// only when `use_sliding_window` is set, and Llama and OLMo 2 never.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(window =>
    ensures
        window == window_rule(variant, sliding_window, use_sliding_window),
))]
pub(crate) fn applied_window(
    variant: LlamaVariant,
    sliding_window: Option<usize>,
    use_sliding_window: bool,
) -> Option<usize> {
    match variant {
        LlamaVariant::Mistral | LlamaVariant::SmolLm3 => sliding_window,
        LlamaVariant::Qwen2 | LlamaVariant::Qwen3 => {
            if use_sliding_window {
                sliding_window
            } else {
                None
            }
        }
        LlamaVariant::Llama | LlamaVariant::Olmo2 => None,
    }
}

/// Returns `count` copies of one flag, the schedule of a rule that ignores the layer index.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(flags =>
    ensures
        flags.len() == count,
        forall|l: int| 0 <= l < count ==> #[trigger] flags@[l] == flag,
))]
fn uniform_flags(count: usize, flag: bool) -> Vec<bool> {
    let mut flags: Vec<bool> = Vec::with_capacity(count);
    let mut layer: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            layer <= count,
            flags.len() == layer,
            forall|l: int| 0 <= l < layer ==> #[trigger] flags@[l] == flag,
        decreases count - layer,
    ))]
    while layer < count {
        flags.push(flag);
        layer += 1;
    }
    flags
}

/// Returns whether some flag equals `flag`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(found =>
    ensures
        found == exists|l: int| 0 <= l < flags.len() && #[trigger] flags@[l] == flag,
))]
fn has_flag(flags: &[bool], flag: bool) -> bool {
    let mut layer: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            layer <= flags.len(),
            forall|l: int| 0 <= l < layer ==> #[trigger] flags@[l] != flag,
        decreases flags.len() - layer,
    ))]
    while layer < flags.len() {
        if flags[layer] == flag {
            return true;
        }
        layer += 1;
    }
    false
}

/// Returns the sliding flag of each listed layer type, or the first unknown entry's layer.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(flags =>
    ensures
        match flags {
            Ok(flags) => {
                &&& flags.len() == listed.len()
                &&& forall|l: int| 0 <= l < listed.len() ==> #[trigger] listed@[l] is Some
                &&& forall|l: int| 0 <= l < listed.len() ==>
                    #[trigger] flags@[l] == (listed@[l] == Some(true))
            },
            Err(layer) => first_unknown(listed@, layer as int),
        },
))]
fn listed_sliding_flags(listed: &[Option<bool>]) -> Result<Vec<bool>, usize> {
    let mut flags: Vec<bool> = Vec::with_capacity(listed.len());
    let mut layer: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            layer <= listed.len(),
            flags.len() == layer,
            forall|l: int| 0 <= l < layer ==> #[trigger] listed@[l] is Some,
            forall|l: int| 0 <= l < layer ==>
                #[trigger] flags@[l] == (listed@[l] == Some(true)),
        decreases listed.len() - layer,
    ))]
    while layer < listed.len() {
        match listed[layer] {
            Some(slides) => flags.push(slides),
            None => return Err(layer),
        }
        layer += 1;
    }
    Ok(flags)
}

/// Returns whether each layer rotates, or the first fault of the NoPE fields.
///
/// An explicit `no_rope_layers` list decides for SmolLM3; for the other
/// variants, whose references rotate every layer, it may only confirm that.
/// Without a list, SmolLM3 needs a positive `no_rope_layer_interval`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(flags =>
    ensures
        match flags {
            Ok(flags) => {
                &&& flags.len() == fields.layers
                &&& forall|l: int| 0 <= l < fields.layers ==>
                    #[trigger] flags@[l] == rotates(variant, fields, l)
                &&& passes_before(variant, fields, 3)
            },
            Err(fault) => first_fault(variant, fields, fault),
        },
))]
fn rotary_flags(
    variant: LlamaVariant,
    fields: ScheduleFields<'_>,
) -> Result<Vec<bool>, ScheduleFault> {
    if let Some(listed) = fields.no_rope_layers {
        if listed.len() != fields.layers {
            return Err(ScheduleFault::MalformedRotaryList);
        }
        let Some(flags) = listed_rotary_flags(listed) else {
            return Err(ScheduleFault::MalformedRotaryList);
        };
        // A clear flag is an entry of zero, a NoPE layer.
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|l: int| 0 <= l < listed.len() implies
                (#[trigger] listed@[l] == 0) == !flags@[l] by {
                assert(flags@[l] == (listed@[l] == 1));
            }
        }
        if !matches!(variant, LlamaVariant::SmolLm3) && has_flag(&flags, false) {
            return Err(ScheduleFault::UnreadNopeLayer);
        }
        return Ok(flags);
    }
    if !matches!(variant, LlamaVariant::SmolLm3) {
        return Ok(uniform_flags(fields.layers, true));
    }
    match fields.no_rope_layer_interval {
        None | Some(0) => Err(ScheduleFault::MissingInterval),
        Some(interval) => Ok(interval_rotary_flags(fields.layers, interval)),
    }
}

/// Returns whether each layer slides, or the first fault of `layer_types`.
///
/// `rotary` holds the rotation flags of [`rotary_flags`]; the SmolLM3 default
/// rule slides the layers that do not rotate.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(flags =>
    requires
        rotary.len() == fields.layers,
        forall|l: int| 0 <= l < fields.layers ==>
            #[trigger] rotary@[l] == rotates(variant, fields, l),
        passes_before(variant, fields, 3),
    ensures
        match flags {
            Ok(flags) => {
                &&& flags.len() == fields.layers
                &&& forall|l: int| 0 <= l < fields.layers ==>
                    #[trigger] flags@[l] == slides(variant, fields, l)
                &&& passes_before(variant, fields, 7)
            },
            Err(fault) => first_fault(variant, fields, fault),
        },
))]
fn sliding_flags(
    variant: LlamaVariant,
    fields: ScheduleFields<'_>,
    rotary: &[bool],
) -> Result<Vec<bool>, ScheduleFault> {
    if let Some(listed) = fields.layer_types {
        if matches!(variant, LlamaVariant::Mistral) {
            return Err(ScheduleFault::UnreadLayerTypes);
        }
        if listed.len() != fields.layers {
            return Err(ScheduleFault::LayerTypesLength);
        }
        let flags = match listed_sliding_flags(listed) {
            Ok(flags) => flags,
            Err(layer) => return Err(ScheduleFault::UnknownLayerType { layer }),
        };
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|l: int| 0 <= l < listed.len() implies
                (#[trigger] listed@[l] == Some(true)) == flags@[l] by {
            }
        }
        if matches!(variant, LlamaVariant::Llama | LlamaVariant::Olmo2) && has_flag(&flags, true) {
            return Err(ScheduleFault::UnreadSlidingLayer);
        }
        return Ok(flags);
    }
    let layers = fields.layers;
    let windowed =
        applied_window(variant, fields.sliding_window, fields.use_sliding_window).is_some();
    Ok(match variant {
        LlamaVariant::Mistral => uniform_flags(layers, windowed),
        LlamaVariant::Qwen2 | LlamaVariant::Qwen3 => {
            suffix_sliding_flags(layers, fields.max_window_layers.unwrap_or(layers), windowed)
        }
        LlamaVariant::SmolLm3 => nope_sliding_flags(rotary, fields.use_sliding_window && windowed),
        LlamaVariant::Llama | LlamaVariant::Olmo2 => uniform_flags(layers, false),
    })
}

/// Returns the window of each layer, or the fault of a window that cannot serve the sliding layers.
///
/// `sliding` holds the flags of [`sliding_flags`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(windows =>
    requires
        sliding.len() == fields.layers,
        forall|l: int| 0 <= l < fields.layers ==>
            #[trigger] sliding@[l] == slides(variant, fields, l),
        passes_before(variant, fields, 7),
    ensures
        match windows {
            Ok(windows) => {
                &&& windows.len() == fields.layers
                &&& forall|l: int| 0 <= l < fields.layers ==>
                    layer_window(variant, fields, l, #[trigger] windows@[l])
                &&& faultless(variant, fields)
            },
            Err(fault) => first_fault(variant, fields, fault),
        },
))]
fn layer_windows(
    variant: LlamaVariant,
    fields: ScheduleFields<'_>,
    sliding: &[bool],
) -> Result<Vec<Option<usize>>, ScheduleFault> {
    let window = applied_window(variant, fields.sliding_window, fields.use_sliding_window);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|l: int| 0 <= l < fields.layers implies
            #[trigger] slides(variant, fields, l) == sliding@[l] by {
        }
    }
    match window {
        Some(0) => return Err(ScheduleFault::ZeroWindow),
        Some(_) => {}
        // Without a window, the first sliding layer (if any) is the fault.
        None => {
            if let Some(layer) = first_set(sliding) {
                return Err(ScheduleFault::MissingWindow { layer });
            }
        }
    }
    let mut windows: Vec<Option<usize>> = Vec::with_capacity(sliding.len());
    let mut layer: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            layer <= sliding.len(),
            sliding.len() == fields.layers,
            windows.len() == layer,
            window == field_window(variant, fields),
            window != Some(0usize),
            window is None ==> forall|l: int| 0 <= l < sliding.len() ==> !#[trigger] sliding@[l],
            faultless(variant, fields),
            forall|l: int| 0 <= l < fields.layers ==>
                #[trigger] sliding@[l] == slides(variant, fields, l),
            forall|l: int| 0 <= l < layer ==>
                layer_window(variant, fields, l, #[trigger] windows@[l]),
        decreases sliding.len() - layer,
    ))]
    while layer < sliding.len() {
        windows.push(if sliding[layer] { window } else { None });
        layer += 1;
    }
    Ok(windows)
}

/// Derives the rotation and the window of every layer, or the first violated rule.
///
/// Verified: a schedule is returned exactly when no rule is violated
/// (`faultless`), and then has one entry per layer that follows the module
/// table (`follows_table`): the layer rotates exactly when `rotates` says so,
/// and has a window exactly when it slides, which is then the one positive
/// window that applies. Otherwise the fault names a violated rule, and every
/// rule before it in the order of [`ScheduleFault`] holds.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(rules =>
    ensures
        match rules {
            Ok(rules) => faultless(variant, fields) && follows_table(variant, fields, rules),
            Err(fault) => first_fault(variant, fields, fault),
        },
))]
pub(crate) fn layer_schedule(
    variant: LlamaVariant,
    fields: ScheduleFields<'_>,
) -> Result<LayerRules, ScheduleFault> {
    let rotary = rotary_flags(variant, fields)?;
    let sliding = sliding_flags(variant, fields, &rotary)?;
    let windows = layer_windows(variant, fields, &sliding)?;
    Ok(LayerRules { rotary, windows })
}

#[cfg(test)]
#[path = "rules_tests.rs"]
mod tests;
