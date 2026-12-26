//! Verified translation rules of the Gemma family.
//!
//! [`super`] turns a serialized Gemma 2 or Gemma 3 configuration into an
//! executable topology. These decisions of that translation need no floating
//! point, no strings, and no tensor types, and are made here:
//!
//! * [`required_null`]: the first field whose explicit `null` leaves the
//!   reference unable to build a model;
//! * [`unsupported_directive`]: the first directive that this graph cannot
//!   honor or that the variant's reference never reads;
//! * [`sliding_layers`]: whether each layer attends through the sliding window,
//!   from an explicit `layer_types` or from the variant's default period, or
//!   why the explicit list describes no schedule;
//! * [`rope_source`]: which of the stated RoPE mappings the sliding and the
//!   global layers read.
//!
//! # Verified properties
//!
//! Verus checks this file through `verus/gemma.rs`. Each function reports a
//! fault exactly when one applies, and then the first in its documented order.
//! An accepted schedule has one flag per layer: the listed kind, or
//! `(l + 1) mod p != 0` with the period `p` of the variant. Two consequences
//! hold after [`unsupported_directive`] finds nothing: at most one of
//! `rope_parameters` and `rope_scaling` is present, so the RoPE translation
//! never drops a second source, and the default period is positive, so
//! [`sliding_layers`] cannot meet its [`LayerTypesFault::ZeroPeriod`]
//! (`lemma_accepted_directives_have_a_period`). When [`rope_source`] accepts a
//! mapping that can differ from default RoPE, the global layers read it
//! (`lemma_stated_rope_is_read`). Of one mapping per layer type they read their
//! own entry, which stands for default RoPE when it is missing.

#[cfg(not(verus_keep_ghost))]
use serde::{Deserialize, Serialize};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::models::gemma::plan::{default_period, sliding_schedule};

/// The Hugging Face text `model_type` values this family executes.
///
/// Each variant names the pinned Transformers 5.2.0 reference whose defaults
/// and translation rules apply. Variants never reach the numerical graph: the
/// model reads only the flags that
/// [`GemmaConfig::architecture`](crate::models::gemma::GemmaConfig::architecture)
/// derives, so shared operations stay free of model-name branches.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(not(verus_keep_ghost), derive(Serialize, Deserialize))]
pub enum GemmaVariant {
    /// `gemma2`: Gemma 2 with attention and final logit soft-capping.
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "gemma2"))]
    Gemma2,
    /// `gemma3_text`: the Gemma 3 text decoder with Q/K norms and local/global RoPE.
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "gemma3_text"))]
    Gemma3Text,
}

// Required fields.

/// The fields that the reference cannot build a model without, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RequiredField {
    /// `num_key_value_heads`.
    KeyValueHeads,
    /// `head_dim`.
    HeadDim,
    /// `query_pre_attn_scalar`.
    QueryPreAttnScalar,
    /// `sliding_window`.
    SlidingWindow,
}

/// Which required fields a document sets to an explicit `null`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct RequiredNulls {
    /// `"num_key_value_heads": null`.
    pub(crate) key_value_heads: bool,
    /// `"head_dim": null`.
    pub(crate) head_dim: bool,
    /// `"query_pre_attn_scalar": null`.
    pub(crate) query_pre_attn_scalar: bool,
    /// `"sliding_window": null`.
    pub(crate) sliding_window: bool,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Whether the document sets `field` to `null`.
pub(crate) open spec fn is_null(nulls: RequiredNulls, field: RequiredField) -> bool {
    match field {
        RequiredField::KeyValueHeads => nulls.key_value_heads,
        RequiredField::HeadDim => nulls.head_dim,
        RequiredField::QueryPreAttnScalar => nulls.query_pre_attn_scalar,
        RequiredField::SlidingWindow => nulls.sliding_window,
    }
}

/// Position of a required field in the check order.
pub(crate) open spec fn field_rank(field: RequiredField) -> int {
    match field {
        RequiredField::KeyValueHeads => 0,
        RequiredField::HeadDim => 1,
        RequiredField::QueryPreAttnScalar => 2,
        RequiredField::SlidingWindow => 3,
    }
}

} // verus!

/// Returns the first required field that the document sets to `null`.
///
/// Verified: `None` exactly when no required field is `null`; otherwise the
/// first `null` in the order of [`RequiredField`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(first =>
    ensures
        match first {
            None => forall|field: RequiredField| !#[trigger] is_null(nulls, field),
            Some(first) => {
                &&& is_null(nulls, first)
                &&& forall|field: RequiredField| field_rank(field) < field_rank(first)
                    ==> !#[trigger] is_null(nulls, field)
            },
        },
))]
pub(crate) fn required_null(nulls: RequiredNulls) -> Option<RequiredField> {
    if nulls.key_value_heads {
        Some(RequiredField::KeyValueHeads)
    } else if nulls.head_dim {
        Some(RequiredField::HeadDim)
    } else if nulls.query_pre_attn_scalar {
        Some(RequiredField::QueryPreAttnScalar)
    } else if nulls.sliding_window {
        Some(RequiredField::SlidingWindow)
    } else {
        None
    }
}

// Unsupported directives.

/// The directives of a configuration that may be impossible to honor.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Directives {
    /// `attention_dropout` is not zero.
    pub(crate) dropout: bool,
    /// `quantization_config` names a format that the checkpoint loader cannot decode.
    pub(crate) quantization: bool,
    /// `use_bidirectional_attention` is set.
    pub(crate) bidirectional: bool,
    /// `rope_parameters` is present.
    pub(crate) rope_parameters: bool,
    /// The legacy `rope_scaling` is present.
    pub(crate) rope_scaling: bool,
    /// `rope_local_base_freq` is present.
    pub(crate) local_rope_base: bool,
    /// `attn_logit_softcapping` is present.
    pub(crate) attention_softcap: bool,
    /// `sliding_window_pattern`, the period of Gemma 3's global layers.
    pub(crate) period: Option<usize>,
}

/// A directive that cannot be honored, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnsupportedDirective {
    /// Attention dropout is not implemented.
    Dropout,
    /// The format of the weights is not implemented.
    Quantization,
    /// Bidirectional attention makes an embedding model, not a language model.
    Bidirectional,
    /// Both `rope_parameters` and `rope_scaling` are present.
    TwoRopeSources,
    /// Gemma 2 alternates its layers and never reads `sliding_window_pattern`.
    UnreadPeriod,
    /// Gemma 2 has one RoPE base and never reads `rope_local_base_freq`.
    UnreadLocalRopeBase,
    /// Gemma 3 stores `attn_logit_softcapping` but never applies it.
    UnreadAttentionSoftcap,
    /// Gemma 3 cannot make every zeroth layer global.
    ZeroPeriod,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Whether the directives contain what `fault` names.
pub(crate) open spec fn carries(
    variant: GemmaVariant,
    directives: Directives,
    fault: UnsupportedDirective,
) -> bool {
    match fault {
        UnsupportedDirective::Dropout => directives.dropout,
        UnsupportedDirective::Quantization => directives.quantization,
        UnsupportedDirective::Bidirectional => directives.bidirectional,
        UnsupportedDirective::TwoRopeSources => {
            directives.rope_parameters && directives.rope_scaling
        },
        UnsupportedDirective::UnreadPeriod => variant is Gemma2 && directives.period is Some,
        UnsupportedDirective::UnreadLocalRopeBase => {
            variant is Gemma2 && directives.local_rope_base
        },
        UnsupportedDirective::UnreadAttentionSoftcap => {
            variant is Gemma3Text && directives.attention_softcap
        },
        UnsupportedDirective::ZeroPeriod => {
            variant is Gemma3Text && directives.period == Some(0usize)
        },
    }
}

/// Position of a directive in the check order.
pub(crate) open spec fn directive_rank(fault: UnsupportedDirective) -> int {
    match fault {
        UnsupportedDirective::Dropout => 0,
        UnsupportedDirective::Quantization => 1,
        UnsupportedDirective::Bidirectional => 2,
        UnsupportedDirective::TwoRopeSources => 3,
        UnsupportedDirective::UnreadPeriod => 4,
        UnsupportedDirective::UnreadLocalRopeBase => 5,
        UnsupportedDirective::UnreadAttentionSoftcap => 6,
        UnsupportedDirective::ZeroPeriod => 7,
    }
}

} // verus!

/// Returns the first directive that this graph cannot honor or the reference never reads.
///
/// Verified: `None` exactly when no [`UnsupportedDirective`] applies, and then
/// at most one RoPE source is present; otherwise the first one in the order of
/// the enumeration.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(first =>
    ensures
        match first {
            None => {
                &&& forall|fault: UnsupportedDirective| !#[trigger] carries(variant, directives, fault)
                &&& !(directives.rope_parameters && directives.rope_scaling)
            },
            Some(first) => {
                &&& carries(variant, directives, first)
                &&& forall|fault: UnsupportedDirective|
                    directive_rank(fault) < directive_rank(first)
                        ==> !#[trigger] carries(variant, directives, fault)
            },
        },
))]
pub(crate) fn unsupported_directive(
    variant: GemmaVariant,
    directives: Directives,
) -> Option<UnsupportedDirective> {
    if directives.dropout {
        return Some(UnsupportedDirective::Dropout);
    }
    if directives.quantization {
        return Some(UnsupportedDirective::Quantization);
    }
    if directives.bidirectional {
        return Some(UnsupportedDirective::Bidirectional);
    }
    if directives.rope_parameters && directives.rope_scaling {
        return Some(UnsupportedDirective::TwoRopeSources);
    }
    match variant {
        GemmaVariant::Gemma2 => {
            if directives.period.is_some() {
                Some(UnsupportedDirective::UnreadPeriod)
            } else if directives.local_rope_base {
                Some(UnsupportedDirective::UnreadLocalRopeBase)
            } else {
                None
            }
        }
        GemmaVariant::Gemma3Text => {
            if directives.attention_softcap {
                Some(UnsupportedDirective::UnreadAttentionSoftcap)
            } else if let Some(0) = directives.period {
                Some(UnsupportedDirective::ZeroPeriod)
            } else {
                None
            }
        }
    }
}

// Layer schedule.

/// Why no layer schedule follows from the serialized fields, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LayerTypesFault {
    /// `layer_types` does not list one entry per layer.
    Length,
    /// `layer_types` names an unknown attention kind.
    UnknownLayerType {
        /// The first layer with an unknown name.
        layer: usize,
    },
    /// Without `layer_types`, the period of the global layers is zero.
    ///
    /// [`unsupported_directive`] reports this first.
    ZeroPeriod,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The period of the default schedule: 2 for Gemma 2, `sliding_window_pattern` or 6 for Gemma 3.
pub(crate) open spec fn global_period(variant: GemmaVariant, period: Option<usize>) -> usize {
    match variant {
        GemmaVariant::Gemma2 => 2,
        GemmaVariant::Gemma3Text => match period {
            Some(period) => period,
            None => 6,
        },
    }
}

/// Whether layer `layer` attends through the sliding window.
pub(crate) open spec fn slides(
    variant: GemmaVariant,
    layer_types: Option<&[Option<bool>]>,
    period: Option<usize>,
    layer: int,
) -> bool {
    match layer_types {
        Some(listed) => listed@[layer] == Some(true),
        None => (layer + 1) % (global_period(variant, period) as int) != 0,
    }
}

/// `layer` is the first entry of `listed` whose name is unknown.
pub(crate) open spec fn first_unknown(listed: Seq<Option<bool>>, layer: int) -> bool {
    &&& 0 <= layer < listed.len()
    &&& listed[layer] is None
    &&& forall|earlier: int| 0 <= earlier < layer ==> #[trigger] listed[earlier] is Some
}

/// The fields describe a schedule: a complete list of known kinds, or a positive period.
pub(crate) open spec fn describes_schedule(
    variant: GemmaVariant,
    layers: usize,
    layer_types: Option<&[Option<bool>]>,
    period: Option<usize>,
) -> bool {
    match layer_types {
        Some(listed) => {
            &&& listed@.len() == layers
            &&& forall|l: int| 0 <= l < listed@.len() ==> #[trigger] listed@[l] is Some
        },
        None => global_period(variant, period) > 0,
    }
}

/// Once no directive is unsupported, the default schedule has a positive period.
pub(crate) proof fn lemma_accepted_directives_have_a_period(
    variant: GemmaVariant,
    directives: Directives,
)
    requires
        forall|fault: UnsupportedDirective| !#[trigger] carries(variant, directives, fault),
    ensures
        global_period(variant, directives.period) > 0,
{
    assert(!carries(variant, directives, UnsupportedDirective::ZeroPeriod));
}

} // verus!

/// Returns whether each layer slides, or why the fields describe no schedule.
///
/// `layer_types` holds `Some(true)` for a sliding layer, `Some(false)` for a
/// global one, and `None` for an unknown name; `period` is
/// `sliding_window_pattern`, which only Gemma 3's default schedule reads.
///
/// Verified: a schedule is returned exactly when `describes_schedule` holds.
/// It has one flag per layer, which is the listed kind or the default rule
/// `(l + 1) mod p != 0`. A list of the wrong length is reported before the
/// first unknown name.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(flags =>
    ensures
        flags is Ok == describes_schedule(variant, layers, layer_types, period),
        match flags {
            Ok(flags) => {
                &&& flags.len() == layers
                &&& forall|l: int| 0 <= l < layers ==>
                    #[trigger] flags@[l] == slides(variant, layer_types, period, l)
            },
            Err(LayerTypesFault::Length) => {
                layer_types is Some && layer_types->Some_0@.len() != layers
            },
            Err(LayerTypesFault::UnknownLayerType { layer }) => {
                &&& layer_types is Some
                &&& layer_types->Some_0@.len() == layers
                &&& first_unknown(layer_types->Some_0@, layer as int)
            },
            Err(LayerTypesFault::ZeroPeriod) => {
                layer_types is None && global_period(variant, period) == 0
            },
        },
))]
pub(crate) fn sliding_layers(
    variant: GemmaVariant,
    layers: usize,
    layer_types: Option<&[Option<bool>]>,
    period: Option<usize>,
) -> Result<Vec<bool>, LayerTypesFault> {
    let Some(listed) = layer_types else {
        let period = default_period(matches!(variant, GemmaVariant::Gemma2), period);
        if period == 0 {
            return Err(LayerTypesFault::ZeroPeriod);
        }
        return Ok(sliding_schedule(layers, period));
    };
    if listed.len() != layers {
        return Err(LayerTypesFault::Length);
    }
    let mut flags: Vec<bool> = Vec::with_capacity(layers);
    let mut layer: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            layer <= listed.len(),
            listed.len() == layers,
            layer_types == Some(listed),
            flags.len() == layer,
            forall|l: int| 0 <= l < layer ==> #[trigger] listed@[l] is Some,
            forall|l: int| 0 <= l < layer ==>
                #[trigger] flags@[l] == (listed@[l] == Some(true)),
        decreases listed.len() - layer,
    ))]
    while layer < listed.len() {
        match listed[layer] {
            Some(slides) => flags.push(slides),
            None => return Err(LayerTypesFault::UnknownLayerType { layer }),
        }
        layer += 1;
    }
    Ok(flags)
}

// RoPE mappings.

/// Where a configuration states its RoPE parameters.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatedRope {
    /// Nowhere.
    Absent,
    /// In `rope_parameters`, one mapping for all layers.
    Uniform {
        /// The mapping says nothing but default RoPE.
        is_default: bool,
    },
    /// In `rope_parameters`, one mapping per layer type.
    ByLayerType,
    /// In the legacy `rope_scaling`.
    Legacy,
}

/// The RoPE mapping that the layers of one kind read.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RopeSource {
    /// Default RoPE at the kind's own base.
    Default,
    /// The one mapping that the configuration states.
    Stated,
    /// The entry of the layer's kind, or default RoPE without one.
    OwnEntry,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The variant's reference reads a mapping of this form.
///
/// Gemma 2 knows one mapping only. Gemma 3 would replace a flat
/// `rope_parameters` by its defaults, which loses nothing only if it states the
/// default.
pub(crate) open spec fn is_readable(variant: GemmaVariant, stated: StatedRope) -> bool {
    match (variant, stated) {
        (GemmaVariant::Gemma2, StatedRope::ByLayerType) => false,
        (GemmaVariant::Gemma3Text, StatedRope::Uniform { is_default }) => is_default,
        _ => true,
    }
}

/// The source's mapping can differ from default RoPE.
pub(crate) open spec fn is_scaled(stated: StatedRope) -> bool {
    !(stated is Absent) && stated != StatedRope::Uniform { is_default: true }
}

/// What the layers of one kind read of a readable mapping.
pub(crate) open spec fn source_rule(
    variant: GemmaVariant,
    stated: StatedRope,
    sliding: bool,
) -> RopeSource {
    match stated {
        StatedRope::Absent => RopeSource::Default,
        StatedRope::ByLayerType => RopeSource::OwnEntry,
        StatedRope::Uniform { .. } => {
            if variant is Gemma2 { RopeSource::Stated } else { RopeSource::Default }
        },
        StatedRope::Legacy => {
            if variant is Gemma2 || !sliding { RopeSource::Stated } else { RopeSource::Default }
        },
    }
}

/// The global layers read every readable mapping that can differ from default RoPE.
///
/// Of one mapping per layer type they read their own entry, as
/// [`RopeSource::OwnEntry`] describes.
pub(crate) proof fn lemma_stated_rope_is_read(variant: GemmaVariant, stated: StatedRope)
    requires
        is_readable(variant, stated),
        is_scaled(stated),
    ensures
        !(source_rule(variant, stated, false) is Default),
{
}

} // verus!

/// Returns the RoPE mapping that sliding or global layers read, or `None` for an unreadable form.
///
/// Gemma 2 applies its one mapping to every layer. Gemma 3 has one per layer
/// type, and Transformers 5.2 applies the legacy `rope_scaling` to the global
/// layers alone.
///
/// Verified: `None` exactly when `is_readable` fails, for both kinds alike;
/// otherwise the source of `source_rule`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(source =>
    ensures
        source is Some == is_readable(variant, stated),
        source is Some ==> source->Some_0 == source_rule(variant, stated, sliding),
))]
pub(crate) fn rope_source(
    variant: GemmaVariant,
    stated: StatedRope,
    sliding: bool,
) -> Option<RopeSource> {
    match (variant, stated) {
        (_, StatedRope::Absent) => Some(RopeSource::Default),
        (GemmaVariant::Gemma2, StatedRope::ByLayerType) => None,
        (GemmaVariant::Gemma2, _) => Some(RopeSource::Stated),
        (GemmaVariant::Gemma3Text, StatedRope::ByLayerType) => Some(RopeSource::OwnEntry),
        (GemmaVariant::Gemma3Text, StatedRope::Uniform { is_default }) => {
            if is_default {
                Some(RopeSource::Default)
            } else {
                None
            }
        }
        (GemmaVariant::Gemma3Text, StatedRope::Legacy) => {
            if sliding {
                Some(RopeSource::Default)
            } else {
                Some(RopeSource::Stated)
            }
        }
    }
}

#[cfg(test)]
#[path = "rules_tests.rs"]
mod tests;
