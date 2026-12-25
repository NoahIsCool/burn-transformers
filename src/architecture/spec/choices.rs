//! Verified choices among the options of a modular specification.
//!
//! Several options of [`super`] mean something only together with another one:
//! a full-width norm scope needs a Q/K norm, a SiLU gate needs a gate, learned
//! sinks exclude a soft cap, and an encoder stack has no vocabulary readout to
//! cap. A specification read from a file may state any combination, and any
//! widths. The rules here decide which combinations are refused, so that no
//! accepted option is silently ignored, which softmax temperature a layer
//! uses, and which matrices can be formed; [`super`] judges the floating-point
//! values and words the errors.
//!
//! # Verified properties
//!
//! Verus checks this file through `verus/config.rs`. [`option_fault`] and
//! [`stack_pair_fault`] report a fault exactly when a rule is violated, and then
//! the first in check order. Once [`option_fault`] finds nothing, the choices
//! that a layer is built from equal the requested ones
//! (`lemma_accepted_options_take_effect`): a requested full-width norm has a
//! norm to widen, a requested SiLU gate is built as one by [`gate_choice`], and
//! learned sinks never meet a soft cap. [`ScoreScale::grouped_query_scale`]
//! returns exactly the documented multiplier, and only the legacy
//! [`ScoreScale::Auto`] depends on the position encoding
//! (`lemma_stated_scales_ignore_the_position`). [`matrix_fits`] holds exactly
//! when `usize` counts the elements of a matrix.

#[cfg(not(verus_keep_ghost))]
use serde::{Deserialize, Serialize};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Multiplier `s` applied to query-key dot products before the softmax.
///
/// Attention computes `softmax(s * q.k + bias)`. The Transformer convention is
/// `s = 1/sqrt(d_qk)`; T5 uses `s = 1` and folds `1/sqrt(d)` into its query
/// initialization; Gemma uses `query_pre_attn_scalar^(-1/2)`; DeepSeek YaRN
/// multiplies `1/sqrt(d_qk)` by `mscale^2`. Making the choice explicit keeps a
/// position-encoding experiment from silently changing the softmax temperature.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(not(verus_keep_ghost), derive(Default, Serialize, Deserialize))]
#[cfg_attr(not(verus_keep_ghost), serde(tag = "kind", rename_all = "snake_case"))]
pub enum ScoreScale {
    /// The legacy inference, kept so earlier serialized specs build unchanged.
    ///
    /// Grouped-query attention uses `s = 1` with
    /// [`PositionEncodingSpec::T5RelativeBias`](crate::architecture::PositionEncodingSpec::T5RelativeBias)
    /// and `1/sqrt(head_dim)` otherwise; MLA always uses `1/sqrt(d_qk)`.
    /// Prefer an explicit variant in new specs.
    #[cfg_attr(not(verus_keep_ghost), default)]
    Auto,
    /// `s = 1/sqrt(d_qk)`, where `d_qk` is the query-key width per head.
    InverseSqrtHeadDim,
    /// `s = 1`: raw dot products, as in T5 and mT5.
    Unscaled,
    /// An explicit finite positive multiplier.
    Fixed {
        /// The multiplier `s`.
        value: f64,
    },
}

#[cfg(verus_keep_ghost)]
verus! {

/// The stated grouped-query multiplier, or `None` for the kernel's `1/sqrt(head_dim)`.
pub open spec fn grouped_query_rule(scale: ScoreScale, t5_relative_bias: bool) -> Option<f64> {
    match scale {
        ScoreScale::Auto => if t5_relative_bias { Some(1.0f64) } else { None },
        ScoreScale::InverseSqrtHeadDim => None,
        ScoreScale::Unscaled => Some(1.0f64),
        ScoreScale::Fixed { value } => Some(value),
    }
}

/// An explicit scale is the same for every position encoding.
pub proof fn lemma_stated_scales_ignore_the_position(scale: ScoreScale)
    requires
        !(scale is Auto),
    ensures
        grouped_query_rule(scale, true) == grouped_query_rule(scale, false),
{
}

} // verus!

impl ScoreScale {
    /// Returns the grouped-query `scale` override; `None` keeps the kernel's `1/sqrt(head_dim)`.
    ///
    /// `t5_relative_bias` resolves [`Self::Auto`] to the legacy unscaled logits.
    /// Returning `None` for the conventional scale preserves fused-kernel eligibility.
    ///
    /// Verified: the multiplier is one for [`Self::Unscaled`] and for
    /// [`Self::Auto`] with a T5 bias, the stated value for [`Self::Fixed`], and
    /// absent otherwise.
    #[must_use]
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(scale =>
        ensures
            scale == grouped_query_rule(self, t5_relative_bias),
    ))]
    pub const fn grouped_query_scale(self, t5_relative_bias: bool) -> Option<f64> {
        match self {
            Self::Auto if t5_relative_bias => Some(1.0),
            Self::Auto | Self::InverseSqrtHeadDim => None,
            Self::Unscaled => Some(1.0),
            Self::Fixed { value } => Some(value),
        }
    }
}

/// Returns whether `usize` counts the elements of a `rows` by `columns` matrix.
///
/// Burn creates parameters lazily, so a larger matrix would pass construction
/// and fail when its parameter is first read.
///
/// Verified: holds exactly when `rows * columns` fits `usize`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fits =>
    ensures
        fits == (rows * columns <= usize::MAX),
))]
pub(super) fn matrix_fits(rows: usize, columns: usize) -> bool {
    rows.checked_mul(columns).is_some()
}

/// The attention options whose validity depends on one another.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(super) struct OptionFacts {
    /// `logit_softcap` is present.
    pub(super) softcap: bool,
    /// A present `logit_softcap` is finite and positive.
    pub(super) softcap_in_range: bool,
    /// `attention_sinks` is set.
    pub(super) sinks: bool,
    /// `query_key_norm_scope` is the full projected width.
    pub(super) full_width_norm: bool,
    /// The attention has a Q/K norm.
    pub(super) query_key_norm: bool,
    /// `output_gate_activation` is SiLU.
    pub(super) silu_gate: bool,
    /// The attention has an output gate.
    pub(super) output_gate: bool,
}

/// An attention option that cannot be honored, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OptionFault {
    /// The soft cap is not finite and positive.
    SoftcapRange,
    /// Learned sinks are combined with a soft cap.
    CappedSinks,
    /// The norm scope widens a norm that does not exist.
    UnusedNormScope,
    /// The gate activation belongs to a gate that does not exist.
    UnusedGateActivation,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Whether the options violate the rule that `fault` names; each rule stands on its own.
pub(crate) open spec fn violates(facts: OptionFacts, fault: OptionFault) -> bool {
    match fault {
        OptionFault::SoftcapRange => facts.softcap && !facts.softcap_in_range,
        OptionFault::CappedSinks => facts.sinks && facts.softcap,
        OptionFault::UnusedNormScope => facts.full_width_norm && !facts.query_key_norm,
        OptionFault::UnusedGateActivation => facts.silu_gate && !facts.output_gate,
    }
}

/// Position of a rule in the check order.
pub(crate) open spec fn fault_rank(fault: OptionFault) -> int {
    match fault {
        OptionFault::SoftcapRange => 0,
        OptionFault::CappedSinks => 1,
        OptionFault::UnusedNormScope => 2,
        OptionFault::UnusedGateActivation => 3,
    }
}

/// No option rule is violated.
pub(crate) open spec fn are_honored(facts: OptionFacts) -> bool {
    forall|fault: OptionFault| !#[trigger] violates(facts, fault)
}

} // verus!

/// Returns the first option that cannot be honored.
///
/// Verified: `None` exactly when no rule is violated; otherwise the first
/// violated rule in the order of [`OptionFault`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(first =>
    ensures
        match first {
            None => are_honored(facts),
            Some(first) => {
                &&& violates(facts, first)
                &&& forall|fault: OptionFault| fault_rank(fault) < fault_rank(first)
                    ==> !#[trigger] violates(facts, fault)
            },
        },
))]
pub(super) fn option_fault(facts: OptionFacts) -> Option<OptionFault> {
    if facts.softcap && !facts.softcap_in_range {
        Some(OptionFault::SoftcapRange)
    } else if facts.sinks && facts.softcap {
        Some(OptionFault::CappedSinks)
    } else if facts.full_width_norm && !facts.query_key_norm {
        Some(OptionFault::UnusedNormScope)
    } else if facts.silu_gate && !facts.output_gate {
        Some(OptionFault::UnusedGateActivation)
    } else {
        None
    }
}

/// The output gate that a layer is built with.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GateChoice {
    /// No gate.
    None,
    /// `out * sigmoid(g)`.
    Sigmoid,
    /// `out * g * sigmoid(g)`.
    Silu,
}

/// Returns the output gate of an attention layer.
///
/// Verified: a gate exists exactly when the attention asks for one, and it is
/// SiLU exactly when it exists and SiLU is selected.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(gate =>
    ensures
        gate is None == !output_gate,
        gate is Silu == (output_gate && silu),
        gate is Sigmoid == (output_gate && !silu),
))]
pub(super) fn gate_choice(output_gate: bool, silu: bool) -> GateChoice {
    if !output_gate {
        GateChoice::None
    } else if silu {
        GateChoice::Silu
    } else {
        GateChoice::Sigmoid
    }
}

/// Why an encoder and a decoder stack do not form one model, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StackPairFault {
    /// The encoder, which predicts no tokens, has a final soft cap.
    CappedEncoder,
    /// Cross-attention would join residual streams of different widths.
    WidthMismatch,
}

/// Returns why an encoder and a decoder stack do not form one model.
///
/// Verified: `None` exactly when the encoder has no final soft cap and both
/// stacks have the same residual width; the soft cap is reported first.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        fault is None == (!encoder_softcap && encoder_width == decoder_width),
        fault == Some(StackPairFault::CappedEncoder) <==> encoder_softcap,
        fault == Some(StackPairFault::WidthMismatch)
            <==> !encoder_softcap && encoder_width != decoder_width,
))]
pub(super) fn stack_pair_fault(
    encoder_softcap: bool,
    encoder_width: usize,
    decoder_width: usize,
) -> Option<StackPairFault> {
    if encoder_softcap {
        Some(StackPairFault::CappedEncoder)
    } else if encoder_width != decoder_width {
        Some(StackPairFault::WidthMismatch)
    } else {
        None
    }
}

#[cfg(verus_keep_ghost)]
verus! {

/// Accepted options are the ones that the layer is built with.
///
/// A full-width scope has a norm to widen, a selected SiLU gate exists, so
/// [`gate_choice`] returns it, and learned sinks have no soft cap beside them.
pub(crate) proof fn lemma_accepted_options_take_effect(facts: OptionFacts)
    requires
        are_honored(facts),
    ensures
        facts.full_width_norm ==> facts.query_key_norm,
        facts.silu_gate ==> facts.output_gate,
        facts.sinks ==> !facts.softcap,
        facts.softcap ==> facts.softcap_in_range,
{
    assert(!violates(facts, OptionFault::SoftcapRange));
    assert(!violates(facts, OptionFault::CappedSinks));
    assert(!violates(facts, OptionFault::UnusedNormScope));
    assert(!violates(facts, OptionFault::UnusedGateActivation));
}

} // verus!

#[cfg(test)]
#[path = "choices_tests.rs"]
mod tests;
