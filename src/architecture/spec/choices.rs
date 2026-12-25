//! Verified choices among the options of a modular specification.
//!
//! Several options of [`super`] mean something only together with another one:
//! a full-width norm scope needs a Q/K norm, a SiLU gate needs a gate, learned
//! sinks exclude a soft cap, and an encoder stack has no vocabulary readout to
//! cap. A specification read from a file may state any combination, and any
//! widths. The rules here decide which combinations are refused, so that none
//! of these options is silently ignored, which softmax temperature a layer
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
//! when `usize` counts the elements of a matrix. [`delta_net_matrices_fit`] and
//! [`mamba2_matrices_fit`] hold exactly when it counts those of a recurrent
//! mixer's widest projection and of its convolution, and every other matrix of
//! the mixer is no larger (`lemma_delta_net_matrices_fit`,
//! `lemma_mamba2_matrices_fit`).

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
/// Burn creates parameters lazily, so a larger matrix would pass construction,
/// and its element count would overflow when the parameter is first read.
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

#[cfg(verus_keep_ghost)]
verus! {

/// Query, key, and value channels of a Gated DeltaNet mixer.
pub(crate) open spec fn delta_net_channels(
    key_heads: int,
    value_heads: int,
    key_head_dim: int,
    value_head_dim: int,
) -> int {
    2 * (key_heads * key_head_dim) + value_heads * value_head_dim
}

/// Convolved channels of a Mamba-2 mixer: its inner width, and `B` and `C` of every group.
pub(crate) open spec fn mamba2_channels(
    heads: int,
    head_dim: int,
    state_dim: int,
    group_size: int,
) -> int {
    heads * head_dim + 2 * ((heads / group_size) * state_dim)
}

/// Projected channels of a Mamba-2 mixer: the gate, the convolved channels, and one step per head.
pub(crate) open spec fn mamba2_projection(
    heads: int,
    head_dim: int,
    state_dim: int,
    group_size: int,
) -> int {
    heads * head_dim + mamba2_channels(heads, head_dim, state_dim, group_size) + heads
}

/// `usize` counts the elements of a recurrent mixer's two largest matrices.
///
/// These are the projection from `hidden` to `projected` channels, and the
/// kernels of `kernel` tokens over the `convolved` channels among them. The
/// other matrices are no larger (`lemma_delta_net_matrices_fit`,
/// `lemma_mamba2_matrices_fit`).
pub(crate) open spec fn recurrent_matrices_fit(
    hidden: int,
    projected: int,
    convolved: int,
    kernel: int,
) -> bool {
    &&& projected <= usize::MAX
    &&& hidden * projected <= usize::MAX
    &&& convolved * kernel <= usize::MAX
}

/// The remaining matrices of an accepted DeltaNet mixer fit as well.
///
/// The gate and the output projection connect the residual stream with the
/// value channels; the decay and the update strength have one channel per
/// value head.
pub(crate) proof fn lemma_delta_net_matrices_fit(
    hidden: int,
    key_heads: int,
    value_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    kernel: int,
)
    requires
        hidden >= 0,
        key_heads >= 0,
        value_heads >= 0,
        key_head_dim >= 0,
        value_head_dim >= 1,
        ({
            let channels = delta_net_channels(key_heads, value_heads, key_head_dim, value_head_dim);
            recurrent_matrices_fit(hidden, channels, channels, kernel)
        }),
    ensures
        hidden * (value_heads * value_head_dim) <= usize::MAX,
        hidden * value_heads <= usize::MAX,
{
    let channels = delta_net_channels(key_heads, value_heads, key_head_dim, value_head_dim);
    let values = value_heads * value_head_dim;
    assert(key_heads * key_head_dim >= 0) by (nonlinear_arith)
        requires
            key_heads >= 0,
            key_head_dim >= 0,
    ;
    assert(value_heads <= values) by (nonlinear_arith)
        requires
            values == value_heads * value_head_dim,
            value_heads >= 0,
            value_head_dim >= 1,
    ;
    assert(hidden * value_heads <= hidden * values && hidden * values <= hidden * channels)
        by (nonlinear_arith)
        requires
            hidden >= 0,
            value_heads <= values,
            values <= channels,
    ;
}

/// The output projection of an accepted Mamba-2 mixer fits as well.
pub(crate) proof fn lemma_mamba2_matrices_fit(
    hidden: int,
    heads: int,
    head_dim: int,
    state_dim: int,
    group_size: int,
    kernel: int,
)
    requires
        hidden >= 0,
        heads >= 0,
        head_dim >= 0,
        state_dim >= 0,
        group_size >= 1,
        recurrent_matrices_fit(
            hidden,
            mamba2_projection(heads, head_dim, state_dim, group_size),
            mamba2_channels(heads, head_dim, state_dim, group_size),
            kernel,
        ),
    ensures
        hidden * (heads * head_dim) <= usize::MAX,
{
    lemma_mamba2_channels_are_projected(heads, head_dim, state_dim, group_size);
    let inner = heads * head_dim;
    let projected = mamba2_projection(heads, head_dim, state_dim, group_size);
    assert(hidden * inner <= hidden * projected) by (nonlinear_arith)
        requires
            hidden >= 0,
            inner <= projected,
    ;
}

/// The convolved channels include the inner width and are themselves projected.
pub(crate) proof fn lemma_mamba2_channels_are_projected(
    heads: int,
    head_dim: int,
    state_dim: int,
    group_size: int,
)
    requires
        heads >= 0,
        head_dim >= 0,
        state_dim >= 0,
        group_size >= 1,
    ensures
        0 <= heads / group_size <= heads,
        0 <= (heads / group_size) * state_dim,
        0 <= heads * head_dim <= mamba2_channels(heads, head_dim, state_dim, group_size),
        mamba2_channels(heads, head_dim, state_dim, group_size) <= mamba2_projection(
            heads,
            head_dim,
            state_dim,
            group_size,
        ),
{
    let groups = heads / group_size;
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(heads, group_size);
    vstd::arithmetic::div_mod::lemma_div_is_ordered_by_denominator(heads, 1, group_size);
    vstd::arithmetic::div_mod::lemma_div_basics(heads);
    assert(0 <= groups * state_dim) by (nonlinear_arith)
        requires
            0 <= groups,
            0 <= state_dim,
    ;
    assert(0 <= heads * head_dim) by (nonlinear_arith)
        requires
            0 <= heads,
            0 <= head_dim,
    ;
}

} // verus!

/// Returns whether `usize` counts the elements of every matrix of a Gated DeltaNet mixer.
///
/// Verified: exactly when `recurrent_matrices_fit` holds for the query, key,
/// and value channels, which are projected from `hidden_size` channels and
/// then convolved over `kernel` tokens.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fits =>
    ensures
        fits == ({
            let channels = delta_net_channels(
                key_heads as int,
                value_heads as int,
                key_head_dim as int,
                value_head_dim as int,
            );
            recurrent_matrices_fit(hidden_size as int, channels, channels, kernel as int)
        }),
))]
pub(super) fn delta_net_matrices_fit(
    hidden_size: usize,
    key_heads: usize,
    value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    kernel: usize,
) -> bool {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(key_heads * key_head_dim >= 0) by (nonlinear_arith);
        assert(value_heads * value_head_dim >= 0) by (nonlinear_arith);
    }
    let Some(key_width) = key_heads.checked_mul(key_head_dim) else {
        return false;
    };
    let Some(value_width) = value_heads.checked_mul(value_head_dim) else {
        return false;
    };
    let Some(query_key_width) = key_width.checked_mul(2) else {
        return false;
    };
    let Some(channels) = query_key_width.checked_add(value_width) else {
        return false;
    };
    matrix_fits(hidden_size, channels) && matrix_fits(channels, kernel)
}

/// Returns whether `usize` counts the elements of every matrix of a Mamba-2 mixer.
///
/// Verified: exactly when heads are grouped at all and
/// `recurrent_matrices_fit` holds for the channels projected from
/// `hidden_size` channels and for those of them that are convolved over
/// `kernel` tokens.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fits =>
    ensures
        fits == (group_size >= 1 && recurrent_matrices_fit(
            hidden_size as int,
            mamba2_projection(heads as int, head_dim as int, state_dim as int, group_size as int),
            mamba2_channels(heads as int, head_dim as int, state_dim as int, group_size as int),
            kernel as int,
        )),
))]
pub(super) fn mamba2_matrices_fit(
    hidden_size: usize,
    heads: usize,
    head_dim: usize,
    state_dim: usize,
    group_size: usize,
    kernel: usize,
) -> bool {
    if group_size == 0 {
        return false;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_mamba2_channels_are_projected(
            heads as int,
            head_dim as int,
            state_dim as int,
            group_size as int,
        );
    }
    let Some(inner) = heads.checked_mul(head_dim) else {
        return false;
    };
    let Some(state) = (heads / group_size).checked_mul(state_dim) else {
        return false;
    };
    let Some(state_channels) = state.checked_mul(2) else {
        return false;
    };
    let Some(convolved) = inner.checked_add(state_channels) else {
        return false;
    };
    let Some(gated) = inner.checked_add(convolved) else {
        return false;
    };
    let Some(projected) = gated.checked_add(heads) else {
        return false;
    };
    matrix_fits(hidden_size, projected) && matrix_fits(convolved, kernel)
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
