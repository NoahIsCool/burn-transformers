//! Verified rules of serialized RoPE metadata.
//!
//! A checkpoint names one rotary algorithm and may state a dozen numbers for
//! it, of which each algorithm reads a few and some appear in two places.
//! [`super`] translates them into a [`RopeConfig`](crate::position::RopeConfig),
//! and [`RopeParameters::validate_for`](crate::models::config::RopeParameters::validate_for)
//! checks their ranges when the file is read. These decisions of the two need
//! no floating-point arithmetic and are made here:
//!
//! * [`resolve_sources`]: which of two places supplies a value;
//! * [`AlgorithmField::is_read_by`], [`first_unread_field`], and
//!   [`first_unread_mrope_field`]: the first stated field that nothing reads;
//! * [`head_rotation`]: whether the whole head or a prefix of it rotates;
//! * [`conflicting_original`]: the trained context that dynamic NTK ignores;
//! * [`yarn_amplitude_source`] and [`yarn_truncation`]: what sets YaRN's
//!   amplitude and rounding, and which stated key that leaves unread;
//! * [`corrects_softmax`]: whether `mscale_all_dim` rescales the softmax;
//! * [`rotary_width`]: the rotated channels of an accepted mapping, or the
//!   first rule that it violates;
//! * [`mapping_shape`]: whether a JSON object is one mapping, one per layer
//!   type, or a mixture.
//!
//! Comparisons of floating-point values stay in the callers and arrive as
//! verdicts such as [`Scalar::Rejected`].
//!
//! # Verified properties
//!
//! Verus checks this file through `verus/config.rs`. `first_unread_field` and
//! `yarn_amplitude_source` name a stated field that nothing reads whenever
//! there is one, so a caller that reports it drops no stated value silently. A
//! mapping passes [`rotary_width`] exactly when no rule is violated, and
//! otherwise the first violated rule is reported. An accepted mapping has an
//! even width of at least two channels that fits the head, and multimodal
//! sections, when present, cover that width. LongRoPE has one usable factor per
//! rotated pair in both tables, and YaRN, LongRoPE, and Llama 3 have a trained
//! context in `1..=max_position_embeddings`.

#[cfg(not(verus_keep_ghost))]
use serde::{Deserialize, Serialize};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::models::config::plan::prefix_sum;
use crate::models::config::plan::{MropeSectionFault, mrope_section_fault, original_context_fits};

/// Rotary-position-embedding algorithm encoded by Hugging Face configs.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Serialize, Deserialize, Default))]
pub enum RopeType {
    /// Original geometric-frequency RoPE.
    #[cfg_attr(not(verus_keep_ghost), default)]
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "default"))]
    Default,
    /// Uniform frequency scaling.
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "linear"))]
    Linear,
    /// Dynamic NTK scaling.
    ///
    /// It rescales only passes longer than the trained context; the built-in
    /// families refuse such positions, so for them it is inert (see the
    /// [`rope`](crate::models::config::rope) module documentation).
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "dynamic"))]
    Dynamic,
    /// YaRN interpolation/extrapolation.
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "yarn"))]
    Yarn,
    /// Phi-style per-frequency long-context scaling.
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "longrope"))]
    LongRope,
    /// Llama 3 low/high-frequency interpolation.
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "llama3"))]
    Llama3,
    /// Context-proportional RoPE used by newer experimental checkpoints.
    #[cfg_attr(not(verus_keep_ghost), serde(rename = "proportional"))]
    Proportional,
}

// Values stated in two places.

/// What to do when two places state different values.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OnConflict {
    /// Report the disagreement.
    Report,
    /// Use the first place's value.
    KeepFirst,
    /// Use the second place's value.
    KeepSecond,
}

/// Two places state different values, and the policy is to report that.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Disagreement<T> {
    /// The first place's value.
    pub(crate) first: T,
    /// The second place's value.
    pub(crate) second: T,
}

/// Resolves a value that may be stated in two places.
///
/// `agree` says that two stated values are equal; it is read only when both
/// places state one.
///
/// Verified: an error exactly when both places state a value, the values
/// differ, and the policy is to report that; it carries both. Otherwise the
/// result is absent exactly when neither place states a value, and is never
/// anything but a stated one: the only one, the common one, or the one that the
/// policy keeps.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(resolved =>
    ensures
        resolved is Err
            == (first is Some && second is Some && !agree && on_conflict is Report),
        match resolved {
            Ok(value) => {
                value == match (first, second) {
                    (Some(_), Some(_)) => {
                        if agree || on_conflict is KeepFirst { first } else { second }
                    },
                    (Some(_), None) => first,
                    (None, _) => second,
                }
            },
            Err(disagreement) => {
                first == Some(disagreement.first) && second == Some(disagreement.second)
            },
        },
))]
pub(crate) fn resolve_sources<T: Copy>(
    first: Option<T>,
    second: Option<T>,
    agree: bool,
    on_conflict: OnConflict,
) -> Result<Option<T>, Disagreement<T>> {
    match (first, second) {
        (Some(first), Some(second)) => {
            if agree {
                return Ok(Some(first));
            }
            match on_conflict {
                OnConflict::Report => Err(Disagreement { first, second }),
                OnConflict::KeepFirst => Ok(Some(first)),
                OnConflict::KeepSecond => Ok(Some(second)),
            }
        }
        (Some(only), None) | (None, Some(only)) => Ok(Some(only)),
        (None, None) => Ok(None),
    }
}

// Fields that only some algorithms read.

/// Whether the family's attention multiplies its softmax scale by `m(f, mscale_all_dim)^2`.
///
/// This is an attention-side convention, but it decides whether
/// `mscale_all_dim` is a read field, so the translator needs it to keep the
/// unused-field policy exact. See the softmax-correction section of the
/// [`rope`](crate::models::config::rope) module.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Default))]
pub enum SoftmaxMscale {
    /// The softmax scale is the plain `1/sqrt(d_qk)`, as in every Transformers
    /// family except `deepseek_v3` (5.2's `deepseek_v2` included).
    /// `mscale_all_dim` is then read only where the YaRN amplitude reads it, and
    /// [`RopeParameters::softmax_scale_multiplier`](crate::models::config::RopeParameters::softmax_scale_multiplier)
    /// is always one.
    #[cfg_attr(not(verus_keep_ghost), default)]
    Unscaled,
    /// DeepSeek's reference attention and Transformers' `deepseek_v3`: for
    /// every non-default `rope_type` with a nonzero `mscale_all_dim`, the
    /// softmax scale is multiplied by `m(f, mscale_all_dim)^2`. The translator
    /// then treats `mscale_all_dim` as read by every scaled algorithm and
    /// validates the multiplier, which requires an explicit `factor`.
    MscaleAllDimSquared,
}

/// Fields of [`RopeParameters`](crate::models::config::RopeParameters) that
/// only some algorithms read, in schema order.
///
/// `rope_type`, `rope_theta`, and `partial_rotary_factor` apply to every
/// algorithm and are resolved separately.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AlgorithmField {
    /// `factor`.
    Factor,
    /// `original_max_position_embeddings`.
    OriginalMaxPositionEmbeddings,
    /// `attention_factor`.
    AttentionFactor,
    /// `beta_fast`.
    BetaFast,
    /// `beta_slow`.
    BetaSlow,
    /// `mscale`.
    Mscale,
    /// `mscale_all_dim`.
    MscaleAllDim,
    /// `truncate`.
    Truncate,
    /// `short_factor`.
    ShortFactor,
    /// `long_factor`.
    LongFactor,
    /// `low_freq_factor`.
    LowFreqFactor,
    /// `high_freq_factor`.
    HighFreqFactor,
}

/// Number of [`AlgorithmField`] values.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) const FIELD_COUNT: usize = 12;

#[cfg(verus_keep_ghost)]
verus! {

/// Whether something reads `field`: the table of readers, one row per field.
///
/// [`AlgorithmField::is_read_by`] states the same table per algorithm, as the
/// reference's validation functions do.
pub(crate) open spec fn is_read(
    algorithm: RopeType,
    softmax: SoftmaxMscale,
    field: AlgorithmField,
) -> bool {
    match field {
        AlgorithmField::Factor => !(algorithm is Default),
        AlgorithmField::OriginalMaxPositionEmbeddings => {
            algorithm is Dynamic || algorithm is Yarn || algorithm is LongRope
                || algorithm is Llama3
        },
        AlgorithmField::AttentionFactor => algorithm is Yarn || algorithm is LongRope,
        AlgorithmField::BetaFast => algorithm is Yarn,
        AlgorithmField::BetaSlow => algorithm is Yarn,
        AlgorithmField::Mscale => algorithm is Yarn,
        AlgorithmField::MscaleAllDim => {
            algorithm is Yarn || (softmax is MscaleAllDimSquared && !(algorithm is Default))
        },
        AlgorithmField::Truncate => algorithm is Yarn,
        AlgorithmField::ShortFactor => algorithm is LongRope,
        AlgorithmField::LongFactor => algorithm is LongRope,
        AlgorithmField::LowFreqFactor => algorithm is Llama3,
        AlgorithmField::HighFreqFactor => algorithm is Llama3,
    }
}

/// Position of a field in the serialized schema, which is the check order.
pub(crate) open spec fn field_rank(field: AlgorithmField) -> int {
    match field {
        AlgorithmField::Factor => 0,
        AlgorithmField::OriginalMaxPositionEmbeddings => 1,
        AlgorithmField::AttentionFactor => 2,
        AlgorithmField::BetaFast => 3,
        AlgorithmField::BetaSlow => 4,
        AlgorithmField::Mscale => 5,
        AlgorithmField::MscaleAllDim => 6,
        AlgorithmField::Truncate => 7,
        AlgorithmField::ShortFactor => 8,
        AlgorithmField::LongFactor => 9,
        AlgorithmField::LowFreqFactor => 10,
        AlgorithmField::HighFreqFactor => 11,
    }
}

/// The mapping states `field`, but nothing reads it.
pub(crate) open spec fn is_unread(
    stated: Seq<bool>,
    algorithm: RopeType,
    softmax: SoftmaxMscale,
    field: AlgorithmField,
) -> bool {
    stated[field_rank(field)] && !is_read(algorithm, softmax, field)
}

/// Default RoPE reads no algorithm-specific field at all.
pub(crate) proof fn lemma_default_rope_reads_no_field(softmax: SoftmaxMscale, field: AlgorithmField)
    ensures
        !is_read(RopeType::Default, softmax, field),
{
}

} // verus!

/// Returns the field at `rank` of the schema order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(field =>
    requires
        rank < FIELD_COUNT,
    ensures
        field_rank(field) == rank,
))]
const fn field_at(rank: usize) -> AlgorithmField {
    match rank {
        0 => AlgorithmField::Factor,
        1 => AlgorithmField::OriginalMaxPositionEmbeddings,
        2 => AlgorithmField::AttentionFactor,
        3 => AlgorithmField::BetaFast,
        4 => AlgorithmField::BetaSlow,
        5 => AlgorithmField::Mscale,
        6 => AlgorithmField::MscaleAllDim,
        7 => AlgorithmField::Truncate,
        8 => AlgorithmField::ShortFactor,
        9 => AlgorithmField::LongFactor,
        10 => AlgorithmField::LowFreqFactor,
        _ => AlgorithmField::HighFreqFactor,
    }
}

impl AlgorithmField {
    /// Returns whether `rope_type` may read this field (Transformers' required and optional keys).
    ///
    /// `softmax` adds `mscale_all_dim` to every scaled algorithm when the
    /// family's softmax scale reads it. YaRN's `mscale`/`mscale_all_dim` are
    /// read only in some combinations; [`yarn_amplitude_source`] finds the
    /// others, and [`conflicting_original`] checks the trained context of
    /// dynamic NTK.
    ///
    /// Verified: exactly the table `is_read`, which lists the readers of each
    /// field.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(read =>
        ensures
            read == is_read(rope_type, softmax, self),
    ))]
    pub(crate) const fn is_read_by(self, rope_type: RopeType, softmax: SoftmaxMscale) -> bool {
        if matches!(self, Self::MscaleAllDim)
            && matches!(softmax, SoftmaxMscale::MscaleAllDimSquared)
            && !matches!(rope_type, RopeType::Default)
        {
            return true;
        }
        match rope_type {
            RopeType::Default => false,
            RopeType::Linear | RopeType::Proportional => matches!(self, Self::Factor),
            RopeType::Dynamic => matches!(self, Self::Factor | Self::OriginalMaxPositionEmbeddings),
            RopeType::Yarn => matches!(
                self,
                Self::Factor
                    | Self::OriginalMaxPositionEmbeddings
                    | Self::AttentionFactor
                    | Self::BetaFast
                    | Self::BetaSlow
                    | Self::Mscale
                    | Self::MscaleAllDim
                    | Self::Truncate
            ),
            RopeType::LongRope => matches!(
                self,
                Self::Factor
                    | Self::OriginalMaxPositionEmbeddings
                    | Self::AttentionFactor
                    | Self::ShortFactor
                    | Self::LongFactor
            ),
            RopeType::Llama3 => matches!(
                self,
                Self::Factor
                    | Self::OriginalMaxPositionEmbeddings
                    | Self::LowFreqFactor
                    | Self::HighFreqFactor
            ),
        }
    }
}

/// Returns the first field that a mapping states and nothing reads.
///
/// `stated[rank]` says whether the mapping states the field at position `rank`
/// of the schema order.
///
/// Verified: `None` exactly when every stated field is read; otherwise the
/// first unread one in schema order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(unread =>
    ensures
        match unread {
            None => forall|field: AlgorithmField|
                !#[trigger] is_unread(stated@, rope_type, softmax, field),
            Some(unread) => {
                &&& is_unread(stated@, rope_type, softmax, unread)
                &&& forall|field: AlgorithmField| field_rank(field) < field_rank(unread)
                    ==> !#[trigger] is_unread(stated@, rope_type, softmax, field)
            },
        },
))]
pub(crate) fn first_unread_field(
    stated: &[bool; FIELD_COUNT],
    rope_type: RopeType,
    softmax: SoftmaxMscale,
) -> Option<AlgorithmField> {
    let mut rank: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            rank <= FIELD_COUNT,
            stated.len() == FIELD_COUNT,
            forall|field: AlgorithmField| field_rank(field) < rank
                ==> !#[trigger] is_unread(stated@, rope_type, softmax, field),
        decreases FIELD_COUNT - rank,
    ))]
    while rank < FIELD_COUNT {
        let field = field_at(rank);
        if stated[rank] && !field.is_read_by(rope_type, softmax) {
            return Some(field);
        }
        rank += 1;
    }
    None
}

/// The fields that describe multimodal position axes, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MropeField {
    /// `mrope_section`.
    Section,
    /// `mrope_interleaved`.
    Interleaved,
}

/// Returns the first multimodal field that a mapping states and the caller does not consume.
///
/// Verified: `None` exactly when the caller consumes them or none is stated;
/// the section is reported before the interleaving.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(unread =>
    ensures
        unread == if consumed || !(section || interleaved) {
            None
        } else if section {
            Some(MropeField::Section)
        } else {
            Some(MropeField::Interleaved)
        },
))]
pub(crate) fn first_unread_mrope_field(
    section: bool,
    interleaved: bool,
    consumed: bool,
) -> Option<MropeField> {
    if consumed {
        None
    } else if section {
        Some(MropeField::Section)
    } else if interleaved {
        Some(MropeField::Interleaved)
    } else {
        None
    }
}

// Rotated channels.

/// Which part of each head the translated configuration rotates.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeadRotation {
    /// Every channel, whatever the partial factor says.
    Whole {
        /// The stated partial factor is not one, and nothing reads it.
        unread_factor: bool,
    },
    /// The channels that the partial factor selects.
    Selected,
}

/// Returns which part of each head rotates.
///
/// `whole_heads_only` says that the family cannot rotate a strict prefix, and
/// `factor_is_one` that the partial factor selects the whole head.
///
/// Verified: proportional RoPE always rotates the whole head and reads the
/// factor as its share of moving pairs; a family without partial rotation
/// rotates the whole head and leaves exactly a factor other than one unread;
/// every other mapping rotates what the factor selects.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(rotation =>
    ensures
        rotation == if rope_type is Proportional {
            HeadRotation::Whole { unread_factor: false }
        } else if whole_heads_only && !factor_is_one {
            HeadRotation::Whole { unread_factor: true }
        } else {
            HeadRotation::Selected
        },
))]
pub(crate) fn head_rotation(
    rope_type: RopeType,
    whole_heads_only: bool,
    factor_is_one: bool,
) -> HeadRotation {
    match rope_type {
        RopeType::Proportional => HeadRotation::Whole {
            unread_factor: false,
        },
        _ if whole_heads_only && !factor_is_one => HeadRotation::Whole {
            unread_factor: true,
        },
        _ => HeadRotation::Selected,
    }
}

/// Returns a stated trained context that differs from `max_position_embeddings`.
///
/// Transformers' dynamic NTK compares the evaluated context against
/// `max_position_embeddings` and never reads another stated length.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(conflict =>
    ensures
        conflict == match original {
            Some(original) if original != max_position_embeddings => Some(original),
            _ => None,
        },
))]
pub(crate) fn conflicting_original(
    original: Option<usize>,
    max_position_embeddings: usize,
) -> Option<usize> {
    let original = original?;
    if original == max_position_embeddings {
        None
    } else {
        Some(original)
    }
}

// YaRN's amplitude and rounding.

/// How YaRN derives its cosine/sine amplitude from `mscale` fields.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(verus_keep_ghost), derive(Default))]
pub enum YarnMscaleConvention {
    /// Transformers `_compute_yarn_parameters`: explicit `attention_factor`,
    /// else `m(f, mscale) / m(f, mscale_all_dim)` when both are nonzero, else
    /// `m(f, 1)`. A `mscale` this rule would not read is an unused field, and
    /// so is a `mscale_all_dim` that neither this rule nor a declared
    /// [`SoftmaxMscale::MscaleAllDimSquared`] correction reads.
    #[cfg_attr(not(verus_keep_ghost), default)]
    HuggingFace,
    /// DeepSeek's reference `DeepseekV2YarnRotaryEmbedding`:
    /// `m(f, mscale ?? 1) / m(f, mscale_all_dim ?? 0)` whenever either key is
    /// present. That reference has no `attention_factor`, so supplying it
    /// together with a `mscale` key is an unused field.
    DeepSeekReference,
}

/// How a mapping states one of YaRN's magnitude keys.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MagnitudeKey {
    /// The key is absent.
    Absent,
    /// The key is zero, which the references treat as absent in a truth test.
    Zero,
    /// The key has another value.
    Nonzero,
}

/// The keys that may set YaRN's amplitude, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AmplitudeField {
    /// `mscale`.
    Mscale,
    /// `mscale_all_dim`.
    MscaleAllDim,
    /// `attention_factor`.
    AttentionFactor,
}

/// The stated amplitude keys of a mapping.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct AmplitudeFields {
    /// `attention_factor` is present.
    pub(crate) attention_factor: bool,
    /// How `mscale` is stated.
    pub(crate) mscale: MagnitudeKey,
    /// How `mscale_all_dim` is stated.
    pub(crate) mscale_all_dim: MagnitudeKey,
}

/// What sets YaRN's amplitude.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AmplitudeSource {
    /// Nothing stated: `m(factor, 1)`.
    Default,
    /// The explicit `attention_factor`.
    AttentionFactor,
    /// The ratio `m(factor, mscale) / m(factor, mscale_all_dim)`.
    MagnitudeRatio,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The amplitude's source under the two conventions.
///
/// DeepSeek's reference takes the ratio whenever either magnitude key is
/// present; Transformers prefers an explicit `attention_factor` and takes the
/// ratio only of two nonzero keys.
pub(crate) open spec fn amplitude_rule(
    convention: YarnMscaleConvention,
    stated: AmplitudeFields,
) -> AmplitudeSource {
    let ratio = if convention is DeepSeekReference {
        !(stated.mscale is Absent) || !(stated.mscale_all_dim is Absent)
    } else {
        !stated.attention_factor && stated.mscale is Nonzero && stated.mscale_all_dim is Nonzero
    };
    if ratio {
        AmplitudeSource::MagnitudeRatio
    } else if stated.attention_factor {
        AmplitudeSource::AttentionFactor
    } else {
        AmplitudeSource::Default
    }
}

/// The mapping states the amplitude key, but neither the amplitude nor the softmax reads it.
pub(crate) open spec fn is_unread_amplitude(
    stated: AmplitudeFields,
    source: AmplitudeSource,
    softmax: SoftmaxMscale,
    field: AmplitudeField,
) -> bool {
    match field {
        AmplitudeField::Mscale => {
            !(stated.mscale is Absent) && !(source is MagnitudeRatio)
        },
        AmplitudeField::MscaleAllDim => {
            !(stated.mscale_all_dim is Absent) && !(source is MagnitudeRatio)
                && softmax is Unscaled
        },
        AmplitudeField::AttentionFactor => {
            stated.attention_factor && !(source is AttentionFactor)
        },
    }
}

/// Position of an amplitude key in the check order.
pub(crate) open spec fn amplitude_rank(field: AmplitudeField) -> int {
    match field {
        AmplitudeField::Mscale => 0,
        AmplitudeField::MscaleAllDim => 1,
        AmplitudeField::AttentionFactor => 2,
    }
}

} // verus!

/// Returns what sets YaRN's amplitude and the first stated key that this leaves unread.
///
/// A family whose softmax scale reads `mscale_all_dim` reads it whatever the
/// amplitude does.
///
/// Verified: the source follows `amplitude_rule`, and the second value is
/// `None` exactly when every stated key is read by the amplitude or by the
/// softmax; otherwise it is the first unread key in the order of
/// [`AmplitudeField`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        result.0 == amplitude_rule(convention, stated),
        match result.1 {
            None => forall|field: AmplitudeField|
                !#[trigger] is_unread_amplitude(stated, result.0, softmax, field),
            Some(unread) => {
                &&& is_unread_amplitude(stated, result.0, softmax, unread)
                &&& forall|field: AmplitudeField| amplitude_rank(field) < amplitude_rank(unread)
                    ==> !#[trigger] is_unread_amplitude(stated, result.0, softmax, field)
            },
        },
))]
pub(crate) fn yarn_amplitude_source(
    convention: YarnMscaleConvention,
    stated: AmplitudeFields,
    softmax: SoftmaxMscale,
) -> (AmplitudeSource, Option<AmplitudeField>) {
    let mscale = !matches!(stated.mscale, MagnitudeKey::Absent);
    let all_dim = !matches!(stated.mscale_all_dim, MagnitudeKey::Absent);
    let ratio = match convention {
        YarnMscaleConvention::HuggingFace => {
            !stated.attention_factor
                && matches!(stated.mscale, MagnitudeKey::Nonzero)
                && matches!(stated.mscale_all_dim, MagnitudeKey::Nonzero)
        }
        YarnMscaleConvention::DeepSeekReference => mscale || all_dim,
    };
    if ratio {
        let unread = if stated.attention_factor {
            Some(AmplitudeField::AttentionFactor)
        } else {
            None
        };
        return (AmplitudeSource::MagnitudeRatio, unread);
    }
    let source = if stated.attention_factor {
        AmplitudeSource::AttentionFactor
    } else {
        AmplitudeSource::Default
    };
    let unread = if mscale {
        Some(AmplitudeField::Mscale)
    } else if all_dim && matches!(softmax, SoftmaxMscale::Unscaled) {
        Some(AmplitudeField::MscaleAllDim)
    } else {
        None
    };
    (source, unread)
}

/// Whether YaRN rounds its correction range outward to whole pair indices.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct YarnTruncation {
    /// The range is rounded.
    pub(crate) truncate: bool,
    /// The mapping states otherwise in a place that the reference never reads.
    pub(crate) unread: bool,
}

/// Returns whether YaRN rounds its correction range.
///
/// Transformers 5.2 reads `truncate` from a mapping shared by all layers only,
/// so a value inside a per-layer-type mapping has no effect.
///
/// Verified: the range is rounded unless a shared mapping states `false`, and
/// the stated value is unread exactly when it differs from the result.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        result.truncate == (per_layer_type || stated != Some(false)),
        result.unread == (stated is Some && stated != Some(result.truncate)),
))]
pub(crate) fn yarn_truncation(stated: Option<bool>, per_layer_type: bool) -> YarnTruncation {
    match stated {
        Some(false) => YarnTruncation {
            truncate: per_layer_type,
            unread: per_layer_type,
        },
        _ => YarnTruncation {
            truncate: true,
            unread: false,
        },
    }
}

/// Returns whether the softmax scale is multiplied by `m(factor, mscale_all_dim)²`.
///
/// Verified: exactly when the family reads `mscale_all_dim` there, the
/// algorithm scales at all, and the key passes the references' truth test.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(corrects =>
    ensures
        corrects == (softmax is MscaleAllDimSquared && !(rope_type is Default)
            && mscale_all_dim is Nonzero),
))]
pub(crate) fn corrects_softmax(
    softmax: SoftmaxMscale,
    rope_type: RopeType,
    mscale_all_dim: MagnitudeKey,
) -> bool {
    matches!(softmax, SoftmaxMscale::MscaleAllDimSquared)
        && !matches!(rope_type, RopeType::Default)
        && matches!(mscale_all_dim, MagnitudeKey::Nonzero)
}

// Range checks when a file is read.

/// The verdict of a floating-point range check on an optional field.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scalar {
    /// The field is absent.
    Absent,
    /// The value is outside its range.
    Rejected,
    /// The value is inside its range.
    Accepted,
}

/// What is known about one LongRoPE factor table.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FactorTable {
    /// The table is absent.
    Absent,
    /// The table is present.
    Present {
        /// Number of factors.
        entries: usize,
        /// Every factor rounds to a value that keeps all angles finite.
        representable: bool,
    },
}

/// What [`RopeParameters::validate_for`](crate::models::config::RopeParameters::validate_for)
/// knows about a mapping and its surroundings.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ParameterFacts<'a> {
    /// Width of each query and key head.
    pub(crate) head_dim: usize,
    /// `max_position_embeddings`.
    pub(crate) max_position_embeddings: usize,
    /// The selected algorithm.
    pub(crate) rope_type: RopeType,
    /// The base is finite and at least one.
    pub(crate) theta: bool,
    /// The partial factor lies in its algorithm's interval.
    pub(crate) partial_factor: bool,
    /// The channels that the partial factor selects, if that is a whole number.
    pub(crate) selected: Option<usize>,
    /// `mrope_section`.
    pub(crate) sections: Option<&'a [usize]>,
    /// `factor`: finite and at least one.
    pub(crate) factor: Scalar,
    /// `original_max_position_embeddings`.
    pub(crate) original: Option<usize>,
    /// YaRN's fast boundary, 32 when absent, is finite and positive.
    pub(crate) beta_fast: bool,
    /// YaRN's slow boundary, 1 when absent, is finite and positive.
    pub(crate) beta_slow: bool,
    /// The fast boundary exceeds the slow one.
    pub(crate) beta_order: bool,
    /// `short_factor`.
    pub(crate) short_table: FactorTable,
    /// `long_factor`.
    pub(crate) long_table: FactorTable,
    /// `low_freq_factor`: finite and positive.
    pub(crate) low_band: Scalar,
    /// `high_freq_factor`: finite and positive.
    pub(crate) high_band: Scalar,
    /// The high factor exceeds the low one.
    pub(crate) band_order: bool,
}

/// A rule that a mapping violates, in check order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParameterFault {
    /// The head has no channel.
    ZeroHead,
    /// The base is out of range.
    Theta,
    /// The partial factor is out of range.
    PartialFactor,
    /// The partial factor does not select a whole number of at least two channels of the head.
    Selection,
    /// The whole head rotates and has an odd width.
    OddHead,
    /// A strict prefix rotates and has an odd width.
    OddPrefix,
    /// The multimodal sections do not cover the rotated channels.
    Sections(
        /// The first rule of a section list that is violated.
        MropeSectionFault,
    ),
    /// The algorithm needs a scaling factor.
    MissingFactor,
    /// The scaling factor is out of range.
    Factor,
    /// The algorithm needs the trained context.
    MissingOriginal,
    /// The trained context is zero or above `max_position_embeddings`.
    Original,
    /// YaRN's fast boundary is out of range.
    BetaFast,
    /// YaRN's slow boundary is out of range.
    BetaSlow,
    /// YaRN's fast boundary does not exceed the slow one.
    BetaOrder,
    /// LongRoPE needs the short table.
    MissingShortTable,
    /// The short table has the wrong length or an unusable factor.
    ShortTable {
        /// Rotated pairs, which the table must match one to one.
        pairs: usize,
    },
    /// LongRoPE needs the long table.
    MissingLongTable,
    /// The long table has the wrong length or an unusable factor.
    LongTable {
        /// Rotated pairs, which the table must match one to one.
        pairs: usize,
    },
    /// Llama 3 needs the low-frequency factor.
    MissingLowBand,
    /// Llama 3 needs the high-frequency factor.
    MissingHighBand,
    /// The low-frequency factor is out of range.
    LowBand,
    /// The high-frequency factor is out of range.
    HighBand,
    /// The high-frequency factor does not exceed the low one.
    BandOrder,
}

#[cfg(verus_keep_ghost)]
verus! {

/// The rotated channels: the whole head for proportional RoPE, else what the factor selects.
pub(crate) open spec fn rotated(facts: ParameterFacts) -> Option<usize> {
    if facts.rope_type is Proportional {
        Some(facts.head_dim)
    } else {
        facts.selected
    }
}

/// The algorithm cannot work without `factor`.
pub(crate) open spec fn needs_factor(rope_type: RopeType) -> bool {
    rope_type is Linear || rope_type is Dynamic || rope_type is Yarn || rope_type is Llama3
}

/// The algorithm reads `factor` when validation checks it; proportional RoPE defaults to one.
pub(crate) open spec fn checks_factor(rope_type: RopeType) -> bool {
    needs_factor(rope_type) || rope_type is Proportional
}

/// The algorithm extrapolates from a trained context that the mapping must state.
pub(crate) open spec fn needs_original(rope_type: RopeType) -> bool {
    rope_type is Yarn || rope_type is LongRope || rope_type is Llama3
}

/// `pairs` pairs rotate, and a present table lacks one usable factor for each of them.
pub(crate) open spec fn table_misses_pairs(
    facts: ParameterFacts,
    table: FactorTable,
    pairs: usize,
) -> bool {
    &&& rotated(facts) is Some
    &&& pairs == rotated(facts)->Some_0 / 2
    &&& !(table is Absent)
    &&& table != FactorTable::Present { entries: pairs, representable: true }
}

/// Whether the mapping violates the rule that `fault` names; each rule stands on its own.
pub(crate) open spec fn violates(facts: ParameterFacts, fault: ParameterFault) -> bool {
    let algorithm = facts.rope_type;
    match fault {
        ParameterFault::ZeroHead => facts.head_dim == 0,
        ParameterFault::Theta => !facts.theta,
        ParameterFault::PartialFactor => !facts.partial_factor,
        ParameterFault::Selection => {
            !(algorithm is Proportional) && match facts.selected {
                Some(width) => width < 2 || width > facts.head_dim,
                None => true,
            }
        },
        ParameterFault::OddHead => match rotated(facts) {
            Some(width) => width % 2 != 0 && width == facts.head_dim,
            None => false,
        },
        ParameterFault::OddPrefix => match rotated(facts) {
            Some(width) => width % 2 != 0 && width != facts.head_dim,
            None => false,
        },
        ParameterFault::Sections(MropeSectionFault::EmptyOrZero) => match facts.sections {
            Some(sections) => {
                sections@.len() == 0
                    || exists|index: int| 0 <= index < sections@.len() && #[trigger] sections@[index] == 0
            },
            None => false,
        },
        ParameterFault::Sections(MropeSectionFault::WidthMismatch) => {
            match (facts.sections, rotated(facts)) {
                (Some(sections), Some(width)) => {
                    2 * prefix_sum(sections@, sections@.len() as int) != width
                },
                _ => false,
            }
        },
        ParameterFault::MissingFactor => needs_factor(algorithm) && facts.factor is Absent,
        ParameterFault::Factor => checks_factor(algorithm) && facts.factor is Rejected,
        ParameterFault::MissingOriginal => needs_original(algorithm) && facts.original is None,
        ParameterFault::Original => needs_original(algorithm) && match facts.original {
            Some(original) => original == 0 || original > facts.max_position_embeddings,
            None => false,
        },
        ParameterFault::BetaFast => algorithm is Yarn && !facts.beta_fast,
        ParameterFault::BetaSlow => algorithm is Yarn && !facts.beta_slow,
        ParameterFault::BetaOrder => algorithm is Yarn && !facts.beta_order,
        ParameterFault::MissingShortTable => algorithm is LongRope && facts.short_table is Absent,
        ParameterFault::ShortTable { pairs } => {
            algorithm is LongRope && table_misses_pairs(facts, facts.short_table, pairs)
        },
        ParameterFault::MissingLongTable => algorithm is LongRope && facts.long_table is Absent,
        ParameterFault::LongTable { pairs } => {
            algorithm is LongRope && table_misses_pairs(facts, facts.long_table, pairs)
        },
        ParameterFault::MissingLowBand => algorithm is Llama3 && facts.low_band is Absent,
        ParameterFault::MissingHighBand => algorithm is Llama3 && facts.high_band is Absent,
        ParameterFault::LowBand => algorithm is Llama3 && facts.low_band is Rejected,
        ParameterFault::HighBand => algorithm is Llama3 && facts.high_band is Rejected,
        ParameterFault::BandOrder => algorithm is Llama3 && !facts.band_order,
    }
}

/// Position of a rule in the check order.
pub(crate) open spec fn fault_rank(fault: ParameterFault) -> int {
    match fault {
        ParameterFault::ZeroHead => 0,
        ParameterFault::Theta => 1,
        ParameterFault::PartialFactor => 2,
        ParameterFault::Selection => 3,
        ParameterFault::OddHead => 4,
        ParameterFault::OddPrefix => 5,
        ParameterFault::Sections(MropeSectionFault::EmptyOrZero) => 6,
        ParameterFault::Sections(MropeSectionFault::WidthMismatch) => 7,
        ParameterFault::MissingFactor => 8,
        ParameterFault::Factor => 9,
        ParameterFault::MissingOriginal => 10,
        ParameterFault::Original => 11,
        ParameterFault::BetaFast => 12,
        ParameterFault::BetaSlow => 13,
        ParameterFault::BetaOrder => 14,
        ParameterFault::MissingShortTable => 15,
        ParameterFault::ShortTable { .. } => 16,
        ParameterFault::MissingLongTable => 17,
        ParameterFault::LongTable { .. } => 18,
        ParameterFault::MissingLowBand => 19,
        ParameterFault::MissingHighBand => 20,
        ParameterFault::LowBand => 21,
        ParameterFault::HighBand => 22,
        ParameterFault::BandOrder => 23,
    }
}

/// No rule before position `rank` is violated.
pub(crate) open spec fn passes_before(facts: ParameterFacts, rank: int) -> bool {
    forall|fault: ParameterFault| fault_rank(fault) < rank ==> !#[trigger] violates(facts, fault)
}

/// `fault` is the first violated rule.
pub(crate) open spec fn first_fault(facts: ParameterFacts, fault: ParameterFault) -> bool {
    violates(facts, fault) && passes_before(facts, fault_rank(fault))
}

/// No rule is violated.
pub(crate) open spec fn faultless(facts: ParameterFacts) -> bool {
    forall|fault: ParameterFault| !#[trigger] violates(facts, fault)
}

/// What the code after validation relies on for a mapping that rotates `width` channels.
///
/// The width is even, holds at least one pair, and fits the head; multimodal
/// sections, when present, cover its pairs; each LongRoPE table has one factor
/// per pair; and the trained context that YaRN, LongRoPE, and Llama 3 state is
/// positive and at most `max_position_embeddings`, so no context extension is
/// below one.
pub(crate) open spec fn describes_rotation(facts: ParameterFacts, width: usize) -> bool {
    &&& 2 <= width <= facts.head_dim
    &&& width % 2 == 0
    &&& (facts.rope_type is Proportional ==> width == facts.head_dim)
    &&& facts.sections is Some ==> {
        let sections = facts.sections->Some_0@;
        &&& sections.len() > 0
        &&& 2 * prefix_sum(sections, sections.len() as int) == width
    }
    &&& facts.rope_type is LongRope ==> {
        &&& facts.short_table == FactorTable::Present { entries: (width / 2) as usize, representable: true }
        &&& facts.long_table == facts.short_table
    }
    &&& needs_original(facts.rope_type) ==> {
        &&& facts.original is Some
        &&& 1 <= facts.original->Some_0 <= facts.max_position_embeddings
    }
}

/// Every mapping without a fault describes a rotation.
pub(crate) proof fn lemma_faultless_parameters_describe_a_rotation(facts: ParameterFacts, width: usize)
    requires
        faultless(facts),
        rotated(facts) == Some(width),
    ensures
        describes_rotation(facts, width),
{
    assert(!violates(facts, ParameterFault::ZeroHead));
    assert(!violates(facts, ParameterFault::Selection));
    assert(!violates(facts, ParameterFault::OddHead));
    assert(!violates(facts, ParameterFault::OddPrefix));
    assert(!violates(facts, ParameterFault::Sections(MropeSectionFault::EmptyOrZero)));
    assert(!violates(facts, ParameterFault::Sections(MropeSectionFault::WidthMismatch)));
    assert(!violates(facts, ParameterFault::MissingOriginal));
    assert(!violates(facts, ParameterFault::Original));
    assert(!violates(facts, ParameterFault::MissingShortTable));
    assert(!violates(facts, ParameterFault::ShortTable { pairs: (width / 2) as usize }));
    assert(!violates(facts, ParameterFault::MissingLongTable));
    assert(!violates(facts, ParameterFault::LongTable { pairs: (width / 2) as usize }));
}

} // verus!

/// Checks one LongRoPE table against the `pairs` rotated pairs.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(usable =>
    ensures
        usable == (table == FactorTable::Present { entries: pairs, representable: true }),
))]
fn table_is_usable(table: FactorTable, pairs: usize) -> bool {
    match table {
        FactorTable::Absent => false,
        FactorTable::Present {
            entries,
            representable,
        } => representable && entries == pairs,
    }
}

/// Returns the rotated channels of a mapping, or the first rule that it violates.
///
/// Verified: a width is returned exactly when no rule is violated; it is the
/// whole head for proportional RoPE and otherwise what the partial factor
/// selects, and it satisfies `describes_rotation`. A fault is the first
/// violated rule in the order of [`ParameterFault`].
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        match result {
            Ok(width) => {
                &&& faultless(facts)
                &&& rotated(facts) == Some(width)
                &&& describes_rotation(facts, width)
            },
            Err(fault) => first_fault(facts, fault),
        },
))]
pub(crate) fn rotary_width(facts: ParameterFacts<'_>) -> Result<usize, ParameterFault> {
    if facts.head_dim == 0 {
        return Err(ParameterFault::ZeroHead);
    }
    if !facts.theta {
        return Err(ParameterFault::Theta);
    }
    if !facts.partial_factor {
        return Err(ParameterFault::PartialFactor);
    }
    let width = match (facts.rope_type, facts.selected) {
        (RopeType::Proportional, _) => facts.head_dim,
        (_, Some(selected)) if selected >= 2 && selected <= facts.head_dim => selected,
        _ => return Err(ParameterFault::Selection),
    };
    if !width.is_multiple_of(2) {
        return Err(if width == facts.head_dim {
            ParameterFault::OddHead
        } else {
            ParameterFault::OddPrefix
        });
    }
    let section_fault = match facts.sections {
        Some(sections) => mrope_section_fault(sections, width),
        None => None,
    };
    if let Some(fault) = section_fault {
        return Err(ParameterFault::Sections(fault));
    }
    if let Some(fault) = algorithm_fault(facts, width / 2) {
        return Err(fault);
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_faultless_parameters_describe_a_rotation(facts, width);
    }
    Ok(width)
}

/// Returns the first violated rule among those that belong to the selected algorithm.
///
/// `pairs` is the number of rotated pairs, one per LongRoPE factor.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    requires
        rotated(facts) is Some,
        pairs == rotated(facts)->Some_0 / 2,
        passes_before(facts, 8),
    ensures
        match fault {
            None => faultless(facts),
            Some(fault) => first_fault(facts, fault),
        },
))]
fn algorithm_fault(facts: ParameterFacts<'_>, pairs: usize) -> Option<ParameterFault> {
    let (needed, checked) = match facts.rope_type {
        RopeType::Default | RopeType::LongRope => (false, false),
        RopeType::Proportional => (false, true),
        _ => (true, true),
    };
    match facts.factor {
        Scalar::Absent if needed => return Some(ParameterFault::MissingFactor),
        Scalar::Rejected if checked => return Some(ParameterFault::Factor),
        _ => {}
    }
    if matches!(
        facts.rope_type,
        RopeType::Yarn | RopeType::LongRope | RopeType::Llama3
    ) {
        match facts.original {
            None => return Some(ParameterFault::MissingOriginal),
            Some(original) => {
                if !original_context_fits(original, facts.max_position_embeddings) {
                    return Some(ParameterFault::Original);
                }
            }
        }
    }
    match facts.rope_type {
        RopeType::Yarn => {
            if !facts.beta_fast {
                Some(ParameterFault::BetaFast)
            } else if !facts.beta_slow {
                Some(ParameterFault::BetaSlow)
            } else if !facts.beta_order {
                Some(ParameterFault::BetaOrder)
            } else {
                None
            }
        }
        RopeType::LongRope => {
            if matches!(facts.short_table, FactorTable::Absent) {
                Some(ParameterFault::MissingShortTable)
            } else if !table_is_usable(facts.short_table, pairs) {
                Some(ParameterFault::ShortTable { pairs })
            } else if matches!(facts.long_table, FactorTable::Absent) {
                Some(ParameterFault::MissingLongTable)
            } else if !table_is_usable(facts.long_table, pairs) {
                Some(ParameterFault::LongTable { pairs })
            } else {
                None
            }
        }
        RopeType::Llama3 => match (facts.low_band, facts.high_band) {
            (Scalar::Absent, _) => Some(ParameterFault::MissingLowBand),
            (_, Scalar::Absent) => Some(ParameterFault::MissingHighBand),
            (Scalar::Rejected, _) => Some(ParameterFault::LowBand),
            (_, Scalar::Rejected) => Some(ParameterFault::HighBand),
            _ if !facts.band_order => Some(ParameterFault::BandOrder),
            _ => None,
        },
        _ => None,
    }
}

// The shape of a serialized mapping.

/// What a JSON object under `rope_parameters` holds.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MappingShape {
    /// The fields of one mapping for every layer.
    Uniform,
    /// One mapping per layer type.
    ByLayerType,
    /// Both, which means nothing.
    Mixed,
}

/// Returns what an object with `entries` values holds, of which `objects` are objects.
///
/// No field of a mapping holds an object, so a layer type is recognized by its
/// value alone.
///
/// Verified: one mapping per layer type exactly when there is an entry and all
/// are objects; one shared mapping exactly when none is, an empty object
/// included; a mixture otherwise.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(shape =>
    requires
        objects <= entries,
    ensures
        shape is ByLayerType == (entries > 0 && objects == entries),
        shape is Uniform == (objects == 0),
        shape is Mixed == (0 < objects && objects < entries),
))]
pub(crate) fn mapping_shape(entries: usize, objects: usize) -> MappingShape {
    if objects == 0 {
        MappingShape::Uniform
    } else if objects == entries {
        MappingShape::ByLayerType
    } else {
        MappingShape::Mixed
    }
}

#[cfg(test)]
#[path = "rules_tests.rs"]
mod tests;
