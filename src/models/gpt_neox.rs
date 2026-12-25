//! GPT-NeoX/Pythia transformer graphs for activation experiments.
//!
//! Pythia uses affine LayerNorm, a dense GELU MLP, partial split-half RoPE,
//! and parallel attention/MLP residual branches. Parameters remain ordinary
//! Burn modules; this stateless implementation has no autoregressive cache.
//! The initial checkpoint target is `EleutherAI/pythia-160m-deduped-v0`.
//!
//! Execution is deterministic: source dropout settings are not represented by
//! this configuration or applied to the graph. Autodiff can optimize its
//! floating parameters, but does not enable the source model's training-time
//! regularization. Compose any stochastic training operations explicitly.
//!
//! With residual width `d`, each head has width `d / num_attention_heads`.
//! Only the configured even prefix of each Q/K head receives split-half RoPE;
//! unrotated channels remain unchanged. Parallel residual mode computes both
//! branches from separately normalized copies of the same residual, while sequential
//! mode normalizes the attention-updated residual before its MLP. Exact GELU is
//! required; this graph does not infer activations or rotary choices from weights.
//! The historical Pythia checkpoint and reference equations are pinned in
//! `examples/mechanistic/tuned_lens/README.md`.
//!
//! # Rotary settings
//!
//! A file can state the rotated fraction `p` and the base `theta` in two places:
//!
//! | value | nested in `rope_parameters` | legacy key | when neither states it |
//! | --- | --- | --- | --- |
//! | `p` | `partial_rotary_factor` | `rotary_pct` | [`GPT_NEOX_DEFAULT_ROTARY_PCT`], 0.25 |
//! | `theta` | `rope_theta` | `rotary_emb_base` | [`DEFAULT_ROPE_THETA`], 10,000 |
//!
//! Transformers 4.x writes the legacy keys and calls the mapping `rope_scaling`;
//! 5.x writes only the nested mapping. The nested value is used first, then the
//! legacy key, then the default, and two stated values that disagree are an
//! error. A context-extension algorithm (`rope_type` and its fields) exists only
//! in the mapping, except that its pretraining context may instead be a
//! top-level `original_max_position_embeddings`. [`GptNeoXConfig::rope_config`]
//! resolves all of them through the shared
//! [`rope`](crate::models::config::rope) translator, which also rejects a nested
//! field that its algorithm does not read.
//!
//! This is the order of Transformers 5.5.0 to 5.8.0, the newest release
//! compared. Releases 5.0.0 to 5.4.0 differ in one way: on loading they replace
//! the nested fraction with `rotary_pct`, or with 0.25 when that key is absent.
//! Because they save only the nested mapping, they reload their own file for a
//! `p = 1` model with `p = 0.25`, and saving once more writes the wrong fraction
//! into the file. This crate uses the fraction the file states.
//!
//! A file can hold the mapping under both names: when Transformers 4.57 saves a
//! 5.x file again, it keeps the `rope_parameters` that it does not read and adds
//! `"rope_scaling": null`. A `null` or empty mapping gives way to the other name.
//! Transformers 5.0.0 to 5.8.0 do the same with `rope_scaling or rope_parameters`,
//! and if both state settings they use `rope_scaling` without a warning. This
//! crate requires the two to be equal.
//!
//! Dynamic NTK scaling is accepted but has no effect, as in the Llama family:
//! it changes the base only for a pass longer than `max_position_embeddings`,
//! and such positions are refused.
//!
//! [`GptNeoXForCausalLm`] owns its vocabulary head, so it follows the crate's
//! `…ForCausalLm` naming (`…Model` names headless backbones elsewhere); the
//! pre-release alias `GptNeoXModel` was removed. It implements
//! [`crate::architecture::HookedModel`] and
//! [`crate::architecture::StagedModel`], so generic activation caches and
//! residual patching run on it unchanged. Random initialization follows
//! Hugging Face ([`GptNeoXConfig::init_policy`]).

use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _, ser::Error as _};
use serde_json::{Map, Value};

use crate::{
    Error, Result,
    initialization::{InitPolicy, ParameterInit},
    models::{
        config::{
            ConfigError, DEFAULT_ROPE_THETA, ModelConfig, PartialRotary, RopeContext,
            RopeParameters, Validate, layer_count, model_type, positive_finite,
        },
        gpt2::extents::{first_invalid_extent, product_fits},
    },
    position::RopeConfig,
};

mod adapter;
mod model;
pub use model::{GptNeoXForCausalLm, GptNeoXLayer};
mod load;
mod widths;
pub use load::{GptNeoXCheckpointContract, GptNeoXCheckpointLoadError, GptNeoXLoadError};

/// Family label attached to configuration errors.
const FAMILY: &str = "gpt_neox";

/// Fraction of each head that GPT-NeoX rotates when a file states none.
///
/// Transformers uses the same value, as the default of its `rotary_pct` argument
/// in 4.x and as `kwargs.pop("rotary_pct", 0.25)` in 5.x (compared from 4.28.1
/// to 5.8.0). The shared translator's own default is one, so this family
/// supplies its value.
pub const GPT_NEOX_DEFAULT_ROTARY_PCT: f64 = 0.25;

// Source topology, rotary dimensions, and allocation preflight.

/// Serialized GPT-NeoX topology. Defaults match Pythia-160M.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GptNeoXConfig {
    /// Hugging Face architecture discriminator.
    pub model_type: String,
    /// Number of embedding and vocabulary-projection rows.
    pub vocab_size: usize,
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Number of decoder blocks.
    pub num_hidden_layers: usize,
    /// Equal numbers of query, key, and value heads.
    pub num_attention_heads: usize,
    /// Dense feed-forward intermediate width.
    pub intermediate_size: usize,
    /// Maximum stateless sequence length and position index plus one.
    pub max_position_embeddings: usize,
    /// Nested rotary settings; `rope_scaling`, the Transformers 4.x name, is accepted too.
    ///
    /// `None` (absent or `null`) means unscaled RoPE from the two legacy keys.
    /// A file that states different settings under the two names is an error.
    /// See the module's "Rotary settings" section for how all sources combine.
    // `flatten` hands the reader every key that no other field takes, so it sees both names.
    #[serde(
        flatten,
        deserialize_with = "read_rope_mapping",
        serialize_with = "write_rope_mapping",
        skip_serializing_if = "Option::is_none"
    )]
    pub rope_parameters: Option<RopeParameters>,
    /// Legacy fraction of each head rotated; the resulting dimension must be even.
    ///
    /// `None` means the source does not state it. The nested
    /// `partial_rotary_factor` then applies, or [`GPT_NEOX_DEFAULT_ROTARY_PCT`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rotary_pct: Option<f64>,
    /// Legacy rotary inverse-frequency base.
    ///
    /// `None` means the source does not state it. The nested `rope_theta` then
    /// applies, or [`DEFAULT_ROPE_THETA`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rotary_emb_base: Option<f64>,
    /// Top-level copy of the base; when present it must equal the base in use.
    ///
    /// This is not a setting. Transformers 4.45 to 4.57 write it as a copy of
    /// `rotary_emb_base` and replace it with that key's value on loading; 5.2.0
    /// ignores it for this family. It is kept so that validation rejects a
    /// contradicting value instead of ignoring it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f64>,
    /// Top-level copy of the rotated fraction; when present it must equal the fraction in use.
    ///
    /// Written like [`Self::rope_theta`], and not a setting either. A
    /// contradicting value has no single meaning in Transformers 5.2.0, which
    /// ignores it for unscaled RoPE but applies it, over the nested fraction,
    /// to a scaled one. It can also show that a 5.0 to 5.4 release overwrote
    /// the nested fraction (see the module documentation).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partial_rotary_factor: Option<f64>,
    /// Pretraining context of a scaled model, when stated beside the mapping.
    ///
    /// Transformers reads this key, or the nested one of the same name, for
    /// `yarn`, `longrope`, and `llama3`; LongRoPE changes its frequency table
    /// there. When neither is stated, `max_position_embeddings` applies. Two
    /// different values are an error, and unscaled RoPE does not read it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub original_max_position_embeddings: Option<usize>,
    /// Positive LayerNorm variance stabilizer.
    pub layer_norm_eps: f64,
    /// Supported nonlinearity: exact `gelu`.
    pub hidden_act: String,
    /// Whether attention and MLP read separate normalizations of the same input.
    pub use_parallel_residual: bool,
    /// This implementation requires independent embedding and vocabulary weights.
    pub tie_word_embeddings: bool,
    /// Standard deviation for newly initialized weight matrices.
    pub initializer_range: f64,
}

impl Default for GptNeoXConfig {
    /// Describes Pythia-160M with parallel residual branches and one-quarter-head rotary encoding.
    ///
    /// The rotary settings are left unstated, which selects the family defaults:
    /// a preset value would look exactly like one the file states, and would
    /// then contradict a nested mapping that says otherwise.
    fn default() -> Self {
        Self {
            model_type: "gpt_neox".into(),
            vocab_size: 50_304,
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 3072,
            max_position_embeddings: 2048,
            rope_parameters: None,
            rotary_pct: None,
            rotary_emb_base: None,
            rope_theta: None,
            partial_rotary_factor: None,
            original_max_position_embeddings: None,
            layer_norm_eps: 1e-5,
            hidden_act: "gelu".into(),
            use_parallel_residual: true,
            tie_word_embeddings: false,
            initializer_range: 0.02,
        }
    }
}

impl GptNeoXConfig {
    /// Checks supported mathematical choices and dimensions before allocation.
    ///
    /// The same checks as [`Validate::validate`], reported as a crate error at
    /// `gpt_neox.<field>`.
    pub fn validate(&self) -> Result<()> {
        Validate::validate(self).map_err(Error::from)
    }

    /// GPT-NeoX's random-initialization scheme as an explicit, auditable policy.
    ///
    /// Following Hugging Face `GPTNeoXPreTrainedModel._init_weights`: the
    /// input embedding and every linear weight (including the untied
    /// vocabulary projection) draw `N(0, initializer_range^2)` and projection
    /// biases are zero. GPT-NeoX applies no depth scaling.
    /// [`GptNeoXForCausalLm::init`] constructs parameters lazily with exactly
    /// these distributions, and builds every LayerNorm with scale one and
    /// shift zero as Hugging Face does.
    ///
    /// The policy itself covers embeddings, projections, and projection biases
    /// only, so it applies to any module rooted anywhere: a LayerNorm's scale
    /// and shift both have the role
    /// [`ParameterRole::Other`](crate::initialization::ParameterRole::Other),
    /// so no role rule can set the scale to one and the shift to zero, and the
    /// policy keeps them. Applying it to a trained or edited model therefore
    /// re-samples the embeddings and projections and zeroes the biases but
    /// leaves the LayerNorm parameters as they are. [`Self::reinit_policy`]
    /// adds the per-path [`ParameterInit::Ones`] and [`ParameterInit::Zeros`]
    /// overrides that complete a Hugging Face-style re-initialization.
    #[must_use]
    pub fn init_policy(&self) -> InitPolicy {
        InitPolicy::normal(self.initializer_range)
    }

    /// [`Self::init_policy`] plus LayerNorm resets: Hugging Face's complete `_init_weights`.
    ///
    /// Hugging Face also sets every LayerNorm scale to one and shift to zero.
    /// This policy adds one path override per parameter for the input and
    /// post-attention norms of all `num_hidden_layers` blocks and for the
    /// final norm: [`ParameterInit::Ones`] for each scale (`gamma`) and
    /// [`ParameterInit::Zeros`] for each shift (`beta`). The paths are rooted
    /// at [`GptNeoXForCausalLm`] (`layers.{l}.input_layernorm.gamma`, ...),
    /// so apply it to that type; [`InitPolicy::apply`] rejects it, unchanged,
    /// for a module where those paths do not exist.
    #[must_use]
    pub fn reinit_policy(&self) -> InitPolicy {
        let norms = (0..self.num_hidden_layers)
            .flat_map(|layer| {
                ["input_layernorm", "post_attention_layernorm"]
                    .map(|norm| format!("layers.{layer}.{norm}"))
            })
            .chain(["final_layer_norm".to_owned()]);
        norms.fold(self.init_policy(), |policy, norm| {
            policy
                .with_override(format!("{norm}.gamma"), ParameterInit::Ones)
                .with_override(format!("{norm}.beta"), ParameterInit::Zeros)
        })
    }

    /// Returns the width of one attention head after validation.
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    /// Translates the rotary settings into the executable form for the configured head width.
    ///
    /// The result holds the resolved base, rotated width, and scaling; the
    /// module's "Rotary settings" section gives the sources and their order.
    ///
    /// # Errors
    ///
    /// Returns a configuration error at `gpt_neox.rope.<field>` (or
    /// `gpt_neox.head_dim`) for a missing, out-of-range, conflicting, or unused
    /// setting. [`Self::validate`] reports the same failures at the JSON key
    /// that supplied the value.
    pub fn rope_config(&self) -> Result<RopeConfig> {
        self.rope_config_for_width(self.head_dim())
    }

    /// Translates the rotary settings for heads of `head_dim` channels.
    ///
    /// This is the one place the family reads them. Validation passes the
    /// configured width; a forward pass passes each layer's actual width, which
    /// replacing its attention can change. The fraction applies to the width
    /// given, so `p · head_dim` leading channels rotate and must be even.
    fn rope_config_for_width(&self, head_dim: usize) -> Result<RopeConfig> {
        self.rope_parameters
            .clone()
            .unwrap_or_default()
            .to_rope_config(
                &RopeContext::new(FAMILY, head_dim, self.max_position_embeddings)
                    .with_rope_theta(self.rotary_emb_base)
                    .with_partial_rotary_factor(self.legacy_rotary_pct())
                    .with_original_max_position_embeddings(self.original_max_position_embeddings)
                    .with_partial_rotary(PartialRotary::Prefix),
            )
    }

    /// Returns the fraction the translator should see beside the nested mapping.
    ///
    /// The family default fills only a gap left by *both* sources, as
    /// `setdefault` does in the reference. Next to a nested fraction an absent
    /// `rotary_pct` stays absent, so 0.25 never counts as a second, disagreeing
    /// statement.
    fn legacy_rotary_pct(&self) -> Option<f64> {
        self.rotary_pct.or_else(|| {
            self.nested_rotary_pct()
                .is_none()
                .then_some(GPT_NEOX_DEFAULT_ROTARY_PCT)
        })
    }

    /// Returns the fraction stated inside `rope_parameters`.
    fn nested_rotary_pct(&self) -> Option<f64> {
        self.rope_parameters
            .as_ref()
            .and_then(|rope| rope.partial_rotary_factor)
    }

    /// Returns the base stated inside `rope_parameters`.
    fn nested_rope_theta(&self) -> Option<f64> {
        self.rope_parameters
            .as_ref()
            .and_then(|rope| rope.rope_theta)
    }

    /// Returns the pretraining context stated inside `rope_parameters`.
    fn nested_original_context(&self) -> Option<usize> {
        self.rope_parameters
            .as_ref()
            .and_then(|rope| rope.original_max_position_embeddings)
    }

    /// Names the JSON key that supplied the value a rotary error is about.
    ///
    /// The shared translator names a value by its place in the nested mapping,
    /// and reports a width problem at `head_dim` when the whole head rotates. A
    /// fraction, base, or pretraining context that the mapping does not state
    /// came from its top-level key, so its error belongs there. Every other
    /// error, including a disagreement between two places, belongs to
    /// `rope_parameters`.
    fn rope_error_field(&self, error: &Error) -> &'static str {
        let Error::Configuration { field, .. } = error else {
            return "rope_parameters";
        };
        match field.as_str() {
            "gpt_neox.rope.partial_rotary_factor" | "gpt_neox.head_dim"
                if self.nested_rotary_pct().is_none() =>
            {
                "rotary_pct"
            }
            "gpt_neox.rope.rope_theta" if self.nested_rope_theta().is_none() => "rotary_emb_base",
            "gpt_neox.rope.original_max_position_embeddings"
                if self.nested_original_context().is_none() =>
            {
                "original_max_position_embeddings"
            }
            _ => "rope_parameters",
        }
    }

    /// Rejects a top-level copy that contradicts the base or fraction in use.
    ///
    /// Call after [`Self::rope_config`] succeeded: the nested and legacy values
    /// then agree wherever both exist, so either one is the value in use.
    fn validate_rope_copies(&self) -> std::result::Result<(), ConfigError> {
        let theta = self.nested_rope_theta().or(self.rotary_emb_base);
        let fraction = self.nested_rotary_pct().or(self.rotary_pct);
        for (field, copy, used, sources) in [
            (
                "rope_theta",
                self.rope_theta,
                theta.unwrap_or(DEFAULT_ROPE_THETA),
                "rope_parameters.rope_theta or rotary_emb_base",
            ),
            (
                "partial_rotary_factor",
                self.partial_rotary_factor,
                fraction.unwrap_or(GPT_NEOX_DEFAULT_ROTARY_PCT),
                "rope_parameters.partial_rotary_factor or rotary_pct",
            ),
        ] {
            if let Some(copy) = copy
                && copy != used
            {
                return Err(ConfigError::new(
                    FAMILY,
                    field,
                    format!(
                        "is {copy}, but GPT-NeoX reads this setting from {sources}, which gives {used}; correct the one that is wrong"
                    ),
                ));
            }
        }
        Ok(())
    }
}

// The rotary mapping in JSON.

/// The rotary mapping under each name that a file can give it.
///
/// Serde's `alias` would read both names into one slot and refuse a file that
/// holds both as a duplicate field, even when one of them is `null`.
#[derive(Deserialize)]
struct RopeMappingNames {
    /// Keys under the Transformers 5.x name.
    rope_parameters: Option<Map<String, Value>>,
    /// Keys under the Transformers 4.x name.
    rope_scaling: Option<Map<String, Value>>,
}

/// Reads the rotary mapping from whichever of its two names states it.
///
/// An absent, `null`, or empty mapping gives way to the other name. Two mappings
/// that both state something must be equal, because Transformers would silently
/// use only one of them. An empty mapping alone means default RoPE.
fn read_rope_mapping<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<RopeParameters>, D::Error> {
    let RopeMappingNames {
        rope_parameters,
        rope_scaling,
    } = RopeMappingNames::deserialize(deserializer)?;
    let present = rope_parameters.is_some() || rope_scaling.is_some();
    let stated = |mapping: Option<Map<String, Value>>| {
        mapping
            .filter(|keys| !keys.is_empty())
            .map(|keys| RopeParameters::deserialize(Value::Object(keys)))
            .transpose()
            .map_err(D::Error::custom)
    };
    match (stated(rope_parameters)?, stated(rope_scaling)?) {
        (Some(current), Some(legacy)) if current != legacy => Err(D::Error::custom(
            "rope_parameters and rope_scaling are two names for the same rotary settings, but they state different ones; remove the wrong one (Transformers would use rope_scaling)",
        )),
        (None, None) => Ok(present.then(RopeParameters::default)),
        (current, legacy) => Ok(current.or(legacy)),
    }
}

/// Writes the rotary mapping as `rope_parameters`, with only the keys it states.
///
/// [`RopeParameters`] writes an absent value as `null`. Transformers fills
/// missing keys with `dict.setdefault`, which keeps an existing `None`: a
/// `"rope_theta": null` would discard `rotary_emb_base` and then fail when the
/// model computes its frequencies.
fn write_rope_mapping<S: Serializer>(
    parameters: &Option<RopeParameters>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    let mut mapping = serde_json::to_value(parameters).map_err(S::Error::custom)?;
    if let Some(keys) = mapping.as_object_mut() {
        keys.retain(|_, value| !value.is_null());
    }
    serializer.collect_map([("rope_parameters", mapping)])
}

impl Validate for GptNeoXConfig {
    /// Checks dimensions, head divisibility, numerics, activation, tying, and rotary settings.
    fn validate(&self) -> std::result::Result<(), ConfigError> {
        model_type(FAMILY, &self.model_type, &["gpt_neox"])?;
        let fields = [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("intermediate_size", self.intermediate_size),
            ("max_position_embeddings", self.max_position_embeddings),
        ];
        if let Some(position) = first_invalid_extent(&fields.map(|(_, value)| value)) {
            return Err(ConfigError::new(
                FAMILY,
                fields[position].0,
                "must be nonzero and fit a signed 32-bit tensor index",
            ));
        }
        layer_count(FAMILY, "num_hidden_layers", self.num_hidden_layers)?;
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(ConfigError::new(
                FAMILY,
                "hidden_size",
                "must be divisible by num_attention_heads",
            ));
        }
        positive_finite(FAMILY, "layer_norm_eps", self.layer_norm_eps)?;
        positive_finite(FAMILY, "initializer_range", self.initializer_range)?;
        if self.hidden_act != "gelu" {
            return Err(ConfigError::new(
                FAMILY,
                "hidden_act",
                "this recipe requires exact gelu",
            ));
        }
        if self.tie_word_embeddings {
            return Err(ConfigError::new(
                FAMILY,
                "tie_word_embeddings",
                "tied GPT-NeoX embeddings are not implemented",
            ));
        }
        if !product_fits(&[self.hidden_size, self.vocab_size])
            || !product_fits(&[self.hidden_size, self.intermediate_size])
            || !product_fits(&[self.hidden_size, self.hidden_size, 3])
        {
            return Err(ConfigError::new(
                FAMILY,
                "hidden_size",
                "parameter dimensions overflow usize",
            ));
        }
        self.rope_config().map_err(|error| {
            ConfigError::new(FAMILY, self.rope_error_field(&error), error.to_string())
        })?;
        self.validate_rope_copies()
    }
}

impl ModelConfig for GptNeoXConfig {
    /// Family label used by generic configuration dispatch and diagnostics.
    const FAMILY: &'static str = FAMILY;
    /// Serialized model discriminators supported by this GPT-NeoX schema.
    const MODEL_TYPES: &'static [&'static str] = &["gpt_neox"];
}

#[cfg(test)]
mod rope_tests;
#[cfg(test)]
mod tests;
