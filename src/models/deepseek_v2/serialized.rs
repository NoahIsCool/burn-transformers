//! The literal `config.json` of a DeepSeek model, before defaults.
//!
//! An absent key takes the default that belongs to the file's own
//! `model_type`: [`DeepseekV2Config::default`] for `deepseek_v2` and
//! [`DeepseekV2Config::deepseek_v3`] for `deepseek_v3`. The two disagree about
//! how experts are scored, selected, and weighted. A `deepseek_v3` file saved
//! by Transformers states neither its scores nor its selection method, so the
//! defaults of the other generation would run a different model without any
//! error.
//!
//! In a `deepseek_v2` file, three absent keys mean "none" and not the V2-Lite
//! preset: `n_group`, `topk_group`, and the RoPE mapping. A group-limited file
//! without its groups must be refused, and a file that never asked for `YaRN`
//! must not run with it.
//!
//! # Settings that a file can state twice
//!
//! Three keys have a second name, and a file may contain both ([`either`]).
//! Four more keys repeat what other keys already say. The V3 class of
//! Transformers takes them and DeepSeek's code does not, so a V3 file is
//! refused if they say something else ([`Restated`]).

use core::fmt::Display;

use serde::{Deserialize, Deserializer};

use super::{DeepseekScoringFunction, DeepseekTopKMethod, DeepseekV2Config, V3};
use crate::models::config::{RopeParameters, RopeType, TokenIds};

/// What a file says about one key: a value, or nothing.
///
/// A stated `null` is read as a value of `T`. It is `None` for a key that may
/// be null and an error for a plain number, never the default.
struct Stated<T>(
    /// The value, or `None` when the file lacks the key.
    Option<T>,
);

impl<T> Default for Stated<T> {
    /// Returns the state of an absent key.
    fn default() -> Self {
        Self(None)
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Stated<T> {
    /// Reads the value of a present key.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        T::deserialize(deserializer).map(|value| Self(Some(value)))
    }
}

impl<T> Stated<T> {
    /// Returns the stated value, or `default` for an absent key.
    fn or(self, default: T) -> T {
        self.0.unwrap_or(default)
    }
}

impl<T: Default> Stated<Option<T>> {
    /// Returns the stated value, or `default` for an absent key. A `null` means zero or false.
    fn or_none(self, default: T) -> T {
        self.0.map_or(default, Option::unwrap_or_default)
    }
}

/// Joins what a file says under the two names of one key.
///
/// Transformers knows some keys under a second name, and a file that was saved
/// again can contain both. A value wins over a `null`. Two values must be equal,
/// because nothing in the file tells which of them is right.
///
/// # Errors
///
/// Names both keys if their values differ.
fn either<T: PartialEq>(
    (name, value): (&str, Stated<Option<T>>),
    (second_name, second): (&str, Stated<Option<T>>),
) -> Result<Stated<Option<T>>, String> {
    match (value.0, second.0) {
        (Some(Some(value)), Some(Some(second))) if value != second => Err(format!(
            "`{name}` and `{second_name}` are two names of one setting, but they state different \
             values; remove the wrong one"
        )),
        (Some(Some(value)), _) | (_, Some(Some(value))) => Ok(Stated(Some(Some(value)))),
        (None, None) => Ok(Stated(None)),
        _ => Ok(Stated(Some(None))),
    }
}

/// What a file says a second time, in keys that the configuration does not keep.
///
/// Transformers derives these four values itself, but a stated key wins.
/// DeepSeek's code never reads them. A `null` says nothing.
struct Restated {
    /// Whether `rope_theta` is stated as `null`, which the configuration cannot tell from an absent key.
    null_rope_theta: bool,
    /// Width of the rotary part of a head.
    head_dim: Option<usize>,
    /// Width of a query head.
    qk_head_dim: Option<usize>,
    /// Part of `head_dim` that turns under a scaled RoPE.
    partial_rotary_factor: Option<f64>,
    /// Trained context of `YaRN`.
    original_max_position_embeddings: Option<usize>,
}

impl Restated {
    /// Checks that a V3 file says nothing here that contradicts `config`.
    ///
    /// # Errors
    ///
    /// Names the first contradicting key.
    fn check(&self, config: &DeepseekV2Config) -> Result<(), String> {
        let rope = config.rope_scaling.as_ref();
        if self.null_rope_theta && rope.is_none_or(|rope| rope.rope_theta.is_none()) {
            return Err(
                "`rope_theta` is null, and no reference can run a model without a RoPE base; \
                 state the base, or remove the key for a base of 10000"
                    .into(),
            );
        }
        restates(
            "head_dim",
            self.head_dim,
            config.qk_rope_head_dim,
            "`qk_rope_head_dim` is",
        )?;
        restates(
            "qk_head_dim",
            self.qk_head_dim,
            config.qk_head_dim(),
            "`qk_nope_head_dim` and `qk_rope_head_dim` add up to",
        )?;
        restates(
            "partial_rotary_factor",
            self.partial_rotary_factor,
            1.0,
            "a full rotation of `qk_rope_head_dim` is",
        )?;
        let yarn = rope.filter(|rope| rope.rope_type == RopeType::Yarn);
        match yarn.and_then(|yarn| yarn.original_max_position_embeddings) {
            Some(trained) => restates(
                "original_max_position_embeddings",
                self.original_max_position_embeddings,
                trained,
                "inside the RoPE mapping it is",
            ),
            None => Ok(()),
        }
    }
}

/// Checks that a stated value equals `expected`, which `source` describes.
///
/// # Errors
///
/// Names the key and the two values if they differ.
fn restates<T: PartialEq + Display>(
    key: &str,
    stated: Option<T>,
    expected: T,
    source: &str,
) -> Result<(), String> {
    match stated {
        Some(value) if value != expected => Err(format!(
            "`{key}` is {value}, but {source} {expected}; Transformers reads the first and \
             DeepSeek's code the second"
        )),
        _ => Ok(()),
    }
}

/// Every key that the family reads. Other keys are ignored, as in Transformers.
#[derive(Default, Deserialize)]
#[serde(default)]
pub(super) struct SerializedConfig {
    /// See [`DeepseekV2Config::model_type`].
    model_type: Stated<String>,
    /// See [`DeepseekV2Config::vocab_size`].
    vocab_size: Stated<usize>,
    /// See [`DeepseekV2Config::hidden_size`].
    hidden_size: Stated<usize>,
    /// See [`DeepseekV2Config::intermediate_size`].
    intermediate_size: Stated<usize>,
    /// See [`DeepseekV2Config::moe_intermediate_size`].
    moe_intermediate_size: Stated<usize>,
    /// See [`DeepseekV2Config::num_hidden_layers`].
    num_hidden_layers: Stated<usize>,
    /// See [`DeepseekV2Config::num_nextn_predict_layers`].
    num_nextn_predict_layers: Stated<Option<usize>>,
    /// The name of `num_nextn_predict_layers` on the main branch of Transformers.
    num_mtp_layers: Stated<Option<usize>>,
    /// See [`DeepseekV2Config::num_attention_heads`].
    num_attention_heads: Stated<usize>,
    /// See [`DeepseekV2Config::num_key_value_heads`]; `null` means the number of query heads.
    num_key_value_heads: Stated<Option<usize>>,
    /// See [`DeepseekV2Config::n_shared_experts`].
    n_shared_experts: Stated<Option<usize>>,
    /// See [`DeepseekV2Config::n_routed_experts`].
    n_routed_experts: Stated<Option<usize>>,
    /// Another name of `n_routed_experts` in Transformers.
    num_local_experts: Stated<Option<usize>>,
    /// See [`DeepseekV2Config::ep_size`].
    ep_size: Stated<usize>,
    /// See [`DeepseekV2Config::routed_scaling_factor`].
    routed_scaling_factor: Stated<f64>,
    /// See [`DeepseekV2Config::kv_lora_rank`].
    kv_lora_rank: Stated<usize>,
    /// See [`DeepseekV2Config::q_lora_rank`].
    q_lora_rank: Stated<Option<usize>>,
    /// See [`DeepseekV2Config::qk_nope_head_dim`].
    qk_nope_head_dim: Stated<usize>,
    /// See [`DeepseekV2Config::qk_rope_head_dim`].
    qk_rope_head_dim: Stated<usize>,
    /// See [`DeepseekV2Config::v_head_dim`].
    v_head_dim: Stated<usize>,
    /// See [`DeepseekV2Config::topk_method`].
    topk_method: Stated<DeepseekTopKMethod>,
    /// See [`DeepseekV2Config::n_group`].
    n_group: Stated<Option<usize>>,
    /// See [`DeepseekV2Config::topk_group`].
    topk_group: Stated<Option<usize>>,
    /// See [`DeepseekV2Config::num_experts_per_tok`].
    num_experts_per_tok: Stated<Option<usize>>,
    /// See [`DeepseekV2Config::moe_layer_freq`].
    moe_layer_freq: Stated<usize>,
    /// See [`DeepseekV2Config::first_k_dense_replace`].
    first_k_dense_replace: Stated<usize>,
    /// See [`DeepseekV2Config::norm_topk_prob`].
    norm_topk_prob: Stated<bool>,
    /// See [`DeepseekV2Config::scoring_func`].
    scoring_func: Stated<DeepseekScoringFunction>,
    /// See [`DeepseekV2Config::aux_loss_alpha`].
    aux_loss_alpha: Stated<f64>,
    /// See [`DeepseekV2Config::seq_aux`].
    seq_aux: Stated<bool>,
    /// See [`DeepseekV2Config::hidden_act`].
    hidden_act: Stated<String>,
    /// See [`DeepseekV2Config::max_position_embeddings`].
    max_position_embeddings: Stated<usize>,
    /// See [`DeepseekV2Config::initializer_range`].
    initializer_range: Stated<f64>,
    /// See [`DeepseekV2Config::rms_norm_eps`].
    rms_norm_eps: Stated<f64>,
    /// See [`DeepseekV2Config::use_cache`].
    use_cache: Stated<bool>,
    /// See [`DeepseekV2Config::pretraining_tp`].
    pretraining_tp: Stated<usize>,
    /// See [`DeepseekV2Config::tie_word_embeddings`].
    tie_word_embeddings: Stated<bool>,
    /// See [`DeepseekV2Config::rope_theta`].
    rope_theta: Stated<Option<f64>>,
    /// See [`DeepseekV2Config::rope_scaling`].
    rope_scaling: Stated<Option<RopeParameters>>,
    /// The name of `rope_scaling` in Transformers 5.
    rope_parameters: Stated<Option<RopeParameters>>,
    /// See [`DeepseekV2Config::rope_interleave`].
    rope_interleave: Stated<Option<bool>>,
    /// See [`DeepseekV2Config::attention_bias`].
    attention_bias: Stated<bool>,
    /// See [`DeepseekV2Config::attention_dropout`].
    attention_dropout: Stated<f64>,
    /// See [`DeepseekV2Config::use_mla`].
    use_mla: Stated<bool>,
    /// See [`DeepseekV2Config::pad_token_id`].
    pad_token_id: Stated<Option<TokenIds>>,
    /// See [`DeepseekV2Config::bos_token_id`].
    bos_token_id: Stated<Option<TokenIds>>,
    /// See [`DeepseekV2Config::eos_token_id`].
    eos_token_id: Stated<Option<TokenIds>>,
    /// Width of the rotary part of a head, which Transformers derives from `qk_rope_head_dim`.
    head_dim: Stated<Option<usize>>,
    /// Width of a query head, which Transformers derives from its two parts.
    qk_head_dim: Stated<Option<usize>>,
    /// Rotated part of `head_dim`, which Transformers copies into the RoPE mapping.
    partial_rotary_factor: Stated<Option<f64>>,
    /// Trained context, which Transformers prefers to the one inside the RoPE mapping.
    original_max_position_embeddings: Stated<Option<usize>>,
}

impl SerializedConfig {
    /// Returns the values of the keys that this file does not state.
    ///
    /// An unknown `model_type` keeps the V2 values. Validation then rejects
    /// it by name instead of a JSON error about some other key.
    fn defaults(&self) -> DeepseekV2Config {
        if self.model_type.0.as_deref() == Some(V3) {
            return DeepseekV2Config::deepseek_v3();
        }
        DeepseekV2Config {
            n_group: None,
            topk_group: None,
            rope_scaling: None,
            ..DeepseekV2Config::default()
        }
    }
}

impl TryFrom<SerializedConfig> for DeepseekV2Config {
    /// A message that names the contradicting keys.
    type Error = String;

    /// Fills the absent keys with the defaults of the file's `model_type`.
    fn try_from(file: SerializedConfig) -> Result<Self, String> {
        let absent = file.defaults();
        let num_attention_heads = file.num_attention_heads.or(absent.num_attention_heads);
        let restated = Restated {
            null_rope_theta: matches!(file.rope_theta, Stated(Some(None))),
            head_dim: file.head_dim.0.flatten(),
            qk_head_dim: file.qk_head_dim.0.flatten(),
            partial_rotary_factor: file.partial_rotary_factor.0.flatten(),
            original_max_position_embeddings: file.original_max_position_embeddings.0.flatten(),
        };
        let config = Self {
            model_type: file.model_type.or(absent.model_type),
            vocab_size: file.vocab_size.or(absent.vocab_size),
            hidden_size: file.hidden_size.or(absent.hidden_size),
            intermediate_size: file.intermediate_size.or(absent.intermediate_size),
            moe_intermediate_size: file.moe_intermediate_size.or(absent.moe_intermediate_size),
            num_hidden_layers: file.num_hidden_layers.or(absent.num_hidden_layers),
            num_nextn_predict_layers: either(
                ("num_nextn_predict_layers", file.num_nextn_predict_layers),
                ("num_mtp_layers", file.num_mtp_layers),
            )?
            .or_none(absent.num_nextn_predict_layers),
            num_attention_heads,
            num_key_value_heads: file
                .num_key_value_heads
                .or(Some(absent.num_key_value_heads))
                .unwrap_or(num_attention_heads),
            n_shared_experts: file.n_shared_experts.or_none(absent.n_shared_experts),
            n_routed_experts: either(
                ("n_routed_experts", file.n_routed_experts),
                ("num_local_experts", file.num_local_experts),
            )?
            .or_none(absent.n_routed_experts),
            ep_size: file.ep_size.or(absent.ep_size),
            routed_scaling_factor: file.routed_scaling_factor.or(absent.routed_scaling_factor),
            kv_lora_rank: file.kv_lora_rank.or(absent.kv_lora_rank),
            q_lora_rank: file.q_lora_rank.or(absent.q_lora_rank),
            qk_nope_head_dim: file.qk_nope_head_dim.or(absent.qk_nope_head_dim),
            qk_rope_head_dim: file.qk_rope_head_dim.or(absent.qk_rope_head_dim),
            v_head_dim: file.v_head_dim.or(absent.v_head_dim),
            topk_method: file.topk_method.or(absent.topk_method),
            n_group: file.n_group.or(absent.n_group),
            topk_group: file.topk_group.or(absent.topk_group),
            num_experts_per_tok: file.num_experts_per_tok.or_none(absent.num_experts_per_tok),
            moe_layer_freq: file.moe_layer_freq.or(absent.moe_layer_freq),
            first_k_dense_replace: file.first_k_dense_replace.or(absent.first_k_dense_replace),
            norm_topk_prob: file.norm_topk_prob.or(absent.norm_topk_prob),
            scoring_func: file.scoring_func.or(absent.scoring_func),
            aux_loss_alpha: file.aux_loss_alpha.or(absent.aux_loss_alpha),
            seq_aux: file.seq_aux.or(absent.seq_aux),
            hidden_act: file.hidden_act.or(absent.hidden_act),
            max_position_embeddings: file
                .max_position_embeddings
                .or(absent.max_position_embeddings),
            initializer_range: file.initializer_range.or(absent.initializer_range),
            rms_norm_eps: file.rms_norm_eps.or(absent.rms_norm_eps),
            use_cache: file.use_cache.or(absent.use_cache),
            pretraining_tp: file.pretraining_tp.or(absent.pretraining_tp),
            tie_word_embeddings: file.tie_word_embeddings.or(absent.tie_word_embeddings),
            rope_theta: file.rope_theta.or(absent.rope_theta),
            rope_scaling: either(
                ("rope_scaling", file.rope_scaling),
                ("rope_parameters", file.rope_parameters),
            )?
            .or(absent.rope_scaling),
            rope_interleave: file.rope_interleave.or_none(absent.rope_interleave),
            attention_bias: file.attention_bias.or(absent.attention_bias),
            attention_dropout: file.attention_dropout.or(absent.attention_dropout),
            use_mla: file.use_mla.or(absent.use_mla),
            pad_token_id: file.pad_token_id.or(absent.pad_token_id),
            bos_token_id: file.bos_token_id.or(absent.bos_token_id),
            eos_token_id: file.eos_token_id.or(absent.eos_token_id),
        };
        if config.runs_as_v3() {
            restated.check(&config)?;
        }
        Ok(config)
    }
}

#[cfg(test)]
#[path = "serialized_tests.rs"]
mod tests;
