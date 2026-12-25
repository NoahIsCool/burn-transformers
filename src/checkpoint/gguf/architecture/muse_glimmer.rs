//! Muse Glimmer's dense text decoder.
//!
//! Sliding-window layers use RoPE and global layers no positional embedding.
//! The original normalizes queries and keys without parameters and multiplies
//! them by `qk_scale_factor`. The converter instead writes norm weights: that
//! factor for every query channel and ones for the keys. The import checks
//! that all of them have this form and takes the factor from them.
//!
//! The converter drops the activation, the epsilon of the norms after the
//! sublayers, and a list of rotary bases per layer.

use serde_json::{Value, json};

use super::{
    Architecture, Configured, Fields, Rule, configuration,
    decoder::{Decoder, ROPE, layer_types, object, rope_parameters, sliding_layers},
    fields::shortest_decimal,
    gemma,
    llama::{ENDS, FEED_FORWARD, ROTARY_QUERY_KEY, VALUE_OUTPUT, attention_bias},
    rule, same,
};
use crate::checkpoint::Result;

/// `muse-glimmer`: the text decoder of Muse Glimmer.
pub(super) const MUSE_GLIMMER: Architecture = Architecture {
    name: "muse-glimmer",
    configure,
    rules: &[
        ENDS,
        gemma::NORMS,
        ROTARY_QUERY_KEY,
        VALUE_OUTPUT,
        FEED_FORWARD,
        OWN,
    ],
    draft_rules: &[],
};

/// The attention gate and the norms that only carry a constant.
const OWN: &[Rule] = &[
    rule(
        "blk.#.attn_gate.weight",
        &["model.layers.#.self_attn.gate_proj.weight"],
        same,
    ),
    rule("blk.#.attn_q_norm.weight", &[], configuration),
    rule("blk.#.attn_k_norm.weight", &[], configuration),
];

/// Translates the metadata.
fn configure(fields: &mut Fields<'_>) -> Result<Configured> {
    let decoder = Decoder::read(fields)?;
    decoder.equal_value_width(fields)?;
    let key_value_heads = decoder.key_value_heads(fields)?;
    let rope = rope_parameters(fields, ROPE, decoder.head_width, decoder.context)?;
    if rope.get("rope_type") != Some(&json!("default")) {
        return Err(fields.unsupported("scaling of the rotary embedding"));
    }
    let theta = fields.optional_number("rope.freq_base_swa")?;
    let shared = rope.get("rope_theta").cloned().unwrap_or_default();
    let theta = fields.or_assume("layer_rope_theta", theta.map(Value::from), shared);
    for setting in ["hidden_activation", "post_norm_eps"] {
        fields.assume(setting);
    }
    let sliding = sliding_layers(fields, decoder.blocks(), 4)?;
    let thetas: Vec<_> = sliding
        .iter()
        .map(|&sliding| if sliding { theta.clone() } else { json!(0.0) })
        .collect();
    let mut config = decoder.config("muse_glimmer_text");
    config.extend(object(json!({
        "intermediate_size": decoder.feed_forward(fields)?,
        "num_key_value_heads": key_value_heads,
        "head_dim": decoder.head_width,
        "hidden_activation": "silu",
        "rms_norm_eps": fields.number("attention.layer_norm_rms_epsilon")?,
        "post_norm_eps": 1e-8,
        "attention_bias": attention_bias(fields),
        "rope_parameters": rope,
        "sliding_window": fields.count("attention.sliding_window")?,
        "layer_types": layer_types(&sliding),
        "layer_rope_theta": thetas,
        "final_logit_softcapping": fields.number("final_logit_softcapping")?,
        "output_multiplier": fields.number("logit_scale")?,
        "qk_scale_factor": query_scale(fields, &decoder)?,
    })));
    let geometry = decoder.geometry(key_value_heads);
    Ok(Configured { config, geometry })
}

/// Reads the factor of the normalized queries from the synthetic norm weights.
fn query_scale(fields: &Fields<'_>, decoder: &Decoder) -> Result<f64> {
    let mut scale = None;
    for block in 0..decoder.layers {
        for (norm, expected) in [("attn_q_norm", scale), ("attn_k_norm", Some(1.0))] {
            let tensor = format!("blk.{block}.{norm}.weight");
            let values = fields.values(&tensor, decoder.head_width)?;
            let first = expected.or(values.first().copied());
            if values.iter().any(|&value| Some(value) != first) {
                return Err(fields.unsupported(format!(
                    "`{tensor}` with learned weights instead of one constant"
                )));
            }
            if norm == "attn_q_norm" {
                scale = first;
            }
        }
    }
    Ok(shortest_decimal(scale.unwrap_or(1.0)))
}

#[cfg(test)]
#[path = "muse_glimmer_tests.rs"]
mod tests;
