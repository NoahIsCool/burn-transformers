//! Text decoders of Gemma 2 and Gemma 3.
//!
//! Both store every norm scale as `1 + w`. The factor of the attention scores
//! is not stored: llama.cpp derives it from the head width, except for the two
//! 27B models, which it recognizes by their number of layers. The import
//! follows it, so a file of another model with a different factor would be
//! read as llama.cpp reads it. Neither are the activation and the order of
//! sliding and global layers: every second layer of Gemma 2 and every sixth of
//! Gemma 3 is global.

use serde_json::json;

use super::{
    Architecture, Configured, Fields, Rule,
    decoder::{DEFAULT_THETA, Decoder, ROPE, layer_types, object, rope_parameters, sliding_layers},
    llama::{FEED_FORWARD, PLAIN_QUERY_KEY, VALUE_OUTPUT, attention_bias},
    rule, same, shifted,
};
use crate::checkpoint::Result;

/// `gemma2`: Gemma 2.
pub(super) const GEMMA2: Architecture = Architecture {
    name: "gemma2",
    configure: gemma2,
    rules: &[ENDS, NORMS, PLAIN_QUERY_KEY, VALUE_OUTPUT, FEED_FORWARD],
    draft_rules: &[],
};

/// `gemma3`: the text decoder of Gemma 3.
pub(super) const GEMMA3: Architecture = Architecture {
    name: "gemma3",
    configure: gemma3,
    rules: &[
        ENDS,
        NORMS,
        QUERY_KEY_NORMS,
        PLAIN_QUERY_KEY,
        VALUE_OUTPUT,
        FEED_FORWARD,
    ],
    draft_rules: &[],
};

/// Token embedding, final norm, and output layer.
const ENDS: &[Rule] = &[
    rule("token_embd.weight", &["model.embed_tokens.weight"], same),
    rule("output_norm.weight", &["model.norm.weight"], shifted),
    rule("output.weight", &["lm_head.weight"], same),
];

/// Norms before and after attention and the feed-forward layer.
pub(super) const NORMS: &[Rule] = &[
    rule(
        "blk.#.attn_norm.weight",
        &["model.layers.#.input_layernorm.weight"],
        shifted,
    ),
    rule(
        "blk.#.post_attention_norm.weight",
        &["model.layers.#.post_attention_layernorm.weight"],
        shifted,
    ),
    rule(
        "blk.#.ffn_norm.weight",
        &["model.layers.#.pre_feedforward_layernorm.weight"],
        shifted,
    ),
    rule(
        "blk.#.post_ffw_norm.weight",
        &["model.layers.#.post_feedforward_layernorm.weight"],
        shifted,
    ),
];

/// Norms of queries and keys.
const QUERY_KEY_NORMS: &[Rule] = &[
    rule(
        "blk.#.attn_q_norm.weight",
        &["model.layers.#.self_attn.q_norm.weight"],
        shifted,
    ),
    rule(
        "blk.#.attn_k_norm.weight",
        &["model.layers.#.self_attn.k_norm.weight"],
        shifted,
    ),
];

/// Translates what both generations share.
///
/// `layers_of_27b` is the depth of the one model per generation whose scores
/// are divided by the root of `embedding / heads` instead of the head width.
fn common(
    fields: &mut Fields<'_>,
    model_type: &str,
    layers_of_27b: u64,
) -> Result<(Decoder, Configured)> {
    let decoder = Decoder::read(fields)?;
    decoder.equal_value_width(fields)?;
    let key_value_heads = decoder.key_value_heads(fields)?;
    let scale = if decoder.layers == layers_of_27b {
        decoder.width.checked_div(decoder.heads).unwrap_or(0)
    } else {
        decoder.head_width
    };
    for setting in ["hidden_activation", "query_pre_attn_scalar"] {
        fields.assume(setting);
    }
    let mut config = decoder.config(model_type);
    config.extend(object(json!({
        "intermediate_size": decoder.feed_forward(fields)?,
        "num_key_value_heads": key_value_heads,
        "head_dim": decoder.head_width,
        "hidden_activation": "gelu_pytorch_tanh",
        "rms_norm_eps": fields.number("attention.layer_norm_rms_epsilon")?,
        "query_pre_attn_scalar": scale as f64,
        "attention_bias": attention_bias(fields),
        "attention_dropout": 0.0,
        "use_bidirectional_attention": false,
    })));
    let geometry = decoder.geometry(key_value_heads);
    Ok((decoder, Configured { config, geometry }))
}

/// Translates the metadata of `gemma2`, whose layers all share one RoPE.
///
/// Its converter also passes over `use_bidirectional_attention`, which that of
/// Gemma 3 turns into an entry.
fn gemma2(fields: &mut Fields<'_>) -> Result<Configured> {
    let (decoder, mut model) = common(fields, "gemma2", 46)?;
    fields.assume("use_bidirectional_attention");
    let rope = rope_parameters(fields, ROPE, decoder.head_width, decoder.context)?;
    if let Some(theta) = fields.optional_number("rope.freq_base_swa")?
        && rope.get("rope_theta") != Some(&json!(theta))
    {
        return Err(fields.unsupported("another rotary base in the sliding-window layers"));
    }
    let sliding = sliding_layers(fields, decoder.blocks(), 2)?;
    let window = fields.optional_count("attention.sliding_window")?;
    model.config.extend(object(json!({
        "rope_parameters": rope,
        "sliding_window": fields.or_assume("sliding_window", window, 4096),
        "layer_types": layer_types(&sliding),
    })));
    for (cap, default) in [
        ("attn_logit_softcapping", 50.0),
        ("final_logit_softcapping", 30.0),
    ] {
        let stated = fields.optional_number(cap)?;
        let value = fields.or_assume(cap, stated, default);
        model.config.insert(cap.into(), json!(value));
    }
    Ok(model)
}

/// Translates the metadata of `gemma3`.
///
/// Its sliding-window layers have their own rotary base and are never scaled.
/// Without a window every layer sees the whole context.
fn gemma3(fields: &mut Fields<'_>) -> Result<Configured> {
    /// Path of the rotary embedding of the layers that see the whole context.
    const GLOBAL: &str = "rope_parameters.full_attention";
    let (decoder, mut model) = common(fields, "gemma3_text", 62)?;
    let global = rope_parameters(fields, GLOBAL, decoder.head_width, decoder.context)?;
    let theta = fields.optional_number("rope.freq_base_swa")?;
    let theta = fields.or_assume(
        "rope_parameters.sliding_attention.rope_theta",
        theta,
        DEFAULT_THETA,
    );
    fields.assume("rope_parameters.sliding_attention.rope_type");
    let sliding = sliding_layers(fields, decoder.blocks(), 6)?;
    let global_only = (decoder.context, vec![false; sliding.len()]);
    let (window, sliding) = match fields.optional_count("attention.sliding_window")? {
        Some(0) => {
            fields.settle("layer_types");
            global_only
        }
        Some(window) => (window, sliding),
        None => {
            fields.assume("layer_types");
            global_only
        }
    };
    model.config.extend(object(json!({
        "rope_parameters": {
            "full_attention": global,
            "sliding_attention": { "rope_type": "default", "rope_theta": theta },
        },
        "sliding_window": window,
        "layer_types": layer_types(&sliding),
        "attn_logit_softcapping": null,
        "final_logit_softcapping": fields.optional_number("final_logit_softcapping")?.filter(|&cap| cap != 0.0),
    })));
    Ok(model)
}

#[cfg(test)]
#[path = "gemma_tests.rs"]
mod tests;
