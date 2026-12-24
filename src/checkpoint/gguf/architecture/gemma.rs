//! Text decoders of Gemma 2 and Gemma 3.
//!
//! Both store every norm scale as `1 + w`. The factor of the attention scores
//! is not stored: llama.cpp derives it from the head width, except for the two
//! 27B models, which it recognizes by their number of layers. The import
//! follows it, so a file of another model with a different factor would be
//! read as llama.cpp reads it.

use serde_json::json;

use super::{
    Architecture, Configured, Fields, Rule,
    decoder::{Decoder, layer_types, object, rope_parameters, sliding_layers},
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
fn gemma2(fields: &mut Fields<'_>) -> Result<Configured> {
    let (decoder, mut model) = common(fields, "gemma2", 46)?;
    let rope = rope_parameters(fields, decoder.head_width, decoder.context)?;
    if let Some(theta) = fields.optional_number("rope.freq_base_swa")?
        && rope.get("rope_theta") != Some(&json!(theta))
    {
        return Err(fields.unsupported("another rotary base in the sliding-window layers"));
    }
    let sliding = sliding_layers(fields, decoder.blocks(), 2)?;
    model.config.extend(object(json!({
        "rope_parameters": rope,
        "sliding_window": fields.optional_count("attention.sliding_window")?.unwrap_or(4096),
        "layer_types": layer_types(&sliding),
        "attn_logit_softcapping": fields.optional_number("attn_logit_softcapping")?.unwrap_or(50.0),
        "final_logit_softcapping": fields.optional_number("final_logit_softcapping")?.unwrap_or(30.0),
    })));
    Ok(model)
}

/// Translates the metadata of `gemma3`.
///
/// Its sliding-window layers have their own rotary base and are never scaled.
/// Without a window every layer sees the whole context.
fn gemma3(fields: &mut Fields<'_>) -> Result<Configured> {
    /// Width of the sliding window.
    const WINDOW: &str = "attention.sliding_window";
    let (decoder, mut model) = common(fields, "gemma3_text", 62)?;
    let global = rope_parameters(fields, decoder.head_width, decoder.context)?;
    let local = fields.optional_number("rope.freq_base_swa")?;
    let window = fields.optional_count(WINDOW)?.unwrap_or(0);
    let sliding = sliding_layers(fields, decoder.blocks(), 6)?;
    let (window, sliding) = if window == 0 {
        (decoder.context, vec![false; sliding.len()])
    } else {
        (window, sliding)
    };
    model.config.extend(object(json!({
        "rope_parameters": {
            "full_attention": global,
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": local.unwrap_or(10_000.0),
            },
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
