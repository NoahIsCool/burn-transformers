//! Mixture-of-experts variant of Qwen3: `qwen3moe`.

use serde_json::json;

use super::{
    Architecture, Configured, Fields, Rule,
    decoder::{
        Decoder, Gating, ROPE, expert_scale, experts as expert_count, gating, object,
        rope_parameters,
    },
    expert_pairs, experts,
    llama::{ENDS, NORMS, PLAIN_QUERY_KEY, QUERY_KEY_NORMS, VALUE_OUTPUT, attention_bias},
    rule, same,
};
use crate::checkpoint::Result;

/// `qwen3moe`: Qwen3 with experts in every layer.
pub(super) const QWEN3_MOE: Architecture = Architecture {
    name: "qwen3moe",
    configure,
    rules: &[
        ENDS,
        NORMS,
        PLAIN_QUERY_KEY,
        QUERY_KEY_NORMS,
        VALUE_OUTPUT,
        EXPERTS,
    ],
    draft_rules: &[],
};

/// Router and stacked experts under the names of Qwen3 and DeepSeek.
///
/// The converter can also join the gate and up matrices as `ffn_gate_up_exps`.
/// At the pinned commit it does so only for newer relatives of these models.
pub(super) const EXPERTS: &[Rule] = &[
    rule(
        "blk.#.ffn_gate_inp.weight",
        &["model.layers.#.mlp.gate.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_gate_exps.weight",
        &["model.layers.#.mlp.experts.%.gate_proj.weight"],
        experts,
    ),
    rule(
        "blk.#.ffn_up_exps.weight",
        &["model.layers.#.mlp.experts.%.up_proj.weight"],
        experts,
    ),
    rule(
        "blk.#.ffn_down_exps.weight",
        &["model.layers.#.mlp.experts.%.down_proj.weight"],
        experts,
    ),
    rule(
        "blk.#.ffn_gate_up_exps.weight",
        &[
            "model.layers.#.mlp.experts.%.gate_proj.weight",
            "model.layers.#.mlp.experts.%.up_proj.weight",
        ],
        expert_pairs,
    ),
];

/// Translates the metadata.
///
/// llama.cpp always normalizes the weights of the selected experts here, uses
/// `SiLU`, and has no sliding window, so the converter does not store these
/// settings.
fn configure(fields: &mut Fields<'_>) -> Result<Configured> {
    let decoder = Decoder::read(fields)?;
    decoder.equal_value_width(fields)?;
    let key_value_heads = decoder.key_value_heads(fields)?;
    let experts = expert_count(fields)?;
    let used = fields.count("expert_used_count")?;
    let feed_forward = decoder.feed_forward(fields)?;
    let expert_width = match fields.uniform_count("expert_feed_forward_length", decoder.blocks())? {
        Some(width) => width,
        None => feed_forward.checked_div(used).unwrap_or(0),
    };
    if gating(fields)? == Some(Gating::Sigmoid) {
        return Err(fields.unsupported("sigmoid router scores"));
    }
    if let Some(scale) = expert_scale(fields)?.filter(|&scale| scale != 1.0) {
        return Err(fields.unsupported(format!("expert weights scaled by {scale}")));
    }
    let rope = rope_parameters(fields, ROPE, decoder.head_width, decoder.context)?;
    let normalized = fields.optional_flag("expert_weights_norm")?;
    for setting in ["hidden_act", "use_sliding_window"] {
        fields.assume(setting);
    }
    let mut config = decoder.config("qwen3_moe");
    config.extend(object(json!({
        "intermediate_size": feed_forward,
        "num_key_value_heads": key_value_heads,
        "head_dim": decoder.head_width,
        "hidden_act": "silu",
        "rms_norm_eps": fields.number("attention.layer_norm_rms_epsilon")?,
        "rope_parameters": rope,
        "attention_bias": attention_bias(fields),
        "use_sliding_window": false,
        "sliding_window": null,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "moe_intermediate_size": expert_width,
        "num_experts": experts,
        "num_experts_per_tok": used,
        "norm_topk_prob": fields.or_assume("norm_topk_prob", normalized, true),
    })));
    let mut geometry = decoder.geometry(key_value_heads);
    geometry.experts = experts;
    Ok(Configured { config, geometry })
}

#[cfg(test)]
#[path = "qwen3_moe_tests.rs"]
mod tests;
