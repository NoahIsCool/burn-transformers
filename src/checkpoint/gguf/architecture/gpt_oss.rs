//! OpenAI's gpt-oss.
//!
//! The dense checkpoint layout stores each expert's gate and up projections as
//! the even and odd columns of one input-major matrix. The converter separates
//! them, transposes all expert matrices to output-major order, and stacks the
//! experts. Files whose experts are MXFP4 blocks are decoded and imported
//! through the same dense layout.

use serde_json::json;

use super::{
    Architecture, Configured, Fields, Pieces, Rule, Stored,
    decoder::{Decoder, ROPE, experts, layer_types, object, rope_parameters, sliding_layers},
    llama::{ENDS, PLAIN_QUERY_KEY, VALUE_OUTPUT, attention_bias},
    rule, same, stack,
};
use crate::checkpoint::{Result, gguf::placement::Axis};

/// `gpt-oss`: gpt-oss-20b and gpt-oss-120b.
pub(super) const GPT_OSS: Architecture = Architecture {
    name: "gpt-oss",
    configure,
    rules: &[ENDS, PLAIN_QUERY_KEY, VALUE_OUTPUT, OWN],
    draft_rules: &[],
};

/// Norms, attention sinks, and experts.
const OWN: &[Rule] = &[
    rule(
        "blk.#.attn_norm.weight",
        &["model.layers.#.input_layernorm.weight"],
        same,
    ),
    rule(
        "blk.#.post_attention_norm.weight",
        &["model.layers.#.post_attention_layernorm.weight"],
        same,
    ),
    rule(
        "blk.#.attn_sinks.weight",
        &["model.layers.#.self_attn.sinks"],
        same,
    ),
    rule(
        "blk.#.ffn_gate_inp.*",
        &["model.layers.#.mlp.router.*"],
        same,
    ),
    rule(
        "blk.#.ffn_gate_exps.weight",
        &["model.layers.#.mlp.experts.gate_up_proj"],
        gate,
    ),
    rule(
        "blk.#.ffn_up_exps.weight",
        &["model.layers.#.mlp.experts.gate_up_proj"],
        up,
    ),
    rule(
        "blk.#.ffn_down_exps.weight",
        &["model.layers.#.mlp.experts.down_proj"],
        down,
    ),
    rule(
        "blk.#.ffn_gate_exps.bias",
        &["model.layers.#.mlp.experts.gate_up_proj_bias"],
        gate_bias,
    ),
    rule(
        "blk.#.ffn_up_exps.bias",
        &["model.layers.#.mlp.experts.gate_up_proj_bias"],
        up_bias,
    ),
    rule(
        "blk.#.ffn_down_exps.bias",
        &["model.layers.#.mlp.experts.down_proj_bias"],
        same,
    ),
];

/// Translates the metadata.
///
/// Both published checkpoints and the reference's defaults state
/// `truncate: false`: YaRN's correction range is not rounded. Files that were
/// converted before the key `rope.scaling.yarn_truncate` existed do not say so,
/// hence a missing key means `false` here. (At the pinned commit llama.cpp
/// writes the key but does not read it. It always rounds the range, so its
/// frequencies differ from those of the original.)
///
/// The order of sliding and global layers is not stored either: every second
/// layer is global, as in both checkpoints.
fn configure(fields: &mut Fields<'_>) -> Result<Configured> {
    /// Width of one expert, which the original calls `intermediate_size`.
    const WIDTH: &str = "expert_feed_forward_length";
    let decoder = Decoder::read(fields)?;
    decoder.equal_value_width(fields)?;
    let key_value_heads = decoder.key_value_heads(fields)?;
    let experts = experts(fields)?;
    let width = fields.uniform_count(WIDTH, decoder.blocks())?;
    let width = fields.required(WIDTH, width)?;
    let declared = decoder.feed_forward(fields)?;
    if declared != width {
        return Err(fields.invalid(WIDTH, format!("`feed_forward_length` is {declared}")));
    }
    let mut rope = rope_parameters(fields, ROPE, decoder.head_width, decoder.context)?;
    if rope.get("rope_type") == Some(&json!("yarn")) && !rope.contains_key("truncate") {
        fields.assume("rope_parameters.truncate");
        rope.insert("truncate".into(), json!(false));
    }
    if let Some(theta) = fields.optional_number("rope.freq_base_swa")?
        && rope.get("rope_theta") != Some(&json!(theta))
    {
        return Err(fields.unsupported("another rotary base in the sliding-window layers"));
    }
    let sliding = sliding_layers(fields, decoder.blocks(), 2)?;
    fields.assume("hidden_act");
    let mut config = decoder.config("gpt_oss");
    config.extend(object(json!({
        "intermediate_size": width,
        "num_key_value_heads": key_value_heads,
        "head_dim": decoder.head_width,
        "hidden_act": "silu",
        "rms_norm_eps": fields.number("attention.layer_norm_rms_epsilon")?,
        "rope_parameters": rope,
        "sliding_window": fields.count("attention.sliding_window")?,
        "layer_types": layer_types(&sliding),
        "num_local_experts": experts,
        "num_experts_per_tok": fields.count("expert_used_count")?,
        "attention_bias": attention_bias(fields),
    })));
    let mut geometry = decoder.geometry(key_value_heads);
    geometry.experts = experts;
    Ok(Configured { config, geometry })
}

/// Places the gate matrices `[E, f, d]` in the even columns of `[E, d, 2 f]`.
fn gate(stored: &Stored<'_>) -> Pieces {
    column_pair(stored, 0)
}

/// Places the up matrices `[E, f, d]` in the odd columns of `[E, d, 2 f]`.
fn up(stored: &Stored<'_>) -> Pieces {
    column_pair(stored, 1)
}

/// Transposes matrices into every second column of the joint ones.
///
/// The element `(e, i, j)` belongs at `(e, j, 2 i + half)`.
fn column_pair(stored: &Stored<'_>, half: u64) -> Pieces {
    let [experts, width, inputs] = stack(stored)?;
    let row = 2 * width;
    let piece = stored.piece_at(
        stored.name(0, 0),
        vec![experts, inputs, row],
        0,
        half,
        &[
            Axis::new(experts, inputs * row),
            Axis::new(width, 2),
            Axis::new(inputs, row),
        ],
    )?;
    Ok(vec![piece])
}

/// Transposes the down matrices `[E, d, f]` to `[E, f, d]`.
fn down(stored: &Stored<'_>) -> Pieces {
    let [experts, outputs, width] = stack(stored)?;
    stored.piece(
        0,
        vec![experts, width, outputs],
        0,
        &[
            Axis::new(experts, width * outputs),
            Axis::new(outputs, 1),
            Axis::new(width, outputs),
        ],
    )
}

/// Places the gate biases `[E, f]` in the even columns of `[E, 2 f]`.
fn gate_bias(stored: &Stored<'_>) -> Pieces {
    bias_pair(stored, 0)
}

/// Places the up biases `[E, f]` in the odd columns of `[E, 2 f]`.
fn up_bias(stored: &Stored<'_>) -> Pieces {
    bias_pair(stored, 1)
}

/// Spreads biases over every second column of the joint ones.
fn bias_pair(stored: &Stored<'_>, half: u64) -> Pieces {
    let [experts, width] = stored.dimensions()?;
    let piece = stored.piece_at(
        stored.name(0, 0),
        vec![experts, 2 * width],
        0,
        half,
        &[Axis::new(experts, 2 * width), Axis::new(width, 2)],
    )?;
    Ok(vec![piece])
}

#[cfg(test)]
#[path = "gpt_oss_tests.rs"]
mod tests;
