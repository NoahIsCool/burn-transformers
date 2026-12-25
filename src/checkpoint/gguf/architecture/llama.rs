//! Dense decoders of the Llama family: `llama`, `qwen2`, `qwen3`, `smollm3`,
//! and `olmo2`.
//!
//! The converters write Llama, Mistral, SmolLM, and many fine-tunes as
//! `llama`. A Mistral checkpoint's sliding window is not stored, because
//! llama.cpp runs those models with full attention; so does the import. The
//! same holds for the optional windows of Qwen2, Qwen3, and `SmolLM3`, and for
//! the activation of all five, which llama.cpp takes to be `SiLU`.
//!
//! `rope_freqs.weight` holds the frequency factors of Llama 3's rotary
//! embedding. Its parameters are not stored, but all released models use the
//! same ones apart from the factor, which is the tensor's largest entry. When
//! these parameters reproduce the tensor, the configuration states them. Any
//! other tensor becomes a `longrope` scaling with exactly these factors at
//! every length, which computes the same angles.

use serde_json::{Map, Value, json};

use super::{
    Architecture, Configured, Fields, Rule, configuration,
    decoder::{Decoder, ROPE, object, rope_parameters},
    keys, plain_query_key_value, queries, rotary_query_key_value, rule, same,
};
use crate::checkpoint::Result;

/// `llama`: Llama, Mistral, SmolLM, and other models with that layout.
pub(super) const LLAMA: Architecture = Architecture {
    name: "llama",
    configure: llama,
    rules: &[
        ENDS,
        NORMS,
        ROTARY_QUERY_KEY,
        VALUE_OUTPUT,
        FEED_FORWARD,
        &[rule(FREQUENCY_FACTORS, &[], configuration)],
    ],
    draft_rules: &[],
};

/// `qwen2`: Qwen2 and Qwen2.5.
pub(super) const QWEN2: Architecture = Architecture {
    name: "qwen2",
    configure: qwen2,
    rules: &[ENDS, NORMS, PLAIN_QUERY_KEY, VALUE_OUTPUT, FEED_FORWARD],
    draft_rules: &[],
};

/// `qwen3`: Qwen3 without experts.
pub(super) const QWEN3: Architecture = Architecture {
    name: "qwen3",
    configure: qwen3,
    rules: &[
        ENDS,
        NORMS,
        PLAIN_QUERY_KEY,
        QUERY_KEY_NORMS,
        VALUE_OUTPUT,
        FEED_FORWARD,
    ],
    draft_rules: &[],
};

/// `smollm3`: `SmolLM3`, which uses no RoPE in every fourth layer.
pub(super) const SMOLLM3: Architecture = Architecture {
    name: "smollm3",
    configure: smollm3,
    rules: &[ENDS, NORMS, ROTARY_QUERY_KEY, VALUE_OUTPUT, FEED_FORWARD],
    draft_rules: &[],
};

/// `olmo2`: OLMo 2, whose norms follow attention and feed-forward.
pub(super) const OLMO2: Architecture = Architecture {
    name: "olmo2",
    configure: olmo2,
    rules: &[
        ENDS,
        &[
            rule(
                "blk.#.post_attention_norm.weight",
                &["model.layers.#.post_attention_layernorm.weight"],
                same,
            ),
            rule(
                "blk.#.post_ffw_norm.weight",
                &["model.layers.#.post_feedforward_layernorm.weight"],
                same,
            ),
        ],
        PLAIN_QUERY_KEY,
        QUERY_KEY_NORMS,
        VALUE_OUTPUT,
        FEED_FORWARD,
    ],
    draft_rules: &[],
};

/// Frequency factors of the rotary embedding.
const FREQUENCY_FACTORS: &str = "rope_freqs.weight";

/// Token embedding, final norm, and output layer.
pub(super) const ENDS: &[Rule] = &[
    rule("token_embd.weight", &["model.embed_tokens.weight"], same),
    rule("output_norm.weight", &["model.norm.weight"], same),
    rule("output.weight", &["lm_head.weight"], same),
];

/// Norms before attention and before the feed-forward layer.
pub(super) const NORMS: &[Rule] = &[
    rule(
        "blk.#.attn_norm.weight",
        &["model.layers.#.input_layernorm.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_norm.weight",
        &["model.layers.#.post_attention_layernorm.weight"],
        same,
    ),
];

/// Original names of the three projections that `attn_qkv` joins.
const JOINED: &[&str] = &[
    "model.layers.#.self_attn.q_proj.*",
    "model.layers.#.self_attn.k_proj.*",
    "model.layers.#.self_attn.v_proj.*",
];

/// Query and key projections whose rows the converter reordered.
pub(super) const ROTARY_QUERY_KEY: &[Rule] = &[
    rule(
        "blk.#.attn_q.*",
        &["model.layers.#.self_attn.q_proj.*"],
        queries,
    ),
    rule(
        "blk.#.attn_k.*",
        &["model.layers.#.self_attn.k_proj.*"],
        keys,
    ),
    rule("blk.#.attn_qkv.*", JOINED, rotary_query_key_value),
];

/// Query and key projections as in the original.
pub(super) const PLAIN_QUERY_KEY: &[Rule] = &[
    rule(
        "blk.#.attn_q.*",
        &["model.layers.#.self_attn.q_proj.*"],
        same,
    ),
    rule(
        "blk.#.attn_k.*",
        &["model.layers.#.self_attn.k_proj.*"],
        same,
    ),
    rule("blk.#.attn_qkv.*", JOINED, plain_query_key_value),
];

/// Norms of queries and keys.
pub(super) const QUERY_KEY_NORMS: &[Rule] = &[
    rule(
        "blk.#.attn_q_norm.weight",
        &["model.layers.#.self_attn.q_norm.weight"],
        same,
    ),
    rule(
        "blk.#.attn_k_norm.weight",
        &["model.layers.#.self_attn.k_norm.weight"],
        same,
    ),
];

/// Value and output projections.
pub(super) const VALUE_OUTPUT: &[Rule] = &[
    rule(
        "blk.#.attn_v.*",
        &["model.layers.#.self_attn.v_proj.*"],
        same,
    ),
    rule(
        "blk.#.attn_output.*",
        &["model.layers.#.self_attn.o_proj.*"],
        same,
    ),
];

/// A gated feed-forward layer.
pub(super) const FEED_FORWARD: &[Rule] = &[
    rule(
        "blk.#.ffn_gate.*",
        &["model.layers.#.mlp.gate_proj.*"],
        same,
    ),
    rule("blk.#.ffn_up.*", &["model.layers.#.mlp.up_proj.*"], same),
    rule(
        "blk.#.ffn_down.*",
        &["model.layers.#.mlp.down_proj.*"],
        same,
    ),
];

/// Reads what all five architectures have in common.
///
/// `window` names the setting that would limit attention to a sliding window,
/// if the family has one that the file does not state. Expert counts of zero
/// occur in old files of dense models.
fn dense(
    fields: &mut Fields<'_>,
    model_type: &str,
    window: Option<&str>,
) -> Result<(Decoder, Configured)> {
    /// What a nonzero number of experts means here.
    const EXPERTS: &str = "a mixture of experts in this architecture is not supported";
    let decoder = Decoder::read(fields)?;
    decoder.equal_value_width(fields)?;
    fields.only_count("expert_count", 0, EXPERTS)?;
    fields.only_count("expert_used_count", 0, EXPERTS)?;
    fields.without_effect("attention.layer_norm_epsilon");
    let key_value_heads = decoder.key_value_heads(fields)?;
    let rope = rope_parameters(fields, ROPE, decoder.head_width, decoder.context)?;
    for setting in window.into_iter().chain(["hidden_act"]) {
        fields.assume(setting);
    }
    let mut config = decoder.config(model_type);
    config.extend(object(json!({
        "intermediate_size": decoder.feed_forward(fields)?,
        "num_key_value_heads": key_value_heads,
        "head_dim": decoder.head_width,
        "hidden_act": "silu",
        "rms_norm_eps": fields.number("attention.layer_norm_rms_epsilon")?,
        "rope_parameters": rope,
        "use_sliding_window": false,
        "sliding_window": null,
    })));
    let geometry = decoder.geometry(key_value_heads);
    Ok((decoder, Configured { config, geometry }))
}

/// Whether the attention projections have biases.
pub(super) fn attention_bias(fields: &Fields<'_>) -> bool {
    fields.has("blk.0.attn_q.bias") || fields.has("blk.0.attn_qkv.bias")
}

/// Translates the metadata of `llama`.
fn llama(fields: &mut Fields<'_>) -> Result<Configured> {
    let (decoder, mut model) = dense(fields, "llama", Some("sliding_window"))?;
    model
        .config
        .insert("attention_bias".into(), json!(attention_bias(fields)));
    model
        .config
        .insert("mlp_bias".into(), json!(fields.has("blk.0.ffn_gate.bias")));
    if fields.has(FREQUENCY_FACTORS) {
        let factors = fields.values(FREQUENCY_FACTORS, decoder.head_width / 2)?;
        let rope = model
            .config
            .get(ROPE)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        if rope.get("rope_type") != Some(&json!("default")) {
            return Err(fields.unsupported(format!(
                "`{FREQUENCY_FACTORS}` together with another scaling of the rotary embedding"
            )));
        }
        fields.settle("rope_parameters.rope_type");
        let scaled = frequency_factors(&rope, &factors, decoder.context);
        model.config.insert(ROPE.into(), scaled.into());
    }
    Ok(model)
}

/// Translates the metadata of `qwen2`, whose projections have fixed biases.
fn qwen2(fields: &mut Fields<'_>) -> Result<Configured> {
    dense(fields, "qwen2", Some("use_sliding_window")).map(|(_, model)| model)
}

/// Translates the metadata of `qwen3`.
fn qwen3(fields: &mut Fields<'_>) -> Result<Configured> {
    let (_, mut model) = dense(fields, "qwen3", Some("use_sliding_window"))?;
    model
        .config
        .insert("attention_bias".into(), json!(attention_bias(fields)));
    Ok(model)
}

/// Translates the metadata of `smollm3`.
///
/// Without a stored pattern every fourth layer has no RoPE, as in llama.cpp.
fn smollm3(fields: &mut Fields<'_>) -> Result<Configured> {
    let (decoder, mut model) = dense(fields, "smollm3", Some("use_sliding_window"))?;
    model.config.extend(object(json!({
        "attention_bias": attention_bias(fields),
        "mlp_bias": fields.has("blk.0.ffn_gate.bias"),
        "no_rope_layer_interval": 4,
    })));
    if let Some(rotary) = fields.flags("attention.rope_pattern", decoder.blocks())? {
        // Despite its name, the original list has a one where a layer uses RoPE.
        let layers: Vec<_> = rotary.into_iter().map(u64::from).collect();
        model.config.insert("no_rope_layers".into(), json!(layers));
    } else {
        fields.assume("no_rope_layer_interval");
    }
    Ok(model)
}

/// Translates the metadata of `olmo2`, which OLMo 3 shares.
fn olmo2(fields: &mut Fields<'_>) -> Result<Configured> {
    fields.only_count(
        "attention.sliding_window",
        0,
        "OLMo 3's sliding-window attention is not supported",
    )?;
    let (_, mut model) = dense(fields, "olmo2", None)?;
    model
        .config
        .insert("attention_bias".into(), json!(attention_bias(fields)));
    Ok(model)
}

/// Llama 3's `original_max_position_embeddings` in every released model.
const LLAMA3_CONTEXT: f64 = 8192.0;

/// Llama 3's `low_freq_factor` in every released model.
const LLAMA3_LOW: f64 = 1.0;

/// Llama 3's `high_freq_factor` in every released model.
const LLAMA3_HIGH: f64 = 4.0;

/// Adds stored frequency factors to an unscaled rotary embedding.
fn frequency_factors(
    rope: &Map<String, Value>,
    factors: &[f32],
    context: u64,
) -> Map<String, Value> {
    let theta = rope
        .get("rope_theta")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let factor = factors.iter().copied().fold(1.0, f32::max);
    let mut rope = rope.clone();
    rope.extend(object(if llama3_factors_match(theta, factor, factors) {
        json!({
            "rope_type": "llama3",
            "factor": super::fields::shortest_decimal(factor),
            "low_freq_factor": LLAMA3_LOW,
            "high_freq_factor": LLAMA3_HIGH,
            "original_max_position_embeddings": LLAMA3_CONTEXT as u64,
        })
    } else {
        json!({
            "rope_type": "longrope",
            "short_factor": factors,
            "long_factor": factors,
            "original_max_position_embeddings": context,
            "attention_factor": 1.0,
        })
    }));
    rope
}

/// Whether Llama 3's parameters with the given factor produce the stored ones.
///
/// With `r = 8192 f / 2 pi` for the frequency `f` of a dimension pair, the
/// frequency is divided by 1 where `r > 4`, by `factor` where `r < 1`, and
/// between them by `1 / ((1 - s) / factor + s)` with `s = (r - 1) / 3`.
///
/// The converter computes this in F32, starting from a vectorized power. Those
/// roundings are amplified by at most `factor` in the last formula, which
/// sets the tolerance.
fn llama3_factors_match(theta: f64, factor: f32, stored: &[f32]) -> bool {
    let dimensions = 2.0 * stored.len() as f64;
    let factor = f64::from(factor);
    let tolerance = 8.0 * f64::from(f32::EPSILON) * factor;
    factor > 1.0
        && stored.iter().enumerate().all(|(pair, &stored)| {
            let frequency = theta.powf(-2.0 * pair as f64 / dimensions);
            let ratio = LLAMA3_CONTEXT * frequency / std::f64::consts::TAU;
            let blend = ((ratio - LLAMA3_LOW) / (LLAMA3_HIGH - LLAMA3_LOW)).clamp(0.0, 1.0);
            let expected = 1.0 / ((1.0 - blend) / factor + blend);
            (f64::from(stored) - expected).abs() <= tolerance * expected
        })
}

#[cfg(test)]
#[path = "llama_tests.rs"]
mod tests;
