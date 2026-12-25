//! DeepSeek-V2, DeepSeek-V3, and models with their latent attention and experts.
//!
//! The format does not say which generation a file belongs to. What tells
//! them apart is the router: only DeepSeek-V3 scores experts with a sigmoid
//! and corrects the scores with a stored bias.
//!
//! The converter writes latent attention as attention with one key and value
//! head of the latent width, so `attention.key_length` and `value_length` then
//! describe the cache; the entries ending in `_mla` hold the real head widths.
//! Files from before that change have only the former, with the real widths,
//! and keep the expansion of the latent in one tensor.
//!
//! Of `YaRN`'s two magnitude parameters the converter stores only
//! `mscale_all_dim`. Like llama.cpp, the import takes `mscale` to be equal,
//! as it is in every released model. Only for a stored zero this is not what
//! llama.cpp does, so such a file is refused.
//!
//! The router's settings and those of the experts are read if some block has
//! experts. Without any, the two generations are the same model.

use serde_json::{Map, Value, json};

use super::{
    Architecture, Configured, Fields, Pieces, Rule, Stored,
    decoder::{Decoder, Gating, ROPE, expert_scale, experts, gating, object, rope_parameters},
    fields::shortest_decimal,
    llama::{ENDS, FEED_FORWARD, NORMS},
    qwen3_moe::EXPERTS,
    rule, same,
};
use crate::checkpoint::{Result, gguf::placement::Axis};

/// `deepseek2`: DeepSeek-V2, V2.5, V3 and R1, with latent attention.
pub(super) const DEEPSEEK2: Architecture = Architecture {
    name: "deepseek2",
    configure,
    rules: &[
        ENDS,
        NORMS,
        ATTENTION,
        FEED_FORWARD,
        EXPERTS,
        SHARED_EXPERTS,
    ],
    draft_rules: &[],
};

/// Latent attention.
const ATTENTION: &[Rule] = &[
    rule(
        "blk.#.attn_q.*",
        &["model.layers.#.self_attn.q_proj.*"],
        same,
    ),
    rule(
        "blk.#.attn_q_a.*",
        &["model.layers.#.self_attn.q_a_proj.*"],
        same,
    ),
    rule(
        "blk.#.attn_q_a_norm.weight",
        &["model.layers.#.self_attn.q_a_layernorm.weight"],
        same,
    ),
    rule(
        "blk.#.attn_q_b.*",
        &["model.layers.#.self_attn.q_b_proj.*"],
        same,
    ),
    rule(
        "blk.#.attn_kv_a_mqa.*",
        &["model.layers.#.self_attn.kv_a_proj_with_mqa.*"],
        same,
    ),
    rule(
        "blk.#.attn_kv_a_norm.weight",
        &["model.layers.#.self_attn.kv_a_layernorm.weight"],
        same,
    ),
    rule(
        "blk.#.attn_kv_b.weight",
        &["model.layers.#.self_attn.kv_b_proj.weight"],
        same,
    ),
    rule(
        "blk.#.attn_k_b.weight",
        &["model.layers.#.self_attn.kv_b_proj.weight"],
        key_expansion,
    ),
    rule(
        "blk.#.attn_v_b.weight",
        &["model.layers.#.self_attn.kv_b_proj.weight"],
        value_expansion,
    ),
    rule(
        "blk.#.attn_output.*",
        &["model.layers.#.self_attn.o_proj.*"],
        same,
    ),
];

/// The router's selection bias and the shared experts, which form one network.
const SHARED_EXPERTS: &[Rule] = &[
    rule(
        "blk.#.exp_probs_b.bias",
        &["model.layers.#.mlp.gate.e_score_correction_bias"],
        same,
    ),
    rule(
        "blk.#.ffn_gate_shexp.weight",
        &["model.layers.#.mlp.shared_experts.gate_proj.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_up_shexp.weight",
        &["model.layers.#.mlp.shared_experts.up_proj.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_down_shexp.weight",
        &["model.layers.#.mlp.shared_experts.down_proj.weight"],
        same,
    ),
];

/// Why a file with `YaRN` and a magnitude of zero cannot be imported.
///
/// With the factor `f`, DeepSeek's code scales the rotary tables by
/// `m(mscale) / m(mscale_all_dim)` and the softmax by `m(mscale_all_dim)^2`,
/// where `m(s) = 1 + 0.1 s ln f`. For a zero it scales the tables alone, by a
/// `mscale` that the file does not hold. llama.cpp scales the tables by `m(1)`
/// and also the softmax by `m(1)^2` (`get_yarn_attn_factor` in
/// `llama-model.cpp`, and `deepseek2.cpp`).
const NO_MAGNITUDE: &str = "a magnitude of 0 does not tell the original model: the converter drops \
    `mscale`, on which it depends, and llama.cpp scales the rotary tables and the softmax, which \
    no original code does";

/// Translates the metadata.
fn configure(fields: &mut Fields<'_>) -> Result<Configured> {
    /// Width of a value head.
    const VALUE_WIDTH: &str = "attention.value_length";
    /// Multiplier of the logarithm in YaRN's magnitude.
    const MAGNITUDE: &str = "rope.scaling.yarn_log_multiplier";
    let mut decoder = Decoder::read(fields)?;
    let mut value_width = fields.optional_count(VALUE_WIDTH)?;
    let latent_keys = fields.optional_count("attention.key_length_mla")?;
    let latent_values = fields.optional_count("attention.value_length_mla")?;
    if let (Some(key), Some(value)) = (latent_keys, latent_values) {
        decoder.head_width = key;
        value_width = Some(value);
    }
    let value_width = fields.required(VALUE_WIDTH, value_width)?;
    let key_value_heads = decoder.key_value_heads(fields)?;
    if key_value_heads != 1 && key_value_heads != decoder.heads {
        return Err(fields.unsupported(format!(
            "latent attention with {key_value_heads} key and value heads"
        )));
    }

    let rotary = fields.optional_count("rope.dimension_count")?;
    let rotary = rotary.unwrap_or(decoder.head_width);
    let Some(unrotated) = decoder
        .head_width
        .checked_sub(rotary)
        .filter(|&width| width > 0)
    else {
        return Err(fields.invalid(
            "rope.dimension_count",
            format!("{rotary} of {} dimensions are rotated", decoder.head_width),
        ));
    };
    let mut rope = rope_parameters(fields, ROPE, rotary, decoder.context)?;
    match rope.get("rope_type").and_then(Value::as_str) {
        Some("yarn") => {
            // The file holds a tenth of the original setting in F32.
            let magnitude = fields.number(MAGNITUDE)? * 10.0;
            if magnitude == 0.0 {
                return Err(fields.invalid(MAGNITUDE, NO_MAGNITUDE));
            }
            let magnitude = json!(shortest_decimal(magnitude as f32));
            rope.insert("mscale".into(), magnitude.clone());
            rope.insert("mscale_all_dim".into(), magnitude);
            fields.settle("rope_parameters.mscale_all_dim");
        }
        // The logarithm of a factor of one is zero.
        Some("default") => fields.without_effect(MAGNITUDE),
        _ => fields.only_number(MAGNITUDE, 0.0, "a magnitude for linearly scaled positions")?,
    }

    let dense_blocks = fields
        .optional_count("leading_dense_block_count")?
        .unwrap_or(0);
    let mixture = if dense_blocks < decoder.layers {
        mixture(fields, &decoder, dense_blocks)?
    } else {
        without_experts(fields)
    };

    fields.assume("hidden_act");
    let query_rank = fields.optional_count("attention.q_lora_rank")?;
    let mut config = decoder.config(mixture.family);
    config.extend(object(json!({
        "intermediate_size": decoder.feed_forward(fields)?,
        "num_key_value_heads": decoder.heads,
        "use_mla": true,
        "q_lora_rank": query_rank.filter(|&rank| rank > 0),
        "kv_lora_rank": fields.count("attention.kv_lora_rank")?,
        "qk_nope_head_dim": unrotated,
        "qk_rope_head_dim": rotary,
        "v_head_dim": value_width,
        "attention_bias": fields.has("blk.0.attn_output.bias"),
        "hidden_act": "silu",
        "rms_norm_eps": fields.number("attention.layer_norm_rms_epsilon")?,
        "rope_parameters": rope,
        "first_k_dense_replace": dense_blocks,
        "n_routed_experts": mixture.experts,
    })));
    config.extend(mixture.settings);
    let mut geometry = decoder.geometry(key_value_heads);
    geometry.value_width = value_width;
    geometry.unrotated_width = unrotated;
    geometry.experts = mixture.experts;
    Ok(Configured { config, geometry })
}

/// What a file says about its experts.
struct Mixture {
    /// Generation that has this router, as `model_type`.
    family: &'static str,
    /// Routed experts of a block.
    experts: u64,
    /// The other settings of the original configuration.
    settings: Map<String, Value>,
}

/// Skips the entries about experts in a file whose blocks are all dense.
///
/// The converter also writes most of them for a model without experts.
fn without_experts(fields: &mut Fields<'_>) -> Mixture {
    for key in [
        "expert_count",
        "expert_used_count",
        "expert_shared_count",
        "expert_feed_forward_length",
        "expert_group_count",
        "expert_group_used_count",
        "expert_gating_func",
        "expert_weights_norm",
        "expert_weights_scale",
    ] {
        fields.without_effect(key);
    }
    Mixture {
        family: "deepseek_v2",
        experts: 0,
        settings: Map::new(),
    }
}

/// Translates the entries about experts, which follow `dense_blocks` dense blocks.
fn mixture(fields: &mut Fields<'_>, decoder: &Decoder, dense_blocks: u64) -> Result<Mixture> {
    let experts = experts(fields)?;
    let used = fields.count("expert_used_count")?;
    let expert_width = fields.uniform_count("expert_feed_forward_length", decoder.blocks())?;
    let groups = fields.optional_count("expert_group_count")?;
    let groups = fields.or_assume("n_group", groups, 1);
    let used_groups = fields.optional_count("expert_group_used_count")?;
    let used_groups = fields.or_assume("topk_group", used_groups, 1);
    // llama.cpp's rule for files of GLM-4.7-Flash without this entry.
    let glm = matches!(decoder.layers, 47 | 48) && decoder.vocabulary == 154_880;
    let default = if glm {
        Gating::Sigmoid
    } else {
        Gating::Softmax
    };
    let stated = gating(fields)?;
    let gating = fields.or_assume("scoring_func", stated, default);
    let normalized = fields
        .optional_flag("expert_weights_norm")?
        .unwrap_or(false);
    let scale = expert_scale(fields)?;
    let scale = fields.or_assume("routed_scaling_factor", scale, 1.0);
    let biased = fields.has(&format!("blk.{dense_blocks}.exp_probs_b.bias"));
    let (family, scoring, selection) = match (gating, biased) {
        (Gating::Sigmoid, true) => ("deepseek_v3", "sigmoid", "noaux_tc"),
        (Gating::Softmax, false) if groups > 1 => {
            // The original code can also ignore the groups that it states.
            fields.assume("topk_method");
            ("deepseek_v2", "softmax", "group_limited_greedy")
        }
        (Gating::Softmax, false) => ("deepseek_v2", "softmax", "greedy"),
        (Gating::Sigmoid, false) => {
            return Err(fields.unsupported("sigmoid router scores without a selection bias"));
        }
        (Gating::Softmax, true) => {
            return Err(fields.unsupported("softmax router scores with a selection bias"));
        }
    };
    if gating == Gating::Softmax && normalized && used > 1 && scale != 1.0 {
        // The original code either normalizes or scales; llama.cpp does both.
        return Err(fields.unsupported(format!(
            "normalized softmax weights of experts that are also scaled by {scale}"
        )));
    }

    let settings = object(json!({
        "moe_layer_freq": 1,
        "moe_intermediate_size": fields.required("expert_feed_forward_length", expert_width)?,
        "n_shared_experts": fields.count("expert_shared_count")?,
        "num_experts_per_tok": used,
        "n_group": groups.max(1),
        "topk_group": used_groups.max(1),
        "scoring_func": scoring,
        "topk_method": selection,
        "norm_topk_prob": normalized,
        "routed_scaling_factor": scale,
    }));
    Ok(Mixture {
        family,
        experts,
        settings,
    })
}

/// Puts the key expansion `[H, r, n]` in the leading rows of every head.
///
/// The original matrix `[H (n + v), r]` holds, for every head, `n` rows that
/// expand the latent of width `r` to a key and `v` rows for a value. The
/// converter separated the two and transposed the former.
fn key_expansion(stored: &Stored<'_>) -> Pieces {
    let [heads, rank, keys] = stored.dimensions()?;
    let head = latent_head(stored, [heads, keys, stored.geometry.value_width], rank)?;
    stored.piece(
        0,
        vec![heads * (keys + stored.geometry.value_width), rank],
        0,
        &[
            Axis::new(heads, head),
            Axis::new(rank, 1),
            Axis::new(keys, rank),
        ],
    )
}

/// Puts the value expansion `[H, v, r]` behind the key rows of every head.
fn value_expansion(stored: &Stored<'_>) -> Pieces {
    let [heads, values, rank] = stored.dimensions()?;
    let keys = stored.geometry.unrotated_width;
    let head = latent_head(stored, [heads, keys, values], rank)?;
    let piece = stored.piece_at(
        stored.name(0, 0),
        vec![heads * (keys + values), rank],
        0,
        keys * rank,
        &[Axis::new(heads, head), Axis::new(values * rank, 1)],
    )?;
    Ok(vec![piece])
}

/// Checks the head count and widths and returns the elements of one head.
fn latent_head(
    stored: &Stored<'_>,
    found: [u64; 3],
    rank: u64,
) -> std::result::Result<u64, String> {
    let geometry = stored.geometry;
    let expected = [
        geometry.heads,
        geometry.unrotated_width,
        geometry.value_width,
    ];
    let [_, keys, values] = expected;
    if found != expected {
        return Err(format!(
            "it belongs to {found:?} heads, key, and value rows, but {expected:?} were declared"
        ));
    }
    (keys + values)
        .checked_mul(rank)
        .ok_or_else(|| format!("rank {rank} is too large"))
}

#[cfg(test)]
#[path = "deepseek2_tests.rs"]
mod tests;
