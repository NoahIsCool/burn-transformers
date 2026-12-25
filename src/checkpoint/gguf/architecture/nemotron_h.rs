//! Nemotron-H, whose blocks are state-space, attention, or feed-forward layers.
//!
//! Every block has one mixer. The file does not name its kind but states two
//! widths per block: the number of key and value heads, nonzero only in
//! attention blocks, and the feed-forward width, nonzero only in feed-forward
//! blocks. A block without either is a Mamba-2 layer. Its head count is stored
//! as `ssm.time_step_rank` and the width of all heads as `ssm.inner_size`.
//!
//! Attention has no positional embedding. The converter nevertheless reorders
//! queries and keys as for the Llama graph and writes RoPE entries, which have
//! no effect.
//!
//! The draft head, one attention and one mixture block in the original, is a
//! single block here.

use serde_json::{Map, Value, json};

use super::{
    Architecture, Configured, Fields, Pieces, Rule, Stored, ValueChange, changed, convolution,
    decoder::{Decoder, Gating, expert_scale, experts as expert_count, gating, object},
    experts, keys, queries, rotary_query_key_value, rule, same, vector,
};
use crate::checkpoint::Result;

/// `nemotron_h`: models without experts.
pub(super) const NEMOTRON_H: Architecture = Architecture {
    name: "nemotron_h",
    configure,
    rules: RULES,
    draft_rules: &[],
};

/// `nemotron_h_moe`: models with experts in their feed-forward blocks.
pub(super) const NEMOTRON_H_MOE: Architecture = Architecture {
    name: "nemotron_h_moe",
    configure,
    rules: RULES,
    draft_rules: DRAFT,
};

/// Rules of both architectures.
const RULES: &[&[Rule]] = &[ENDS, STATE_SPACE, ATTENTION, FEED_FORWARD];

/// Token embedding, the norm of every block, final norm, and output layer.
const ENDS: &[Rule] = &[
    rule("token_embd.weight", &["backbone.embeddings.weight"], same),
    rule(
        "blk.#.attn_norm.weight",
        &["backbone.layers.#.norm.weight"],
        same,
    ),
    rule("output_norm.weight", &["backbone.norm_f.weight"], same),
    rule("output.weight", &["lm_head.weight"], same),
];

/// Mamba-2 layers.
const STATE_SPACE: &[Rule] = &[
    rule(
        "blk.#.ssm_in.weight",
        &["backbone.layers.#.mixer.in_proj.weight"],
        same,
    ),
    rule(
        "blk.#.ssm_conv1d.weight",
        &["backbone.layers.#.mixer.conv1d.weight"],
        convolution,
    ),
    rule(
        "blk.#.ssm_conv1d.bias",
        &["backbone.layers.#.mixer.conv1d.bias"],
        same,
    ),
    rule(
        "blk.#.ssm_dt.bias",
        &["backbone.layers.#.mixer.dt_bias"],
        same,
    ),
    rule(
        "blk.#.ssm_a",
        &["backbone.layers.#.mixer.A_log"],
        state_matrix,
    ),
    rule("blk.#.ssm_d", &["backbone.layers.#.mixer.D"], vector),
    rule(
        "blk.#.ssm_norm.weight",
        &["backbone.layers.#.mixer.norm.weight"],
        vector,
    ),
    rule(
        "blk.#.ssm_out.weight",
        &["backbone.layers.#.mixer.out_proj.weight"],
        same,
    ),
];

/// Attention layers.
const ATTENTION: &[Rule] = &[
    rule(
        "blk.#.attn_q.*",
        &["backbone.layers.#.mixer.q_proj.*"],
        queries,
    ),
    rule(
        "blk.#.attn_k.*",
        &["backbone.layers.#.mixer.k_proj.*"],
        keys,
    ),
    rule(
        "blk.#.attn_v.*",
        &["backbone.layers.#.mixer.v_proj.*"],
        same,
    ),
    rule(
        "blk.#.attn_qkv.*",
        &[
            "backbone.layers.#.mixer.q_proj.*",
            "backbone.layers.#.mixer.k_proj.*",
            "backbone.layers.#.mixer.v_proj.*",
        ],
        rotary_query_key_value,
    ),
    rule(
        "blk.#.attn_output.*",
        &["backbone.layers.#.mixer.o_proj.*"],
        same,
    ),
];

/// Dense feed-forward layers and mixtures of experts.
const FEED_FORWARD: &[Rule] = &[
    rule(
        "blk.#.ffn_up.*",
        &["backbone.layers.#.mixer.up_proj.*"],
        same,
    ),
    rule(
        "blk.#.ffn_down.*",
        &["backbone.layers.#.mixer.down_proj.*"],
        same,
    ),
    rule(
        "blk.#.ffn_gate_inp.weight",
        &["backbone.layers.#.mixer.gate.weight"],
        same,
    ),
    rule(
        "blk.#.exp_probs_b.bias",
        &["backbone.layers.#.mixer.gate.e_score_correction_bias"],
        same,
    ),
    rule(
        "blk.#.ffn_up_exps.weight",
        &["backbone.layers.#.mixer.experts.%.up_proj.weight"],
        experts,
    ),
    rule(
        "blk.#.ffn_down_exps.weight",
        &["backbone.layers.#.mixer.experts.%.down_proj.weight"],
        experts,
    ),
    rule(
        "blk.#.ffn_up_shexp.weight",
        &["backbone.layers.#.mixer.shared_experts.up_proj.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_down_shexp.weight",
        &["backbone.layers.#.mixer.shared_experts.down_proj.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_latent_down.weight",
        &["backbone.layers.#.mixer.fc1_latent_proj.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_latent_up.weight",
        &["backbone.layers.#.mixer.fc2_latent_proj.weight"],
        same,
    ),
];

/// The draft head's attention block, then its mixture block.
///
/// Its original names have fixed numbers, so a second stored block would claim
/// the same tensors and be refused.
const DRAFT: &[Rule] = &[
    rule(
        "blk.#.nextn.enorm.weight",
        &["mtp.layers.0.enorm.weight"],
        same,
    ),
    rule(
        "blk.#.nextn.hnorm.weight",
        &["mtp.layers.0.hnorm.weight"],
        same,
    ),
    rule(
        "blk.#.nextn.eh_proj.weight",
        &["mtp.layers.0.eh_proj.weight"],
        same,
    ),
    rule(
        "blk.#.attn_norm.weight",
        &["mtp.layers.0.norm.weight"],
        same,
    ),
    rule("blk.#.attn_q.*", &["mtp.layers.0.mixer.q_proj.*"], queries),
    rule("blk.#.attn_k.*", &["mtp.layers.0.mixer.k_proj.*"], keys),
    rule("blk.#.attn_v.*", &["mtp.layers.0.mixer.v_proj.*"], same),
    rule(
        "blk.#.attn_qkv.*",
        &[
            "mtp.layers.0.mixer.q_proj.*",
            "mtp.layers.0.mixer.k_proj.*",
            "mtp.layers.0.mixer.v_proj.*",
        ],
        rotary_query_key_value,
    ),
    rule(
        "blk.#.attn_output.*",
        &["mtp.layers.0.mixer.o_proj.*"],
        same,
    ),
    rule(
        "blk.#.post_attention_norm.weight",
        &["mtp.layers.1.norm.weight"],
        same,
    ),
    rule(
        "blk.#.nextn.shared_head_norm.weight",
        &["mtp.layers.1.final_layernorm.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_gate_inp.weight",
        &["mtp.layers.1.mixer.gate.weight"],
        same,
    ),
    rule(
        "blk.#.exp_probs_b.bias",
        &["mtp.layers.1.mixer.gate.e_score_correction_bias"],
        same,
    ),
    rule(
        "blk.#.ffn_up_exps.weight",
        &["mtp.layers.1.mixer.experts.%.up_proj.weight"],
        experts,
    ),
    rule(
        "blk.#.ffn_down_exps.weight",
        &["mtp.layers.1.mixer.experts.%.down_proj.weight"],
        experts,
    ),
    rule(
        "blk.#.ffn_up_shexp.weight",
        &["mtp.layers.1.mixer.shared_experts.up_proj.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_down_shexp.weight",
        &["mtp.layers.1.mixer.shared_experts.down_proj.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_latent_down.weight",
        &["mtp.layers.1.mixer.fc1_latent_proj.weight"],
        same,
    ),
    rule(
        "blk.#.ffn_latent_up.weight",
        &["mtp.layers.1.mixer.fc2_latent_proj.weight"],
        same,
    ),
];

/// The logarithm of the state matrix, stored as its negated exponential.
fn state_matrix(stored: &Stored<'_>) -> Pieces {
    changed(vector(stored), ValueChange::LogOfNegated)
}

/// Translates the metadata of both architectures.
fn configure(fields: &mut Fields<'_>) -> Result<Configured> {
    /// Key and value heads of every block.
    const KEY_VALUE_HEADS: &str = "attention.head_count_kv";
    /// Feed-forward width of every block.
    const WIDTH: &str = "feed_forward_length";
    let decoder = Decoder::read_with_draft(fields)?;
    decoder.equal_value_width(fields)?;
    for key in ["rope.dimension_count", "rope.freq_base"] {
        fields.without_effect(key);
    }
    let blocks = decoder.blocks();
    let heads = fields.per_block(KEY_VALUE_HEADS, blocks)?;
    let heads = fields.required(KEY_VALUE_HEADS, heads)?;
    let widths = fields.per_block(WIDTH, blocks)?;
    let widths = fields.required(WIDTH, widths)?;
    let mixture = fields.optional_count("expert_count")?.unwrap_or(0) > 0;

    let layers = decoder.layers as usize;
    let mut kinds = Vec::with_capacity(layers);
    for (block, (&heads, &width)) in heads.iter().zip(&widths).take(layers).enumerate() {
        kinds.push(match (heads, width) {
            (0, 0) => "linear_attention",
            (_, 0) => "full_attention",
            (0, _) if mixture => "moe",
            (0, _) => "mlp",
            _ => {
                return Err(fields.unsupported(format!(
                    "attention and feed-forward layers in one block (number {block})"
                )));
            }
        });
    }
    let key_value_heads = single_nonzero(fields, KEY_VALUE_HEADS, &heads)?;
    let width = single_nonzero(fields, WIDTH, &widths)?;

    fields.assume("mlp_hidden_act");
    let mut config = decoder.config("nemotron_h");
    config.extend(object(json!({
        "layers_block_type": kinds,
        "num_key_value_heads": key_value_heads.unwrap_or(decoder.heads),
        "head_dim": decoder.head_width,
        "layer_norm_epsilon": epsilon(fields)?,
        "mlp_hidden_act": "relu2",
        "num_nextn_predict_layers": decoder.draft_layers,
    })));
    // The first block of a kind shows whether all of them have biases.
    let first = |kind| kinds.iter().position(|&other| other == kind);
    let has_bias = |kind, tensor| {
        first(kind).is_some_and(|block| fields.has(&format!("blk.{block}.{tensor}.bias")))
    };
    config.extend(object(json!({
        "attention_bias": has_bias("full_attention", "attn_output"),
        "mlp_bias": has_bias("mlp", "ffn_up"),
        "use_conv_bias": has_bias("linear_attention", "ssm_conv1d"),
        "use_bias": false,
    })));
    if let Some(width) = width.filter(|_| !mixture) {
        config.insert("intermediate_size".into(), json!(width));
    }
    state_space(fields, &mut config)?;

    let mut geometry = decoder.geometry(key_value_heads.unwrap_or(decoder.heads));
    if mixture {
        geometry.experts = mixture_of_experts(fields, blocks, width, &mut config)?;
    }
    Ok(Configured { config, geometry })
}

/// Reads the epsilon of all norms, which the file can state twice.
fn epsilon(fields: &mut Fields<'_>) -> Result<f64> {
    /// Entry that every file has.
    const EPSILON: &str = "attention.layer_norm_epsilon";
    let epsilon = fields.number(EPSILON)?;
    match fields.optional_number("attention.layer_norm_rms_epsilon")? {
        Some(other) if other != epsilon => {
            Err(fields.unsupported(format!("norms with the epsilons {epsilon} and {other}")))
        }
        _ => Ok(epsilon),
    }
}

/// Returns the one nonzero value of a per-block entry, if any.
fn single_nonzero(fields: &Fields<'_>, key: &str, values: &[u64]) -> Result<Option<u64>> {
    let mut nonzero = values.iter().copied().filter(|&value| value != 0);
    let first = nonzero.next();
    match nonzero.find(|&value| Some(value) != first) {
        None => Ok(first),
        Some(other) => Err(fields.unsupported(format!(
            "blocks with different values of `{key}` ({} and {other})",
            first.unwrap_or(0)
        ))),
    }
}

/// Reads the sizes of the Mamba-2 layers.
fn state_space(fields: &mut Fields<'_>, config: &mut Map<String, Value>) -> Result<()> {
    /// Width of all heads together.
    const INNER: &str = "ssm.inner_size";
    let heads = fields.count("ssm.time_step_rank")?;
    let inner = fields.count(INNER)?;
    if heads == 0 || !inner.is_multiple_of(heads) {
        return Err(fields.invalid(
            INNER,
            format!("{inner} cannot be divided into {heads} state-space heads"),
        ));
    }
    config.extend(object(json!({
        "mamba_num_heads": heads,
        "mamba_head_dim": inner / heads,
        "ssm_state_size": fields.count("ssm.state_size")?,
        "n_groups": fields.count("ssm.group_count")?,
        "conv_kernel": fields.count("ssm.conv_kernel")?,
    })));
    Ok(())
}

/// Reads the mixture's settings and returns the number of experts.
///
/// Files without an expert width divide the feed-forward width among the
/// selected experts, as llama.cpp does.
fn mixture_of_experts(
    fields: &mut Fields<'_>,
    blocks: u64,
    width: Option<u64>,
    config: &mut Map<String, Value>,
) -> Result<u64> {
    /// Experts selected per token.
    const USED: &str = "expert_used_count";
    let experts = expert_count(fields)?;
    let used = fields.uniform_count(USED, blocks)?;
    let used = fields.required(USED, used)?;
    let expert_width = match fields.per_block("expert_feed_forward_length", blocks)? {
        Some(widths) => single_nonzero(fields, "expert_feed_forward_length", &widths)?,
        None => width.unwrap_or(0).checked_div(used),
    };
    if gating(fields)? == Some(Gating::Softmax) {
        return Err(fields.unsupported("softmax router scores"));
    }
    let normalized = fields.optional_flag("expert_weights_norm")?;
    let scale = expert_scale(fields)?;
    let groups = fields.optional_count("expert_group_count")?;
    let groups = fields.or_assume("n_group", groups, 1);
    let used_groups = fields.optional_count("expert_group_used_count")?;
    let used_groups = fields.or_assume("topk_group", used_groups, 1);
    config.extend(object(json!({
        "n_routed_experts": experts,
        "num_experts_per_tok": used,
        "moe_intermediate_size": expert_width.unwrap_or(0),
        "n_shared_experts": fields.optional_count("expert_shared_count")?.unwrap_or(1),
        "moe_shared_expert_intermediate_size": fields.count("expert_shared_feed_forward_length")?,
        "moe_latent_size": fields.optional_count("moe_latent_size")?.filter(|&size| size > 0),
        "norm_topk_prob": fields.or_assume("norm_topk_prob", normalized, false),
        "routed_scaling_factor": fields.or_assume("routed_scaling_factor", scale, 1.0),
        "n_group": groups.max(1),
        "topk_group": used_groups.max(1),
    })));
    Ok(experts)
}

#[cfg(test)]
#[path = "nemotron_h_tests.rs"]
mod tests;
