//! Dense Qwen3.5, whose layers alternate gated delta nets and attention.
//!
//! # Linear attention
//!
//! The metadata describe the delta net in terms of a state-space model:
//! `ssm.state_size` is the width of a key head, `ssm.group_count` the number
//! `K` of key heads, `ssm.time_step_rank` the number `V` of value heads, and
//! `ssm.inner_size` the width of all value heads together.
//!
//! With `V = r K`, the original numbers the value heads of one key head
//! consecutively, `v = r k + j`. The converter renumbers them to `v' = K j + k`,
//! so that key heads can be repeated by broadcasting. That applies to every
//! tensor with a value-head dimension.
//!
//! Newer converters join tensors that multiply the same input: `attn_qkv` with
//! the gate, and the write strength `beta` with the decay `alpha`.
//!
//! # Draft head
//!
//! Blocks after the model's own hold the multi-token prediction head. The
//! first of them also carries the tensors that all of its layers share.

use serde_json::{Map, Value, json};

use super::{
    Architecture, Configured, Fields, Geometry, Pieces, Rule, Stored, ValueChange, changed,
    decoder::{Decoder, ROPE, object, rope_parameters},
    llama::{FEED_FORWARD, VALUE_OUTPUT, attention_bias},
    rule, same, shifted,
};
use crate::checkpoint::{Result, gguf::placement::Axis};

/// `qwen35`: the dense Qwen3.5 models.
pub(super) const QWEN35: Architecture = Architecture {
    name: "qwen35",
    configure,
    rules: &[
        ENDS,
        NORMS,
        LINEAR_ATTENTION,
        QUERY_KEY,
        VALUE_OUTPUT,
        FEED_FORWARD,
    ],
    draft_rules: DRAFT,
};

/// Token embedding, final norm, and output layer.
const ENDS: &[Rule] = &[
    rule("token_embd.weight", &["model.embed_tokens.weight"], same),
    rule("output_norm.weight", &["model.norm.weight"], shifted),
    rule("output.weight", &["lm_head.weight"], same),
];

/// Norms of the residual stream and of attention queries and keys.
const NORMS: &[Rule] = &[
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

/// Query and key projections of the attention layers.
///
/// Those of other models can also be joined with the values as `attn_qkv`.
/// Here that name belongs to the delta nets.
const QUERY_KEY: &[Rule] = &[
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
];

/// Gated delta net.
const LINEAR_ATTENTION: &[Rule] = &[
    rule(
        "blk.#.attn_qkv.weight",
        &["model.layers.#.linear_attn.in_proj_qkv.weight"],
        projections,
    ),
    rule(
        "blk.#.attn_gate.weight",
        &["model.layers.#.linear_attn.in_proj_z.weight"],
        gate,
    ),
    rule(
        "blk.#.attn_qkv_gate.weight",
        &[
            "model.layers.#.linear_attn.in_proj_qkv.weight",
            "model.layers.#.linear_attn.in_proj_z.weight",
        ],
        projections_and_gate,
    ),
    rule(
        "blk.#.ssm_beta.weight",
        &["model.layers.#.linear_attn.in_proj_b.weight"],
        per_value_head,
    ),
    rule(
        "blk.#.ssm_alpha.weight",
        &["model.layers.#.linear_attn.in_proj_a.weight"],
        per_value_head,
    ),
    rule(
        "blk.#.ssm_beta_alpha.weight",
        &[
            "model.layers.#.linear_attn.in_proj_b.weight",
            "model.layers.#.linear_attn.in_proj_a.weight",
        ],
        beta_and_alpha,
    ),
    rule(
        "blk.#.ssm_conv1d.weight",
        &["model.layers.#.linear_attn.conv1d.weight"],
        convolution,
    ),
    rule(
        "blk.#.ssm_dt.bias",
        &["model.layers.#.linear_attn.dt_bias"],
        per_value_head,
    ),
    rule("blk.#.ssm_a", &["model.layers.#.linear_attn.A_log"], decay),
    rule(
        "blk.#.ssm_norm.weight",
        &["model.layers.#.linear_attn.norm.weight"],
        same,
    ),
    rule(
        "blk.#.ssm_out.weight",
        &["model.layers.#.linear_attn.out_proj.weight"],
        output,
    ),
];

/// Multi-token prediction head, whose layers use ordinary attention.
const DRAFT: &[Rule] = &[
    rule("blk.#.nextn.eh_proj.weight", &["mtp.fc.weight"], shared),
    rule(
        "blk.#.nextn.enorm.weight",
        &["mtp.pre_fc_norm_embedding.weight"],
        shared_norm,
    ),
    rule(
        "blk.#.nextn.hnorm.weight",
        &["mtp.pre_fc_norm_hidden.weight"],
        shared_norm,
    ),
    rule(
        "blk.#.nextn.shared_head_norm.weight",
        &["mtp.norm.weight"],
        shared_norm,
    ),
    rule(
        "blk.#.attn_norm.weight",
        &["mtp.layers.#.input_layernorm.weight"],
        shifted,
    ),
    rule(
        "blk.#.post_attention_norm.weight",
        &["mtp.layers.#.post_attention_layernorm.weight"],
        shifted,
    ),
    rule(
        "blk.#.attn_q_norm.weight",
        &["mtp.layers.#.self_attn.q_norm.weight"],
        shifted,
    ),
    rule(
        "blk.#.attn_k_norm.weight",
        &["mtp.layers.#.self_attn.k_norm.weight"],
        shifted,
    ),
    rule("blk.#.attn_q.*", &["mtp.layers.#.self_attn.q_proj.*"], same),
    rule("blk.#.attn_k.*", &["mtp.layers.#.self_attn.k_proj.*"], same),
    rule("blk.#.attn_v.*", &["mtp.layers.#.self_attn.v_proj.*"], same),
    rule(
        "blk.#.attn_output.*",
        &["mtp.layers.#.self_attn.o_proj.*"],
        same,
    ),
    rule("blk.#.ffn_gate.*", &["mtp.layers.#.mlp.gate_proj.*"], same),
    rule("blk.#.ffn_up.*", &["mtp.layers.#.mlp.up_proj.*"], same),
    rule("blk.#.ffn_down.*", &["mtp.layers.#.mlp.down_proj.*"], same),
];

/// Translates the metadata.
fn configure(fields: &mut Fields<'_>) -> Result<Configured> {
    /// Which layers use linear attention.
    const LINEAR: &str = "attention.recurrent_layers";
    let decoder = Decoder::read_with_draft(fields)?;
    decoder.equal_value_width(fields)?;
    let key_value_heads = decoder.key_value_heads(fields)?;

    let interval = fields.optional_count("full_attention_interval")?;
    let interval = interval.unwrap_or(4).max(1);
    let linear = fields.flags(LINEAR, decoder.blocks())?.unwrap_or_else(|| {
        (1..=decoder.blocks())
            .map(|number| number <= decoder.layers && !number.is_multiple_of(interval))
            .collect()
    });
    let (linear, draft) = linear.split_at(decoder.layers as usize);
    if draft.contains(&true) {
        return Err(fields.unsupported("linear attention in the draft head"));
    }
    let layer_types: Vec<_> = linear
        .iter()
        .map(|&linear| {
            if linear {
                "linear_attention"
            } else {
                "full_attention"
            }
        })
        .collect();

    let key_heads = fields.count("ssm.group_count")?;
    let value_heads = fields.count("ssm.time_step_rank")?;
    let inner = fields.count("ssm.inner_size")?;
    if key_heads == 0 || value_heads == 0 || !value_heads.is_multiple_of(key_heads) {
        return Err(fields.invalid(
            "ssm.time_step_rank",
            format!("{value_heads} value heads cannot be shared among {key_heads} key heads"),
        ));
    }
    if !inner.is_multiple_of(value_heads) {
        return Err(fields.invalid(
            "ssm.inner_size",
            format!("{inner} cannot be divided into {value_heads} value heads"),
        ));
    }
    let mut geometry = decoder.geometry(key_value_heads);
    geometry.linear_heads = key_heads;
    geometry.linear_head_width = fields.count("ssm.state_size")?;
    geometry.linear_value_heads = value_heads;
    geometry.linear_value_width = inner / value_heads;

    fields.assume("hidden_act");
    let mut config = decoder.config("qwen3_5_text");
    config.extend(object(json!({
        "intermediate_size": decoder.feed_forward(fields)?,
        "num_key_value_heads": key_value_heads,
        "head_dim": decoder.head_width,
        "hidden_act": "silu",
        "rms_norm_eps": fields.number("attention.layer_norm_rms_epsilon")?,
        "attention_bias": attention_bias(fields),
        "attn_output_gate": true,
        "rope_parameters": rotary(fields, &decoder)?,
        "full_attention_interval": interval,
        "layer_types": layer_types,
        "linear_conv_kernel_dim": fields.count("ssm.conv_kernel")?,
        "linear_key_head_dim": geometry.linear_head_width,
        "linear_value_head_dim": geometry.linear_value_width,
        "linear_num_key_heads": key_heads,
        "linear_num_value_heads": value_heads,
        "mtp_num_hidden_layers": decoder.draft_layers,
        "mtp_use_dedicated_embeddings": false,
        "mlp_only_layers": [],
    })));
    Ok(Configured { config, geometry })
}

/// Reads the partial rotary embedding with its sections for image positions.
fn rotary(fields: &mut Fields<'_>, decoder: &Decoder) -> Result<Map<String, Value>> {
    /// Frequencies for the time, height, and width of an image patch.
    const SECTIONS: &str = "rope.dimension_sections";
    /// Part of the head width that is rotated.
    const FRACTION: &str = "rope_parameters.partial_rotary_factor";
    let dimensions = fields.optional_count("rope.dimension_count")?;
    let dimensions = fields.or_assume(FRACTION, dimensions, decoder.head_width);
    let mut rope = rope_parameters(fields, ROPE, dimensions, decoder.context)?;
    let sections = fields.counts(SECTIONS)?;
    let sections = fields.required(SECTIONS, sections)?;
    let [time, height, width, 0] = sections[..] else {
        return Err(fields.unsupported(format!(
            "rotary sections {sections:?} instead of three followed by a zero"
        )));
    };
    rope.insert("mrope_section".into(), json!([time, height, width]));
    rope.insert("mrope_interleaved".into(), json!(true));
    rope.insert(
        "partial_rotary_factor".into(),
        json!(rotary_fraction(dimensions, decoder.head_width)),
    );
    Ok(rope)
}

/// Returns the fraction `p` for which `floor(p width)` is `dimensions`.
///
/// The configuration states the fraction. The rounded quotient can lie just
/// below the exact one, and its product with the width then below the count.
fn rotary_fraction(dimensions: u64, width: u64) -> f64 {
    let (dimensions, width) = (dimensions as f64, width as f64);
    let fraction = dimensions / width;
    if fraction * width < dimensions {
        fraction.next_up()
    } else {
        fraction
    }
}

/// Returns the digits of the value heads' rows in the file's order.
///
/// Every head has `width` rows of `columns` elements, and the strides are
/// those of the original order.
const fn value_heads(geometry: &Geometry, width: u64, columns: u64) -> [Axis; 4] {
    let head = width * columns;
    let per_key_head = geometry.linear_value_heads / geometry.linear_heads;
    [
        Axis::new(per_key_head, head),
        Axis::new(geometry.linear_heads, per_key_head * head),
        Axis::new(width, columns),
        Axis::new(columns, 1),
    ]
}

/// Describes `first` rows in place, followed by `width` rows of each value head.
///
/// `row` is the shape of one row. The run starts at row `begin` of the stored
/// tensor.
fn rows_of_heads(
    stored: &Stored<'_>,
    index: usize,
    row: &[u64],
    begin: u64,
    first: u64,
    width: u64,
) -> Pieces {
    let columns = row.iter().product();
    let rows = first + stored.geometry.linear_value_heads * width;
    let shape = [&[rows], row].concat();
    let in_place = stored.piece_at(
        stored.name(index, 0),
        shape.clone(),
        begin * columns,
        0,
        &[Axis::new(first * columns, 1)],
    )?;
    let reordered = stored.piece_at(
        stored.name(index, 0),
        shape,
        (begin + first) * columns,
        first * columns,
        &value_heads(stored.geometry, width, columns),
    )?;
    Ok(if first == 0 {
        vec![reordered]
    } else {
        vec![in_place, reordered]
    })
}

/// Rows of the queries and keys of all key heads together.
const fn query_key_rows(geometry: &Geometry) -> u64 {
    2 * (geometry.linear_heads * geometry.linear_head_width)
}

/// Rows of all value heads together.
const fn value_rows(geometry: &Geometry) -> u64 {
    geometry.linear_value_heads * geometry.linear_value_width
}

/// The joint projection of queries, keys, and values.
fn projections(stored: &Stored<'_>) -> Pieces {
    let geometry = stored.geometry;
    let first = query_key_rows(geometry);
    let row = stored.row_shape(first + value_rows(geometry))?;
    rows_of_heads(stored, 0, row, 0, first, geometry.linear_value_width)
}

/// The projection of the output gate, which has the width of the values.
fn gate(stored: &Stored<'_>) -> Pieces {
    let geometry = stored.geometry;
    let row = stored.row_shape(value_rows(geometry))?;
    rows_of_heads(stored, 0, row, 0, 0, geometry.linear_value_width)
}

/// The joint projection with the gate's rows behind it.
fn projections_and_gate(stored: &Stored<'_>) -> Pieces {
    let geometry = stored.geometry;
    let first = query_key_rows(geometry);
    let values = value_rows(geometry);
    let row = stored.row_shape(first + 2 * values)?;
    let width = geometry.linear_value_width;
    let mut pieces = rows_of_heads(stored, 0, row, 0, first, width)?;
    pieces.extend(rows_of_heads(stored, 1, row, first + values, 0, width)?);
    Ok(pieces)
}

/// One row, or one number, for every value head.
fn per_value_head(stored: &Stored<'_>) -> Pieces {
    let row = stored.row_shape(stored.geometry.linear_value_heads)?;
    rows_of_heads(stored, 0, row, 0, 0, 1)
}

/// The rows of `beta` followed by those of `alpha`.
fn beta_and_alpha(stored: &Stored<'_>) -> Pieces {
    let heads = stored.geometry.linear_value_heads;
    let row = stored.row_shape(2 * heads)?;
    let mut pieces = rows_of_heads(stored, 0, row, 0, 0, 1)?;
    pieces.extend(rows_of_heads(stored, 1, row, heads, 0, 1)?);
    Ok(pieces)
}

/// The logarithm of each value head's decay, stored as its negated exponential.
fn decay(stored: &Stored<'_>) -> Pieces {
    changed(per_value_head(stored), ValueChange::LogOfNegated)
}

/// The convolution over queries, keys, and values, without its channel dimension.
fn convolution(stored: &Stored<'_>) -> Pieces {
    let [_, _] = stored.dimensions()?;
    let mut pieces = projections(stored)?;
    for piece in &mut pieces {
        piece.shape.insert(1, 1);
    }
    Ok(pieces)
}

/// The output projection, whose columns belong to the value heads.
fn output(stored: &Stored<'_>) -> Pieces {
    let geometry = stored.geometry;
    let [rows, columns] = stored.dimensions()?;
    if columns != value_rows(geometry) {
        return Err(format!(
            "it has {columns} columns instead of {}",
            value_rows(geometry)
        ));
    }
    let [per_key_head, key_heads, width, _] = value_heads(geometry, geometry.linear_value_width, 1);
    stored.piece(
        0,
        stored.shape.to_vec(),
        0,
        &[Axis::new(rows, columns), per_key_head, key_heads, width],
    )
}

/// A tensor that all layers of the draft head share, stored with the first.
fn shared(stored: &Stored<'_>) -> Pieces {
    if stored.found.block != 0 {
        return Err("only the first block of the draft head can hold it".into());
    }
    same(stored)
}

/// A shared norm of the draft head.
fn shared_norm(stored: &Stored<'_>) -> Pieces {
    changed(shared(stored), ValueChange::SubtractOne)
}

#[cfg(test)]
#[path = "qwen35_tests.rs"]
mod tests;
