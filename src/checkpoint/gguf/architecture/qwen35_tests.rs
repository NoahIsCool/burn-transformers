//! Tests of the delta-net tensors and the layer pattern of Qwen3.5.

use proptest::prelude::*;

use super::{
    super::tests::{Origin, assumed, configured, refusal, trace},
    *,
};
use crate::checkpoint::gguf::test_support::{GgufBuilder, tiny_decoder};

/// Two key heads of width three, each with three value heads of width two.
const HEADS: Geometry = Geometry {
    layers: 2,
    draft_layers: 0,
    heads: 2,
    key_value_heads: 1,
    head_width: 4,
    value_width: 4,
    unrotated_width: 0,
    experts: 0,
    linear_heads: 2,
    linear_head_width: 3,
    linear_value_heads: 6,
    linear_value_width: 2,
};

/// Stored rows of the value heads in their original order, from row `first`.
///
/// The converter (`_reorder_v_heads`) reshapes the rows to `[K, r, width]` and
/// exchanges the first two dimensions, so the head `j` of key head `k` is
/// stored as head `K j + k`.
fn value_head_rows(first: u64, width: u64) -> Vec<u64> {
    let heads = (0..2).flat_map(|key| (0..3).map(move |value| 2 * value + key));
    heads
        .flat_map(|head| (0..width).map(move |row| first + head * width + row))
        .collect()
}

/// Expands rows to elements.
fn elements(rows: &[u64], columns: u64) -> Vec<u64> {
    rows.iter()
        .flat_map(|row| (0..columns).map(move |column| row * columns + column))
        .collect()
}

/// Applies the rule for a stored tensor of block 1.
fn traced(stored: &str, shape: &[u64]) -> Vec<Origin> {
    traced_for(&HEADS, stored, shape)
}

/// Applies the rule for a stored tensor of block 1 of a model of other sizes.
fn traced_for(geometry: &Geometry, stored: &str, shape: &[u64]) -> Vec<Origin> {
    let rule = LINEAR_ATTENTION
        .iter()
        .find(|rule| rule.stored == format!("blk.#.{stored}"))
        .unwrap();
    let mut origins = trace(rule.build, rule.original, geometry, shape).unwrap();
    rule.original
        .iter()
        .map(|name| origins.remove(&name.replace('#', "1")).unwrap())
        .collect()
}

/// Every tensor with a value-head dimension returns to the original order.
#[test]
fn value_heads_return_to_their_original_order() {
    // Twelve rows of queries and keys stay, twelve of values move.
    let joint: Vec<_> = (0..12).chain(value_head_rows(12, 2)).collect();
    assert_eq!(
        traced("attn_qkv.weight", &[24, 5]),
        [(vec![24, 5], elements(&joint, 5))]
    );
    assert_eq!(
        traced("ssm_conv1d.weight", &[24, 4]),
        [(vec![24, 1, 4], elements(&joint, 4))]
    );
    assert_eq!(
        traced("attn_gate.weight", &[12, 5]),
        [(vec![12, 5], elements(&value_head_rows(0, 2), 5))]
    );
    for name in ["ssm_beta.weight", "ssm_alpha.weight"] {
        assert_eq!(
            traced(name, &[6, 5]),
            [(vec![6, 5], elements(&value_head_rows(0, 1), 5))]
        );
    }
    for name in ["ssm_dt.bias", "ssm_a"] {
        assert_eq!(traced(name, &[6]), [(vec![6], value_head_rows(0, 1))]);
    }
    // Here the columns belong to the heads.
    let columns = value_head_rows(0, 2);
    let output = (0..5).flat_map(|row| columns.iter().map(move |column| row * 12 + column));
    assert_eq!(
        traced("ssm_out.weight", &[5, 12]),
        [(vec![5, 12], output.collect())]
    );
}

/// Joined tensors contain the same rows as separate ones.
#[test]
fn joined_tensors_are_separated() {
    let joint: Vec<_> = (0..12).chain(value_head_rows(12, 2)).collect();
    assert_eq!(
        traced("attn_qkv_gate.weight", &[36, 5]),
        [
            (vec![24, 5], elements(&joint, 5)),
            (vec![12, 5], elements(&value_head_rows(24, 2), 5)),
        ]
    );
    assert_eq!(
        traced("ssm_beta_alpha.weight", &[12, 5]),
        [
            (vec![6, 5], elements(&value_head_rows(0, 1), 5)),
            (vec![6, 5], elements(&value_head_rows(6, 1), 5)),
        ]
    );
}

/// The rows of a single value head are found although no header states them.
#[test]
fn a_single_value_head_is_supported() {
    let geometry = Geometry {
        linear_heads: 1,
        linear_value_heads: 1,
        ..HEADS
    };
    let traced = |name, shape: &[u64]| traced_for(&geometry, name, shape);
    let in_order = |shape: &[u64], first| {
        let elements: u64 = shape.iter().product();
        (shape.to_vec(), (first..first + elements).collect())
    };
    assert_eq!(traced("ssm_beta.weight", &[5]), [in_order(&[1, 5], 0)]);
    assert_eq!(
        traced("ssm_beta_alpha.weight", &[2, 5]),
        [in_order(&[1, 5], 0), in_order(&[1, 5], 5)]
    );
    assert_eq!(traced("ssm_dt.bias", &[1]), [in_order(&[1], 0)]);
    assert_eq!(traced("attn_qkv.weight", &[8, 5]), [in_order(&[8, 5], 0)]);
}

/// A tensor of another size than the declared heads need is refused.
#[test]
fn other_sizes_are_refused() {
    for rule in LINEAR_ATTENTION {
        if rule.stored == "blk.#.ssm_norm.weight" {
            continue;
        }
        let reason = trace(rule.build, rule.original, &HEADS, &[7, 7]).unwrap_err();
        let expected = if rule.stored == "blk.#.ssm_out.weight" {
            "it has 7 columns instead of 12"
        } else {
            "its shape is [7, 7], but"
        };
        assert!(reason.contains(expected), "{}: {reason}", rule.stored);
    }
}

/// Tensors that the draft head has once belong to its first block.
#[test]
fn shared_draft_tensors_belong_to_the_first_block() {
    let found = |block| {
        shared_norm(&Stored {
            shape: &[8],
            geometry: &HEADS,
            original: &["mtp.norm.weight"],
            found: super::super::Placeholders { block, suffix: "" },
        })
    };
    let pieces = found(0).unwrap();
    assert_eq!(pieces.len(), 1);
    assert_eq!(pieces[0].name, "mtp.norm.weight");
    assert_eq!(pieces[0].change, ValueChange::SubtractOne);
    assert!(found(1).unwrap_err().contains("only the first block"));
}

/// The metadata of a tiny model with the heads above.
fn tiny() -> GgufBuilder {
    tiny_decoder("qwen35")
        .i32s("qwen35.rope.dimension_sections", &[1, 1, 0, 0])
        .u32("qwen35.rope.dimension_count", 2)
        .u32("qwen35.ssm.conv_kernel", 4)
        .u32("qwen35.ssm.state_size", 3)
        .u32("qwen35.ssm.group_count", 2)
        .u32("qwen35.ssm.time_step_rank", 6)
        .u32("qwen35.ssm.inner_size", 12)
}

/// The heads and the rotary embedding come from the state-space entries.
#[test]
fn the_configuration_describes_the_delta_nets() {
    let Configured { config, geometry } = configured(&tiny()).unwrap();
    assert_eq!(geometry, HEADS);
    assert_eq!(config["linear_num_key_heads"], 2);
    assert_eq!(config["linear_key_head_dim"], 3);
    assert_eq!(config["linear_num_value_heads"], 6);
    assert_eq!(config["linear_value_head_dim"], 2);
    assert_eq!(config["linear_conv_kernel_dim"], 4);
    assert_eq!(config["mtp_num_hidden_layers"], 0);
    assert_eq!(
        config["rope_parameters"],
        json!({
            "rope_type": "default",
            "rope_theta": 20_000.0,
            "mrope_section": [1, 1, 0],
            "mrope_interleaved": true,
            "partial_rotary_factor": 0.5,
        })
    );
}

/// Without an entry every fourth layer has attention, as in llama.cpp, and the
/// draft block after them is not part of that order.
#[test]
fn every_fourth_layer_has_attention_by_default() {
    let model = |blocks| {
        tiny()
            .without("qwen35.block_count")
            .u32("qwen35.block_count", blocks)
    };
    let kinds = |attention: &[usize], layers| {
        let mut kinds = vec!["linear_attention"; layers];
        for &layer in attention {
            kinds[layer - 1] = "full_attention";
        }
        json!(kinds)
    };
    let config = configured(&model(9)).unwrap().config;
    assert_eq!(config["full_attention_interval"], 4);
    assert_eq!(config["layer_types"], kinds(&[4, 8], 9));
    let drafted = model(5).u32("qwen35.nextn_predict_layers", 1);
    let config = configured(&drafted).unwrap().config;
    assert_eq!(config["layer_types"], kinds(&[4], 4));
}

/// The activation and the scaling of RoPE are not in the file. The kinds of the
/// layers are not assumptions, because each kind has tensors of its own.
#[test]
fn qwen35_names_what_its_file_leaves_open() {
    let open = ["hidden_act", "rope_parameters.rope_type"];
    assert_eq!(assumed(&tiny()), open);
    let whole = assumed(&tiny().without("qwen35.rope.dimension_count"));
    assert!(whole.contains(&"rope_parameters.partial_rotary_factor".into()));
}

/// Attention layers follow an interval or a list, and never a draft block.
#[test]
fn layer_kinds_follow_an_interval_or_a_list() {
    /// Entry that lists the layers with linear attention.
    const LINEAR: &str = "qwen35.attention.recurrent_layers";
    let kinds = |builder: &GgufBuilder| configured(builder).unwrap().config["layer_types"].clone();
    let every = |interval| tiny().u32("qwen35.full_attention_interval", interval);
    assert_eq!(kinds(&tiny()), json!(vec!["linear_attention"; 2]));
    assert_eq!(kinds(&every(1)), json!(vec!["full_attention"; 2]));
    assert_eq!(
        kinds(&every(2)),
        json!(["linear_attention", "full_attention"])
    );
    let listed = every(2).bools(LINEAR, &[false, true]);
    assert_eq!(
        kinds(&listed),
        json!(["full_attention", "linear_attention"])
    );

    let drafted = every(2).u32("qwen35.nextn_predict_layers", 1);
    let model = configured(&drafted).unwrap();
    assert_eq!(model.config["layer_types"], json!(["linear_attention"]));
    assert_eq!(model.config["mtp_num_hidden_layers"], 1);
    assert_eq!((model.geometry.layers, model.geometry.draft_layers), (1, 1));
    let reason = refusal(&drafted.bools(LINEAR, &[true, true]));
    assert!(
        reason.contains("linear attention in the draft head"),
        "{reason}"
    );
}

/// Heads that cannot be divided and image sections of another form are refused.
#[test]
fn impossible_heads_and_sections_are_refused() {
    let replaced = |key: &str, value| tiny().without(key).u32(key, value);
    let sections = |values: &[i32]| {
        tiny()
            .without("qwen35.rope.dimension_sections")
            .i32s("qwen35.rope.dimension_sections", values)
    };
    for (builder, expected) in [
        (
            replaced("qwen35.ssm.time_step_rank", 5),
            "5 value heads cannot be shared among 2 key heads",
        ),
        (
            replaced("qwen35.ssm.time_step_rank", 0),
            "0 value heads cannot be shared",
        ),
        (
            replaced("qwen35.ssm.group_count", 0),
            "6 value heads cannot be shared among 0 key heads",
        ),
        (
            replaced("qwen35.ssm.inner_size", 13),
            "13 cannot be divided into 6 value heads",
        ),
        (
            sections(&[1, 1, 0, 1]),
            "instead of three followed by a zero",
        ),
        (sections(&[1, 1, 0]), "instead of three followed by a zero"),
        (
            tiny().without("qwen35.rope.dimension_sections"),
            "`qwen35.rope.dimension_sections` is missing",
        ),
    ] {
        let reason = refusal(&builder);
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
}

proptest! {
    /// The fraction yields the stored number of rotated dimensions again.
    #[test]
    fn rotary_fractions_yield_their_dimensions(width in 1_u64..100_000, part in 0.0..=1.0_f64) {
        let dimensions = (width as f64 * part) as u64;
        let fraction = rotary_fraction(dimensions, width);
        prop_assert_eq!((fraction * width as f64).floor() as u64, dimensions);
    }
}
