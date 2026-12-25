//! Tests of the block kinds and the mixture settings of Nemotron-H.

use super::{
    super::tests::{assumed, configured, refusal, trace},
    *,
};
use crate::checkpoint::gguf::{
    architecture::Geometry,
    test_support::{GgufBuilder, tiny_decoder},
};

/// A model with one block of every given pair of widths.
///
/// A pair holds the number of key and value heads and the feed-forward width.
fn tiny(name: &str, blocks: &[(i32, i32)]) -> GgufBuilder {
    let key = |entry: &str| format!("{name}.{entry}");
    let heads: Vec<_> = blocks.iter().map(|&(heads, _)| heads).collect();
    let widths: Vec<_> = blocks.iter().map(|&(_, width)| width).collect();
    tiny_decoder(name)
        .without(&key("block_count"))
        .without(&key("attention.head_count_kv"))
        .without(&key("feed_forward_length"))
        .without(&key("attention.layer_norm_rms_epsilon"))
        .u32(&key("block_count"), blocks.len() as u32)
        .i32s(&key("attention.head_count_kv"), &heads)
        .i32s(&key("feed_forward_length"), &widths)
        .f32(&key("attention.layer_norm_epsilon"), 1e-5)
        .u32(&key("ssm.time_step_rank"), 4)
        .u32(&key("ssm.inner_size"), 16)
        .u32(&key("ssm.state_size"), 5)
        .u32(&key("ssm.group_count"), 2)
        .u32(&key("ssm.conv_kernel"), 3)
}

/// A mixture model with one block of each kind.
fn mixture() -> GgufBuilder {
    tiny("nemotron_h_moe", &[(0, 0), (0, 12), (1, 0)])
        .u32("nemotron_h_moe.expert_count", 4)
        .u32("nemotron_h_moe.expert_used_count", 2)
        .u32("nemotron_h_moe.expert_shared_feed_forward_length", 10)
}

/// The two widths of a block say what it is.
#[test]
fn widths_determine_the_kind_of_a_block() {
    let blocks = [(0, 0), (0, 12), (1, 0), (0, 0)];
    let model = configured(&tiny("nemotron_h", &blocks)).unwrap();
    assert_eq!(
        model.config["layers_block_type"],
        json!([
            "linear_attention",
            "mlp",
            "full_attention",
            "linear_attention"
        ])
    );
    for (key, expected) in [
        ("num_key_value_heads", 1),
        ("intermediate_size", 12),
        ("mamba_num_heads", 4),
        ("mamba_head_dim", 4),
        ("ssm_state_size", 5),
        ("n_groups", 2),
        ("conv_kernel", 3),
        ("num_nextn_predict_layers", 0),
    ] {
        assert_eq!(model.config[key], expected, "{key}");
    }
    assert_eq!(model.geometry.experts, 0);
    let config = configured(&mixture()).unwrap().config;
    assert_eq!(
        config["layers_block_type"],
        json!(["linear_attention", "moe", "full_attention"])
    );
    assert!(!config.contains_key("intermediate_size"));

    let both = refusal(&tiny("nemotron_h", &[(1, 12)]));
    assert!(both.contains("in one block (number 0)"), "{both}");
}

/// Biases are looked for in the first block of their kind.
#[test]
fn biases_belong_to_their_kind_of_block() {
    let blocks = [(0, 12), (0, 0), (1, 0)];
    let bias = |name: &str| {
        let builder = tiny("nemotron_h", &blocks).tensor_f32(name, &[8], &[0.0; 8]);
        let config = configured(&builder).unwrap().config;
        ["mlp_bias", "use_conv_bias", "attention_bias"].map(|key| config[key] == true)
    };
    assert_eq!(bias("blk.0.ffn_up.bias"), [true, false, false]);
    assert_eq!(bias("blk.1.ssm_conv1d.bias"), [false, true, false]);
    assert_eq!(bias("blk.2.attn_output.bias"), [false, false, true]);
    assert_eq!(bias("blk.1.attn_output.bias"), [false; 3]);
}

/// Blocks of one kind have equal widths, and all norms one epsilon.
#[test]
fn differing_blocks_and_epsilons_are_refused() {
    let widths = refusal(&tiny("nemotron_h", &[(0, 12), (0, 13)]));
    assert!(widths.contains("(12 and 13)"), "{widths}");
    let heads = refusal(&tiny("nemotron_h", &[(1, 0), (2, 0)]));
    assert!(heads.contains("(1 and 2)"), "{heads}");

    let twice = |epsilon| {
        tiny("nemotron_h", &[(0, 0)]).f32("nemotron_h.attention.layer_norm_rms_epsilon", epsilon)
    };
    assert_eq!(
        configured(&twice(1e-5)).unwrap().config["layer_norm_epsilon"],
        1e-5
    );
    let epsilons = refusal(&twice(1e-6));
    assert!(
        epsilons.contains("the epsilons 0.00001 and 0.000001"),
        "{epsilons}"
    );

    let uneven = tiny("nemotron_h", &[(0, 0)])
        .without("nemotron_h.ssm.inner_size")
        .u32("nemotron_h.ssm.inner_size", 17);
    let uneven = refusal(&uneven);
    assert!(uneven.contains("17 cannot be divided into 4"), "{uneven}");
}

/// A mixture states its experts, or leaves their width to be computed.
#[test]
fn mixtures_describe_their_experts() {
    let Configured { config, geometry } = configured(&mixture()).unwrap();
    assert_eq!(geometry.experts, 4);
    for (key, expected) in [
        ("n_routed_experts", 4),
        ("num_experts_per_tok", 2),
        ("moe_intermediate_size", 6),
        ("moe_shared_expert_intermediate_size", 10),
        ("n_shared_experts", 1),
        ("n_group", 1),
        ("topk_group", 1),
    ] {
        assert_eq!(config[key], expected, "{key}");
    }
    assert_eq!(config["moe_latent_size"], Value::Null);
    assert_eq!(config["routed_scaling_factor"], 1.0);
    assert_eq!(config["norm_topk_prob"], false);
    assert_eq!(
        assumed(&mixture()),
        [
            "mlp_hidden_act",
            "n_group",
            "norm_topk_prob",
            "routed_scaling_factor",
            "topk_group",
        ]
    );

    let stated = mixture()
        .i32s("nemotron_h_moe.expert_feed_forward_length", &[0, 7, 0])
        .u32("nemotron_h_moe.moe_latent_size", 3)
        .f32("nemotron_h_moe.expert_weights_scale", 2.5)
        .bool("nemotron_h_moe.expert_weights_norm", true)
        .u32("nemotron_h_moe.expert_gating_func", 2)
        .u32("nemotron_h_moe.expert_group_count", 4)
        .u32("nemotron_h_moe.expert_group_used_count", 2);
    assert_eq!(assumed(&stated), ["mlp_hidden_act"]);
    let config = configured(&stated).unwrap().config;
    assert_eq!(config["n_group"], 4);
    assert_eq!(config["topk_group"], 2);
    assert_eq!(config["moe_intermediate_size"], 7);
    assert_eq!(config["moe_latent_size"], 3);
    assert_eq!(config["routed_scaling_factor"], 2.5);
    assert_eq!(config["norm_topk_prob"], true);

    let softmax = refusal(&mixture().u32("nemotron_h_moe.expert_gating_func", 1));
    assert!(softmax.contains("softmax router scores"), "{softmax}");
    let shared = refusal(&mixture().without("nemotron_h_moe.expert_shared_feed_forward_length"));
    assert!(
        shared.contains("expert_shared_feed_forward_length` is missing"),
        "{shared}"
    );
}

/// The state matrix loses its extra dimension and gets its logarithm back.
#[test]
fn the_state_matrix_is_a_vector_of_logarithms() {
    let names = &["backbone.layers.#.mixer.A_log"];
    let traced = trace(state_matrix, names, &Geometry::default(), &[4, 1]).unwrap();
    assert_eq!(
        traced["backbone.layers.1.mixer.A_log"],
        (vec![4], vec![0, 1, 2, 3])
    );
    let stored = Stored {
        shape: &[4, 1],
        geometry: &Geometry::default(),
        original: names,
        found: super::super::Placeholders {
            block: 0,
            suffix: "",
        },
    };
    assert_eq!(
        state_matrix(&stored).unwrap()[0].change,
        ValueChange::LogOfNegated
    );
}
