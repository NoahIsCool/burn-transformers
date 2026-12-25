//! Tests of the mixture settings of Qwen3.

use super::{
    super::tests::{assumed, configured, refusal},
    *,
};
use crate::checkpoint::gguf::test_support::{GgufBuilder, tiny_decoder};

/// A model with four experts, two of which are used.
fn tiny() -> GgufBuilder {
    tiny_decoder("qwen3moe")
        .u32("qwen3moe.expert_count", 4)
        .u32("qwen3moe.expert_used_count", 2)
}

/// The width of an expert is stated or a share of the feed-forward width.
#[test]
fn expert_widths_have_a_default() {
    let Configured { config, geometry } = configured(&tiny()).unwrap();
    assert_eq!(geometry.experts, 4);
    assert_eq!(config["num_experts"], 4);
    assert_eq!(config["num_experts_per_tok"], 2);
    assert_eq!(config["moe_intermediate_size"], 6);
    assert_eq!(config["norm_topk_prob"], true);
    let mut open = vec![
        "hidden_act",
        "norm_topk_prob",
        "rope_parameters.rope_type",
        "use_sliding_window",
    ];
    assert_eq!(assumed(&tiny()), open);
    let stated = tiny()
        .u32("qwen3moe.expert_feed_forward_length", 5)
        .bool("qwen3moe.expert_weights_norm", false)
        .f32("qwen3moe.expert_weights_scale", 1.0)
        .u32("qwen3moe.expert_gating_func", 1);
    open.remove(1);
    assert_eq!(assumed(&stated), open);
    let config = configured(&stated).unwrap().config;
    assert_eq!(config["moe_intermediate_size"], 5);
    assert_eq!(config["norm_topk_prob"], false);
    let unstated = tiny().u32("qwen3moe.expert_gating_func", 0);
    assert!(configured(&unstated).is_ok());
}

/// Other router functions and scaled weights are refused.
#[test]
fn other_routers_are_refused() {
    for (builder, expected) in [
        (
            tiny().u32("qwen3moe.expert_gating_func", 2),
            "sigmoid router scores",
        ),
        (
            tiny().u32("qwen3moe.expert_gating_func", 3),
            "neither softmax nor sigmoid",
        ),
        (
            tiny().f32("qwen3moe.expert_weights_scale", 2.0),
            "expert weights scaled by 2",
        ),
        (
            tiny().without("qwen3moe.expert_used_count"),
            "`qwen3moe.expert_used_count` is missing",
        ),
    ] {
        let reason = refusal(&builder);
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
}
