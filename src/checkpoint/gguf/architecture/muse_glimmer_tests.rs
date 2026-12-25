//! Tests of the settings that Muse Glimmer files store as norm weights.

use super::{
    super::tests::{assumed, configured, refusal},
    *,
};
use crate::checkpoint::gguf::test_support::{GgufBuilder, tiny_decoder};

/// A model whose query norms hold `queries` and whose key norms hold `keys`.
fn tiny(queries: [f32; 4], keys: [f32; 4]) -> GgufBuilder {
    let mut builder = tiny_decoder("muse-glimmer")
        .u32("muse-glimmer.attention.sliding_window", 16)
        .f32("muse-glimmer.final_logit_softcapping", 20.0)
        .f32("muse-glimmer.logit_scale", 0.196_116_13);
    for block in 0..2 {
        builder = builder
            .tensor_f32(&format!("blk.{block}.attn_q_norm.weight"), &[4], &queries)
            .tensor_f32(&format!("blk.{block}.attn_k_norm.weight"), &[4], &keys);
    }
    builder
}

/// The factor of the queries comes from their constant norm weights.
#[test]
fn the_query_factor_comes_from_the_norms() {
    let config = configured(&tiny([3.87; 4], [1.0; 4])).unwrap().config;
    assert_eq!(config["qk_scale_factor"], 3.87);
    assert_eq!(config["output_multiplier"], 0.196_116_13);
    for (queries, keys, tensor) in [
        (
            [3.87, 3.87, 3.87, 3.9],
            [1.0; 4],
            "`blk.0.attn_q_norm.weight`",
        ),
        (
            [3.87; 4],
            [1.0, 1.0, 1.0, 2.0],
            "`blk.0.attn_k_norm.weight`",
        ),
        ([3.87; 4], [2.0; 4], "`blk.0.attn_k_norm.weight`"),
    ] {
        let reason = refusal(&tiny(queries, keys));
        assert!(reason.contains(tensor), "{reason}");
        assert!(reason.contains("with learned weights"), "{reason}");
    }
    let differing = tiny([3.87; 4], [1.0; 4])
        .without("blk.1.attn_q_norm.weight")
        .tensor_f32("blk.1.attn_q_norm.weight", &[4], &[4.0; 4]);
    assert!(refusal(&differing).contains("`blk.1.attn_q_norm.weight`"));
    let missing = tiny([3.87; 4], [1.0; 4]).without("blk.1.attn_k_norm.weight");
    assert!(refusal(&missing).contains("does not contain it"));
}

/// Global layers have no positional embedding, sliding ones may have their own base.
#[test]
fn only_sliding_layers_are_rotated() {
    let model = |period| {
        tiny([1.0; 4], [1.0; 4]).u32("muse-glimmer.attention.sliding_window_pattern", period)
    };
    let config = configured(&model(2)).unwrap().config;
    assert_eq!(config["layer_rope_theta"], json!([20_000.0, 0.0]));
    assert_eq!(
        config["layer_types"],
        json!(["sliding_attention", "full_attention"])
    );
    let mut open = vec![
        "hidden_activation",
        "layer_rope_theta",
        "post_norm_eps",
        "rope_parameters.rope_type",
    ];
    assert_eq!(assumed(&model(2)), open);
    let own = model(2).f32("muse-glimmer.rope.freq_base_swa", 500_000.0);
    open.remove(1);
    assert_eq!(assumed(&own), open);
    let config = configured(&own).unwrap().config;
    assert_eq!(config["layer_rope_theta"], json!([500_000.0, 0.0]));
    let scaled = refusal(&model(2).f32("muse-glimmer.rope.scaling.factor", 2.0));
    assert!(
        scaled.contains("scaling of the rotary embedding"),
        "{scaled}"
    );
}
