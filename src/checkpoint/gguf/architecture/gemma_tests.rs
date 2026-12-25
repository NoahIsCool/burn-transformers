//! Tests of the values that Gemma files leave to the runtime.

use super::{
    super::tests::{assumed, configured, refusal},
    *,
};
use crate::checkpoint::gguf::test_support::{GgufBuilder, tiny_decoder};

/// Changes the number of blocks of a tiny model.
fn with_blocks(name: &str, blocks: u32) -> GgufBuilder {
    let key = format!("{name}.block_count");
    tiny_decoder(name).without(&key).u32(&key, blocks)
}

/// Only the two 27B models scale scores by `width / heads`.
#[test]
fn the_score_scale_depends_on_the_depth() {
    for (name, blocks_of_27b) in [("gemma2", 46), ("gemma3", 62)] {
        let scale = |blocks| {
            let wide = with_blocks(name, blocks).u32(&format!("{name}.attention.key_length"), 6);
            configured(&wide).unwrap().config["query_pre_attn_scalar"].clone()
        };
        assert_eq!(scale(2), 6.0, "{name}");
        assert_eq!(scale(blocks_of_27b), 4.0, "{name}");
    }
}

/// Gemma 2 has defaults for everything that old files do not state.
#[test]
fn gemma2_defaults_match_the_runtime() {
    let config = configured(&tiny_decoder("gemma2")).unwrap().config;
    assert_eq!(config["sliding_window"], 4096);
    assert_eq!(config["attn_logit_softcapping"], 50.0);
    assert_eq!(config["final_logit_softcapping"], 30.0);
    assert_eq!(
        config["layer_types"],
        json!(["sliding_attention", "full_attention"])
    );
    assert_eq!(
        assumed(&tiny_decoder("gemma2")),
        [
            "attn_logit_softcapping",
            "final_logit_softcapping",
            "hidden_activation",
            "layer_types",
            "query_pre_attn_scalar",
            "rope_parameters.rope_type",
            "sliding_window",
            "use_bidirectional_attention",
        ]
    );
    let stated = tiny_decoder("gemma2")
        .u32("gemma2.attention.sliding_window", 16)
        .u32("gemma2.attention.sliding_window_pattern", 2)
        .f32("gemma2.attn_logit_softcapping", 50.0)
        .f32("gemma2.final_logit_softcapping", 30.0);
    assert_eq!(
        assumed(&stated),
        [
            "hidden_activation",
            "query_pre_attn_scalar",
            "rope_parameters.rope_type",
            "use_bidirectional_attention",
        ]
    );
    let same = tiny_decoder("gemma2").f32("gemma2.rope.freq_base_swa", 20_000.0);
    assert!(configured(&same).is_ok());
    let other = refusal(&tiny_decoder("gemma2").f32("gemma2.rope.freq_base_swa", 10_000.0));
    assert!(other.contains("another rotary base"), "{other}");
}

/// Gemma 3 slides only with a window and then uses its own rotary base there.
#[test]
fn gemma3_slides_only_with_a_window() {
    let without = configured(&with_blocks("gemma3", 6)).unwrap().config;
    assert_eq!(without["layer_types"], json!(vec!["full_attention"; 6]));
    assert_eq!(without["sliding_window"], 64);
    assert_eq!(without["final_logit_softcapping"], serde_json::Value::Null);

    let with = with_blocks("gemma3", 6)
        .u32("gemma3.attention.sliding_window", 16)
        .f32("gemma3.rope.scaling.factor", 8.0)
        .f32("gemma3.final_logit_softcapping", 0.0);
    let with = configured(&with).unwrap().config;
    let mut kinds = ["sliding_attention"; 6];
    kinds[5] = "full_attention";
    assert_eq!(with["layer_types"], json!(kinds));
    assert_eq!(with["sliding_window"], 16);
    assert_eq!(with["final_logit_softcapping"], serde_json::Value::Null);
    assert_eq!(
        with["rope_parameters"],
        json!({
            "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 20_000.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
        })
    );
}

/// Whether Gemma 3 slides and in which layers follows from the entries for its
/// window.
#[test]
fn gemma3_names_what_its_file_leaves_open() {
    let window = |width| with_blocks("gemma3", 6).u32("gemma3.attention.sliding_window", width);
    let always = [
        "hidden_activation",
        "query_pre_attn_scalar",
        "rope_parameters.full_attention.rope_type",
        "rope_parameters.sliding_attention.rope_type",
    ];
    let with = |additional: &[&'static str]| {
        let mut names: Vec<_> = always.iter().chain(additional).copied().collect();
        names.sort_unstable();
        names
    };
    let local = "rope_parameters.sliding_attention.rope_theta";
    assert_eq!(
        assumed(&with_blocks("gemma3", 6)),
        with(&["layer_types", local])
    );
    assert_eq!(assumed(&window(16)), with(&["layer_types", local]));
    // Without a window all layers are global, and the file says so.
    assert_eq!(assumed(&window(0)), with(&[local]));
    let stated = window(16)
        .u32("gemma3.attention.sliding_window_pattern", 6)
        .f32("gemma3.rope.freq_base_swa", 10_000.0);
    assert_eq!(assumed(&stated), with(&[]));
}
