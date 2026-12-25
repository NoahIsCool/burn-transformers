//! Tests of latent attention, router functions, and `YaRN` magnitudes.

use super::{
    super::tests::{assumed, configured, refusal, trace},
    *,
};
use crate::{
    checkpoint::gguf::{
        GgufTensorType,
        architecture::Geometry,
        test_support::{GgufBuilder, tiny_decoder},
    },
    models::{config::Validate, deepseek_v2::DeepseekV2Config},
};

/// A model with latent attention of rank three and four experts.
fn tiny() -> GgufBuilder {
    tiny_decoder("deepseek2")
        .u32("deepseek2.attention.key_length", 3)
        .u32("deepseek2.attention.value_length", 3)
        .u32("deepseek2.attention.key_length_mla", 6)
        .u32("deepseek2.attention.value_length_mla", 5)
        .u32("deepseek2.attention.kv_lora_rank", 3)
        .u32("deepseek2.rope.dimension_count", 4)
        .u32("deepseek2.leading_dense_block_count", 1)
        .u32("deepseek2.expert_count", 4)
        .u32("deepseek2.expert_used_count", 2)
        .u32("deepseek2.expert_shared_count", 1)
        .u32("deepseek2.expert_feed_forward_length", 7)
}

/// The tiny model with `YaRN` and the given entry for its magnitude.
fn yarn(multiplier: Option<f32>) -> GgufBuilder {
    let builder = tiny()
        .string("deepseek2.rope.scaling.type", "yarn")
        .f32("deepseek2.rope.scaling.factor", 40.0);
    match multiplier {
        Some(value) => builder.f32("deepseek2.rope.scaling.yarn_log_multiplier", value),
        None => builder,
    }
}

/// Adds the bias with which the router selects experts.
fn biased(builder: GgufBuilder) -> GgufBuilder {
    builder.tensor_f32("blk.1.exp_probs_b.bias", &[4], &[0.0; 4])
}

/// Head widths come from the newer entries or, without them, from the older.
#[test]
fn head_widths_come_from_either_form() {
    let widths = |builder: &GgufBuilder| {
        let config = configured(builder).unwrap().config;
        ["qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"].map(|key| config[key].clone())
    };
    assert_eq!(widths(&tiny()), [2, 4, 5].map(Value::from));
    let old = tiny()
        .without("deepseek2.attention.key_length_mla")
        .without("deepseek2.attention.value_length_mla")
        .without("deepseek2.attention.key_length")
        .without("deepseek2.attention.value_length")
        .without("deepseek2.attention.head_count_kv")
        .u32("deepseek2.attention.key_length", 6)
        .u32("deepseek2.attention.value_length", 5);
    assert_eq!(widths(&old), [2, 4, 5].map(Value::from));

    let all = tiny()
        .without("deepseek2.rope.dimension_count")
        .u32("deepseek2.rope.dimension_count", 6);
    let all = refusal(&all);
    assert!(all.contains("6 of 6 dimensions are rotated"), "{all}");
    let heads = tiny()
        .without("deepseek2.attention.head_count")
        .without("deepseek2.attention.head_count_kv")
        .u32("deepseek2.attention.head_count", 4)
        .u32("deepseek2.attention.head_count_kv", 2);
    let heads = refusal(&heads);
    assert!(heads.contains("latent attention with 2 key"), "{heads}");
}

/// The router function and the selection bias determine the method.
#[test]
fn router_settings_are_translated() {
    let method = |builder: &GgufBuilder| {
        let config = configured(builder).unwrap().config;
        let text = |key: &str| config[key].as_str().unwrap().to_owned();
        (text("scoring_func"), text("topk_method"))
    };
    let expected = |scoring: &str, method: &str| (scoring.to_owned(), method.to_owned());
    let function = |number| tiny().u32("deepseek2.expert_gating_func", number);
    assert_eq!(method(&tiny()), expected("softmax", "greedy"));
    assert_eq!(method(&function(1)), expected("softmax", "greedy"));
    let grouped = tiny()
        .u32("deepseek2.expert_group_count", 2)
        .u32("deepseek2.expert_group_used_count", 1);
    assert_eq!(
        method(&grouped),
        expected("softmax", "group_limited_greedy")
    );
    assert_eq!(
        method(&biased(function(2))),
        expected("sigmoid", "noaux_tc")
    );

    for (builder, reason) in [
        (
            function(2),
            "sigmoid router scores without a selection bias",
        ),
        (
            biased(function(1)),
            "softmax router scores with a selection bias",
        ),
        (
            tiny()
                .bool("deepseek2.expert_weights_norm", true)
                .f32("deepseek2.expert_weights_scale", 16.0),
            "that are also scaled by 16",
        ),
    ] {
        let found = refusal(&builder);
        assert!(found.contains(reason), "{reason}: {found}");
    }
    // Weights are normalized only if the file says so, also with V3's router,
    // whose original configuration does by default.
    for router in [tiny(), biased(function(2))] {
        let stated = |value| router.clone().bool("deepseek2.expert_weights_norm", value);
        for (builder, normalized) in [
            (router.clone(), false),
            (stated(false), false),
            (stated(true), true),
        ] {
            let config = configured(&builder).unwrap().config;
            assert_eq!(config["norm_topk_prob"], normalized);
        }
    }
}

/// The bias that tells DeepSeek-V3 apart belongs to the first block with experts.
///
/// Published models have one to three dense blocks before it.
#[test]
fn the_selection_bias_is_that_of_the_first_block_with_experts() {
    /// Entry of the number of dense blocks.
    const DENSE: &str = "deepseek2.leading_dense_block_count";
    let method = |dense: Option<u32>, block: u32| {
        let builder = tiny()
            .without("deepseek2.block_count")
            .u32("deepseek2.block_count", 4)
            .without(DENSE)
            .u32("deepseek2.expert_gating_func", 2)
            .tensor_f32(&format!("blk.{block}.exp_probs_b.bias"), &[4], &[0.0; 4]);
        let builder = match dense {
            Some(blocks) => builder.u32(DENSE, blocks),
            None => builder,
        };
        configured(&builder).map(|model| model.config["topk_method"].clone())
    };
    for (dense, block) in [(Some(3), 3), (Some(1), 1), (Some(0), 0), (None, 0)] {
        assert_eq!(method(dense, block).unwrap(), "noaux_tc", "{dense:?}");
    }
    for (dense, block) in [(Some(3), 1), (Some(0), 1)] {
        assert!(method(dense, block).is_err(), "{dense:?}");
    }
}

/// The bias of the output projection tells that attention has biases.
#[test]
fn attention_biases_are_reported() {
    let stated = |builder: &GgufBuilder| {
        let config = configured(builder).unwrap().config;
        config["attention_bias"].clone()
    };
    assert_eq!(stated(&tiny()), false);
    let with_bias = tiny().tensor_f32("blk.0.attn_output.bias", &[8], &[0.0; 8]);
    assert_eq!(stated(&with_bias), true);
}

/// A model of dense blocks is imported with or without entries about experts.
///
/// The converter writes some of them for every model with latent attention.
/// Regression: without `expert_count` the entry was reported as missing, and
/// with sigmoid scores the bias of a router that does not exist.
#[test]
fn a_model_without_experts_needs_no_entries_about_them() {
    /// Entry of the number of dense blocks.
    const DENSE: &str = "deepseek2.leading_dense_block_count";
    let dense = |blocks| tiny().without(DENSE).u32(DENSE, blocks);
    let without_entries = |builder: GgufBuilder| {
        [
            "expert_count",
            "expert_used_count",
            "expert_shared_count",
            "expert_feed_forward_length",
        ]
        .iter()
        .fold(builder, |builder, key| {
            builder.without(&format!("deepseek2.{key}"))
        })
    };
    let sigmoid = dense(2)
        .u32("deepseek2.expert_gating_func", 2)
        .u32("deepseek2.expert_group_count", 2)
        .u32("deepseek2.expert_group_used_count", 1)
        .bool("deepseek2.expert_weights_norm", true)
        .f32("deepseek2.expert_weights_scale", 2.5);
    for builder in [dense(2), dense(3), sigmoid, without_entries(dense(2))] {
        let config = Value::Object(configured(&builder).unwrap().config);
        let config = DeepseekV2Config {
            // The file has no tokenizer, which would state these two.
            bos_token_id: None,
            eos_token_id: None,
            ..serde_json::from_value(config).unwrap()
        };
        config.validate().unwrap();
        assert!(!config.has_experts());
        assert_eq!(
            assumed(&builder),
            ["hidden_act", "rope_parameters.rope_type"]
        );
    }
    let missing = refusal(&without_entries(dense(1)));
    assert!(missing.contains("expert_count` is missing"), "{missing}");
}

/// Files of GLM-4.7-Flash without a router function have sigmoid scores.
///
/// llama.cpp recognizes them by 47 blocks, or 48 with the draft block, and
/// their vocabulary.
#[test]
fn old_files_of_glm_have_sigmoid_routers() {
    let scoring = |blocks: u32, tokens: u64| {
        let builder = biased(tiny())
            .without("deepseek2.block_count")
            .u32("deepseek2.block_count", blocks)
            .without("token_embd.weight");
        let zeros = vec![0; tokens as usize * 8 * 2];
        let embedding = builder.tensor(
            "token_embd.weight",
            &[tokens, 8],
            GgufTensorType::F16,
            zeros,
        );
        configured(&embedding).map(|model| model.config["scoring_func"].clone())
    };
    for blocks in [47, 48] {
        assert_eq!(scoring(blocks, 154_880).unwrap(), "sigmoid");
    }
    for (blocks, tokens) in [(46, 154_880), (49, 154_880), (47, 154_881)] {
        // These have softmax scores, for which the bias has no meaning.
        assert!(scoring(blocks, tokens).is_err());
    }
}

/// Entries of the experts that are absent or not in the format are named.
#[test]
fn router_settings_without_an_entry_are_assumed() {
    let open = [
        "hidden_act",
        "n_group",
        "rope_parameters.rope_type",
        "routed_scaling_factor",
        "scoring_func",
        "topk_group",
    ];
    assert_eq!(assumed(&tiny()), open);
    let stated = |groups, used| {
        tiny()
            .u32("deepseek2.expert_group_count", groups)
            .u32("deepseek2.expert_group_used_count", used)
            .u32("deepseek2.expert_gating_func", 1)
            .f32("deepseek2.expert_weights_scale", 1.0)
    };
    let always = ["hidden_act", "rope_parameters.rope_type"];
    assert_eq!(assumed(&stated(1, 1)), always);
    // With several groups the method decides whether they matter.
    let grouped = stated(4, 2);
    assert_eq!(assumed(&grouped), [&always[..], &["topk_method"]].concat());
    let config = configured(&grouped).unwrap().config;
    assert_eq!(config["n_group"], 4);
    assert_eq!(config["topk_group"], 2);
}

/// Both magnitude settings come from the one entry that the file has.
#[test]
fn the_magnitude_belongs_to_yarn() {
    /// Entry of the magnitude.
    const MAGNITUDE: &str = "deepseek2.rope.scaling.yarn_log_multiplier";
    let scaled = configured(&yarn(Some(0.0707))).unwrap().config;
    let rope = &scaled["rope_parameters"];
    assert_eq!(rope["rope_type"], "yarn");
    assert_eq!(rope["mscale"], 0.707);
    assert_eq!(rope["mscale_all_dim"], 0.707);
    let open = assumed(&yarn(Some(0.0707)));
    assert!(open.contains(&"rope_parameters.mscale".into()));
    assert!(!open.contains(&"rope_parameters.mscale_all_dim".into()));
    let missing = refusal(&yarn(None));
    assert!(
        missing.contains("yarn_log_multiplier` is missing"),
        "{missing}"
    );
    // For a zero nobody knows the original. A file with softmax scores was read
    // as if both settings were zero.
    let zero = yarn(Some(0.0));
    let sigmoid = biased(zero.clone()).u32("deepseek2.expert_gating_func", 2);
    for builder in [zero, sigmoid] {
        let refused = refusal(&builder);
        assert!(refused.contains("yarn_log_multiplier"), "{refused}");
        assert!(
            refused.contains("a magnitude of 0 does not tell"),
            "{refused}"
        );
    }

    // Without scaling the logarithm that it multiplies is zero.
    let unscaled = configured(&tiny().f32(MAGNITUDE, 0.1)).unwrap().config;
    assert_eq!(unscaled["rope_parameters"]["rope_type"], "default");
    let linear = |magnitude| {
        tiny()
            .f32("deepseek2.rope.scaling.factor", 2.0)
            .f32(MAGNITUDE, magnitude)
    };
    let refused = refusal(&linear(0.1));
    assert!(
        refused.contains("a magnitude for linearly scaled positions"),
        "{refused}"
    );
    assert!(configured(&linear(0.0)).is_ok());
}

/// The separate expansions of keys and values fill one matrix.
///
/// For head `h`, the original rows are `n` rows for the key and `v` rows for
/// the value, each of the latent width `r`. The converter stores the key part
/// as `[H, r, n]` and the value part as `[H, v, r]`.
#[test]
fn separate_expansions_are_joined() {
    let (heads, keys, values, rank) = (2, 3, 4, 5);
    let geometry = Geometry {
        heads,
        unrotated_width: keys,
        value_width: values,
        ..Geometry::default()
    };
    let names = &["kv.#"];
    let build = |stored: &Stored<'_>| {
        if stored.shape[1] == rank {
            key_expansion(stored)
        } else {
            value_expansion(stored)
        }
    };
    // Each part alone leaves the other's rows open, so both are laid together.
    let mut origin = vec![None; (heads * (keys + values) * rank) as usize];
    for (part, shape) in [(0, [heads, rank, keys]), (1, [heads, values, rank])] {
        let pieces = build(&Stored {
            shape: &shape,
            geometry: &geometry,
            original: names,
            found: super::super::Placeholders {
                block: 0,
                suffix: "",
            },
        })
        .unwrap();
        assert_eq!(pieces[0].shape, [heads * (keys + values), rank]);
        for index in 0..pieces[0].placement.elements() {
            let slot = &mut origin[pieces[0].placement.target(index) as usize];
            assert_eq!(slot.replace((part, index)), None);
        }
    }
    for head in 0..heads {
        for column in 0..rank {
            let at = |row| origin[((head * (keys + values) + row) * rank + column) as usize];
            for key in 0..keys {
                let stored = (head * rank + column) * keys + key;
                assert_eq!(at(key), Some((0, stored)));
            }
            for value in 0..values {
                let stored = (head * values + value) * rank + column;
                assert_eq!(at(keys + value), Some((1, stored)));
            }
        }
    }

    let wrong = trace(key_expansion, names, &geometry, &[heads, rank, keys + 1]).unwrap_err();
    assert!(wrong.contains("[2, 3, 4] were declared"), "{wrong}");
    let flat = trace(value_expansion, names, &geometry, &[heads, 20]).unwrap_err();
    assert!(flat.contains("[2, 3, 4] were declared"), "{flat}");
    let deep = trace(value_expansion, names, &geometry, &[heads, 2, 2, rank]).unwrap_err();
    assert!(deep.contains("3 dimensions expected"), "{deep}");
}
