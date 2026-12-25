//! DeepSeek configuration defaults, sparse routing constraints, and checked dimension boundaries.

use serde_json::{Value, json};

use super::{model::rope_and_softmax_scale, *};
use crate::{
    models::config::{ConfigLoadError, RopeType, yarn_mscale},
    position::{RopeConfig, RopeScaling, RotaryFrequencies, YarnConfig},
};

/// The default V2-Lite dimensions, expert counts, direct queries, and YaRN policy validate together.
#[test]
fn defaults_match_the_pinned_v2_lite_topology() {
    let config = DeepseekV2Config::default();
    assert_eq!(config.hidden_size, 2048);
    assert_eq!(config.num_hidden_layers, 27);
    assert_eq!(config.num_attention_heads, 16);
    assert_eq!(config.n_routed_experts, 64);
    assert_eq!(config.num_experts_per_tok, 6);
    assert_eq!(config.n_shared_experts, 2);
    assert_eq!(config.q_lora_rank, None);
    assert_eq!(
        config.rope_scaling.as_ref().map(|rope| rope.rope_type),
        Some(super::super::config::RopeType::Yarn)
    );
    config.validate().unwrap();
}

/// A direct query projection remains valid when the optional query bottleneck is absent.
#[test]
fn lite_checkpoint_may_omit_query_lora() {
    let config = DeepseekV2Config {
        q_lora_rank: None,
        ..DeepseekV2Config::default()
    };
    config.validate().unwrap();
}

/// Selecting three experts from a group containing only two is rejected during validation.
#[test]
fn routing_groups_must_offer_enough_experts() {
    let config = DeepseekV2Config {
        n_routed_experts: 8,
        n_group: Some(4),
        topk_group: Some(1),
        num_experts_per_tok: 3,
        ..DeepseekV2Config::default()
    };
    assert!(config.validate().is_err());
}

/// Zero query rank, an invalid dense-prefix schedule, and infinite routing scale are rejected.
#[test]
fn invalid_lora_schedule_and_router_scalars_fail_validation() {
    let config = DeepseekV2Config {
        q_lora_rank: Some(0),
        ..DeepseekV2Config::default()
    };
    assert!(config.validate().is_err());

    let config = DeepseekV2Config {
        first_k_dense_replace: DeepseekV2Config::default().num_hidden_layers,
        ..DeepseekV2Config::default()
    };
    assert!(config.validate().is_err());

    let config = DeepseekV2Config {
        routed_scaling_factor: f64::INFINITY,
        ..DeepseekV2Config::default()
    };
    assert!(config.validate().is_err());
}

/// Combined query/key width saturates for inspection and fails validation when addition would overflow.
#[test]
fn overflowing_head_dimensions_fail_without_panicking() {
    let config = DeepseekV2Config {
        qk_nope_head_dim: usize::MAX,
        qk_rope_head_dim: 2,
        ..DeepseekV2Config::default()
    };
    assert_eq!(config.qk_head_dim(), usize::MAX);
    assert!(config.validate().is_err());
}

/// Returns the field and reason of a configuration that must fail validation.
fn rejection(config: &DeepseekV2Config) -> (&'static str, String) {
    let error = config
        .validate()
        .expect_err("the mutated configuration must fail validation");
    assert_eq!(error.architecture, "deepseek_v2");
    (error.field, error.reason)
}

/// Every independent topology rule reports its own serialized field and reason.
///
/// Each case perturbs the valid V2-Lite defaults in one place, so the error
/// proves that rule (not an earlier one) rejected it.
#[test]
fn each_topology_rule_names_its_field_and_reason() {
    let base = DeepseekV2Config::default;
    let cases: Vec<(DeepseekV2Config, &str, &str)> = vec![
        (
            DeepseekV2Config {
                model_type: "deepseek_v4".into(),
                ..base()
            },
            "model_type",
            "expected one of [\"deepseek_v2\", \"deepseek_v3\"], found \"deepseek_v4\"",
        ),
        (
            DeepseekV2Config {
                moe_layer_freq: 0,
                ..base()
            },
            "moe_layer_freq",
            "must be nonzero",
        ),
        (
            DeepseekV2Config {
                qk_rope_head_dim: 63,
                ..base()
            },
            "qk_rope_head_dim",
            "RoPE rotates channel pairs, so this width must be even",
        ),
        (
            DeepseekV2Config {
                kv_lora_rank: 0,
                ..base()
            },
            "kv_lora_rank",
            "must be nonzero",
        ),
        (
            DeepseekV2Config {
                use_mla: false,
                num_key_value_heads: 3,
                ..base()
            },
            "num_attention_heads",
            "must be divisible by num_key_value_heads",
        ),
        (
            DeepseekV2Config {
                ep_size: 0,
                ..base()
            },
            "ep_size",
            "must be nonzero",
        ),
        (
            DeepseekV2Config {
                n_group: Some(5),
                ..base()
            },
            "n_routed_experts",
            "must be divisible by n_group",
        ),
        (
            DeepseekV2Config {
                num_experts_per_tok: 65,
                ..base()
            },
            "num_experts_per_tok",
            "cannot exceed n_routed_experts",
        ),
        (
            DeepseekV2Config {
                topk_group: Some(2),
                ..base()
            },
            "topk_group",
            "cannot exceed n_group",
        ),
        (
            DeepseekV2Config {
                moe_layer_freq: 64,
                ..base()
            },
            "moe_layer_freq",
            "schedule does not contain an MoE layer",
        ),
        (
            DeepseekV2Config {
                hidden_act: "gelu".into(),
                ..base()
            },
            "hidden_act",
            "released DeepSeek blocks require SiLU/SwiGLU",
        ),
        (
            DeepseekV2Config {
                attention_dropout: -0.1,
                ..base()
            },
            "attention_dropout",
            "must be finite and in [0, 1]",
        ),
        (
            DeepseekV2Config {
                aux_loss_alpha: -0.001,
                ..base()
            },
            "aux_loss_alpha",
            "must be finite and non-negative",
        ),
        (
            DeepseekV2Config {
                aux_loss_alpha: f64::INFINITY,
                ..base()
            },
            "aux_loss_alpha",
            "must be finite and non-negative",
        ),
        (
            DeepseekV2Config {
                rope_theta: Some(0.5),
                ..base()
            },
            "rope_theta",
            "must be finite and at least one",
        ),
        (
            DeepseekV2Config {
                rope_theta: Some(0.0),
                ..base()
            },
            "rope_theta",
            "must be finite and greater than zero",
        ),
        (
            DeepseekV2Config {
                pad_token_id: Some(TokenIds::One(102_400)),
                ..base()
            },
            "pad_token_id",
            "contains an ID outside the vocabulary",
        ),
        (
            DeepseekV2Config {
                bos_token_id: Some(TokenIds::Many(Vec::new())),
                ..base()
            },
            "bos_token_id",
            "must contain at least one token ID",
        ),
        (
            DeepseekV2Config {
                eos_token_id: Some(TokenIds::Many(vec![0, 102_400])),
                ..base()
            },
            "eos_token_id",
            "contains an ID outside the vocabulary",
        ),
        (
            DeepseekV2Config {
                num_nextn_predict_layers: 1 << 20,
                ..base()
            },
            "num_nextn_predict_layers",
            "1048603 exceeds the supported maximum of 262144 layers",
        ),
        (
            DeepseekV2Config {
                rope_interleave: false,
                ..base()
            },
            "rope_interleave",
            "must be true, because only neighbouring channels are rotated together",
        ),
        (
            DeepseekV2Config {
                scoring_func: DeepseekScoringFunction::Sigmoid,
                topk_method: DeepseekTopKMethod::NoAuxTc,
                n_group: Some(64),
                topk_group: Some(8),
                ..base()
            },
            "n_group",
            "leaves one expert per group, but `noaux_tc` ranks a group by its two best scores",
        ),
    ];
    for (config, field, reason) in cases {
        assert_eq!(rejection(&config), (field, reason.to_owned()));
    }
}

/// Every rule of `deepseek_v3` reports its field and reason under the name of that type.
///
/// The preset itself is valid. The same settings in a `deepseek_v2` file are
/// accepted as before.
#[test]
fn each_rule_of_deepseek_v3_names_its_field_and_reason() {
    let base = DeepseekV2Config::deepseek_v3;
    base().validate().unwrap();
    let yarn = RopeParameters {
        rope_type: RopeType::Yarn,
        factor: Some(40.0),
        original_max_position_embeddings: Some(4096),
        mscale: Some(1.0),
        mscale_all_dim: Some(1.0),
        ..RopeParameters::default()
    };
    let with_rope = |rope: &RopeParameters| DeepseekV2Config {
        max_position_embeddings: 163_840,
        rope_scaling: Some(rope.clone()),
        ..base()
    };
    with_rope(&yarn).validate().unwrap();
    let cases = [
        (
            DeepseekV2Config {
                num_key_value_heads: 64,
                ..base()
            },
            "num_key_value_heads",
            "must equal num_attention_heads, because latent attention expands to all heads",
        ),
        (
            DeepseekV2Config {
                scoring_func: DeepseekScoringFunction::Softmax,
                ..base()
            },
            "scoring_func",
            "must be `sigmoid`",
        ),
        (
            DeepseekV2Config {
                topk_method: DeepseekTopKMethod::Greedy,
                ..base()
            },
            "topk_method",
            "must be `noaux_tc`",
        ),
        (
            DeepseekV2Config {
                moe_layer_freq: 2,
                ..base()
            },
            "moe_layer_freq",
            "must be 1, because every layer behind the dense prefix has experts",
        ),
        (
            with_rope(&RopeParameters {
                mscale: None,
                ..yarn.clone()
            }),
            "rope_scaling",
            "DeepSeek's code and Transformers read this `mscale` and `mscale_all_dim` \
             differently, unless both are stated and nonzero",
        ),
    ];
    for (config, field, reason) in cases {
        let error = config.validate().expect_err(field);
        assert_eq!(
            (error.architecture, error.field, error.reason.as_str()),
            ("deepseek_v3", field, reason)
        );
        let as_v2 = DeepseekV2Config {
            model_type: "deepseek_v2".into(),
            ..config
        };
        as_v2.validate().expect(field);
    }
}

/// `YaRN` settings are refused exactly where the two references disagree about the amplitude.
///
/// Both formulas are written out here. DeepSeek's code always divides and has
/// the defaults 1 and 0. Transformers 5.2.0 divides if both numbers are stated
/// and nonzero, and otherwise uses the amplitude of `mscale = 1`.
#[test]
fn yarn_magnitudes_are_accepted_where_both_references_agree() {
    let magnitude = |scale: f64| 1.0 + 0.1 * scale * 40.0_f64.ln();
    let stated = [
        None,
        Some(0.0),
        Some(0.5),
        Some(0.707),
        Some(1.0),
        Some(2.0),
    ];
    let mut accepted = 0;
    for mscale in stated {
        for mscale_all_dim in stated {
            let deepseek =
                magnitude(mscale.unwrap_or(1.0)) / magnitude(mscale_all_dim.unwrap_or(0.0));
            let transformers = match (mscale, mscale_all_dim) {
                (Some(s), Some(a)) if s != 0.0 && a != 0.0 => magnitude(s) / magnitude(a),
                _ => magnitude(1.0),
            };
            let agree = (deepseek - transformers).abs() < 1e-12;
            let verdict = magnitudes_agree(&RopeParameters {
                rope_type: RopeType::Yarn,
                mscale,
                mscale_all_dim,
                ..RopeParameters::default()
            });
            assert_eq!(verdict, agree, "{mscale:?} {mscale_all_dim:?}");
            accepted += usize::from(verdict);
        }
    }
    // Sixteen pairs of stated numbers, and four ways to say 1 and 0.
    assert_eq!(accepted, 20);
}

/// Grouped-query attention without MLA validates when heads divide evenly.
#[test]
fn non_latent_attention_requires_only_divisible_heads() {
    let config = DeepseekV2Config {
        use_mla: false,
        kv_lora_rank: 0,
        num_key_value_heads: 4,
        ..DeepseekV2Config::default()
    };
    config.validate().expect("16 query heads share 4 KV heads");
}

/// Sparse layers start at the dense prefix and follow the MoE cadence.
#[test]
fn sparse_cadence_starts_after_the_dense_prefix() {
    let config = DeepseekV2Config {
        num_hidden_layers: 6,
        first_k_dense_replace: 1,
        moe_layer_freq: 2,
        ..DeepseekV2Config::default()
    };
    config.validate().unwrap();
    let sparse = (0..6)
        .filter(|&layer| config.is_moe_layer(layer))
        .collect::<Vec<_>>();
    assert_eq!(sparse, [2, 4]);
}

/// Transformers 5.2.0 `DeepseekV2RotaryEmbedding.inv_freq` at `qk_rope_head_dim = 8`, theta `10^4`.
///
/// Default RoPE, `theta^(-2i/8)` for `i` in `0..4`. The reference gives these
/// values for a config without any RoPE key, with `rope_scaling: null`, and
/// with `rope_parameters: null`.
const DEFAULT_FREQUENCIES_10_000: [f32; 4] = [1.0, 0.1, 0.01, 0.001];

/// The same reference frequencies of default RoPE with theta `10^6`.
const DEFAULT_FREQUENCIES_1_000_000: [f32; 4] = [1.0, 0.031_622_78, 0.001, 3.162_277_4e-5];

/// The same reference frequencies under V2-Lite's YaRN (factor 40), theta `10^4`.
const YARN_FREQUENCIES_10_000: [f32; 4] = [1.0, 0.1, 0.005_125, 2.5e-5];

/// The same reference frequencies under V2-Lite's YaRN (factor 40), theta `10^6`.
const YARN_FREQUENCIES_1_000_000: [f32; 4] = [1.0, 0.016_206_674, 2.5e-5, 7.905_694e-7];

/// V2-Lite's YaRN settings with the given extra keys (the algorithm name and the base).
fn yarn_keys(extra: Value) -> Value {
    let mut keys = json!({
        "factor": 40,
        "original_max_position_embeddings": 4096,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 0.707,
        "mscale_all_dim": 0.707,
    });
    keys.as_object_mut()
        .expect("YaRN keys are an object")
        .extend(extra.as_object().expect("extra keys are an object").clone());
    keys
}

/// Reads a V2-Lite `config.json` whose only RoPE keys are the ones in `rope`.
///
/// The rotary sub-head is eight wide, which gives four frequencies. The preset
/// leaves the top-level base unset and therefore unwritten. Its YaRN mapping is
/// removed before `rope` is added, because a key that is absent (not one
/// holding a default) is what these tests are about.
fn read_with_rope(rope: Value) -> Result<DeepseekV2Config, ConfigLoadError> {
    let mut document = serde_json::to_value(DeepseekV2Config {
        qk_rope_head_dim: 8,
        ..DeepseekV2Config::default()
    })
    .expect("the V2-Lite topology serializes");
    let keys = document.as_object_mut().expect("a config is an object");
    assert!(!keys.contains_key("rope_theta"), "an unset base is written");
    keys.remove("rope_scaling").expect("a serialized RoPE key");
    keys.extend(rope.as_object().expect("RoPE keys are an object").clone());
    DeepseekV2Config::from_json_str(&document.to_string())
}

/// Asserts the rotary frequencies and the softmax scale that the graph would use.
///
/// Frequencies agree with the reference to a relative `1e-6`. The softmax scale
/// is `1/sqrt(d_qk)`, times `m(40, 0.707)^2` under YaRN, which is the second
/// place where an unwanted YaRN preset changes the attention scores.
fn assert_rope(config: &DeepseekV2Config, expected: &[f32; 4], yarn: bool, case: &str) {
    let (rope, scale) =
        rope_and_softmax_scale(config).unwrap_or_else(|error| panic!("{case}: {error}"));
    let frequencies = RotaryFrequencies::new(rope, 1).expect("rotary frequencies");
    assert_eq!(frequencies.inverse().len(), expected.len(), "{case}");
    for (&actual, &expected) in frequencies.inverse().iter().zip(expected) {
        assert!(
            ((actual - expected) / expected).abs() <= 1e-6,
            "{case}: {actual} instead of {expected}"
        );
    }
    assert_eq!(frequencies.amplitude(), 1.0, "{case}");
    let correction = if yarn {
        yarn_mscale(40.0, 0.707).powi(2)
    } else {
        1.0
    };
    let expected = (config.qk_head_dim() as f64).sqrt().recip() * correction;
    assert!(
        (scale - expected).abs() <= 1e-15,
        "{case}: softmax scale {scale} instead of {expected}"
    );
}

/// Every way a file states its RoPE gives the reference's frequencies, also when re-saved.
///
/// Regressions, both from filling an absent key with the V2-Lite preset: a
/// file without RoPE keys silently ran YaRN with factor 40, where the
/// reference runs default RoPE; and the preset top-level base contradicted the
/// nested one that Transformers 5.x writes, so such a model could not be built.
#[test]
fn every_rope_layout_gives_the_reference_rope() {
    for (case, rope, expected, yarn) in [
        ("no RoPE key", json!({}), &DEFAULT_FREQUENCIES_10_000, false),
        (
            "null rope_scaling",
            json!({"rope_scaling": null}),
            &DEFAULT_FREQUENCIES_10_000,
            false,
        ),
        (
            "null rope_parameters",
            json!({"rope_parameters": null}),
            &DEFAULT_FREQUENCIES_10_000,
            false,
        ),
        (
            "nested mapping without a theta",
            json!({"rope_parameters": {"rope_type": "default"}}),
            &DEFAULT_FREQUENCIES_10_000,
            false,
        ),
        (
            "nested theta only",
            json!({"rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0}}),
            &DEFAULT_FREQUENCIES_1_000_000,
            false,
        ),
        (
            "top-level theta only",
            json!({"rope_theta": 1_000_000, "rope_scaling": null}),
            &DEFAULT_FREQUENCIES_1_000_000,
            false,
        ),
        (
            "equal nested and top-level thetas",
            json!({
                "rope_theta": 1_000_000.0,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0},
            }),
            &DEFAULT_FREQUENCIES_1_000_000,
            false,
        ),
        (
            "YaRN under its legacy type key",
            json!({"rope_theta": 10_000, "rope_scaling": yarn_keys(json!({"type": "yarn"}))}),
            &YARN_FREQUENCIES_10_000,
            true,
        ),
        (
            "YaRN without a theta",
            json!({"rope_scaling": yarn_keys(json!({"rope_type": "yarn"}))}),
            &YARN_FREQUENCIES_10_000,
            true,
        ),
        (
            "YaRN with a nested theta",
            json!({
                "rope_parameters":
                    yarn_keys(json!({"rope_type": "yarn", "rope_theta": 1_000_000.0})),
            }),
            &YARN_FREQUENCIES_1_000_000,
            true,
        ),
    ] {
        let config = read_with_rope(rope).unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_rope(&config, expected, yarn, case);

        let saved = serde_json::to_string(&config).expect("a parsed config serializes");
        let reread = DeepseekV2Config::from_json_str(&saved)
            .unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(reread, config, "{case}");
        assert_rope(&reread, expected, yarn, case);
    }
}

/// A configuration without a top-level base is saved without that key, not with `null`.
///
/// Transformers 5.2.0 takes 10,000 for an absent key, but it keeps an explicit
/// `null`. If the file has no nested base either, building the model then fails
/// with a `TypeError`, because `None` cannot be raised to a power. A file
/// without a base used to be saved again with the number 10,000, so its saved
/// form must stay readable.
#[test]
fn an_unset_rope_base_is_not_serialized() {
    for (rope_theta, saved) in [(None, None), (Some(1_000_000.0), Some(json!(1_000_000.0)))] {
        let config = DeepseekV2Config {
            rope_theta,
            ..DeepseekV2Config::default()
        };
        let document = serde_json::to_value(config).expect("the preset serializes");
        assert_eq!(document.get("rope_theta"), saved.as_ref());
    }
}

/// Two different RoPE bases in one file are refused when the file is read.
///
/// Transformers silently takes the nested value. One of the two statements is
/// wrong and the file does not say which, so this crate asks for a correction.
/// Regression: validation accepted such a file, and only building the graph
/// reported the contradiction.
#[test]
fn contradicting_rope_bases_fail_validation() {
    let error = read_with_rope(json!({
        "rope_theta": 500_000.0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0},
    }))
    .expect_err("the bases 500,000 and 1,000,000 contradict each other");
    let ConfigLoadError::Validation(error) = error else {
        panic!("the file parses, so this must be a validation error: {error}");
    };
    assert_eq!(
        (error.architecture, error.field),
        ("deepseek_v2", "rope_scaling")
    );
    for value in ["1000000", "500000"] {
        assert!(error.reason.contains(value), "{}", error.reason);
    }
}

/// The published files of DeepSeek-V3, V3.1, and Moonlight give the RoPE that they describe.
///
/// V3 has `YaRN` with both magnitudes 1: the rotary tables keep their
/// amplitude, and the softmax scale grows by `m(40, 1)^2`. Moonlight has no
/// scaling and the base 50,000.
#[test]
fn published_v3_files_give_their_rope() {
    let v3 = include_str!("../../tests/fixtures/deepseek_v3.json");
    let yarn = YarnConfig::new(40.0, 4096)
        .and_then(|yarn| yarn.with_betas(32.0, 1.0))
        .and_then(|yarn| yarn.with_attention_factor(1.0))
        .unwrap();
    let plain = 192.0_f64.sqrt().recip();
    let expected = (
        RopeConfig::new(64, 64, 10_000.0, yarn.into()).unwrap(),
        plain * yarn_mscale(40.0, 1.0).powi(2),
    );
    let config = DeepseekV2Config::from_json_str(v3).unwrap();
    assert_eq!(rope_and_softmax_scale(&config).unwrap(), expected);

    let moonlight = include_str!("../../tests/fixtures/moonlight_16b_a3b.json");
    let config = DeepseekV2Config::from_json_str(moonlight).unwrap();
    let expected = (
        RopeConfig::new(64, 64, 50_000.0, RopeScaling::None).unwrap(),
        plain,
    );
    assert_eq!(rope_and_softmax_scale(&config).unwrap(), expected);
}

/// The released V2-Lite file, its Transformers 5.x re-save, and the preset give one RoPE.
///
/// The re-save of Transformers 5.2.0 moves the base into the mapping, renames
/// it to `rope_parameters`, and keeps the legacy `type` key beside `rope_type`.
/// The expected value is written out here, so a change to the preset cannot
/// hide behind a comparison of the three with each other.
#[test]
fn released_v2_lite_keeps_its_yarn_rope() {
    let released: Value =
        serde_json::from_str(include_str!("../../tests/fixtures/deepseek_v2_lite.json")).unwrap();
    let mut resaved = released.clone();
    let keys = resaved.as_object_mut().unwrap();
    let theta = keys.remove("rope_theta").unwrap();
    let mut rope = keys.remove("rope_scaling").unwrap();
    assert_eq!(rope["type"], "yarn");
    rope["rope_type"] = json!("yarn");
    rope["rope_theta"] = theta;
    keys.insert("rope_parameters".into(), rope);

    let yarn = YarnConfig::new(40.0, 4096)
        .and_then(|yarn| yarn.with_betas(32.0, 1.0))
        .and_then(|yarn| yarn.with_attention_factor(1.0))
        .unwrap();
    let expected = (
        RopeConfig::new(64, 64, 10_000.0, yarn.into()).unwrap(),
        (192.0_f64).sqrt().recip() * yarn_mscale(40.0, 0.707).powi(2),
    );
    for (case, config) in [
        (
            "released",
            DeepseekV2Config::from_json_str(&released.to_string()).unwrap(),
        ),
        (
            "re-saved",
            DeepseekV2Config::from_json_str(&resaved.to_string()).unwrap(),
        ),
        ("preset", DeepseekV2Config::default()),
    ] {
        assert_eq!(rope_and_softmax_scale(&config).unwrap(), expected, "{case}");
    }
}

proptest::proptest! {
    /// Validation accepts exactly the RoPE settings that the graph constructor accepted.
    ///
    /// The constructor validates and then translates, so before validation also
    /// translated, it accepted the settings that pass both the range check and
    /// the strict translation. Validation must now give that verdict itself:
    /// accepting more means a late failure, and accepting less would refuse a
    /// file that used to load.
    #[test]
    fn rope_validation_matches_the_graph_constructor(
        rope_type in proptest::sample::select(vec![
            RopeType::Default,
            RopeType::Linear,
            RopeType::Dynamic,
            RopeType::Yarn,
            RopeType::Llama3,
        ]),
        nested in proptest::option::of(proptest::sample::select(vec![0.5, 1e4, 1e6])),
        top_level in proptest::option::of(proptest::sample::select(vec![0.5, 1e4, 1e6])),
        factor in proptest::option::of(proptest::sample::select(vec![0.5, 1.0, 40.0])),
        original in proptest::option::of(proptest::sample::select(vec![4096_usize, 163_840, 200_000])),
        partial in proptest::option::of(proptest::sample::select(vec![0.5, 1.0])),
        mscale_all_dim in proptest::option::of(proptest::sample::select(vec![0.0, 0.707])),
    ) {
        let parameters = RopeParameters {
            rope_type,
            rope_theta: nested,
            factor,
            original_max_position_embeddings: original,
            partial_rotary_factor: partial,
            mscale_all_dim,
            ..RopeParameters::default()
        };
        let config = DeepseekV2Config {
            rope_theta: top_level,
            rope_scaling: Some(parameters.clone()),
            ..DeepseekV2Config::default()
        };
        let in_range = parameters
            .validate_for(
                "deepseek_v2",
                config.qk_rope_head_dim,
                config.max_position_embeddings,
                top_level,
            )
            .is_ok();
        let translates = rope_and_softmax_scale(&config).is_ok();
        let verdict = config.validate();
        proptest::prop_assert_eq!(verdict.is_ok(), in_range && translates);
        if let Err(error) = verdict
            && in_range
        {
            proptest::prop_assert_eq!(error.field, "rope_scaling");
        }
    }
}
