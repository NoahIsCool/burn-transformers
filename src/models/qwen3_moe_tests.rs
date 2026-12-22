//! Configuration checks for sparse-layer cadence, dense overrides, and router bounds.

use serde_json::json;

use super::*;
use crate::{
    models::config::{ConfigLoadError, RopeType},
    position::RotaryFrequencies,
};

/// Sparse cadence selects every second block, while an explicit dense override takes precedence.
#[test]
fn sparse_step_and_dense_overrides_define_layer_kind() {
    let config = Qwen3MoeConfig {
        num_hidden_layers: 4,
        decoder_sparse_step: 2,
        mlp_only_layers: vec![3],
        ..Qwen3MoeConfig::default()
    };
    assert!(!config.is_moe_layer(0));
    assert!(config.is_moe_layer(1));
    assert!(!config.is_moe_layer(3));
}

/// Selecting five experts from a four-expert bank must fail configuration validation.
#[test]
fn rejects_more_selected_experts_than_exist() {
    let config = Qwen3MoeConfig {
        num_experts: 4,
        num_experts_per_tok: 5,
        ..Qwen3MoeConfig::default()
    };
    assert!(config.validate().is_err());
}

/// A small valid topology: four routed blocks of eight experts with grouped-query attention.
fn valid() -> Qwen3MoeConfig {
    Qwen3MoeConfig {
        vocab_size: 32,
        hidden_size: 8,
        intermediate_size: 12,
        num_hidden_layers: 4,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 4,
        max_position_embeddings: 64,
        max_window_layers: 4,
        moe_intermediate_size: 6,
        num_experts: 8,
        num_experts_per_tok: 2,
        ..Qwen3MoeConfig::default()
    }
}

/// Returns the field and reason of a configuration that must fail validation.
fn rejection(config: &Qwen3MoeConfig) -> (&'static str, String) {
    let error = config
        .validate()
        .expect_err("the mutated configuration must fail validation");
    assert_eq!(error.architecture, "qwen3_moe");
    (error.field, error.reason)
}

/// Every independent topology rule reports its own serialized field and reason.
///
/// Each case perturbs one field of a valid configuration, so the error proves
/// that rule (not an earlier one) rejected it; the base case validates.
#[test]
fn each_topology_rule_names_its_field_and_reason() {
    valid().validate().expect("the base topology validates");
    let cases: Vec<(Qwen3MoeConfig, &str, &str)> = vec![
        (
            Qwen3MoeConfig {
                model_type: "qwen3".into(),
                ..valid()
            },
            "model_type",
            "expected one of [\"qwen3_moe\"], found \"qwen3\"",
        ),
        (
            Qwen3MoeConfig {
                num_experts: 0,
                ..valid()
            },
            "num_experts",
            "must be nonzero",
        ),
        (
            Qwen3MoeConfig {
                num_attention_heads: 3,
                ..valid()
            },
            "num_attention_heads",
            "must be divisible by num_key_value_heads",
        ),
        (
            Qwen3MoeConfig {
                num_experts_per_tok: 9,
                ..valid()
            },
            "num_experts_per_tok",
            "cannot exceed num_experts",
        ),
        (
            Qwen3MoeConfig {
                hidden_act: "gelu".into(),
                ..valid()
            },
            "hidden_act",
            "released Qwen3 expert and dense blocks require SiLU",
        ),
        (
            Qwen3MoeConfig {
                rms_norm_eps: 0.0,
                ..valid()
            },
            "rms_norm_eps",
            "must be finite and greater than zero",
        ),
        (
            Qwen3MoeConfig {
                attention_dropout: 1.5,
                ..valid()
            },
            "attention_dropout",
            "must be finite and in [0, 1]",
        ),
        (
            Qwen3MoeConfig {
                router_aux_loss_coef: -0.001,
                ..valid()
            },
            "router_aux_loss_coef",
            "must be finite and non-negative",
        ),
        (
            Qwen3MoeConfig {
                router_aux_loss_coef: f64::NAN,
                ..valid()
            },
            "router_aux_loss_coef",
            "must be finite and non-negative",
        ),
        (
            Qwen3MoeConfig {
                use_sliding_window: true,
                sliding_window: None,
                ..valid()
            },
            "sliding_window",
            "is required when use_sliding_window is true",
        ),
        (
            Qwen3MoeConfig {
                use_sliding_window: true,
                sliding_window: Some(0),
                ..valid()
            },
            "sliding_window",
            "must be nonzero",
        ),
        (
            Qwen3MoeConfig {
                use_sliding_window: true,
                sliding_window: Some(65),
                ..valid()
            },
            "sliding_window",
            "cannot exceed max_position_embeddings",
        ),
        (
            Qwen3MoeConfig {
                mlp_only_layers: vec![4],
                ..valid()
            },
            "mlp_only_layers",
            "indices must be unique and less than num_hidden_layers",
        ),
        (
            Qwen3MoeConfig {
                mlp_only_layers: vec![1, 1],
                ..valid()
            },
            "mlp_only_layers",
            "indices must be unique and less than num_hidden_layers",
        ),
        (
            Qwen3MoeConfig {
                mlp_only_layers: vec![0, 1, 2, 3],
                ..valid()
            },
            "decoder_sparse_step",
            "schedule does not contain an MoE layer",
        ),
        (
            Qwen3MoeConfig {
                decoder_sparse_step: 5,
                ..valid()
            },
            "decoder_sparse_step",
            "schedule does not contain an MoE layer",
        ),
        (
            Qwen3MoeConfig {
                rope_theta: Some(0.5),
                ..valid()
            },
            "rope_theta",
            "must be finite and at least one",
        ),
        (
            Qwen3MoeConfig {
                pad_token_id: Some(TokenIds::One(32)),
                ..valid()
            },
            "pad_token_id",
            "contains an ID outside the vocabulary",
        ),
        (
            Qwen3MoeConfig {
                bos_token_id: Some(TokenIds::Many(Vec::new())),
                ..valid()
            },
            "bos_token_id",
            "must contain at least one token ID",
        ),
        (
            Qwen3MoeConfig {
                eos_token_id: Some(TokenIds::Many(vec![1, 32])),
                ..valid()
            },
            "eos_token_id",
            "contains an ID outside the vocabulary",
        ),
    ];
    for (config, field, reason) in cases {
        assert_eq!(rejection(&config), (field, reason.to_owned()));
    }
}

/// An enabled window at exactly the position limit, and in-vocabulary token IDs, validate.
#[test]
fn boundary_window_and_token_ids_validate() {
    let config = Qwen3MoeConfig {
        use_sliding_window: true,
        sliding_window: Some(64),
        pad_token_id: Some(TokenIds::One(31)),
        bos_token_id: Some(TokenIds::Many(vec![0, 31])),
        eos_token_id: Some(TokenIds::One(0)),
        mlp_only_layers: vec![0, 1, 2],
        ..valid()
    };
    config.validate().expect("boundary values validate");
    assert!(!config.is_moe_layer(2));
    assert!(config.is_moe_layer(3));
}

/// The RoPE translator reports a non-unit partial rotary factor at its RoPE field.
#[test]
fn rope_config_rejects_partial_rotation() {
    let config = Qwen3MoeConfig {
        rope_parameters: Some(RopeParameters {
            partial_rotary_factor: Some(0.5),
            ..RopeParameters::default()
        }),
        ..valid()
    };
    let error = config
        .rope_config()
        .expect_err("Qwen3-MoE rotates whole heads");
    assert!(
        error.to_string().contains("qwen3_moe"),
        "unexpected diagnostic: {error}"
    );
    assert_eq!(valid().rope_config().unwrap().head_dimension(), 4);
}

/// Transformers 5.2.0 `Qwen3MoeRotaryEmbedding.inv_freq` at `head_dim = 8`, theta `10^4`.
///
/// These are `theta^(-2i/8)` for `i` in `0..4`. The reference gives them for a
/// config without any RoPE key and for a nested mapping without a theta.
const INVERSE_FREQUENCIES_10_000: [f32; 4] = [1.0, 0.1, 0.01, 0.001];

/// The same reference frequencies for theta `10^6`, the base of the released models.
const INVERSE_FREQUENCIES_1_000_000: [f32; 4] = [1.0, 0.031_622_78, 0.001, 3.162_277_4e-5];

/// Reads a tiny `config.json` whose only RoPE keys are the ones in `rope`.
///
/// The document has the topology of [`valid`] with eight-wide heads, which
/// leaves the top-level base unset and therefore unwritten. The other RoPE key
/// is removed before `rope` is added, because a key that is absent (not one
/// holding a default) is what these tests are about.
fn read_with_rope(rope: serde_json::Value) -> Result<Qwen3MoeConfig, ConfigLoadError> {
    let mut document = serde_json::to_value(Qwen3MoeConfig {
        head_dim: 8,
        ..valid()
    })
    .expect("the tiny topology serializes");
    let keys = document.as_object_mut().expect("a config is an object");
    assert!(!keys.contains_key("rope_theta"), "an unset base is written");
    keys.remove("rope_parameters")
        .expect("a serialized RoPE key");
    keys.extend(rope.as_object().expect("RoPE keys are an object").clone());
    Qwen3MoeConfig::from_json_str(&document.to_string())
}

/// Asserts the rotary frequencies the graph would use, to a relative `1e-6`.
///
/// This checks `theta^(-2i/d)` itself, so a base that was parsed but not used
/// cannot pass.
fn assert_frequencies(config: &Qwen3MoeConfig, expected: &[f32; 4], case: &str) {
    let rope = config
        .rope_config()
        .unwrap_or_else(|error| panic!("{case}: {error}"));
    let frequencies = RotaryFrequencies::new(rope, 1).expect("rotary frequencies");
    assert_eq!(frequencies.inverse().len(), expected.len(), "{case}");
    for (&actual, &expected) in frequencies.inverse().iter().zip(expected) {
        assert!(
            ((actual - expected) / expected).abs() <= 1e-6,
            "{case}: {actual} instead of {expected}"
        );
    }
    assert_eq!(frequencies.amplitude(), 1.0, "{case}");
}

/// Every way a file states its RoPE base gives the reference's frequencies, also when re-saved.
///
/// Transformers 4.x writes a top-level `rope_theta` beside `rope_scaling:
/// null`; 5.x writes one nested `rope_parameters` mapping and no top-level key.
/// Regression: the preset theta of 10,000 filled the absent top-level key and
/// then contradicted the nested one, so a model re-saved by Transformers 5.x
/// could not be built.
#[test]
fn every_rope_layout_gives_the_reference_frequencies() {
    for (case, rope, expected) in [
        ("no RoPE key", json!({}), &INVERSE_FREQUENCIES_10_000),
        (
            "nested mapping without a theta",
            json!({"rope_parameters": {"rope_type": "default"}}),
            &INVERSE_FREQUENCIES_10_000,
        ),
        (
            "nested theta only",
            json!({"rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0}}),
            &INVERSE_FREQUENCIES_1_000_000,
        ),
        (
            "top-level theta only",
            json!({"rope_theta": 1_000_000, "rope_scaling": null}),
            &INVERSE_FREQUENCIES_1_000_000,
        ),
        (
            "equal nested and top-level thetas",
            json!({
                "rope_theta": 1_000_000.0,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0},
            }),
            &INVERSE_FREQUENCIES_1_000_000,
        ),
    ] {
        let config = read_with_rope(rope).unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_frequencies(&config, expected, case);

        let saved = serde_json::to_string(&config).expect("a parsed config serializes");
        let reread =
            Qwen3MoeConfig::from_json_str(&saved).unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(reread, config, "{case}");
        assert_frequencies(&reread, expected, case);
    }
}

/// A configuration without a top-level base is saved without that key, not with `null`.
///
/// Transformers 5.2.0 takes 10,000 for an absent key, but it keeps an explicit
/// `null`. If the file has no nested base either, building the model then fails
/// with a `TypeError`, because `None` cannot be raised to a power. The preset
/// used to be saved with the number 10,000, so its file must stay readable.
#[test]
fn an_unset_rope_base_is_not_serialized() {
    for (rope_theta, saved) in [(None, None), (Some(1_000_000.0), Some(json!(1_000_000.0)))] {
        let config = Qwen3MoeConfig {
            rope_theta,
            ..Qwen3MoeConfig::default()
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
        ("qwen3_moe", "rope_parameters")
    );
    for value in ["1000000", "500000"] {
        assert!(error.reason.contains(value), "{}", error.reason);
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
        factor in proptest::option::of(proptest::sample::select(vec![0.5, 1.0, 4.0])),
        original in proptest::option::of(proptest::sample::select(vec![16_usize, 64, 128])),
        partial in proptest::option::of(proptest::sample::select(vec![0.5, 1.0])),
    ) {
        let parameters = RopeParameters {
            rope_type,
            rope_theta: nested,
            factor,
            original_max_position_embeddings: original,
            partial_rotary_factor: partial,
            ..RopeParameters::default()
        };
        let config = Qwen3MoeConfig {
            rope_theta: top_level,
            rope_parameters: Some(parameters.clone()),
            ..valid()
        };
        let in_range = parameters
            .validate_for("qwen3_moe", config.head_dim, config.max_position_embeddings, top_level)
            .is_ok();
        let translates = config.rope_config().is_ok();
        let verdict = config.validate();
        proptest::prop_assert_eq!(verdict.is_ok(), in_range && translates);
        if let Err(error) = verdict
            && in_range
        {
            proptest::prop_assert_eq!(error.field, "rope_parameters");
        }
    }
}

proptest::proptest! {
    /// The `O(L + M)` schedule check agrees with the verified per-block reference.
    ///
    /// Validation marks the `mlp_only_layers` overrides once; it must reject
    /// exactly the repeated or out-of-range overrides and exactly the schedules
    /// in which `plan::any_sparse_layer` (verified in `verus/qwen.rs`) finds no
    /// sparse block.
    #[test]
    fn schedule_validation_matches_the_verified_reference(
        layers in 1usize..12,
        step in 1usize..5,
        overrides in proptest::collection::vec(0usize..14, 0..8),
    ) {
        let config = Qwen3MoeConfig {
            num_hidden_layers: layers,
            max_window_layers: layers,
            decoder_sparse_step: step,
            mlp_only_layers: overrides.clone(),
            ..valid()
        };
        let unique = overrides.iter().collect::<std::collections::HashSet<_>>().len() == overrides.len();
        let in_range = overrides.iter().all(|&index| index < layers);
        match config.validate() {
            Ok(()) => {
                proptest::prop_assert!(unique && in_range);
                proptest::prop_assert!(plan::any_sparse_layer(layers, step, 8, &overrides));
            }
            Err(error) if error.field == "mlp_only_layers" => {
                proptest::prop_assert!(!(unique && in_range));
            }
            Err(error) => {
                proptest::prop_assert_eq!(error.field, "decoder_sparse_step");
                proptest::prop_assert!(unique && in_range);
                proptest::prop_assert!(!plan::any_sparse_layer(layers, step, 8, &overrides));
            }
        }
    }
}

/// A long `mlp_only_layers` list validates in linear time, accepted or not.
///
/// Regression for the review of CFG-COUNT-1 (QWEN-MOE-LM-SCAN): validation
/// scanned the whole override list once per block, `O(L · M)`. With every
/// block but the last listed as dense, `2^16` blocks took seconds in a
/// debug build (about `4 · 10^9` comparisons), and a 16 MiB config at the
/// layer bound minutes. Both verdicts must arrive well within one second.
#[test]
fn long_override_lists_validate_in_linear_time() {
    let layers = 1 << 16;
    let mut config = Qwen3MoeConfig {
        num_hidden_layers: layers,
        max_window_layers: layers,
        decoder_sparse_step: 1,
        // Descending, so the last (only sparse) block is listed last.
        mlp_only_layers: (0..layers - 1).rev().collect(),
        ..valid()
    };
    let started = std::time::Instant::now();
    config.validate().expect("the last block is sparse");
    config.decoder_sparse_step = layers + 1;
    let error = config.validate().expect_err("no block is sparse");
    let elapsed = started.elapsed();
    assert_eq!(error.field, "decoder_sparse_step");
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "validation took {elapsed:?}"
    );
}
