//! Which value a key of `config.json` gives, and which one its absence gives.

use proptest::prelude::*;
use serde_json::{Map, Value, json};

use super::*;
use crate::models::{config::RopeType, deepseek_v2::V2};

/// Reads a document without validating it.
fn read(document: &Value) -> DeepseekV2Config {
    serde_json::from_value(document.clone()).expect("the document parses")
}

/// Returns the message about a document that cannot be read.
fn refusal(document: Value) -> String {
    match serde_json::from_value::<DeepseekV2Config>(document) {
        Ok(config) => panic!("this must be refused: {config:?}"),
        Err(error) => error.to_string(),
    }
}

/// Returns the keys and values that a configuration is saved with.
fn saved(config: &DeepseekV2Config) -> Map<String, Value> {
    match serde_json::to_value(config).expect("a configuration serializes") {
        Value::Object(keys) => keys,
        other => panic!("a configuration is an object, not {other}"),
    }
}

/// Returns a configuration that differs from the defaults of both generations in every field.
///
/// The numbers are all different, so a value that lands in the wrong field is
/// visible. They do not have to form a model that validates.
fn distinct(model_type: &str) -> DeepseekV2Config {
    DeepseekV2Config {
        model_type: model_type.into(),
        vocab_size: 101,
        hidden_size: 102,
        intermediate_size: 103,
        moe_intermediate_size: 104,
        num_hidden_layers: 105,
        num_nextn_predict_layers: 106,
        num_attention_heads: 107,
        num_key_value_heads: 108,
        n_shared_experts: 109,
        n_routed_experts: 110,
        ep_size: 111,
        routed_scaling_factor: 11.5,
        kv_lora_rank: 113,
        q_lora_rank: Some(114),
        qk_nope_head_dim: 115,
        qk_rope_head_dim: 116,
        v_head_dim: 117,
        topk_method: DeepseekTopKMethod::GroupLimitedGreedy,
        n_group: Some(118),
        topk_group: Some(119),
        num_experts_per_tok: 120,
        moe_layer_freq: 121,
        first_k_dense_replace: 122,
        norm_topk_prob: model_type != V3,
        scoring_func: if model_type == V3 {
            DeepseekScoringFunction::Softmax
        } else {
            DeepseekScoringFunction::Sigmoid
        },
        aux_loss_alpha: 12.5,
        seq_aux: false,
        hidden_act: "gelu".into(),
        max_position_embeddings: 125,
        initializer_range: 13.5,
        rms_norm_eps: 14.5,
        use_cache: false,
        pretraining_tp: 128,
        tie_word_embeddings: true,
        rope_theta: Some(129.0),
        rope_scaling: Some(RopeParameters {
            rope_type: RopeType::Linear,
            factor: Some(130.0),
            ..RopeParameters::default()
        }),
        rope_interleave: false,
        attention_bias: true,
        attention_dropout: 0.25,
        use_mla: false,
        pad_token_id: Some(TokenIds::One(3)),
        bos_token_id: Some(TokenIds::Many(vec![4, 5])),
        eos_token_id: Some(TokenIds::One(6)),
    }
}

/// The value that an absent key means, written out for every key of both generations.
///
/// The right column is `DeepseekV3Config()` of Transformers 5.2.0. Its class
/// has no `scoring_func`, `topk_method`, `moe_layer_freq`, `ep_size`,
/// `aux_loss_alpha`, `seq_aux`, or `use_mla`; those rows hold the only
/// behaviour that it implements or a value that inference does not read. The
/// left column is DeepSeek-V2-Lite, except that groups and RoPE scaling are
/// absent.
fn defaults() -> Vec<(&'static str, Value, Value)> {
    vec![
        ("vocab_size", json!(102_400), json!(129_280)),
        ("hidden_size", json!(2048), json!(7168)),
        ("intermediate_size", json!(10_944), json!(18_432)),
        ("moe_intermediate_size", json!(1408), json!(2048)),
        ("num_hidden_layers", json!(27), json!(61)),
        ("num_nextn_predict_layers", json!(0), json!(0)),
        ("num_attention_heads", json!(16), json!(128)),
        ("num_key_value_heads", json!(16), json!(128)),
        ("n_shared_experts", json!(2), json!(1)),
        ("n_routed_experts", json!(64), json!(256)),
        ("ep_size", json!(1), json!(1)),
        ("routed_scaling_factor", json!(1.0), json!(2.5)),
        ("kv_lora_rank", json!(512), json!(512)),
        ("q_lora_rank", Value::Null, json!(1536)),
        ("qk_nope_head_dim", json!(128), json!(128)),
        ("qk_rope_head_dim", json!(64), json!(64)),
        ("v_head_dim", json!(128), json!(128)),
        ("topk_method", json!("greedy"), json!("noaux_tc")),
        ("n_group", Value::Null, json!(8)),
        ("topk_group", Value::Null, json!(4)),
        ("num_experts_per_tok", json!(6), json!(8)),
        ("moe_layer_freq", json!(1), json!(1)),
        ("first_k_dense_replace", json!(1), json!(3)),
        ("norm_topk_prob", json!(false), json!(true)),
        ("scoring_func", json!("softmax"), json!("sigmoid")),
        ("aux_loss_alpha", json!(0.001), json!(0.001)),
        ("seq_aux", json!(true), json!(true)),
        ("hidden_act", json!("silu"), json!("silu")),
        ("max_position_embeddings", json!(163_840), json!(4096)),
        ("initializer_range", json!(0.02), json!(0.02)),
        ("rms_norm_eps", json!(1e-6), json!(1e-6)),
        ("use_cache", json!(true), json!(true)),
        ("pretraining_tp", json!(1), json!(1)),
        ("tie_word_embeddings", json!(false), json!(false)),
        ("rope_theta", Value::Null, Value::Null),
        ("rope_scaling", Value::Null, Value::Null),
        ("rope_interleave", json!(true), json!(true)),
        ("attention_bias", json!(false), json!(false)),
        ("attention_dropout", json!(0.0), json!(0.0)),
        ("use_mla", json!(true), json!(true)),
        ("pad_token_id", Value::Null, Value::Null),
        ("bos_token_id", json!(100_000), json!(0)),
        ("eos_token_id", json!(100_001), json!(1)),
    ]
}

/// An absent key takes the default of the file's own generation, whatever else the file says.
#[test]
fn every_absent_key_takes_the_default_of_its_generation() {
    for (model_type, pick) in [(V2, 1), (V3, 2)] {
        let full = saved(&distinct(model_type));
        assert_eq!(full.len(), defaults().len() + 1, "every key has a row");
        for (key, v2, v3) in defaults() {
            let default = if pick == 1 { v2 } else { v3 };
            let mut file = full.clone();
            let stated = file.remove(key).expect(key);
            assert_ne!(stated, default, "{model_type}.{key} would show nothing");

            let mut expected = full.clone();
            if key == "rope_theta" {
                // An unset base is not written at all.
                expected.remove(key);
            } else {
                expected.insert(key.into(), default);
            }
            assert_eq!(
                saved(&read(&Value::Object(file))),
                expected,
                "{model_type}.{key}"
            );
        }
    }
}

/// A file that states nothing but its generation is that generation's preset.
///
/// A file without `model_type` stays DeepSeek-V2.
#[test]
fn an_empty_file_is_the_preset_of_its_generation() {
    let v2 = DeepseekV2Config {
        n_group: None,
        topk_group: None,
        rope_scaling: None,
        ..DeepseekV2Config::default()
    };
    assert_eq!(read(&json!({})), v2);
    assert_eq!(read(&json!({"model_type": "deepseek_v2"})), v2);
    let v3 = read(&json!({"model_type": "deepseek_v3"}));
    assert_eq!(v3, DeepseekV2Config::deepseek_v3());
    assert_eq!(v3.model_type, "deepseek_v3");
}

/// A `null` is read as a value. It never brings a default back.
///
/// Five groups of keys: numbers and names, for which `null` is an error;
/// optional settings, for which it means none; numbers of experts and of draft
/// layers, for which it means zero; the layout of the rotary channels, for which
/// it means false; and the number of key and value heads, for which it means one
/// per query head, as in both classes of Transformers. A `deepseek_v3` file
/// cannot take back its RoPE base, because no reference can run such a file.
#[test]
fn a_stated_null_is_not_an_absent_key() {
    let optional = [
        "q_lora_rank",
        "n_group",
        "topk_group",
        "rope_theta",
        "rope_scaling",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
    ];
    let counts = [
        "n_routed_experts",
        "n_shared_experts",
        "num_experts_per_tok",
        "num_nextn_predict_layers",
    ];
    for model_type in [V2, V3] {
        let full = saved(&distinct(model_type));
        for key in full.keys() {
            let mut file = full.clone();
            file.insert(key.clone(), Value::Null);
            let parsed = serde_json::from_value::<DeepseekV2Config>(Value::Object(file));
            let mut expected = full.clone();
            if key == "num_key_value_heads" {
                expected.insert(key.clone(), full["num_attention_heads"].clone());
            } else if counts.contains(&key.as_str()) {
                expected.insert(key.clone(), json!(0));
            } else if key == "rope_interleave" {
                expected.insert(key.clone(), json!(false));
            } else if key == "rope_theta" && model_type == V3 {
                let error = parsed.expect_err("a V3 file without a base").to_string();
                assert!(error.contains("`rope_theta` is null"), "{error}");
                continue;
            } else if key == "rope_theta" {
                expected.remove(key);
            } else if optional.contains(&key.as_str()) {
                expected.insert(key.clone(), Value::Null);
            } else {
                assert!(parsed.is_err(), "{model_type}.{key} accepted null");
                continue;
            }
            assert_eq!(saved(&parsed.expect(key)), expected, "{model_type}.{key}");
        }
    }
}

/// The keys with a second name in Transformers, and another value that both could hold.
fn second_names() -> [(&'static str, &'static str, Value); 3] {
    [
        ("num_local_experts", "n_routed_experts", json!(64)),
        ("num_mtp_layers", "num_nextn_predict_layers", json!(2)),
        (
            "rope_parameters",
            "rope_scaling",
            json!({"rope_type": "linear", "factor": 2.0}),
        ),
    ]
}

/// Every name that Transformers uses for a key is read like the key itself.
///
/// A file may also state both names. Equal values are one statement, and a
/// `null` beside a value says nothing, under either name.
#[test]
fn other_names_of_a_key_are_read() {
    for (name, key, _) in second_names() {
        for model_type in [V2, V3] {
            let expected = saved(&distinct(model_type));
            let value = expected[key].clone();
            for (first, second) in [
                (None, Some(value.clone())),
                (Some(value.clone()), Some(value.clone())),
                (Some(value.clone()), Some(Value::Null)),
                (Some(Value::Null), Some(value.clone())),
            ] {
                let mut file = expected.clone();
                file.remove(key).expect(key);
                let case = format!("{model_type}: {key} {first:?}, {name} {second:?}");
                file.extend(first.map(|value| (key.to_owned(), value)));
                file.extend(second.map(|value| (name.to_owned(), value)));
                assert_eq!(saved(&read(&Value::Object(file))), expected, "{case}");
            }
        }
    }
}

/// Two names of one key with two values are refused, and the message names both.
#[test]
fn two_names_with_different_values_are_refused() {
    for (name, key, other) in second_names() {
        for model_type in [V2, V3] {
            let mut file = saved(&distinct(model_type));
            assert_ne!(file[key], other, "{key} must differ");
            file.insert(name.into(), other.clone());
            let error = refusal(Value::Object(file));
            let expected = format!(
                "`{key}` and `{name}` are two names of one setting, but they state different values"
            );
            assert!(error.starts_with(&expected), "{error}");
        }
    }
}

/// Two mappings that write the same RoPE differently are equal.
#[test]
fn the_two_rope_names_are_compared_by_meaning() {
    let config = read(&json!({
        "rope_scaling": {"type": "linear", "factor": 2},
        "rope_parameters": {"rope_type": "linear", "factor": 2.0, "rope_theta": null},
    }));
    assert_eq!(config.rope_scaling.unwrap().factor, Some(2.0));
}

/// The `YaRN` mapping of the published V3 files with the given extra keys.
fn yarn(extra: &Value) -> Value {
    let mut keys = json!({
        "type": "yarn",
        "factor": 40,
        "original_max_position_embeddings": 4096,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    });
    let extra = extra.as_object().expect("extra keys are an object").clone();
    keys.as_object_mut().unwrap().extend(extra);
    keys
}

/// A V3 file may repeat what other keys say, but not contradict it.
///
/// Transformers lets each of these keys win over the value that it derives, and
/// DeepSeek's code never reads them. A `deepseek_v2` file is read as before.
#[test]
fn repeated_settings_of_a_v3_file_must_agree() {
    let preset = json!({"max_position_embeddings": 163_840, "rope_scaling": yarn(&json!({}))});
    for (key, same, other, reason) in [
        (
            "head_dim",
            json!(64),
            json!(192),
            "`head_dim` is 192, but `qk_rope_head_dim` is 64; \
             Transformers reads the first and DeepSeek's code the second",
        ),
        (
            "qk_head_dim",
            json!(192),
            json!(256),
            "`qk_head_dim` is 256, but `qk_nope_head_dim` and `qk_rope_head_dim` add up to 192; \
             Transformers reads the first and DeepSeek's code the second",
        ),
        (
            "partial_rotary_factor",
            json!(1.0),
            json!(0.5),
            "`partial_rotary_factor` is 0.5, but a full rotation of `qk_rope_head_dim` is 1; \
             Transformers reads the first and DeepSeek's code the second",
        ),
        (
            "original_max_position_embeddings",
            json!(4096),
            json!(8192),
            "`original_max_position_embeddings` is 8192, but inside the RoPE mapping it is 4096; \
             Transformers reads the first and DeepSeek's code the second",
        ),
    ] {
        let file = |model_type: &str, value: &Value| {
            let mut file = preset.clone();
            file["model_type"] = json!(model_type);
            file[key] = value.clone();
            file
        };
        let without = {
            let mut file = preset.clone();
            file["model_type"] = json!(V3);
            read(&file)
        };
        assert_eq!(read(&file(V3, &same)), without, "{key}");
        assert_eq!(read(&file(V3, &Value::Null)), without, "{key}");
        assert_eq!(refusal(file(V3, &other)), reason);
        read(&file(V2, &other));
        // The same V2 file runs as V3 if it chooses its experts like V3.
        let mut routed = file(V2, &other);
        for (key, value) in [("scoring_func", "sigmoid"), ("topk_method", "noaux_tc")] {
            routed[key] = json!(value);
        }
        assert_eq!(refusal(routed), reason);
    }
}

/// Without `YaRN` a trained context has no effect in either reference.
#[test]
fn a_trained_context_without_yarn_is_not_compared() {
    for rope in [
        Value::Null,
        json!({"type": "linear", "factor": 2.0, "original_max_position_embeddings": 512}),
    ] {
        read(&json!({
            "model_type": V3,
            "rope_scaling": rope,
            "original_max_position_embeddings": 64,
        }));
    }
}

/// A `null` base is accepted where the RoPE mapping states the base, as in Transformers.
#[test]
fn a_null_base_needs_another_statement_of_the_base() {
    let file = |rope: Value| json!({"model_type": V3, "rope_theta": null, "rope_scaling": rope});
    let nested = read(&file(yarn(&json!({"rope_theta": 50_000.0}))));
    assert_eq!(nested.rope_theta, None);
    assert_eq!(nested.rope_scaling.unwrap().rope_theta, Some(50_000.0));
    for rope in [Value::Null, yarn(&json!({}))] {
        assert_eq!(
            refusal(file(rope)),
            "`rope_theta` is null, and no reference can run a model without a RoPE base; state \
             the base, or remove the key for a base of 10000"
        );
    }
    let v2 = read(&json!({"model_type": V2, "rope_theta": null}));
    assert_eq!(v2.rope_theta, None);
}

/// A type that nobody knows is kept, so that validation can name it.
#[test]
fn an_unknown_type_is_left_to_validation() {
    let config = read(&json!({"model_type": "deepseek_v9"}));
    assert_eq!(config.model_type, "deepseek_v9");
}

proptest! {
    /// Any configuration is saved and read again without a change.
    ///
    /// All integers are drawn separately, so two exchanged fields cannot hide.
    #[test]
    fn saved_configurations_are_read_back(
        v3 in any::<bool>(),
        numbers in prop::collection::vec(0_usize..1 << 40, 22),
        reals in prop::collection::vec(-1e6_f64..1e6, 6),
        flags in prop::collection::vec(any::<bool>(), 7),
        options in prop::collection::vec(any::<bool>(), 8),
    ) {
        let model_type = if v3 { V3 } else { V2 };
        let config = DeepseekV2Config {
            model_type: model_type.into(),
            vocab_size: numbers[0],
            hidden_size: numbers[1],
            intermediate_size: numbers[2],
            moe_intermediate_size: numbers[3],
            num_hidden_layers: numbers[4],
            num_nextn_predict_layers: numbers[5],
            num_attention_heads: numbers[6],
            num_key_value_heads: numbers[7],
            n_shared_experts: numbers[8],
            n_routed_experts: numbers[9],
            ep_size: numbers[10],
            routed_scaling_factor: reals[0],
            kv_lora_rank: numbers[11],
            q_lora_rank: options[0].then_some(numbers[12]),
            qk_nope_head_dim: numbers[13],
            qk_rope_head_dim: numbers[14],
            v_head_dim: numbers[15],
            topk_method: DeepseekTopKMethod::NoAuxTc,
            n_group: options[1].then_some(numbers[16]),
            topk_group: options[2].then_some(numbers[17]),
            num_experts_per_tok: numbers[18],
            moe_layer_freq: numbers[19],
            first_k_dense_replace: numbers[20],
            norm_topk_prob: flags[0],
            scoring_func: DeepseekScoringFunction::Softmax,
            aux_loss_alpha: reals[1],
            seq_aux: flags[1],
            hidden_act: "gelu".into(),
            max_position_embeddings: numbers[21],
            initializer_range: reals[2],
            rms_norm_eps: reals[3],
            use_cache: flags[2],
            pretraining_tp: 7,
            tie_word_embeddings: flags[3],
            rope_theta: options[3].then_some(reals[4]),
            rope_scaling: options[4].then(|| RopeParameters {
                rope_type: RopeType::Linear,
                ..RopeParameters::default()
            }),
            rope_interleave: flags[4],
            attention_bias: flags[5],
            attention_dropout: reals[5],
            use_mla: flags[6],
            pad_token_id: options[5].then_some(TokenIds::One(1)),
            bos_token_id: options[6].then_some(TokenIds::One(2)),
            eos_token_id: options[7].then_some(TokenIds::Many(vec![3, 4])),
        };
        let text = serde_json::to_string(&config).unwrap();
        prop_assert_eq!(serde_json::from_str::<DeepseekV2Config>(&text).unwrap(), config);
    }
}
