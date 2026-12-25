//! Which value a key of `config.json` gives, and which one its absence gives.

use proptest::prelude::*;
use serde_json::{Map, Value, json};

use super::*;
use crate::models::{config::RopeType, deepseek_v2::V2};

/// Reads a document without validating it.
fn read(document: &Value) -> DeepseekV2Config {
    serde_json::from_value(document.clone()).expect("the document parses")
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
/// Three groups of keys: numbers and names, for which `null` is an error;
/// optional settings, for which it means none; and the number of key and value
/// heads, for which it means one per query head, as in both classes of
/// Transformers.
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
    for model_type in [V2, V3] {
        let full = saved(&distinct(model_type));
        for key in full.keys() {
            let mut file = full.clone();
            file.insert(key.clone(), Value::Null);
            let parsed = serde_json::from_value::<DeepseekV2Config>(Value::Object(file));
            let mut expected = full.clone();
            if key == "num_key_value_heads" {
                expected.insert(key.clone(), full["num_attention_heads"].clone());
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

/// Every name that Transformers uses for a key is read like the key itself.
#[test]
fn other_names_of_a_key_are_read() {
    for (name, key) in [
        ("num_local_experts", "n_routed_experts"),
        ("num_mtp_layers", "num_nextn_predict_layers"),
        ("rope_parameters", "rope_scaling"),
    ] {
        let expected = saved(&distinct(V3));
        let mut file = expected.clone();
        let value = file.remove(key).expect(key);
        file.insert(name.into(), value);
        assert_eq!(saved(&read(&Value::Object(file))), expected, "{name}");
    }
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
