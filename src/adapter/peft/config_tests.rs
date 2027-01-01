//! Options of `adapter_config.json`: scales, module rules, and what is refused.

use std::path::Path;

use proptest::prelude::*;
use serde_json::json;

use super::*;

/// Parses a configuration that has `options` beside the adapter type.
fn parsed(options: Value) -> Result<PeftConfig> {
    let mut config = options;
    config["peft_type"] = "LORA".into();
    PeftConfig::parse(&config.to_string(), Path::new("adapter_config.json"))
}

/// Returns the message of the error that `options` cause.
fn refusal_of(options: Value) -> String {
    parsed(options).unwrap_err().to_string()
}

/// Missing options have PEFT's defaults, `r = alpha = 8`.
#[test]
fn defaults_are_those_of_peft() {
    let config = parsed(json!({})).unwrap();
    assert_eq!(config.rank_and_scale("lm_head"), (8, 1.0));
    assert_eq!(config.base_model(), None);
}

/// Without `target_modules`, PEFT looks up the type of the base model, which the file
/// does not tell.
#[test]
fn missing_targets_leave_the_modules_open() {
    let lists = [json!({}), json!({"target_modules": null})];
    for options in lists {
        let config = parsed(options).unwrap();
        assert_eq!(config.adapts("lm_head", false), None);
        assert!(config.unused_targets(&MODULES, &MODULES).is_empty());
        for layers in [&[][..], &MODULES] {
            let remarks = config.remarks(layers);
            assert_eq!(remarks.len(), 1, "{remarks:?}");
            assert!(remarks[0].contains("target_modules is missing"));
        }
    }
    // An adapter of bare parameters needs none, unless the file has other modules.
    let config = parsed(json!({"target_parameters": ["experts.down_proj"]})).unwrap();
    assert!(config.remarks(&[]).is_empty());
    assert_eq!(config.remarks(&["lm_head"]).len(), 1);
    assert_eq!(config.adapts("mlp.experts.down_proj", true), Some(true));
    assert_eq!(config.adapts("mlp.experts.up_proj", true), Some(false));
}

/// The scale is `alpha / r`, or `alpha / √r` for rank-stabilized adapters.
#[test]
fn scales_follow_rank_and_alpha() {
    for (options, rank, scale) in [
        (json!({"r": 4, "lora_alpha": 16}), 4, 4.0),
        (json!({"r": 16, "lora_alpha": 1}), 16, 0.0625),
        (
            json!({"r": 4, "lora_alpha": 16, "use_rslora": true}),
            4,
            8.0,
        ),
        (json!({"r": 2, "lora_alpha": 0.5}), 2, 0.25),
        (json!({"r": 3, "lora_alpha": -6}), 3, -2.0),
    ] {
        let config = parsed(options.clone()).unwrap();
        assert_eq!(config.rank_and_scale("q_proj"), (rank, scale), "{options}");
    }
}

/// Patterns replace rank and numerator of the modules that they match.
///
/// `json!` sorts the keys, as PEFT does when it writes a file, so `layers` is tried
/// before `q_proj`.
#[test]
fn patterns_make_exceptions() {
    let config = parsed(json!({
        "r": 8,
        "lora_alpha": 16,
        "rank_pattern": {"q_proj": 4, r"layers\.1\..*": 2},
        "alpha_pattern": {r"^model\.layers\.1\.self_attn\.q_proj": 32, "head": 1},
    }))
    .unwrap();
    for (module, expected) in [
        ("model.layers.0.self_attn.q_proj", (4, 4.0)),
        ("model.layers.1.self_attn.q_proj", (2, 16.0)),
        ("model.layers.1.self_attn.v_proj", (2, 8.0)),
        ("model.layers.0.self_attn.v_proj", (8, 2.0)),
        // Endings begin after a dot.
        ("lm_head", (8, 2.0)),
    ] {
        assert_eq!(config.rank_and_scale(module), expected, "{module}");
    }
}

/// If several keys match, the first one in the file counts, whatever their names are.
#[test]
fn the_first_matching_pattern_counts() {
    for (json, rank) in [
        (
            r#"{"peft_type": "LORA", "rank_pattern": {"q_proj": 4, ".*": 2}}"#,
            4,
        ),
        (
            r#"{"peft_type": "LORA", "rank_pattern": {".*": 2, "q_proj": 4}}"#,
            2,
        ),
    ] {
        let config = PeftConfig::parse(json, Path::new("adapter_config.json")).unwrap();
        assert_eq!(config.rank_and_scale("model.q_proj").0, rank, "{json}");
    }
}

/// A key that occurs twice has no order that both languages agree on.
#[test]
fn repeated_pattern_keys_are_refused() {
    let json = r#"{"peft_type": "LORA", "rank_pattern": {"q_proj": 4, "q_proj": 2}}"#;
    let error = PeftConfig::parse(json, Path::new("adapter_config.json")).unwrap_err();
    assert!(error.to_string().contains("occurs twice"), "{error}");
}

/// A model with many experts may have an exception for every matrix.
#[test]
fn thousands_of_exceptions_are_accepted() {
    let module = |index: usize| format!("model.layers.3.mlp.experts.{index}.up_proj");
    let rank = |index: usize| index % 7 + 1;
    let ranks: serde_json::Map<String, Value> = (0..20_000)
        .map(|index| (module(index), json!(rank(index))))
        .collect();
    let config = parsed(json!({"rank_pattern": ranks})).unwrap();
    for index in [0, 5, 19_998] {
        assert_eq!(config.rank_and_scale(&module(index)).0, rank(index));
    }
}

/// A small file cannot make the reader allocate gigabytes for its expressions.
#[test]
fn hostile_expressions_are_refused() {
    let ranks: serde_json::Map<String, Value> = (0..1_000)
        .map(|index| (format!(r"{index}\w{{180}}"), json!(8)))
        .collect();
    let error = parsed(json!({"rank_pattern": ranks})).unwrap_err();
    assert!(error.to_string().contains("rank_pattern"), "{error}");
    assert!(error.to_string().contains("8192 characters"), "{error}");
    // Selections only describe the file, so it can be read without them.
    let config = parsed(json!({"target_modules": r"(\w{90}){90}"})).unwrap();
    assert!(config.remarks(&[])[0].contains("8192 characters"));
}

/// Malformed files, zero ranks and unreadable patterns are errors with a location.
#[test]
fn unusable_values_are_refused() {
    let path = Path::new("adapter_config.json");
    for json in ["", "[]", r#"{"peft_type": "LORA", "r": -1}"#] {
        let error = PeftConfig::parse(json, path).unwrap_err().to_string();
        assert!(error.contains("adapter_config.json"), "{json}: {error}");
    }
    for (options, expected) in [
        (json!({"r": 0}), "adapter_config.r"),
        (json!({"rank_pattern": {"q_proj": 0}}), "adapter_config.r"),
        (
            json!({"rank_pattern": {"(?!q)": 1}}),
            "adapter_config.rank_pattern",
        ),
        (
            json!({"alpha_pattern": {"[a[b]": 1}}),
            "adapter_config.alpha_pattern",
        ),
        (json!({"rank_pattern": 4}), "an object with one value"),
    ] {
        let error = refusal_of(options.clone());
        assert!(error.contains(expected), "{options}: {error}");
    }
}

/// Every option that changes what the factors mean is refused by its name.
#[test]
fn options_with_another_meaning_are_refused_by_name() {
    for (option, value) in [
        ("use_dora", json!(true)),
        ("use_qalora", json!(true)),
        ("lora_bias", json!(true)),
        ("modules_to_save", json!(["lm_head"])),
        ("trainable_token_indices", json!([1, 2])),
        ("trainable_token_indices", json!({"embed_tokens": [1]})),
        ("alora_invocation_tokens", json!([5])),
        ("arrow_config", json!({"top_k": 3})),
        ("layer_replication", json!([[0, 4], [2, 5]])),
        ("megatron_config", json!({"num_layers": 2})),
        ("bias", json!("all")),
        ("bias", json!("lora_only")),
        ("init_lora_weights", json!("pissa")),
        ("init_lora_weights", json!("pissa_niter_16")),
        ("init_lora_weights", json!("OLoRA")),
        ("init_lora_weights", json!("corda")),
        ("init_lora_weights", json!("loftq")),
        // Options of later versions.
        ("use_bdlora", json!(true)),
        ("velora_config", json!({"weight": 1})),
        ("a_new_mode", json!("fast")),
    ] {
        let error = refusal_of(json!({ option: value }));
        assert!(
            error.contains(&format!("adapter_config.{option}")),
            "{option}: {error}"
        );
    }
}

/// Another kind of adapter, or none at all, is no low-rank adapter.
#[test]
fn other_adapter_types_are_refused() {
    for (json, expected) in [
        (r#"{"peft_type": "ADALORA"}"#, "ADALORA"),
        (r#"{"peft_type": "IA3", "use_dora": true}"#, "IA3"),
        (r#"{"r": 4}"#, "does not say LORA"),
    ] {
        let error = PeftConfig::parse(json, Path::new("adapter_config.json"))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("adapter_config.peft_type") && error.contains(expected),
            "{json}: {error}"
        );
    }
}

/// The file that PEFT 0.18.1 writes for a plain adapter has all options switched off.
///
/// The keys are those of `LoraConfig(r=4, target_modules=["q_proj"]).to_dict()`.
#[test]
fn switched_off_options_are_accepted() {
    let config = parsed(json!({
        "alora_invocation_tokens": null,
        "alpha_pattern": {},
        "arrow_config": null,
        "auto_mapping": null,
        "base_model_name_or_path": "tiny",
        "bias": "none",
        "corda_config": null,
        "ensure_weight_tying": false,
        "eva_config": null,
        "exclude_modules": null,
        "fan_in_fan_out": false,
        "inference_mode": true,
        "init_lora_weights": true,
        "layer_replication": null,
        "layers_pattern": null,
        "layers_to_transform": null,
        "loftq_config": {},
        "lora_alpha": 8,
        "lora_bias": false,
        "lora_dropout": 0.1,
        "megatron_config": null,
        "megatron_core": "megatron.core",
        "modules_to_save": null,
        "peft_version": "0.18.1",
        "qalora_group_size": 16,
        "r": 4,
        "rank_pattern": {},
        "revision": null,
        "target_modules": ["q_proj"],
        "target_parameters": null,
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": null,
        "use_dora": false,
        "use_qalora": false,
        "use_rslora": false,
    }))
    .unwrap();
    assert_eq!(config.base_model(), Some("tiny"));
    assert_eq!(config.rank_and_scale("q_proj"), (4, 2.0));
    let remarks = config.remarks(&["q_proj"]);
    assert!(remarks.is_empty(), "{remarks:?}");
}

/// Initializations that only draw the factors do not matter once the file is loaded.
#[test]
fn plain_initializations_are_accepted() {
    for value in [
        json!(null),
        json!(true),
        json!(false),
        json!("gaussian"),
        json!("Gaussian"),
        json!("eva"),
        json!("orthogonal"),
    ] {
        assert!(
            parsed(json!({"init_lora_weights": value})).is_ok(),
            "{value}"
        );
    }
}

/// Values that PEFT 0.18.1 raises an error for say nothing about the base weights.
///
/// PEFT compares some names exactly and others in any case.
#[test]
fn unknown_initializations_are_refused() {
    for value in [
        json!(1),
        json!(5),
        json!(["gaussian"]),
        json!({"eva": true}),
        json!("kaiming"),
        json!("Eva"),
        json!("PiSSA"),
    ] {
        let error = refusal_of(json!({"init_lora_weights": value}));
        assert!(
            error.contains("adapter_config.init_lora_weights")
                && error.contains("no initialization of PEFT"),
            "{value}: {error}"
        );
    }
}

/// An unknown option matters if it is switched on; a number alone does not tell.
#[test]
fn unknown_options_are_refused_only_when_set() {
    let remarks = |option: &str, value: &Value| {
        let config = parsed(json!({"target_modules": [], option: value})).unwrap();
        config.remarks(&[])
    };
    for value in [json!(null), json!(false), json!(""), json!([]), json!({})] {
        assert!(remarks("a_new_mode", &value).is_empty(), "{value}");
    }
    assert_eq!(
        remarks("a_new_size", &json!(16)),
        ["the option a_new_size = 16 is unknown"]
    );
}

/// Names of modules that the rules below are tried on.
const MODULES: [&str; 6] = [
    "model.layers.0.self_attn.q_proj",
    "model.layers.1.self_attn.q_proj",
    "model.layers.1.self_attn.v_proj",
    "model.layers.12.mlp.experts.1.down_proj",
    "encoder.block.1.layer.0.SelfAttention.q",
    "lm_head",
];

/// Returns the positions in [`MODULES`] for which a configuration gives `answer`.
fn positions(config: &PeftConfig, answer: Option<bool>) -> Vec<usize> {
    (0..MODULES.len())
        .filter(|&module| config.adapts(MODULES[module], false) == answer)
        .collect()
}

/// Returns the positions in [`MODULES`] that a configuration adapts.
fn adapted(options: Value) -> Vec<usize> {
    positions(&parsed(options).unwrap(), Some(true))
}

/// Lists select by exact name or ending, a single string by a whole-name expression.
///
/// The expected positions are the results of PEFT 0.18.1's `check_target_module_exists`.
#[test]
fn target_modules_select_as_in_peft() {
    for (options, expected) in [
        (json!({"target_modules": ["q_proj"]}), vec![0, 1]),
        (json!({"target_modules": ["proj"]}), vec![]),
        (
            json!({"target_modules": ["self_attn.v_proj", "lm_head"]}),
            vec![2, 5],
        ),
        (json!({"target_modules": r".*layers\.1\..*"}), vec![1, 2]),
        (json!({"target_modules": "q_proj"}), vec![]),
        (
            json!({"target_modules": ["q", "lm_head"], "exclude_modules": ["lm_head"]}),
            vec![4],
        ),
        (
            json!({"target_modules": ["q_proj", "v_proj"], "exclude_modules": ".*q_proj"}),
            vec![2],
        ),
        (
            json!({"target_modules": ["q_proj", "v_proj", "lm_head"], "layers_to_transform": 1}),
            vec![1, 2, 5],
        ),
        (
            json!({"target_modules": ["q_proj", "head"], "layers_to_transform": [0, 12]}),
            vec![0],
        ),
        (
            json!({"target_modules": ["q_proj", "v_proj"], "layers_to_transform": []}),
            vec![0, 1, 2],
        ),
        (json!({"target_modules": []}), vec![]),
        (json!({"target_modules": ""}), vec![]),
    ] {
        let config = parsed(options.clone()).unwrap();
        assert_eq!(positions(&config, Some(true)), expected, "{options}");
        // Every other module is known to be left out.
        assert!(positions(&config, None).is_empty(), "{options}");
    }
}

/// The layer number is the last one behind the name of a list.
///
/// The expected layers come from the expression in PEFT, evaluated by Python. The last
/// one has a group in front of the number, which PEFT fails to read as an integer.
#[test]
fn layers_are_found_as_in_peft() {
    for (lists, layer, expected) in [
        (json!(null), 1, vec![1, 2, 3]),
        (json!(null), 12, vec![]),
        (json!("layers"), 12, vec![3]),
        (json!(["h", "layers"]), 12, vec![3]),
        (json!("h"), 1, vec![]),
        (json!(""), 0, vec![0, 4]),
        (json!([""]), 0, vec![]),
        (json!("block"), 1, vec![4]),
        (json!("(?:block|layer)"), 0, vec![4]),
        (json!("(block)"), 1, vec![]),
    ] {
        let options = json!({
            // Endings, because the rule does not apply to full names.
            "target_modules": ["q_proj", "v_proj", "down_proj", "SelfAttention.q"],
            "layers_to_transform": [layer],
            "layers_pattern": lists,
        });
        assert_eq!(adapted(options), expected, "{lists} {layer}");
    }
}

/// Rules that cannot be evaluated are remarked, and leave only those modules open that
/// depend on them.
#[test]
fn unreadable_rules_are_remarked() {
    let layers = |targets: Value, lists: Value| {
        json!({
            "target_modules": targets,
            "layers_to_transform": [1],
            "layers_pattern": lists,
        })
    };
    let unreadable = "(?!h).*";
    for (options, expected, adapted, open) in [
        (
            json!({"target_modules": "all-linear"}),
            "all-linear",
            vec![],
            vec![0, 1, 2, 3, 4, 5],
        ),
        (
            json!({"target_modules": "(?!lm_head).*"}),
            "target_modules",
            vec![],
            vec![0, 1, 2, 3, 4, 5],
        ),
        (
            json!({"target_modules": ["q_proj"], "exclude_modules": "(?!model).*"}),
            "exclude_modules",
            vec![],
            vec![0, 1],
        ),
        (
            layers(json!(["q_proj"]), json!(unreadable)),
            "layers_pattern",
            vec![],
            vec![0, 1],
        ),
        // Layer numbers do not restrict modules that are named in full.
        (
            layers(json!(["q_proj", MODULES[0]]), json!(unreadable)),
            "layers_pattern",
            vec![0],
            vec![1],
        ),
        // The first expression that finds a layer decides.
        (
            layers(json!(["q_proj"]), json!(["layers", unreadable])),
            "layers_pattern",
            vec![1],
            vec![],
        ),
        (
            layers(json!(["q_proj"]), json!([unreadable, "layers"])),
            "layers_pattern",
            vec![],
            vec![0, 1],
        ),
    ] {
        let config = parsed(options.clone()).unwrap();
        let remarks = config.remarks(&MODULES);
        assert_eq!(remarks.len(), 1, "{options}: {remarks:?}");
        assert!(remarks[0].contains(expected), "{options}: {remarks:?}");
        assert_eq!(positions(&config, Some(true)), adapted, "{options}");
        assert_eq!(positions(&config, None), open, "{options}");
        assert!(config.unused_targets(&MODULES, &MODULES).is_empty());
    }
    // A target that an unreadable rule may take back is not reported as unused.
    let options = json!({"target_modules": ["w_proj"], "exclude_modules": "(?!model).*"});
    let config = parsed(options).unwrap();
    assert!(config.unused_targets(&MODULES, &MODULES).is_empty());
}

/// Parameters are selected by path or by ending, unless their owner is a target itself.
#[test]
fn target_parameters_name_parameters_of_modules() {
    let config = parsed(json!({
        "target_modules": ["q_proj"],
        "target_parameters": [
            "experts.gate_up_proj",
            "model.layers.0.mlp.experts.down_proj",
            "mlp.gate.weight",
            "q_proj.weight",
        ],
    }))
    .unwrap();
    for (owner, expected) in [
        (
            "model.layers.0.mlp.experts",
            vec!["down_proj", "gate_up_proj"],
        ),
        ("model.layers.1.mlp.experts", vec!["gate_up_proj"]),
        ("model.layers.1.mlp.gate", vec!["weight"]),
        ("model.layers.1.self_attn.q_proj", vec![]),
        ("lm_head", vec![]),
    ] {
        assert_eq!(config.parameters_of(owner), expected, "{owner}");
    }
    for (module, stacked, expected) in [
        ("model.layers.0.mlp.experts.down_proj", true, true),
        ("model.layers.1.mlp.experts.down_proj", true, false),
        ("model.layers.1.mlp.gate", false, true),
        ("model.layers.1.self_attn.q_proj", false, true),
        ("lm_head", false, false),
    ] {
        assert_eq!(config.adapts(module, stacked), Some(expected), "{module}");
    }
}

/// `target_modules` selects layers, but not the parameters of stacked experts.
#[test]
fn target_modules_select_no_stacked_parameter() {
    let config = parsed(json!({"target_modules": ["down_proj"]})).unwrap();
    for (module, stacked, expected) in [
        ("model.layers.0.mlp.down_proj", false, true),
        ("model.layers.1.mlp.experts.0.down_proj", false, true),
        ("model.layers.1.mlp.experts.down_proj", true, false),
    ] {
        assert_eq!(config.adapts(module, stacked), Some(expected), "{module}");
    }
    let parameter = ["model.layers.1.mlp.experts.down_proj"];
    assert_eq!(config.unused_targets(&parameter, &[]), ["down_proj"]);
}

/// A parameter named without its module is one of every module.
#[test]
fn a_bare_parameter_belongs_to_every_module() {
    let config = parsed(json!({"target_parameters": ["weight", "weight"]})).unwrap();
    assert_eq!(config.parameters_of("lm_head"), ["weight"]);
    assert_eq!(config.adapts(MODULES[2], false), Some(true));
}

/// Targets without a module in the file are listed.
#[test]
fn unused_targets_are_listed() {
    let modules = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.gate",
    ];
    for (options, expected) in [
        (json!({"target_modules": ["q_proj"]}), vec![]),
        (
            json!({"target_modules": ["q_proj", "w_proj"]}),
            vec!["w_proj"],
        ),
        (json!({"target_modules": ".*q_proj"}), vec![]),
        (json!({"target_modules": ".*w_proj"}), vec![".*w_proj"]),
        (
            json!({"target_parameters": ["experts.gate_up_proj", "gate.weight", "down_proj"]}),
            vec!["down_proj"],
        ),
        (json!({"target_modules": ["gate"]}), vec!["gate"]),
        (
            json!({"target_modules": ["lm_head", "w_proj"], "exclude_modules": ["lm_head"]}),
            vec!["w_proj"],
        ),
        (json!({"target_parameters": ["q_proj.weight"]}), vec![]),
    ] {
        let config = parsed(options.clone()).unwrap();
        let unused = config.unused_targets(&modules, &modules[..1]);
        assert_eq!(unused, expected, "{options}");
    }
}

proptest! {
    /// Whatever the options are, reading them never panics.
    #[test]
    fn arbitrary_values_never_panic(
        option in "(r|lora_alpha|rank_pattern|target_modules|exclude_modules|layers_pattern|bias|use_dora|init_lora_weights)",
        value in prop_oneof![
            Just(json!(null)),
            any::<bool>().prop_map(Value::from),
            any::<i64>().prop_map(Value::from),
            any::<f64>().prop_map(Value::from),
            "\\PC{0,12}".prop_map(Value::from),
            "\\PC{0,12}".prop_map(|text| json!([text])),
            ("\\PC{0,12}", any::<i64>()).prop_map(|(key, value)| json!({ key: value })),
        ],
    ) {
        if let Ok(config) = parsed(json!({ option: value })) {
            for module in MODULES {
                let (rank, scale) = config.rank_and_scale(module);
                prop_assert!(rank > 0 && !scale.is_nan());
                config.adapts(module, false);
                config.adapts(module, true);
            }
            config.unused_targets(&MODULES, &MODULES);
            config.remarks(&MODULES);
        }
    }
}
