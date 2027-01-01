//! Whole models and adapter folders: round trips, coverage reports, and refusals.

use std::fs;

use burn::backend::Flex;
use serde_json::json;

use super::*;
use crate::adapter::test_support::{Family, families, family, full_set, prompt};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Saves an attached adapter, loads it, and attaches it to a copy of the base model.
///
/// `layout` names the modules in the file.
fn reattached(
    adapted: &dyn Family,
    base: &dyn Family,
    layout: &AdapterLayout,
) -> (Box<dyn Family>, PeftReport) {
    let folder = tempfile::tempdir().unwrap();
    let set = adapted.targets().adapter_set_named("a", layout).unwrap();
    save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
    let adapter = PeftAdapter::load(folder.path(), "a", &Default::default()).unwrap();
    let mut other = base.copy();
    let report = adapter.attach_to(other.targets_mut()).unwrap();
    (other, report)
}

/// An adapter of every family survives a round trip through files bit by bit.
#[test]
fn adapters_of_every_family_survive_files() {
    for base in families() {
        let name = base.name();
        let layout = base.targets().adapter_layout().unwrap();
        let mut adapted = base.copy();
        adapted
            .targets_mut()
            .attach(&full_set::<B>("a", &layout, 2, 0.5, 0.0))
            .unwrap();
        let (other, report) = reattached(&*adapted, &*base, &layout);
        assert!(report.coverage.is_complete(), "{name}: {report}");
        assert_eq!(report.attached.modules, layout.modules().count(), "{name}");
        assert_eq!(other.parameters(), adapted.parameters(), "{name}");
        let tokens = prompt(2, 5);
        assert_eq!(
            other.logits(tokens.clone()).unwrap().into_data(),
            adapted.logits(tokens).unwrap().into_data(),
            "{name}"
        );
    }
}

/// Experts can be written under the names of Transformers 5, which stacks them.
///
/// The factors of an expert's gate and up matrices are joined, because one stacked
/// parameter holds both. That changes the ranks but not the function.
#[test]
fn stacked_expert_names_can_be_chosen() {
    for (name, experts, first) in [
        ("Qwen3-MoE", "model.layers.1.mlp.experts", "gate_up_proj"),
        ("DeepSeek-V2", "model.layers.1.mlp.experts", "gate_up_proj"),
        ("Nemotron-H", "model.layers.3.mixer.experts", "up_proj"),
    ] {
        let base = family(name);
        let layout = base.targets().adapter_layout().unwrap();
        let mut adapted = base.copy();
        adapted
            .targets_mut()
            .attach(&full_set::<B>("a", &layout, 2, 0.5, 0.0))
            .unwrap();
        let layout = layout.naming(&format!("{experts}.{first}")).unwrap();
        let set = adapted.targets().adapter_set_named("a", &layout).unwrap();
        assert!(set.module(&format!("{experts}.down_proj")).is_some());
        assert!(set.module(&format!("{experts}.0.down_proj")).is_none());

        let (other, report) = reattached(&*adapted, &*base, &layout);
        assert!(report.coverage.is_complete(), "{name}: {report}");
        let tokens = prompt(2, 5);
        let expected = adapted.logits(tokens.clone()).unwrap();
        let deviation = (other.logits(tokens).unwrap() - expected)
            .abs()
            .max()
            .into_scalar();
        assert!(deviation <= 1e-6, "{name}: {deviation}");
        assert!(layout.naming("model.layers.9.mlp.gate").is_err());
    }
}

/// Routers are written as parameters where Transformers has no linear layer for them.
///
/// PEFT refuses such a module under `target_modules` ("Target module GptOssTopKRouter()
/// is not supported").
#[test]
fn routers_are_written_as_their_python_class_needs() {
    for (name, router, parameter) in [
        ("gpt-oss", "model.layers.1.mlp.router", true),
        ("Qwen3-MoE", "model.layers.1.mlp.gate", true),
        ("Nemotron-H", "backbone.layers.3.mixer.gate", true),
        ("DeepSeek-V2", "model.layers.1.mlp.gate", false),
    ] {
        let mut adapted = family(name);
        let layout = adapted.targets().adapter_layout().unwrap();
        let config = crate::adapter::LoraConfig::new(2, 4.0).with_modules([router]);
        let set = config.init::<B>("a", adapted.targets()).unwrap();
        assert_eq!(set.module(router).unwrap().parameter, parameter, "{name}");
        adapted.targets_mut().attach(&set).unwrap();

        let set = adapted.targets().adapter_set_named("a", &layout).unwrap();
        let folder = tempfile::tempdir().unwrap();
        save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
        let config = fs::read_to_string(folder.path().join(CONFIG_FILE)).unwrap();
        let config: serde_json::Value = serde_json::from_str(&config).unwrap();
        if parameter {
            assert_eq!(config["target_modules"], json!([]), "{name}");
            assert_eq!(
                config["target_parameters"],
                json!([format!("{router}.weight")]),
                "{name}"
            );
        } else {
            assert_eq!(config["target_modules"], json!([router]), "{name}");
            assert!(config.get("target_parameters").is_none(), "{name}");
        }
        let adapter = PeftAdapter::<B>::load(folder.path(), "a", &Default::default()).unwrap();
        assert!(adapter.coverage(&layout).is_complete(), "{name}");
        let update = adapter.set().module(router).unwrap();
        assert_eq!((update.parameter, update.scale), (parameter, 2.0), "{name}");
    }
}

/// The report lists targets without tensors and selected modules without factors.
#[test]
fn incomplete_files_are_reported() {
    let mut family = family("Llama");
    let layout = family.targets().adapter_layout().unwrap();
    let mut set = AdapterSet::<B>::new("a").unwrap();
    let module = "model.layers.0.self_attn.q_proj";
    let full = full_set::<B>("a", &layout, 2, 0.5, 0.0);
    let update = full.module(module).unwrap().clone();
    set.insert(module, update.factors, update.scale).unwrap();
    let folder = tempfile::tempdir().unwrap();
    save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();

    // The file promises more than it has.
    let config = json!({
        "peft_type": "LORA",
        "base_model_name_or_path": "tiny",
        "r": 2,
        "lora_alpha": 1,
        "target_modules": ["q_proj", "query"],
        "a_new_size": 3,
    });
    fs::write(folder.path().join(CONFIG_FILE), config.to_string()).unwrap();
    let adapter = PeftAdapter::<B>::load(folder.path(), "a", &Default::default()).unwrap();
    assert_eq!(adapter.base_model(), Some("tiny"));
    let report = adapter.attach_to(family.targets_mut()).unwrap();
    assert_eq!(report.attached.modules, 1);
    assert_eq!(report.coverage.unused_targets, ["query"]);
    assert_eq!(
        report.coverage.missing_modules,
        ["model.layers.1.self_attn.q_proj"]
    );
    assert!(report.coverage.unselected_modules.is_empty());
    assert_eq!(report.coverage.remarks.len(), 1);
    let text = report.to_string();
    for part in [
        "targets query",
        "selects 1 modules",
        "the first one is model.layers.1.self_attn.q_proj",
        "a_new_size",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
    assert_eq!(adapter.into_set().len(), 1);
    assert!(
        PeftCoverage::default()
            .to_string()
            .contains("exactly the modules that its configuration selects")
    );
}

/// Tensors of modules that the configuration does not select are attached and reported.
///
/// PEFT ignores such tensors, so both libraries compute different things with the file.
#[test]
fn modules_beyond_the_configuration_are_reported() {
    let base = family("Llama");
    let layout = base.targets().adapter_layout().unwrap();
    let full = full_set::<B>("a", &layout, 2, 0.5, 0.0);
    let mut set = AdapterSet::<B>::new("a").unwrap();
    for (module, update) in full.modules() {
        if module.ends_with("q_proj") || module.ends_with("v_proj") {
            set.insert_module(module, update.clone()).unwrap();
        }
    }
    let folder = tempfile::tempdir().unwrap();
    save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
    let mut expected = base.copy();
    expected.targets_mut().attach(&set).unwrap();

    let names = |ending: &str| [0, 1].map(|layer| format!("model.layers.{layer}.{ending}"));
    let (queries, values) = (names("self_attn.q_proj"), names("self_attn.v_proj"));
    let all: Vec<String> = set.modules().map(|(module, _)| module.to_owned()).collect();
    for (options, unselected) in [
        (json!({"target_modules": ["q_proj"]}), values.to_vec()),
        (json!({"target_modules": r".*\.v_proj"}), queries.to_vec()),
        (
            json!({"target_modules": ["q_proj", "v_proj"], "exclude_modules": ["q_proj"]}),
            queries.to_vec(),
        ),
        (
            json!({"target_modules": ["q_proj", "v_proj"], "layers_to_transform": [1]}),
            vec![queries[0].clone(), values[0].clone()],
        ),
        (json!({"target_modules": []}), all),
    ] {
        let mut config = options.clone();
        for (option, value) in [
            ("peft_type", json!("LORA")),
            ("r", json!(2)),
            ("lora_alpha", json!(1)),
        ] {
            config[option] = value;
        }
        fs::write(folder.path().join(CONFIG_FILE), config.to_string()).unwrap();
        let adapter = PeftAdapter::<B>::load(folder.path(), "a", &Default::default()).unwrap();
        let mut model = base.copy();
        let report = adapter.attach_to(model.targets_mut()).unwrap();
        assert_eq!(report.attached.modules, 4, "{options}");
        assert_eq!(model.parameters(), expected.parameters(), "{options}");
        assert!(!report.coverage.is_complete(), "{options}");
        let only = PeftCoverage {
            unselected_modules: unselected.clone(),
            ..PeftCoverage::default()
        };
        assert_eq!(report.coverage, only, "{options}");
        let text = report.to_string();
        let count = format!("tensors for {} modules", unselected.len());
        assert!(
            text.contains(&count) && text.contains(&unselected[0]),
            "{options}: {text}"
        );
    }
}

/// The kind of names that the file uses decides which modules are missing.
#[test]
fn coverage_uses_the_names_of_the_file() {
    let family = family("Gemma 3");
    let layout = family.targets().adapter_layout().unwrap();
    let mut set = AdapterSet::<B>::new("a").unwrap();
    let full = full_set::<B>("a", &layout, 2, 0.5, 0.0);
    let update = full.module("model.layers.0.mlp.up_proj").unwrap().clone();
    let module = "model.language_model.layers.0.mlp.up_proj";
    set.insert(module, update.factors, update.scale).unwrap();
    let folder = tempfile::tempdir().unwrap();
    save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
    let config = json!({"peft_type": "LORA", "r": 2, "target_modules": ["up_proj"]});
    fs::write(folder.path().join(CONFIG_FILE), config.to_string()).unwrap();
    let adapter = PeftAdapter::<B>::load(folder.path(), "a", &Default::default()).unwrap();
    assert_eq!(
        adapter.coverage(&layout).missing_modules,
        ["model.language_model.layers.1.mlp.up_proj"]
    );
}

/// Stacked experts are parameters, so `target_modules` does not promise them.
#[test]
fn stacked_experts_are_no_target_modules() {
    let family = family("Qwen3-MoE");
    let module = "model.layers.1.mlp.experts.gate_up_proj";
    let layout = family.targets().adapter_layout().unwrap();
    let layout = layout.naming(module).unwrap();
    let mut set = AdapterSet::<B>::new("a").unwrap();
    let full = full_set::<B>("a", &layout, 2, 0.5, 0.0);
    let update = full.module(module).unwrap().clone();
    set.insert_module(module, update).unwrap();
    let folder = tempfile::tempdir().unwrap();
    save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
    let config = json!({
        "peft_type": "LORA",
        "r": 2,
        "target_modules": ["down_proj"],
        "target_parameters": ["experts.gate_up_proj"],
    });
    fs::write(folder.path().join(CONFIG_FILE), config.to_string()).unwrap();
    let adapter = PeftAdapter::<B>::load(folder.path(), "a", &Default::default()).unwrap();
    let coverage = adapter.coverage(&layout);
    assert_eq!(coverage.unused_targets, ["down_proj"]);
    assert_eq!(coverage.missing_modules, ["model.layers.0.mlp.down_proj"]);
}

/// An adapter of a tied head or of an unknown module leaves the model unchanged.
#[test]
fn modules_without_a_projection_are_refused_by_name() {
    let mut family = family("Qwen3 with tied head");
    let before = family.parameters();
    for (module, reason) in [
        ("lm_head", "shares its matrix with the token embedding"),
        ("model.embed_tokens", "embeddings"),
        ("model.layers.7.self_attn.q_proj", "no such module"),
    ] {
        let mut set = AdapterSet::<B>::new("a").unwrap();
        let factors = crate::adapter::AdapterFactors::Matrix {
            down: burn::tensor::Tensor::zeros([12, 2], &Default::default()),
            up: burn::tensor::Tensor::zeros([2, 32], &Default::default()),
        };
        set.insert(module, factors, 1.0).unwrap();
        let folder = tempfile::tempdir().unwrap();
        save_peft(&set, folder.path(), &PeftOrigin::default()).unwrap();
        let adapter = PeftAdapter::<B>::load(folder.path(), "a", &Default::default()).unwrap();
        let error = adapter.attach_to(family.targets_mut()).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains(module) && message.contains(reason),
            "{message}"
        );
        assert_eq!(family.parameters(), before);
    }
}
