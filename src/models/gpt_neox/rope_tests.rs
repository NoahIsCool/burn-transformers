//! GPT-NeoX rotary settings: where a file states them, how they combine, and what they compute.
//!
//! The JSON cases cover every place a Transformers 4.x or 5.x file can state the
//! rotated fraction, the base, and the scaling. The golden cases start from
//! files that Transformers 5.2.0 saved and compare logits with its own model
//! (`fixtures/rope_reference.py`).

use burn::{
    backend::Flex,
    module::Param,
    nn::LayerNorm,
    tensor::{Int, Tensor, TensorData},
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{GptNeoXConfig, GptNeoXForCausalLm};
use crate::{
    CausalLmInput, Error, ForwardOptions, LogitsSelection,
    architecture::StagedModel,
    attention::GroupedQueryAttentionConfig,
    models::config::{ConfigLoadError, ModelConfig, Validate},
    position::{LinearRopeScaling, RopeConfig, RopeScaling},
    projection::Projection,
};

/// CPU backend whose equal computations agree bit for bit.
type B = Flex<f32, i32>;

/// Pythia-160M's topology and rotary settings as Transformers 5.2.0 saves them again.
///
/// Made by loading the published `config.json` (`rotary_pct` 0.25,
/// `rotary_emb_base` 10000) with `GPTNeoXConfig.from_pretrained` and calling
/// `save_pretrained`. Neither legacy key survives. Keys that do not describe
/// the graph (dropout, token IDs, and so on) are left out.
const PYTHIA_SAVED_BY_5_2_0: &str = r#"{
    "hidden_act": "gelu", "hidden_size": 768, "initializer_range": 0.02,
    "intermediate_size": 3072, "layer_norm_eps": 1e-05,
    "max_position_embeddings": 2048, "model_type": "gpt_neox",
    "num_attention_heads": 12, "num_hidden_layers": 12,
    "rope_parameters": {
        "partial_rotary_factor": 0.25, "rope_theta": 10000, "rope_type": "default"
    },
    "tie_word_embeddings": false, "transformers_version": "5.2.0",
    "use_parallel_residual": true, "vocab_size": 50304
}"#;

// Configuration sources.

/// Writes a file with the golden topology (two heads of width 8) and the given rotary keys.
fn document(rotary: &str) -> String {
    let separator = if rotary.is_empty() { "" } else { ", " };
    format!(
        r#"{{"model_type": "gpt_neox", "vocab_size": 13, "hidden_size": 16,
             "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 12,
             "max_position_embeddings": 64{separator}{rotary}}}"#
    )
}

/// Parses and validates the golden topology with the given rotary keys.
fn parse(rotary: &str) -> Result<GptNeoXConfig, ConfigLoadError> {
    GptNeoXConfig::from_json_str(&document(rotary))
}

/// Returns the field and reason of the validation error that `rotary` causes.
fn rejection(rotary: &str) -> (&'static str, String) {
    match parse(rotary) {
        Err(ConfigLoadError::Validation(error)) => (error.field, error.reason),
        other => panic!("expected a validation error for {rotary}, found {other:?}"),
    }
}

/// Unscaled RoPE of a width-8 head, built without the family's configuration code.
fn unscaled(fraction: f64, theta: f64) -> RopeConfig {
    RopeConfig::from_partial_factor(8, fraction, theta, RopeScaling::None).unwrap()
}

/// Linearly scaled RoPE of a width-8 head, built without the family's configuration code.
fn linear(fraction: f64, theta: f64, factor: f64) -> RopeConfig {
    let scaling = LinearRopeScaling::new(factor).unwrap().into();
    RopeConfig::from_partial_factor(8, fraction, theta, scaling).unwrap()
}

/// A nested mapping without legacy keys sets the fraction, the base, and the scaling.
///
/// Regression: this document parsed and ran with a quarter of each head
/// rotated, base 10,000, and no scaling.
#[test]
fn a_nested_mapping_alone_sets_every_rotary_setting() {
    let config = parse(
        r#""rope_parameters": {"rope_type": "linear", "factor": 4.0, "rope_theta": 500000.0,
                               "partial_rotary_factor": 1.0}"#,
    )
    .unwrap();
    assert_eq!(config.rope_config().unwrap(), linear(1.0, 500_000.0, 4.0));
}

/// Published files with only legacy keys keep their meaning: Pythia and RedPajama-INCITE.
#[test]
fn legacy_keys_alone_keep_their_meaning() {
    for (name, topology, fraction, head, rotated) in [
        (
            "Pythia-160M",
            r#""hidden_size": 768, "num_attention_heads": 12"#,
            "0.25",
            64,
            16,
        ),
        (
            "RedPajama-INCITE-Base-3B",
            r#""hidden_size": 2560, "num_attention_heads": 32"#,
            "1.0",
            80,
            80,
        ),
    ] {
        let config = GptNeoXConfig::from_json_str(&format!(
            r#"{{"model_type": "gpt_neox", {topology},
                 "rotary_pct": {fraction}, "rotary_emb_base": 10000}}"#
        ))
        .unwrap();
        assert_eq!(
            config.rope_config().unwrap(),
            RopeConfig::new(head, rotated, 10_000.0, RopeScaling::None).unwrap(),
            "{name}"
        );
    }
}

/// The Transformers 4.x mapping name and algorithm key work beside the legacy keys.
#[test]
fn rope_scaling_applies_to_the_legacy_fraction_and_base() {
    let config = parse(
        r#""rotary_pct": 0.5, "rotary_emb_base": 20000,
           "rope_scaling": {"type": "linear", "factor": 2.0}"#,
    )
    .unwrap();
    assert_eq!(config.rope_config().unwrap(), linear(0.5, 20_000.0, 2.0));
}

/// A file may hold the mapping under both names unless they state different settings.
///
/// Transformers evaluates `rope_scaling or rope_parameters`: a `null` or empty
/// mapping gives way to the other one. When both state something it drops
/// `rope_parameters` without a warning, which is an error here unless the two
/// are equal. Regression: every file with both names failed as a duplicate field.
#[test]
fn both_mapping_names_are_accepted_unless_they_differ() {
    let scaled = |factor| Some(LinearRopeScaling::new(factor).unwrap().into());
    // A JSON value (absent when `None`) and the scaling it states, if any.
    let mappings: [(Option<&str>, Option<RopeScaling>); 7] = [
        (None, None),
        (Some("null"), None),
        (Some("{}"), None),
        (Some(r#"{"rope_type": "default"}"#), Some(RopeScaling::None)),
        (
            Some(r#"{"rope_type": "linear", "factor": 2.0}"#),
            scaled(2.0),
        ),
        (Some(r#"{"type": "linear", "factor": 2}"#), scaled(2.0)),
        (
            Some(r#"{"rope_type": "linear", "factor": 4.0}"#),
            scaled(4.0),
        ),
    ];
    let mut differing = 0;
    for (current, current_scaling) in mappings {
        for (legacy, legacy_scaling) in mappings {
            let current = current.map(|json| format!(r#""rope_parameters": {json}"#));
            let legacy = legacy.map(|json| format!(r#""rope_scaling": {json}"#));
            for keys in [[&current, &legacy], [&legacy, &current]] {
                let mut rotary = r#""rotary_pct": 0.5, "rotary_emb_base": 20000"#.to_owned();
                for key in keys.into_iter().flatten() {
                    rotary = format!("{rotary}, {key}");
                }
                let parsed = parse(&rotary);
                match (current_scaling, legacy_scaling) {
                    (Some(current), Some(legacy)) if current != legacy => {
                        let Err(ConfigLoadError::Json(error)) = parsed else {
                            panic!("expected a parse error for {rotary}, found {parsed:?}");
                        };
                        let error = error.to_string();
                        assert!(error.contains("rope_parameters"), "{rotary}: {error}");
                        assert!(error.contains("rope_scaling"), "{rotary}: {error}");
                        differing += 1;
                    }
                    (current, legacy) => {
                        let config = parsed.unwrap_or_else(|error| panic!("{rotary}: {error}"));
                        let scaling = current.or(legacy).unwrap_or(RopeScaling::None);
                        assert_eq!(
                            config.rope_config().unwrap(),
                            RopeConfig::from_partial_factor(8, 0.5, 20_000.0, scaling).unwrap(),
                            "{rotary}"
                        );
                        // Plain deserialization, as in the mechanistic examples, reads the same.
                        let plain: GptNeoXConfig =
                            serde_json::from_str(&document(&rotary)).unwrap();
                        assert_eq!(plain, config, "{rotary}");
                        let saved = serde_json::to_string(&config).unwrap();
                        assert_eq!(GptNeoXConfig::from_json_str(&saved).unwrap(), config);
                    }
                }
            }
        }
    }
    // Four mappings state something: default, linear 2 in two spellings, and linear 4.
    assert_eq!(differing, 2 * (4 * 4 - (1 + 2 * 2 + 1)));
}

/// A value that is not an object is refused under either name, even beside a mapping.
#[test]
fn a_rotary_mapping_must_be_an_object() {
    for (name, other) in [
        ("rope_parameters", "rope_scaling"),
        ("rope_scaling", "rope_parameters"),
    ] {
        for value in ["[]", r#""linear""#, "2.0", "false"] {
            for beside in ["null", r#"{"rope_type": "linear", "factor": 2.0}"#] {
                let rotary = format!(r#""{name}": {value}, "{other}": {beside}"#);
                assert!(
                    matches!(parse(&rotary), Err(ConfigLoadError::Json(_))),
                    "{rotary}"
                );
            }
        }
    }
}

/// A 5.x file that Transformers 4.57 saved again loads while its values agree.
///
/// 4.57.1 does not know `rope_parameters` and keeps it unread. Beside it, it
/// writes `"rope_scaling": null`, its own default fraction and base, and their
/// copies. Those defaults are Pythia's. For a model with another fraction or
/// base they contradict the nested values, and the file is refused.
#[test]
fn a_5_x_file_saved_again_by_4_57_loads_while_its_values_agree() {
    let saved_again = |fraction: &str| {
        format!(
            r#""partial_rotary_factor": 0.25,
               "rope_parameters": {{"partial_rotary_factor": {fraction}, "rope_theta": 10000,
                                    "rope_type": "default"}},
               "rope_scaling": null, "rope_theta": 10000,
               "rotary_emb_base": 10000, "rotary_pct": 0.25"#
        )
    };
    let pythia = parse(&saved_again("0.25")).unwrap();
    assert_eq!(pythia.rope_config().unwrap(), unscaled(0.25, 10_000.0));
    let (field, reason) = rejection(&saved_again("1.0"));
    assert_eq!(field, "rope_parameters");
    assert!(
        reason.contains("value 1 disagrees with top-level value 0.25"),
        "{reason}"
    );
}

/// Absent, `null`, and empty settings all select the family defaults, 0.25 and 10,000.
#[test]
fn unstated_settings_select_the_family_defaults() {
    for (rotary, mapping) in [
        ("", false),
        (r#""rope_scaling": null"#, false),
        (r#""rope_parameters": null"#, false),
        (r#""rotary_pct": null, "rotary_emb_base": null"#, false),
        (r#""rope_parameters": {}"#, true),
    ] {
        let config = parse(rotary).unwrap();
        assert_eq!(config.rope_parameters.is_some(), mapping, "{rotary}");
        assert_eq!(
            config.rope_config().unwrap(),
            unscaled(0.25, 10_000.0),
            "{rotary}"
        );
    }
    assert_eq!(
        GptNeoXConfig::default().rope_config().unwrap(),
        RopeConfig::new(64, 16, 10_000.0, RopeScaling::None).unwrap(),
        "the default is still Pythia-160M"
    );
}

/// A Pythia file saved again by Transformers 5.2.0 describes the same model as the original.
#[test]
fn pythia_saved_again_by_transformers_5_is_the_same_model() {
    let saved = GptNeoXConfig::from_json_str(PYTHIA_SAVED_BY_5_2_0).unwrap();
    assert!(saved.rope_parameters.is_some());
    assert_eq!(
        saved.rope_config().unwrap(),
        RopeConfig::new(64, 16, 10_000.0, RopeScaling::None).unwrap()
    );
    let topology = GptNeoXConfig {
        rope_parameters: None,
        ..saved
    };
    assert_eq!(topology, GptNeoXConfig::default());
}

/// Every combination of nested and legacy values resolves in order or is a disagreement.
///
/// The expected value restates the `setdefault` chain of Transformers 5.5.0 to
/// 5.8.0: nested, then legacy, then the family default. Two different stated
/// values are an error here, where Transformers would drop the legacy one. Each
/// accepted document also survives serialization unchanged.
#[test]
fn every_combination_of_sources_resolves_in_order_or_disagrees() {
    let resolve = |nested: Option<f64>, legacy: Option<f64>, default: f64| match (nested, legacy) {
        (Some(nested), Some(legacy)) if nested != legacy => None,
        _ => Some(nested.or(legacy).unwrap_or(default)),
    };
    let fractions = [None, Some(0.5), Some(1.0)];
    let bases = [None, Some(20_000.0), Some(500_000.0)];
    let mut accepted = 0;
    for nested_fraction in fractions {
        for legacy_fraction in fractions {
            for nested_base in bases {
                for legacy_base in bases {
                    let mapping = json!({
                        "rope_type": "linear", "factor": 2.0,
                        "partial_rotary_factor": nested_fraction, "rope_theta": nested_base,
                    });
                    let rotary = format!(
                        r#""rotary_pct": {}, "rotary_emb_base": {}, "rope_parameters": {mapping}"#,
                        json!(legacy_fraction),
                        json!(legacy_base),
                    );
                    let expected = resolve(nested_fraction, legacy_fraction, 0.25).zip(resolve(
                        nested_base,
                        legacy_base,
                        10_000.0,
                    ));
                    let Some((fraction, base)) = expected else {
                        let (field, reason) = rejection(&rotary);
                        assert_eq!(field, "rope_parameters", "{rotary}");
                        assert!(reason.contains("disagrees"), "{rotary}: {reason}");
                        continue;
                    };
                    let config = parse(&rotary).unwrap();
                    assert_eq!(
                        config.rope_config().unwrap(),
                        linear(fraction, base, 2.0),
                        "{rotary}"
                    );
                    let saved = serde_json::to_string(&config).unwrap();
                    assert_eq!(GptNeoXConfig::from_json_str(&saved).unwrap(), config);
                    accepted += 1;
                }
            }
        }
    }
    // Of the nine pairs of sources for each value, two disagree.
    assert_eq!(accepted, 7 * 7);
}

/// LongRoPE takes its pretraining context from either place Transformers reads it.
///
/// Regression: the top-level key was ignored. Transformers 5.2.0 changes this
/// model's frequency table after 32 positions for either spelling, and after
/// `max_position_embeddings` when neither is stated.
#[test]
fn the_pretraining_context_may_be_stated_at_the_top_level() {
    let config = |nested: &str, top_level: &str| {
        parse(&format!(
            r#""rope_parameters": {{"rope_type": "longrope", "partial_rotary_factor": 0.5,
                 "factor": 2.0, "short_factor": [1.0, 1.5], "long_factor": [2.0, 5.0]
                 {nested}}}{top_level}"#
        ))
    };
    let resolve = |nested, top_level| config(nested, top_level).unwrap().rope_config().unwrap();
    let (at_32, at_64) = (
        r#", "original_max_position_embeddings": 32"#,
        r#", "original_max_position_embeddings": 64"#,
    );
    assert_eq!(resolve("", at_32), resolve(at_32, ""));
    assert_eq!(resolve(at_32, at_32), resolve(at_32, ""));
    assert_eq!(resolve("", ""), resolve(at_64, ""));
    assert_ne!(resolve("", at_32), resolve("", ""));
    match config(at_64, at_32) {
        Err(ConfigLoadError::Validation(error)) => {
            assert_eq!(error.field, "rope_parameters");
            assert!(error.reason.contains("disagrees"), "{}", error.reason);
        }
        other => panic!("expected a disagreement, found {other:?}"),
    }
    // Unscaled RoPE has no pretraining context to compare with, so the key is not read.
    let unread = parse(r#""original_max_position_embeddings": 32"#).unwrap();
    assert_eq!(unread.rope_config().unwrap(), unscaled(0.25, 10_000.0));
}

/// A rotary error names the JSON key that supplied the value at fault.
#[test]
fn rotary_errors_name_the_key_that_supplied_the_value() {
    for (rotary, field, fragment) in [
        // A legacy value, alone and beside a mapping that does not state it.
        (r#""rotary_pct": 0.3"#, "rotary_pct", "0.3"),
        (r#""rotary_pct": 1.5"#, "rotary_pct", "1.5"),
        (
            r#""rotary_pct": 0.3, "rope_scaling": {"type": "linear", "factor": 2.0}"#,
            "rotary_pct",
            "0.3",
        ),
        (r#""rotary_emb_base": 0.5"#, "rotary_emb_base", "0.5"),
        (
            r#""rotary_emb_base": 0.5, "rope_scaling": {"type": "linear", "factor": 2.0}"#,
            "rotary_emb_base",
            "0.5",
        ),
        // A pretraining context beside a mapping that does not state it: zero, and one
        // longer than `max_position_embeddings`, which implies a LongRoPE factor below one.
        (
            r#""original_max_position_embeddings": 0,
               "rope_scaling": {"type": "yarn", "factor": 2.0}"#,
            "original_max_position_embeddings",
            "nonzero",
        ),
        (
            r#""original_max_position_embeddings": 128,
               "rope_parameters": {"rope_type": "longrope", "short_factor": [1.0],
                                   "long_factor": [2.0]}"#,
            "original_max_position_embeddings",
            "exceeds max_position_embeddings (64)",
        ),
        // The nested mapping: invalid values, a missing field, and an unread one.
        (
            r#""rope_parameters": {"partial_rotary_factor": 0.3}"#,
            "rope_parameters",
            "0.3",
        ),
        (
            r#""rope_parameters": {"rope_theta": 0.5}"#,
            "rope_parameters",
            "0.5",
        ),
        (
            r#""rope_parameters": {"rope_type": "linear"}"#,
            "rope_parameters",
            "factor",
        ),
        (
            r#""rope_parameters": {"rope_type": "default", "factor": 2.0}"#,
            "rope_parameters",
            "factor",
        ),
        (
            r#""rope_parameters": {"rope_type": "yarn", "factor": 2.0,
                                   "original_max_position_embeddings": 0}"#,
            "rope_parameters",
            "nonzero",
        ),
        // Two stated values that differ, here with the family default as the legacy one.
        (
            r#""rotary_pct": 0.25, "rope_parameters": {"partial_rotary_factor": 1.0}"#,
            "rope_parameters",
            "value 1 disagrees with top-level value 0.25",
        ),
        (
            r#""rotary_emb_base": 10000, "rope_parameters": {"rope_theta": 500000.0}"#,
            "rope_parameters",
            "value 500000 disagrees with top-level value 10000",
        ),
    ] {
        let (actual, reason) = rejection(rotary);
        assert_eq!(actual, field, "{rotary}: {reason}");
        assert!(reason.contains(fragment), "{rotary}: {reason}");
    }
}

/// A fully rotated head of odd width is reported at the key that states the fraction.
///
/// The shared translator reports this case at `head_dim`, a key that GPT-NeoX
/// files do not have.
#[test]
fn an_odd_fully_rotated_head_is_reported_at_the_fraction() {
    for (rotary, field) in [
        (r#""rotary_pct": 1.0"#, "rotary_pct"),
        (
            r#""rope_parameters": {"partial_rotary_factor": 1.0}"#,
            "rope_parameters",
        ),
    ] {
        let config = GptNeoXConfig {
            hidden_size: 6,
            ..parse(rotary).unwrap()
        };
        assert_eq!(Validate::validate(&config).unwrap_err().field, field);
    }
}

/// The top-level copies that Transformers 4.45 to 4.57 write are accepted only while they match.
///
/// The documents are one `p = 1` model as 4.57 saves it, as 5.2.0 saves that
/// file, and as 5.2.0 saves its own file. The last save replaced the nested
/// fraction with 0.25, and only the copy still records the true one.
#[test]
fn top_level_copies_must_match_the_settings_in_use() {
    for rotary in [
        r#""rotary_pct": 1.0, "rotary_emb_base": 20000, "rope_scaling": null,
           "rope_theta": 20000, "partial_rotary_factor": 1.0"#,
        r#""rope_parameters": {"partial_rotary_factor": 1.0, "rope_theta": 20000,
                               "rope_type": "default"},
           "rope_theta": 20000, "partial_rotary_factor": 1.0"#,
    ] {
        let config = parse(rotary).unwrap();
        assert_eq!(config.rope_config().unwrap(), unscaled(1.0, 20_000.0));
        let saved = serde_json::to_string(&config).unwrap();
        assert_eq!(GptNeoXConfig::from_json_str(&saved).unwrap(), config);
    }
    parse(r#""rope_theta": 10000, "partial_rotary_factor": 0.25"#)
        .expect("copies of the family defaults");

    let (field, reason) = rejection(
        r#""rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 20000,
                               "rope_type": "default"},
           "rope_theta": 20000, "partial_rotary_factor": 1.0"#,
    );
    assert_eq!(field, "partial_rotary_factor");
    assert!(reason.starts_with("is 1, but"), "{reason}");
    assert!(reason.contains("gives 0.25"), "{reason}");

    // Neither copy sets anything by itself, so a value other than the default is an error.
    assert_eq!(
        rejection(r#""partial_rotary_factor": 0.5"#).0,
        "partial_rotary_factor"
    );
    let (field, reason) = rejection(r#""rope_theta": 500000"#);
    assert_eq!(field, "rope_theta");
    assert!(reason.contains("rotary_emb_base"), "{reason}");
}

/// Serialization writes the stated settings and nothing else.
///
/// Transformers 5.2.0 fails on `"rotary_pct": null`, `"rotary_emb_base": null`,
/// and a nested `"rope_theta": null`, because it fills only missing keys and
/// keeps a present `None`. Unstated settings must therefore stay absent.
#[test]
fn serialization_omits_unstated_settings() {
    /// Every key through which a file can state a rotary setting.
    const KEYS: [&str; 7] = [
        "rope_parameters",
        "rope_scaling",
        "rotary_pct",
        "rotary_emb_base",
        "rope_theta",
        "partial_rotary_factor",
        "original_max_position_embeddings",
    ];
    let written = |rotary: &str| {
        let mut document = serde_json::to_value(parse(rotary).unwrap()).unwrap();
        let object = document.as_object_mut().unwrap();
        object.retain(|key, _| KEYS.contains(&key.as_str()));
        document
    };
    assert_eq!(written(""), json!({}));
    assert_eq!(
        written(r#""rotary_pct": 0.5, "rope_scaling": {"type": "linear", "factor": 2.0}"#),
        json!({"rotary_pct": 0.5, "rope_parameters": {"rope_type": "linear", "factor": 2.0}})
    );
    let long_rope = json!({
        "rope_type": "longrope", "rope_theta": 5000.0, "partial_rotary_factor": 0.5,
        "short_factor": [1.0, 1.5], "long_factor": [2.0, 5.0], "factor": 2.0,
        "original_max_position_embeddings": 32
    });
    assert_eq!(
        written(&format!(r#""rope_parameters": {long_rope}"#)),
        json!({"rope_parameters": long_rope})
    );
}

// Executed rotary settings.

/// Fixed parameters, numbered in the order `fixtures/rope_reference.py` installs them.
///
/// Tensor `n` holds `0.3 sin(0.17 i + 0.013 i² + n)` at row-major index `i`.
/// Random initialization would not do: the backend's seed is shared by the
/// whole process, and tests running at the same time advance it.
struct Fixed {
    /// Number of tensors produced so far.
    count: usize,
}

impl Fixed {
    /// Produces the next tensor.
    fn tensor<const D: usize>(&mut self, shape: [usize; D]) -> Tensor<B, D> {
        let phase = self.count as f64;
        self.count += 1;
        let values = (0..shape.iter().product::<usize>())
            .map(|index| {
                let index = index as f64;
                (0.3 * (0.17 * index + 0.013 * index * index + phase).sin()) as f32
            })
            .collect::<Vec<_>>();
        Tensor::from_data(TensorData::new(values, shape), &Default::default())
    }

    /// Fills a width-16 LayerNorm: one plus a fixed tensor as its scale, then its shift.
    fn norm(&mut self, norm: &mut LayerNorm<B>) {
        norm.gamma = Param::from_tensor(self.tensor([16]) + 1.0);
        norm.beta = Some(Param::from_tensor(self.tensor([16])));
    }

    /// Fills a linear layer: its `[output, input]` checkpoint weight, then its bias.
    fn linear(&mut self, linear: &mut Projection<B>, input: usize, output: usize) {
        linear.weight = Param::from_tensor(self.tensor([output, input]).transpose());
        linear.bias = Some(Param::from_tensor(self.tensor([output])));
    }
}

/// Builds the golden topology under `config`'s rotary settings with the fixed parameters.
fn model(config: GptNeoXConfig) -> GptNeoXForCausalLm<B> {
    let mut model = GptNeoXForCausalLm::init(config, &Default::default()).unwrap();
    let mut fixed = Fixed { count: 0 };
    model.embed_in.weight = Param::from_tensor(fixed.tensor([13, 16]));
    for layer in &mut model.layers {
        fixed.norm(&mut layer.input_layernorm);
        fixed.norm(&mut layer.post_attention_layernorm);
        fixed.linear(&mut layer.attention.q_proj, 16, 16);
        fixed.linear(&mut layer.attention.k_proj, 16, 16);
        fixed.linear(&mut layer.attention.v_proj, 16, 16);
        fixed.linear(&mut layer.attention.o_proj, 16, 16);
        fixed.linear(&mut layer.mlp.up_proj, 16, 12);
        fixed.linear(&mut layer.mlp.down_proj, 12, 16);
    }
    fixed.norm(&mut model.final_layer_norm);
    model.embed_out.weight = Param::from_tensor(fixed.tensor([13, 16]).transpose());
    model
}

/// Three fixed tokens at the given physical positions.
fn input(positions: [i64; 3]) -> CausalLmInput<B> {
    let device = Default::default();
    CausalLmInput {
        token_ids: Tensor::<B, 2, Int>::from_ints([[1, 4, 2]], &device),
        token_mask: None,
        position_ids: Some(Tensor::<B, 2, Int>::from_ints([positions], &device)),
    }
}

/// Logits of every token from the complete causal pass, in row-major order.
fn logits(model: &GptNeoXForCausalLm<B>, positions: [i64; 3]) -> Vec<f32> {
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..Default::default()
    };
    let output = model.forward(input(positions), &options).unwrap();
    output.logits.into_data().to_vec().unwrap()
}

/// Logits of every token from the staged pass, one block per call.
fn staged_logits(model: &GptNeoXForCausalLm<B>, positions: [i64; 3]) -> Vec<f32> {
    let mut state = StagedModel::embed(model, input(positions)).unwrap();
    for layer in 0..model.layers.len() {
        state = StagedModel::run_layers(model, state, layer..layer + 1).unwrap();
    }
    let state = StagedModel::normalize(model, state).unwrap();
    let logits = model.readout(state.hidden).unwrap();
    logits.into_data().to_vec().unwrap()
}

/// Largest absolute difference between two equally long vectors.
fn deviation(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f32::max)
}

/// One set of rotary settings recorded from Transformers.
#[derive(Deserialize)]
struct Case {
    /// Short label for assertion messages.
    name: String,
    /// The complete `config.json` that `save_pretrained` wrote.
    config: Value,
    /// The recorded forward passes.
    passes: Vec<Pass>,
}

/// One recorded forward pass.
#[derive(Deserialize)]
struct Pass {
    /// Physical position of each token.
    position_ids: [i64; 3],
    /// Row-major `[token, vocabulary]` logits.
    logits: Vec<f32>,
}

/// Reads the cases recorded by `fixtures/rope_reference.py`.
fn recorded_cases() -> Vec<Case> {
    let mut oracle: Value =
        serde_json::from_str(include_str!("fixtures/rope_oracle.json")).unwrap();
    serde_json::from_value(oracle["cases"].take()).unwrap()
}

/// Scaled files saved by Transformers 5.2.0 produce its logits, plain and staged.
///
/// The linear case uses base 500,000 and three quarters of each head. The
/// LongRoPE case evaluates contexts of 32 and 33 around its original context of
/// 32, so its two passes need different frequency tables. The bound is the one
/// `RELEASE_GATES.md` sets for tiny F32 goldens: the largest error measured on
/// Flex is 4.8e-7, and ignoring any one setting moves a logit by 3.4e-3 or more.
#[test]
fn scaled_files_match_the_logits_of_transformers() {
    let mut passes = 0;
    for case in recorded_cases() {
        let model = model(GptNeoXConfig::from_json_str(&case.config.to_string()).unwrap());
        for pass in case.passes {
            let label = format!("{} at {:?}", case.name, pass.position_ids);
            let plain = logits(&model, pass.position_ids);
            let error = deviation(&plain, &pass.logits);
            assert!(error <= 1e-5, "{label}: {error}");
            assert_eq!(staged_logits(&model, pass.position_ids), plain, "{label}");
            passes += 1;
        }
    }
    assert_eq!(passes, 3);
}

/// LongRoPE uses the short table up to the original context and the long table beyond it.
///
/// The forward pass used to report `max_position_embeddings` (64 here) as its
/// context, which would always select the long table. Each side must equal, bit
/// for bit, a model whose two tables are both the expected one, in the plain and
/// in the staged pass.
#[test]
fn long_rope_chooses_its_table_by_the_evaluated_context() {
    let build = |short: &str, long: &str| {
        let config = parse(&format!(
            r#""rope_parameters": {{"rope_type": "longrope", "rope_theta": 5000.0,
                 "partial_rotary_factor": 0.5, "factor": 2.0,
                 "original_max_position_embeddings": 32,
                 "short_factor": {short}, "long_factor": {long}}}"#
        ));
        model(config.unwrap())
    };
    let (short, long) = ("[1.0, 1.5]", "[2.0, 5.0]");
    let both = build(short, long);
    let only_short = build(short, short);
    let only_long = build(long, long);
    for (positions, expected, other) in [
        ([0, 13, 31], &only_short, &only_long),
        ([0, 13, 32], &only_long, &only_short),
    ] {
        let actual = logits(&both, positions);
        assert_eq!(actual, logits(expected, positions), "{positions:?}");
        assert!(deviation(&actual, &logits(other, positions)) > 1e-3);
        assert_eq!(staged_logits(&both, positions), actual, "{positions:?}");
    }
}

/// Dynamic NTK scaling changes nothing within the positions this family accepts.
///
/// It raises the base only for contexts longer than `max_position_embeddings`
/// (64 here), so the last accepted position still gives the unscaled logits
/// bit for bit, and the next position is refused.
#[test]
fn dynamic_ntk_has_no_effect_within_the_position_limit() {
    let build = |scaling: &str| {
        let rotary = format!(r#""rotary_pct": 1.0, "rope_scaling": {scaling}"#);
        model(parse(&rotary).unwrap())
    };
    let dynamic = build(r#"{"type": "dynamic", "factor": 2.0}"#);
    let last = [0, 13, 63];
    assert_eq!(logits(&dynamic, last), logits(&build("null"), last));
    let beyond = dynamic.forward(input([0, 13, 64]), &ForwardOptions::default());
    assert!(matches!(beyond, Err(Error::Shape { .. })));
}

/// A file with only the nested mapping runs exactly like one with only the legacy keys.
///
/// Linear scaling by 4 divides every angle by 4, so positions four times larger
/// give the unscaled logits bit for bit (4 is a power of two).
#[test]
fn nested_settings_run_like_the_same_legacy_settings() {
    let run = |rotary: &str, positions| logits(&model(parse(rotary).unwrap()), positions);
    let expected = run(r#""rotary_pct": 1.0, "rotary_emb_base": 500000"#, [0, 1, 3]);
    assert_eq!(
        run(
            r#""rope_parameters": {"rope_type": "default", "rope_theta": 500000.0,
                                   "partial_rotary_factor": 1.0}"#,
            [0, 1, 3],
        ),
        expected
    );
    assert_eq!(
        run(
            r#""rope_parameters": {"rope_type": "linear", "factor": 4.0,
                                   "rope_theta": 500000.0, "partial_rotary_factor": 1.0}"#,
            [0, 4, 12],
        ),
        expected
    );
}

/// Heads whose width does not fit the LongRoPE factor lists fail at the edited layer.
///
/// The lists hold one factor per rotated pair of the configured width, two
/// here. One head of width 16 rotates four pairs at the same fraction.
#[test]
fn an_edited_head_width_must_fit_the_long_rope_factors() {
    let config = parse(
        r#""rope_parameters": {"rope_type": "longrope", "partial_rotary_factor": 0.5,
                               "original_max_position_embeddings": 32, "factor": 2.0,
                               "short_factor": [1.0, 1.5], "long_factor": [2.0, 5.0]}"#,
    );
    let mut model = model(config.unwrap());
    model.layers[1].attention = GroupedQueryAttentionConfig::new(16, 1, 1, 16)
        .init(&Default::default())
        .unwrap();
    match model
        .forward(input([0, 1, 2]), &ForwardOptions::default())
        .unwrap_err()
    {
        Error::Configuration { field, reason } => {
            assert_eq!(field, "gpt_neox.layers.1.rotary");
            assert!(reason.contains("factor"), "{reason}");
        }
        other => panic!("expected a configuration error, found {other}"),
    }
}
