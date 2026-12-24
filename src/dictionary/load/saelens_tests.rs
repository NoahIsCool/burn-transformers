//! Tests of SAELens folders, against the scalar oracle and with contradictory configurations.

use burn::tensor::DType;
use safetensors::Dtype;
use serde_json::{Value, json};

use super::{
    super::{
        DictionaryKind,
        test_support::{
            Folder, Stored, assert_computes, check_published_configs, defaults, device, refusal,
        },
    },
    *,
};
use crate::dictionary::{
    BlockLayout,
    test_support::{Cpu, Reference, sorted, uniform},
};

/// Input channels of the tests.
const WIDTH: usize = 6;
/// Features of the tests.
const FEATURES: usize = 12;

/// Combines two objects; values of `changes` win.
fn with(mut base: Value, changes: Value) -> Value {
    let Value::Object(changes) = changes else {
        panic!("changes are an object")
    };
    base.as_object_mut().unwrap().extend(changes);
    base
}

/// A configuration as version 6 writes it.
fn current(architecture: &str) -> Value {
    json!({
        "architecture": architecture,
        "d_in": WIDTH,
        "d_sae": FEATURES,
        "dtype": "float32",
        "device": "cpu",
        "apply_b_dec_to_input": true,
        "normalize_activations": "none",
        "reshape_activations": "none",
        "metadata": {
            "sae_lens_version": "6.59.1",
            "sae_lens_training_version": "6.59.1",
            "model_name": "gpt2",
            "model_class_name": "HookedTransformer",
            "hook_name": "blocks.1.hook_resid_post",
            "hook_head_index": null,
            "prepend_bos": true,
            "context_size": 128,
            "free_form": [1, 2],
        },
    })
}

/// The transcoder part of a current configuration.
fn transcoder(architecture: &str, output: usize) -> Value {
    let mut config = with(
        current(architecture),
        json!({"d_out": output, "apply_b_dec_to_input": false}),
    );
    let metadata = config["metadata"].as_object_mut().unwrap();
    metadata.insert(
        "hook_name".to_owned(),
        json!("blocks.1.ln2.hook_normalized"),
    );
    metadata.insert("hook_name_out".to_owned(), json!("blocks.1.hook_mlp_out"));
    config
}

/// A configuration as early versions wrote it, without version and architecture.
fn early() -> Value {
    json!({
        "model_name": "gpt2-small",
        "hook_point": "blocks.8.hook_resid_pre",
        "hook_point_layer": 8,
        "hook_point_head_index": null,
        "dataset_path": "Skylion007/openwebtext",
        "d_in": WIDTH,
        "d_sae": FEATURES,
        "dtype": "torch.float32",
        "l1_coefficient": 0.00008,
        "seed": 42,
    })
}

/// Parses a configuration.
fn parsed(config: Value) -> Result<Description> {
    let Value::Object(values) = config else {
        panic!("a configuration is an object")
    };
    parse(Settings::new(Path::new("cfg.json"), values))
}

/// Tensors of a dictionary under the names of SAELens.
fn tensors(reference: &Reference) -> Vec<Stored> {
    let bias = |name| Stored::vector(name, &reference.encoder_bias);
    let mut tensors = vec![
        Stored::matrix("W_enc", &reference.encoder),
        Stored::matrix("W_dec", &reference.decoder),
        Stored::vector("b_dec", &reference.decoder_bias),
    ];
    match reference.activation {
        FeatureActivation::Gated => tensors.extend([
            bias("b_gate"),
            Stored::vector("r_mag", &reference.magnitude_scale),
            Stored::vector("b_mag", &reference.magnitude_bias),
        ]),
        FeatureActivation::JumpRelu { .. } => {
            tensors.extend([
                bias("b_enc"),
                Stored::vector("threshold", &reference.threshold),
            ]);
        }
        FeatureActivation::BatchTopK { .. } => tensors.extend([
            bias("b_enc"),
            Stored::new("topk_threshold", &[], &reference.threshold),
        ]),
        _ => tensors.push(bias("b_enc")),
    }
    tensors.extend(
        reference
            .skip
            .iter()
            .map(|skip| Stored::transposed("W_skip", skip)),
    );
    tensors
}

/// Writes a dictionary and loads it.
fn load(
    config: &Value,
    tensors: &[Stored],
    options: &DictionaryLoadOptions,
) -> Result<PublishedDictionary<Cpu>> {
    let folder = Folder::new("dictionary");
    folder.json(CONFIG, config).tensors(WEIGHTS, tensors);
    super::load(folder.path(), options, &device())
}

/// Seeded parameters of an autoencoder.
fn reference(activation: FeatureActivation, policy: InputPolicy) -> Reference {
    Reference::new(300, [WIDTH, FEATURES, WIDTH], activation, policy)
}

/// The usual policy: only `b_dec` is subtracted.
fn subtracting() -> InputPolicy {
    InputPolicy {
        subtract_decoder_bias: true,
        ..InputPolicy::default()
    }
}

/// Features and output that a [`Reference`] predicts for one token, with its skip term.
fn oracle(reference: &Reference) -> impl Fn(&[f64]) -> (Vec<f64>, Vec<f64>) {
    move |token| {
        let result = reference.token(token);
        let skip = reference.skip_term(token);
        let output = result
            .reconstruction
            .iter()
            .zip(skip)
            .map(|(x, skip)| x + skip);
        (result.features, output.collect())
    }
}

// Complete dictionaries.

/// Version 6 names of all autoencoders, with counts written as integers or floats.
#[test]
fn every_current_architecture_computes_the_documented_equations() {
    let k = 3;
    for (architecture, activation, extra) in [
        ("standard", FeatureActivation::Relu, json!({})),
        ("gated", FeatureActivation::Gated, json!({})),
        ("jumprelu", FeatureActivation::jump_relu(), json!({})),
        ("topk", FeatureActivation::TopK { k }, json!({ "k": k })),
        (
            "topk",
            FeatureActivation::TopK { k },
            json!({"k": 3.0, "rescale_acts_by_decoder_norm": false}),
        ),
        (
            "batchtopk",
            FeatureActivation::BatchTopK { k },
            json!({"k": 3.0, "rescale_acts_by_decoder_norm": false, "topk_threshold_lr": 0.01}),
        ),
        (
            "matryoshka_batchtopk",
            FeatureActivation::BatchTopK { k },
            json!({"k": 3, "rescale_acts_by_decoder_norm": false, "matryoshka_widths": [4, 12]}),
        ),
    ] {
        let reference = reference(activation, subtracting());
        let config = with(current(architecture), extra);
        let loaded = load(&config, &tensors(&reference), &defaults()).unwrap();
        assert_eq!(loaded.dictionary.kind(), DictionaryKind::Autoencoder);
        assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
        assert_eq!(loaded.model.as_deref(), Some("gpt2"));
        assert_eq!(loaded.source().unwrap(), PublishedSite::ResidualPost(1));
        assert_eq!(loaded.target().unwrap(), PublishedSite::ResidualPost(1));
        assert_eq!(&Value::Object(loaded.settings), &config);
    }
}

/// All transcoder names of version 6, with the output hook as the target.
#[test]
fn transcoders_have_another_output_and_perhaps_a_skip_connection() {
    let output = 4;
    for (architecture, activation, skip, extra) in [
        ("transcoder", FeatureActivation::Relu, false, json!({})),
        ("skip_transcoder", FeatureActivation::Relu, true, json!({})),
        (
            "jumprelu_transcoder",
            FeatureActivation::jump_relu(),
            false,
            json!({}),
        ),
        (
            "jumprelu_skip_transcoder",
            FeatureActivation::jump_relu(),
            true,
            json!({}),
        ),
        (
            "topk_transcoder",
            FeatureActivation::TopK { k: 3 },
            false,
            json!({"k": 3}),
        ),
        (
            "topk_skip_transcoder",
            FeatureActivation::TopK { k: 3 },
            true,
            json!({"k": 3}),
        ),
    ] {
        let policy = InputPolicy::default();
        let mut reference = Reference::new(310, [WIDTH, FEATURES, output], activation, policy);
        if skip {
            reference = reference.with_skip(320);
        }
        let config = with(transcoder(architecture, output), extra);
        let loaded = load(&config, &tensors(&reference), &defaults()).unwrap();
        assert_eq!(loaded.dictionary.kind(), DictionaryKind::Transcoder);
        assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
        assert_eq!(
            loaded.source().unwrap(),
            PublishedSite::MlpNormalizedInput(1)
        );
        assert_eq!(loaded.target().unwrap(), PublishedSite::MlpContribution(1));
    }
}

/// Every combination of `normalize_activations` and `apply_b_dec_to_input`, in both layouts.
#[test]
fn per_token_normalization_and_the_input_bias_follow_the_configuration() {
    for (name, normalization) in [
        ("none", InputNormalization::None),
        ("constant_norm_rescale", InputNormalization::ConstantNorm),
        ("layer_norm", InputNormalization::LayerNorm),
    ] {
        for subtract_decoder_bias in [false, true] {
            let policy = InputPolicy {
                normalization,
                subtract_decoder_bias,
                ..InputPolicy::default()
            };
            let reference = reference(FeatureActivation::Relu, policy);
            let changes = json!({
                "normalize_activations": name,
                "apply_b_dec_to_input": subtract_decoder_bias,
            });
            for config in [current("standard"), early()] {
                let config = with(config, changes.clone());
                let loaded = load(&config, &tensors(&reference), &defaults()).unwrap();
                assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
            }
        }
    }
}

/// `expected_average_only_in` depends on training data, so the caller supplies the scale; without
/// one, or with a senseless one, loading fails.
#[test]
fn a_dataset_scale_is_folded_in_and_must_be_given() {
    let scale = 0.6;
    let reference = reference(FeatureActivation::jump_relu(), subtracting());
    let options = DictionaryLoadOptions {
        input_scale: Some(scale),
        ..defaults()
    };
    let config = with(
        current("jumprelu"),
        json!({"normalize_activations": "expected_average_only_in"}),
    );
    let loaded = load(&config, &tensors(&reference), &options).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, |token| {
        let scaled: Vec<f64> = token.iter().map(|x| x * scale).collect();
        let result = reference.token(&scaled);
        let output = result.reconstruction.iter().map(|x| x / scale);
        (result.features, output.collect())
    });
    // The oldest files wrote a Boolean.
    let boolean = with(early(), json!({"normalize_activations": true}));
    for config in [&config, &boolean] {
        let message = refusal(load(config, &tensors(&reference), &defaults()));
        assert!(
            message.contains("√d divided by the mean Euclidean norm"),
            "{message}"
        );
    }
    for wrong in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let options = DictionaryLoadOptions {
            input_scale: Some(wrong),
            ..defaults()
        };
        let message = refusal(load(&config, &tensors(&reference), &options));
        assert!(message.contains("must be finite and positive"), "{message}");
    }
    let message = refusal(load(&current("jumprelu"), &tensors(&reference), &options));
    assert!(
        message.contains("its input must not be scaled"),
        "{message}"
    );
}

/// SAELens multiplies pre-activations by decoder norms, ranks them, and decodes with unit vectors.
#[test]
fn rescaling_by_decoder_norms_changes_the_ranking() {
    let k = 3;
    let input_scale = 0.7;
    let mut reference = reference(FeatureActivation::BatchTopK { k }, subtracting());
    for (index, row) in reference.decoder.iter_mut().enumerate() {
        row.iter_mut().for_each(|x| *x *= 0.2 + index as f64 / 4.0);
    }
    let norms: Vec<f64> = reference
        .decoder
        .iter()
        .map(|row| row.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect();
    let threshold = 1.5;
    reference.threshold = vec![threshold];
    // Features and output for an input that is already scaled.
    let compute = |token: &[f64], keep: &dyn Fn(&[f64]) -> Vec<usize>| {
        let pre_activations = reference.token(token).pre_activations;
        let scaled: Vec<f64> = pre_activations
            .iter()
            .zip(&norms)
            .map(|(h, n)| h * n)
            .collect();
        let mut features = vec![0.0; FEATURES];
        let mut output = reference.decoder_bias.clone();
        for feature in keep(&scaled) {
            features[feature] = scaled[feature].max(0.0);
            for (channel, sum) in output.iter_mut().enumerate() {
                let direction = reference.decoder[feature][channel] / norms[feature];
                *sum += features[feature] * direction;
            }
        }
        (features, output)
    };
    let rescaled = json!({ "k": k, "rescale_acts_by_decoder_norm": true });

    // Inference with TopK.
    let mut files = tensors(&reference);
    files.retain(|tensor| tensor.name != "topk_threshold");
    let loaded = load(
        &with(current("topk"), rescaled.clone()),
        &files,
        &defaults(),
    )
    .unwrap();
    assert_computes(&loaded.dictionary, WIDTH, |token| {
        compute(token, &|scaled| sorted(scaled, 0..FEATURES, k))
    });

    // BatchTopK's threshold applies to the multiplied values.
    let above = |limit: f64| {
        move |scaled: &[f64]| -> Vec<usize> {
            (0..FEATURES)
                .filter(|feature| scaled[*feature] > limit)
                .collect()
        }
    };
    let config = with(current("batchtopk"), rescaled);
    let loaded = load(&config, &tensors(&reference), &defaults()).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, |token| {
        compute(token, &above(threshold))
    });

    // With an input scale s, the decoder vectors and thus their norms are
    // divided by s first, and the threshold with them.
    let config = with(
        config,
        json!({"normalize_activations": "expected_average_only_in"}),
    );
    let options = DictionaryLoadOptions {
        input_scale: Some(input_scale),
        ..defaults()
    };
    let loaded = load(&config, &tensors(&reference), &options).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, |token| {
        let scaled: Vec<f64> = token.iter().map(|x| x * input_scale).collect();
        let (features, output) = compute(&scaled, &above(threshold));
        let divide = |values: Vec<f64>| values.iter().map(|x| x / input_scale).collect();
        (divide(features), divide(output))
    });
}

/// Older files do not say how features were ranked, and training checkpoints lack the threshold.
#[test]
fn batch_topk_needs_its_threshold_and_an_explicit_ranking() {
    let mut reference = reference(FeatureActivation::BatchTopK { k: 3 }, subtracting());
    let config = with(current("batchtopk"), json!({"k": 3}));
    let message = refusal(load(&config, &tensors(&reference), &defaults()));
    assert!(
        message.contains("`rescale_acts_by_decoder_norm` is missing"),
        "{message}"
    );
    let config = with(config, json!({"rescale_acts_by_decoder_norm": false}));
    let mut files = tensors(&reference);
    files.retain(|tensor| tensor.name != "topk_threshold");
    let message = refusal(load(&config, &files, &defaults()));
    assert!(
        message.contains("missing tensors `topk_threshold`"),
        "{message}"
    );
    reference.threshold = vec![f64::NAN];
    let message = refusal(load(&config, &tensors(&reference), &defaults()));
    assert!(
        message.contains("`topk_threshold` must be finite"),
        "{message}"
    );
}

/// `log_threshold` is exponentiated, and both spellings together are refused.
#[test]
fn older_checkpoints_store_the_logarithm_of_the_threshold() {
    let reference = reference(FeatureActivation::jump_relu(), subtracting());
    let mut files = tensors(&reference);
    let logarithms: Vec<f64> = reference.threshold.iter().map(|value| value.ln()).collect();
    files.retain(|tensor| tensor.name != "threshold");
    files.push(Stored::vector("log_threshold", &logarithms));
    let loaded = load(&current("jumprelu"), &files, &defaults()).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
    // Both at once are contradictory.
    files.push(Stored::vector("threshold", &reference.threshold));
    let message = refusal(load(&current("jumprelu"), &files, &defaults()));
    assert!(message.contains("unknown tensors `threshold`"), "{message}");
}

/// Factors apply if the configuration says so, are ignored if they are all one, and are refused if
/// the two contradict.
#[test]
fn a_fine_tuning_factor_scales_features_before_the_decoder() {
    let reference = reference(FeatureActivation::Relu, subtracting());
    let factors: Vec<f64> = uniform(330, FEATURES).iter().map(|x| 1.5 + x).collect();
    let mut files = tensors(&reference);
    files.push(Stored::vector("scaling_factor", &factors));
    let config = with(early(), json!({"finetuning_scaling_factor": true}));
    let loaded = load(&config, &files, &defaults()).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, |token| {
        let features = reference.token(token).features;
        let mut output = reference.decoder_bias.clone();
        for (feature, value) in features.iter().enumerate() {
            for (channel, sum) in output.iter_mut().enumerate() {
                *sum += value * factors[feature] * reference.decoder[feature][channel];
            }
        }
        (features, output)
    });
    // The factors exist, but the configuration does not say that they apply.
    let message = refusal(load(&early(), &files, &defaults()));
    assert!(
        message.contains("it is unclear which of the two is meant"),
        "{message}"
    );
    // Many files contain ones that nobody fitted.
    files.pop();
    files.push(Stored::vector("scaling_factor", &[1.0; FEATURES]));
    let loaded = load(&early(), &files, &defaults()).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
}

/// The configured dtype, F32 by default, is used under `Auto` and overridden by other policies.
#[test]
fn parameters_are_cast_as_the_publisher_does_unless_told_otherwise() {
    let reference = reference(FeatureActivation::Relu, subtracting());
    let half: Vec<_> = tensors(&reference)
        .into_iter()
        .map(|tensor| tensor.with_dtype(Dtype::F16))
        .collect();
    let dtype = |config: &Value, policy: DTypePolicy| {
        let options = DictionaryLoadOptions {
            dtype: policy,
            ..defaults()
        };
        let loaded = load(config, &half, &options).unwrap();
        let module = loaded.dictionary.into_autoencoder().unwrap();
        module.encoder.weight.val().dtype()
    };
    let config = current("standard");
    assert_eq!(dtype(&config, DTypePolicy::Auto), DType::F32);
    let stated = with(config.clone(), json!({"dtype": "torch.float16"}));
    assert_eq!(dtype(&stated, DTypePolicy::Auto), DType::F16);
    assert_eq!(dtype(&config, DTypePolicy::Preserve), DType::F16);
    assert_eq!(
        dtype(&stated, DTypePolicy::Cast(TensorDType::F64)),
        DType::F64
    );
}

// Configurations.

/// Architecture names and activation functions of versions before 6 give one rule.
#[test]
fn early_configurations_state_the_rule_in_several_ways() {
    let topk = json!({"activation_fn_str": "topk", "activation_fn_kwargs": {"k": 32}});
    for (changes, expected) in [
        (json!({}), Rule::Relu),
        (
            json!({"activation_fn": "relu", "activation_fn_kwargs": {}}),
            Rule::Relu,
        ),
        (json!({"architecture": "standard"}), Rule::Relu),
        (json!({"architecture": "gated"}), Rule::Gated),
        (json!({"architecture": "jumprelu"}), Rule::JumpRelu),
        // `gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40` keeps its training `k`.
        (
            json!({"architecture": "jumprelu", "activation_fn_str": "relu", "activation_fn_kwargs": {"k": 40}}),
            Rule::JumpRelu,
        ),
        (topk.clone(), Rule::TopK(32)),
        (
            with(topk.clone(), json!({"architecture": "standard"})),
            Rule::TopK(32),
        ),
        (with(topk, json!({"architecture": "topk"})), Rule::TopK(32)),
    ] {
        let description = parsed(with(early(), changes.clone())).unwrap();
        assert_eq!(description.rule, expected, "{changes}");
        assert!(description.subtract_decoder_bias && !description.ranks_by_norm);
    }
}

/// The rule may also be given twice, by the architecture and as the activation function.
#[test]
fn an_activation_function_may_repeat_the_architecture() {
    for (architecture, rule) in [("gated", Rule::Gated), ("jumprelu", Rule::JumpRelu)] {
        let repeated = json!({"architecture": architecture, "activation_fn_str": architecture});
        assert_eq!(parsed(with(early(), repeated)).unwrap().rule, rule);
        let other = json!({"architecture": "standard", "activation_fn_str": architecture});
        let message = refusal(parsed(with(early(), other)));
        assert!(message.contains("unknown or contradictory"), "{message}");
    }
}

/// Unsupported functions, missing or contradictory settings, and wrong types are errors.
#[test]
fn early_configurations_that_mean_something_else_are_refused() {
    for (changes, expected) in [
        (
            json!({"activation_fn": "tanh-relu"}),
            "tanh(max(h, 0)), which is not supported",
        ),
        (
            json!({"activation_fn": "topk"}),
            "does not contain the `k` of TopK",
        ),
        (
            json!({"activation_fn": "topk", "activation_fn_kwargs": {"k": 4, "postact_fn": "abs"}}),
            "unknown settings `activation_fn_kwargs.postact_fn`",
        ),
        (
            json!({"activation_fn_kwargs": {"k": 4}}),
            "unknown or contradictory",
        ),
        (json!({"architecture": "topk"}), "unknown or contradictory"),
        (
            json!({"architecture": "gated", "activation_fn": "topk", "activation_fn_kwargs": {"k": 4}}),
            "unknown or contradictory",
        ),
        (
            json!({"architecture": "crosscoder"}),
            "unknown or contradictory",
        ),
        (
            json!({"activation_fn": "relu", "activation_fn_str": "topk"}),
            "contradicts its older spelling",
        ),
        (
            json!({"hook_name": "blocks.1.hook_resid_pre"}),
            "contradicts its older spelling",
        ),
        (
            json!({"normalize_activations": "covariance_whitening"}),
            "whose matrix is not in the files",
        ),
        (
            json!({"normalize_activations": "unit"}),
            "`unit` is unknown",
        ),
        (
            json!({"normalize_activations": 3}),
            "must be a name or a Boolean, found `3`",
        ),
        (json!({"d_in": null}), "setting `d_in` is missing"),
        (json!({"new_trick": 1}), "unknown settings `new_trick`"),
        (
            json!({"sae_lens_version": "main"}),
            "`main` is not a version number",
        ),
    ] {
        let message = refusal(parsed(with(early(), changes)));
        assert!(message.contains(expected), "{message}");
    }
}

/// Every setting listed as inert is accepted with any value, in both layouts.
#[test]
fn settings_of_the_training_run_are_accepted_by_name() {
    let run: serde_json::Map<_, _> = OLD_INERT
        .iter()
        .map(|key| ((*key).to_owned(), json!("any")))
        .collect();
    let config = with(Value::Object(run), early());
    assert_eq!(parsed(config).unwrap().rule, Rule::Relu);
    let run: serde_json::Map<_, _> = INERT
        .iter()
        .map(|key| ((*key).to_owned(), json!("any")))
        .collect();
    let config = with(Value::Object(run), current("standard"));
    assert_eq!(parsed(config).unwrap().rule, Rule::Relu);
}

/// The library version at the top level or under `metadata` selects the parser.
#[test]
fn the_version_decides_about_the_layout() {
    // Version 5 stored it at the top level, version 6 under `metadata`.
    let old = with(early(), json!({"sae_lens_version": "5.5.1"}));
    assert_eq!(parsed(old).unwrap().rule, Rule::Relu);
    let new = with(
        current("standard"),
        json!({"metadata": null, "sae_lens_version": "6.0.0"}),
    );
    let description = parsed(new.clone()).unwrap();
    assert!(refusal(description.source.get()).contains("does not name a hook"));
    let message = refusal(parsed(with(new, json!({"architecture": null}))));
    assert!(
        message.contains("setting `architecture` is missing"),
        "{message}"
    );
}

/// Unknown architectures and settings that another architecture has are errors in version 6.
#[test]
fn current_configurations_that_mean_something_else_are_refused() {
    for (config, expected) in [
        (current("temporal"), "is `temporal`; supported are standard"),
        (current("topk"), "setting `k` is missing"),
        (
            with(current("batchtopk"), json!({"k": 3.5})),
            "must be a nonnegative integer",
        ),
        (
            with(current("standard"), json!({"k": 3})),
            "unknown settings `k`",
        ),
        (
            with(current("standard"), json!({"d_out": 3})),
            "unknown settings `d_out`",
        ),
        (
            with(transcoder("transcoder", 4), json!({"d_out": null})),
            "setting `d_out` is missing",
        ),
        (
            with(
                transcoder("transcoder", 4),
                json!({"apply_b_dec_to_input": true}),
            ),
            "must be `false` for a transcoder",
        ),
        (
            with(
                transcoder("transcoder", 4),
                json!({"apply_b_dec_to_input": null}),
            ),
            "must be `false` for a transcoder",
        ),
        (
            with(
                transcoder("transcoder", 4),
                json!({"normalize_activations": "expected_average_only_in"}),
            ),
            "defines no scale of a transcoder's output",
        ),
        (
            with(
                transcoder("transcoder", 4),
                json!({"reshape_activations": "hook_z"}),
            ),
            "applies to autoencoders only",
        ),
        (
            with(
                current("standard"),
                json!({"reshape_activations": "hook_z"}),
            ),
            "but the dictionary belongs to `blocks.1.hook_resid_post`",
        ),
        (
            with(current("standard"), json!({"reshape_activations": "flat"})),
            "`flat` is unknown",
        ),
        (
            with(current("standard"), json!({"dtype": "int8"})),
            "must be a floating-point dtype",
        ),
    ] {
        let message = refusal(parsed(config));
        assert!(message.contains(expected), "{message}");
    }
}

/// One line with everything that a configuration decides.
fn summary(description: &Description) -> String {
    let rescaling = match description.rescaling {
        Rescaling::PerToken(InputNormalization::None) => "no normalization",
        Rescaling::PerToken(InputNormalization::ConstantNorm) => "constant norm",
        Rescaling::PerToken(InputNormalization::LayerNorm) => "LayerNorm",
        Rescaling::Dataset => "scaled by a constant",
    };
    let bias = if description.subtract_decoder_bias {
        "minus b_dec, "
    } else {
        ""
    };
    let source = description.source.0.as_ref();
    format!(
        "{:?}, {} -> {}, {rescaling}, {bias}{:?}, {}",
        description.rule,
        description.width,
        description.features,
        description.dtype,
        source.map_or_else(String::clone, ToString::to_string),
    )
}

/// Every collected `cfg.json` is read or refused as recorded.
#[test]
fn published_configurations_are_read() {
    check_published_configs("saelens", |file| {
        let settings = Settings::new(Path::new(CONFIG), file.json.clone());
        parse(settings).map(|description| summary(&description))
    });
}

/// Models loaded as `AutoModelForCausalLM` name modules, and mean their outputs.
#[test]
fn module_paths_name_outputs() {
    let source = |hook: &str| {
        let mut config = current("standard");
        config["metadata"]["hook_name"] = json!(hook);
        parsed(config).unwrap().source.get()
    };
    for (hook, expected) in [
        ("model.layers.11", PublishedSite::ResidualPost(11)),
        (
            "model.language_model.layers.30",
            PublishedSite::ResidualPost(30),
        ),
        ("transformer.h.2", PublishedSite::ResidualPost(2)),
        ("model.layers.3.mlp", PublishedSite::MlpModule(3)),
        (
            "model.layers.3.self_attn",
            PublishedSite::AttentionModule(3),
        ),
        ("model.embed_tokens", PublishedSite::EmbeddingModule),
        ("blocks.4.hook_resid_pre", PublishedSite::ResidualPre(4)),
        ("hook_embed", PublishedSite::TokenEmbedding),
    ] {
        assert_eq!(source(hook).unwrap(), expected, "{hook}");
    }
    assert!(refusal(source("lm_head")).contains("lm_head"));
    assert!(refusal(source("hook_pos_embed")).contains("TransformerLens hooks"));
}

/// `hook_z` means all heads, or the one that the file names; other reshapes and folded value biases
/// have no equal activation.
#[test]
fn head_outputs_are_read_side_by_side_or_one_by_one() {
    let source = |changes: Value| {
        let hook = json!({"hook_point": "blocks.2.attn.hook_z"});
        parsed(with(with(early(), hook), changes))
            .unwrap()
            .source
            .get()
    };
    let heads = |head| PublishedSite::AttentionHeads { layer: 2, head };
    assert_eq!(source(json!({})).unwrap(), heads(None));
    assert_eq!(
        source(json!({"reshape_activations": "hook_z"})).unwrap(),
        heads(None)
    );
    assert_eq!(
        source(json!({"hook_point_head_index": 7})).unwrap(),
        heads(Some(7))
    );
    let single = json!({"reshape_activations": "none"});
    assert!(refusal(source(single)).contains("reads every attention head separately"));
    let folded = json!({"model_from_pretrained_kwargs": {"fold_value_biases": true}});
    assert!(refusal(source(folded)).contains("removes the value biases"));
}

/// The weights load, and only attaching the dictionary fails.
#[test]
fn an_unknown_hook_is_an_error_only_when_it_is_needed() {
    let reference = reference(FeatureActivation::Relu, subtracting());
    let config = with(early(), json!({"hook_point": "blocks.0.hook_pos_embed"}));
    let loaded = load(&config, &tensors(&reference), &defaults()).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
    let message = refusal(loaded.source());
    assert!(message.contains("hook_pos_embed"), "{message}");
    let layout = BlockLayout::pre_norm(crate::architecture::NormalizationSpec::Layer {
        epsilon: 1e-5,
        bias: true,
    });
    assert!(refusal(loaded.attach(&layout)).contains("hook_pos_embed"));
}

/// TransformerLens may subtract the channel mean from the residual stream, which the caller must
/// confirm or deny.
#[test]
fn a_centered_model_asks_for_a_decision() {
    let policy = InputPolicy {
        center_channels: true,
        ..subtracting()
    };
    let reference = reference(FeatureActivation::Relu, policy);
    let config = with(
        early(),
        json!({"model_from_pretrained_kwargs": {"center_writing_weights": true, "device": "cpu"}}),
    );
    let message = refusal(load(&config, &tensors(&reference), &defaults()));
    assert!(
        message.contains("`true` for a model with LayerNorm"),
        "{message}"
    );
    let options = DictionaryLoadOptions {
        center_channels: Some(true),
        ..defaults()
    };
    let loaded = load(&config, &tensors(&reference), &options).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
    // Older files do not say it, so the option also works without the setting.
    let loaded = load(&early(), &tensors(&reference), &options).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
}

/// Missing and misshapen tensors, and another kind than the caller expects, are errors.
#[test]
fn tensors_must_fit_the_configuration() {
    let reference = reference(FeatureActivation::Relu, subtracting());
    let files = tensors(&reference);
    let wrong = with(current("standard"), json!({"d_sae": FEATURES + 1}));
    assert!(refusal(load(&wrong, &files, &defaults())).contains("encoder"));
    let message = refusal(load(&current("jumprelu"), &files, &defaults()));
    assert!(message.contains("missing tensors `threshold`"), "{message}");
    let message = refusal(load(&current("gated"), &files, &defaults()));
    assert!(
        message.contains("missing tensors `b_gate`, `b_mag`, `r_mag`"),
        "{message}"
    );
    let options = DictionaryLoadOptions {
        kind: Some(DictionaryKind::Transcoder),
        ..defaults()
    };
    let message = refusal(load(&current("standard"), &files, &options));
    assert!(
        message.contains("expected Transcoder, but the files hold Autoencoder"),
        "{message}"
    );
}
