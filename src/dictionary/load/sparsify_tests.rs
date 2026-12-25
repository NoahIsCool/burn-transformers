//! Tests of EleutherAI `sparsify` folders.

use burn::tensor::DType;
use safetensors::Dtype;
use serde_json::{Value, json};

use super::{
    super::test_support::{
        Folder, Stored, assert_computes, check_published_configs, defaults, device, refusal,
    },
    *,
};
use crate::{
    checkpoint::DTypePolicy,
    dictionary::test_support::{Cpu, Reference},
};

/// Channels of the tests.
const WIDTH: usize = 6;
/// Features of the tests.
const FEATURES: usize = 12;

/// Replaces entries of an object.
fn with(mut base: Value, changes: Value) -> Value {
    let Value::Object(changes) = changes else {
        panic!("changes are an object")
    };
    base.as_object_mut().unwrap().extend(changes);
    base
}

/// Configuration in the version from which `transcode` is part of it.
fn current(changes: Value) -> Value {
    let base = json!({
        "activation": "topk",
        "expansion_factor": 2,
        "normalize_decoder": true,
        "num_latents": 0,
        "k": 3,
        "multi_topk": false,
        "skip_connection": false,
        "transcode": false,
        "d_in": WIDTH,
    });
    with(base, changes)
}

/// Configuration of an earlier version.
fn earlier(skip: bool) -> Value {
    json!({
        "expansion_factor": 32,
        "normalize_decoder": true,
        "num_latents": FEATURES,
        "k": 3,
        "multi_topk": false,
        "skip_connection": skip,
        "d_in": WIDTH,
    })
}

/// Seeded parameters.
fn reference(activation: FeatureActivation, subtract: bool, skip: bool) -> Reference {
    let policy = InputPolicy {
        subtract_decoder_bias: subtract,
        ..InputPolicy::default()
    };
    let reference = Reference::new(500, [WIDTH, FEATURES, WIDTH], activation, policy);
    if skip {
        reference.with_skip(510)
    } else {
        reference
    }
}

/// Tensors as `sparsify` stores them: linear layers are transposed.
fn tensors(reference: &Reference) -> Vec<Stored> {
    let mut tensors = vec![
        Stored::vector("encoder.bias", &reference.encoder_bias),
        Stored::transposed("encoder.weight", &reference.encoder),
        Stored::matrix("W_dec", &reference.decoder),
        Stored::vector("b_dec", &reference.decoder_bias),
    ];
    let skip = reference.skip.iter();
    tensors.extend(skip.map(|skip| Stored::transposed("W_skip", skip)));
    tensors
}

/// Writes a dictionary below a training run and loads it.
fn load(
    hook: &str,
    run: Option<&Value>,
    config: &Value,
    tensors: &[Stored],
    options: &DictionaryLoadOptions,
) -> Result<PublishedDictionary<Cpu>> {
    let folder = Folder::new(&format!("run/{hook}"));
    folder.json(CONFIG, config).tensors(WEIGHTS, tensors);
    if let Some(run) = run {
        std::fs::write(folder.root().join("run/config.json"), run.to_string()).unwrap();
    }
    super::load(folder.path(), options, &device())
}

/// Features and output of one token, with the skip term.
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

/// TopK and GroupMax autoencoders compute the reference equations with `x − b_dec`.
#[test]
fn autoencoders_subtract_the_decoder_bias() {
    for (config, activation) in [
        (current(json!({})), FeatureActivation::TopK { k: 3 }),
        (
            current(json!({"multi_topk": true, "k": 3.0})),
            FeatureActivation::TopK { k: 3 },
        ),
        (
            current(json!({"activation": "groupmax", "k": 4})),
            FeatureActivation::GroupMax { groups: 4 },
        ),
    ] {
        let reference = reference(activation, true, false);
        let loaded = load(
            "layers.5.mlp",
            None,
            &config,
            &tensors(&reference),
            &defaults(),
        )
        .unwrap();
        assert_eq!(loaded.dictionary.kind(), DictionaryKind::Autoencoder);
        assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
        assert_eq!(loaded.source().unwrap(), PublishedSite::MlpModule(5));
        assert_eq!(loaded.target().unwrap(), PublishedSite::MlpModule(5));
    }
}

/// The key `transcode` marks the version after which transcoders stopped subtracting `b_dec`.
#[test]
fn transcoders_say_whether_the_bias_is_subtracted_by_their_version() {
    let topk = FeatureActivation::TopK { k: 3 };
    for skip in [false, true] {
        // Files with the key `transcode` do not subtract it.
        let config = current(json!({"transcode": true, "skip_connection": skip}));
        let reference = reference(topk, false, skip);
        let loaded = load(
            "model.layers.0.mlp",
            None,
            &config,
            &tensors(&reference),
            &defaults(),
        )
        .unwrap();
        assert_eq!(loaded.dictionary.kind(), DictionaryKind::Transcoder);
        assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
        assert_eq!(loaded.source().unwrap(), PublishedSite::MlpInput(0));
        assert_eq!(loaded.target().unwrap(), PublishedSite::MlpModule(0));
    }
    // Earlier ones do.
    let reference = reference(topk, true, true);
    let loaded = load(
        "layers.0.mlp",
        None,
        &earlier(true),
        &tensors(&reference),
        &defaults(),
    );
    let loaded = loaded.unwrap();
    assert_eq!(loaded.dictionary.kind(), DictionaryKind::Transcoder);
    assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
}

/// Without the key, the run's configuration decides, then the caller, and otherwise loading fails.
#[test]
fn the_training_run_or_the_caller_says_what_an_earlier_file_is() {
    let reference = reference(FeatureActivation::TopK { k: 3 }, true, false);
    let tensors = tensors(&reference);
    let kind = |run: Option<Value>, options: &DictionaryLoadOptions| {
        load(
            "layers.0.mlp",
            run.as_ref(),
            &earlier(false),
            &tensors,
            options,
        )
        .map(|loaded| (loaded.dictionary.kind(), loaded.model))
    };
    let run = |changes: Value| {
        let base = json!({
            "sae": {"expansion_factor": 32, "k": 32, "skip_connection": false},
            "batch_size": 8,
            "model": "EleutherAI/pythia-160m",
        });
        Some(with(base, changes))
    };
    let model = Some("EleutherAI/pythia-160m".to_owned());
    let autoencoder = (DictionaryKind::Autoencoder, model.clone());
    let transcoder = (DictionaryKind::Transcoder, model);
    // Before transcoders existed, runs did not mention them.
    assert_eq!(kind(run(json!({})), &defaults()).unwrap(), autoencoder);
    assert_eq!(
        kind(run(json!({"transcode": false})), &defaults()).unwrap(),
        autoencoder
    );
    assert_eq!(
        kind(run(json!({"transcode": true})), &defaults()).unwrap(),
        transcoder
    );
    let nested = json!({"sae": {"transcode": true}});
    assert_eq!(kind(run(nested), &defaults()).unwrap(), transcoder);

    // Nothing says it, or only the configuration of some model is nearby.
    for run in [None, Some(json!({"model_type": "gpt_neox"}))] {
        let message = refusal(kind(run, &defaults()));
        assert!(
            message.contains("set `DictionaryLoadOptions::kind`"),
            "{message}"
        );
    }
    for (wanted, found) in [
        (
            DictionaryKind::Autoencoder,
            (DictionaryKind::Autoencoder, None),
        ),
        (
            DictionaryKind::Transcoder,
            (DictionaryKind::Transcoder, None),
        ),
    ] {
        let options = DictionaryLoadOptions {
            kind: Some(wanted),
            ..defaults()
        };
        assert_eq!(kind(None, &options).unwrap(), found);
    }
    let options = DictionaryLoadOptions {
        kind: Some(DictionaryKind::Transcoder),
        ..defaults()
    };
    let message = refusal(kind(run(json!({"transcode": false})), &options));
    assert!(
        message.contains("expected Transcoder, but the files hold Autoencoder"),
        "{message}"
    );
}

/// The run's configuration is found one or two folders up, past a file of another program.
#[test]
fn a_run_is_found_above_modules_and_seeds() {
    let reference = reference(FeatureActivation::TopK { k: 3 }, true, false);
    let run = json!({"sae": {}, "model": "EleutherAI/pythia-160m"});
    for hook in ["layers.0.mlp", "layers.0.mlp/seed1"] {
        let folder = Folder::new(&format!("run/{hook}"));
        folder
            .json(CONFIG, &earlier(false))
            .tensors(WEIGHTS, &tensors(&reference));
        let write = |place: &str, value: &Value| {
            std::fs::write(folder.root().join(place), value.to_string()).unwrap();
        };
        write("run/config.json", &run);
        // A nearer file of another program does not hide it.
        if hook.ends_with("seed1") {
            write("run/layers.0.mlp/config.json", &json!({"model_type": "x"}));
        }
        let loaded = super::load::<Cpu>(folder.path(), &defaults(), &device()).unwrap();
        assert_eq!(loaded.model.as_deref(), Some("EleutherAI/pythia-160m"));
        assert_eq!(loaded.dictionary.kind(), DictionaryKind::Autoencoder);
    }
}

/// Only what the dictionary's own file leaves open can depend on a parent folder, and a file there
/// that is no training run is named if its contents would have helped.
#[test]
fn foreign_files_in_parent_folders_do_not_matter() {
    let reference = reference(FeatureActivation::TopK { k: 3 }, true, false);
    let large = format!("{{\"a\": \"{}\"}}", "x".repeat(2 << 20));
    for (contents, problem) in [
        ("[1, 2]", "expected a JSON object, found a list"),
        (r#"{"a": 1, "a": 2}"#, "duplicate key `a`"),
        ("// a comment\n{}", "expected value"),
        (large.as_str(), "must not exceed"),
        (r#"{"sae": "yes"}"#, "setting `sae` must be an object"),
        (
            r#"{"sae": {"transcode": 3}}"#,
            "setting `sae.transcode` must be a Boolean",
        ),
    ] {
        for place in ["run/config.json", "config.json"] {
            let load = |config: &Value, options: &DictionaryLoadOptions| {
                let folder = Folder::new("run/layers.0.mlp");
                folder
                    .json(CONFIG, config)
                    .tensors(WEIGHTS, &tensors(&reference));
                std::fs::write(folder.root().join(place), contents).unwrap();
                super::load::<Cpu>(folder.path(), options, &device())
            };
            let loaded = load(&current(json!({})), &defaults()).unwrap();
            assert_eq!(loaded.dictionary.kind(), DictionaryKind::Autoencoder);
            assert_eq!(loaded.model, None);

            let open = earlier(false);
            let message = refusal(load(&open, &defaults()));
            for expected in ["set `DictionaryLoadOptions::kind`", place, problem] {
                assert!(message.contains(expected), "{message}");
            }
            let options = DictionaryLoadOptions {
                kind: Some(DictionaryKind::Transcoder),
                ..defaults()
            };
            let loaded = load(&open, &options).unwrap();
            assert_eq!(loaded.dictionary.kind(), DictionaryKind::Transcoder);
        }
    }
}

/// An autoencoder with a skip connection could copy its input and is refused.
#[test]
fn a_skip_connection_is_only_part_of_transcoders() {
    let reference = reference(FeatureActivation::TopK { k: 3 }, true, true);
    let config = current(json!({"skip_connection": true}));
    let message = refusal(load(
        "layers.0.mlp",
        None,
        &config,
        &tensors(&reference),
        &defaults(),
    ));
    assert!(
        message.contains("`skip_connection` is `true` for an autoencoder"),
        "{message}"
    );
}

/// The last folder names the module, and a folder `seedN` below it is skipped.
#[test]
fn the_folder_name_is_the_hook_unless_it_is_a_seed() {
    let reference = reference(FeatureActivation::TopK { k: 3 }, true, false);
    let source = |hook: &str| {
        load(
            hook,
            None,
            &current(json!({})),
            &tensors(&reference),
            &defaults(),
        )
        .unwrap()
        .source()
    };
    assert_eq!(source("layers.7").unwrap(), PublishedSite::ResidualPost(7));
    assert_eq!(
        source("layers.7.attention").unwrap(),
        PublishedSite::AttentionModule(7)
    );
    assert_eq!(
        source("layers.7.mlp/seed12").unwrap(),
        PublishedSite::MlpModule(7)
    );
    assert!(refusal(source("my-dictionary")).contains("my-dictionary"));
    assert!(refusal(source("seed")).contains("`seed`"));
}

/// BF16 files stay BF16 unless the caller casts them.
#[test]
fn stored_dtypes_are_kept_or_cast() {
    let reference = reference(FeatureActivation::TopK { k: 3 }, true, false);
    let half: Vec<_> = tensors(&reference)
        .into_iter()
        .map(|tensor| tensor.with_dtype(Dtype::BF16))
        .collect();
    let dtype = |policy| {
        let options = DictionaryLoadOptions {
            dtype: policy,
            ..defaults()
        };
        let loaded = load("layers.0.mlp", None, &current(json!({})), &half, &options).unwrap();
        loaded
            .dictionary
            .into_autoencoder()
            .unwrap()
            .decoder
            .weight
            .val()
            .dtype()
    };
    assert_eq!(dtype(DTypePolicy::Auto), DType::BF16);
    assert_eq!(
        dtype(DTypePolicy::Cast(crate::checkpoint::TensorDType::F32)),
        DType::F32
    );
}

/// Signed latents, unknown rules, impossible sizes, and settings of forks are errors.
#[test]
fn configurations_that_mean_something_else_are_refused() {
    let reference = reference(FeatureActivation::TopK { k: 3 }, true, false);
    for (changes, expected) in [
        (
            json!({"signed": true}),
            "keep the latents of largest magnitude",
        ),
        (json!({"activation": "relu"}), "`relu` is unknown"),
        (json!({"d_in": null}), "setting `d_in` is missing"),
        (json!({"num_latents": 13}), "encoder"),
        (
            json!({"num_latents": null, "expansion_factor": u64::MAX}),
            "is too large",
        ),
        (json!({"k": 13}), "k"),
        // Keys of a fork that also changes the computation.
        (
            json!({"tp_output": true, "train_post_encoder": true}),
            "unknown settings `tp_output`, `train_post_encoder`",
        ),
    ] {
        let config = current(changes);
        let message = refusal(load(
            "layers.0.mlp",
            None,
            &config,
            &tensors(&reference),
            &defaults(),
        ));
        assert!(message.contains(expected), "{message}");
    }
    let options = DictionaryLoadOptions {
        input_scale: Some(2.0),
        ..defaults()
    };
    let message = refusal(load(
        "layers.0.mlp",
        None,
        &current(json!({})),
        &tensors(&reference),
        &options,
    ));
    assert!(message.contains("expected_average_only_in"), "{message}");
}

/// Every collected configuration of dictionaries and runs is read or refused as recorded.
#[test]
fn published_configurations_are_read() {
    let path = Path::new(CONFIG);
    check_published_configs("sparsify", |file| {
        let description = parse(Settings::new(path, file.json.clone()))?;
        let skip = if description.skip { ", skip" } else { "" };
        let transcode = description.transcode;
        let transcode = transcode.map_or(String::new(), |value| format!(", transcode {value}"));
        Ok(format!(
            "{:?}, {} -> {}{skip}{transcode}",
            description.activation, description.width, description.features
        ))
    });
    check_published_configs("sparsify-run", |file| {
        let run = parse_run(Settings::new(path, file.json.clone()))?.unwrap();
        let (model, transcode) = (run.model.unwrap(), run.transcode.unwrap());
        Ok(format!("{model}, transcode {transcode}"))
    });
}
