//! Tests of Llama Scope folders against the publisher's training equations.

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
    PublishedSite,
    test_support::{Cpu, Reference, values},
};

/// Channels of the tests.
const WIDTH: usize = 6;
/// Features of the tests.
const FEATURES: usize = 12;
/// Tensor file of the published dictionaries.
const FILE: &str = "checkpoints/final.safetensors";
/// Average activation norms of input and output during training.
const NORMS: [f64; 2] = [4.0, 1.25];
/// Threshold in units of contribution length.
const THRESHOLD: f64 = 0.9;

/// Replaces entries of an object.
fn with(mut base: Value, changes: Value) -> Value {
    let Value::Object(changes) = changes else {
        panic!("changes are an object")
    };
    base.as_object_mut().unwrap().extend(changes);
    base
}

/// All settings of a published `hyperparams.json`.
fn config(source: &str, target: &str) -> Value {
    json!({
        "device": "cuda",
        "seed": 42,
        "dtype": "torch.float32",
        "hook_point_in": source,
        "hook_point_out": target,
        "use_decoder_bias": true,
        "apply_decoder_bias_to_pre_encoder": false,
        "expansion_factor": 2,
        "d_model": WIDTH,
        "d_sae": FEATURES,
        "bias_init_method": "all_zero",
        "act_fn": "jumprelu",
        "jump_relu_threshold": THRESHOLD,
        "norm_activation": "dataset-wise",
        "dataset_average_activation_norm": {"in": NORMS[0], "out": NORMS[1]},
        "decoder_exactly_fixed_norm": false,
        "sparsity_include_decoder_norm": true,
        "use_glu_encoder": false,
        "init_decoder_norm": null,
        "init_encoder_norm": null,
        "init_encoder_with_decoder_transpose": true,
        "lp": 1,
        "l1_coefficient": 0.00008,
        "l1_coefficient_warmup_steps": 14648,
        "top_k": 50,
        "k_warmup_steps": 14648,
        "use_batch_norm_mse": true,
        "use_ghost_grads": false,
        "tp_size": 1,
        "ddp_size": 1,
    })
}

/// The configuration of an autoencoder of the residual stream.
fn residual() -> Value {
    config("blocks.15.hook_resid_post", "blocks.15.hook_resid_post")
}

/// Seeded parameters in training units.
fn reference() -> Reference {
    let policy = InputPolicy::default();
    let activation = FeatureActivation::Relu;
    Reference::new(700, [WIDTH, FEATURES, WIDTH], activation, policy)
}

/// Tensors as published: both matrices are those of linear layers.
fn tensors(reference: &Reference) -> Vec<Stored> {
    vec![
        Stored::transposed("encoder.weight", &reference.encoder),
        Stored::vector("encoder.bias", &reference.encoder_bias),
        Stored::transposed("decoder.weight", &reference.decoder),
        Stored::vector("decoder.bias", &reference.decoder_bias),
    ]
}

/// Writes and loads one dictionary.
fn load(config: &Value, tensors: &[Stored]) -> Result<PublishedDictionary<Cpu>> {
    let folder = Folder::new("Llama3_1-8B-Base-L15R-8x");
    folder.json(CONFIG, config).tensors(FILE, tensors);
    folder.json(
        "lm_config.json",
        &json!({"model_name": "meta-llama/Llama-3.1-8B", "d_model": 4096}),
    );
    super::load(folder.path(), &defaults(), &device())
}

/// The training computation: scaled input, ReLU, threshold on the length of
/// each contribution in units of the target, and the inverse output scale.
fn trained(reference: &Reference, token: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let [scale_in, scale_out] = NORMS.map(|norm| (WIDTH as f64).sqrt() / norm);
    let scaled: Vec<f64> = token.iter().map(|x| x * scale_in).collect();
    let mut output = reference.decoder_bias.clone();
    let mut features = Vec::new();
    for (value, row) in reference
        .token(&scaled)
        .features
        .iter()
        .zip(&reference.decoder)
    {
        let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt() / scale_out;
        let contribution = value * norm;
        let kept = if contribution > THRESHOLD {
            contribution
        } else {
            0.0
        };
        features.push(kept);
        for (sum, x) in output.iter_mut().zip(row) {
            *sum += kept / norm * x;
        }
    }
    (features, output.iter().map(|x| x / scale_out).collect())
}

/// Features and outputs equal the reference's inference form, for autoencoders and transcoders.
#[test]
fn dictionaries_are_converted_from_training_units() {
    let reference = reference();
    for (config, kind) in [
        (residual(), DictionaryKind::Autoencoder),
        (
            config("blocks.15.ln2.hook_normalized", "blocks.15.hook_mlp_out"),
            DictionaryKind::Transcoder,
        ),
    ] {
        let loaded = load(&config, &tensors(&reference)).unwrap();
        assert_eq!(loaded.dictionary.kind(), kind);
        assert_computes(&loaded.dictionary, WIDTH, |token| {
            trained(&reference, token)
        });
        assert_eq!(loaded.model.as_deref(), Some("meta-llama/Llama-3.1-8B"));
        assert_eq!(&Value::Object(loaded.settings), &config);
    }
}

/// Input and output hooks give the pair of activations.
#[test]
fn activations_are_named_by_the_configuration() {
    let tensors = tensors(&reference());
    let loaded = load(&residual(), &tensors).unwrap();
    assert_eq!(loaded.source().unwrap(), PublishedSite::ResidualPost(15));
    assert_eq!(loaded.target().unwrap(), PublishedSite::ResidualPost(15));
    let config = config("blocks.15.ln2.hook_normalized", "blocks.15.hook_mlp_out");
    let loaded = load(&config, &tensors).unwrap();
    assert_eq!(
        loaded.source().unwrap(),
        PublishedSite::MlpNormalizedInput(15)
    );
    assert_eq!(loaded.target().unwrap(), PublishedSite::MlpContribution(15));
}

/// Stored vectors are normalized, an empty one stays empty, and all features share one threshold.
#[test]
fn decoder_vectors_have_unit_length() {
    let mut reference = reference();
    reference.decoder[5] = vec![0.0; WIDTH];
    let loaded = load(&residual(), &tensors(&reference)).unwrap();
    let module = loaded.dictionary.into_autoencoder().unwrap();
    for (feature, norm) in values(module.decoder_norms()).into_iter().enumerate() {
        let expected = if feature == 5 { 0.0 } else { 1.0 };
        assert!((norm - expected).abs() < 1e-6, "feature {feature}: {norm}");
    }
    let threshold = values(module.encoder.threshold.unwrap().val());
    assert_eq!(threshold, [f64::from(THRESHOLD as f32); FEATURES]);
}

/// BF16 files are computed in F32 if `dtype` says so, as in the reference.
#[test]
fn the_configured_dtype_is_used_unless_another_is_chosen() {
    let half: Vec<_> = tensors(&reference())
        .into_iter()
        .map(|tensor| tensor.with_dtype(Dtype::BF16))
        .collect();
    let dtype = |config: &Value| {
        let module = load(config, &half)
            .unwrap()
            .dictionary
            .into_autoencoder()
            .unwrap();
        module.encoder.weight.val().dtype()
    };
    assert_eq!(dtype(&residual()), DType::F32);
    assert_eq!(
        dtype(&with(residual(), json!({"dtype": null}))),
        DType::BF16
    );
}

/// The reference converts TopK dictionaries after training; the file keeps the old name.
#[test]
fn a_trained_top_k_counts_as_jump_relu_once_it_has_a_threshold() {
    let reference = reference();
    let config = with(residual(), json!({"act_fn": "topk"}));
    let loaded = load(&config, &tensors(&reference)).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, |token| {
        trained(&reference, token)
    });
}

/// Every setting that would change the equations, or that no file confirms, is an error.
#[test]
fn settings_that_no_published_dictionary_uses_are_refused() {
    let tensors = tensors(&reference());
    for (changes, expected) in [
        (
            json!({"use_decoder_bias": false}),
            "a decoder bias is expected",
        ),
        (
            json!({"apply_decoder_bias_to_pre_encoder": true}),
            "is not verified",
        ),
        (json!({"use_glu_encoder": true}), "gated linear encoders"),
        (
            json!({"sparsity_include_decoder_norm": false}),
            "the threshold would have other units",
        ),
        (
            json!({"act_fn": "relu"}),
            "`relu` with threshold 0.9 is not supported",
        ),
        (
            json!({"jump_relu_threshold": -0.1}),
            "`jumprelu` with threshold -0.1 is not supported",
        ),
        (
            json!({"act_fn": "topk", "jump_relu_threshold": 0}),
            "`topk` with threshold 0 is not supported",
        ),
        (
            json!({"jump_relu_threshold": null}),
            "setting `jump_relu_threshold` is missing",
        ),
        (
            json!({"norm_activation": "token-wise"}),
            "only `dataset-wise` is supported",
        ),
        (
            json!({"dataset_average_activation_norm": {"in": 1.0}}),
            "`dataset_average_activation_norm.out` is missing",
        ),
        (
            json!({"dataset_average_activation_norm": {"in": 0.0, "out": 1.0}}),
            "must be finite and positive",
        ),
        (
            json!({"dataset_average_activation_norm": {"in": 1, "out": 1, "mid": 1}}),
            "unknown settings `dataset_average_activation_norm.mid`",
        ),
        (json!({"d_sae": 13}), "encoder"),
        (json!({"finetuned": true}), "unknown settings `finetuned`"),
    ] {
        let message = refusal(load(&with(residual(), changes), &tensors));
        assert!(message.contains(expected), "{message}");
    }
}

/// Pruned weights take precedence over the final ones, and a folder without either is refused.
#[test]
fn weights_are_looked_up_in_the_order_of_the_reference() {
    let folder = Folder::new("dictionary");
    folder.json(CONFIG, &residual());
    let load = || super::load::<Cpu>(folder.path(), &defaults(), &device());
    let message = refusal(load());
    assert!(message.contains("none of the tensor files"), "{message}");
    let mut other = reference();
    other.encoder_bias = vec![0.5; FEATURES];
    folder.tensors(WEIGHTS[2], &tensors(&reference()));
    let bias = |loaded: PublishedDictionary<Cpu>| {
        values(
            loaded
                .dictionary
                .into_autoencoder()
                .unwrap()
                .encoder
                .bias
                .val(),
        )
    };
    let last = bias(load().unwrap());
    assert!(load().unwrap().model.is_none());
    folder.tensors(WEIGHTS[1], &tensors(&other));
    assert_ne!(bias(load().unwrap()), last);
}

/// Every collected `hyperparams.json` is read or refused as recorded.
#[test]
fn published_configurations_are_read() {
    check_published_configs("llama-scope", |file| {
        let description = parse(Settings::new(
            Path::new("hyperparams.json"),
            file.json.clone(),
        ))?;
        // The files store the average norms `64 / scale` with few binary digits.
        let average = |scale: f64| ((64.0 / scale) * 1e9).round() / 1e9;
        let mut place = description.source;
        if description.target != place {
            place = format!("{place} to {}", description.target);
        }
        Ok(format!(
            "{} -> {}, threshold {}, scales 64/{} and 64/{}, {:?}, {place}",
            description.width,
            description.features,
            description.threshold,
            average(description.input_scale),
            average(description.output_scale),
            description.dtype.unwrap(),
        ))
    });
}
