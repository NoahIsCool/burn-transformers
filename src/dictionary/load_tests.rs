//! Tests of format recognition, attachment, and the loaded types.

use burn::tensor::{DType, Tensor};
use serde_json::json;

use super::{
    test_support::{Folder, Stored, defaults, device, refusal},
    *,
};
use crate::{
    ForwardOptions, GenerationConfig, LoadedModel, ModelSourceMetadata,
    checkpoint::LoadReport,
    dictionary::{
        ActivationSite, FeatureActivation, InputPolicy, SparseFeatures,
        test_support::{
            Cpu, MODEL_WIDTH, Reference, assert_close, padded_input, padding_mask, tiny_model,
            tiny_spec, values,
        },
    },
    intervention::{Hooks, Layer},
};

/// Features of the test dictionaries.
const FEATURES: usize = 12;

/// Seeded parameters for the residual stream of the tiny model.
fn reference(activation: FeatureActivation) -> Reference {
    let policy = InputPolicy {
        subtract_decoder_bias: true,
        ..InputPolicy::default()
    };
    Reference::new(
        800,
        [MODEL_WIDTH, FEATURES, MODEL_WIDTH],
        activation,
        policy,
    )
}

/// A SAELens folder with a ReLU autoencoder for `hook`.
fn saelens_folder(name: &str, hook: &str) -> Folder {
    let reference = reference(FeatureActivation::Relu);
    let folder = Folder::new(name);
    let config = json!({
        "d_in": MODEL_WIDTH,
        "d_sae": FEATURES,
        "hook_name": hook,
        "model_name": "tiny",
        "sae_lens_training_version": "5.5.1",
    });
    folder.json("cfg.json", &config).tensors(
        "sae_weights.safetensors",
        &[
            Stored::matrix("W_enc", &reference.encoder),
            Stored::vector("b_enc", &reference.encoder_bias),
            Stored::matrix("W_dec", &reference.decoder),
            Stored::vector("b_dec", &reference.decoder_bias),
        ],
    );
    folder
}

/// Gemma Scope arrays or, with lowercase names, tensors of its successor.
fn jump_relu_tensors(lowercase: bool) -> Vec<Stored> {
    let reference = reference(FeatureActivation::jump_relu());
    let name = |name: &str| {
        if lowercase {
            name.to_lowercase()
        } else {
            name.to_owned()
        }
    };
    vec![
        Stored::matrix(&name("W_enc"), &reference.encoder),
        Stored::vector(&name("b_enc"), &reference.encoder_bias),
        Stored::vector("threshold", &reference.threshold),
        Stored::matrix(&name("W_dec"), &reference.decoder),
        Stored::vector(&name("b_dec"), &reference.decoder_bias),
    ]
}

/// Loads a path whose format must be recognized.
fn recognized(path: impl AsRef<Path>) -> PublishedDictionary<Cpu> {
    dictionary(path, &defaults(), &device()).unwrap()
}

/// The message for a path that is not loaded.
fn refused(path: impl AsRef<Path>) -> String {
    refusal(dictionary::<Cpu>(path, &defaults(), &device()))
}

/// [`dictionary`] finds the loader of each format from the files and folders alone.
#[test]
fn formats_are_recognized_by_their_files() {
    let folder = saelens_folder("blocks.0.hook_resid_post", "blocks.0.hook_resid_post");
    assert_eq!(
        recognized(folder.path()).source().unwrap(),
        PublishedSite::ResidualPost(0)
    );

    let folder = Folder::new("gemma-scope-2b-pt-res/layer_1/width_16k/average_l0_82");
    folder.arrays("params.npz", &jump_relu_tensors(false));
    for path in [
        folder.path().to_path_buf(),
        folder.path().join("params.npz"),
    ] {
        assert_eq!(
            recognized(path).source().unwrap(),
            PublishedSite::ResidualPost(1)
        );
    }

    let folder = Folder::new("resid_post/layer_1_width_16k_l0_small");
    folder
        .tensors("params.safetensors", &jump_relu_tensors(true))
        .json(
            "config.json",
            &json!({
                "architecture": "jump_relu",
                "type": "sae",
                "width": FEATURES,
                "hf_hook_point_in": "model.layers.1.output",
            }),
        );
    assert_eq!(
        recognized(folder.path()).source().unwrap(),
        PublishedSite::ResidualPost(1)
    );

    let reference = reference(FeatureActivation::Relu);
    let linear = |encoder: &str, decoder: Stored, bias: Stored| {
        [
            Stored::transposed(encoder, &reference.encoder),
            Stored::vector("encoder.bias", &reference.encoder_bias),
            decoder,
            bias,
        ]
    };
    let folder = Folder::new("layers.1.mlp");
    folder
        .json(
            "cfg.json",
            &json!({"d_in": MODEL_WIDTH, "num_latents": FEATURES, "k": 2, "transcode": false}),
        )
        .tensors(
            "sae.safetensors",
            &linear(
                "encoder.weight",
                Stored::matrix("W_dec", &reference.decoder),
                Stored::vector("b_dec", &reference.decoder_bias),
            ),
        );
    assert_eq!(
        recognized(folder.path()).source().unwrap(),
        PublishedSite::MlpModule(1)
    );

    let folder = Folder::new("Llama3_1-8B-Base-L1R-8x");
    folder
        .json(
            "hyperparams.json",
            &json!({
                "d_model": MODEL_WIDTH,
                "d_sae": FEATURES,
                "act_fn": "jumprelu",
                "jump_relu_threshold": 0.5,
                "norm_activation": "dataset-wise",
                "dataset_average_activation_norm": {"in": 1.0, "out": 1.0},
                "hook_point_in": "blocks.1.hook_resid_post",
            }),
        )
        .tensors(
            "checkpoints/final.safetensors",
            &linear(
                "encoder.weight",
                Stored::transposed("decoder.weight", &reference.decoder),
                Stored::vector("decoder.bias", &reference.decoder_bias),
            ),
        );
    assert_eq!(
        recognized(folder.path()).source().unwrap(),
        PublishedSite::ResidualPost(1)
    );
}

/// A Gemma Scope archive does not say what it reads, so a path without that information is refused
/// until the caller names the activation.
#[test]
fn an_archive_of_unknown_origin_needs_its_activation() {
    let folder = Folder::new("layer_1");
    folder.arrays("params.npz", &jump_relu_tensors(false));
    let message = refused(folder.path());
    assert!(
        message.contains("call `load::gemma_scope` with the activation"),
        "{message}"
    );
    let site = PublishedSite::ResidualPost(1);
    let loaded = gemma_scope::<Cpu>(folder.path(), (site, site), &defaults(), &device());
    assert_eq!(loaded.unwrap().source().unwrap(), site);
}

/// Every usual ending of a Python pickle is refused with the reason and the conversion, whether the
/// file or its folder is given.
#[test]
fn pickles_are_refused_with_a_way_to_convert_them() {
    let folder = Folder::new("dictionary");
    for name in ["ae.pt", "weights.PTH", "model.bin", "sae.pkl", "sae.ckpt"] {
        folder.write(name, b"\x80\x04 pickle");
        let path = folder.path().join(name);
        for message in [refused(&path), refused(folder.path())] {
            assert!(message.contains("can run arbitrary code"), "{message}");
            assert!(message.contains("weights_only=True"), "{message}");
            assert!(message.contains(name), "{message}");
        }
        std::fs::remove_file(path).unwrap();
    }
    // The loader of a format explains it as well.
    folder.write("sae_weights.pt", b"\x80\x04 pickle");
    let message = refusal(saelens::<Cpu>(folder.path(), &defaults(), &device()));
    assert!(message.contains("can run arbitrary code"), "{message}");
}

/// Some published folders end in `.pt`; only files are taken for pickles.
#[test]
fn a_folder_may_be_named_like_a_pickle() {
    let folder = saelens_folder("v5_32k_layer_8.pt", "blocks.0.hook_resid_post");
    assert!(recognized(folder.path()).source().is_ok());
}

/// Missing folders, single files, and folders for the other loaders name the call that is needed.
#[test]
fn other_paths_are_refused_with_a_hint() {
    let folder = Folder::new("dictionary");
    let message = refused(folder.path());
    assert!(
        message.contains("no files of a supported dictionary format"),
        "{message}"
    );
    let message = refused(folder.path().join("absent"));
    assert!(message.contains("the folder does not exist"), "{message}");

    folder.write("weights.safetensors", b"any");
    let file = folder.path().join("weights.safetensors");
    let message = refused(&file);
    assert!(
        message.contains("pass the folder that contains the tensors"),
        "{message}"
    );
    let message = refusal(saelens::<Cpu>(&file, &defaults(), &device()));
    assert!(
        message.contains("expected the folder that contains `cfg.json`, found a file"),
        "{message}"
    );

    folder.write("config.yaml", b"any");
    assert!(refused(folder.path()).contains("use `load::circuit_tracer` for one of them"));
    std::fs::remove_file(folder.path().join("config.yaml")).unwrap();
    folder.write("params_layer_0.safetensors", b"any");
    assert!(refused(folder.path()).contains("use `load::gemma_scope_2_cross_layer`"));
}

/// Missing, surplus, and too many layer files are refused with their numbers.
#[test]
fn layer_files_must_form_a_complete_range() {
    let folder = Folder::new("dictionary");
    for name in [
        "x_0.safetensors",
        "x_1.safetensors",
        "x_a.safetensors",
        "y_2.safetensors",
        "x_2.json",
    ] {
        folder.write(name, b"");
    }
    let limits = ArtifactLimits::default();
    let check =
        |layers, limits: &ArtifactLimits| require_layers(folder.path(), "x_", layers, limits);
    check(2, &limits).unwrap();
    assert!(refusal(check(4, &limits)).contains("L = [2, 3] are missing and [] are unexpected"));
    assert!(refusal(check(1, &limits)).contains("L = [] are missing and [1] are unexpected"));
    let few = ArtifactLimits {
        max_shards: 1,
        ..ArtifactLimits::default()
    };
    assert!(refusal(check(2, &few)).contains("between 1 and 1 are supported"));
    assert!(refusal(check(0, &limits)).contains("has 0 layers"));
}

/// Unwrapping the wrong kind of module is an error, not a panic.
#[test]
fn a_loaded_dictionary_is_one_of_two_modules() {
    let relu = reference(FeatureActivation::Relu);
    let autoencoder = LoadedDictionary::Autoencoder(relu.autoencoder::<Cpu>(DType::F32));
    let transcoder = LoadedDictionary::Transcoder(relu.transcoder::<Cpu>(DType::F32));
    assert_eq!(autoencoder.kind(), DictionaryKind::Autoencoder);
    assert_eq!(transcoder.kind(), DictionaryKind::Transcoder);
    assert!(
        refusal(autoencoder.clone().into_transcoder())
            .contains("is an autoencoder, not a transcoder")
    );
    assert!(
        refusal(transcoder.clone().into_autoencoder())
            .contains("is a transcoder, not an autoencoder")
    );
    assert!(autoencoder.into_autoencoder().is_ok());
    assert!(transcoder.into_transcoder().is_ok());
}

/// From a folder to features and edits in a padded model run: the captured features follow the
/// publisher's equations and are zero for padded tokens.
#[test]
fn a_loaded_dictionary_attaches_to_the_named_activation() {
    let folder = saelens_folder("dictionary", "blocks.1.hook_resid_pre");
    let loaded = recognized(folder.path());
    let model = tiny_model::<Cpu>(2);
    let attached = loaded
        .attach(&tiny_spec(2))
        .unwrap()
        .with_mask(padding_mask());

    let mut hooks = Hooks::new();
    let capture = attached.capture(&mut hooks);
    model
        .forward_with_hooks(padded_input(), &ForwardOptions::default(), &mut hooks)
        .unwrap();
    let input = capture.input(&hooks).unwrap();
    let features: SparseFeatures = capture.features(&hooks).unwrap();
    // The features are those of the publisher's equations for the captured activation.
    let reference = reference(FeatureActivation::Relu);
    let tokens: Vec<f64> = values(input);
    let mask = [true, true, true, true, false, false, true, true];
    for (token, included) in mask.into_iter().enumerate() {
        let activation = &tokens[token * MODEL_WIDTH..][..MODEL_WIDTH];
        let expected: Vec<f64> = reference
            .token(activation)
            .features
            .into_iter()
            .map(|value| if included { value } else { 0.0 })
            .collect();
        let dense: Tensor<Cpu, 3> = features.to_dense(&device());
        let found = values(dense)[token * FEATURES..][..FEATURES].to_vec();
        assert_close(&found, &expected, 1e-5);
    }

    // Edits go through the same dynamic interface.
    let edits = [FeatureEdit::add(3, 2.0)];
    let mut hooks = Hooks::new();
    attached.edit(&mut hooks, &edits).unwrap();
    let edited = model.forward_with_hooks(padded_input(), &ForwardOptions::default(), &mut hooks);
    let plain = model.forward_with_hooks(
        padded_input(),
        &ForwardOptions::default(),
        &mut Hooks::new(),
    );
    assert_ne!(
        values(edited.unwrap().logits),
        values(plain.unwrap().logits)
    );
    let recovered = attached.spliced_loss(|hooks| {
        let output = model.forward_with_hooks(padded_input(), &ForwardOptions::default(), hooks)?;
        Ok(values(output.logits).iter().map(|x| x * x).sum())
    });
    assert!(recovered.unwrap().clean.is_finite());
}

/// The bundle that model loaders return can be given where a model is expected.
#[test]
fn a_loaded_model_describes_its_blocks() {
    let folder = saelens_folder("dictionary", "blocks.1.hook_resid_mid");
    let source = ModelSourceMetadata::local(folder.path(), "llama").unwrap();
    let defaults = GenerationConfig::default();
    let report = LoadReport::new();
    let bundle = LoadedModel::new(tiny_spec(2), None, defaults, source, report, 16).unwrap();
    let loaded = recognized(folder.path());
    let attached = loaded.attach(&bundle).unwrap();
    let expected = ActivationSite::residual_mid(Layer::decoder(1));
    assert_eq!(attached.source(), &expected);
}

/// Attaching fails for an activation that the model's blocks do not have, and for a missing layer.
#[test]
fn a_model_without_the_activation_is_refused() {
    let folder = saelens_folder("dictionary", "blocks.0.mlp.hook_post");
    let loaded = recognized(folder.path());
    assert!(loaded.source().is_ok());
    assert!(
        loaded.attach(&tiny_spec(1)).is_err(),
        "gated MLPs do not emit their product"
    );
    let folder = saelens_folder("dictionary", "blocks.1.hook_resid_pre");
    let error = recognized(folder.path()).attach(&tiny_spec(1)).unwrap_err();
    assert!(
        error.to_string().contains("layer 1 does not exist"),
        "{error}"
    );
}
