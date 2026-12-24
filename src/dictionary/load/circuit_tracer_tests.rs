//! Tests of circuit-tracer folders.

use burn::tensor::DType;

use super::{
    super::{
        DictionaryKind,
        test_support::{
            Folder, Stored, assert_computes, check_published_configs, defaults, device, refusal,
            tokens,
        },
    },
    *,
};
use crate::dictionary::test_support::{Cpu, Reference, assert_close, matrix, tensor, values};

/// Channels of the tests.
const WIDTH: usize = 6;
/// Features of the tests.
const FEATURES: usize = 12;
/// Layers of the cross-layer tests.
const LAYERS: usize = 3;

/// Configuration text; `extra` adds lines.
fn config(kind: &str, extra: &str) -> String {
    format!(
        "model_name: \"meta-llama/Llama-3.2-1B\"\nmodel_kind: \"{kind}\"\nfeature_input_hook: \"hook_resid_mid\"\nfeature_output_hook: \"hook_mlp_out\"\n{extra}"
    )
}

/// Seeded parameters.
fn reference(seed: u64, activation: FeatureActivation, skip: bool) -> Reference {
    let widths = [WIDTH, FEATURES, WIDTH];
    let reference = Reference::new(seed, widths, activation, InputPolicy::default());
    if skip {
        reference.with_skip(seed + 10)
    } else {
        reference
    }
}

/// Tensors of one layer of a transcoder set.
fn tensors(reference: &Reference) -> Vec<Stored> {
    let mut tensors = vec![
        Stored::transposed("W_enc", &reference.encoder),
        Stored::matrix("W_dec", &reference.decoder),
        Stored::vector("b_enc", &reference.encoder_bias),
        Stored::vector("b_dec", &reference.decoder_bias),
    ];
    if !reference.threshold.is_empty() {
        tensors.push(Stored::vector(THRESHOLD, &reference.threshold));
    }
    let skip = reference.skip.iter();
    tensors.extend(skip.map(|skip| Stored::transposed("W_skip", skip)));
    tensors
}

/// Writes layer 4 of a set and loads it.
fn load_layer(config: &str, tensors: &[Stored]) -> Result<PublishedDictionary<Cpu>> {
    let folder = Folder::new("set");
    folder
        .write(CONFIG, config)
        .tensors("layer_4.safetensors", tensors);
    load(folder.path(), 4, &defaults(), &device())
}

/// ReLU and JumpReLU layers with and without a skip connection compute the reference equations.
#[test]
fn a_transcoder_set_has_one_file_per_layer() {
    let jump = FeatureActivation::jump_relu();
    for (activation, skip, extra) in [
        (FeatureActivation::Relu, false, ""),
        (FeatureActivation::Relu, true, "activation: relu\n"),
        (jump, false, ""),
        (jump, true, "activation: jump_relu\nscan: \"llama-131k\"\n"),
    ] {
        let reference = reference(600, activation, skip);
        let config = config("transcoder_set", extra);
        let loaded = load_layer(&config, &tensors(&reference)).unwrap();
        assert_eq!(loaded.dictionary.kind(), DictionaryKind::Transcoder);
        assert_computes(&loaded.dictionary, WIDTH, |token| {
            let result = reference.token(token);
            let skip = reference.skip_term(token);
            let output = result
                .reconstruction
                .iter()
                .zip(skip)
                .map(|(x, skip)| x + skip);
            (result.features, output.collect())
        });
        assert_eq!(loaded.source().unwrap(), PublishedSite::ResidualMid(4));
        assert_eq!(loaded.target().unwrap(), PublishedSite::MlpContribution(4));
        assert_eq!(loaded.model.as_deref(), Some("meta-llama/Llama-3.2-1B"));
        assert_eq!(loaded.settings["model_kind"], "transcoder_set");
    }
}

/// Negative thresholds and TopK without ReLU have no equal here.
#[test]
fn rules_that_differ_from_this_library_are_refused() {
    let set = |extra: &str| config("transcoder_set", extra);
    let mut negative = reference(600, FeatureActivation::jump_relu(), false);
    negative.threshold[3] = -0.1;
    let message = refusal(load_layer(&set(""), &tensors(&negative)));
    assert!(
        message.contains("some JumpReLU thresholds are negative"),
        "{message}"
    );

    let relu = reference(600, FeatureActivation::Relu, false);
    let message = refusal(load_layer(
        &set("activation: topk\nk: 64\n"),
        &tensors(&relu),
    ));
    assert!(
        message.contains("keeps the k largest values even if they are negative"),
        "{message}"
    );
    let mut with_k = tensors(&relu);
    with_k.push(Stored::new("k", &[], &[64.0]));
    let message = refusal(load_layer(&set(""), &with_k));
    assert!(
        message.contains("belongs to a TopK transcoder"),
        "{message}"
    );
}

/// The stated rule and kind must fit the stored tensors, and references to other files are refused.
#[test]
fn configuration_and_tensors_must_agree() {
    let relu = tensors(&reference(600, FeatureActivation::Relu, false));
    let jump = tensors(&reference(600, FeatureActivation::jump_relu(), false));
    let set = |extra: &str| config("transcoder_set", extra);
    for (config, tensors, expected) in [
        (
            set("activation: jumprelu\n"),
            &relu,
            "does not fit the absence of",
        ),
        (
            set("activation: relu\n"),
            &jump,
            "does not fit the presence of",
        ),
        (set("activation: gelu\n"), &relu, "`gelu` is unknown"),
        (set("k: 3\n"), &relu, "unknown settings `k`"),
        (
            config("cross_layer_transcoder", ""),
            &relu,
            "is `cross_layer_transcoder`, not `transcoder_set`",
        ),
        (
            set("transcoders:\n  - \"hf://a/b\"\n"),
            &relu,
            "points to 1 files of other repositories, such as `hf://a/b`",
        ),
        (
            "model_kind: transcoder_set\n".to_owned(),
            &relu,
            "setting `feature_input_hook` is missing",
        ),
        (
            "a: [1]\n".to_owned(),
            &relu,
            "config.yaml: line 1: unsupported value",
        ),
    ] {
        let message = refusal(load_layer(&config, tensors));
        assert!(message.contains(expected), "{message}");
    }
    let message = refusal(load_layer(&set(""), &relu[1..]));
    assert!(message.contains("tensor `W_enc` is missing"), "{message}");
}

/// The weights load, and only asking for the unknown activation fails.
#[test]
fn an_unknown_hook_is_an_error_only_when_it_is_needed() {
    let config = config("transcoder_set", "").replace("hook_resid_mid", "hook_pos_embed");
    let relu = reference(600, FeatureActivation::Relu, false);
    let loaded = load_layer(&config, &tensors(&relu)).unwrap();
    assert!(refusal(loaded.source()).contains("hook_pos_embed"));
    assert!(loaded.target().is_ok());
}

// Cross-layer transcoders.

/// One layer: encoder, bias, and skip, and decoder vectors toward the remaining layers.
fn source(layer: usize, activation: FeatureActivation) -> (Reference, Vec<Vec<Vec<f64>>>) {
    let seed = 620 + 20 * layer as u64;
    let decoders = (0..LAYERS - layer)
        .map(|target| matrix(seed + 11 + target as u64, FEATURES, WIDTH))
        .collect();
    (reference(seed, activation, true), decoders)
}

/// Writes both files of one layer.
fn write_layer(folder: &Folder, layer: usize, activation: FeatureActivation, skip: bool) {
    let (encoder, decoders) = source(layer, activation);
    let mut files = tensors(&encoder);
    files.retain(|tensor| tensor.name != "W_dec" && tensor.name != "W_skip");
    // Unlike the files of transcoder sets, these are not transposed.
    if skip {
        files.push(Stored::matrix("W_skip", encoder.skip.as_ref().unwrap()));
    }
    for tensor in &mut files {
        let name = if tensor.name == THRESHOLD {
            "threshold"
        } else {
            &tensor.name
        };
        tensor.name = format!("{name}_{layer}");
    }
    folder.tensors(&format!("W_enc_{layer}.safetensors"), &files);
    let blocks: Vec<f64> = (0..FEATURES)
        .flat_map(|feature| decoders.iter().flat_map(move |rows| rows[feature].clone()))
        .collect();
    let decoder = Stored::new(
        &format!("W_dec_{layer}"),
        &[FEATURES, LAYERS - layer, WIDTH],
        &blocks,
    );
    folder.tensors(&format!("W_dec_{layer}.safetensors"), &[decoder]);
}

/// Writes a complete transcoder.
fn cross_layer(activation: FeatureActivation, skip: bool) -> Folder {
    let folder = Folder::new("clt");
    folder.write(CONFIG, config("cross_layer_transcoder", ""));
    (0..LAYERS).for_each(|layer| write_layer(&folder, layer, activation, skip));
    folder
}

/// Encoder and decoder files together predict as the sum over earlier layers.
#[test]
fn a_cross_layer_transcoder_has_two_files_per_layer() {
    for (activation, skip) in [
        (FeatureActivation::Relu, false),
        (FeatureActivation::jump_relu(), true),
    ] {
        let folder = cross_layer(activation, skip);
        let loaded = load_cross_layer::<Cpu>(folder.path(), &defaults(), &device()).unwrap();
        let tokens = tokens(WIDTH);
        let input: Tensor<Cpu, 3> = tensor(&tokens.concat(), [2, 3, WIDTH], DType::F32);
        let predictions = loaded
            .transcoder
            .predict(&[input.clone(), input.clone(), input]);
        for (target, prediction) in predictions.unwrap().into_iter().enumerate() {
            let mut expected = Vec::new();
            for token in &tokens {
                let (own, _) = source(target, activation);
                let mut sum = own.decoder_bias.clone();
                if skip {
                    let term = own.skip_term(token);
                    sum.iter_mut()
                        .zip(term)
                        .for_each(|(sum, term)| *sum += term);
                }
                for layer in 0..=target {
                    let (encoder, decoders) = source(layer, activation);
                    let features = encoder.token(token).features;
                    for (feature, value) in features.iter().enumerate() {
                        let vector = &decoders[target - layer][feature];
                        sum.iter_mut()
                            .zip(vector)
                            .for_each(|(sum, x)| *sum += value * x);
                    }
                }
                expected.extend(sum);
            }
            // Up to 36 terms of magnitude up to about ten.
            assert_close(&values(prediction), &expected, 1e-4);
        }
        assert_eq!(loaded.sites().unwrap().len(), LAYERS);
        assert_eq!(
            loaded.sites().unwrap()[1],
            (
                PublishedSite::ResidualMid(1),
                PublishedSite::MlpContribution(1)
            )
        );
    }
}

/// Missing files, and layers with another rule or their own skip connection, are errors.
#[test]
fn incomplete_and_inconsistent_cross_layer_transcoders_are_refused() {
    let relu = FeatureActivation::Relu;
    let load = |folder: &Folder| {
        refusal(load_cross_layer::<Cpu>(
            folder.path(),
            &defaults(),
            &device(),
        ))
    };
    let folder = cross_layer(relu, false);
    std::fs::remove_file(folder.path().join("W_enc_2.safetensors")).unwrap();
    let message = load(&folder);
    assert!(
        message.contains("`W_enc_L.safetensors` L = [2] are missing"),
        "{message}"
    );

    let folder = cross_layer(relu, false);
    std::fs::remove_file(folder.path().join("W_dec_1.safetensors")).unwrap();
    let message = load(&folder);
    assert!(
        message.contains("`W_dec_L.safetensors` L = [1] are missing"),
        "{message}"
    );

    // One layer with another rule, and one with a skip connection of its own.
    let folder = cross_layer(relu, false);
    write_layer(&folder, 1, FeatureActivation::jump_relu(), false);
    assert!(load(&folder).contains("unknown tensors `threshold_1`"));
    let folder = cross_layer(relu, false);
    write_layer(&folder, 2, relu, true);
    assert!(load(&folder).contains("unknown tensors `W_skip_2`"));

    let folder = cross_layer(FeatureActivation::jump_relu(), false);
    let (mut encoder, _) = source(1, FeatureActivation::jump_relu());
    encoder.threshold[0] = -1.0;
    let path = folder.path().join("W_enc_1.safetensors");
    std::fs::remove_file(&path).unwrap();
    let files: Vec<_> = tensors(&encoder)
        .into_iter()
        .filter(|tensor| tensor.name != "W_dec" && tensor.name != "W_skip")
        .map(|tensor| Stored {
            name: format!("{}_1", tensor.name.replace(THRESHOLD, "threshold")),
            ..tensor
        })
        .collect();
    folder.tensors("W_enc_1.safetensors", &files);
    let message = load(&folder);
    assert!(
        message.contains("W_enc_1.safetensors: some JumpReLU thresholds"),
        "{message}"
    );

    let folder = cross_layer(relu, false);
    folder.write(CONFIG, config("transcoder_set", ""));
    assert!(load(&folder).contains("is `transcoder_set`, not `cross_layer_transcoder`"));
}

/// Every collected `config.yaml` is read or refused as recorded.
#[test]
fn published_configurations_are_read() {
    check_published_configs("circuit-tracer", |file| {
        let kinds = ["transcoder_set", "cross_layer_transcoder"];
        let kind = kinds.into_iter().find(|kind| file.text.contains(kind));
        let kind = kind.unwrap();
        let values = flat_yaml::parse(&file.text).unwrap();
        let description = parse(Settings::new(Path::new(CONFIG), values), kind)?;
        let (input, output) = (description.input, description.output);
        let model = description.model.unwrap();
        Ok(format!("{kind}, {input} to {output}, {model}"))
    });
}
