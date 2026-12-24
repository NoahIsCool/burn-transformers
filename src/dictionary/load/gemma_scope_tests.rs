//! Tests of Gemma Scope archives and Gemma Scope 2 folders.

use burn::tensor::DType;
use serde_json::{Value, json};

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
use crate::dictionary::test_support::{Cpu, Reference, assert_close, tensor, values};

/// Input channels of the tests.
const WIDTH: usize = 6;
/// Features of the tests.
const FEATURES: usize = 12;

/// Seeded JumpReLU parameters with `output` channels.
fn reference(output: usize) -> Reference {
    let activation = FeatureActivation::jump_relu();
    Reference::new(
        400,
        [WIDTH, FEATURES, output],
        activation,
        InputPolicy::default(),
    )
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

/// Replaces entries of an object.
fn with(mut base: Value, changes: Value) -> Value {
    let Value::Object(changes) = changes else {
        panic!("changes are an object")
    };
    base.as_object_mut().unwrap().extend(changes);
    base
}

// Gemma Scope.

/// Arrays of a published archive.
fn arrays(reference: &Reference) -> Vec<Stored> {
    vec![
        Stored::matrix("W_dec", &reference.decoder),
        Stored::matrix("W_enc", &reference.encoder),
        Stored::vector("b_dec", &reference.decoder_bias),
        Stored::vector("b_enc", &reference.encoder_bias),
        Stored::vector("threshold", &reference.threshold),
    ]
}

/// Loads an archive as an autoencoder or transcoder.
fn load_arrays(
    arrays: &[Stored],
    sites: (PublishedSite, PublishedSite),
    options: &DictionaryLoadOptions,
) -> Result<PublishedDictionary<Cpu>> {
    let folder = Folder::new("dictionary");
    folder.arrays(ARCHIVE, arrays);
    load_archive(folder.path(), sites, options, &device())
}

/// One activation gives an autoencoder and two give a transcoder, both with the reference equations.
#[test]
fn an_archive_is_an_autoencoder_or_a_transcoder() {
    let residual = PublishedSite::ResidualPost(3);
    let same = reference(WIDTH);
    let loaded = load_arrays(&arrays(&same), (residual, residual), &defaults()).unwrap();
    assert_eq!(loaded.dictionary.kind(), DictionaryKind::Autoencoder);
    assert_computes(&loaded.dictionary, WIDTH, oracle(&same));
    assert_eq!(loaded.source().unwrap(), residual);
    assert!(loaded.settings.is_empty() && loaded.model.is_none());

    let sites = (
        PublishedSite::MlpNormalizedInput(3),
        PublishedSite::MlpContribution(3),
    );
    let other = reference(4);
    let loaded = load_arrays(&arrays(&other), sites, &defaults()).unwrap();
    assert_eq!(loaded.dictionary.kind(), DictionaryKind::Transcoder);
    assert_computes(&loaded.dictionary, WIDTH, oracle(&other));
    assert_eq!((loaded.source().unwrap(), loaded.target().unwrap()), sites);
}

/// `params.npz` and the folder that contains it load the same file.
#[test]
fn both_the_archive_and_its_folder_can_be_given() {
    let folder = Folder::new("dictionary");
    folder.arrays(ARCHIVE, &arrays(&reference(WIDTH)));
    let site = PublishedSite::ResidualPost(3);
    for path in [folder.path().to_path_buf(), folder.path().join(ARCHIVE)] {
        load_archive::<Cpu>(&path, (site, site), &defaults(), &device()).unwrap();
    }
}

/// The dictionary was trained on rows of the embedding matrix, which the
/// model multiplies by √d before they enter the residual stream.
#[test]
fn an_embedding_dictionary_reads_scaled_embeddings() {
    let reference = reference(WIDTH);
    let root = (WIDTH as f64).sqrt();
    let site = PublishedSite::TokenEmbedding;
    let loaded = load_arrays(&arrays(&reference), (site, site), &defaults()).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, |token| {
        let row: Vec<f64> = token.iter().map(|x| x / root).collect();
        let result = reference.token(&row);
        let output = result.reconstruction.iter().map(|x| x * root);
        (result.features, output.collect())
    });
    // Rows themselves need no rescaling.
    let site = PublishedSite::EmbeddingModule;
    let loaded = load_arrays(&arrays(&reference), (site, site), &defaults()).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
}

/// Missing and unknown arrays, an autoencoder with another output width, and an input scale are
/// errors.
#[test]
fn malformed_archives_and_senseless_options_are_refused() {
    let site = PublishedSite::ResidualPost(3);
    let load = |arrays: &[Stored], options: &DictionaryLoadOptions| {
        refusal(load_arrays(arrays, (site, site), options))
    };
    let complete = arrays(&reference(WIDTH));
    let message = load(&complete[1..], &defaults());
    assert!(message.contains("tensor `W_dec` is missing"), "{message}");
    let message = load(&complete[..4], &defaults());
    assert!(message.contains("missing tensors `threshold`"), "{message}");
    let mut extra = complete.clone();
    extra.push(Stored::vector("scale", &[1.0]));
    assert!(load(&extra, &defaults()).contains("unknown tensors `scale`"));
    // An autoencoder must write what it reads.
    let message = load(&arrays(&reference(4)), &defaults());
    assert!(message.contains("decoder"), "{message}");
    let options = DictionaryLoadOptions {
        input_scale: Some(1.0),
        ..defaults()
    };
    assert!(load(&complete, &options).contains("expected_average_only_in"));
}

/// Repository and folder names, also inside the Hugging Face cache, give the pair of activations;
/// other paths give none.
#[test]
fn a_path_says_what_an_archive_contains() {
    let sites = |path: &str| sites_from_path(Path::new(path));
    let residual = PublishedSite::ResidualPost(12);
    let expected = Some((residual, residual));
    for path in [
        "/data/gemma-scope-2b-pt-res/layer_12/width_16k/average_l0_82/params.npz",
        "/data/gemma-scope-2b-pt-res/layer_12/width_16k/average_l0_82",
        "/hub/models--google--gemma-scope-2b-pt-res/snapshots/fd571b47/layer_12/width_16k/average_l0_82/params.npz",
    ] {
        assert_eq!(sites(path), expected, "{path}");
    }
    assert_eq!(
        sites("/data/gemma-scope-2b-pt-transcoders/layer_0/width_16k/average_l0_76/params.npz"),
        Some((
            PublishedSite::MlpNormalizedInput(0),
            PublishedSite::MlpContribution(0)
        ))
    );
    for path in [
        "/data/layer_12/width_16k/average_l0_82/params.npz",
        "/data/gemma-scope-2b-pt-res/params.npz",
        "/hub/models--google--gemma-scope-2b-pt-res/snapshots",
        "params.npz",
    ] {
        assert_eq!(sites(path), None, "{path}");
    }
}

// Gemma Scope 2.

/// The configuration of a published dictionary.
fn config(kind: &str) -> Value {
    let (source, target) = match kind {
        "sae" => ("model.layers.12.output", "model.layers.12.output"),
        "transcoder" => (
            "model.layers.12.pre_feedforward_layernorm.output",
            "model.layers.12.post_feedforward_layernorm.output",
        ),
        _ => (
            "model.layers.{all}.pre_feedforward_layernorm.output",
            "model.layers.{all}.post_feedforward_layernorm.output",
        ),
    };
    json!({
        "hf_hook_point_in": source,
        "hf_hook_point_out": target,
        "width": FEATURES,
        "model_name": "google/gemma-3-270m",
        "architecture": "jump_relu",
        "l0": 60,
        "affine_connection": false,
        "type": kind,
    })
}

/// Tensors of a published dictionary.
fn second_tensors(reference: &Reference) -> Vec<Stored> {
    let mut tensors: Vec<_> = arrays(reference)
        .into_iter()
        .map(|tensor| Stored {
            name: tensor.name.to_lowercase(),
            ..tensor
        })
        .collect();
    let skip = reference.skip.iter();
    tensors.extend(skip.map(|skip| Stored::matrix("affine_skip_connection", skip)));
    tensors
}

/// Writes and loads one autoencoder or transcoder.
fn load_second(config: &Value, tensors: &[Stored]) -> Result<PublishedDictionary<Cpu>> {
    let folder = Folder::new("dictionary");
    folder.json(CONFIG, config).tensors(WEIGHTS, tensors);
    load(folder.path(), &defaults(), &device())
}

/// `config.json` states kind, model, activations, and skip connection.
#[test]
fn second_generation_dictionaries_describe_themselves() {
    let same = reference(WIDTH);
    let loaded = load_second(&config("sae"), &second_tensors(&same)).unwrap();
    assert_computes(&loaded.dictionary, WIDTH, oracle(&same));
    assert_eq!(loaded.model.as_deref(), Some("google/gemma-3-270m"));
    assert_eq!(loaded.source().unwrap(), PublishedSite::ResidualPost(12));
    assert_eq!(loaded.settings["l0"], json!(60));

    let plain = reference(WIDTH);
    let affine = reference(WIDTH).with_skip(410);
    for (reference, skip) in [(plain, false), (affine, true)] {
        let config = with(config("transcoder"), json!({ "affine_connection": skip }));
        let loaded = load_second(&config, &second_tensors(&reference)).unwrap();
        assert_computes(&loaded.dictionary, WIDTH, oracle(&reference));
        assert_eq!(loaded.source().unwrap(), PublishedSite::MlpInput(12));
        assert_eq!(loaded.target().unwrap(), PublishedSite::MlpContribution(12));
    }
}

/// Unknown kinds, contradictory hooks and sizes, and settings of other kinds are refused.
#[test]
fn second_generation_configurations_are_checked() {
    let tensors = second_tensors(&reference(WIDTH));
    for (kind, changes, expected) in [
        (
            "sae",
            json!({"architecture": "relu"}),
            "only `jump_relu` is known",
        ),
        (
            "sae",
            json!({"architecture": null}),
            "setting `architecture` is missing",
        ),
        (
            "crosscoder",
            json!({}),
            "one set of features that reads and writes several layers",
        ),
        (
            "clt",
            json!({}),
            "load a cross-layer transcoder with `gemma_scope_2_cross_layer`",
        ),
        ("other", json!({}), "`other` is unknown"),
        (
            "sae",
            json!({"hf_hook_point_out": "model.layers.13.output"}),
            "does not fit the type",
        ),
        (
            "transcoder",
            json!({"hf_hook_point_out": "model.layers.12.pre_feedforward_layernorm.output"}),
            "does not fit the type",
        ),
        (
            "sae",
            json!({"affine_connection": true}),
            "is `true` for an autoencoder",
        ),
        (
            "sae",
            json!({"width": 13}),
            "holds 12 features, but the configuration says `width` 13",
        ),
        (
            "transcoder",
            json!({"affine_connection": true}),
            "missing tensors `affine_skip_connection`",
        ),
        ("sae", json!({"rescale": 2}), "unknown settings `rescale`"),
    ] {
        let message = refusal(load_second(&with(config(kind), changes), &tensors));
        assert!(message.contains(expected), "{message}");
    }
}

// Cross-layer transcoders.

/// Layers of the test transcoder.
const LAYERS: usize = 3;

/// Parameters of one layer: an encoder and decoder vectors toward every layer.
fn layer(index: usize) -> (Reference, Vec<Vec<Vec<f64>>>) {
    let seed = 430 + 20 * index as u64;
    let activation = FeatureActivation::jump_relu();
    let encoder = Reference::new(
        seed,
        [WIDTH, FEATURES, WIDTH],
        activation,
        InputPolicy::default(),
    );
    let encoder = encoder.with_skip(seed + 10);
    let decoders = (0..LAYERS as u64)
        .map(|target| crate::dictionary::test_support::matrix(seed + 11 + target, FEATURES, WIDTH))
        .collect();
    (encoder, decoders)
}

/// Writes one layer's file.
fn write_layer(folder: &Folder, index: usize, skip: bool) {
    let (encoder, decoders) = layer(index);
    let mut tensors = second_tensors(&encoder);
    tensors.retain(|tensor| {
        tensor.name != "w_dec" && (skip || tensor.name != "affine_skip_connection")
    });
    let blocks: Vec<f64> = (0..FEATURES)
        .flat_map(|feature| decoders.iter().flat_map(move |rows| rows[feature].clone()))
        .collect();
    tensors.push(Stored::new("w_dec", &[FEATURES, LAYERS, WIDTH], &blocks));
    folder.tensors(&format!("{LAYER_WEIGHTS}{index}.safetensors"), &tensors);
}

/// Writes a complete transcoder.
fn cross_layer(skip: bool) -> Folder {
    let folder = Folder::new("dictionary");
    let config = with(
        config("clt"),
        json!({"width": LAYERS * FEATURES, "affine_connection": skip}),
    );
    folder.json(CONFIG, &config);
    (0..LAYERS).for_each(|index| write_layer(&folder, index, skip));
    folder
}

/// Layer files with vectors for all layers predict as in the reference, which drops the vectors for
/// earlier layers.
#[test]
fn a_cross_layer_transcoder_predicts_from_all_earlier_layers() {
    for skip in [false, true] {
        let folder = cross_layer(skip);
        let loaded = load_cross_layer::<Cpu>(folder.path(), &defaults(), &device()).unwrap();
        let tokens = tokens(WIDTH);
        // Every layer reads the same tokens multiplied by another factor.
        let input = |layer: usize, x: f64| x * (1.0 + layer as f64 / 2.0);
        let inputs: Vec<_> = (0..LAYERS)
            .map(|layer| {
                let layer_tokens: Vec<f64> = tokens
                    .concat()
                    .into_iter()
                    .map(|x| input(layer, x))
                    .collect();
                tensor::<Cpu, 3>(&layer_tokens, [2, 3, WIDTH], DType::F32)
            })
            .collect();
        let predictions = loaded.transcoder.predict(&inputs).unwrap();
        for (target, prediction) in predictions.into_iter().enumerate() {
            let mut expected = Vec::new();
            for token in &tokens {
                let own: Vec<f64> = token.iter().map(|x| input(target, *x)).collect();
                let (encoder, _) = layer(target);
                let mut sum = encoder.decoder_bias.clone();
                if skip {
                    let term = encoder.skip_term(&own);
                    sum.iter_mut()
                        .zip(term)
                        .for_each(|(sum, term)| *sum += term);
                }
                for source in 0..=target {
                    let (encoder, decoders) = layer(source);
                    let token: Vec<f64> = token.iter().map(|x| input(source, *x)).collect();
                    for (feature, value) in encoder.token(&token).features.iter().enumerate() {
                        for (sum, x) in sum.iter_mut().zip(&decoders[target][feature]) {
                            *sum += value * x;
                        }
                    }
                }
                expected.extend(sum);
            }
            // Up to 36 terms of magnitude up to about ten.
            assert_close(&values(prediction), &expected, 1e-4);
        }
        let sites = loaded.sites().unwrap();
        assert_eq!(
            sites,
            (0..LAYERS)
                .map(|layer| (
                    PublishedSite::MlpInput(layer),
                    PublishedSite::MlpContribution(layer)
                ))
                .collect::<Vec<_>>()
        );
        assert_eq!(loaded.model.as_deref(), Some("google/gemma-3-270m"));
    }
}

/// Missing, surplus, and truncated layer files are errors.
#[test]
fn an_incomplete_set_of_layers_is_refused() {
    let load = |folder: &Folder| {
        refusal(load_cross_layer::<Cpu>(
            folder.path(),
            &defaults(),
            &device(),
        ))
    };
    let folder = cross_layer(false);
    std::fs::remove_file(folder.path().join("params_layer_2.safetensors")).unwrap();
    let message = load(&folder);
    assert!(
        message.contains("L = [2] are missing and [] are unexpected"),
        "{message}"
    );

    let folder = cross_layer(false);
    write_layer(&folder, 3, false);
    let message = load(&folder);
    assert!(
        message.contains("L = [] are missing and [3] are unexpected"),
        "{message}"
    );

    // A file that ends early, as two layers of a published transcoder do.
    let folder = cross_layer(false);
    let path = folder.path().join("params_layer_1.safetensors");
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 10]).unwrap();
    assert!(load(&folder).contains("params_layer_1.safetensors"));
}

/// Options that cannot apply, another total width, and another kind are refused.
#[test]
fn cross_layer_configurations_are_checked() {
    let folder = cross_layer(false);
    let load = |options: &DictionaryLoadOptions| {
        refusal(load_cross_layer::<Cpu>(folder.path(), options, &device()))
    };
    for options in [
        DictionaryLoadOptions {
            center_channels: Some(true),
            ..defaults()
        },
        DictionaryLoadOptions {
            kind: Some(DictionaryKind::Transcoder),
            ..defaults()
        },
    ] {
        assert!(load(&options).contains("do not apply to cross-layer transcoders"));
    }
    folder.json(CONFIG, &with(config("clt"), json!({"width": FEATURES})));
    assert!(load(&defaults()).contains("holds 36 features, but the configuration says `width` 12"));
    folder.json(CONFIG, &config("sae"));
    assert!(load(&defaults()).contains("load the folder with `gemma_scope_2`"));
}

/// Every collected `config.json` of the published collection is read or refused as recorded.
#[test]
fn published_configurations_are_read() {
    check_published_configs("gemma-scope-2", |file| {
        let description = parse(Settings::new(Path::new(CONFIG), file.json.clone()))?;
        let skip = if description.skip { "skip, " } else { "" };
        let mut place = description.source;
        if description.target != place {
            place = format!("{place} to {}", description.target);
        }
        Ok(format!(
            "{:?}, {} features, {skip}{place}",
            description.kind, description.features
        ))
    });
}
