//! circuit-tracer folders: `config.yaml` with one or two SafeTensors files per layer.
//!
//! Reference: `safety-research/circuit-tracer` commit
//! `61bb62fea3e1af47cb1a723a12057199ab1e7063`
//! (`transcoder/single_layer_transcoder.py`,
//! `transcoder/cross_layer_transcoder.py`, `transcoder/activation_functions.py`).
//!
//! | `model_kind` | files | contents |
//! | --- | --- | --- |
//! | `transcoder_set` | `layer_L.safetensors` | `W_enc [F, d]`, `W_dec [F, d]`, biases, optional `W_skip`, applied as `x W_skipᵀ` |
//! | `cross_layer_transcoder` | `W_enc_L.safetensors`, `W_dec_L.safetensors` | the same with the suffix `_L`, `W_dec_L [F, layers − L, d]`, and `W_skip_L` applied as `x W_skip` |
//!
//! `b_dec` is not subtracted from the input, and there is no normalization.
//!
//! The reference defines two rules slightly differently from everyone else.
//! Its JumpReLU is `h · [h > θ]` without ReLU, which is the same as long as no
//! threshold is negative; the loaders check that. Its TopK keeps the `k`
//! largest values even if some are negative, which has no equal here, so
//! TopK sets are refused.

use std::path::Path;

use burn::tensor::{DType, Tensor, backend::Backend};
use serde_json::{Map, Value};

use crate::Result;

use super::super::{
    config::{CrossLayerTranscoderConfig, FeatureActivation, InputPolicy, TranscoderConfig},
    encoder::FeatureEncoder,
    published::PublishedSite,
};
use super::{
    DictionaryLoadOptions, LoadedDictionary, PublishedCrossLayerTranscoder, PublishedDictionary,
    Shape, Site, build, flat_yaml, folder_file, install_cross_layer, refuse_input_scale,
    require_layers,
    settings::{Settings, artifact, read_text},
    weights::{Assignment, TensorFile},
};

/// Configuration file.
pub(super) const CONFIG: &str = "config.yaml";
/// Threshold tensor of a single-layer transcoder.
const THRESHOLD: &str = "activation_function.threshold";

/// Contents of `config.yaml`.
#[derive(Debug, PartialEq, Eq)]
struct Description {
    /// Hook that is encoded, without `blocks.L.`.
    input: String,
    /// Hook that is predicted.
    output: String,
    /// Whether the encoder has thresholds, if the file says so.
    jumps: Option<bool>,
    /// Model on which the transcoders were trained.
    model: Option<String>,
}

/// Reads and parses `config.yaml`, and returns all of its settings too.
fn read(folder: &Path, kind: &str) -> Result<(Description, Map<String, Value>)> {
    let path = folder_file(folder, CONFIG)?;
    let values = flat_yaml::parse(&read_text(&path)?).map_err(|reason| artifact(&path, reason))?;
    let all = values.clone();
    parse(Settings::new(&path, values), kind).map(|description| (description, all))
}

/// Interprets the settings; `kind` is the expected `model_kind`.
fn parse(mut settings: Settings, kind: &str) -> Result<Description> {
    let stored = settings.text("model_kind")?;
    let stored = settings.require("model_kind", stored)?;
    if stored != kind {
        return Err(settings.error(
            "model_kind",
            format!(
                "is `{stored}`, not `{kind}`; `circuit_tracer` loads transcoder sets and `circuit_tracer_cross_layer` cross-layer transcoders"
            ),
        ));
    }
    if let Some(elsewhere) = settings.texts("transcoders")? {
        return Err(settings.error(
            "transcoders",
            format!(
                "points to {} files of other repositories, such as `{}`; download and load them directly",
                elsewhere.len(),
                elsewhere.first().map_or("", String::as_str)
            ),
        ));
    }
    let activation = settings.text("activation")?;
    let jumps = match activation.as_deref() {
        None => None,
        Some("relu") => Some(false),
        Some("jump_relu" | "jumprelu") => Some(true),
        Some("topk") => {
            return Err(settings.error(
                "activation",
                "is `topk`. circuit-tracer keeps the k largest values even if they are negative, while `FeatureActivation::TopK` sets those to zero. If that difference is acceptable, load the tensors with your own `MappingPlan`",
            ));
        }
        Some(other) => return Err(settings.error("activation", format!("`{other}` is unknown"))),
    };
    let input = settings.text("feature_input_hook")?;
    let output = settings.text("feature_output_hook")?;
    let description = Description {
        input: settings.require("feature_input_hook", input)?,
        output: settings.require("feature_output_hook", output)?,
        jumps,
        model: settings.text("model_name")?,
    };
    // Where the files came from and how the reference displays them.
    settings.finish(&["repo_id", "revision", "scan", "scan_name", "subfolder"])?;
    Ok(description)
}

/// Encoder rule, after comparing the configuration with the stored tensors.
fn activation(
    file: &TensorFile,
    threshold: &str,
    jumps: Option<bool>,
) -> Result<FeatureActivation> {
    let stored = file.contains(threshold);
    if jumps.is_some_and(|jumps| jumps != stored) {
        return Err(file.error(format!(
            "the activation function in {CONFIG} does not fit the {} of `{threshold}`",
            if stored { "presence" } else { "absence" }
        )));
    }
    Ok(if stored {
        FeatureActivation::jump_relu()
    } else {
        FeatureActivation::Relu
    })
}

/// Checks that `h · [h > θ]` equals `max(h, 0) · [h > θ]`, that is, `θ ≥ 0`.
fn require_nonnegative_thresholds<B: Backend>(
    path: &Path,
    encoder: &FeatureEncoder<B>,
) -> Result<()> {
    let Some(threshold) = &encoder.threshold else {
        return Ok(());
    };
    let negative: Tensor<B, 1> = threshold.val().cast(DType::F32).clamp_max(0.0);
    let smallest = negative.min().into_data().iter::<f64>().next();
    if smallest.is_some_and(|smallest| smallest < 0.0) {
        return Err(artifact(
            path,
            "some JumpReLU thresholds are negative. circuit-tracer then passes negative activations on, while this library's features are never negative",
        ));
    }
    Ok(())
}

/// Loads the transcoder of one layer.
pub(super) fn load<B: Backend>(
    folder: &Path,
    layer: usize,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    refuse_input_scale(options)?;
    let (description, settings) = read(folder, "transcoder_set")?;
    let name = format!("layer_{layer}.safetensors");
    let file = TensorFile::safetensors(folder, &name, &options.limits)?;
    if file.contains("k") {
        return Err(file.error(
            "contains `k`, so it belongs to a TopK transcoder, which circuit-tracer defines without ReLU",
        ));
    }
    let [features, input_width] = file.dims("W_enc")?;
    let [_, output_width] = file.dims("W_dec")?;
    let activation = activation(&file, THRESHOLD, description.jumps)?;
    let skip = file.contains("W_skip");
    let mut names = Assignment::default();
    names.transpose("W_enc", "encoder.weight");
    names.copy("b_enc", "encoder.bias");
    names.copy("W_dec", "decoder.weight");
    names.copy("b_dec", "decoder.bias");
    if file.contains(THRESHOLD) {
        names.copy(THRESHOLD, "encoder.threshold");
    }
    if skip {
        names.transpose("W_skip", "skip");
    }
    let shape = Shape::Transcoder(TranscoderConfig {
        input_width,
        output_width,
        features,
        activation,
        input: InputPolicy {
            center_channels: options.center_channels.unwrap_or(false),
            ..InputPolicy::default()
        },
        skip,
    });
    let (dictionary, _) = build::<B>(
        shape,
        vec![(file, names)],
        None,
        options.dtype,
        options,
        device,
    )?;
    if let LoadedDictionary::Transcoder(transcoder) = &dictionary {
        require_nonnegative_thresholds(&folder.join(name), &transcoder.encoder)?;
    }
    let site = |hook: &str| Site::new(PublishedSite::from_block_hook(layer, hook));
    Ok(PublishedDictionary {
        dictionary,
        source: site(&description.input),
        target: Some(site(&description.output)),
        model: description.model,
        settings,
    })
}

/// Loads a cross-layer transcoder.
pub(super) fn load_cross_layer<B: Backend>(
    folder: &Path,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedCrossLayerTranscoder<B>> {
    refuse_input_scale(options)?;
    let (description, settings) = read(folder, "cross_layer_transcoder")?;
    let open = |name: &str| TensorFile::safetensors(folder, name, &options.limits);
    let first = open("W_enc_0.safetensors")?;
    let [features_per_layer, width] = first.dims("W_enc_0")?;
    let activation = activation(&first, "threshold_0", description.jumps)?;
    let skip = first.contains("W_skip_0");
    let [_, layers, _] = open("W_dec_0.safetensors")?.dims("W_dec_0")?;
    require_layers(folder, "W_enc_", layers, &options.limits)?;
    require_layers(folder, "W_dec_", layers, &options.limits)?;
    let config = CrossLayerTranscoderConfig {
        width,
        layers,
        features_per_layer,
        activation,
        skip,
    };
    let mut files = Vec::new();
    for layer in 0..layers {
        let mut encoder = Assignment::default();
        let target = |name: &str| format!("layers.{layer}.{name}");
        encoder.transpose(&format!("W_enc_{layer}"), &target("encoder.weight"));
        encoder.copy(&format!("b_enc_{layer}"), &target("encoder.bias"));
        encoder.copy(&format!("b_dec_{layer}"), &target("bias"));
        if activation != FeatureActivation::Relu {
            encoder.copy(&format!("threshold_{layer}"), &target("encoder.threshold"));
        }
        if skip {
            encoder.copy(&format!("W_skip_{layer}"), &target("skip"));
        }
        files.push((open(&format!("W_enc_{layer}.safetensors"))?, encoder));
        let mut decoder = Assignment::default();
        decoder.copy(&format!("W_dec_{layer}"), &target("decoder"));
        files.push((open(&format!("W_dec_{layer}.safetensors"))?, decoder));
    }
    let transcoder = install_cross_layer::<B>(&config, files, options, device)?;
    for (layer, source) in transcoder.layers.iter().enumerate() {
        let path = folder.join(format!("W_enc_{layer}.safetensors"));
        require_nonnegative_thresholds(&path, &source.encoder)?;
    }
    let site = |layer: usize, hook: &str| Site::new(PublishedSite::from_block_hook(layer, hook));
    Ok(PublishedCrossLayerTranscoder {
        transcoder,
        sites: (0..layers)
            .map(|layer| {
                (
                    site(layer, &description.input),
                    site(layer, &description.output),
                )
            })
            .collect(),
        model: description.model,
        settings,
    })
}

#[cfg(test)]
#[path = "circuit_tracer_tests.rs"]
mod tests;
