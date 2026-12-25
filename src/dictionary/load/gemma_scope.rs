//! Gemma Scope (NumPy archives) and Gemma Scope 2 (SafeTensors with a configuration).
//!
//! References: the parameter names and equations of DeepMind's tutorials,
//! as implemented by SAELens commit `a8a5e60999d8bb702c5d4b6aa4c32ae12330b356`
//! (`gemma_2_sae_huggingface_loader`, `gemma_3_sae_huggingface_loader`) and,
//! for cross-layer transcoders, by `safety-research/circuit-tracer` commit
//! `61bb62fea3e1af47cb1a723a12057199ab1e7063` (`load_gemma_scope_2_clt`).
//!
//! Every dictionary of both collections computes
//!
//! ```text
//! h = x W_enc + b_enc,   f = max(h, 0) · [h > threshold],   ŷ = f W_dec + b_dec (+ x A)
//! ```
//!
//! without subtracting `b_dec` and without normalization. All matrices are
//! stored in the orientation of this library, including the affine skip
//! connection `A: [input, output]`.

use std::path::Path;

use burn::tensor::backend::Backend;

use crate::Result;

use super::super::{
    config::{
        CrossLayerTranscoderConfig, FeatureActivation, InputPolicy, SparseAutoencoderConfig,
        TranscoderConfig,
    },
    published::PublishedSite,
};
use super::{
    DictionaryLoadOptions, PublishedCrossLayerTranscoder, PublishedDictionary, Shape, Site, build,
    fold, folder_file, install_cross_layer, refuse_input_scale, require_layers,
    settings::Settings,
    weights::{Assignment, TensorFile},
};

/// Tensor file of Gemma Scope.
pub(super) const ARCHIVE: &str = "params.npz";
/// Configuration of Gemma Scope 2.
pub(super) const CONFIG: &str = "config.json";
/// Tensor file of a Gemma Scope 2 autoencoder or transcoder.
pub(super) const WEIGHTS: &str = "params.safetensors";
/// Beginning of the tensor files of a Gemma Scope 2 cross-layer transcoder.
pub(super) const LAYER_WEIGHTS: &str = "params_layer_";

/// Channels and features of the module that a file describes.
fn shape(
    [input, features]: [usize; 2],
    output: usize,
    skip: bool,
    transcoder: bool,
    options: &DictionaryLoadOptions,
) -> Shape {
    let activation = FeatureActivation::jump_relu();
    let input_policy = InputPolicy {
        center_channels: options.center_channels.unwrap_or(false),
        ..InputPolicy::default()
    };
    if transcoder {
        Shape::Transcoder(TranscoderConfig {
            input_width: input,
            output_width: output,
            features,
            activation,
            input: input_policy,
            skip,
        })
    } else {
        Shape::Autoencoder(SparseAutoencoderConfig {
            width: input,
            features,
            activation,
            input: input_policy,
        })
    }
}

/// Loads one Gemma Scope archive for the given pair of activations.
pub(super) fn load_archive<B: Backend>(
    path: &Path,
    (source, target): (PublishedSite, PublishedSite),
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    refuse_input_scale(options)?;
    let inside = path.join(ARCHIVE);
    let path = if path.is_dir() { &inside } else { path };
    let file = TensorFile::npz(path, &options.limits)?;
    let widths = file.dims("W_enc")?;
    let [_, output] = file.dims("W_dec")?;
    let transcoder = source != target;
    let mut names = Assignment::default();
    for (stored, target) in [
        ("W_enc", "encoder.weight"),
        ("b_enc", "encoder.bias"),
        ("threshold", "encoder.threshold"),
        ("W_dec", "decoder.weight"),
        ("b_dec", "decoder.bias"),
    ] {
        names.copy(stored, target);
    }
    let (mut dictionary, _) = build::<B>(
        shape(widths, output, false, transcoder, options),
        vec![(file, names)],
        None,
        options.dtype,
        options,
        device,
    )?;
    if source == PublishedSite::TokenEmbedding {
        // Trained on rows of the embedding matrix, while the model multiplies
        // them by √d before the point that `TokenEmbedding` names.
        let scale = (widths[0] as f64).sqrt().recip();
        dictionary = dictionary.fold(|halves| fold::input_scale(halves, scale));
    }
    Ok(PublishedDictionary {
        dictionary,
        model: None,
        settings: serde_json::Map::new(),
        source: Site::new(Ok(source)),
        target: transcoder.then(|| Site::new(Ok(target))),
    })
}

// Gemma Scope 2.

/// Kind of a Gemma Scope 2 dictionary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `sae`.
    Autoencoder,
    /// `transcoder`.
    Transcoder,
    /// `clt`.
    CrossLayer,
}

/// Contents of `config.json`.
#[derive(Debug)]
struct Description {
    /// Kind of dictionary.
    kind: Kind,
    /// Encoded module activation, with `{all}` in place of a layer for [`Kind::CrossLayer`].
    source: String,
    /// Reconstructed or predicted activation.
    target: String,
    /// Features, over all layers.
    features: usize,
    /// Whether there is an affine skip connection.
    skip: bool,
    /// Model on which the dictionary was trained.
    model: Option<String>,
}

/// Reads `config.json`.
fn parse(mut settings: Settings) -> Result<Description> {
    let architecture = settings.text("architecture")?;
    let architecture = settings.require("architecture", architecture)?;
    if architecture != "jump_relu" {
        return Err(settings.error(
            "architecture",
            format!("is `{architecture}`; only `jump_relu` is known"),
        ));
    }
    let kind = settings.text("type")?;
    let kind = match settings.require("type", kind)?.as_str() {
        "sae" => Kind::Autoencoder,
        "transcoder" => Kind::Transcoder,
        "clt" => Kind::CrossLayer,
        "crosscoder" => {
            return Err(settings.error(
                "type",
                "is `crosscoder`: one set of features that reads and writes several layers, which this library does not implement",
            ));
        }
        other => return Err(settings.error("type", format!("`{other}` is unknown"))),
    };
    let source = settings.text("hf_hook_point_in")?;
    let source = settings.require("hf_hook_point_in", source)?;
    let target = settings.text("hf_hook_point_out")?;
    let target = target.unwrap_or_else(|| source.clone());
    if (kind == Kind::Autoencoder) != (source == target) {
        return Err(settings.error(
            "hf_hook_point_out",
            format!("is `{target}`, which does not fit the type and the input `{source}`"),
        ));
    }
    let features = settings.count("width")?;
    let features = settings.require("width", features)?;
    let skip = settings.flag("affine_connection")?.unwrap_or(false);
    if skip && kind == Kind::Autoencoder {
        return Err(settings.error("affine_connection", "is `true` for an autoencoder"));
    }
    let model = settings.text("model_name")?;
    settings.finish(&["l0"])?;
    Ok(Description {
        kind,
        source,
        target,
        features,
        skip,
        model,
    })
}

/// Stored names of one Gemma Scope 2 file, except the decoder, and their targets below `prefix`.
fn second_names(names: &mut Assignment, prefix: &str, bias: &str, skip: bool) {
    names.copy("w_enc", &format!("{prefix}encoder.weight"));
    names.copy("b_enc", &format!("{prefix}encoder.bias"));
    names.copy("threshold", &format!("{prefix}encoder.threshold"));
    names.copy("b_dec", &format!("{prefix}{bias}"));
    if skip {
        names.copy("affine_skip_connection", &format!("{prefix}skip"));
    }
}

/// Loads one autoencoder or transcoder of Gemma Scope 2.
pub(super) fn load<B: Backend>(
    folder: &Path,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    refuse_input_scale(options)?;
    let settings = Settings::read(&folder_file(folder, CONFIG)?)?;
    let all = settings.values().clone();
    let wrong_type = settings.error(
        "type",
        "is `clt`; load a cross-layer transcoder with `gemma_scope_2_cross_layer`",
    );
    let description = parse(settings)?;
    if description.kind == Kind::CrossLayer {
        return Err(wrong_type);
    }
    let file = TensorFile::safetensors(folder, WEIGHTS, &options.limits)?;
    let widths = file.dims("w_enc")?;
    let [_, output] = file.dims("w_dec")?;
    require_features(&file, widths[1], description.features)?;
    let mut names = Assignment::default();
    second_names(&mut names, "", "decoder.bias", description.skip);
    names.copy("w_dec", "decoder.weight");
    let transcoder = description.kind == Kind::Transcoder;
    let (dictionary, _) = build::<B>(
        shape(widths, output, description.skip, transcoder, options),
        vec![(file, names)],
        None,
        options.dtype,
        options,
        device,
    )?;
    Ok(PublishedDictionary {
        dictionary,
        model: description.model,
        settings: all,
        source: Site::new(description.source.parse()),
        target: transcoder.then(|| Site::new(description.target.parse())),
    })
}

/// Checks the feature count of the configuration.
fn require_features(file: &TensorFile, stored: usize, configured: usize) -> Result<()> {
    if stored == configured {
        return Ok(());
    }
    Err(file.error(format!(
        "holds {stored} features, but the configuration says `width` {configured}"
    )))
}

/// Loads a cross-layer transcoder of Gemma Scope 2.
///
/// `w_dec` has shape `[features, layers, channels]` in every layer's file. A
/// feature of layer `ℓ` is computed after all earlier layers have run, so its
/// vectors for them cannot act; the reference drops them, and so does this
/// loader.
pub(super) fn load_cross_layer<B: Backend>(
    folder: &Path,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedCrossLayerTranscoder<B>> {
    refuse_input_scale(options)?;
    let settings = Settings::read(&folder_file(folder, CONFIG)?)?;
    let all = settings.values().clone();
    let wrong_type = settings.error("type", "is not `clt`; load the folder with `gemma_scope_2`");
    let description = parse(settings)?;
    if description.kind != Kind::CrossLayer {
        return Err(wrong_type);
    }
    let first = format!("{LAYER_WEIGHTS}0.safetensors");
    let first = TensorFile::safetensors(folder, &first, &options.limits)?;
    let [features, layers, width] = first.dims("w_dec")?;
    require_features(
        &first,
        layers.saturating_mul(features),
        description.features,
    )?;
    require_layers(folder, LAYER_WEIGHTS, layers, &options.limits)?;
    let config = CrossLayerTranscoderConfig {
        width,
        layers,
        features_per_layer: features,
        activation: FeatureActivation::jump_relu(),
        skip: description.skip,
    };
    let files = (0..layers)
        .map(|layer| {
            let name = format!("{LAYER_WEIGHTS}{layer}.safetensors");
            let file = TensorFile::safetensors(folder, &name, &options.limits)?;
            let prefix = format!("layers.{layer}.");
            let mut names = Assignment::default();
            second_names(&mut names, &prefix, "bias", description.skip);
            let decoder = format!("{prefix}decoder");
            names.copy_tail("w_dec", &decoder, file.dims("w_dec")?, layer);
            Ok((file, names))
        })
        .collect::<Result<Vec<_>>>()?;
    let transcoder = install_cross_layer::<B>(&config, files, options, device)?;
    let site =
        |name: &str, layer: usize| Site::new(name.replace("{all}", &layer.to_string()).parse());
    Ok(PublishedCrossLayerTranscoder {
        transcoder,
        model: description.model,
        settings: all,
        sites: (0..layers)
            .map(|layer| {
                (
                    site(&description.source, layer),
                    site(&description.target, layer),
                )
            })
            .collect(),
    })
}

// Paths.

/// Activations of a Gemma Scope archive, from the repository and folder names in its path.
///
/// Understands `…/gemma-scope-2b-pt-res/layer_12/width_16k/average_l0_82/params.npz`
/// and the Hugging Face cache, `…/models--google--gemma-scope-2b-pt-res/snapshots/REVISION/layer_12/…`.
pub(super) fn sites_from_path(path: &Path) -> Option<(PublishedSite, PublishedSite)> {
    let parts: Vec<&str> = path
        .components()
        .filter_map(|component| component.as_os_str().to_str())
        .collect();
    parts.iter().enumerate().rev().find_map(|(index, part)| {
        let (repository, folder) = match part.strip_prefix("models--") {
            Some(cached) => (cached.rsplit("--").next()?, parts.get(index + 3..)?),
            None => (*part, parts.get(index + 1..)?),
        };
        PublishedSite::from_gemma_scope(repository, &folder.join("/")).ok()
    })
}

#[cfg(test)]
#[path = "gemma_scope_tests.rs"]
mod tests;
