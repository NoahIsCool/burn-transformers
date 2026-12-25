//! EleutherAI `sparsify` folders: `cfg.json` and `sae.safetensors`.
//!
//! Reference: `EleutherAI/sparsify` commit
//! `05050374d725147a9dca2970629725e2648b1a9d` (version 1.3.5),
//! `sparsify/sparse_coder.py` and `sparsify/fused_encoder.py`. The folder is
//! named after the module whose output is reconstructed, for example
//! `layers.5.mlp`, and lies in the folder of the training run.
//!
//! ```text
//! h = max((x − b_dec) W_encᵀ + b_enc, 0)      [N latents]
//! f = the k largest of h, or the largest of each of k groups
//! ŷ = f W_dec + b_dec (+ x W_skipᵀ)
//! ```
//!
//! Transcoders read the module's input and predict its output. Whether
//! `b_dec` is subtracted depends on the version that wrote the file: since
//! commit `f02711ee3f` (2025-02-12) the configuration has a key `transcode`,
//! and transcoders do not subtract it; before, all did.

use std::path::Path;

use burn::tensor::backend::Backend;

use crate::{Error, Result};

use super::super::{
    config::{
        FeatureActivation, InputNormalization, InputPolicy, SparseAutoencoderConfig,
        TranscoderConfig,
    },
    published::{ModuleSide, PublishedSite},
};
use super::{
    DictionaryKind, DictionaryLoadOptions, PublishedDictionary, Shape, Site, build, folder_file,
    refuse_input_scale,
    settings::Settings,
    weights::{Assignment, TensorFile},
};

/// Configuration file.
const CONFIG: &str = "cfg.json";
/// Tensor file.
pub(super) const WEIGHTS: &str = "sae.safetensors";

/// Contents of `cfg.json`.
#[derive(Debug, PartialEq)]
struct Description {
    /// Channels of input and output.
    width: usize,
    /// Dictionary size.
    features: usize,
    /// Encoder rule.
    activation: FeatureActivation,
    /// Whether there is a skip connection.
    skip: bool,
    /// Whether the file says that the module's input is encoded.
    transcode: Option<bool>,
}

/// Reads `cfg.json`.
fn parse(mut settings: Settings) -> Result<Description> {
    let width = settings.count("d_in")?;
    let width = settings.require("d_in", width)?;
    let expansion = settings.count("expansion_factor")?.unwrap_or(32);
    let features = match settings.count("num_latents")? {
        None | Some(0) => width.checked_mul(expansion).ok_or_else(|| {
            settings.error("expansion_factor", format!("{expansion} is too large"))
        })?,
        Some(features) => features,
    };
    let k = settings.count("k")?.unwrap_or(32);
    settings.require_flag(
        "signed",
        false,
        "such dictionaries keep the latents of largest magnitude, including negative ones",
    )?;
    let activation = settings.text("activation")?;
    let activation = match activation.as_deref().unwrap_or("topk") {
        "topk" => FeatureActivation::TopK { k },
        "groupmax" => FeatureActivation::GroupMax { groups: k },
        other => return Err(settings.error("activation", format!("`{other}` is unknown"))),
    };
    let skip = settings.flag("skip_connection")?.unwrap_or(false);
    let transcode = settings.flag("transcode")?;
    // `normalize_decoder` and `multi_topk` concern training only.
    settings.finish(&["normalize_decoder", "multi_topk"])?;
    Ok(Description {
        width,
        features,
        activation,
        skip,
        transcode,
    })
}

/// What the configuration of the training run adds.
#[derive(Debug, PartialEq, Eq)]
struct Run {
    /// Model name.
    model: Option<String>,
    /// Whether the run trained transcoders.
    transcode: Option<bool>,
}

/// Reads the run's `config.json`, whose other settings do not affect the dictionary.
///
/// Returns `None` for another program's file of that name, such as a model's
/// configuration: every run has its dictionary settings under `sae`.
fn parse_run(mut settings: Settings) -> Result<Option<Run>> {
    let Some(mut coder) = settings.object("sae")? else {
        return Ok(None);
    };
    let nested = coder.flag("transcode")?;
    Ok(Some(Run {
        model: settings.text("model")?,
        transcode: settings.flag("transcode")?.or(nested),
    }))
}

/// Finds the training run of a dictionary's absolute `folder`.
///
/// The run's folder holds one folder per module, sometimes with one per seed
/// below it. These folders are not part of the dictionary, so a file there may
/// belong to anything. One that cannot be read as a run counts as absent, and
/// the second result says why, for the case that the run is needed.
fn find_run(folder: &Path) -> (Option<Run>, String) {
    let mut skipped = String::new();
    for parent in folder.ancestors().skip(1).take(2) {
        let path = parent.join("config.json");
        if !path.is_file() {
            continue;
        }
        match Settings::read(&path).and_then(parse_run) {
            Ok(None) => {}
            Ok(run) => return (run, skipped),
            Err(error) => skipped.push_str(&format!("; skipped a file there: {error}")),
        }
    }
    (None, skipped)
}

/// Kind of the dictionary, or `None` if the files leave it open.
fn kind(description: &Description, run: Option<&Run>) -> Option<DictionaryKind> {
    let stated = description
        .transcode
        .or_else(|| run.and_then(|run| run.transcode));
    let transcode = match stated {
        Some(transcode) => transcode,
        // Only transcoders have a skip connection: an autoencoder with one
        // could copy its input.
        None if description.skip => true,
        // Runs that do not mention transcoders are older than them.
        None if run.is_some() => false,
        None => return None,
    };
    Some(if transcode {
        DictionaryKind::Transcoder
    } else {
        DictionaryKind::Autoencoder
    })
}

/// Module name from the last components of a folder, skipping `seedN`.
fn module_name(folder: &Path) -> Option<&str> {
    folder
        .iter()
        .rev()
        .filter_map(|part| part.to_str())
        .find(|part| {
            !part.strip_prefix("seed").is_some_and(|seed| {
                !seed.is_empty() && seed.bytes().all(|byte| byte.is_ascii_digit())
            })
        })
}

/// Loads one dictionary.
pub(super) fn load<B: Backend>(
    folder: &Path,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    refuse_input_scale(options)?;
    let settings = Settings::read(&folder_file(folder, CONFIG)?)?;
    let all = settings.values().clone();
    let folder = &std::path::absolute(folder).map_err(|source| Error::io(folder, source))?;
    let (run, skipped) = find_run(folder);
    let undecided = settings.error(
        "transcode",
        format!("is missing, and there is no `config.json` of the training run in a parent folder: set `DictionaryLoadOptions::kind` to say whether this is an autoencoder or a transcoder{skipped}"),
    );
    let no_skip = settings.error(
        "skip_connection",
        "is `true` for an autoencoder, which could then copy its input; only transcoders with skip connections are supported",
    );
    let description = parse(settings)?;
    let kind = kind(&description, run.as_ref())
        .or(options.kind)
        .ok_or(undecided)?;
    let input = InputPolicy {
        center_channels: options.center_channels.unwrap_or(false),
        normalization: InputNormalization::None,
        subtract_decoder_bias: description.transcode != Some(true),
    };
    let Description {
        width,
        features,
        activation,
        skip,
        ..
    } = description;
    if skip && kind == DictionaryKind::Autoencoder {
        return Err(no_skip);
    }
    let shape = match kind {
        DictionaryKind::Autoencoder => Shape::Autoencoder(SparseAutoencoderConfig {
            width,
            features,
            activation,
            input,
        }),
        DictionaryKind::Transcoder => Shape::Transcoder(TranscoderConfig {
            input_width: width,
            output_width: width,
            features,
            activation,
            input,
            skip,
        }),
    };
    let file = TensorFile::safetensors(folder, WEIGHTS, &options.limits)?;
    let mut names = Assignment::default();
    names.transpose("encoder.weight", "encoder.weight");
    names.copy("encoder.bias", "encoder.bias");
    names.copy("W_dec", "decoder.weight");
    names.copy("b_dec", "decoder.bias");
    if skip {
        names.transpose("W_skip", "skip");
    }
    let (dictionary, _) = build::<B>(
        shape,
        vec![(file, names)],
        None,
        options.dtype,
        options,
        device,
    )?;
    let module = module_name(folder).unwrap_or("");
    let site = |side| Site::new(PublishedSite::from_module(module, side));
    let (source, target) = match kind {
        DictionaryKind::Autoencoder => (site(ModuleSide::Output), None),
        DictionaryKind::Transcoder => (site(ModuleSide::Input), Some(site(ModuleSide::Output))),
    };
    Ok(PublishedDictionary {
        dictionary,
        model: run.and_then(|run| run.model),
        settings: all,
        source,
        target,
    })
}

#[cfg(test)]
#[path = "sparsify_tests.rs"]
mod tests;
