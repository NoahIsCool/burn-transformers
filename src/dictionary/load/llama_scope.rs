//! Llama Scope folders: `hyperparams.json` and `checkpoints/final.safetensors`.
//!
//! Reference: `OpenMOSS/Language-Model-SAEs` commit `4ec6f0aab706`
//! (2024-10-26), `src/lm_saes/sae.py`, with which the collection was
//! published. It trains on activations scaled to the norm `√d` by
//! dataset-wide averages `a_in`, `a_out`, and converts the weights for
//! inference. With `s_in = √d / a_in`, `s_out = √d / a_out`,
//!
//! ```text
//! h = (s_in x) W_encᵀ + b_enc,   ŷ = (f W_decᵀ + b_dec) / s_out
//! ```
//!
//! become, with `n_j = ‖d_j‖₂ / s_out` for the stored decoder vector `d_j`,
//!
//! ```text
//! W_enc ← s_in n W_encᵀ,   b_enc ← n b_enc,   d_j ← d_j / ‖d_j‖₂,   b_dec ← b_dec / s_out,
//! f_j = h_j · [h_j > θ]        with one threshold θ ≥ 0 for all features.
//! ```
//!
//! Decoder vectors therefore have unit length, and `f_j` is the length of a
//! feature's contribution. SAELens, and Neuronpedia with it, report the same
//! features in training units, `f_j / n_j`.

use std::path::Path;

use burn::tensor::backend::Backend;

use crate::{
    Result,
    checkpoint::{DTypePolicy, TensorDType},
};

use super::super::config::{
    FeatureActivation, InputPolicy, SparseAutoencoderConfig, TranscoderConfig,
};
use super::{
    DictionaryLoadOptions, PublishedDictionary, Shape, Site, build, fold, folder_file,
    refuse_input_scale,
    settings::{Settings, artifact},
    weights::{Assignment, TensorFile},
};

/// Configuration file.
pub(super) const CONFIG: &str = "hyperparams.json";
/// Tensor files in the order in which the reference looks for them.
const WEIGHTS: [&str; 3] = [
    "sae_weights.safetensors",
    "checkpoints/pruned.safetensors",
    "checkpoints/final.safetensors",
];

/// Settings of the training run that do not change the published function.
const INERT: &[&str] = &[
    "bias_init_method",
    "ddp_size",
    "decoder_exactly_fixed_norm",
    "device",
    "expansion_factor",
    "init_decoder_norm",
    "init_encoder_norm",
    "init_encoder_with_decoder_transpose",
    "k_warmup_steps",
    "l1_coefficient",
    "l1_coefficient_warmup_steps",
    "lp",
    "seed",
    "top_k",
    "tp_size",
    "use_batch_norm_mse",
    "use_ghost_grads",
];

/// Contents of `hyperparams.json`.
#[derive(Debug, PartialEq)]
struct Description {
    /// Encoded hook.
    source: String,
    /// Reconstructed or predicted hook.
    target: String,
    /// Channels.
    width: usize,
    /// Dictionary size.
    features: usize,
    /// Threshold `θ` in units of contribution length.
    threshold: f64,
    /// Input scale `s_in`.
    input_scale: f64,
    /// Output scale `s_out`.
    output_scale: f64,
    /// Dtype in which the reference computes.
    dtype: Option<TensorDType>,
}

/// Reads `hyperparams.json`.
fn parse(mut settings: Settings) -> Result<Description> {
    settings.require_flag("use_decoder_bias", true, "a decoder bias is expected")?;
    settings.require_flag(
        "apply_decoder_bias_to_pre_encoder",
        false,
        "no published dictionary subtracts it, so the scaling of this case is not verified",
    )?;
    settings.require_flag("use_glu_encoder", false, "gated linear encoders")?;
    settings.require_flag(
        "sparsity_include_decoder_norm",
        true,
        "the threshold would have other units",
    )?;
    let threshold = settings.number("jump_relu_threshold")?;
    let threshold = settings.require("jump_relu_threshold", threshold)?;
    let activation = settings.text("act_fn")?;
    let activation = settings.require("act_fn", activation)?;
    // The reference turns a trained TopK into a JumpReLU if it has a threshold.
    let known = match activation.as_str() {
        "jumprelu" => threshold >= 0.0,
        "topk" => threshold > 0.0,
        _ => false,
    };
    if !known {
        return Err(settings.error(
            "act_fn",
            format!("`{activation}` with threshold {threshold} is not supported; published dictionaries use `jumprelu` with a nonnegative one"),
        ));
    }
    let normalization = settings.text("norm_activation")?;
    let normalization = settings.require("norm_activation", normalization)?;
    if normalization != "dataset-wise" {
        return Err(settings.error(
            "norm_activation",
            format!("is `{normalization}`; only `dataset-wise` is supported"),
        ));
    }
    let width = settings.count("d_model")?;
    let width = settings.require("d_model", width)?;
    let averages = settings.object("dataset_average_activation_norm")?;
    let mut averages = settings.require("dataset_average_activation_norm", averages)?;
    let mut scale = |side: &str| {
        let average = averages.number(side)?;
        let average = averages.require(side, average)?;
        if !average.is_finite() || average <= 0.0 {
            return Err(averages.error(
                side,
                format!("must be finite and positive, found {average}"),
            ));
        }
        Ok((width as f64).sqrt() / average)
    };
    let (input_scale, output_scale) = (scale("in")?, scale("out")?);
    averages.finish(&[])?;
    let source = settings.text("hook_point_in")?;
    let source = settings.require("hook_point_in", source)?;
    let target = settings.text("hook_point_out")?;
    let target = target.unwrap_or_else(|| source.clone());
    let features = settings.count("d_sae")?;
    let description = Description {
        source,
        target,
        width,
        features: settings.require("d_sae", features)?,
        threshold,
        input_scale,
        output_scale,
        dtype: settings.dtype("dtype")?,
    };
    settings.finish(INERT)?;
    Ok(description)
}

/// Name of the model in the optional `lm_config.json`.
fn model_name(folder: &Path) -> Result<Option<String>> {
    let path = folder.join("lm_config.json");
    if !path.is_file() {
        return Ok(None);
    }
    Settings::read(&path)?.text("model_name")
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
    let description = parse(settings)?;
    let name = WEIGHTS
        .into_iter()
        .find(|name| folder.join(name).is_file())
        .ok_or_else(|| {
            artifact(
                folder,
                format!("none of the tensor files {WEIGHTS:?} exists"),
            )
        })?;
    let file = TensorFile::safetensors(folder, name, &options.limits)?;
    let mut names = Assignment::default();
    names.transpose("encoder.weight", "encoder.weight");
    names.copy("encoder.bias", "encoder.bias");
    names.transpose("decoder.weight", "decoder.weight");
    names.copy("decoder.bias", "decoder.bias");
    let input = InputPolicy {
        center_channels: options.center_channels.unwrap_or(false),
        ..InputPolicy::default()
    };
    let Description {
        width, features, ..
    } = description;
    let activation = FeatureActivation::jump_relu();
    let transcoder = description.source != description.target;
    let shape = if transcoder {
        Shape::Transcoder(TranscoderConfig {
            input,
            ..TranscoderConfig::new(width, features, activation)
        })
    } else {
        Shape::Autoencoder(SparseAutoencoderConfig {
            width,
            features,
            activation,
            input,
        })
    };
    let dtype = match (options.dtype, description.dtype) {
        (DTypePolicy::Auto, Some(dtype)) => DTypePolicy::Cast(dtype),
        (chosen, _) => chosen,
    };
    let (dictionary, _) = build::<B>(
        shape,
        vec![(file, names)],
        Some("encoder.threshold"),
        dtype,
        options,
        device,
    )?;
    let dictionary = dictionary.fold(|halves| {
        let scaled = fold::scales(halves, description.input_scale, description.output_scale);
        fold::threshold(fold::decoder_norms(scaled), |threshold| {
            threshold.full_like(description.threshold)
        })
    });
    Ok(PublishedDictionary {
        dictionary,
        model: model_name(folder)?,
        settings: all,
        source: Site::new(description.source.parse()),
        target: transcoder.then(|| Site::new(description.target.parse())),
    })
}

#[cfg(test)]
#[path = "llama_scope_tests.rs"]
mod tests;
