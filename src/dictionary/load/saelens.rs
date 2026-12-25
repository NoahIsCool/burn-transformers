//! SAELens folders: `cfg.json` and `sae_weights.safetensors`.
//!
//! Reference: `decoderesearch/SAELens` commit
//! `a8a5e60999d8bb702c5d4b6aa4c32ae12330b356` (version 6.59.1), files
//! `sae_lens/saes/*.py` and `sae_lens/loading/pretrained_sae_loaders.py`, and
//! for the fine-tuning factor its implementation before version 6, kept under
//! `tests/_comparison/sae_lens_old`.
//!
//! There are two layouts of the configuration. Since version 6 it holds only
//! what the architecture needs, with everything else under `metadata`.
//! Earlier versions wrote the settings of the whole training run side by side
//! and spelled several of them differently. [`parse`] reads both into one
//! [`Description`].
//!
//! The reference ignores settings it does not know, falls back to ReLU for
//! activation functions it no longer implements, and only warns when an input
//! scale is missing. All three would silently compute something else than the
//! dictionary that was trained, so they are errors here.
//!
//! # Processed models
//!
//! TransformerLens can rewrite a model's weights without changing its output,
//! and some of its activations then differ from those of the original model.
//! SAELens before version 3.19.2 loaded models with the first three rows
//! turned on, and few files say so.
//!
//! | argument | effect on activations that dictionaries read |
//! | --- | --- |
//! | `center_writing_weights` | removes the channel mean of all that is written into the residual stream, in models with LayerNorm |
//! | `fold_value_biases` | removes the value biases from the head outputs |
//! | `fold_ln` | removes the learned scale from the input of the MLP module |
//! | `refactor_factored_attn_matrices` | expresses the head outputs in another basis |
//!
//! The first can be reproduced ([`InputPolicy::center_channels`]), so the
//! caller is asked. For the others a dictionary has no equal activation here
//! ([`site`]).

use std::path::Path;

use burn::tensor::{Tensor, backend::Backend};
use serde_json::Value;

use crate::{
    Error, Result,
    checkpoint::{DTypePolicy, TensorDType},
};

use super::super::{
    config::{
        FeatureActivation, InputNormalization, InputPolicy, SparseAutoencoderConfig,
        TranscoderConfig,
    },
    published::{ModuleSide, PublishedSite},
};
use super::{
    DictionaryLoadOptions, PublishedDictionary, Shape, Site, build, fold, folder_file,
    settings::{Settings, artifact},
    weights::{Assignment, TensorFile},
};

/// Configuration file.
const CONFIG: &str = "cfg.json";
/// Tensor file.
pub(super) const WEIGHTS: &str = "sae_weights.safetensors";

/// Settings of old training runs that do not change what a trained dictionary computes.
const OLD_INERT: &[&str] = &[
    "act_store_device",
    "adam_beta1",
    "adam_beta2",
    "autocast",
    "autocast_lm",
    "aux_coefficient",
    "b_dec_init_method",
    "cached_activations_path",
    "checkpoint_path",
    "compile_llm",
    "compile_sae",
    "context_size",
    "dataset_path",
    "dataset_trust_remote_code",
    "dead_feature_estimation_method",
    "dead_feature_threshold",
    "dead_feature_window",
    "decoder_heuristic_init",
    "decoder_heuristic_init_norm",
    "decoder_orthogonal_init",
    "device",
    "eval_batch_size_prompts",
    "eval_every_n_wandb_logs",
    "exclude_special_tokens",
    "expansion_factor",
    "feature_reinit_scale",
    "feature_sampling_method",
    "feature_sampling_window",
    "finetuning_method",
    "finetuning_tokens",
    "from_pretrained_path",
    "hook_eval",
    "hook_layer",
    "hook_point_eval",
    "hook_point_layer",
    "include_bdec_loss",
    "include_matryoshka_inner_l1_loss",
    "init_encoder_as_decoder_transpose",
    "is_dataset_tokenized",
    "jumprelu_bandwidth",
    "jumprelu_init_threshold",
    "l1_coefficient",
    "l1_warm_up_steps",
    "llm_compilation_mode",
    "log_activations_store_to_wandb",
    "log_optimizer_state_to_wandb",
    "log_to_wandb",
    "lp_norm",
    "lr",
    "lr_decay_steps",
    "lr_end",
    "lr_scheduler_name",
    "lr_warm_up_steps",
    "matryoshka_inner_l1_loss_multipliers",
    "matryoshka_inner_loss_multipliers",
    "matryoshka_reconstruction_l2_power",
    "matryoshka_reconstruction_loss",
    "matryoshka_steps",
    "model_class_name",
    "model_kwargs",
    "mse_loss_normalization",
    "n_batches_in_buffer",
    "n_checkpoints",
    "n_eval_batches",
    "n_eval_seqs",
    "n_restart_cycles",
    "neuronpedia_id",
    "noise_scale",
    "normalize_losses_by_num_matryoshka_steps",
    "normalize_reconstruction_losses_by_d_in",
    "normalize_sae_decoder",
    "outer_loss_multiplier",
    "per_stage_k",
    "per_stage_l1_warmup_steps",
    "per_stage_snap_start_step",
    "prepend_bos",
    "recalculate_scale_every_n_steps",
    "resample_batches",
    "resume",
    "run_name",
    "sae_compilation_mode",
    "scale_snap_for_full_stage",
    "scale_snap_loss_factor",
    "scale_sparsity_penalty_by_decoder_norm",
    "seed",
    "seqpos_slice",
    "skip_outer_loss",
    "snap_duration_steps",
    "snap_reconstruction_loss",
    "snap_start_step",
    "snapshot_checkpoint_path",
    "snapshot_path",
    "source_repo",
    "stage_duration_steps",
    "staged_training",
    "store_batch_size",
    "store_batch_size_prompts",
    "streaming",
    "tokens_per_buffer",
    "total_training_tokens",
    "train_batch_size",
    "train_batch_size_tokens",
    "training_condition",
    "training_notes",
    "training_tokens",
    "use_cached_activations",
    "use_delta_loss",
    "use_ghost_grads",
    "use_matryoshka_aux_loss",
    "verbose",
    "wandb_entity",
    "wandb_id",
    "wandb_log_frequency",
    "wandb_project",
];

/// The same for the layout since version 6, whose training checkpoints add the loss settings.
const INERT: &[&str] = &[
    "aux_loss_coefficient",
    "decoder_init_norm",
    "device",
    "jumprelu_bandwidth",
    "jumprelu_init_threshold",
    "jumprelu_sparsity_loss_mode",
    "jumprelu_ste_to_input",
    "jumprelu_tanh_scale",
    "l0_coefficient",
    "l0_warm_up_steps",
    "l1_coefficient",
    "l1_warm_up_steps",
    "lp_norm",
    "matryoshka_widths",
    "pre_act_loss_coefficient",
    "target_l0",
    "topk_threshold_lr",
    "use_matryoshka_aux_loss",
    "use_sparse_activations",
];

/// Arguments for loading the model that change none of its activations, except by rounding.
///
/// Those that select other weights, such as `revision` and `checkpoint_index`,
/// are missing on purpose: the model's name alone would then be misleading.
const MODEL_ARGUMENTS: &[&str] = &[
    "attn_implementation",
    "cache_dir",
    "center_unembed",
    "default_padding_side",
    "default_prepend_bos",
    "device",
    "device_map",
    "dtype",
    "first_n_layers",
    "local_files_only",
    "low_cpu_mem_usage",
    "move_to_device",
    "n_devices",
    "torch_dtype",
    "trust_remote_code",
];

/// First version that loads models unprocessed unless told otherwise.
///
/// Before, `sae_lens/load_model.py` called `HookedTransformer.from_pretrained`,
/// and since then `HookedTransformer.from_pretrained_no_processing`.
const UNPROCESSED: [u32; 3] = [3, 19, 2];

/// Encoder rule, as far as it decides which tensors are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    /// `W_enc`, `b_enc`.
    Relu,
    /// The same.
    TopK(
        /// Features per token, `k`.
        usize,
    ),
    /// The same, with the scalar `topk_threshold` of a training checkpoint.
    BatchTopK(
        /// Mean number of features per token during training, `k`.
        usize,
    ),
    /// Adds `threshold`, or `log_threshold` in older checkpoints.
    JumpRelu,
    /// `W_enc`, `b_gate`, `r_mag`, `b_mag`.
    Gated,
}

/// Rescaling of the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rescaling {
    /// Computed from each token.
    PerToken(
        /// The rule, which may leave the token as it is.
        InputNormalization,
    ),
    /// One factor for the whole dataset, which the file does not contain.
    Dataset,
}

/// Whether the encoded activation lacks its channel mean, because the model's writing weights were
/// centered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Centering {
    /// The file denies it, or it makes no difference to the dictionary.
    No,
    /// The file requests it, or may come from a version that did it by default.
    Possible,
    /// The writing weights do not reach this activation.
    Elsewhere,
}

/// What a configuration says about the computation and its place in the model.
#[derive(Debug)]
struct Description {
    /// Encoder rule.
    rule: Rule,
    /// Input channels.
    width: usize,
    /// Features.
    features: usize,
    /// Output channels and presence of a skip connection of a transcoder.
    transcoder: Option<(usize, bool)>,
    /// Whether `b_dec` is subtracted from the input.
    subtract_decoder_bias: bool,
    /// Rescaling of the input.
    rescaling: Rescaling,
    /// Whether activations are multiplied by decoder norms before they are ranked.
    ranks_by_norm: bool,
    /// Whether the feature factors of a fine-tuning run apply.
    finetuned: bool,
    /// Dtype to which the reference casts all tensors, F32 by default.
    dtype: TensorDType,
    /// Model on which the dictionary was trained.
    model: Option<String>,
    /// What is known about the channel mean of the encoded activation.
    centering: Centering,
    /// Encoded activation.
    source: Site,
    /// Predicted activation of a transcoder.
    target: Option<Site>,
}

/// Loads one dictionary.
pub(super) fn load<B: Backend>(
    folder: &Path,
    options: &DictionaryLoadOptions,
    device: &B::Device,
) -> Result<PublishedDictionary<B>> {
    let settings = Settings::read(&folder_file(folder, CONFIG)?)?;
    let all = settings.values().clone();
    let description = parse(settings)?;
    let file = TensorFile::safetensors(folder, WEIGHTS, &options.limits)?;
    let dtype = match options.dtype {
        DTypePolicy::Auto => DTypePolicy::Cast(description.dtype),
        chosen => chosen,
    };
    let policy = description.policy(options)?;
    let scale = description.scale(options)?;
    let shape = description.shape(policy);

    let mut names = Assignment::default();
    names.copy("W_enc", "encoder.weight");
    names.copy("W_dec", "decoder.weight");
    names.copy("b_dec", "decoder.bias");
    let mut computed = None;
    // Older checkpoints store ln θ instead of θ.
    let logarithmic = description.rule == Rule::JumpRelu && file.contains("log_threshold");
    match description.rule {
        Rule::Gated => {
            names.copy("b_gate", "encoder.bias");
            names.copy("r_mag", "encoder.magnitude_scale");
            names.copy("b_mag", "encoder.magnitude_bias");
        }
        Rule::JumpRelu if logarithmic => {
            names.copy("b_enc", "encoder.bias");
            names.copy("log_threshold", "encoder.threshold");
        }
        Rule::JumpRelu => {
            names.copy("b_enc", "encoder.bias");
            names.copy("threshold", "encoder.threshold");
        }
        Rule::BatchTopK(_) => {
            names.copy("b_enc", "encoder.bias");
            names.read("topk_threshold", []);
            computed = Some("encoder.threshold");
        }
        Rule::Relu | Rule::TopK(_) => names.copy("b_enc", "encoder.bias"),
    }
    if matches!(description.transcoder, Some((_, true))) {
        names.transpose("W_skip", "skip");
    }
    if file.contains("scaling_factor") {
        names.read("scaling_factor", [description.features]);
    }

    let (mut dictionary, mut host) =
        build::<B>(shape, vec![(file, names)], computed, dtype, options, device)?;
    if let Some(factors) = host.take("scaling_factor") {
        // Files of some versions store ones that no run fitted.
        let fitted = factors.iter().any(|factor| (factor - 1.0).abs() > 1e-5);
        if fitted && !description.finetuned {
            return Err(artifact(
                &folder.join(WEIGHTS),
                "`scaling_factor` is not one, although `finetuning_scaling_factor` is not set in the configuration; it is unclear which of the two is meant",
            ));
        }
        if fitted {
            dictionary = dictionary.fold(|halves| fold::feature_factors(halves, &factors));
        }
    }
    if let Some(scale) = scale {
        dictionary = dictionary.fold(|halves| fold::input_scale(halves, scale));
    }
    if description.ranks_by_norm {
        dictionary = dictionary.fold(fold::decoder_norms);
    }
    if logarithmic {
        dictionary = dictionary.fold(|halves| fold::threshold(halves, Tensor::exp));
    }
    let threshold = host.take("topk_threshold");
    if let Some(threshold) = threshold.and_then(|values| values.first().copied()) {
        if !threshold.is_finite() {
            return Err(artifact(
                &folder.join(WEIGHTS),
                format!("`topk_threshold` must be finite, found {threshold}"),
            ));
        }
        // The threshold is compared with activations times decoder norms,
        // which the folded input scale divided (SAELens issue 763).
        let divisor = match scale {
            Some(scale) if description.ranks_by_norm => scale,
            _ => 1.0,
        };
        dictionary =
            dictionary.fold(|halves| fold::constant_threshold(halves, threshold / divisor));
    }
    Ok(PublishedDictionary {
        dictionary,
        model: description.model,
        settings: all,
        source: description.source,
        target: description.target,
    })
}

impl Description {
    /// Processing of the input before the encoder.
    fn policy(&self, options: &DictionaryLoadOptions) -> Result<InputPolicy> {
        let field = "dictionary.load.center_channels";
        let center_channels = match (self.centering, options.center_channels) {
            (Centering::Possible, None) => {
                return Err(Error::configuration(
                    field,
                    "the dictionary was, or may have been, trained on a model loaded with `center_writing_weights`, the default of SAELens before version 3.19.2. Set the option to `true` for a model with LayerNorm (GPT-2, Pythia), and to `false` for RMS normalization, where TransformerLens does not center, or if the publisher did not process the model",
                ));
            }
            (Centering::Elsewhere, Some(true)) => {
                return Err(Error::configuration(
                    field,
                    "centering a model's writing weights does not change the activation that this dictionary reads; leave the option unset",
                ));
            }
            (_, choice) => choice.unwrap_or(false),
        };
        Ok(InputPolicy {
            center_channels,
            normalization: match self.rescaling {
                Rescaling::PerToken(normalization) => normalization,
                Rescaling::Dataset => InputNormalization::None,
            },
            subtract_decoder_bias: self.subtract_decoder_bias,
        })
    }

    /// Input scale to fold into the weights.
    fn scale(&self, options: &DictionaryLoadOptions) -> Result<Option<f64>> {
        let field = "dictionary.load.input_scale";
        match (self.rescaling, options.input_scale) {
            (Rescaling::Dataset, None) => Err(Error::configuration(
                field,
                "the dictionary was trained on activations multiplied by one constant (`expected_average_only_in`), which its files do not contain. Pass √d divided by the mean Euclidean norm of the activations, or `norm_scaling_factor` from SAELens' `pretrained_saes.yaml`",
            )),
            (Rescaling::Dataset, Some(scale)) if !scale.is_finite() || scale <= 0.0 => Err(
                Error::configuration(field, format!("must be finite and positive, found {scale}")),
            ),
            (Rescaling::PerToken(_), Some(_)) => Err(Error::configuration(
                field,
                "the dictionary was not trained with `expected_average_only_in`, so its input must not be scaled",
            )),
            (_, scale) => Ok(scale),
        }
    }

    /// Module configuration.
    fn shape(&self, input: InputPolicy) -> Shape {
        let activation = match self.rule {
            Rule::Relu => FeatureActivation::Relu,
            Rule::TopK(k) => FeatureActivation::TopK { k },
            Rule::BatchTopK(k) => FeatureActivation::BatchTopK { k },
            Rule::JumpRelu => FeatureActivation::jump_relu(),
            Rule::Gated => FeatureActivation::Gated,
        };
        match self.transcoder {
            None => Shape::Autoencoder(SparseAutoencoderConfig {
                width: self.width,
                features: self.features,
                activation,
                input,
            }),
            Some((output_width, skip)) => Shape::Transcoder(TranscoderConfig {
                input_width: self.width,
                output_width,
                features: self.features,
                activation,
                input,
                skip,
            }),
        }
    }
}

// Configuration.

/// Reads a configuration of either layout.
fn parse(mut settings: Settings) -> Result<Description> {
    let mut metadata = settings.object("metadata")?;
    let mut version = settings.text("sae_lens_version")?;
    if let (None, Some(metadata)) = (&version, &mut metadata) {
        version = metadata.text("sae_lens_version")?;
    }
    if !is_old(&settings, version.as_deref())? {
        return parse_new(settings, metadata);
    }
    if metadata.is_some() {
        return Err(settings.error(
            "metadata",
            format!(
                "belongs to the layout of version 6, but `sae_lens_version` is {}; what it says would be lost",
                version.map_or("missing".to_owned(), |version| format!("`{version}`"))
            ),
        ));
    }
    parse_old(settings)
}

/// Whether a version wrote the old layout. Files without version are the oldest.
fn is_old(settings: &Settings, version: Option<&str>) -> Result<bool> {
    let Some(version) = version else {
        return Ok(true);
    };
    release(version)
        .map(|version| version < [6, 0, 0])
        .ok_or_else(|| {
            settings.error(
                "sae_lens_version",
                format!("`{version}` is not a version number"),
            )
        })
}

/// The numbers of a version such as `3.19.2` or `6.0.0rc1`, or `None` for other text.
fn release(version: &str) -> Option<[u32; 3]> {
    let mut numbers = [0; 3];
    for (number, part) in numbers.iter_mut().zip(version.split('.')) {
        let digits = part.find(|c: char| !c.is_ascii_digit());
        *number = part[..digits.unwrap_or(part.len())].parse().ok()?;
    }
    Some(numbers)
}

/// Reads the layout of versions before 6.
fn parse_old(mut settings: Settings) -> Result<Description> {
    for (older, key) in [
        ("hook_point", "hook_name"),
        ("hook_point_head_index", "hook_head_index"),
        ("activation_fn_str", "activation_fn"),
    ] {
        settings.rename(older, key)?;
    }
    let hook = settings.text("hook_name")?;
    let head = settings.count("hook_head_index")?;
    let activation = settings.text("activation_fn")?;
    let k = match settings.object("activation_fn_kwargs")? {
        Some(mut arguments) => {
            let k = arguments.count("k")?;
            arguments.finish(&[])?;
            k
        }
        None => None,
    };
    let architecture = settings.text("architecture")?;
    let architecture = architecture.as_deref().unwrap_or("standard");
    // Some exporters repeat the architecture as the activation function.
    let activation = match activation.as_deref().unwrap_or("relu") {
        "gated" if architecture == "gated" => "relu",
        "jumprelu" if architecture == "jumprelu" => "relu",
        other => other,
    };
    let rule = match (architecture, activation, k) {
        ("standard", "relu", None) => Rule::Relu,
        ("gated", "relu", None) => Rule::Gated,
        // Dictionaries trained with BatchTopK are published as JumpReLU with
        // thresholds, and some still mention the `k` of their training.
        ("jumprelu", "relu", _) => Rule::JumpRelu,
        ("standard" | "topk", "topk", Some(k)) => Rule::TopK(k),
        ("standard" | "topk", "topk", None) => {
            return Err(settings.error("activation_fn_kwargs", "does not contain the `k` of TopK"));
        }
        ("standard" | "gated" | "jumprelu", "tanh-relu", _) => {
            return Err(settings.error(
                "activation_fn",
                "is `tanh-relu`, tanh(max(h, 0)), which is not supported",
            ));
        }
        (architecture, activation, _) => {
            return Err(settings.error(
                "architecture",
                format!(
                    "`{architecture}` with activation function `{activation}` and `k` {k:?} is unknown or contradictory"
                ),
            ));
        }
    };
    let rescaling = match settings.value("normalize_activations") {
        // The first versions wrote a Boolean.
        Some(Value::Bool(true)) => Rescaling::Dataset,
        None | Some(Value::Bool(false)) => Rescaling::PerToken(InputNormalization::None),
        Some(Value::String(name)) => rescaling(&settings, Some(&name))?,
        Some(other) => {
            return Err(settings.error(
                "normalize_activations",
                format!("must be a name or a Boolean, found `{other}`"),
            ));
        }
    };
    let heads = hook.as_deref().is_some_and(|hook| hook.contains("hook_z"));
    let reshape = settings.text("reshape_activations")?;
    let reshape = reshape.unwrap_or_else(|| if heads { "hook_z" } else { "none" }.to_owned());
    let processing = processing(&mut settings)?;
    let centering = centering(processing, hook.as_deref(), rescaling);
    let site = site(&settings, hook.as_deref(), head, &reshape, processing)?;
    let description = Description {
        rule,
        width: required_count(&mut settings, "d_in")?,
        features: required_count(&mut settings, "d_sae")?,
        transcoder: None,
        subtract_decoder_bias: settings.flag("apply_b_dec_to_input")?.unwrap_or(true),
        rescaling,
        ranks_by_norm: false,
        finetuned: settings.flag("finetuning_scaling_factor")?.unwrap_or(false),
        dtype: settings.dtype("dtype")?.unwrap_or(TensorDType::F32),
        model: settings.text("model_name")?,
        centering,
        source: site,
        target: None,
    };
    settings.finish(OLD_INERT)?;
    Ok(description)
}

/// Reads the layout since version 6.
fn parse_new(mut settings: Settings, metadata: Option<Settings>) -> Result<Description> {
    let architecture = settings.text("architecture")?;
    let architecture = settings.require("architecture", architecture)?;
    let (rule, skip) = match architecture.as_str() {
        "standard" => (Rule::Relu, None),
        "gated" => (Rule::Gated, None),
        "jumprelu" => (Rule::JumpRelu, None),
        "topk" => (Rule::TopK(required_count(&mut settings, "k")?), None),
        "batchtopk" | "matryoshka_batchtopk" => {
            (Rule::BatchTopK(required_count(&mut settings, "k")?), None)
        }
        "transcoder" => (Rule::Relu, Some(false)),
        "skip_transcoder" => (Rule::Relu, Some(true)),
        "jumprelu_transcoder" => (Rule::JumpRelu, Some(false)),
        "jumprelu_skip_transcoder" => (Rule::JumpRelu, Some(true)),
        "topk_transcoder" => (Rule::TopK(required_count(&mut settings, "k")?), Some(false)),
        "topk_skip_transcoder" => (Rule::TopK(required_count(&mut settings, "k")?), Some(true)),
        other => {
            return Err(settings.error(
                "architecture",
                format!(
                    "is `{other}`; supported are standard, gated, topk, batchtopk, matryoshka_batchtopk, jumprelu, and transcoders with ReLU, TopK, or JumpReLU"
                ),
            ));
        }
    };
    let ranked = matches!(rule, Rule::TopK(_) | Rule::BatchTopK(_));
    let ranks_by_norm = if ranked {
        settings.flag("rescale_acts_by_decoder_norm")?
    } else {
        None
    };
    // Its default differs between training and inference classes.
    let ranks_by_norm = match (rule, ranks_by_norm) {
        (Rule::BatchTopK(_), None) => settings.require("rescale_acts_by_decoder_norm", None)?,
        (_, value) => value.unwrap_or(false),
    };
    let transcoder = match skip {
        Some(skip) => Some((required_count(&mut settings, "d_out")?, skip)),
        None => None,
    };
    let subtracts = settings.flag("apply_b_dec_to_input")?;
    if transcoder.is_some() && subtracts != Some(false) {
        return Err(settings.error(
            "apply_b_dec_to_input",
            "must be `false` for a transcoder, whose decoder bias belongs to another activation",
        ));
    }
    let normalization = settings.text("normalize_activations")?;
    let rescaling = rescaling(&settings, normalization.as_deref())?;
    if transcoder.is_some() && rescaling == Rescaling::Dataset {
        return Err(settings.error(
            "normalize_activations",
            "is `expected_average_only_in`, for which the reference defines no scale of a transcoder's output",
        ));
    }
    let reshape = settings.text("reshape_activations")?;
    let reshape = reshape.as_deref().unwrap_or("none");
    if transcoder.is_some() && reshape != "none" {
        return Err(settings.error(
            "reshape_activations",
            "applies to autoencoders only; the reference ignores it for transcoders",
        ));
    }
    let mut place = metadata.unwrap_or_else(|| settings.empty("metadata"));
    let processing = processing(&mut place)?;
    let hook = place.text("hook_name")?;
    let centering = centering(processing, hook.as_deref(), rescaling);
    let head = place.count("hook_head_index")?;
    let source = site(&settings, hook.as_deref(), head, reshape, processing)?;
    let target = match transcoder {
        Some(_) => {
            let hook = place.text("hook_name_out")?;
            let head = place.count("hook_head_index_out")?;
            Some(site(&settings, hook.as_deref(), head, reshape, processing)?)
        }
        None => None,
    };
    let description = Description {
        rule,
        width: required_count(&mut settings, "d_in")?,
        features: required_count(&mut settings, "d_sae")?,
        transcoder,
        subtract_decoder_bias: subtracts.unwrap_or(true),
        rescaling,
        ranks_by_norm,
        finetuned: false,
        dtype: settings.dtype("dtype")?.unwrap_or(TensorDType::F32),
        // Publishers may add any note under `metadata`, so the rest is not checked.
        model: place.text("model_name")?,
        centering,
        source,
        target,
    };
    settings.finish(INERT)?;
    Ok(description)
}

/// Takes a positive or zero integer that must be present.
fn required_count(settings: &mut Settings, key: &str) -> Result<usize> {
    let value = settings.count(key)?;
    settings.require(key, value)
}

/// Meaning of a normalization name.
fn rescaling(settings: &Settings, name: Option<&str>) -> Result<Rescaling> {
    Ok(match name.unwrap_or("none") {
        "none" => Rescaling::PerToken(InputNormalization::None),
        "constant_norm_rescale" => Rescaling::PerToken(InputNormalization::ConstantNorm),
        "layer_norm" => Rescaling::PerToken(InputNormalization::LayerNorm),
        "expected_average_only_in" => Rescaling::Dataset,
        "covariance_whitening" => {
            return Err(settings.error(
                "normalize_activations",
                "is `covariance_whitening`, whose matrix is not in the files; use a checkpoint into which SAELens has folded it",
            ));
        }
        other => {
            return Err(settings.error("normalize_activations", format!("`{other}` is unknown")));
        }
    })
}

/// How TransformerLens rewrote the model's weights before activations were recorded.
///
/// Each field tells whether the file requests a step or leaves open whether
/// the version's default included it.
#[derive(Clone, Copy, Debug)]
struct Processing {
    /// `center_writing_weights`.
    centered: bool,
    /// `fold_value_biases`.
    folded_values: bool,
    /// `fold_ln`.
    folded_norms: bool,
    /// `refactor_factored_attn_matrices`, never a default.
    refactored: bool,
}

/// Takes the arguments with which the model was loaded.
///
/// The version that trained the dictionary decides about those that the file
/// leaves out. The version that wrote the file proves nothing: when SAELens
/// converts an older file, it records its own version, and `null` for the
/// unknown one that trained the dictionary.
fn processing(settings: &mut Settings) -> Result<Processing> {
    let default = settings
        .text("sae_lens_training_version")?
        .and_then(|version| release(&version))
        .is_none_or(|version| version < UNPROCESSED);
    let mut arguments = settings
        .object("model_from_pretrained_kwargs")?
        .unwrap_or_else(|| settings.empty("model_from_pretrained_kwargs"));
    let mut flag = |key, default| Ok::<_, Error>(arguments.flag(key)?.unwrap_or(default));
    let processing = Processing {
        centered: flag("center_writing_weights", default)?,
        folded_values: flag("fold_value_biases", default)?,
        folded_norms: flag("fold_ln", default)?,
        refactored: flag("refactor_factored_attn_matrices", false)?,
    };
    arguments.finish(MODEL_ARGUMENTS)?;
    Ok(processing)
}

/// What centered writing weights mean for the activation behind `hook`.
fn centering(processing: Processing, hook: Option<&str>, rescaling: Rescaling) -> Centering {
    let untouched = hook.is_some_and(|hook| {
        matches!(
            hook.parse::<PublishedSite>(),
            Ok(PublishedSite::AttentionHeads { .. }
                | PublishedSite::MlpNormalizedInput(_)
                | PublishedSite::MlpInput(_)
                | PublishedSite::MlpPreActivation(_)
                | PublishedSite::MlpActivation(_))
        )
    });
    if untouched {
        return Centering::Elsewhere;
    }
    // LayerNorm subtracts the mean itself and adds it back.
    let subtracted = rescaling == Rescaling::PerToken(InputNormalization::LayerNorm);
    if processing.centered && !subtracted && hook.is_none_or(is_transformer_lens_hook) {
        Centering::Possible
    } else {
        Centering::No
    }
}

/// Resolves a hook name.
///
/// The outer error is a contradiction inside the file. That a name is unknown
/// or has no equal activation is only an error once the site is needed.
fn site(
    settings: &Settings,
    hook: Option<&str>,
    head: Option<usize>,
    reshape: &str,
    processing: Processing,
) -> Result<Site> {
    let heads = hook.is_some_and(|hook| hook.ends_with("hook_z"));
    match reshape {
        "none" => {}
        "hook_z" if heads => {}
        "hook_z" => {
            return Err(settings.error(
                "reshape_activations",
                format!(
                    "is `hook_z`, but the dictionary belongs to `{}`",
                    hook.unwrap_or("?")
                ),
            ));
        }
        other => {
            return Err(settings.error("reshape_activations", format!("`{other}` is unknown")));
        }
    }
    let Some(hook) = hook else {
        return Ok(Site::unknown("the configuration does not name a hook"));
    };
    if heads && processing.refactored {
        return Ok(Site::unknown(
            "the dictionary was trained with `refactor_factored_attn_matrices`, so it reads the head outputs in another basis",
        ));
    }
    if heads && processing.folded_values {
        return Ok(Site::unknown(
            "the dictionary was, or may have been, trained on a model loaded with `fold_value_biases`, the default of SAELens before version 3.19.2, so the head outputs that it reads lack the value biases. For a model without them, attach the dictionary to `PublishedSite::AttentionHeads` yourself",
        ));
    }
    if hook.ends_with("mlp.hook_in") && processing.folded_norms {
        return Ok(Site::unknown(
            "the dictionary was, or may have been, trained on a model loaded with `fold_ln`, so it reads the MLP's input without the learned scale of its normalization",
        ));
    }
    if heads && reshape == "none" && head.is_none() {
        return Ok(Site::unknown(
            "the dictionary reads every attention head separately; select one with `PublishedSite::with_head`",
        ));
    }
    Ok(Site::new(named_activation(hook).and_then(|site| {
        head.map_or(Ok(site), |head| site.with_head(head))
    })))
}

/// The activation that a hook name means.
///
/// It is a TransformerLens hook, or for models loaded as
/// `AutoModelForCausalLM` the path of a Hugging Face module such as
/// `model.layers.11`, whose output is meant (`HookedProxyLM` in the
/// reference's `sae_lens/load_model.py`).
fn named_activation(hook: &str) -> Result<PublishedSite> {
    if is_transformer_lens_hook(hook) {
        hook.parse()
    } else {
        PublishedSite::from_module(hook, ModuleSide::Output)
    }
}

/// Whether a name is one of a hook, not of a module.
fn is_transformer_lens_hook(name: &str) -> bool {
    let last = name.rsplit('.').next().unwrap_or(name);
    last.starts_with("hook_")
}

#[cfg(test)]
#[path = "saelens_tests.rs"]
mod tests;
