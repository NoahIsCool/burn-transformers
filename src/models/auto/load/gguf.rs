//! Automatic loading of a model from GGUF.
//!
//! A GGUF model is self-contained: besides the weights it states the
//! configuration, defaults for sampling, and the tokenizer. An automatic load
//! therefore takes all of them from the file. A `config.json` or
//! `generation_config.json` next to it is ignored, because repositories of
//! converted models often contain only fragments of them. A `tokenizer.json`
//! is used if it has the tokens of the file; see `LocalTokenizer::from_gguf`.
//!
//! [`GgufSelection::find`] decides whether a call names a GGUF model. If so,
//! the shared pipeline runs with [`ArtifactSelection::Gguf`], and reads what it
//! would take from separate files through this module.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use serde_json::{Map, Number, Value, json};

use super::CheckpointDefaults;
#[cfg(feature = "tokenizers")]
use crate::checkpoint::gguf::Vocabulary;
use crate::{
    AutoLoadOptions, Error, ModelTokenizer, Result,
    checkpoint::{
        ArtifactSelection, automatic_gguf,
        gguf::{
            GgufError, GgufImport, GgufModel, GgufValue, is_gguf_name, locate, shortest_decimal,
        },
    },
};

/// A GGUF model that an automatic load was asked for.
pub(super) struct GgufSelection {
    /// Canonical folder that contains the model.
    pub(super) root: PathBuf,
    /// Text of the configuration that the model states.
    pub(super) config: String,
    /// The caller's options with the model selected as the checkpoint.
    pub(super) options: AutoLoadOptions,
}

impl GgufSelection {
    /// Finds the GGUF model that `path` and `options` name, if they name one.
    ///
    /// They do when the options select a GGUF file in the folder `path`, when
    /// `path` is a file whose name ends in `.gguf`, or when it is a folder
    /// without SafeTensors files that contains exactly one GGUF model.
    pub(super) fn find(path: &Path, options: &AutoLoadOptions) -> Result<Option<Self>> {
        let (root, name) = match &options.checkpoint.artifact {
            ArtifactSelection::Gguf(name) => {
                let root = fs::canonicalize(path).map_err(|source| Error::io(path, source))?;
                (root, name.clone())
            }
            ArtifactSelection::Auto if is_gguf_file(path) => locate(path)?,
            ArtifactSelection::Auto if path.is_dir() => {
                let root = fs::canonicalize(path).map_err(|source| Error::io(path, source))?;
                match automatic_gguf(&root)? {
                    Some(name) => (root, name),
                    None => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        let limits = &options.checkpoint.limits;
        let model = GgufModel::open_in(&root, &name, limits)?;
        let config = GgufImport::new(&model, limits)?.config_json().to_owned();
        let mut options = options.clone();
        options.checkpoint.artifact = ArtifactSelection::Gguf(name);
        Ok(Some(Self {
            root,
            config,
            options,
        }))
    }
}

/// Whether a path names a GGUF file, which a model folder does not.
pub(super) fn is_gguf_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(is_gguf_name)
        && !path.is_dir()
}

/// Opens the GGUF model that the options select, if they select one.
pub(super) fn selected_model(root: &Path, options: &AutoLoadOptions) -> Result<Option<GgufModel>> {
    let ArtifactSelection::Gguf(name) = &options.checkpoint.artifact else {
        return Ok(None);
    };
    let model = GgufModel::open_in(root, name, &options.checkpoint.limits)?;
    Ok(Some(model))
}

/// Opens the tokenizer of a model if it has one and the caller wants it.
///
/// A tokenizer that cannot be rebuilt is an error, because a caller who gets
/// none could not tell why.
#[cfg(feature = "tokenizers")]
pub(super) fn load_tokenizer(model: &GgufModel, enabled: bool) -> Result<Option<ModelTokenizer>> {
    if !enabled || Vocabulary::read(model)?.is_none() {
        return Ok(None);
    }
    ModelTokenizer::from_gguf(model).map(Some)
}

/// Feature-disabled builds have no tokenizer to open.
#[cfg(not(feature = "tokenizers"))]
pub(super) fn load_tokenizer(_model: &GgufModel, _enabled: bool) -> Result<Option<ModelTokenizer>> {
    Ok(None)
}

/// Prefix of the entries that hold defaults for sampling.
const SAMPLING: &str = "general.sampling.";

/// Settings of the format with a counterpart in `generation_config.json`.
///
/// The third column says whether the setting makes llama.cpp sample from a
/// modified distribution, which Hugging Face does only with `do_sample`.
const APPLIED: [(&str, &str, bool); 5] = [
    ("temp", "temperature", true),
    ("top_k", "top_k", true),
    ("top_p", "top_p", true),
    ("min_p", "min_p", true),
    ("penalty_repeat", "repetition_penalty", false),
];

/// Tokens that generation never chooses, which the converter copies as well.
const SUPPRESSED: &str = "tokenizer.ggml.suppress_tokens";

/// Applied settings for which llama.cpp reads a negative number like zero,
/// which switches the sampler off.
const OFF_BELOW_ZERO: [&str; 2] = ["top_k", "min_p"];

/// Settings whose zero switches a sampler off that does not exist here.
const OFF_AT_ZERO: [&str; 2] = ["xtc_probability", "mirostat"];

/// Reads the defaults for sampling.
///
/// The converter copies them from `generation_config.json` but does not record
/// `do_sample`. llama.cpp always samples, so that a file with a temperature or
/// a warper means sampling, except for a temperature of zero.
///
/// # Errors
///
/// Returns an error if a setting that is applied is not a finite number.
/// Settings that cannot be applied are reported with the defaults instead.
pub(super) fn generation_defaults(model: &GgufModel) -> Result<CheckpointDefaults> {
    let mut config = Map::new();
    let mut unsupported = BTreeMap::new();
    let mut samples = false;
    for (key, stored) in model.metadata().iter() {
        let Some(setting) = key.strip_prefix(SAMPLING) else {
            continue;
        };
        let value = json_value(stored);
        match APPLIED.iter().find(|(name, ..)| *name == setting) {
            Some(&(_, name, warps)) => {
                let number = value.as_f64().ok_or_else(|| {
                    model.error(GgufError::InvalidMetadata {
                        key: key.to_owned(),
                        reason: format!("sampling needs a finite number, but this is {stored:?}"),
                    })
                })?;
                let off = number < 0.0 && OFF_BELOW_ZERO.contains(&setting);
                config.insert(name.into(), if off { json!(0) } else { value });
                samples |= warps;
            }
            None if OFF_AT_ZERO.contains(&setting) && value.as_f64() == Some(0.0) => {}
            None => {
                unsupported.insert(key.to_owned(), value);
            }
        }
    }
    if let Some(tokens) = model.metadata().get(SUPPRESSED) {
        config.insert("suppress_tokens".into(), json_value(tokens));
    }
    let temperature = config.get("temperature").and_then(Value::as_f64);
    if temperature.is_some_and(|temperature| temperature <= 0.0) {
        samples = false;
    }
    config.insert("do_sample".into(), json!(samples));
    let config = serde_json::from_value(Value::Object(config))
        .map_err(|source| Error::json(model.files()[0].path(), source))?;
    Ok(CheckpointDefaults {
        config,
        unsupported,
    })
}

/// Converts a metadata value to JSON.
///
/// F32 numbers become the shortest decimal that denotes them, which is what
/// the original file states. JSON has no form for numbers that are not finite
/// and for text that is not UTF-8, which turn into their description.
fn json_value(value: &GgufValue) -> Value {
    let decimal = match value {
        GgufValue::F32(number) => Some(shortest_decimal(*number)),
        _ => value.as_f64(),
    };
    if let Some(flag) = value.as_bool() {
        json!(flag)
    } else if let Some(number) = value.as_u64() {
        json!(number)
    } else if let Some(number) = value.as_i64() {
        json!(number)
    } else if let Some(number) = decimal.and_then(Number::from_f64) {
        Value::Number(number)
    } else if let Some(text) = value.as_str() {
        json!(text)
    } else if let Some(array) = value.as_array() {
        array.iter().map(|value| json_value(&value)).collect()
    } else {
        json!(format!("{value:?}"))
    }
}

#[cfg(test)]
#[path = "gguf_tests.rs"]
mod tests;
