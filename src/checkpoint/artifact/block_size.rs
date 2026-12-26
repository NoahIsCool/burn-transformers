//! How large the blocks are that share one scale in the FP8 matrices of a checkpoint.
//!
//! An FP8 matrix is stored as codes and a grid of scales, one for each block of `a × b`
//! codes. The two shapes alone do not determine `a` and `b`: a grid with two rows fits any
//! `a` from half the number of rows up to one less than it. Checkpoints state the size in
//! `config.json`:
//!
//! ```json
//! "quantization_config": { "quant_method": "fp8", "weight_block_size": [128, 128] }
//! ```
//!
//! `null` means that each matrix has one scale. A checkpoint that states nothing has
//! blocks of 128 × 128, the size that Transformers' `FineGrainedFP8Config` assumes and that
//! every FP8 checkpoint seen so far uses.
//!
//! The configuration of a multimodal model has that of its language model inside, as
//! `text_config`. All published FP8 checkpoints of such models state the size at the top
//! level. Transformers takes the settings from `text_config` when it loads only the language
//! model, so a size is also accepted there. If both places state one, they must agree.
//!
//! The dtype of the stored tensors decides whether there is anything to decode, so the file
//! is read only if some tensor is stored as `F8_E4M3`. A size that does not belong to the
//! checkpoint shows when a load is planned, since the grid of every matrix must then have
//! `ceil(rows / a) × ceil(columns / b)` scales.

use std::{
    collections::BTreeMap,
    fmt,
    io::ErrorKind,
    marker::PhantomData,
    path::{Path, PathBuf},
};

use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor, value::MapAccessDeserializer},
};
use serde_json::Value;

use super::{
    CheckpointError, Result, TensorDType, TensorInventory, classify_json_error, resolve_local_file,
};
use crate::{
    checkpoint::containment::read_resolved,
    models::config::{local::MAX_CONFIG_BYTES, normalize_positive_infinity},
};

/// Name of the file that states the size.
const CONFIG_FILE: &str = "config.json";
/// What the file is called in diagnostics.
const CONFIG_KIND: &str = "model configuration";
/// Path of the setting inside the file.
const SETTING: &str = "quantization_config.weight_block_size";
/// Path of the setting for the language model inside a multimodal model.
const TEXT_SETTING: &str = "text_config.quantization_config.weight_block_size";
/// Rows and columns of a block where no file states them.
const DEFAULT_SIZE: [u64; 2] = [128, 128];
/// Characters of a refused value that a diagnostic repeats.
const SHOWN_CHARACTERS: usize = 80;

/// Size of the blocks that share one scale in the FP8 matrices of a checkpoint.
///
/// A checkpoint has one size for all of its matrices, `weight_block_size` in the
/// `quantization_config` of `config.json` or of its `text_config`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fp8BlockSize {
    /// Rows and columns of a block, or `None` if every matrix has a single scale.
    pub size: Option<[u64; 2]>,
    /// Root-relative path of the file that states the size.
    ///
    /// `None` stands for the usual size of 128 × 128, which applies if no file states one.
    pub declared_in: Option<String>,
}

impl fmt::Display for Fp8BlockSize {
    /// Names the size and its origin, as in "blocks of 128 x 128, stated by `config.json`".
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&describe(self.size))?;
        match &self.declared_in {
            Some(file) => write!(formatter, ", stated by `{file}`"),
            None => write!(
                formatter,
                ", assumed because no {CONFIG_FILE} states {SETTING}"
            ),
        }
    }
}

/// Finds the block size of a checkpoint that stores FP8 matrices, and `None` for any other.
///
/// `artifact` is the root-relative path of the selected index or tensor file. The
/// `config.json` in its folder counts and, if that folder has none, the one in the root.
///
/// # Errors
///
/// The file must be a regular one that the checkpoint may use, at most 16 MiB long, and JSON
/// without repeated settings. [`CheckpointError::InvalidJson`] names a setting that is
/// neither `null` nor two positive integers, and two settings that contradict each other.
pub(super) fn fp8_block_size(
    root: &Path,
    artifact: &str,
    tensors: &BTreeMap<String, TensorInventory>,
) -> Result<Option<Fp8BlockSize>> {
    let fp8 = |tensor: &TensorInventory| tensor.dtype == TensorDType::F8_E4M3;
    if !tensors.values().any(fp8) {
        return Ok(None);
    }
    let beside = artifact
        .rsplit_once('/')
        .map(|(folder, _)| format!("{folder}/{CONFIG_FILE}"));
    for file in beside.into_iter().chain([CONFIG_FILE.to_owned()]) {
        if let Some(path) = find_config(root, &file)? {
            let stated = stated_size(&path)?;
            return Ok(Some(Fp8BlockSize {
                size: stated.unwrap_or(Some(DEFAULT_SIZE)),
                declared_in: stated.is_some().then_some(file),
            }));
        }
    }
    Ok(Some(Fp8BlockSize {
        size: Some(DEFAULT_SIZE),
        declared_in: None,
    }))
}

/// Resolves a configuration file that may be absent.
///
/// A link that leads nowhere counts as absent, as it does for the reader of the model's
/// configuration.
fn find_config(root: &Path, file: &str) -> Result<Option<PathBuf>> {
    match resolve_local_file(root, file, CONFIG_KIND) {
        Ok(path) => Ok(Some(path)),
        Err(CheckpointError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// The settings of a configuration file that concern FP8 matrices.
///
/// Serde refuses a repeated setting here, and skips every other one.
#[derive(Debug, Deserialize)]
struct RawConfig {
    /// Quantization settings; `null` counts as absent.
    #[serde(default)]
    quantization_config: Option<Settings<RawQuantization>>,
    /// Configuration of the language model, if the model is multimodal.
    #[serde(default)]
    text_config: Option<Settings<RawTextConfig>>,
}

/// The settings of a language model inside a multimodal model that concern FP8 matrices.
#[derive(Debug, Deserialize)]
struct RawTextConfig {
    /// Quantization settings; `null` counts as absent.
    #[serde(default)]
    quantization_config: Option<Settings<RawQuantization>>,
}

/// The part of the quantization settings that says how scales are shared.
#[derive(Debug, Deserialize)]
struct RawQuantization {
    /// The stated value, which may be `null`, or `None` if the setting is absent.
    #[serde(default, deserialize_with = "present")]
    weight_block_size: Option<Value>,
}

/// Settings that are written as a JSON object.
///
/// What Serde derives for a struct also reads an array, taking its elements as the fields
/// in their order. No configuration is written like that, so an array is an error here.
#[derive(Debug)]
struct Settings<T>(
    /// The settings that the object states.
    T,
);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Settings<T> {
    /// Reads an object, and refuses every other JSON value by its type.
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        /// Accepts the entries of an object and nothing else.
        struct ObjectOnly<T>(
            /// Carries the type of the settings without owning a value.
            PhantomData<fn() -> T>,
        );

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectOnly<T> {
            /// The settings read from the entries.
            type Value = Settings<T>;

            /// Names the expected value in Serde's errors.
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an object of settings")
            }

            /// Hands the entries to the derived code of `T`.
            fn visit_map<A>(self, entries: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                T::deserialize(MapAccessDeserializer::new(entries)).map(Settings)
            }
        }

        deserializer.deserialize_map(ObjectOnly(PhantomData))
    }
}

/// Keeps a `null` apart from an absent setting.
fn present<'de, D>(deserializer: D) -> std::result::Result<Option<Value>, D::Error>
where
    D: Deserializer<'de>,
{
    Value::deserialize(deserializer).map(Some)
}

/// Reads the size that a configuration file states.
///
/// The outer `None` means that it states none, the inner one that it states `null`.
fn stated_size(path: &Path) -> Result<Option<Option<[u64; 2]>>> {
    let bytes = read_resolved(path, MAX_CONFIG_BYTES)
        .map_err(|error| CheckpointError::io("read the model configuration", path, error))?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err(CheckpointError::LimitExceeded {
            kind: "model configuration byte",
            actual: bytes.len() as u64,
            limit: MAX_CONFIG_BYTES,
        });
    }
    let invalid = |message: String| CheckpointError::InvalidJson {
        kind: CONFIG_KIND,
        path: path.to_path_buf(),
        message,
    };
    let text = std::str::from_utf8(&bytes).map_err(|error| invalid(error.to_string()))?;
    // Some published configurations contain the bare literal `Infinity`, which is not JSON.
    let Settings(config): Settings<RawConfig> =
        serde_json::from_str(&normalize_positive_infinity(text))
            .map_err(|error| classify_json_error(CONFIG_KIND, path, error))?;
    let size = |setting: &str, quantization: Option<Settings<RawQuantization>>| {
        let Some(value) = quantization.and_then(|Settings(stated)| stated.weight_block_size) else {
            return Ok(None);
        };
        block_size(&value).map(Some).ok_or_else(|| {
            let shown: String = value.to_string().chars().take(SHOWN_CHARACTERS).collect();
            invalid(format!(
                "`{setting}` must be null or two positive integers, found {shown}"
            ))
        })
    };
    let whole = size(SETTING, config.quantization_config)?;
    let text = config
        .text_config
        .and_then(|Settings(text)| text.quantization_config);
    let text = size(TEXT_SETTING, text)?;
    match (whole, text) {
        (Some(whole), Some(text)) if whole != text => Err(invalid(format!(
            "`{SETTING}` states {}, but `{TEXT_SETTING}` states {}",
            describe(whole),
            describe(text)
        ))),
        _ => Ok(whole.or(text)),
    }
}

/// Describes a block size as a part of a sentence.
fn describe(size: Option<[u64; 2]>) -> String {
    match size {
        Some([rows, columns]) => format!("blocks of {rows} x {columns}"),
        None => "one scale for each matrix".into(),
    }
}

/// Reads `null` as a single scale and `[rows, columns]` as a block, and refuses the rest.
fn block_size(value: &Value) -> Option<Option<[u64; 2]>> {
    if value.is_null() {
        return Some(None);
    }
    let [rows, columns] = value.as_array()?.as_slice() else {
        return None;
    };
    match (rows.as_u64()?, columns.as_u64()?) {
        (0, _) | (_, 0) => None,
        (rows, columns) => Some(Some([rows, columns])),
    }
}

#[cfg(test)]
#[path = "block_size_tests.rs"]
mod tests;
