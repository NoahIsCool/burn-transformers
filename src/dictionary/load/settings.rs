//! Strict reading of the small configuration files that accompany dictionaries.
//!
//! A setting that a loader does not know may change what a dictionary
//! computes, so ignoring it silently would load a wrong one. [`Settings`]
//! therefore hands out each value once, checks its type, and
//! [`finish`](Settings::finish) refuses everything that is neither used nor
//! listed as having no effect. Duplicate keys, which JSON parsers usually
//! resolve in favor of the last, are refused as well. A `null` counts as
//! absent, because Python writes it for unset options.

use std::{
    fmt,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, SeqAccess, Visitor},
};
use serde_json::{Map, Value};

use crate::{Error, Result, checkpoint::TensorDType};

/// Largest configuration file that is read. Published ones have a few kilobytes.
const MAX_BYTES: u64 = 1 << 20;

/// One configuration object whose values are taken exactly once.
#[derive(Debug)]
pub(super) struct Settings {
    /// File that the object came from.
    path: PathBuf,
    /// Position of the object inside the file, such as `metadata.`, or empty.
    prefix: String,
    /// Values not taken yet.
    values: Map<String, Value>,
}

impl Settings {
    /// Reads one JSON object.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing, irregular, or oversized file, invalid
    /// JSON, a duplicate key at any depth, or another top-level value.
    pub(super) fn read(path: &Path) -> Result<Self> {
        let text = read_text(path)?;
        let UniqueValue(value) =
            serde_json::from_str(&text).map_err(|source| Error::json(path, source))?;
        match value {
            Value::Object(values) => Ok(Self::new(path, values)),
            other => Err(artifact(
                path,
                format!("expected a JSON object, found {}", describe(&other)),
            )),
        }
    }

    /// Wraps values that were parsed from another format.
    pub(super) fn new(path: &Path, values: Map<String, Value>) -> Self {
        Self {
            path: path.to_path_buf(),
            prefix: String::new(),
            values,
        }
    }

    /// Every value not taken yet.
    pub(super) const fn values(&self) -> &Map<String, Value> {
        &self.values
    }

    /// Error about one setting.
    pub(super) fn error(&self, key: &str, reason: impl fmt::Display) -> Error {
        artifact(
            &self.path,
            format!("setting `{}{key}` {reason}", self.prefix),
        )
    }

    /// Removes a value, converting it with `convert` or reporting what was `expected`.
    fn take<T>(
        &mut self,
        key: &str,
        expected: &str,
        convert: impl FnOnce(&Value) -> Option<T>,
    ) -> Result<Option<T>> {
        match self.values.remove(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => convert(&value).map(Some).ok_or_else(|| {
                self.error(
                    key,
                    format!("must be {expected}, found {}", describe(&value)),
                )
            }),
        }
    }

    /// Removes a Boolean.
    pub(super) fn flag(&mut self, key: &str) -> Result<Option<bool>> {
        self.take(key, "a Boolean", Value::as_bool)
    }

    /// Removes a nonnegative integer, also when it is written as `32.0`.
    pub(super) fn count(&mut self, key: &str) -> Result<Option<usize>> {
        self.take(key, "a nonnegative integer", |value| {
            value
                .as_u64()
                .or_else(|| value.as_f64().and_then(integral))
                .and_then(|value| usize::try_from(value).ok())
        })
    }

    /// Removes a number.
    pub(super) fn number(&mut self, key: &str) -> Result<Option<f64>> {
        self.take(key, "a number", Value::as_f64)
    }

    /// Removes a string.
    pub(super) fn text(&mut self, key: &str) -> Result<Option<String>> {
        self.take(key, "a string", |value| value.as_str().map(str::to_owned))
    }

    /// Removes a list of strings.
    pub(super) fn texts(&mut self, key: &str) -> Result<Option<Vec<String>>> {
        self.take(key, "a list of strings", |value| {
            let items = value.as_array()?.iter();
            items
                .map(|item| item.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()
        })
    }

    /// Removes a value of any type.
    pub(super) fn value(&mut self, key: &str) -> Option<Value> {
        self.values.remove(key).filter(|value| !value.is_null())
    }

    /// Moves a value from an `older` spelling of its key to `key`.
    ///
    /// # Errors
    ///
    /// Returns an error if both are present with different values.
    pub(super) fn rename(&mut self, older: &str, key: &str) -> Result<()> {
        let Some(value) = self.value(older) else {
            return Ok(());
        };
        match self.values.get(key) {
            Some(other) if !other.is_null() && *other != value => {
                Err(self.error(key, format!("contradicts its older spelling `{older}`")))
            }
            _ => {
                self.values.insert(key.to_owned(), value);
                Ok(())
            }
        }
    }

    /// Removes a PyTorch dtype such as `float32` or `torch.bfloat16`.
    pub(super) fn dtype(&mut self, key: &str) -> Result<Option<TensorDType>> {
        self.take(key, "a floating-point dtype", |value| {
            let name = value.as_str()?;
            match name.strip_prefix("torch.").unwrap_or(name) {
                "float16" => Some(TensorDType::F16),
                "bfloat16" => Some(TensorDType::BF16),
                "float32" => Some(TensorDType::F32),
                "float64" => Some(TensorDType::F64),
                _ => None,
            }
        })
    }

    /// Removes a nested object, whose errors name their full position.
    pub(super) fn object(&mut self, key: &str) -> Result<Option<Self>> {
        let values = self.take(key, "an object", |value| value.as_object().cloned())?;
        Ok(values.map(|values| Self {
            values,
            ..self.empty(key)
        }))
    }

    /// An object without values at the position `key`.
    pub(super) fn empty(&self, key: &str) -> Self {
        Self {
            path: self.path.clone(),
            prefix: format!("{}{key}.", self.prefix),
            values: Map::new(),
        }
    }

    /// Removes a setting that this library supports with one value only.
    ///
    /// Absence counts as that value.
    pub(super) fn require_flag(&mut self, key: &str, supported: bool, reason: &str) -> Result<()> {
        match self.flag(key)? {
            Some(value) if value != supported => {
                Err(self.error(key, format!("is {value}, which is not supported: {reason}")))
            }
            _ => Ok(()),
        }
    }

    /// Unwraps a setting that must be present.
    pub(super) fn require<T>(&self, key: &str, value: Option<T>) -> Result<T> {
        value.ok_or_else(|| self.error(key, "is missing"))
    }

    /// Checks that nothing unknown remains.
    ///
    /// `inert` lists settings that affect neither what a dictionary computes
    /// nor which activations it reads.
    ///
    /// # Errors
    ///
    /// Returns an error that names all unknown settings.
    pub(super) fn finish(self, inert: &[&str]) -> Result<()> {
        let unknown: Vec<_> = self
            .values
            .iter()
            .filter(|(key, value)| !value.is_null() && !inert.contains(&key.as_str()))
            .map(|(key, _)| format!("`{}{key}`", self.prefix))
            .collect();
        if unknown.is_empty() {
            return Ok(());
        }
        Err(artifact(
            &self.path,
            format!(
                "unknown settings {}; they may change what the dictionary computes or reads, so it is not loaded",
                unknown.join(", ")
            ),
        ))
    }
}

/// Error about one dictionary file.
pub(super) fn artifact(path: &Path, reason: impl Into<String>) -> Error {
    Error::Artifact {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

/// The integer equal to a nonnegative float, if there is one that floats represent exactly.
fn integral(value: f64) -> Option<u64> {
    /// 2^53; above it, neighboring integers share one float.
    const EXACT: f64 = 9_007_199_254_740_992.0; // 2^53
    ((0.0..=EXACT).contains(&value) && value.fract() == 0.0).then_some(value as u64)
}

/// A short description of a JSON value for messages.
fn describe(value: &Value) -> String {
    match value {
        Value::Object(_) => "an object".to_owned(),
        Value::Array(_) => "a list".to_owned(),
        Value::String(text) if text.chars().count() > 40 => "a long string".to_owned(),
        other => format!("`{other}`"),
    }
}

/// Reads a small regular UTF-8 file.
pub(super) fn read_text(path: &Path) -> Result<String> {
    let io = |source| Error::io(path, source);
    // Checked before opening: opening a named pipe would wait forever.
    let metadata = std::fs::metadata(path).map_err(io)?;
    if !metadata.is_file() {
        return Err(artifact(path, "is not a regular file"));
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(io)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(artifact(
            path,
            format!("a configuration must not exceed {MAX_BYTES} bytes"),
        ));
    }
    String::from_utf8(bytes).map_err(|_| artifact(path, "is not UTF-8 text"))
}

/// A JSON value without duplicate object keys at any depth.
struct UniqueValue(
    /// The parsed value.
    Value,
);

impl<'de> Deserialize<'de> for UniqueValue {
    /// Accepts any value, and objects only with distinct keys.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_any(UniqueVisitor).map(Self)
    }
}

/// Builds a [`Value`] and rejects repeated keys.
struct UniqueVisitor;

impl<'de> Visitor<'de> for UniqueVisitor {
    /// A complete JSON value.
    type Value = Value;

    /// Names the expected value in Serde's messages.
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    /// Keeps a Boolean.
    fn visit_bool<E>(self, value: bool) -> std::result::Result<Value, E> {
        Ok(Value::Bool(value))
    }

    /// Keeps a negative integer.
    fn visit_i64<E>(self, value: i64) -> std::result::Result<Value, E> {
        Ok(Value::from(value))
    }

    /// Keeps a nonnegative integer.
    fn visit_u64<E>(self, value: u64) -> std::result::Result<Value, E> {
        Ok(Value::from(value))
    }

    /// Keeps a float.
    fn visit_f64<E>(self, value: f64) -> std::result::Result<Value, E> {
        Ok(Value::from(value))
    }

    /// Copies a string.
    fn visit_str<E>(self, value: &str) -> std::result::Result<Value, E> {
        Ok(Value::from(value))
    }

    /// Keeps `null`.
    fn visit_unit<E>(self) -> std::result::Result<Value, E> {
        Ok(Value::Null)
    }

    /// Reads a list; its elements are checked in the same way.
    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> std::result::Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(UniqueValue(value)) = sequence.next_element()? {
            values.push(value);
        }
        Ok(Value::Array(values))
    }

    /// Reads an object and rejects a repeated key before it can replace the earlier value.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Value, A::Error> {
        let mut values = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if values.contains_key(&key) {
                return Err(serde::de::Error::custom(format!("duplicate key `{key}`")));
            }
            let UniqueValue(value) = map.next_value()?;
            values.insert(key, value);
        }
        Ok(Value::Object(values))
    }
}

#[cfg(test)]
#[path = "settings_tests.rs"]
mod tests;
