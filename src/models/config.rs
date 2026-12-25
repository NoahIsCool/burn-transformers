//! Shared, backend-free model configuration machinery.
//!
//! Transformer checkpoints encode matrix shapes indirectly. For example, grouped
//! query attention is valid only when the number of query heads is an integer
//! multiple of the number of key/value heads, and RoPE rotates pairs of channels,
//! so its effective dimension must be even. The helpers in this module turn those
//! mathematical assumptions into errors at load time rather than tensor panics in
//! the first forward pass.
//!
//! The [`rope`] submodule translates the serialized Hugging Face RoPE schema
//! ([`RopeParameters`], or a per-layer-type [`RopeParameterSet`]) together with
//! the surrounding config fields ([`RopeContext`]) into the executable
//! [`crate::position::RopeConfig`], so every family shares one precedence policy.
//!
//! The integer verdicts behind these checks live in two private modules, which
//! Verus verifies in place through `verus/config.rs`: `geometry` decides
//! whether a decoder's declared extents, their matrices, and the length of its
//! checkpoint contract are usable, and `plan` holds the rules for single
//! fields (multimodal RoPE sections, head divisibility, token-ID ranges, the
//! trained context and its precedence, and the lexer of the legacy `Infinity`
//! normalization). The private `rules` module of [`rope`] decides which rule a
//! RoPE mapping violates first, and `defaults` resolves the extents that a
//! document leaves out; the latter is verified through `verus/llama.rs`.
//!
//! Counts read from an untrusted `config.json` are bounded before anything
//! proportional to them is allocated, so that no family describes a
//! checkpoint contract longer than the [`MAX_CHECKPOINT_TENSORS`] artifact
//! limit: [`MAX_LAYERS`] per stack (sized for the densest per-layer
//! contract), [`MAX_EXPERTS`] per MoE layer, and, for checkpoint layouts with
//! one tensor set per routed expert, the exact size of the whole contract.
//!
//! The private `local` module reads the `config.json` of a model folder for
//! every loader.

mod defaults;
mod geometry;
pub(crate) mod local;
mod plan;
pub mod rope;

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use serde::de::value::{MapAccessDeserializer, MapDeserializer};
use serde::de::{DeserializeOwned, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

pub(crate) use defaults::{ExtentDefaults, ModelExtents, StatedExtents, resolve_extents};
use geometry::{
    GeometryFault, InventoryFault, MatrixFault, geometry_fault, inventory_fault, matrix_fault,
};
use plan::{
    CountFault, DivisibilityFault, INFINITY_TOKEN_LENGTH, MropeSectionFault, TokenIdFault,
    count_fault, divisibility_fault, infinity_token_starts, token_id_fault,
};
pub(crate) use plan::{MoeInventory, moe_inventory};
use rope::rules::{
    Disagreement, FactorTable, OnConflict, ParameterFacts, ParameterFault, Scalar, resolve_sources,
    rotary_width,
};

pub use rope::rules::RopeType;
pub use rope::{
    DEFAULT_ROPE_THETA, DynamicNtkContext, MropeHandling, PartialRotary, RopeContext,
    RopeParameterSet, RopeParametersByLayerType, SoftmaxMscale, UnusedRopeFields,
    YarnMscaleConvention, yarn_mscale,
};

/// A topology error associated with one checkpoint field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError {
    /// Stable architecture-family name used in diagnostics.
    pub architecture: &'static str,
    /// Serialized field or relationship that failed validation.
    pub field: &'static str,
    /// Human-readable explanation of the violated invariant.
    pub reason: String,
}

impl ConfigError {
    /// Constructs a field-specific topology error.
    pub fn new(architecture: &'static str, field: &'static str, reason: impl Into<String>) -> Self {
        Self {
            architecture,
            field,
            reason: reason.into(),
        }
    }
}

impl Display for ConfigError {
    /// Formats errors as `architecture.field: reason` for concise loader messages.
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}.{}: {}",
            self.architecture, self.field, self.reason
        )
    }
}

impl Error for ConfigError {}

/// Failure to decode a serialized configuration or validate its topology.
#[derive(Debug)]
#[non_exhaustive]
pub enum ConfigLoadError {
    /// The input was not compatible JSON or a field had the wrong serialized type.
    Json(
        /// Parser diagnostic preserving the malformed field or source location.
        serde_json::Error,
    ),
    /// JSON decoding succeeded, but the described network cannot be wired safely.
    Validation(
        /// Field-specific topology invariant that prevented model construction.
        ConfigError,
    ),
}

impl Display for ConfigLoadError {
    /// Preserves the detailed source diagnostic for JSON and topology failures.
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(formatter, "invalid model config JSON: {error}"),
            Self::Validation(error) => Display::fmt(error, formatter),
        }
    }
}

impl Error for ConfigLoadError {
    /// Returns the underlying parser or validation error.
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            Self::Validation(error) => Some(error),
        }
    }
}

impl From<serde_json::Error> for ConfigLoadError {
    /// Converts `serde_json` diagnostics without discarding line and column data.
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

impl From<ConfigError> for ConfigLoadError {
    /// Converts a validated topology failure into a loading failure.
    fn from(value: ConfigError) -> Self {
        Self::Validation(value)
    }
}

impl From<ConfigError> for crate::Error {
    /// Maps a topology failure to a configuration error at `architecture.field`.
    ///
    /// This is the same mapping used by [`crate::ArchitectureConfig::validate`].
    fn from(error: ConfigError) -> Self {
        crate::Error::configuration(
            format!("{}.{}", error.architecture, error.field),
            error.reason,
        )
    }
}

impl From<ConfigLoadError> for crate::Error {
    /// Converts a configuration loading failure so loaders can use `?`.
    ///
    /// Topology failures keep their `architecture.field` path. JSON failures
    /// keep their parser diagnostic, including line and column, under the
    /// field `config`.
    fn from(error: ConfigLoadError) -> Self {
        match error {
            ConfigLoadError::Validation(error) => error.into(),
            ConfigLoadError::Json(error) => {
                crate::Error::configuration("config", format!("invalid model config JSON: {error}"))
            }
        }
    }
}

/// Validation implemented by every model topology schema.
pub trait Validate {
    /// Checks all relationships needed to construct matrices and caches safely.
    fn validate(&self) -> Result<(), ConfigError>;
}

/// Common loading API for a model configuration.
pub trait ModelConfig: Validate + DeserializeOwned + Sized {
    /// Stable family name used in diagnostics and compatibility tables.
    const FAMILY: &'static str;
    /// Hugging Face `model_type` values accepted by this topology.
    const MODEL_TYPES: &'static [&'static str];

    /// Parses either a direct text config or a multimodal wrapper and validates it.
    fn from_json_str(json: &str) -> Result<Self, ConfigLoadError> {
        parse_text_config(json)
    }
}

impl<T> crate::ArchitectureConfig for T
where
    T: ModelConfig + Clone + core::fmt::Debug + Send + Sync,
{
    /// Accepted source-family discriminators from the concrete topology schema.
    const MODEL_TYPES: &'static [&'static str] = T::MODEL_TYPES;

    /// Reuses the family schema's field-level validation in the runtime API.
    fn validate(&self) -> crate::Result<()> {
        Validate::validate(self).map_err(crate::Error::from)
    }
}

/// Parses a direct model config or extracts a nested text-transformer config.
///
/// Hugging Face multimodal repositories conventionally store the language backbone
/// under `text_config`. Historic/custom repositories also use `language_config` or
/// `llm_config`; accepting those aliases is safe because this crate intentionally
/// ignores the vision tower.
///
/// JSON has no infinity, and checkpoints spell an unbounded limit (Nemotron-H's
/// `time_step_limit` upper bound) in two non-standard ways, both read as `null`:
///
/// * NVIDIA's original files contain the bare Python literal `Infinity`, which
///   a lexical pass rewrites before parsing.
/// * Transformers 5 (`PreTrainedConfig.to_json_string`, since 5.2 and at the
///   pinned `cfa309cf`) writes every non-finite float as a tagged object,
///   `{"__float__": "Infinity"}`, so every config it saves carries one; the
///   tag is decoded after parsing, exactly where Transformers recognizes it.
///
/// The tagged `-Infinity` and `NaN`, which no supported field can hold, are
/// rejected with the JSON path of the offending value. A value of the wrong
/// type is rejected with its key.
pub fn parse_text_config<T>(json: &str) -> Result<T, ConfigLoadError>
where
    T: Validate + DeserializeOwned,
{
    let normalized = normalize_positive_infinity(json);
    let mut value: serde_json::Value = serde_json::from_str(&normalized)?;
    decode_float_tags(&mut value, &mut String::new())?;
    let (wrapper, text_value) = ["text_config", "language_config", "llm_config"]
        .into_iter()
        .find_map(|key| Some((key, value.get(key).filter(|nested| !nested.is_null())?)))
        .map_or((String::new(), &value), |(key, nested)| {
            (format!("{key}."), nested)
        });
    let config = T::deserialize(text_value).map_err(|error| {
        use serde::de::Error as _;

        match failing_key::<T>(text_value, &error.to_string()) {
            Some(key) => serde_json::Error::custom(format!("`{wrapper}{key}`: {error}")),
            None => error,
        }
    })?;
    config.validate()?;
    Ok(config)
}

/// Returns the key of the value that cannot be read as part of a `T`.
///
/// `serde` says what it found and what it expected, but not where. The value at
/// fault is the first one, in the order of the map, that gives the same `error`
/// when `document` holds nothing else. Inside a nested mapping this is the key
/// of the mapping. No entry is at fault if a key is missing, or if several
/// entries only together make no sense.
fn failing_key<'a, T: DeserializeOwned>(
    document: &'a serde_json::Value,
    error: &str,
) -> Option<&'a str> {
    // Any other entry alone can give this error too.
    if error.starts_with("missing field") {
        return None;
    }
    let (key, _) = document.as_object()?.iter().find(|&(key, value)| {
        let alone = MapDeserializer::new(core::iter::once((key.as_str(), value)));
        T::deserialize(alone).is_err_and(|found: serde_json::Error| found.to_string() == error)
    })?;
    Some(key)
}

/// Rewrites bare positive `Infinity` tokens outside strings to JSON `null`.
///
/// JSON itself has no infinity literal. The legacy Nemotron-H artifact nevertheless
/// used Python's extension in `time_step_limit`. A small lexical pass is preferable
/// to adopting a permissive JSON dialect for every model. Quoted text is copied
/// byte-for-byte, including escaped quotes, so metadata strings cannot be changed.
///
/// The Verus-verified `infinity_token_starts` finds exactly the tokens outside
/// strings, in increasing order and at least one token length apart. Each
/// token is ASCII, so every start and end is a character boundary of `input`
/// and the slices below cannot panic.
pub(crate) fn normalize_positive_infinity(input: &str) -> String {
    /// JSON literal written in place of each legacy token.
    const REPLACEMENT: &str = "null";
    let mut normalized = String::with_capacity(input.len());
    let mut copied = 0;
    for start in infinity_token_starts(input.as_bytes()) {
        normalized.push_str(&input[copied..start]);
        normalized.push_str(REPLACEMENT);
        copied = start + INFINITY_TOKEN_LENGTH;
    }
    normalized.push_str(&input[copied..]);
    normalized
}

/// Object key under which Transformers 5 serializes a non-finite float.
const FLOAT_TAG_KEY: &str = "__float__";

/// Decodes Transformers 5's tagged non-finite floats in place, reporting errors at `path`.
///
/// Transformers' `_decode_special_floats` (pinned `cfa309cf`,
/// `configuration_utils.py`) recognizes exactly an object whose only key is
/// `__float__` and whose value is a string, and maps `"Infinity"`,
/// `"-Infinity"`, and `"NaN"` to the IEEE values; any other object is
/// ordinary data. This decoder recognizes the same objects:
///
/// * `"Infinity"` becomes `null`, the crate's representation of an unbounded
///   limit (the same value the legacy `Infinity` repair produces);
/// * `"-Infinity"`, `"NaN"`, and any other tag string are errors naming the
///   tag and its JSON path (for example `time_step_limit[1]`), because no
///   supported field accepts them and Transformers never writes other tags.
///
/// `path` is the location of `value` (empty at the root) and is restored
/// before returning. Recursion follows the parsed document, whose depth
/// `serde_json` already limits to 128 nested levels.
fn decode_float_tags(
    value: &mut serde_json::Value,
    path: &mut String,
) -> Result<(), serde_json::Error> {
    use serde::de::Error as _;
    use serde_json::Value;
    use std::fmt::Write as _;

    match value {
        Value::Object(fields) => {
            if fields.len() == 1
                && let Some(Value::String(tag)) = fields.get(FLOAT_TAG_KEY)
            {
                if tag != "Infinity" {
                    let location = if path.is_empty() { "<root>" } else { path };
                    return Err(serde_json::Error::custom(format!(
                        "unsupported float {{\"{FLOAT_TAG_KEY}\": \"{tag}\"}} at `{location}`; \
                         only Transformers' tagged +Infinity (an unbounded limit, read as null) \
                         is accepted"
                    )));
                }
                *value = Value::Null;
                return Ok(());
            }
            for (key, field) in fields.iter_mut() {
                let restore = path.len();
                if !path.is_empty() {
                    path.push('.');
                }
                path.push_str(key);
                decode_float_tags(field, path)?;
                path.truncate(restore);
            }
            Ok(())
        }
        Value::Array(items) => {
            for (index, item) in items.iter_mut().enumerate() {
                let restore = path.len();
                // Writing to a `String` cannot fail.
                let _ = write!(path, "[{index}]");
                decode_float_tags(item, path)?;
                path.truncate(restore);
            }
            Ok(())
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => Ok(()),
    }
}

/// A token field that may contain one ID or several accepted end-of-sequence IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TokenIds {
    /// One token ID.
    One(
        /// Sole token identifier, checked against the vocabulary by the model config.
        usize,
    ),
    /// Multiple token IDs, as used by several chat checkpoints.
    Many(
        /// Ordered token identifiers, checked for emptiness and vocabulary bounds.
        Vec<usize>,
    ),
}

impl TokenIds {
    /// Visits every ID without allocating a normalized temporary vector.
    pub fn iter(&self) -> Box<dyn Iterator<Item = usize> + '_> {
        match self {
            Self::One(id) => Box::new(std::iter::once(*id)),
            Self::Many(ids) => Box::new(ids.iter().copied()),
        }
    }
}

/// Superset of RoPE fields used by the supported model families.
///
/// Deserialization accepts the current `rope_type` key, the legacy `type` key,
/// or both: Hugging Face config constructors copy `type` into `rope_type` and
/// `save_pretrained` then writes both. When both are present they must agree.
/// Only a JSON object is accepted, as in Transformers (`[]` or `["yarn"]` is
/// a type error, not a positional field list). Serialization writes only
/// `rope_type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(try_from = "RopeParametersMapping")]
pub struct RopeParameters {
    /// RoPE scaling algorithm; legacy configs serialize this key as `type`.
    #[serde(default)]
    pub rope_type: RopeType,
    /// Geometric base theta controlling the longest base wavelength.
    #[serde(default)]
    pub rope_theta: Option<f64>,
    /// Fraction of each attention head rotated in two-channel complex pairs.
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    /// Context-extension factor used by scaled variants.
    #[serde(default)]
    pub factor: Option<f64>,
    /// Context length on which the unscaled frequencies were trained.
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    /// Optional multiplier applied to attention after frequency scaling.
    #[serde(default)]
    pub attention_factor: Option<f64>,
    /// YaRN fast-rotation boundary.
    #[serde(default)]
    pub beta_fast: Option<f64>,
    /// YaRN slow-rotation boundary.
    #[serde(default)]
    pub beta_slow: Option<f64>,
    /// DeepSeek's YaRN magnitude scale.
    #[serde(default)]
    pub mscale: Option<f64>,
    /// DeepSeek's all-dimension YaRN magnitude scale.
    #[serde(default)]
    pub mscale_all_dim: Option<f64>,
    /// Short-context frequency factors for LongRoPE.
    #[serde(default)]
    pub short_factor: Option<Vec<f64>>,
    /// Long-context frequency factors for LongRoPE.
    #[serde(default)]
    pub long_factor: Option<Vec<f64>>,
    /// Llama 3 low-frequency multiplier.
    #[serde(default)]
    pub low_freq_factor: Option<f64>,
    /// Llama 3 high-frequency multiplier.
    #[serde(default)]
    pub high_freq_factor: Option<f64>,
    /// Qwen multimodal temporal/height/width complex-pair allocation.
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    /// Whether Qwen interleaves rather than concatenates multimodal frequencies.
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
    /// Whether YaRN rounds its correction range outward to whole pair indices.
    ///
    /// Absent means `true`, the reference default; gpt-oss checkpoints set
    /// `false` to keep fractional ramp bounds. Only YaRN reads this key.
    #[serde(default)]
    pub truncate: Option<bool>,
}

impl RopeType {
    /// Returns the serialized Hugging Face name, such as `"yarn"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Linear => "linear",
            Self::Dynamic => "dynamic",
            Self::Yarn => "yarn",
            Self::LongRope => "longrope",
            Self::Llama3 => "llama3",
            Self::Proportional => "proportional",
        }
    }
}

/// Serialized form of [`RopeParameters`] with separate current and legacy type keys.
///
/// Serde aliases map both keys to one field slot and reject a map containing
/// both as a duplicate field, so the two keys are read independently here and
/// reconciled by [`resolve_rope_type`]. Destructuring every field in the
/// conversion makes adding a field to one struct but not the other a compile error.
#[derive(Deserialize)]
struct RopeParametersRepr {
    /// Current scaling-algorithm key.
    #[serde(default)]
    rope_type: Option<RopeType>,
    /// Legacy scaling-algorithm key retained by older and re-saved checkpoints.
    #[serde(default, rename = "type")]
    legacy_type: Option<RopeType>,
    /// See [`RopeParameters::rope_theta`].
    #[serde(default)]
    rope_theta: Option<f64>,
    /// See [`RopeParameters::partial_rotary_factor`].
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    /// See [`RopeParameters::factor`].
    #[serde(default)]
    factor: Option<f64>,
    /// See [`RopeParameters::original_max_position_embeddings`].
    #[serde(default)]
    original_max_position_embeddings: Option<usize>,
    /// See [`RopeParameters::attention_factor`].
    #[serde(default)]
    attention_factor: Option<f64>,
    /// See [`RopeParameters::beta_fast`].
    #[serde(default)]
    beta_fast: Option<f64>,
    /// See [`RopeParameters::beta_slow`].
    #[serde(default)]
    beta_slow: Option<f64>,
    /// See [`RopeParameters::mscale`].
    #[serde(default)]
    mscale: Option<f64>,
    /// See [`RopeParameters::mscale_all_dim`].
    #[serde(default)]
    mscale_all_dim: Option<f64>,
    /// See [`RopeParameters::short_factor`].
    #[serde(default)]
    short_factor: Option<Vec<f64>>,
    /// See [`RopeParameters::long_factor`].
    #[serde(default)]
    long_factor: Option<Vec<f64>>,
    /// See [`RopeParameters::low_freq_factor`].
    #[serde(default)]
    low_freq_factor: Option<f64>,
    /// See [`RopeParameters::high_freq_factor`].
    #[serde(default)]
    high_freq_factor: Option<f64>,
    /// See [`RopeParameters::mrope_section`].
    #[serde(default)]
    mrope_section: Option<Vec<usize>>,
    /// See [`RopeParameters::mrope_interleaved`].
    #[serde(default)]
    mrope_interleaved: Option<bool>,
    /// See [`RopeParameters::truncate`].
    #[serde(default)]
    truncate: Option<bool>,
}

/// A [`RopeParametersRepr`] that was read from a mapping and never from a sequence.
///
/// Serde's derived struct deserializer also accepts a sequence of field values
/// in declaration order, so through the derived impl alone `[]` would parse as
/// default RoPE and `["yarn"]` would set `rope_type` positionally. Asking the
/// deserializer for a map makes every non-object value (sequence, string,
/// number, boolean, null) a type error before any field is read.
struct RopeParametersMapping(
    /// Fields read from the JSON object, before type-key reconciliation.
    RopeParametersRepr,
);

impl<'de> Deserialize<'de> for RopeParametersMapping {
    /// Requests a map and reads its entries with the derived field rules.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// Accepts only `visit_map`; every other shape uses serde's type error.
        struct MappingVisitor;

        impl<'de> Visitor<'de> for MappingVisitor {
            /// A mapping is the only value this visitor produces.
            type Value = RopeParametersMapping;

            /// Names the expected shape in serde's `invalid type` message.
            fn expecting(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
                formatter.write_str("a RoPE parameter object")
            }

            /// Deserializes the derived representation from the map's entries.
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                RopeParametersRepr::deserialize(MapAccessDeserializer::new(map))
                    .map(RopeParametersMapping)
            }
        }

        deserializer.deserialize_map(MappingVisitor)
    }
}

impl TryFrom<RopeParametersMapping> for RopeParameters {
    /// Serde custom-error text for conflicting `rope_type`/`type` keys.
    type Error = String;

    /// Reconciles the type keys and moves every other field unchanged.
    fn try_from(RopeParametersMapping(repr): RopeParametersMapping) -> Result<Self, Self::Error> {
        let RopeParametersRepr {
            rope_type,
            legacy_type,
            rope_theta,
            partial_rotary_factor,
            factor,
            original_max_position_embeddings,
            attention_factor,
            beta_fast,
            beta_slow,
            mscale,
            mscale_all_dim,
            short_factor,
            long_factor,
            low_freq_factor,
            high_freq_factor,
            mrope_section,
            mrope_interleaved,
            truncate,
        } = repr;
        Ok(Self {
            rope_type: resolve_rope_type(rope_type, legacy_type)?,
            rope_theta,
            partial_rotary_factor,
            factor,
            original_max_position_embeddings,
            attention_factor,
            beta_fast,
            beta_slow,
            mscale,
            mscale_all_dim,
            short_factor,
            long_factor,
            low_freq_factor,
            high_freq_factor,
            mrope_section,
            mrope_interleaved,
            truncate,
        })
    }
}

/// Chooses the RoPE algorithm from the current and legacy keys.
///
/// Either key alone is authoritative, equal keys are accepted, absent keys mean
/// [`RopeType::Default`], and disagreeing keys are an error naming both values.
/// The choice is the Verus-verified [`resolve_sources`].
fn resolve_rope_type(
    current: Option<RopeType>,
    legacy: Option<RopeType>,
) -> Result<RopeType, String> {
    match resolve_sources(current, legacy, current == legacy, OnConflict::Report) {
        Ok(stated) => Ok(stated.unwrap_or_default()),
        Err(Disagreement { first, second }) => Err(format!(
            "rope_type \"{}\" conflicts with legacy type \"{}\"; a re-saved config must carry one algorithm",
            first.as_str(),
            second.as_str()
        )),
    }
}

impl RopeParameters {
    /// Validates RoPE dimensions and the fields required by each scaling variant.
    ///
    /// The Verus-verified `rotary_width` decides which rule is violated
    /// first. An accepted mapping rotates an even number of at least two
    /// channels that fits the head, and multimodal sections, when present,
    /// cover them. LongRoPE has one factor per rotated pair in both tables, and
    /// YaRN, LongRoPE, and Llama 3 have a trained context in
    /// `1..=max_position_embeddings`.
    ///
    /// This is a range check, not the translation: fields that the algorithm
    /// never reads and sources that disagree are reported by
    /// [`Self::to_rope_config`].
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] at the field to repair.
    pub fn validate_for(
        &self,
        architecture: &'static str,
        head_dim: usize,
        max_position_embeddings: usize,
        fallback_theta: Option<f64>,
    ) -> Result<(), ConfigError> {
        let theta = self.rope_theta.or(fallback_theta).unwrap_or(10_000.0);
        let partial = self.partial_rotary_factor.unwrap_or(1.0);
        // Proportional RoPE reads the factor as the fraction of pairs that
        // keep a nonzero frequency; zero (every pair unrotated) is valid, as
        // in Transformers 5.8.0 and `ProportionalRopeScaling`.
        let smallest_partial =
            partial > 0.0 || (partial == 0.0 && self.rope_type == RopeType::Proportional);
        // YaRN specifies each correction bound independently and uses 32/1
        // when a side is absent. Resolving those defaults here reports a
        // malformed one-sided override now rather than at model startup.
        let fast = self.beta_fast.unwrap_or(32.0);
        let slow = self.beta_slow.unwrap_or(1.0);
        let is_positive = |value: f64| value.is_finite() && value > 0.0;
        let is_extension = |value: f64| value.is_finite() && value >= 1.0;
        let facts = ParameterFacts {
            head_dim,
            max_position_embeddings,
            rope_type: self.rope_type,
            // A base below one makes `theta^(-2i/d)` grow with `i` and can
            // overflow the `f32` frequency table (`RopeConfig::new` agrees).
            theta: is_extension(theta),
            partial_factor: partial.is_finite() && smallest_partial && partial <= 1.0,
            selected: rotated_channels(head_dim, partial),
            sections: self.mrope_section.as_deref(),
            factor: Scalar::checked(self.factor, is_extension),
            original: self.original_max_position_embeddings,
            beta_fast: is_positive(fast),
            beta_slow: is_positive(slow),
            beta_order: fast >= slow,
            short_table: FactorTable::checked(self.short_factor.as_deref()),
            long_table: FactorTable::checked(self.long_factor.as_deref()),
            low_band: Scalar::checked(self.low_freq_factor, is_positive),
            high_band: Scalar::checked(self.high_freq_factor, is_positive),
            band_order: match (self.low_freq_factor, self.high_freq_factor) {
                (Some(low), Some(high)) => high > low,
                _ => false,
            },
        };
        rotary_width(facts).map(drop).map_err(|fault| {
            // Proportional RoPE and a factor of one rotate the whole head.
            let whole = self.rope_type == RopeType::Proportional || partial == 1.0;
            let (field, reason) = self.parameter_fault(fault, whole);
            ConfigError::new(architecture, field, reason)
        })
    }

    /// Returns the field to repair and the reason for a violated rule.
    ///
    /// `whole` says that the mapping rotates the whole head, which is then
    /// repaired through `head_dim`, matching the shared translator.
    fn parameter_fault(&self, fault: ParameterFault, whole: bool) -> (&'static str, String) {
        /// Reason for a value that must be positive.
        const POSITIVE: &str = "must be finite and greater than zero";
        /// Reason for an absent value of an extrapolating algorithm.
        const REQUIRED: &str = "is required by the selected scaling algorithm";
        /// Reason for a rotated width that leaves one channel without a partner.
        const EVEN: &str = "RoPE rotates channel pairs, so the effective width must be even";
        let proportional = self.rope_type == RopeType::Proportional;
        let (field, reason) = match fault {
            ParameterFault::ZeroHead => ("head_dim", "must be nonzero"),
            ParameterFault::Theta => ("rope_theta", "must be finite and at least one"),
            ParameterFault::PartialFactor if proportional => (
                "partial_rotary_factor",
                "must be finite and in [0, 1] for proportional RoPE",
            ),
            ParameterFault::PartialFactor => {
                ("partial_rotary_factor", "must be finite and in (0, 1]")
            }
            ParameterFault::Selection => (
                if whole {
                    "head_dim"
                } else {
                    "partial_rotary_factor"
                },
                "head_dim * factor must be an integer of at least two channels",
            ),
            ParameterFault::OddHead if proportional => (
                "head_dim",
                "proportional RoPE rotates whole-head channel pairs, so head_dim must be even",
            ),
            ParameterFault::OddHead => ("head_dim", EVEN),
            ParameterFault::OddPrefix => ("partial_rotary_factor", EVEN),
            ParameterFault::Sections(MropeSectionFault::EmptyOrZero) => (
                "mrope_section",
                "sections must be non-empty and contain only positive widths",
            ),
            ParameterFault::Sections(MropeSectionFault::WidthMismatch) => (
                "mrope_section",
                "twice the complex-pair section sum must equal the rotary width",
            ),
            ParameterFault::MissingFactor => ("rope.factor", REQUIRED),
            ParameterFault::Factor => ("rope.factor", "must be finite and at least one"),
            ParameterFault::MissingOriginal => ("rope.original_max_position_embeddings", REQUIRED),
            ParameterFault::Original => (
                "rope.original_max_position_embeddings",
                "must be nonzero and no larger than max_position_embeddings",
            ),
            ParameterFault::BetaFast => ("beta_fast", POSITIVE),
            ParameterFault::BetaSlow => ("beta_slow", POSITIVE),
            ParameterFault::BetaOrder => ("beta_fast", "must be at least beta_slow"),
            ParameterFault::MissingShortTable => ("short_factor", "is required for longrope"),
            ParameterFault::MissingLongTable => ("long_factor", "is required for longrope"),
            ParameterFault::ShortTable { pairs } => return ("short_factor", table_reason(pairs)),
            ParameterFault::LongTable { pairs } => return ("long_factor", table_reason(pairs)),
            ParameterFault::MissingLowBand => ("low_freq_factor", "is required for llama3 RoPE"),
            ParameterFault::MissingHighBand => ("high_freq_factor", "is required for llama3 RoPE"),
            ParameterFault::LowBand => ("low_freq_factor", POSITIVE),
            ParameterFault::HighBand => ("high_freq_factor", POSITIVE),
            ParameterFault::BandOrder => {
                ("high_freq_factor", "must be greater than low_freq_factor")
            }
        };
        (field, reason.to_owned())
    }
}

/// Returns the channels that `factor` rotates in a head of `head_dim` channels.
///
/// The product must be an integer up to `1e-9` and at least two. A factor of
/// one selects the head's own width: `f64` holds every integer only up to
/// `2^53`, so multiplying would round a wider head and could accept an odd one.
fn rotated_channels(head_dim: usize, factor: f64) -> Option<usize> {
    if factor == 1.0 {
        return Some(head_dim);
    }
    let product = head_dim as f64 * factor;
    let rounded = product.round();
    ((product - rounded).abs() <= 1e-9 && product >= 2.0).then_some(rounded as usize)
}

/// Words why a LongRoPE table does not serve `pairs` rotated pairs.
fn table_reason(pairs: usize) -> String {
    format!(
        "must contain {pairs} factors that round to f32 values in {:e}..={:e} (2^-64 to f32::MAX)",
        crate::position::LongRopeScaling::MIN_FACTOR,
        f32::MAX
    )
}

impl Scalar {
    /// Judges an optional floating-point field by `accepts`.
    fn checked(value: Option<f64>, accepts: impl Fn(f64) -> bool) -> Self {
        match value {
            None => Self::Absent,
            Some(value) if accepts(value) => Self::Accepted,
            Some(_) => Self::Rejected,
        }
    }
}

impl FactorTable {
    /// Measures an optional LongRoPE table.
    ///
    /// Factors divide `f32` frequencies, so each must round to an `f32` that
    /// keeps every angle `p * omega / r` finite (see
    /// [`LongRopeScaling::MIN_FACTOR`](crate::position::LongRopeScaling::MIN_FACTOR)).
    fn checked(table: Option<&[f64]>) -> Self {
        match table {
            None => Self::Absent,
            Some(factors) => Self::Present {
                entries: factors.len(),
                representable: factors.iter().all(|&factor| {
                    let rounded = factor as f32;
                    rounded.is_finite() && rounded >= crate::position::LongRopeScaling::MIN_FACTOR
                }),
            },
        }
    }
}

/// Validates that a serialized dimension or count is nonzero.
pub(crate) fn nonzero(
    architecture: &'static str,
    field: &'static str,
    value: usize,
) -> Result<(), ConfigError> {
    if value == 0 {
        Err(ConfigError::new(architecture, field, "must be nonzero"))
    } else {
        Ok(())
    }
}

// Resource bounds for untrusted counts.
//
// A `config.json` is untrusted input: a few hundred bytes can declare
// `num_hidden_layers = 2^64 - 1` or a million routed experts. Validation,
// checkpoint contracts, and model construction each hold host structures with
// one entry per layer (and, in per-expert checkpoint layouts, one entry per
// routed expert of every MoE layer), so an unchecked count makes them overflow
// a vector's capacity (a panic) or allocate until the process is killed,
// instead of returning an error. Every family therefore checks its counts
// against the bounds below before it builds anything proportional to them.
//
// The bounds follow from the default artifact tensor limit
// [`MAX_CHECKPOINT_TENSORS`]: a configuration is only useful if some checkpoint
// can satisfy it, and its checkpoint contract lists every parameter tensor, so
// no accepted configuration may describe a longer contract than that limit.
// A dense contract grows with the depth alone, by at most
// `MAX_TENSORS_PER_LAYER` tensors per layer index summed over every stack,
// which fixes [`MAX_LAYERS`]. A per-expert MoE contract grows with the product
// of MoE layers and experts, so those families compute its exact length and
// compare it with the limit itself.

/// The default artifact tensor limit, ten million tensors.
///
/// Equal to [`ArtifactLimits::default`](crate::checkpoint::ArtifactLimits)'s
/// `max_tensors`, the largest inventory that default checkpoint discovery
/// accepts. A configuration whose complete checkpoint contract would list
/// more tensors than this describes a checkpoint that no default-limited load
/// can accept, so no family accepts one: dense families through
/// [`MAX_LAYERS`], and families whose contracts grow with a product of two
/// counts (one tensor set per routed expert of every MoE layer) by checking
/// the exact contract length during validation, before a contract or graph
/// exists.
pub const MAX_CHECKPOINT_TENSORS: usize = 10_000_000;

/// The most tensors a dense checkpoint contract lists per layer index, summed over all stacks.
///
/// Measured for every family by the configuration tests
/// (`every_dense_contract_fits_the_artifact_limit_at_the_layer_bound`):
/// Llama-family layouts list 9 tensors per layer (16 with every projection
/// bias), Gemma 11 to 13, GPT-NeoX and Muse 12 (Muse 16 with projection
/// biases), GPT-2 16, gpt-oss 17, T5 23 (one encoder and one decoder layer),
/// and Qwen3.5 up to 25 (one decoder and one multi-token-prediction layer; 30
/// with projection biases). Thirty-two leaves headroom for new optional
/// tensors; the test fails if a contract outgrows it.
const MAX_TENSORS_PER_LAYER: usize = 32;

/// The largest accepted layer count of one stack, `2^18` (262,144).
///
/// Validation, checkpoint contracts, and graph construction keep one entry
/// per layer, so an absurd count in an untrusted `config.json` would overflow
/// a vector's capacity or exhaust memory before any error could be reported.
/// The bound is the largest power of two whose densest contract,
/// `MAX_TENSORS_PER_LAYER` (32) tensors per layer index, fits the
/// [`MAX_CHECKPOINT_TENSORS`] artifact limit: `2^18 · 32` is about 8.4
/// million tensors, leaving room for embeddings and heads, while `2^19 · 32`
/// exceeds ten million. That is about a thousand times the depth of any
/// released checkpoint (all below `2^8` layers).
///
/// The bound keeps contracts within the artifact limit, not small: at the
/// bound a Llama contract lists about 2.4 million tensors, as many as a
/// checkpoint of that depth would hold, and a per-layer schedule takes
/// between a quarter of a megabyte (one flag per layer) and about twenty
/// megabytes (gpt-oss's one string per layer).
pub const MAX_LAYERS: usize = 1 << 18;

/// The largest accepted routed-expert count of one MoE layer, `2^20`.
///
/// Released routers choose among at most a few hundred experts (DeepSeek-V3
/// 256, Kimi K2 384). The bound keeps every per-expert table (router rows,
/// routing groups, dispatch counts) small. Per-expert checkpoint layouts
/// store two or three tensors per expert, so `2^20` experts in a single MoE
/// layer already list a fifth to a third of the [`MAX_CHECKPOINT_TENSORS`]
/// artifact limit; those families bound the product of MoE layers and
/// experts exactly, as the length of their whole contract.
pub const MAX_EXPERTS: usize = 1 << 20;

/// Compile-time check of the [`MAX_LAYERS`] derivation: the largest power of two that fits.
const _: () = assert!(
    MAX_LAYERS.is_power_of_two()
        && MAX_LAYERS * MAX_TENSORS_PER_LAYER <= MAX_CHECKPOINT_TENSORS
        && 2 * MAX_LAYERS * MAX_TENSORS_PER_LAYER > MAX_CHECKPOINT_TENSORS
);

/// Validates a stack depth: nonzero and at most [`MAX_LAYERS`].
///
/// Call it before building anything with one entry per layer.
pub(crate) fn layer_count(
    architecture: &'static str,
    field: &'static str,
    value: usize,
) -> Result<(), ConfigError> {
    bounded_count(architecture, field, value, MAX_LAYERS, "layers")
}

/// Validates a routed-expert count: nonzero and at most [`MAX_EXPERTS`].
///
/// Call it before building anything with one entry per expert.
pub(crate) fn expert_count(
    architecture: &'static str,
    field: &'static str,
    value: usize,
) -> Result<(), ConfigError> {
    bounded_count(architecture, field, value, MAX_EXPERTS, "experts")
}

/// The extents of one decoder, checked together before anything is sized by them.
///
/// The verdict is the Verus-verified `geometry_fault`. After
/// [`Self::validate`] succeeds, every listed extent is positive, the depth is
/// at most [`MAX_LAYERS`] and the expert count at most [`MAX_EXPERTS`], so a
/// table with one entry per layer or expert is bounded, and each key/value
/// head serves the same positive number of query heads.
pub(crate) struct DecoderGeometry<'a> {
    /// Sizes that must be positive, with their serialized names, in check order.
    pub(crate) extents: &'a [(&'static str, usize)],
    /// `num_hidden_layers`.
    pub(crate) layers: usize,
    /// `num_local_experts`, for a decoder that routes to experts.
    pub(crate) experts: Option<usize>,
    /// `num_attention_heads`.
    pub(crate) query_heads: usize,
    /// `num_key_value_heads`, which must divide the query heads.
    pub(crate) key_value_heads: usize,
}

impl DecoderGeometry<'_> {
    /// Rejects extents that cannot describe a decoder, naming the first offending field.
    ///
    /// The order is: the first zero extent, the layer bound, the expert bound,
    /// and the head grouping (query heads before key/value heads).
    pub(crate) fn validate(&self, architecture: &'static str) -> Result<(), ConfigError> {
        let values = self
            .extents
            .iter()
            .map(|&(_, value)| value)
            .collect::<Vec<_>>();
        let fault = geometry_fault(
            &values,
            self.layers,
            MAX_LAYERS,
            self.experts,
            MAX_EXPERTS,
            self.query_heads,
            self.key_value_heads,
        );
        match fault {
            None => Ok(()),
            Some(GeometryFault::Zero { index }) => Err(ConfigError::new(
                architecture,
                self.extents[index].0,
                "must be nonzero",
            )),
            Some(GeometryFault::Layers(fault)) => Err(count_error(
                architecture,
                "num_hidden_layers",
                self.layers,
                MAX_LAYERS,
                "layers",
                fault,
            )),
            Some(GeometryFault::Experts { count, fault }) => Err(count_error(
                architecture,
                "num_local_experts",
                count,
                MAX_EXPERTS,
                "experts",
                fault,
            )),
            Some(GeometryFault::Heads(fault)) => Err(divisibility_error(
                architecture,
                "num_attention_heads",
                "num_key_value_heads",
                fault,
            )),
        }
    }
}

/// Reads each serialized `layer_types` entry as its sliding flag, `None` for an unknown name.
///
/// Transformers names two kinds of decoder layer: `sliding_attention`, whose
/// queries see a window of the newest keys, and `full_attention`, whose queries
/// see every earlier key. What follows from the flags, and which fault comes
/// first, is decided by the families' Verus-verified schedule rules.
pub(crate) fn sliding_layer_flags(types: &[String]) -> Vec<Option<bool>> {
    types
        .iter()
        .map(|kind| match kind.as_str() {
            "sliding_attention" => Some(true),
            "full_attention" => Some(false),
            _ => None,
        })
        .collect()
}

/// Validates that the embedding table and the feed-forward projections can be formed.
///
/// The verdict is the Verus-verified `matrix_fault`: `vocab_size · hidden_size`
/// and `hidden_size · intermediate_size` must both fit `usize`. The attention
/// projections are checked by the shared attention configuration.
pub(crate) fn decoder_matrices(
    architecture: &'static str,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
) -> Result<(), ConfigError> {
    match matrix_fault(vocab_size, hidden_size, intermediate_size) {
        None => Ok(()),
        Some(MatrixFault::Embedding) => Err(ConfigError::new(
            architecture,
            "vocab_size",
            format!(
                "the embedding matrix of {vocab_size} rows and {hidden_size} columns has more elements than usize counts"
            ),
        )),
        Some(MatrixFault::FeedForward) => Err(ConfigError::new(
            architecture,
            "intermediate_size",
            format!(
                "a feed-forward matrix of {hidden_size} by {intermediate_size} has more elements than usize counts"
            ),
        )),
    }
}

/// Validates the size of a complete checkpoint contract.
///
/// `count` is the exact number of tensors the family's contract lists, or
/// `None` when that number overflows `usize`; either way an inventory beyond
/// [`MAX_CHECKPOINT_TENSORS`] is reported at `field`, the count that drives it.
/// The verdict is the Verus-verified `inventory_fault`.
pub(crate) fn checkpoint_tensor_count(
    architecture: &'static str,
    field: &'static str,
    count: Option<usize>,
) -> Result<(), ConfigError> {
    match inventory_fault(count, MAX_CHECKPOINT_TENSORS) {
        None => Ok(()),
        Some(InventoryFault::AboveMaximum { count }) => Err(ConfigError::new(
            architecture,
            field,
            format!(
                "the checkpoint would list {count} tensors, more than the \
                 {MAX_CHECKPOINT_TENSORS}-tensor artifact limit"
            ),
        )),
        Some(InventoryFault::Overflow) => Err(ConfigError::new(
            architecture,
            field,
            format!(
                "the checkpoint tensor count overflows usize, far beyond the \
                 {MAX_CHECKPOINT_TENSORS}-tensor artifact limit"
            ),
        )),
    }
}

/// Accepts `value` in `1..=maximum`, naming the bounded quantity (`layers`, `experts`).
///
/// The verdict is the Verus-verified `count_fault`: a zero is reported, with
/// [`nonzero`]'s message, before an excess.
fn bounded_count(
    architecture: &'static str,
    field: &'static str,
    value: usize,
    maximum: usize,
    unit: &str,
) -> Result<(), ConfigError> {
    match count_fault(value, maximum) {
        None => Ok(()),
        Some(fault) => Err(count_error(
            architecture,
            field,
            value,
            maximum,
            unit,
            fault,
        )),
    }
}

/// Words a rejected bounded count, in units of `unit` (`layers`, `experts`).
fn count_error(
    architecture: &'static str,
    field: &'static str,
    value: usize,
    maximum: usize,
    unit: &str,
    fault: CountFault,
) -> ConfigError {
    match fault {
        // The message matches `nonzero`.
        CountFault::Zero => ConfigError::new(architecture, field, "must be nonzero"),
        CountFault::AboveMaximum => ConfigError::new(
            architecture,
            field,
            format!("{value} exceeds the supported maximum of {maximum} {unit}"),
        ),
    }
}

/// Validates a finite, strictly positive floating-point parameter.
pub(crate) fn positive_finite(
    architecture: &'static str,
    field: &'static str,
    value: f64,
) -> Result<(), ConfigError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(ConfigError::new(
            architecture,
            field,
            "must be finite and greater than zero",
        ))
    }
}

/// Returns why weights stored as a `quantization_config` says cannot be loaded, if so.
///
/// For the families whose graph takes dense weights and that keep this directive. They load
/// two kinds of checkpoints: dense ones, which have no directive, and those with
/// `quant_method: fp8`, whose matrices the checkpoint loader decodes. The loader goes by the
/// dtypes of the stored tensors and never needs the family's help. Every other method stores
/// tensors that no mapping names, so it is refused by its name before any file is opened.
pub(crate) fn undecodable_weights(directive: Option<&serde_json::Value>) -> Option<String> {
    let method = directive?.get("quant_method");
    let reason = match method.and_then(serde_json::Value::as_str) {
        Some("fp8") => return None,
        Some(method) => format!("weights stored by quant_method `{method}` are not supported"),
        None => "no quant_method names their format".into(),
    };
    Some(format!("{reason}; load dense or FP8 SafeTensors weights"))
}

/// Validates a probability or dropout rate in the closed unit interval.
pub(crate) fn probability(
    architecture: &'static str,
    field: &'static str,
    value: f64,
) -> Result<(), ConfigError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(ConfigError::new(
            architecture,
            field,
            "must be finite and in [0, 1]",
        ))
    }
}

/// Validates the quotient needed when query heads share key/value heads.
///
/// The verdict is the Verus-verified `divisibility_fault`: both counts must be
/// non-zero (numerator first) and the denominator must divide the numerator.
pub(crate) fn divisible(
    architecture: &'static str,
    numerator_field: &'static str,
    numerator: usize,
    denominator_field: &'static str,
    denominator: usize,
) -> Result<(), ConfigError> {
    match divisibility_fault(numerator, denominator) {
        None => Ok(()),
        Some(fault) => Err(divisibility_error(
            architecture,
            numerator_field,
            denominator_field,
            fault,
        )),
    }
}

/// Words a rejected grouping of `numerator_field` by `denominator_field`.
fn divisibility_error(
    architecture: &'static str,
    numerator_field: &'static str,
    denominator_field: &'static str,
    fault: DivisibilityFault,
) -> ConfigError {
    match fault {
        // The verified fault names the zero count; the message matches `nonzero`.
        DivisibilityFault::ZeroNumerator => {
            ConfigError::new(architecture, numerator_field, "must be nonzero")
        }
        DivisibilityFault::ZeroDenominator => {
            ConfigError::new(architecture, denominator_field, "must be nonzero")
        }
        DivisibilityFault::Indivisible => ConfigError::new(
            architecture,
            numerator_field,
            format!("must be divisible by {denominator_field}"),
        ),
    }
}

/// Validates that token IDs index rows in the embedding table.
///
/// The verdict is the Verus-verified `token_id_fault`: a present field must
/// list at least one ID, and every ID must be below `vocab_size`.
pub(crate) fn token_ids(
    architecture: &'static str,
    field: &'static str,
    ids: Option<&TokenIds>,
    vocab_size: usize,
) -> Result<(), ConfigError> {
    if let Some(ids) = ids {
        let values = ids.iter().collect::<Vec<_>>();
        match token_id_fault(&values, vocab_size) {
            Some(TokenIdFault::Empty) => {
                return Err(ConfigError::new(
                    architecture,
                    field,
                    "must contain at least one token ID",
                ));
            }
            Some(TokenIdFault::OutOfVocabulary) => {
                return Err(ConfigError::new(
                    architecture,
                    field,
                    "contains an ID outside the vocabulary",
                ));
            }
            None => {}
        }
    }
    Ok(())
}

/// Validates a supported model-type discriminator.
pub(crate) fn model_type(
    architecture: &'static str,
    actual: &str,
    allowed: &[&str],
) -> Result<(), ConfigError> {
    if allowed.contains(&actual) {
        Ok(())
    } else {
        Err(ConfigError::new(
            architecture,
            "model_type",
            format!("expected one of {allowed:?}, found {actual:?}"),
        ))
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
