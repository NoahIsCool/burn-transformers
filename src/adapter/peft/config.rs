//! The options in `adapter_config.json`.
//!
//! PEFT stores its whole `LoraConfig` in this file. The reader follows version 0.18.1
//! and sorts the options into four groups:
//!
//! | Options | Treatment |
//! | --- | --- |
//! | `r`, `lora_alpha`, `use_rslora`, `rank_pattern`, `alpha_pattern` | give every module its rank and scale |
//! | `target_modules`, `target_parameters`, `exclude_modules`, `layers_to_transform`, `layers_pattern` | say which modules the file should have; every difference is reported |
//! | [`REFUSED`], `bias`, some values of `init_lora_weights` | give the file another meaning than `s D U` and are refused by name |
//! | [`INFORMATION`] | describe training or the origin of the file and are skipped |
//!
//! An option of a later version is refused if it is switched on. Null, `false` and
//! empty values switch nothing on, and a number alone is reported.
//!
//! # Selected modules
//!
//! PEFT reads a file in two steps: it creates adapters for the modules that the options
//! select, then it copies the tensors that these modules have. A tensor of any other
//! module is dropped without a word. This crate goes by the tensors instead and compares
//! them with the options afterwards. A rule that it cannot evaluate, such as a regular
//! expression with look-around, leaves open which modules it selects. No module is then
//! reported as missing or superfluous on its account, but the rule itself is.
//!
//! # Skipped options that look important
//!
//! * `fan_in_fan_out` says how the *base* weight is stored, `[input, output]` for
//!   GPT-2's convolutions. PEFT transposes the merged update by it. The factors have
//!   the same orientation in both cases, and this crate knows its own weights.
//! * `lora_dropout` acts during training only.
//!
//! # Scale
//!
//! The scale is `alpha / r`, or `alpha / √r` with `use_rslora`. The patterns replace
//! `r` and `alpha` for the modules that they match. If several keys match a module, the
//! first one in the file counts, so the order of the keys is kept.

use core::{fmt, marker::PhantomData};
use std::collections::{BTreeMap, BTreeSet};

use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor},
};
use serde_json::Value;

use super::pattern::{Compiler, Pattern};
use crate::{
    Error, Result,
    adapter::set::{lora_scale, names_module},
};

/// Options that give a file another meaning than `s D U`, with that meaning.
const REFUSED: [(&str, &str); 9] = [
    (
        "alora_invocation_tokens",
        "the adapter acts only behind certain tokens",
    ),
    ("arrow_config", "a router mixes several adapters"),
    ("layer_replication", "layers of the base model are repeated"),
    ("lora_bias", "the up-projections have biases"),
    (
        "megatron_config",
        "the layers are split over Megatron workers",
    ),
    (
        "modules_to_save",
        "the file replaces whole modules of the base model",
    ),
    (
        "trainable_token_indices",
        "the file replaces rows of the token embedding",
    ),
    (
        "use_dora",
        "the magnitudes of the adapted weights were trained as well (DoRA)",
    ),
    (
        "use_qalora",
        "inputs and outputs are pooled in groups (QALoRA)",
    ),
];

/// Options that say nothing about the function of the factors.
const INFORMATION: [&str; 14] = [
    "auto_mapping",
    "corda_config",
    "ensure_weight_tying",
    "eva_config",
    "fan_in_fan_out",
    "inference_mode",
    "loftq_config",
    "lora_dropout",
    "megatron_core",
    "peft_version",
    "qalora_group_size",
    "revision",
    "runtime_config",
    "task_type",
];

/// Expression for the name of any list, PEFT's rule without `layers_pattern`.
const ANY_LIST: &str = "[^.]*";

/// PEFT's default for both `r` and `lora_alpha`.
const DEFAULT_RANK: usize = 8;

/// The options as they are written in the file.
#[derive(Debug, Deserialize)]
struct Options {
    /// Kind of adapter; must be `LORA`.
    #[serde(default)]
    peft_type: Option<String>,
    /// Name or path of the base model.
    #[serde(default)]
    base_model_name_or_path: Option<String>,
    /// Rank of modules without an exception.
    #[serde(default)]
    r: Option<usize>,
    /// Numerator of the scale of modules without an exception.
    #[serde(default)]
    lora_alpha: Option<f64>,
    /// Whether the scale is divided by the root of the rank.
    #[serde(default)]
    use_rslora: Option<bool>,
    /// Ranks of the modules that match a key.
    #[serde(default)]
    rank_pattern: Option<InOrder<usize>>,
    /// Numerators for the modules that match a key.
    #[serde(default)]
    alpha_pattern: Option<InOrder<f64>>,
    /// Which biases of the base model were trained; must be `none`.
    #[serde(default)]
    bias: Option<String>,
    /// How the factors were initialized.
    #[serde(default)]
    init_lora_weights: Value,
    /// Adapted modules.
    #[serde(default)]
    target_modules: Option<OneOrMany<String>>,
    /// Modules that are left out although they are targets.
    #[serde(default)]
    exclude_modules: Option<OneOrMany<String>>,
    /// Adapted parameters that belong to no linear layer.
    #[serde(default)]
    target_parameters: Option<Vec<String>>,
    /// Layers whose modules are adapted.
    #[serde(default)]
    layers_to_transform: Option<OneOrMany<i64>>,
    /// Names of the lists that `layers_to_transform` counts in.
    #[serde(default)]
    layers_pattern: Option<OneOrMany<String>>,
    /// Everything else.
    #[serde(flatten)]
    other: BTreeMap<String, Value>,
}

/// A value that the file may write alone or in a list.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum OneOrMany<T> {
    /// One value.
    One(
        /// The value itself.
        T,
    ),
    /// A list of values.
    Many(
        /// The values in the order of the file.
        Vec<T>,
    ),
}

impl<T> OneOrMany<T> {
    /// Returns the values as a list.
    fn into_vec(self) -> Vec<T> {
        match self {
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }
}

/// The entries of a JSON object in the order of the file.
#[derive(Debug)]
struct InOrder<V>(
    /// Keys with their values.
    Vec<(String, V)>,
);

impl<'de, V: Deserialize<'de>> Deserialize<'de> for InOrder<V> {
    /// Reads the entries and refuses a key that occurs twice.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> core::result::Result<Self, D::Error> {
        /// Collects the entries of one object.
        struct Entries<V>(
            /// Type of the values, of which the visitor holds none.
            PhantomData<V>,
        );

        impl<'de, V: Deserialize<'de>> Visitor<'de> for Entries<V> {
            /// The entries in order.
            type Value = InOrder<V>;

            /// Names what is expected.
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an object with one value per pattern")
            }

            /// Collects one entry after the other.
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> core::result::Result<Self::Value, A::Error> {
                let mut entries: Vec<(String, V)> = Vec::new();
                let mut known = BTreeSet::new();
                while let Some((key, value)) = map.next_entry::<String, V>()? {
                    if !known.insert(key.clone()) {
                        return Err(serde::de::Error::custom(format!("{key:?} occurs twice")));
                    }
                    entries.push((key, value));
                }
                Ok(InOrder(entries))
            }
        }

        deserializer.deserialize_map(Entries(PhantomData))
    }
}

/// What an adapter's configuration says about its modules.
#[derive(Clone, Debug)]
pub(super) struct PeftConfig {
    /// Rank of modules without an exception.
    rank: usize,
    /// Numerator of the scale of modules without an exception.
    alpha: f64,
    /// Whether the scale is divided by the root of the rank.
    rank_stabilized: bool,
    /// Ranks of the modules that match a pattern; the first match counts.
    ranks: Vec<(Pattern, usize)>,
    /// Numerators for the modules that match a pattern; the first match counts.
    alphas: Vec<(Pattern, f64)>,
    /// Rules for ordinary modules.
    modules: ModuleRules,
    /// Whether `target_modules` is missing.
    ///
    /// PEFT then has a list for some types of base models, which it writes into the
    /// files that it saves.
    has_default_targets: bool,
    /// Entries of `target_parameters`: paths or endings of parameters.
    parameters: Vec<String>,
    /// Name or path of the base model.
    base_model: Option<String>,
    /// Remarks about options that could not be evaluated.
    remarks: Vec<String>,
}

impl PeftConfig {
    /// Reads the options and refuses those that this crate cannot honour.
    ///
    /// # Errors
    ///
    /// Returns the JSON error for a malformed file, and [`Error::Configuration`]
    /// naming the first option that is refused or has no usable value.
    pub(super) fn parse(json: &str, path: &std::path::Path) -> Result<Self> {
        let options: Options =
            serde_json::from_str(json).map_err(|source| Error::json(path, source))?;
        let mut remarks = refuse(&options)?;

        let rank = options.r.unwrap_or(DEFAULT_RANK);
        let alpha = options.lora_alpha.unwrap_or(DEFAULT_RANK as f64);
        let mut compiler = Compiler::default();
        let ranks = compiled(&mut compiler, "rank_pattern", options.rank_pattern)?;
        let alphas = compiled(&mut compiler, "alpha_pattern", options.alpha_pattern)?;
        if rank == 0 || ranks.iter().any(|(_, rank)| *rank == 0) {
            return Err(refusal("r", "a rank must not be zero"));
        }

        let parameters = options.target_parameters.unwrap_or_default();
        let has_default_targets = options.target_modules.is_none();
        let mut select = |option, rule| Selection::new(&mut compiler, option, rule, &mut remarks);
        let modules = ModuleRules {
            selected: options
                .target_modules
                .map_or(Selection::Unknown, |rule| select("target_modules", rule)),
            excluded: options
                .exclude_modules
                .map_or(Selection::Names(Vec::new()), |rule| {
                    select("exclude_modules", rule)
                }),
            layers: LayerRule::new(
                &mut compiler,
                options.layers_to_transform,
                options.layers_pattern,
                &mut remarks,
            ),
        };
        Ok(Self {
            rank,
            alpha,
            rank_stabilized: options.use_rslora.unwrap_or(false),
            ranks,
            alphas,
            modules,
            has_default_targets,
            parameters,
            base_model: options.base_model_name_or_path,
            remarks,
        })
    }

    /// Returns the rank and the scale of a module.
    ///
    /// `name` is the path of the module, or of the parameter if that is adapted
    /// directly.
    pub(super) fn rank_and_scale(&self, name: &str) -> (usize, f64) {
        let rank = first_match(&self.ranks, name).unwrap_or(self.rank);
        let alpha = first_match(&self.alphas, name).unwrap_or(self.alpha);
        (rank, lora_scale(alpha, rank, self.rank_stabilized))
    }

    /// Returns the parameters of `owner` that are adapted directly, without repetition.
    ///
    /// Modules that `target_modules` selects have none: PEFT adapts either a layer or
    /// its parameters.
    pub(super) fn parameters_of(&self, owner: &str) -> Vec<&str> {
        if self.modules.select(owner) == Some(true) {
            return Vec::new();
        }
        let mut parameters: Vec<&str> = self
            .parameters
            .iter()
            .filter_map(|entry| match entry.rsplit_once('.') {
                Some((module, parameter)) => names_module(module, owner).then_some(parameter),
                None => Some(entry.as_str()),
            })
            .collect();
        parameters.sort_unstable();
        parameters.dedup();
        parameters
    }

    /// Returns whether the configuration adapts the module `module` of a model, or
    /// `None` if a rule that cannot be evaluated decides that.
    ///
    /// `stacked` says that the module is a parameter of stacked experts. PEFT looks for
    /// `target_modules` among layers, so only `target_parameters` selects such a one.
    pub(super) fn adapts(&self, module: &str, stacked: bool) -> Option<bool> {
        if stacked {
            let owner = module.rsplit_once('.');
            Some(owner.is_some_and(|(owner, name)| self.parameters_of(owner).contains(&name)))
        } else if self.parameters_of(module).contains(&"weight") {
            Some(true)
        } else {
            self.modules.select(module)
        }
    }

    /// Returns the targets that none of the `modules` of a file corresponds to.
    ///
    /// `layers` are those of the modules that `target_parameters` did not select.
    pub(super) fn unused_targets(&self, modules: &[&str], layers: &[&str]) -> Vec<String> {
        let mut unused = self.modules.unused(layers);
        let has_parameter = |entry: &&String| {
            modules.iter().any(|module| {
                names_module(entry, module) || names_module(entry, &format!("{module}.weight"))
            })
        };
        unused.extend(
            self.parameters
                .iter()
                .filter(|entry| !has_parameter(entry))
                .cloned(),
        );
        unused
    }

    /// Returns the name or path of the base model, if the file has one.
    pub(super) fn base_model(&self) -> Option<&str> {
        self.base_model.as_deref()
    }

    /// Returns remarks about options that could not be evaluated.
    ///
    /// `layers` are the modules of the file that `target_parameters` did not select. An
    /// adapter of bare parameters alone has no use for `target_modules`, so there its
    /// absence is not worth a remark.
    pub(super) fn remarks(&self, layers: &[&str]) -> Vec<String> {
        let mut remarks = self.remarks.clone();
        if self.has_default_targets && (self.parameters.is_empty() || !layers.is_empty()) {
            remarks.push(
                "target_modules is missing, for which PEFT has defaults by the type of the base model".into(),
            );
        }
        remarks
    }
}

/// Rules that select the ordinary modules of a model.
#[derive(Clone, Debug)]
struct ModuleRules {
    /// The modules to adapt.
    selected: Selection,
    /// Modules to leave out.
    excluded: Selection,
    /// The adapted layers; `None` for all.
    layers: Option<LayerRule>,
}

impl ModuleRules {
    /// Applies PEFT's `check_target_module_exists`.
    ///
    /// Layer numbers restrict endings only, not modules that are named in full. Returns
    /// `None` if the answer depends on a rule that cannot be evaluated.
    fn select(&self, module: &str) -> Option<bool> {
        let by_ending = match &self.selected {
            Selection::Names(names) => !names.iter().any(|name| name == module),
            _ => false,
        };
        let layer = match &self.layers {
            Some(rule) if by_ending => rule.adapts(module),
            _ => Some(true),
        };
        let kept = self.excluded.matches(module).map(|excluded| !excluded);
        both(both(self.selected.matches(module), layer), kept)
    }

    /// Returns the targets that select none of the given modules.
    ///
    /// A target that `exclude_modules` takes back, or may take back, is not expected to
    /// select any.
    fn unused(&self, modules: &[&str]) -> Vec<String> {
        match &self.selected {
            Selection::Names(names) => names
                .iter()
                .filter(|name| self.excluded.matches(name) == Some(false))
                .filter(|name| !modules.iter().any(|module| names_module(name, module)))
                .cloned()
                .collect(),
            Selection::Pattern(python, pattern) => {
                if modules.iter().any(|module| pattern.matches(module)) {
                    Vec::new()
                } else {
                    vec![python.clone()]
                }
            }
            Selection::Unknown => Vec::new(),
        }
    }
}

/// Returns whether both conditions hold, or `None` if an unknown one decides.
fn both(left: Option<bool>, right: Option<bool>) -> Option<bool> {
    match (left, right) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

/// The layers that `layers_to_transform` selects.
#[derive(Clone, Debug)]
struct LayerRule {
    /// Numbers of the adapted layers.
    numbers: Vec<i64>,
    /// Expressions that find the number of a module's layer; the first match counts.
    ///
    /// `None` stands for one that cannot be evaluated.
    finders: Vec<Option<Pattern>>,
}

impl LayerRule {
    /// Prepares the rule, or returns `None` if all layers are adapted.
    ///
    /// Without `layers_pattern`, a layer is a position in any list.
    fn new(
        compiler: &mut Compiler,
        numbers: Option<OneOrMany<i64>>,
        lists: Option<OneOrMany<String>>,
        remarks: &mut Vec<String>,
    ) -> Option<Self> {
        let numbers = numbers?.into_vec();
        if numbers.is_empty() {
            return None;
        }
        let mut lists = match lists {
            Some(OneOrMany::One(list)) if list.is_empty() => Vec::new(),
            lists => lists.map(OneOrMany::into_vec).unwrap_or_default(),
        };
        if lists.is_empty() {
            lists.push(ANY_LIST.to_owned());
        }
        let mut finders = Vec::with_capacity(lists.len());
        for list in lists {
            let finder = compiler.layer(&list).map_err(|reason| {
                remarks.push(format!(
                    "layers_pattern {list:?} cannot be evaluated: {reason}"
                ));
            });
            finders.push(finder.ok());
        }
        Some(Self { numbers, finders })
    }

    /// Returns whether the layer of a module is adapted.
    ///
    /// Returns `None` if an expression that cannot be evaluated comes before the first
    /// match.
    fn adapts(&self, module: &str) -> Option<bool> {
        for finder in &self.finders {
            if let Some(layer) = finder.as_ref()?.number(module) {
                return Some(self.numbers.contains(&layer));
            }
        }
        Some(false)
    }
}

/// How modules are selected.
#[derive(Clone, Debug)]
enum Selection {
    /// By exact names or by endings that begin after a dot.
    Names(
        /// The names and endings.
        Vec<String>,
    ),
    /// By an expression for the whole name.
    Pattern(
        /// Source of the expression, which the coverage report quotes.
        String,
        /// The compiled expression.
        Pattern,
    ),
    /// By a rule that this reader cannot evaluate, on which there is a remark.
    Unknown,
}

impl Selection {
    /// Prepares the rule of one option.
    ///
    /// Files are read without knowing the rule, so one that cannot be evaluated only
    /// adds a remark.
    fn new(
        compiler: &mut Compiler,
        option: &str,
        value: OneOrMany<String>,
        remarks: &mut Vec<String>,
    ) -> Self {
        let python = match value {
            OneOrMany::Many(names) => return Self::Names(names),
            OneOrMany::One(python) => python,
        };
        if python.is_empty() {
            return Self::Names(Vec::new());
        }
        if option == "target_modules" && python.eq_ignore_ascii_case("all-linear") {
            remarks.push(format!(
                "{option} is all-linear, which depends on Python classes"
            ));
            return Self::Unknown;
        }
        match compiler.whole(&python) {
            Ok(pattern) => Self::Pattern(python, pattern),
            Err(reason) => {
                remarks.push(format!("{option} {python:?} cannot be evaluated: {reason}"));
                Self::Unknown
            }
        }
    }

    /// Returns whether the rule matches a module, if it can be evaluated.
    fn matches(&self, module: &str) -> Option<bool> {
        match self {
            Self::Names(names) => Some(names.iter().any(|name| names_module(name, module))),
            Self::Pattern(_, pattern) => Some(pattern.matches(module)),
            Self::Unknown => None,
        }
    }
}

/// Refuses options that would make `s D U` a wrong reading of the file.
///
/// Returns remarks about unknown options that hold only a number.
fn refuse(options: &Options) -> Result<Vec<String>> {
    match options.peft_type.as_deref() {
        Some("LORA") => {}
        Some(kind) => {
            return Err(refusal(
                "peft_type",
                format!("{kind} adapters are not supported, only LORA"),
            ));
        }
        None => return Err(refusal("peft_type", "the file does not say LORA")),
    }
    if let Some(bias) = options.bias.as_deref().filter(|bias| *bias != "none") {
        return Err(refusal(
            "bias",
            format!("{bias:?} is not supported: the file replaces biases of the base model"),
        ));
    }
    check_initialization(&options.init_lora_weights)?;
    let mut remarks = Vec::new();
    for (option, value) in &options.other {
        if INFORMATION.contains(&option.as_str()) || !is_set(value) {
            continue;
        }
        if let Some((_, meaning)) = REFUSED.iter().find(|(refused, _)| refused == option) {
            return Err(refusal(option, format!("is not supported: {meaning}")));
        }
        if value.is_number() {
            remarks.push(format!("the option {option} = {value} is unknown"));
        } else {
            return Err(refusal(
                option,
                "is no option of PEFT 0.18.1, so its effect is unknown",
            ));
        }
    }
    Ok(remarks)
}

/// Requires an initialization that left the base weights alone.
///
/// Most only draw the factors, which the file replaces anyway. Others also subtract the
/// first product `s D U` from the base weights, once when the adapter is created and
/// again when PEFT loads it, or quantize them. PEFT 0.18.1 raises an error for any value
/// that is not listed here.
///
/// # Errors
///
/// Returns [`Error::Configuration`] naming the value.
fn check_initialization(value: &Value) -> Result<()> {
    let reason = match value {
        Value::Bool(true) => return Ok(()),
        value if !is_set(value) => return Ok(()),
        Value::String(name)
            if matches!(name.as_str(), "eva" | "orthogonal")
                || name.eq_ignore_ascii_case("gaussian") =>
        {
            return Ok(());
        }
        Value::String(name)
            if name.starts_with("pissa")
                || name.starts_with("corda")
                || name.eq_ignore_ascii_case("olora") =>
        {
            "it also changes the weights of the base model; PEFT's save_pretrained converts such an adapter to a plain one if it gets path_initial_model_for_weight_conversion"
        }
        Value::String(name) if name == "loftq" => {
            "it also replaces the weights of the base model by quantized ones"
        }
        _ => "it is no initialization of PEFT 0.18.1, so its effect on the base model is unknown",
    };
    Err(refusal(
        "init_lora_weights",
        format!("{value} is not supported: {reason}"),
    ))
}

/// Returns whether a value switches an option on.
fn is_set(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::Bool(true) | Value::Number(_) => true,
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// Builds the error for one option.
fn refusal(option: &str, reason: impl Into<String>) -> Error {
    Error::configuration(format!("adapter_config.{option}"), reason)
}

/// Compiles the keys of `rank_pattern` or `alpha_pattern`.
fn compiled<V>(
    compiler: &mut Compiler,
    option: &str,
    entries: Option<InOrder<V>>,
) -> Result<Vec<(Pattern, V)>> {
    let entries = entries.map(|entries| entries.0).unwrap_or_default();
    entries
        .into_iter()
        .map(|(key, value)| {
            compiler
                .ending(&key)
                .map(|pattern| (pattern, value))
                .map_err(|reason| {
                    refusal(
                        option,
                        format!("the key {key:?} cannot be evaluated: {reason}"),
                    )
                })
        })
        .collect()
}

/// Returns the value of the first pattern that matches `name`.
fn first_match<V: Copy>(patterns: &[(Pattern, V)], name: &str) -> Option<V> {
    patterns
        .iter()
        .find(|(pattern, _)| pattern.matches(name))
        .map(|(_, value)| *value)
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
