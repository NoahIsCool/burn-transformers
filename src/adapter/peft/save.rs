//! Writing an adapter folder that PEFT can load.
//!
//! PEFT rebuilds an adapter from its configuration first and then fills in the
//! tensors, so the configuration must select exactly the modules of the set and give
//! each one its rank and scale:
//!
//! * `target_modules` lists the full paths of linear layers. `target_parameters` does
//!   so for matrices without a layer, [`AdapterModule::parameter`]; a matrix that is the
//!   `weight` of its module then has this name at its end.
//! * `r` and `lora_alpha` are the most frequent rank and numerator. Modules with other
//!   ones are listed in `rank_pattern` and `alpha_pattern`. Their keys are expressions
//!   that PEFT compares with the end of a path, so [`exactly`] anchors and escapes them.
//!
//! PEFT stores `alpha` and computes `s = alpha / r`. [`numerator`] finds an `alpha` that
//! gives the scale of the set back; if no F64 does, `s` changes by one unit in its last
//! place.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
};

use burn::tensor::{DType, Tensor, TensorData, backend::Backend};
use safetensors::{Dtype, View};
use serde_json::{Value, json};

use super::{
    CONFIG_FILE, WEIGHTS_FILE,
    load::stack,
    names::{Factor, factor_name, wrappers, wrapping_order},
};
use crate::{
    Error, Result,
    adapter::{AdapterFactors, AdapterModule, AdapterSet},
};

/// What a written adapter says about its origin.
///
/// PEFT needs neither entry to add an adapter to a model that is already loaded. Its
/// `Auto` classes use them to find the model.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PeftOrigin {
    /// Name or path of the base model.
    pub base_model: Option<String>,
    /// PEFT's name for the task, such as `CAUSAL_LM` or `SEQ_2_SEQ_LM`.
    pub task_type: Option<String>,
}

/// Writes an adapter set as a folder that PEFT 0.18.1 and [`PeftAdapter`] can load.
///
/// The folder is created if necessary, and files of an earlier adapter are replaced once
/// the new ones are complete. Factors keep their dtype. The name of the set is not
/// stored: whoever loads the folder chooses one.
///
/// Read the set of a trained model with [`AdapterTargets::adapter_set`]. PEFT finds
/// modules under the names that Transformers gives them. These are the names of the
/// checkpoint except for experts, which Transformers stacks since version 5, and for
/// Nemotron-H. [`AdapterLayout::naming`] chooses other names:
///
/// ```no_run
/// use burn::backend::Flex;
/// use transformers::adapter::{AdapterTargets, PeftOrigin, save_peft};
///
/// /// Saves an adapter of Qwen3-MoE for Transformers 5.
/// fn save(model: &impl AdapterTargets<Flex>) -> transformers::Result<()> {
///     let stacked = "model.layers.0.mlp.experts.gate_up_proj";
///     let layout = model.adapter_layout()?.naming(stacked)?;
///     let set = model.adapter_set_named("pirate", &layout)?;
///     save_peft(&set, "adapters/pirate", &PeftOrigin::default())
/// }
/// ```
///
/// [`AdapterLayout::naming`]: crate::adapter::AdapterLayout::naming
/// [`PeftAdapter`]: super::PeftAdapter
/// [`AdapterTargets::adapter_set`]: crate::adapter::AdapterTargets::adapter_set
/// [`AdapterTargets::adapter_set_named`]: crate::adapter::AdapterTargets::adapter_set_named
///
/// # Errors
///
/// Returns [`Error::Configuration`] for an empty set, for factors with entries that are
/// not finite, as a diverged training leaves them, for a stack of a single expert, which
/// PEFT would read transposed, for an owner of several stacked parameters whose order is
/// unknown, and for a scale without a finite `alpha`. Returns [`Error::Io`] if a file
/// cannot be written; an earlier adapter in the folder then stays as it was.
pub fn save_peft<B: Backend>(
    set: &AdapterSet<B>,
    folder: impl AsRef<Path>,
    origin: &PeftOrigin,
) -> Result<()> {
    let folder = folder.as_ref();
    let config = configuration(set, origin)?;
    let tensors = tensors(set)?;
    fs::create_dir_all(folder).map_err(|source| Error::io(folder, source))?;

    let weights = folder.join(WEIGHTS_FILE);
    let format = HashMap::from([("format".to_owned(), "pt".to_owned())]);
    let bytes = safetensors::serialize(tensors, Some(format)).map_err(|error| Error::Artifact {
        path: weights.clone(),
        reason: error.to_string(),
    })?;
    let path = folder.join(CONFIG_FILE);
    let json = serde_json::to_vec_pretty(&config).map_err(|source| Error::json(&path, source))?;
    replace([(&weights, &bytes), (&path, &json)])
}

/// Writes files beside their targets and then moves them there.
///
/// No reader sees half a file, and nothing is replaced before all files are complete.
/// Only between the moves can the folder have files of both adapters.
fn replace(files: [(&Path, &[u8]); 2]) -> Result<()> {
    let files = files.map(|(path, bytes)| {
        let mut temporary = path.as_os_str().to_owned();
        temporary.push(".partial");
        (path, PathBuf::from(temporary), bytes)
    });
    let write = || {
        for (_, temporary, bytes) in &files {
            fs::write(temporary, bytes).map_err(|source| Error::io(temporary, source))?;
        }
        for (path, temporary, _) in &files {
            fs::rename(temporary, path).map_err(|source| Error::io(*path, source))?;
        }
        Ok(())
    };
    write().inspect_err(|_| {
        for (_, temporary, _) in &files {
            // A file that is already moved, or was never written, is not there.
            let _ = fs::remove_file(temporary);
        }
    })
}

/// Builds the options that make PEFT recreate the set.
fn configuration<B: Backend>(set: &AdapterSet<B>, origin: &PeftOrigin) -> Result<Value> {
    let modules = set
        .modules()
        .map(|(module, update)| {
            let (rank, scale) = (update.factors.rank(), update.scale);
            let alpha = numerator(scale, rank).ok_or_else(|| {
                Error::configuration(
                    format!("adapter.module.{module}.scale"),
                    format!("{scale} needs a lora_alpha beyond the range of F64 at rank {rank}"),
                )
            })?;
            Ok((option_name(module, update), update, rank, alpha))
        })
        .collect::<Result<Vec<_>>>()?;
    let (Some(rank), Some(alpha)) = (
        most_frequent(modules.iter().map(|(.., rank, _)| *rank as u64)),
        most_frequent(modules.iter().map(|(.., alpha)| alpha.to_bits())),
    ) else {
        return Err(Error::configuration(
            format!("adapter.{}", set.name()),
            "an adapter without modules cannot be saved",
        ));
    };
    let listed = |parameter: bool| -> Vec<&str> {
        let selected = modules
            .iter()
            .filter(|(_, update, ..)| update.parameter == parameter);
        selected.map(|(name, ..)| &**name).collect()
    };
    let mut config = json!({
        "alpha_pattern": modules
            .iter()
            .filter(|(.., other)| other.to_bits() != alpha)
            .map(|(name, .., alpha)| (exactly(name), number(*alpha)))
            .collect::<BTreeMap<_, _>>(),
        "base_model_name_or_path": origin.base_model,
        "bias": "none",
        "fan_in_fan_out": false,
        "inference_mode": true,
        "lora_alpha": number(f64::from_bits(alpha)),
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": rank,
        "rank_pattern": modules
            .iter()
            .filter(|(.., other, _)| *other as u64 != rank)
            .map(|(name, _, rank, _)| (exactly(name), json!(rank)))
            .collect::<BTreeMap<_, _>>(),
        // An empty list, not null, keeps PEFT from choosing modules itself.
        "target_modules": listed(false),
        "task_type": origin.task_type,
    });
    // Versions before 0.17 do not know this option.
    let parameters = listed(true);
    if !parameters.is_empty() {
        config["target_parameters"] = json!(parameters);
    }
    Ok(config)
}

/// Returns the name by which PEFT's options address the matrix of a module.
fn option_name<'m, B: Backend>(module: &'m str, update: &AdapterModule<B>) -> Cow<'m, str> {
    if update.parameter && !is_stacked(update) {
        Cow::Owned(format!("{module}.weight"))
    } else {
        Cow::Borrowed(module)
    }
}

/// Returns whether an update belongs to a parameter that stacks experts.
const fn is_stacked<B: Backend>(update: &AdapterModule<B>) -> bool {
    matches!(update.factors, AdapterFactors::Stacked { .. })
}

/// Returns the value that occurs most often, the smallest one of several.
fn most_frequent(values: impl Iterator<Item = u64>) -> Option<u64> {
    let mut counts = BTreeMap::new();
    for value in values {
        *counts.entry(value).or_insert(0_usize) += 1;
    }
    let highest = counts.values().copied().max()?;
    counts
        .into_iter()
        .find(|(_, count)| *count == highest)
        .map(|(value, _)| value)
}

/// Returns an `alpha` for which `alpha / rank` is the scale.
///
/// Whole numbers are preferred, because that is what people choose. If rounding makes
/// the scale unreachable, the result is `scale · rank`, or `None` if that overflows.
fn numerator(scale: f64, rank: usize) -> Option<f64> {
    let rank = rank as f64;
    let product = scale * rank;
    let candidates = [
        product.round(),
        product,
        product.next_down(),
        product.next_up(),
    ];
    candidates
        .into_iter()
        .find(|alpha| alpha / rank == scale)
        .or(Some(product))
        .filter(|alpha| alpha.is_finite())
}

/// Writes whole numbers without a decimal point, as PEFT's integer options expect.
fn number(value: f64) -> Value {
    // Beyond 2^53 the conversion would not be exact.
    if value.fract() == 0.0 && value.abs() < 9_007_199_254_740_992.0 {
        json!(value as i64)
    } else {
        json!(value)
    }
}

/// Returns the expression that matches a module path and nothing else.
///
/// The path is escaped like Python's `re.escape` does it. Without the leading `^`, the
/// key `lm_head` would also match `draft.lm_head`.
fn exactly(path: &str) -> String {
    let mut pattern = String::with_capacity(path.len() + 8);
    pattern.push('^');
    for character in path.chars() {
        if "()[]{}?*+-|^$\\.&~# \t\n\r\x0b\x0c".contains(character) {
            pattern.push('\\');
        }
        pattern.push(character);
    }
    pattern
}

/// Returns the factors with PEFT's names and orientation.
fn tensors<B: Backend>(set: &AdapterSet<B>) -> Result<BTreeMap<String, Factors>> {
    // Parameters that one owner stacks, in the order of their wrappers.
    let mut owners: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (module, update) in set.modules() {
        if is_stacked(update) {
            let (owner, parameter) = stacked_parameter(module)?;
            owners.entry(owner).or_default().push(parameter);
        }
    }
    for (owner, parameters) in &mut owners {
        *parameters = wrapping_order(owner, std::mem::take(parameters))?;
    }

    let mut tensors = BTreeMap::new();
    for (module, update) in set.modules() {
        let (owner, depth, a, b) = match &update.factors {
            AdapterFactors::Matrix { down, up } => {
                (module, 0, down.clone().transpose(), up.clone().transpose())
            }
            AdapterFactors::Stacked { first, second } => {
                if first.dims()[0] < 2 {
                    return Err(Error::configuration(
                        format!("adapter.module.{module}"),
                        "PEFT 0.18.1 would read the factors of a single stacked expert transposed",
                    ));
                }
                let (owner, parameter) = stacked_parameter(module)?;
                let order = &owners[owner];
                let position = order.iter().position(|name| *name == parameter);
                let depth = wrappers(position.unwrap_or(0), order.len());
                let (a, b) = stack(first.clone(), second.clone());
                (owner, depth, a, b)
            }
        };
        for (factor, matrix) in [(Factor::A, a), (Factor::B, b)] {
            let name = factor_name(owner, depth, factor);
            let factors = Factors::new(&name, matrix)?;
            tensors.insert(name, factors);
        }
    }
    Ok(tensors)
}

/// Splits the name of a stacked parameter into its owner and its own name.
fn stacked_parameter(module: &str) -> Result<(&str, &str)> {
    module.rsplit_once('.').ok_or_else(|| {
        Error::configuration(
            format!("adapter.module.{module}"),
            "a stacked parameter needs the name of the module that owns it",
        )
    })
}

/// One factor on the host, ready to be written.
struct Factors {
    /// Dtype of the file.
    dtype: Dtype,
    /// Values in row-major order.
    data: TensorData,
}

impl Factors {
    /// Reads the factor that the file calls `name` from its device.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for entries that are not finite, which
    /// [`PeftAdapter`](crate::adapter::PeftAdapter) would refuse to load, and for a dtype
    /// that a file cannot have.
    fn new<B: Backend>(name: &str, matrix: Tensor<B, 2>) -> Result<Self> {
        let error = |reason: String| Error::configuration(format!("adapter.tensor.{name}"), reason);
        let data = matrix.into_data();
        let dtype = match data.dtype {
            DType::F16 => Dtype::F16,
            DType::BF16 => Dtype::BF16,
            DType::F32 => Dtype::F32,
            DType::F64 => Dtype::F64,
            other => return Err(error(format!("factors of dtype {other:?} cannot be saved"))),
        };
        if !data.iter::<f64>().all(f64::is_finite) {
            return Err(error("has entries that are not finite".into()));
        }
        Ok(Self { dtype, data })
    }
}

impl View for Factors {
    /// Returns the dtype of the file.
    fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Returns the two extents.
    fn shape(&self) -> &[usize] {
        &self.data.shape
    }

    /// Returns the little-endian values.
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(self.data.as_bytes())
    }

    /// Returns the number of bytes.
    fn data_len(&self) -> usize {
        self.data.as_bytes().len()
    }
}

#[cfg(test)]
#[path = "save_tests.rs"]
mod tests;
