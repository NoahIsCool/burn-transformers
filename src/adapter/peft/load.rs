//! Reading an adapter folder.
//!
//! The tensors pass through the same reader as model checkpoints: the header is
//! checked against [`ArtifactLimits`], every tensor must be expected, and shapes and
//! payload lengths are verified before anything is uploaded. Which tensors to expect
//! follows from their names and the configuration:
//!
//! 1. Every name is taken apart into a module and a factor. Other tensors are errors.
//! 2. The configuration gives the module its rank and scale. The rank must be the one
//!    of the tensors; otherwise the scale `alpha / r` would be wrong.
//! 3. The reader transposes the factors of ordinary modules, `D = Aᵀ` and `U = Bᵀ`.
//!
//! # Stacked experts
//!
//! For a parameter `[experts, first, second]` PEFT keeps the factors of all experts in
//! two matrices, `A: [r · experts, first]` and `B: [second, r · experts]`. It computes
//! (`ParamWrapper.get_delta_weight`)
//!
//! `ΔP[e][i][o] = s Σ_k B[o][k · experts + e] A[e · r + k][i]`.
//!
//! The experts are thus consecutive in the rows of `A` but interleaved in the columns
//! of `B`. In the notation of [`AdapterFactors::Stacked`],
//!
//! `F[e][i][k] = A[e · r + k][i]` and `S[e][k][o] = B[o][k · experts + e]`.

use std::{
    collections::BTreeMap,
    convert::Infallible,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use burn::tensor::{
    DType, Tensor, TensorData,
    backend::{Backend, DTypeUsage},
};

use super::{
    CONFIG_FILE, PeftAdapter, WEIGHTS_FILE,
    config::PeftConfig,
    names::{Factor, FactorName, wrapping_order},
};
use crate::{
    Error, Result,
    adapter::{AdapterFactors, AdapterModule, AdapterSet},
    checkpoint::{
        ArtifactLimits, ArtifactSelection, CheckpointManifest, ExpectedTensor, LoadOptions,
        MappingPlan, TensorDType, TensorInventory, TensorSink, build_load_plan,
        execute_local_load_plan,
    },
    layout,
};

/// Largest accepted `adapter_config.json`, the same bound as for `config.json`.
const MAX_CONFIG_BYTES: u64 = 16 * 1024 * 1024;

/// Name of PEFT's older weights file, a Python pickle.
const PICKLE_FILE: &str = "adapter_model.bin";

/// Reads the folder; see [`PeftAdapter::load_with`].
///
/// # Errors
///
/// Returns an error naming the file, option, module or tensor that is not accepted.
pub(super) fn load<B: Backend>(
    folder: &Path,
    name: String,
    device: &B::Device,
    limits: &ArtifactLimits,
) -> Result<PeftAdapter<B>> {
    let config_path = folder.join(CONFIG_FILE);
    let config = PeftConfig::parse(&read_config(&config_path)?, &config_path)?;
    if !folder.join(WEIGHTS_FILE).exists() && folder.join(PICKLE_FILE).exists() {
        return Err(Error::Artifact {
            path: folder.join(PICKLE_FILE),
            reason: format!(
                "Python pickles can run code and are not read; let PEFT save the adapter again as {WEIGHTS_FILE}"
            ),
        });
    }
    let options = LoadOptions {
        artifact: ArtifactSelection::Single(WEIGHTS_FILE.into()),
        limits: limits.clone(),
        ..LoadOptions::default()
    };
    let manifest = CheckpointManifest::discover(folder, &options)?;
    let updates = updates(&manifest, &config)?;

    let mut expected = Vec::with_capacity(2 * updates.len());
    let mut mappings = MappingPlan::new();
    for update in &updates {
        for tensor in [update.a, update.b] {
            let [rows, columns] = shape_of(tensor)?;
            let shape = if update.experts.is_some() {
                mappings.map(&tensor.name, &tensor.name);
                vec![rows, columns]
            } else {
                mappings.transpose_2d(&tensor.name, &tensor.name);
                vec![columns, rows]
            };
            let dtype = upload_dtype::<B>(tensor, device)?;
            expected.push(ExpectedTensor::new(&tensor.name, shape).with_dtype(dtype));
        }
    }
    let plan = build_load_plan(&manifest, &expected, &mappings, &options)?;
    let mut tensors = Collected::default();
    execute_local_load_plan(&manifest, &plan, &mut tensors).map_err(Error::checkpoint_execution)?;

    let mut set = AdapterSet::new(name)?;
    for update in updates {
        let a = tensors.upload::<B>(&update.a.name, device)?;
        let b = tensors.upload::<B>(&update.b.name, device)?;
        let factors = match update.experts {
            None => AdapterFactors::Matrix { down: a, up: b },
            Some(experts) => unstack(a, b, experts),
        };
        let module = AdapterModule {
            factors,
            scale: update.scale,
            parameter: update.parameter,
        };
        set.insert_module(update.module, module)?;
    }
    Ok(PeftAdapter { set, config })
}

/// Reads the configuration, but never more than [`MAX_CONFIG_BYTES`].
fn read_config(path: &Path) -> Result<String> {
    let file = File::open(path).map_err(|source| Error::io(path, source))?;
    let mut json = String::new();
    file.take(MAX_CONFIG_BYTES + 1)
        .read_to_string(&mut json)
        .map_err(|source| Error::io(path, source))?;
    if json.len() as u64 > MAX_CONFIG_BYTES {
        return Err(Error::Artifact {
            path: PathBuf::from(path),
            reason: format!("the configuration exceeds {MAX_CONFIG_BYTES} bytes"),
        });
    }
    Ok(json)
}

/// The update of one module as the file describes it.
struct Update<'m> {
    /// Name of the module, with the parameter for stacked experts.
    module: String,
    /// Multiplier `s`.
    scale: f64,
    /// Whether `target_parameters` selects it.
    parameter: bool,
    /// Number of stacked experts; `None` for an ordinary matrix.
    experts: Option<usize>,
    /// The tensor `lora_A`.
    a: &'m TensorInventory,
    /// The tensor `lora_B`.
    b: &'m TensorInventory,
}

/// The factors found for one wrapper of a module.
type Pair<'m> = [Option<&'m TensorInventory>; 2];

/// Assigns every tensor of the file to a module and checks the ranks.
///
/// # Errors
///
/// Returns [`Error::Configuration`] or [`Error::Shape`] naming the tensor or module.
fn updates<'m>(manifest: &'m CheckpointManifest, config: &PeftConfig) -> Result<Vec<Update<'m>>> {
    let mut owners: BTreeMap<&str, BTreeMap<usize, Pair<'m>>> = BTreeMap::new();
    let mut adapter = None;
    for (name, tensor) in &manifest.tensors {
        let parsed = FactorName::parse(name)?;
        if *adapter.get_or_insert(parsed.adapter) != parsed.adapter {
            return Err(Error::configuration(
                format!("adapter.tensor.{name}"),
                "the file mixes several adapters; save each one in its own folder",
            ));
        }
        let pair = owners
            .entry(parsed.owner)
            .or_default()
            .entry(parsed.depth)
            .or_default();
        pair[parsed.factor as usize] = Some(tensor);
    }
    let mut updates = Vec::new();
    for (owner, wrappers) in owners {
        for (depth, module) in modules_of(owner, &wrappers, config)?
            .into_iter()
            .enumerate()
        {
            let pair = wrappers.get(&depth).copied().unwrap_or_default();
            updates.push(module.with(pair, config)?);
        }
    }
    Ok(updates)
}

/// A module that a pair of factors belongs to.
struct Assigned {
    /// Name of the module in the adapter set.
    module: String,
    /// Name that the patterns of the configuration are matched with.
    pattern_name: String,
    /// Whether `target_parameters` selects it.
    parameter: bool,
    /// Whether the module is a parameter that stacks experts.
    stacked: bool,
}

/// Returns the modules adapted by the wrappers of `owner`, the outermost one first.
fn modules_of(
    owner: &str,
    wrappers: &BTreeMap<usize, Pair<'_>>,
    config: &PeftConfig,
) -> Result<Vec<Assigned>> {
    let parameters = config.parameters_of(owner);
    let count = wrappers.len();
    let consecutive = wrappers.keys().copied().eq(0..count);
    if parameters.is_empty() || parameters == ["weight"] {
        if count != 1 || !consecutive {
            return Err(Error::configuration(
                format!("adapter.module.{owner}"),
                "has the factors of several parameters, but target_parameters names none of them",
            ));
        }
        let pattern_name = match parameters.first() {
            Some(parameter) => format!("{owner}.{parameter}"),
            None => owner.to_owned(),
        };
        return Ok(vec![Assigned {
            module: owner.to_owned(),
            pattern_name,
            parameter: !parameters.is_empty(),
            stacked: false,
        }]);
    }
    if count != parameters.len() || !consecutive {
        return Err(Error::configuration(
            format!("adapter.module.{owner}"),
            format!(
                "target_parameters selects {} of its parameters, but the file has factors for {count}",
                parameters.len()
            ),
        ));
    }
    let order = wrapping_order(owner, parameters)?;
    Ok(order
        .into_iter()
        .rev()
        .map(|parameter| {
            let name = format!("{owner}.{parameter}");
            Assigned {
                module: name.clone(),
                pattern_name: name,
                parameter: true,
                stacked: true,
            }
        })
        .collect())
}

impl Assigned {
    /// Combines the module with its factors and compares their shapes with its rank.
    fn with<'m>(self, pair: Pair<'m>, config: &PeftConfig) -> Result<Update<'m>> {
        let module = self.module;
        let field = format!("adapter.module.{module}");
        let factor = |factor: Factor| {
            pair[factor as usize].ok_or_else(|| {
                let missing = factor.as_str();
                Error::configuration(field.clone(), format!("the file lacks its {missing}"))
            })
        };
        let (a, b) = (factor(Factor::A)?, factor(Factor::B)?);
        let ([rows, _], [_, columns]) = (shape_of(a)?, shape_of(b)?);
        if rows != columns {
            return Err(Error::shape(
                field,
                "lora_A [r, input] and lora_B [output, r] with one rank",
                format!("{:?} and {:?}", a.shape, b.shape),
            ));
        }
        let (rank, scale) = config.rank_and_scale(&self.pattern_name);
        let experts = if self.stacked {
            let experts = usize::try_from(rows / rank as u64).unwrap_or(usize::MAX);
            if experts as u64 * rank as u64 != rows || experts < 2 {
                return Err(Error::configuration(
                    field,
                    format!(
                        "a stack of at least two experts of rank {rank} needs a multiple of {rank} rows, found {rows}"
                    ),
                ));
            }
            Some(experts)
        } else if rows == rank as u64 {
            None
        } else {
            return Err(Error::configuration(
                field,
                format!(
                    "the configuration gives it the rank {rank}, but its factors have the rank {rows}; the scale alpha / r would be wrong"
                ),
            ));
        };
        Ok(Update {
            module,
            scale,
            parameter: self.parameter,
            experts,
            a,
            b,
        })
    }
}

/// Returns the two extents of a factor, neither of which is zero.
fn shape_of(tensor: &TensorInventory) -> Result<[u64; 2]> {
    match tensor.shape[..] {
        [rows, columns] if rows > 0 && columns > 0 => Ok([rows, columns]),
        _ => Err(Error::shape(
            format!("adapter.tensor.{}", tensor.name),
            "a matrix with entries; adapters of convolutions are not supported",
            format!("{:?}", tensor.shape),
        )),
    }
}

/// Returns the dtype in which a factor is uploaded.
///
/// This is its stored dtype, or F32 if the device cannot hold and convert that one.
fn upload_dtype<B: Backend>(tensor: &TensorInventory, device: &B::Device) -> Result<TensorDType> {
    let dtype = match tensor.dtype {
        TensorDType::F16 => DType::F16,
        TensorDType::BF16 => DType::BF16,
        TensorDType::F32 => DType::F32,
        TensorDType::F64 => DType::F64,
        other => {
            return Err(Error::configuration(
                format!("adapter.tensor.{}", tensor.name),
                format!("a factor needs a dense floating dtype, found {other}"),
            ));
        }
    };
    let usage = B::dtype_usage(device, dtype);
    Ok(if usage.contains(DTypeUsage::Storage) {
        tensor.dtype
    } else {
        TensorDType::F32
    })
}

/// Tensors that the checkpoint reader has verified, by name.
#[derive(Default)]
struct Collected(
    /// Host data in the orientation of the plan.
    BTreeMap<String, TensorData>,
);

impl TensorSink for Collected {
    /// Collecting cannot fail.
    type Error = Infallible;

    /// Keeps one tensor.
    fn write_tensor(
        &mut self,
        target: &str,
        data: TensorData,
    ) -> core::result::Result<(), Self::Error> {
        self.0.insert(target.to_owned(), data);
        Ok(())
    }

    /// Never called: the plan of an adapter file has no aliases.
    fn alias_tensor(
        &mut self,
        _target: &str,
        _source: &str,
    ) -> core::result::Result<(), Self::Error> {
        Ok(())
    }
}

impl Collected {
    /// Uploads one tensor after checking that its entries are finite.
    fn upload<B: Backend>(&mut self, name: &str, device: &B::Device) -> Result<Tensor<B, 2>> {
        let error = |reason: &str| Error::configuration(format!("adapter.tensor.{name}"), reason);
        let data = self
            .0
            .remove(name)
            .ok_or_else(|| error("the reader did not deliver the tensor"))?;
        if !data.iter::<f64>().all(f64::is_finite) {
            return Err(error("has entries that are not finite"));
        }
        let dtype = data.dtype;
        Ok(Tensor::from_data(data, (device, dtype)))
    }
}

/// Splits the factors of stacked experts; see the [module documentation](self).
fn unstack<B: Backend>(a: Tensor<B, 2>, b: Tensor<B, 2>, experts: usize) -> AdapterFactors<B> {
    let ([rows, first], [second, _]) = (a.dims(), b.dims());
    let rank = rows / experts;
    AdapterFactors::Stacked {
        first: layout::reshape(a, [experts, rank, first]).swap_dims(1, 2),
        second: layout::reshape(b, [second, rank, experts]).permute([2, 1, 0]),
    }
}

/// Joins the factors of stacked experts, the inverse of [`unstack`].
pub(super) fn stack<B: Backend>(
    first: Tensor<B, 3>,
    second: Tensor<B, 3>,
) -> (Tensor<B, 2>, Tensor<B, 2>) {
    let ([experts, width, rank], [_, _, output]) = (first.dims(), second.dims());
    (
        first.swap_dims(1, 2).reshape([experts * rank, width]),
        second.permute([2, 1, 0]).reshape([output, rank * experts]),
    )
}

#[cfg(test)]
#[path = "load_tests.rs"]
mod tests;
