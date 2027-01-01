//! Turning an adapter set into terms of the projections of one model.
//!
//! Everything that can fail happens here, before the model changes: names are
//! resolved, shapes compared, factors split, converted and checked for overflow. The
//! caller then only pushes finished [`LowRank`] terms, which cannot fail, so a model
//! either gets a whole adapter or stays as it was.

use core::fmt;
use std::collections::BTreeMap;

use burn::{
    module::Param,
    tensor::{Bool, DType, Int, Tensor, TensorData, backend::Backend},
};

use super::{
    AdapterFactors, AdapterLayout, AdapterModule, AdapterSet, AdapterTargets, ModulePath,
    ModuleTarget, OutputColumns, ProjectionTree, StackAxes,
};
use crate::{
    Error, Result,
    projection::{LowRank, ProjectionRef},
};

/// What attaching an adapter did.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AttachReport {
    /// Name of the adapter.
    pub adapter: String,
    /// Number of modules of the set, all of which were found.
    pub modules: usize,
    /// Number of projections that got a term; fused modules count several times.
    pub projections: usize,
    /// Modules whose factors were converted to the dtype of the activations.
    pub converted: Vec<ConvertedModule>,
    /// Whether the adapter is off in every row until
    /// [`AdapterTargets::set_row_scales`] mentions it.
    ///
    /// That is so in a model whose rows already have scales; elsewhere the adapter is on.
    pub awaits_row_scales: bool,
}

/// A module whose factors were stored in another dtype than the model computes in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvertedModule {
    /// Name of the module in the adapter set.
    pub module: String,
    /// Dtype of the factors in the set.
    pub from: DType,
    /// Dtype of the attached factors.
    pub to: DType,
}

impl fmt::Display for AttachReport {
    /// Writes one sentence for a log, with the number of conversions if there are any.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "adapter {} attached to {} projections of {} modules",
            self.adapter, self.projections, self.modules
        )?;
        if self.awaits_row_scales {
            formatter.write_str(", off until the row scales are set again")?;
        }
        if let Some(first) = self.converted.first() {
            write!(
                formatter,
                "; {} of them converted, the first one from {:?} to {:?}",
                self.converted.len(),
                first.from,
                first.to
            )?;
        }
        Ok(())
    }
}

/// What attaching has to know about one projection.
struct Site<B: Backend> {
    /// `[input, output]` of the matrix.
    shape: [usize; 2],
    /// Dtype in which attached factors are stored.
    dtype: DType,
    /// Device of the matrix.
    device: B::Device,
}

/// The projections of a model and the state of its adapters.
struct Sites<B: Backend> {
    /// Projections by path.
    projections: BTreeMap<String, Site<B>>,
    /// Number of batch rows if attached adapters have weights per row.
    rows: Option<usize>,
}

impl<B: Backend> Sites<B> {
    /// Reads the projections of `model`, which must not already have an adapter `name`.
    ///
    /// The adapter `replaced` counts as absent, but its weights per row still tell that
    /// the model serves a batch with several adapters.
    fn read(
        model: &(impl AdapterTargets<B> + ?Sized),
        name: &str,
        replaced: Option<&str>,
    ) -> Result<Self> {
        let activation = model.activation_dtype();
        let mut projections = BTreeMap::new();
        let mut rows = None;
        model.visit_projections(&ModulePath::root(), &mut |path, projection| {
            for adapter in &projection.adapters {
                rows = rows.or(adapter.row_weights().map(<[f64]>::len));
                if replaced == Some(adapter.name.as_str()) {
                    continue;
                }
                if adapter.name == name {
                    return Err(Error::configuration(
                        "adapter.name",
                        format!("{name} is already attached to {path}; detach it, swap it, or rename the new set"),
                    ));
                }
            }
            projections.insert(
                path.to_string(),
                Site {
                    shape: projection.widths(),
                    dtype: ProjectionRef::from(projection)
                        .activation_dtype()
                        .unwrap_or(activation),
                    device: projection.weight.lazy_device(),
                },
            );
            Ok(())
        })?;
        Ok(Self { projections, rows })
    }
}

/// Finished terms by the path of their projection.
pub(super) type Placements<B> = BTreeMap<String, LowRank<B>>;

/// Prepares every term of `set` for `model` without changing the model.
///
/// The adapter `replaced` is about to be detached and does not count as attached.
///
/// # Errors
///
/// Returns an error naming the adapter or the module if the set is empty, the name is
/// taken, a module is unknown or cannot be adapted, a factor does not fit, two modules
/// mean the same projection, or a factor is not finite in the dtype of the activations.
pub(super) fn resolve<B: Backend>(
    model: &(impl AdapterTargets<B> + ?Sized),
    set: &AdapterSet<B>,
    replaced: Option<&str>,
) -> Result<(Placements<B>, AttachReport)> {
    if set.is_empty() {
        return Err(Error::configuration(
            format!("adapter.{}", set.name()),
            "an adapter without modules cannot be attached",
        ));
    }
    let layout = model.adapter_layout()?;
    let sites = Sites::read(model, set.name(), replaced)?;
    let mut placements = Placements::new();
    let mut converted = Vec::new();
    let mut finite = FiniteCheck::default();
    for (module, update) in set.modules() {
        let target = layout.resolve(module)?;
        let site = site_of(&sites, target)?;
        let from = update.factors.dtype();
        let factors = Fitted::new(module, &update.factors, target, site)?;
        if from != site.dtype {
            converted.push(ConvertedModule {
                module: module.to_owned(),
                from,
                to: site.dtype,
            });
        }
        factors.check(module, &mut finite);
        for part in target.parts() {
            let (down, up) = factors.part(part.expert, &part.outputs, target.output());
            let mut term = LowRank::new(
                set.name(),
                Param::from_tensor(down),
                Param::from_tensor(up),
                update.scale,
            )?;
            if let Some(rows) = sites.rows {
                term.set_row_weights(&vec![0.0; rows])?;
            }
            if placements.insert(part.projection.clone(), term).is_some() {
                return Err(Error::configuration(
                    format!("adapter.module.{module}"),
                    format!(
                        "another module of adapter {} already adapts {}",
                        set.name(),
                        part.projection
                    ),
                ));
            }
        }
    }
    finite.finish(|module| {
        Error::configuration(
            format!("adapter.module.{module}"),
            "the factors have entries that are not finite in the dtype of the activations",
        )
    })?;
    let report = AttachReport {
        adapter: set.name().to_owned(),
        modules: set.len(),
        projections: placements.len(),
        converted,
        awaits_row_scales: sites.rows.is_some(),
    };
    Ok((placements, report))
}

/// Returns the first projection of a module, after checking that all of them exist.
fn site_of<'s, B: Backend>(sites: &'s Sites<B>, target: &ModuleTarget) -> Result<&'s Site<B>> {
    let mut first = None;
    for part in target.parts() {
        let site = sites.projections.get(&part.projection).ok_or_else(|| {
            Error::configuration(
                format!("adapter.layout.{}", part.projection),
                "the layout names a projection that the model does not have",
            )
        })?;
        if site.shape != [target.input(), part.outputs.count()] {
            return Err(Error::shape(
                format!("adapter.layout.{}", part.projection),
                format!("[{}, {}]", target.input(), part.outputs.count()),
                format!("{:?}", site.shape),
            ));
        }
        first.get_or_insert(site);
    }
    first.ok_or_else(|| Error::configuration("adapter.layout", "a module has no projection"))
}

/// Factors with the shapes of their module, in the dtype and on the device of the model.
struct Fitted<B: Backend> {
    /// The converted factors, detached from any graph.
    factors: AdapterFactors<B>,
    /// Order of the matrix axes of a stacked parameter.
    axes: StackAxes,
}

impl<B: Backend> Fitted<B> {
    /// Converts factors after comparing their shapes with the module.
    fn new(
        module: &str,
        factors: &AdapterFactors<B>,
        target: &ModuleTarget,
        site: &Site<B>,
    ) -> Result<Self> {
        let (input, output) = (target.input(), target.output());
        let mismatch = |expected: String, actual: String| {
            Err(Error::shape(
                format!("adapter.module.{module}"),
                expected,
                actual,
            ))
        };
        let axes = target.stack().map(|stack| stack.axes);
        match (factors, target.stack()) {
            (AdapterFactors::Matrix { down, up }, None) => {
                let ([found_input, rank], [_, found_output]) = (down.dims(), up.dims());
                if [found_input, found_output] != [input, output] {
                    return mismatch(
                        format!("factors [{input}, r] and [r, {output}]"),
                        format!("[{found_input}, {rank}] and [{rank}, {found_output}]"),
                    );
                }
            }
            (AdapterFactors::Stacked { first, second }, Some(stack)) => {
                let ([experts, left, rank], [_, _, right]) = (first.dims(), second.dims());
                let expected = match stack.axes {
                    StackAxes::InputOutput => [stack.experts, input, output],
                    StackAxes::OutputInput => [stack.experts, output, input],
                };
                if [experts, left, right] != expected {
                    let [experts, a, b] = expected;
                    return mismatch(
                        format!("factors [{experts}, {a}, r] and [{experts}, r, {b}]"),
                        format!(
                            "{:?} and {:?} with rank {rank}",
                            first.dims(),
                            second.dims()
                        ),
                    );
                }
            }
            (AdapterFactors::Matrix { .. }, Some(stack)) => {
                return mismatch(
                    format!("factors for a stack of {} experts", stack.experts),
                    "factors of a single matrix".into(),
                );
            }
            (AdapterFactors::Stacked { first, .. }, None) => {
                return mismatch(
                    "factors of a single matrix".into(),
                    format!("factors for a stack of {} experts", first.dims()[0]),
                );
            }
        }
        Ok(Self {
            factors: match factors {
                AdapterFactors::Matrix { down, up } => AdapterFactors::Matrix {
                    down: fit(down, site),
                    up: fit(up, site),
                },
                AdapterFactors::Stacked { first, second } => AdapterFactors::Stacked {
                    first: fit(first, site),
                    second: fit(second, site),
                },
            },
            axes: axes.unwrap_or(StackAxes::InputOutput),
        })
    }

    /// Queues both factors for the check of finite entries.
    fn check(&self, module: &str, finite: &mut FiniteCheck<B>) {
        match &self.factors {
            AdapterFactors::Matrix { down, up } => {
                finite.push(module, down);
                finite.push(module, up);
            }
            AdapterFactors::Stacked { first, second } => {
                finite.push(module, first);
                finite.push(module, second);
            }
        }
    }

    /// Returns `D` and the selected columns of `U` for one expert.
    ///
    /// Parts of an ordinary matrix share the storage of `D`. Matrices that would be
    /// strided views are copied, since some kernels are slower on those.
    fn part(
        &self,
        expert: usize,
        outputs: &OutputColumns,
        output: usize,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        match &self.factors {
            AdapterFactors::Matrix { down, up } => {
                let up = if outputs.consecutive_from() == Some(0) && outputs.count() == output {
                    up.clone()
                } else {
                    copy_columns(up.clone(), outputs.columns())
                };
                (down.clone(), up)
            }
            AdapterFactors::Stacked { first, second } => {
                let of = |factor: &Tensor<B, 3>| -> Tensor<B, 2> {
                    factor.clone().narrow(0, expert, 1).squeeze_dim(0)
                };
                let (down, up) = match self.axes {
                    StackAxes::InputOutput => (of(first), of(second)),
                    StackAxes::OutputInput => (of(second).transpose(), of(first).transpose()),
                };
                let rank = down.dims()[1];
                (
                    copy_columns(down, 0..rank),
                    copy_columns(up, outputs.columns()),
                )
            }
        }
    }
}

/// Moves a factor to the device and dtype of a projection, outside any graph.
///
/// Burn's `detach` alone is not enough: a trainable leaf stays one, and whatever is
/// computed from it could not become a parameter.
fn fit<B: Backend, const D: usize>(factor: &Tensor<B, D>, site: &Site<B>) -> Tensor<B, D> {
    factor
        .clone()
        .set_require_grad(false)
        .to_device(&site.device)
        .cast(site.dtype)
}

/// Copies the given columns into a new contiguous matrix.
fn copy_columns<B: Backend>(
    matrix: Tensor<B, 2>,
    columns: impl Iterator<Item = usize>,
) -> Tensor<B, 2> {
    let device = matrix.device();
    matrix.select(1, index_tensor(columns, &device))
}

/// Uploads a list of positions.
pub(super) fn index_tensor<B: Backend>(
    positions: impl Iterator<Item = usize>,
    device: &B::Device,
) -> Tensor<B, 1, Int> {
    let positions: Vec<i64> = positions.map(|position| position as i64).collect();
    let count = positions.len();
    Tensor::from_data(TensorData::new(positions, [count]), device)
}

/// Collects checks for finite entries and reads their results together.
///
/// One transfer answers for all tensors of an adapter instead of one per tensor.
pub(super) struct FiniteCheck<B: Backend> {
    /// Names of the checked tensors, one per entry of `flags`.
    names: Vec<String>,
    /// Whether all entries of each tensor are finite, `[1]` each.
    flags: Vec<Tensor<B, 1, Bool>>,
}

impl<B: Backend> Default for FiniteCheck<B> {
    /// Starts without tensors.
    fn default() -> Self {
        Self {
            names: Vec::new(),
            flags: Vec::new(),
        }
    }
}

impl<B: Backend> FiniteCheck<B> {
    /// Queues the check of one tensor.
    pub(super) fn push<const D: usize>(&mut self, name: &str, tensor: &Tensor<B, D>) {
        self.flag(name, tensor.clone().is_finite().all());
    }

    /// Queues a condition that is already on the device, `[1]`.
    pub(super) fn flag(&mut self, name: &str, condition: Tensor<B, 1, Bool>) {
        self.names.push(name.to_owned());
        self.flags.push(condition);
    }

    /// Reads all conditions; the first one that does not hold becomes `error(name)`.
    pub(super) fn finish(self, error: impl FnOnce(&str) -> Error) -> Result<()> {
        if self.flags.is_empty() {
            return Ok(());
        }
        let device = self.flags[0].device();
        let flags = self
            .flags
            .into_iter()
            .map(|flag| flag.to_device(&device))
            .collect();
        let holds: Vec<bool> = Tensor::cat(flags, 0)
            .into_data()
            .convert::<bool>()
            .into_vec()
            .map_err(|_| {
                Error::BackendCapability("failed to read the result of an adapter check".into())
            })?;
        match holds.iter().position(|holds| !holds) {
            Some(failed) => Err(error(&self.names[failed])),
            None => Ok(()),
        }
    }
}

/// Removes the adapter `replaced`, if any, and pushes the prepared terms.
///
/// # Errors
///
/// Returns the errors of the walk, which has none of its own.
pub(super) fn place<B: Backend>(
    model: &mut (impl ProjectionTree<B> + ?Sized),
    replaced: Option<&str>,
    mut placements: Placements<B>,
) -> Result<()> {
    model.visit_projections_mut(&ModulePath::root(), &mut |path, projection| {
        if let Some(replaced) = replaced {
            projection
                .adapters
                .retain(|adapter| adapter.name != replaced);
        }
        projection
            .adapters
            .extend(placements.remove(&path.to_string()));
        Ok(())
    })
}

/// Returns the error for a name that no attached adapter has.
pub(super) fn not_attached(name: &str) -> Error {
    Error::configuration("adapter.name", format!("no adapter {name} is attached"))
}

/// Collects an attached adapter into a set that names the modules of checkpoints.
///
/// See [`AdapterTargets::adapter_set`] for how fused modules are put together.
///
/// # Errors
///
/// Returns [`Error::Configuration`] if no projection has the adapter.
pub(super) fn collect<B: Backend>(
    model: &(impl ProjectionTree<B> + ?Sized),
    layout: &AdapterLayout,
    name: &str,
) -> Result<AdapterSet<B>> {
    let mut terms = BTreeMap::new();
    model.visit_projections(&ModulePath::root(), &mut |path, projection| {
        for adapter in &projection.adapters {
            if adapter.name == name && terms.insert(path.to_string(), adapter.clone()).is_some() {
                return Err(Error::configuration(
                    format!("adapter.{name}"),
                    format!("{path} has two terms of this name"),
                ));
            }
        }
        Ok(())
    })?;
    if terms.is_empty() {
        return Err(not_attached(name));
    }
    let mut set = AdapterSet::new(name)?;
    for (module, target) in layout.modules() {
        let parts: Vec<_> = target
            .parts()
            .iter()
            .filter_map(|part| Some((part, terms.remove(&part.projection)?)))
            .collect();
        if !parts.is_empty() {
            let (factors, scale) = super::fuse::fuse(target, &parts)?;
            let update = AdapterModule {
                factors: factors.untracked(),
                scale,
                parameter: target.is_parameter(),
            };
            set.insert_module(module, update)?;
        }
    }
    match terms.keys().next() {
        Some(path) => Err(Error::configuration(
            format!("adapter.{name}"),
            format!("the layout has no module name for {path}"),
        )),
        None => Ok(set),
    }
}

#[cfg(test)]
#[path = "attach_tests.rs"]
mod tests;
