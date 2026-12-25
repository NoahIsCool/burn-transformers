//! Adapter factors addressed by module name, before they are attached to a model.
//!
//! An [`AdapterSet`] is what an adapter file contains: for some modules of a
//! checkpoint, two thin factors and a scale. It belongs to no model. Attaching it
//! copies the factors into the projections that hold the modules, and one set may
//! be attached to several models.
//!
//! # Orientation
//!
//! This crate multiplies activations from the left, `y = x W`, so an update of an
//! `[input, output]` matrix is `s D U` with `D: [input, r]` and `U: [r, output]`.
//!
//! A stacked parameter holds one matrix per expert, `[experts, first, second]`.
//! Whether `first` is the input or the output depends on the architecture, which a
//! file does not say. Its factors therefore follow the axes of the parameter,
//! `ΔP[e] = s F[e] S[e]` with `F: [experts, first, r]` and `S: [experts, r, second]`,
//! and are turned into `D` and `U` when they are attached: `D = F[e]`, `U = S[e]` if
//! `first` is the input, and `D = S[e]ᵀ`, `U = F[e]ᵀ` if it is the output.

use std::collections::BTreeMap;

use burn::tensor::{DType, Distribution, Tensor, backend::Backend};

use super::{AdapterTargets, ExpertStack, ModulePath, ProjectionTree, StackAxes};
use crate::{Error, Result};

/// The two factors of a module's low-rank update.
#[derive(Clone, Debug)]
pub enum AdapterFactors<B: Backend> {
    /// Update `s D U` of one `[input, output]` matrix.
    Matrix {
        /// Down-projection `D`, `[input, rank]`.
        down: Tensor<B, 2>,
        /// Up-projection `U`, `[rank, output]`.
        up: Tensor<B, 2>,
    },
    /// Updates `s F[e] S[e]` of a stacked `[experts, first, second]` parameter.
    Stacked {
        /// Factors `F` on the side of the first matrix axis, `[experts, first, rank]`.
        first: Tensor<B, 3>,
        /// Factors `S` on the side of the second matrix axis, `[experts, rank, second]`.
        second: Tensor<B, 3>,
    },
}

impl<B: Backend> AdapterFactors<B> {
    /// Returns the rank `r` of the update, per expert for a stacked parameter.
    #[must_use]
    pub fn rank(&self) -> usize {
        match self {
            Self::Matrix { up, .. } => up.dims()[0],
            Self::Stacked { second, .. } => second.dims()[1],
        }
    }

    /// Returns the dtype of the factors.
    #[must_use]
    pub fn dtype(&self) -> DType {
        match self {
            Self::Matrix { down, .. } => down.dtype(),
            Self::Stacked { first, .. } => first.dtype(),
        }
    }

    /// Returns the number of entries of both factors.
    #[must_use]
    pub fn num_params(&self) -> usize {
        match self {
            Self::Matrix { down, up } => down.shape().num_elements() + up.shape().num_elements(),
            Self::Stacked { first, second } => {
                first.shape().num_elements() + second.shape().num_elements()
            }
        }
    }

    /// Copies both factors to `device`.
    #[must_use]
    pub fn to_device(self, device: &B::Device) -> Self {
        match self {
            Self::Matrix { down, up } => Self::Matrix {
                down: down.to_device(device),
                up: up.to_device(device),
            },
            Self::Stacked { first, second } => Self::Stacked {
                first: first.to_device(device),
                second: second.to_device(device),
            },
        }
    }

    /// Removes the factors from any autodiff graph.
    pub(super) fn untracked(self) -> Self {
        match self {
            Self::Matrix { down, up } => Self::Matrix {
                down: down.set_require_grad(false),
                up: up.set_require_grad(false),
            },
            Self::Stacked { first, second } => Self::Stacked {
                first: first.set_require_grad(false),
                second: second.set_require_grad(false),
            },
        }
    }

    /// Checks that the factors have entries and belong together: ranks, experts, dtypes
    /// and devices.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] or [`Error::Configuration`] naming `module`.
    fn validate(&self, module: &str) -> Result<()> {
        let (left, right, fits, dtypes, devices) = match self {
            Self::Matrix { down, up } => {
                let ([input, rank], [up_rank, output]) = (down.dims(), up.dims());
                (
                    format!("[{input}, {rank}]"),
                    format!("[{up_rank}, {output}]"),
                    rank == up_rank && ![input, rank, output].contains(&0),
                    [down.dtype(), up.dtype()],
                    down.device() == up.device(),
                )
            }
            Self::Stacked { first, second } => {
                let ([experts, left, rank], [other_experts, other_rank, right]) =
                    (first.dims(), second.dims());
                (
                    format!("[{experts}, {left}, {rank}]"),
                    format!("[{other_experts}, {other_rank}, {right}]"),
                    experts == other_experts
                        && rank == other_rank
                        && ![experts, left, rank, right].contains(&0),
                    [first.dtype(), second.dtype()],
                    first.device() == second.device(),
                )
            }
        };
        let field = || format!("adapter.module.{module}");
        if !fits {
            return Err(Error::shape(
                field(),
                "two factors with entries, the same experts and one rank",
                format!("{left} and {right}"),
            ));
        }
        if dtypes[0] != dtypes[1] || !dtypes[0].is_float() {
            return Err(Error::configuration(
                field(),
                format!("both factors need one dense floating dtype, found {dtypes:?}"),
            ));
        }
        if !devices {
            return Err(Error::configuration(
                field(),
                "both factors must live on one device",
            ));
        }
        Ok(())
    }
}

/// The update of one module: its factors and their scale.
#[derive(Clone, Debug)]
pub struct AdapterModule<B: Backend> {
    /// The two factors.
    pub factors: AdapterFactors<B>,
    /// Multiplier `s` of their product, usually `alpha / rank`.
    pub scale: f64,
    /// Whether Transformers holds the matrix in a parameter without a linear layer.
    ///
    /// Stacked experts and most routers are such parameters. This changes no result, but
    /// PEFT finds linear layers and bare parameters in different ways, so
    /// [`save_peft`](super::save_peft) has to list them apart.
    pub parameter: bool,
}

/// A named adapter for several modules of a checkpoint.
///
/// Load one from a file with [`PeftAdapter::load`](super::PeftAdapter::load), draw a
/// new one for training with [`LoraConfig::init`], read one back from a model with
/// [`AdapterTargets::adapter_set`], or build one from tensors with [`Self::insert`].
#[derive(Clone, Debug)]
pub struct AdapterSet<B: Backend> {
    /// Name under which the adapter is attached.
    name: String,
    /// Updates by module name.
    modules: BTreeMap<String, AdapterModule<B>>,
}

impl<B: Backend> AdapterSet<B> {
    /// Creates an empty set.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for an empty name.
    pub fn new(name: impl Into<String>) -> Result<Self> {
        Ok(Self {
            name: checked_name(name.into())?,
            modules: BTreeMap::new(),
        })
    }

    /// Returns the name under which the set is attached.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Renames the set, for example to attach the same factors twice.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for an empty name.
    pub fn renamed(self, name: impl Into<String>) -> Result<Self> {
        Ok(Self {
            name: checked_name(name.into())?,
            ..self
        })
    }

    /// Renames the modules, for example for a model class with another prefix.
    ///
    /// ```
    /// use burn::backend::Flex;
    /// use transformers::adapter::AdapterSet;
    ///
    /// /// Moves modules of a causal model to where its multimodal class has them.
    /// fn for_multimodal(set: AdapterSet<Flex>) -> transformers::Result<AdapterSet<Flex>> {
    ///     set.with_module_names(|name| name.replacen("model.", "model.language_model.", 1))
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] if two modules get the same name.
    pub fn with_module_names(self, mut rename: impl FnMut(&str) -> String) -> Result<Self> {
        let mut renamed = Self {
            name: self.name,
            modules: BTreeMap::new(),
        };
        for (module, update) in self.modules {
            renamed.insert_module(rename(&module), update)?;
        }
        Ok(renamed)
    }

    /// Adds the update of the linear layer or stacked parameter `module`.
    ///
    /// Whether the module exists and the factors fit it is checked when the set is
    /// attached to a model.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::insert_module`].
    pub fn insert(
        &mut self,
        module: impl Into<String>,
        factors: AdapterFactors<B>,
        scale: f64,
    ) -> Result<()> {
        let update = AdapterModule {
            parameter: matches!(factors, AdapterFactors::Stacked { .. }),
            factors,
            scale,
        };
        self.insert_module(module, update)
    }

    /// Adds an update, for example one that was taken from another set.
    ///
    /// # Errors
    ///
    /// Returns an error naming the module when it is already present, when its
    /// factors do not belong together, or when the scale is not finite.
    pub fn insert_module(
        &mut self,
        module: impl Into<String>,
        update: AdapterModule<B>,
    ) -> Result<()> {
        let module = module.into();
        update.factors.validate(&module)?;
        let scale = update.scale;
        if !scale.is_finite() {
            return Err(Error::configuration(
                format!("adapter.module.{module}.scale"),
                format!("must be finite, found {scale}"),
            ));
        }
        if self.modules.contains_key(&module) {
            return Err(Error::configuration(
                format!("adapter.module.{module}"),
                format!("adapter {} already has this module", self.name),
            ));
        }
        self.modules.insert(module, update);
        Ok(())
    }

    /// Returns the updates ordered by module name.
    pub fn modules(&self) -> impl ExactSizeIterator<Item = (&str, &AdapterModule<B>)> {
        self.modules
            .iter()
            .map(|(module, update)| (module.as_str(), update))
    }

    /// Returns the update of one module.
    #[must_use]
    pub fn module(&self, module: &str) -> Option<&AdapterModule<B>> {
        self.modules.get(module)
    }

    /// Returns the number of adapted modules.
    #[must_use]
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    /// Returns whether the set adapts nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// Returns the number of entries of all factors.
    #[must_use]
    pub fn num_params(&self) -> usize {
        self.modules
            .values()
            .map(|module| module.factors.num_params())
            .sum()
    }

    /// Copies every factor to `device`.
    #[must_use]
    pub fn to_device(self, device: &B::Device) -> Self {
        Self {
            name: self.name,
            modules: self
                .modules
                .into_iter()
                .map(|(module, update)| {
                    let factors = update.factors.to_device(device);
                    (module, AdapterModule { factors, ..update })
                })
                .collect(),
        }
    }
}

/// Requires a non-empty adapter name.
fn checked_name(name: String) -> Result<String> {
    if name.is_empty() {
        return Err(Error::configuration(
            "adapter.name",
            "an adapter needs a non-empty name",
        ));
    }
    Ok(name)
}

/// Recipe for a new adapter that is going to be trained.
///
/// The down-projection starts uniform in `±1/√w`, where `w` is the width it reads,
/// and the up-projection starts at zero, as in the paper and in PEFT. The new
/// adapter therefore changes nothing until its first update.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraConfig {
    /// Rank `r` of every update.
    pub rank: usize,
    /// Numerator `alpha` of the scale.
    pub alpha: f64,
    /// Divides `alpha` by `√r` (rank-stabilized LoRA) instead of `r`.
    pub rank_stabilized: bool,
    /// Modules to adapt: exact names, or endings that begin after a dot.
    ///
    /// `q_proj` selects every module whose name is `q_proj` or ends in `.q_proj`. An
    /// empty list selects every module of the model.
    pub modules: Vec<String>,
    /// Modules to leave alone although [`Self::modules`] selects them.
    pub excluded: Vec<String>,
}

impl LoraConfig {
    /// Adapts every module, the vocabulary head included, with scale `alpha / rank`.
    #[must_use]
    pub const fn new(rank: usize, alpha: f64) -> Self {
        Self {
            rank,
            alpha,
            rank_stabilized: false,
            modules: Vec::new(),
            excluded: Vec::new(),
        }
    }

    /// Adapts only modules with one of the given names or endings.
    #[must_use]
    pub fn with_modules<S: Into<String>>(mut self, modules: impl IntoIterator<Item = S>) -> Self {
        self.modules = modules.into_iter().map(Into::into).collect();
        self
    }

    /// Never adapts modules with one of the given names or endings.
    #[must_use]
    pub fn without_modules<S: Into<String>>(
        mut self,
        modules: impl IntoIterator<Item = S>,
    ) -> Self {
        self.excluded = modules.into_iter().map(Into::into).collect();
        self
    }

    /// Uses the scale `alpha / √rank` of rank-stabilized LoRA.
    #[must_use]
    pub const fn with_rank_stabilization(mut self) -> Self {
        self.rank_stabilized = true;
        self
    }

    /// Returns the scale of the updates.
    #[must_use]
    pub fn scale(&self) -> f64 {
        lora_scale(self.alpha, self.rank, self.rank_stabilized)
    }

    /// Draws a new adapter for the selected modules of `model`.
    ///
    /// Factors live on the model's device in its activation dtype. They come from
    /// the backend's random generator, so seed that for reproducible runs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a zero rank, an `alpha` that is not
    /// finite, an entry of either list that names no module, or lists that together
    /// select none, and the errors of [`AdapterTargets::adapter_layout`].
    pub fn init<B: Backend>(
        &self,
        name: impl Into<String>,
        model: &(impl AdapterTargets<B> + ?Sized),
    ) -> Result<AdapterSet<B>> {
        if self.rank == 0 || !self.alpha.is_finite() {
            return Err(Error::configuration(
                "adapter.config",
                format!(
                    "needs a nonzero rank and a finite alpha, found {} and {}",
                    self.rank, self.alpha
                ),
            ));
        }
        let mut set = AdapterSet::new(name)?;
        let layout = model.adapter_layout()?;
        let dtype = model.activation_dtype();
        let nothing = |reason| Err(Error::configuration("adapter.config", reason));
        let Some(device) = first_device(model)? else {
            return nothing("the model has no module that can be adapted");
        };
        for (list, patterns) in [("modules", &self.modules), ("excluded", &self.excluded)] {
            let unused = patterns.iter().find(|pattern| {
                !layout
                    .modules()
                    .any(|(module, _)| names_module(pattern, module))
            });
            if let Some(pattern) = unused {
                return Err(Error::configuration(
                    format!("adapter.config.{list}"),
                    format!("{pattern:?} names no module of the model"),
                ));
            }
        }
        for (module, target) in layout.modules() {
            if !self.selects(module) {
                continue;
            }
            let (input, output, rank) = (target.input(), target.output(), self.rank);
            let factors = match target.stack() {
                None => AdapterFactors::Matrix {
                    down: uniform([input, rank], input, dtype, &device),
                    up: Tensor::zeros([rank, output], (&device, dtype)),
                },
                Some(ExpertStack { experts, axes }) => {
                    let (first, second) = match axes {
                        StackAxes::InputOutput => (input, output),
                        StackAxes::OutputInput => (output, input),
                    };
                    AdapterFactors::Stacked {
                        first: uniform([experts, first, rank], first, dtype, &device),
                        second: Tensor::zeros([experts, rank, second], (&device, dtype)),
                    }
                }
            };
            let update = AdapterModule {
                factors,
                scale: self.scale(),
                parameter: target.is_parameter(),
            };
            set.insert_module(module, update)?;
        }
        if set.is_empty() {
            return nothing("every selected module is also excluded");
        }
        Ok(set)
    }

    /// Returns whether the two lists select a module.
    fn selects(&self, module: &str) -> bool {
        let names = |patterns: &[String]| patterns.iter().any(|name| names_module(name, module));
        (self.modules.is_empty() || names(&self.modules)) && !names(&self.excluded)
    }
}

/// Returns the device of a model's first projection, if it has one.
fn first_device<B: Backend>(
    model: &(impl ProjectionTree<B> + ?Sized),
) -> Result<Option<B::Device>> {
    let mut device = None;
    model.visit_projections(&ModulePath::root(), &mut |_, projection| {
        device.get_or_insert_with(|| projection.weight.lazy_device());
        Ok(())
    })?;
    Ok(device)
}

/// Returns the scale `alpha / rank`, or `alpha / √rank` for rank-stabilized LoRA.
pub(super) fn lora_scale(alpha: f64, rank: usize, rank_stabilized: bool) -> f64 {
    let rank = rank as f64;
    alpha / if rank_stabilized { rank.sqrt() } else { rank }
}

/// Returns whether `pattern` is the name `module` or its ending after a dot.
pub(super) fn names_module(pattern: &str, module: &str) -> bool {
    module
        .strip_suffix(pattern)
        .is_some_and(|before| before.is_empty() || before.ends_with('.'))
}

/// Draws entries uniformly from `±1/√width`.
fn uniform<B: Backend, const D: usize>(
    shape: [usize; D],
    width: usize,
    dtype: DType,
    device: &B::Device,
) -> Tensor<B, D> {
    let bound = (width as f64).sqrt().recip();
    Tensor::random(shape, Distribution::Uniform(-bound, bound), (device, dtype))
}

#[cfg(test)]
#[path = "set_tests.rs"]
mod tests;
