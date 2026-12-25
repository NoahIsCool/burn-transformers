//! Where the modules named by checkpoints live in a model.
//!
//! An adapter file names the modules of the checkpoint that it was trained on. This
//! crate's models use other field names for some of them, and some checkpoints store
//! several projections in one matrix:
//!
//! | Checkpoint module | Projections of the model |
//! | --- | --- |
//! | `h.0.attn.c_attn` (GPT-2) | query, key and value, side by side |
//! | `gpt_neox.layers.0.attention.query_key_value` (GPT-NeoX) | the same three, interleaved head by head |
//! | `model.layers.0.mlp.experts.gate_up_proj` (gpt-oss) | gate and up of every expert, columns alternating, in one `[experts, input, output]` tensor |
//!
//! An [`AdapterLayout`] translates. It maps every module name to a [`ModuleTarget`]:
//! the projections that hold the module and the output columns that each of them
//! computes. Families derive it from the mapping plan of their own checkpoint
//! loader, so a name cannot mean one matrix to the loader and another here.
//!
//! # Splitting an adapter
//!
//! A fused matrix is `W = [W_1 | … | W_n]` up to a permutation of its output
//! columns, so its low-rank update splits the same way:
//!
//! `x (D U) = [x D U_1 | … | x D U_n]`, where `U_i` has the columns of part `i`.
//!
//! Every part gets the whole down-projection `D` and its own columns of `U`; the
//! input does not split. [`OutputColumns`] describes which columns those are.
//!
//! # Several names
//!
//! One architecture may be saved under different names, for example with and without
//! the prefix of a multimodal wrapper. A layout keeps every naming scheme that the
//! family accepts. All are recognized when an adapter is attached; the first one is
//! used to name modules when an adapter is written.

use std::collections::BTreeMap;

use burn::tensor::backend::Backend;

use super::{ModulePath, ProjectionTree};
use crate::{
    Error, Result,
    checkpoint::{MappingPlan, TensorOperation},
};

/// Returns the column of a fused output that holds output `output` of one part.
///
/// The part owns blocks of `block` consecutive columns. The first block begins at
/// column `start`, and the next ones follow at distances of `stride` columns.
/// `block` must not be zero.
#[must_use]
pub const fn fused_column(start: usize, block: usize, stride: usize, output: usize) -> usize {
    start + output / block * stride + output % block
}

/// The output columns of a fused matrix that one projection computes, in its order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputColumns {
    /// First column of the part.
    start: usize,
    /// Length of each run of consecutive columns.
    block: usize,
    /// Distance between the first columns of neighbouring runs.
    stride: usize,
    /// Number of columns of the part.
    count: usize,
}

impl OutputColumns {
    /// Returns `count` consecutive columns that begin at `start`.
    #[must_use]
    pub const fn contiguous(start: usize, count: usize) -> Self {
        Self::blocks(start, count, count, count)
    }

    /// Returns `count` columns in runs of `block`, one run every `stride` columns.
    ///
    /// A `block` of one gives every `stride`-th column.
    #[must_use]
    pub const fn blocks(start: usize, block: usize, stride: usize, count: usize) -> Self {
        Self {
            start,
            block,
            stride,
            count,
        }
    }

    /// Returns how many columns the part has.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Returns the columns in the order of the projection's outputs.
    pub fn columns(&self) -> impl Iterator<Item = usize> + use<> {
        let Self {
            start,
            block,
            stride,
            count,
        } = *self;
        (0..count).map(move |output| fused_column(start, block, stride, output))
    }

    /// Returns the first column if the columns are consecutive.
    pub(super) const fn consecutive_from(&self) -> Option<usize> {
        if self.count <= self.block || self.block == self.stride {
            Some(self.start)
        } else {
            None
        }
    }
}

/// Order of the two matrix axes of a stacked `[experts, .., ..]` parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackAxes {
    /// `[experts, input, output]`: activations multiply from the left.
    InputOutput,
    /// `[experts, output, input]`: PyTorch's order for linear layers.
    OutputInput,
}

/// The experts whose matrices one parameter stacks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertStack {
    /// Number of stacked matrices.
    pub experts: usize,
    /// Order of the axes behind the expert axis.
    pub axes: StackAxes,
}

/// One projection inside a module of a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModulePart {
    /// Path of the projection as [`ProjectionTree`] reports it.
    pub projection: String,
    /// Position in a stacked parameter; zero for an ordinary matrix.
    pub expert: usize,
    /// Columns of the module's output that the projection computes.
    pub outputs: OutputColumns,
}

/// A module of a checkpoint and the projections that hold it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleTarget {
    /// Width of the activations that the module reads.
    input: usize,
    /// Width of its whole output.
    output: usize,
    /// The stacked experts, if the module is one parameter for all of them.
    stack: Option<ExpertStack>,
    /// Whether Transformers has no linear layer for the module.
    parameter: bool,
    /// The projections that together hold the module.
    parts: Vec<ModulePart>,
}

impl ModuleTarget {
    /// Describes a module that is exactly the `[input, output]` projection `projection`.
    #[must_use]
    pub fn whole(projection: impl Into<String>, [input, output]: [usize; 2]) -> Self {
        Self {
            input,
            output,
            stack: None,
            parameter: false,
            parts: vec![ModulePart {
                projection: projection.into(),
                expert: 0,
                outputs: OutputColumns::contiguous(0, output),
            }],
        }
    }

    /// Describes an `[input, output]` matrix that several projections share.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] unless every output column belongs to
    /// exactly one part.
    pub fn fused(input: usize, output: usize, parts: Vec<ModulePart>) -> Result<Self> {
        let target = Self {
            input,
            output,
            stack: None,
            parameter: false,
            parts,
        };
        target.validate()?;
        Ok(target)
    }

    /// Describes a parameter that stacks one `[input, output]` matrix per expert.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] unless every output column of every expert
    /// belongs to exactly one part.
    pub fn stacked(
        stack: ExpertStack,
        input: usize,
        output: usize,
        parts: Vec<ModulePart>,
    ) -> Result<Self> {
        let target = Self {
            input,
            output,
            stack: Some(stack),
            parameter: true,
            parts,
        };
        target.validate()?;
        Ok(target)
    }

    /// Returns the width of the activations that the module reads.
    #[must_use]
    pub const fn input(&self) -> usize {
        self.input
    }

    /// Returns the width of the module's whole output.
    #[must_use]
    pub const fn output(&self) -> usize {
        self.output
    }

    /// Returns the stacked experts of a module that is one parameter for all of them.
    #[must_use]
    pub const fn stack(&self) -> Option<ExpertStack> {
        self.stack
    }

    /// Returns whether Transformers holds the matrix in a parameter without a linear layer.
    ///
    /// Stacked experts and most routers are such parameters. The arithmetic is the same,
    /// but adapter files list them apart; see [`AdapterModule::parameter`].
    ///
    /// [`AdapterModule::parameter`]: super::AdapterModule::parameter
    #[must_use]
    pub const fn is_parameter(&self) -> bool {
        self.parameter
    }

    /// Returns the projections that hold the module.
    #[must_use]
    pub fn parts(&self) -> &[ModulePart] {
        &self.parts
    }

    /// Checks that the parts divide the outputs of every expert exactly.
    fn validate(&self) -> Result<()> {
        let experts = self.stack.map_or(1, |stack| stack.experts);
        let mut owned = vec![false; experts.saturating_mul(self.output)];
        let mut total = 0;
        for part in &self.parts {
            if part.outputs.count > 0 && part.outputs.block == 0 {
                return Err(Self::not_a_partition(part));
            }
            for column in part.outputs.columns() {
                let slot = (part.expert < experts && column < self.output)
                    .then(|| &mut owned[part.expert * self.output + column])
                    .filter(|taken| !**taken)
                    .ok_or_else(|| Self::not_a_partition(part))?;
                *slot = true;
                total += 1;
            }
        }
        match self.parts.last() {
            Some(last) if total != owned.len() => Err(Self::not_a_partition(last)),
            Some(_) => Ok(()),
            None => Err(Error::configuration(
                "adapter.layout",
                "a module needs at least one projection",
            )),
        }
    }

    /// Reports a part that leaves a gap, overlaps another one, or reaches too far.
    fn not_a_partition(part: &ModulePart) -> Error {
        Error::configuration(
            format!("adapter.layout.{}", part.projection),
            "the parts of a fused module must cover every output column exactly once",
        )
    }
}

/// Names of the modules that adapters may address in one model.
///
/// A name maps to a [`ModuleTarget`], because some fields of a model are called
/// differently in its checkpoints, and some checkpoints store several projections in one
/// matrix, such as GPT-2's `c_attn`.
///
/// One architecture may be saved under different names, for example with and without the
/// prefix of a multimodal wrapper. All accepted naming schemes are recognized when an
/// adapter is attached. The first one names the modules of an adapter that is written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdapterLayout {
    /// Accepted naming schemes; the first one names modules in written files.
    names: Vec<BTreeMap<String, ModuleTarget>>,
    /// Modules that the checkpoint has but no adapter can address, with the reason.
    refused: BTreeMap<String, &'static str>,
}

/// Names of stacked parameters, each with the matrices whose outputs it joins.
pub(crate) type StackedParameters = [(&'static str, &'static [&'static str])];

/// The stacked parameters of gated experts in Transformers 5.
pub(crate) const GATED_EXPERTS: &StackedParameters = &[
    ("gate_up_proj", &["gate_proj", "up_proj"]),
    ("down_proj", &["down_proj"]),
];

/// The stacked parameters of experts without a gate in Transformers 5.
pub(crate) const UNGATED_EXPERTS: &StackedParameters =
    &[("up_proj", &["up_proj"]), ("down_proj", &["down_proj"])];

/// Why a checkpoint module without a projection in the model cannot be adapted.
const NO_PROJECTION: &str =
    "the model has no projection for it; embeddings and normalizations cannot carry adapters";

/// Why a tied vocabulary head cannot be adapted.
const TIED: &str = "it shares its matrix with the token embedding, so the model has no separate projection to adapt";

impl AdapterLayout {
    /// Names every projection of `model` by its own path.
    ///
    /// This is the layout of a model that no foreign checkpoint describes.
    ///
    /// # Errors
    ///
    /// Returns the errors of the walk over the model.
    pub fn of<B: Backend>(model: &(impl ProjectionTree<B> + ?Sized)) -> Result<Self> {
        let names = projection_shapes(model)?
            .into_iter()
            .map(|(path, shape)| (path.clone(), ModuleTarget::whole(path, shape)))
            .collect();
        Ok(Self {
            names: vec![names],
            refused: BTreeMap::new(),
        })
    }

    /// Adds a module under a name of its own to the first naming scheme.
    ///
    /// An earlier module of that name is replaced.
    #[must_use]
    pub fn with_module(mut self, name: impl Into<String>, target: ModuleTarget) -> Self {
        if self.names.is_empty() {
            self.names.push(BTreeMap::new());
        }
        self.names[0].insert(name.into(), target);
        self
    }

    /// Reads the names from the mapping plan of a family's checkpoint loader.
    ///
    /// Every operation whose targets are projections of `model` names one module:
    /// the source without `.weight`. Some loaders install a target under a name that
    /// is no projection of the model, for example because they split it themselves.
    /// `staged` translates those: it receives the target and returns the projections
    /// that hold it, or `None` for tensors that belong to none.
    ///
    /// # Errors
    ///
    /// Returns the errors of the walk and of `staged`, and [`Error::Configuration`]
    /// for a split that does not fit the projections.
    pub(crate) fn from_plan<B: Backend>(
        model: &(impl ProjectionTree<B> + ?Sized),
        plan: &MappingPlan,
        staged: impl Fn(&str) -> Result<Option<ModuleTarget>>,
    ) -> Result<Self> {
        let shapes = projection_shapes(model)?;
        let mut names = BTreeMap::new();
        let mut refused = BTreeMap::new();
        for operation in plan.operations() {
            match operation {
                TensorOperation::Map { source, target, .. } => {
                    let module = module_name(source);
                    if let Some(&shape) = shapes.get(module_name(target)) {
                        names.insert(
                            module.to_owned(),
                            ModuleTarget::whole(module_name(target), shape),
                        );
                    } else if let Some(parts) = staged(target)? {
                        names.insert(module.to_owned(), parts);
                    } else if source.ends_with(".weight") {
                        refused.insert(module.to_owned(), NO_PROJECTION);
                    }
                }
                TensorOperation::Split {
                    source, targets, ..
                } => {
                    if let Some(target) = side_by_side(&shapes, targets)? {
                        names.insert(module_name(source).to_owned(), target);
                    }
                }
                TensorOperation::DequantizeMxfp4 { target, .. } => {
                    if let Some(parts) = staged(target)? {
                        names.insert(module_name(target).to_owned(), parts);
                    }
                }
                TensorOperation::Alias { target, .. } => {
                    refused.insert(module_name(target).to_owned(), TIED);
                }
                TensorOperation::Concatenate { .. } => {}
            }
        }
        Ok(Self {
            names: vec![names],
            refused,
        })
    }

    /// Marks modules that Transformers implements without a linear layer.
    ///
    /// `select` receives every accepted name. Stacked experts are marked already. See
    /// [`ModuleTarget::is_parameter`].
    #[must_use]
    pub fn with_parameters(mut self, select: impl Fn(&str) -> bool) -> Self {
        for (module, target) in self.names.iter_mut().flatten() {
            target.parameter |= select(module);
        }
        self
    }

    /// Also accepts the names of `other`, after those of this layout.
    #[must_use]
    pub fn or(mut self, other: Self) -> Self {
        for names in other.names {
            if !self.names.contains(&names) {
                self.names.push(names);
            }
        }
        for (module, reason) in other.refused {
            self.refused.entry(module).or_insert(reason);
        }
        self
    }

    /// Writes modules with the names of the scheme that has the module `module`.
    ///
    /// All schemes stay accepted. This matters for files that another program is going
    /// to read, because it may know only one of them.
    ///
    /// # Errors
    ///
    /// Returns the error of [`Self::resolve`] if no scheme has the module.
    pub fn naming(mut self, module: &str) -> Result<Self> {
        self.resolve(module)?;
        if let Some(position) = self
            .names
            .iter()
            .position(|names| names.contains_key(module))
        {
            self.names[..=position].rotate_right(1);
        }
        Ok(self)
    }

    /// Records that the vocabulary head `module` shares the matrix of the embedding.
    ///
    /// Mapping plans that declare the alias record it themselves.
    #[must_use]
    pub(crate) fn with_tied_head(mut self, module: &str) -> Self {
        self.refused.insert(module.to_owned(), TIED);
        self
    }

    /// Also accepts every module under the name that `rename` gives it.
    #[must_use]
    pub(crate) fn or_renamed(self, rename: impl Fn(&str) -> String) -> Self {
        let names = self.names.iter().map(|names| {
            let modules = names.iter();
            modules
                .map(|(module, target)| (rename(module), target.clone()))
                .collect()
        });
        let refused = self.refused.iter();
        let renamed = Self {
            names: names.collect(),
            refused: refused
                .map(|(module, reason)| (rename(module), *reason))
                .collect(),
        };
        self.or(renamed)
    }

    /// Also accepts the experts of a layer as a few stacked parameters.
    ///
    /// Checkpoints name every matrix, `<mlp>.experts.<e>.{gate,up,down}_proj`.
    /// Transformers 5 loads those of one layer into `<mlp>.experts.gate_up_proj`,
    /// `[experts, 2 f, hidden]` with the gate's `f` outputs in front, and
    /// `<mlp>.experts.down_proj`, `[experts, hidden, f]`; experts without a gate have
    /// `up_proj` in place of the first. The added naming scheme has `parameters` in
    /// place of the single matrices of the first scheme.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] if an expert lacks one of its matrices or if
    /// the experts of a layer have different widths.
    pub(crate) fn or_stacked_experts(self, parameters: &StackedParameters) -> Result<Self> {
        let mut names = BTreeMap::new();
        let mut layers: BTreeMap<&str, BTreeMap<(usize, &str), &ModuleTarget>> = BTreeMap::new();
        for (module, target) in self.modules() {
            if let Some((list, expert, matrix)) = expert_matrix(module) {
                layers
                    .entry(list)
                    .or_default()
                    .insert((expert, matrix), target);
            } else {
                names.insert(module.to_owned(), target.clone());
            }
        }
        for (list, matrices) in layers {
            for (parameter, members) in parameters {
                names.insert(
                    format!("{list}.{parameter}"),
                    stacked_matrices(list, &matrices, members)?,
                );
            }
        }
        let stacked = Self {
            names: vec![names],
            refused: BTreeMap::new(),
        };
        Ok(self.or(stacked))
    }

    /// Moves the projections below the field `field` of an enclosing model.
    ///
    /// Module names stay as they are.
    #[must_use]
    pub fn below(mut self, field: &str) -> Self {
        for target in self.names.iter_mut().flat_map(BTreeMap::values_mut) {
            for part in &mut target.parts {
                part.projection = format!("{field}.{}", part.projection);
            }
        }
        self
    }

    /// Returns the modules that files are written with, ordered by name.
    pub fn modules(&self) -> impl Iterator<Item = (&str, &ModuleTarget)> {
        self.names
            .first()
            .into_iter()
            .flatten()
            .map(|(name, target)| (name.as_str(), target))
    }

    /// Finds a module under any accepted name.
    #[must_use]
    pub fn module(&self, name: &str) -> Option<&ModuleTarget> {
        self.names.iter().find_map(|names| names.get(name))
    }

    /// Returns every accepted naming scheme, the one for writing first.
    pub(super) fn schemes(&self) -> &[BTreeMap<String, ModuleTarget>] {
        &self.names
    }

    /// Finds a module and explains a name that has none.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] naming the module, with the reason if the
    /// checkpoint has it but it cannot be adapted, or else with similar names.
    pub fn resolve(&self, name: &str) -> Result<&ModuleTarget> {
        self.module(name).ok_or_else(|| {
            let message = match self.refused.get(name) {
                Some(reason) => format!("cannot carry an adapter: {reason}"),
                None => format!("the model has no such module{}", self.similar(name)),
            };
            Error::configuration(format!("adapter.module.{name}"), message)
        })
    }

    /// Lists a few existing modules, preferably with the same last name.
    fn similar(&self, name: &str) -> String {
        let last = |module: &str| module.rsplit('.').next().unwrap_or_default().to_owned();
        let mut modules: Vec<&str> = self.modules().map(|(module, _)| module).collect();
        modules.sort_by_key(|module| last(module) != last(name));
        modules.truncate(3);
        if modules.is_empty() {
            String::new()
        } else {
            format!("; it has, for example, {}", modules.join(", "))
        }
    }
}

/// Returns a tensor name without its `.weight` suffix.
///
/// Parameters that are not called `weight`, such as stacked experts, keep their name.
pub(crate) fn module_name(tensor: &str) -> &str {
    tensor.strip_suffix(".weight").unwrap_or(tensor)
}

/// Splits `<mlp>.experts.<e>.<matrix>` into the list, the position and the matrix.
fn expert_matrix(module: &str) -> Option<(&str, usize, &str)> {
    let (expert, matrix) = module.rsplit_once('.')?;
    let (list, position) = expert.rsplit_once('.')?;
    let position = position.parse().ok()?;
    list.ends_with(".experts")
        .then_some((list, position, matrix))
}

/// Describes one parameter that stacks the matrices `members` of every expert.
///
/// The outputs of the members lie side by side, and the parameter has PyTorch's order
/// `[experts, output, input]`.
///
/// # Errors
///
/// Returns [`Error::Configuration`] if a matrix is missing or has another width.
fn stacked_matrices(
    list: &str,
    matrices: &BTreeMap<(usize, &str), &ModuleTarget>,
    members: &[&str],
) -> Result<ModuleTarget> {
    let experts = matrices
        .keys()
        .map(|(expert, _)| expert + 1)
        .max()
        .unwrap_or(0);
    let mut parts = Vec::with_capacity(experts.saturating_mul(members.len()));
    let (mut input, mut output) = (0, 0);
    for expert in 0..experts {
        let mut start = 0;
        for member in members {
            let target = matrices.get(&(expert, *member)).ok_or_else(|| {
                Error::configuration(
                    format!("adapter.layout.{list}.{expert}.{member}"),
                    "the checkpoint lacks this matrix of an expert",
                )
            })?;
            parts.extend(target.parts.iter().map(|part| ModulePart {
                projection: part.projection.clone(),
                expert,
                outputs: OutputColumns::contiguous(start, target.output),
            }));
            input = target.input;
            start += target.output;
        }
        output = start;
    }
    let stack = ExpertStack {
        experts,
        axes: StackAxes::OutputInput,
    };
    ModuleTarget::stacked(stack, input, output, parts)
}

/// Returns the `[input, output]` shape of every projection of a model by path.
///
/// # Errors
///
/// Returns the errors of the walk.
pub(crate) fn projection_shapes<B: Backend>(
    model: &(impl ProjectionTree<B> + ?Sized),
) -> Result<BTreeMap<String, [usize; 2]>> {
    let mut shapes = BTreeMap::new();
    model.visit_projections(&ModulePath::root(), &mut |path, projection| {
        shapes.insert(path.to_string(), projection.widths());
        Ok(())
    })?;
    Ok(shapes)
}

/// Describes a tensor that the loader splits into consecutive projections.
///
/// Returns `None` for other splits, such as those of biases.
///
/// # Errors
///
/// Returns [`Error::Configuration`] if the parts read different inputs or do not
/// have the widths of the split.
fn side_by_side(
    shapes: &BTreeMap<String, [usize; 2]>,
    targets: &[(String, u64)],
) -> Result<Option<ModuleTarget>> {
    let Some(&[input, _]) = targets
        .first()
        .and_then(|(target, _)| shapes.get(module_name(target)))
    else {
        return Ok(None);
    };
    let mut parts = Vec::with_capacity(targets.len());
    let mut start = 0;
    for (target, width) in targets {
        let projection = module_name(target);
        let found = shapes.get(projection).copied();
        let count = usize::try_from(*width).unwrap_or(usize::MAX);
        if found != Some([input, count]) {
            return Err(Error::configuration(
                format!("adapter.layout.{projection}"),
                format!("the checkpoint splits off [{input}, {count}], the model has {found:?}"),
            ));
        }
        parts.push(ModulePart {
            projection: projection.to_owned(),
            expert: 0,
            outputs: OutputColumns::contiguous(start, count),
        });
        start += count;
    }
    ModuleTarget::fused(input, start, parts).map(Some)
}

#[cfg(test)]
#[path = "layout_tests.rs"]
mod tests;
