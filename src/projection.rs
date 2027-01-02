//! The linear map used by every model: one matrix, an optional bias, and adapters.
//!
//! A [`Projection`] maps activation rows `x: [.., I]` to
//!
//! `y = x W + b + Σ_a s_a g_a (x D_a) U_a`,
//!
//! with weight `W: [I, O]`, optional bias `b: [O]`, and one low-rank term per
//! attached adapter `a` ([`LowRank`], `D_a: [I, r_a]`, `U_a: [r_a, O]`, scale
//! `s_a`, strength `g_a`), added in attachment order. [`operations::linear`]
//! evaluates it. A batch may give each of its rows its own weight for every
//! adapter; the module `rows` explains how.
//!
//! # Without adapters
//!
//! A plain projection is Burn's [`Linear`]: the same parameters, initialization,
//! layout mappers and records, and the same single matrix product. Attaching no
//! adapter costs one empty-slice test on the host and no tensor operation.
//!
//! # With adapters
//!
//! The base product is unchanged, so a packed Q4/Q8 weight keeps its packed
//! kernel and is never dequantized; the low-rank terms run beside it in the
//! activation dtype. Factors must already have that dtype and the weight's
//! device: evaluation reports a mismatch instead of converting on every call. A
//! frozen base with trainable factors is the usual LoRA training setup, but Burn
//! 0.21 cannot differentiate through a *packed* base (see [`operations`]).
//!
//! # Loading base weights
//!
//! A family's checkpoint loader writes `W` and `b` into the existing projection:
//! adapters stay attached and then adapt the loaded weights. A Burn record instead
//! describes the whole projection, so [`Module::load_record`] leaves exactly the
//! adapters of the record attached.
//!
//! # Code that needs the matrix
//!
//! A few kernels use `W` itself rather than a product with it, for example the
//! absorbed decode of multi-head latent attention, which splits it by head. They
//! must never read [`Projection::weight`] for its values and ignore the adapters:
//! either they add each adapter's products themselves, or they call
//! [`Projection::effective_weight`], or [`Projection::dense_weight`] where a packed
//! weight has to be unpacked. Both include the adapters. A kernel that reads the
//! field takes its numbers from [`operations::unpack`], because GPUs can neither
//! slice nor correctly convert a packed weight in Burn 0.21. Reading the field for
//! its shape, dtype or device is fine: adapters change none of them.
//!
//! # Burn integration
//!
//! Visitors see `weight` and `bias` inside a container called `Struct:Linear`,
//! exactly as for Burn's module. Parameter paths, initialization policies and
//! `burn-store` adapters, which recognize linear weights by that name, therefore
//! need no special case. Adapters appear as `adapters.<index>.down` and
//! `adapters.<index>.up`, and only when attached.

mod low_rank;
mod record;
pub(crate) mod rows;
#[cfg(test)]
pub(crate) mod test_support;

use core::fmt;

use burn::{
    module::{
        AutodiffModule, Content, Devices, DisplaySettings, HasAutodiffModule, Module,
        ModuleDisplay, ModuleDisplayDefault, ModuleMapper, ModuleVisitor, Param,
    },
    nn::Linear,
    tensor::{
        DType, Tensor,
        backend::{AutodiffBackend, Backend},
    },
};

use crate::{Error, Result, checkpoint, operations};
use rows::InputRows;

pub use low_rank::{LowRank, LowRankRecord, LowRankRecordItem};
pub use record::{ProjectionRecord, ProjectionRecordItem};

/// Container name under which Burn's visitors see a projection's fields.
///
/// Initialization policies and `burn-store` adapters recognize linear weights by
/// the name of Burn's own module, so a projection reports that name.
const CONTAINER: &str = "Struct:Linear";

/// A linear map `y = x W + b + Σ_a s_a g_a (x D_a) U_a` with optional adapters.
///
/// Evaluate it with [`operations::linear`]. Convert Burn's module with [`From`]
/// and back with [`Projection::into_linear`]. See the [module documentation](self)
/// for the contracts.
#[derive(Clone, Debug)]
pub struct Projection<B: Backend> {
    /// Matrix `W`, `[input, output]`, dense or packed Q4/Q8.
    ///
    /// Read it for shape, dtype and device only; its values miss the adapters
    /// (use [`Self::effective_weight`]).
    pub weight: Param<Tensor<B, 2>>,
    /// Optional bias `b`, `[output]`.
    pub bias: Option<Param<Tensor<B, 1>>>,
    /// Attached adapters in attachment order; empty for a plain projection.
    pub adapters: Vec<LowRank<B>>,
}

impl<B: Backend> Projection<B> {
    /// Creates a plain projection from an `[input, output]` weight and an `[output]` bias.
    ///
    /// Shapes are checked where the projection is evaluated.
    #[must_use]
    pub fn new(weight: Param<Tensor<B, 2>>, bias: Option<Param<Tensor<B, 1>>>) -> Self {
        Self {
            weight,
            bias,
            adapters: Vec::new(),
        }
    }

    /// Returns the input and the output width.
    ///
    /// See [`ProjectionRef::widths`].
    #[must_use]
    pub fn widths(&self) -> [usize; 2] {
        ProjectionRef::from(self).widths()
    }

    /// Returns whether any attached adapter contributes to the output.
    ///
    /// `false` means that `weight` and `bias` alone define the map, so a fast path
    /// may read just those. Disabled adapters do not count.
    #[must_use]
    pub fn is_adapted(&self) -> bool {
        ProjectionRef::from(self).is_adapted()
    }

    /// Returns the matrix this projection applies, `W + Σ_a s_a g_a D_a U_a`.
    ///
    /// Without an active adapter this is the stored weight itself, whether dense
    /// or packed, with no tensor operation. Otherwise every call forms one dense
    /// `[input, output]` product per active adapter, so prefer [`operations::linear`]
    /// wherever a product with activations is enough. Factors are converted to the
    /// weight's dtype. Gradients flow to the weight and to the factors.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendCapability`] when an adapter is active on a packed
    /// weight, which has no dense form to add to, [`Error::Configuration`] when an
    /// active adapter has a scale per batch row, and the shape, device and scale
    /// errors of [`LowRank::new`] for an adapter that does not fit the weight.
    pub fn effective_weight(&self) -> Result<Tensor<B, 2>> {
        ProjectionRef::from(self).merge_into(self.weight.val())
    }

    /// Returns the matrix this projection applies as dense numbers of `dtype`.
    ///
    /// Like [`Self::effective_weight`], but a packed weight is unpacked, with or
    /// without adapters, which are then added to the unpacked numbers. A dense
    /// weight that already has `dtype` and no active adapter is returned as it is.
    /// The weight and the factors are converted before they are combined, so no
    /// precision is lost to a narrower stored dtype.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`operations::unpack`] for a packed weight on an autodiff
    /// backend, [`Error::Configuration`] when an active adapter has a scale per batch
    /// row, and the shape, device and scale errors of [`LowRank::new`] for an adapter
    /// that does not fit the weight.
    pub fn dense_weight(&self, dtype: DType) -> Result<Tensor<B, 2>> {
        ProjectionRef::from(self).dense_weight(dtype)
    }

    /// Converts a projection without adapters into Burn's linear module.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] naming the attached adapters, active or
    /// not, because Burn's module cannot represent them.
    pub fn into_linear(self) -> Result<Linear<B>> {
        if !self.adapters.is_empty() {
            let names: Vec<_> = self
                .adapters
                .iter()
                .map(|adapter| adapter.name.as_str())
                .collect();
            return Err(Error::configuration(
                "projection.adapters",
                format!(
                    "Burn's Linear cannot hold the attached adapters ({}); remove them first",
                    names.join(", ")
                ),
            ));
        }
        Ok(Linear {
            weight: self.weight,
            bias: self.bias,
        })
    }
}

impl<B: Backend> From<Linear<B>> for Projection<B> {
    /// Moves the parameters over unchanged, including lazy ones, their ids and mappers.
    fn from(linear: Linear<B>) -> Self {
        Self::new(linear.weight, linear.bias)
    }
}

/// Borrowed operands of a linear map, from a [`Projection`] or Burn's [`Linear`].
///
/// Functions that evaluate a projection take `impl Into<ProjectionRef>`, so
/// modules built on Burn's `Linear` can call them without converting. Borrowing
/// matters for a lazy module: cloning one before its first use would draw a
/// second, different set of random weights.
#[derive(Debug)]
pub struct ProjectionRef<'a, B: Backend> {
    /// Matrix `W`, `[input, output]`, dense or packed.
    pub(crate) weight: &'a Param<Tensor<B, 2>>,
    /// Optional bias `[output]`.
    pub(crate) bias: Option<&'a Param<Tensor<B, 1>>>,
    /// Attached adapters in attachment order.
    adapters: &'a [LowRank<B>],
}

impl<B: Backend> Clone for ProjectionRef<'_, B> {
    /// Borrows the same operands again.
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for ProjectionRef<'_, B> {}

impl<'a, B: Backend> From<&'a Projection<B>> for ProjectionRef<'a, B> {
    /// Borrows the weight, the bias and every attached adapter.
    fn from(projection: &'a Projection<B>) -> Self {
        Self {
            weight: &projection.weight,
            bias: projection.bias.as_ref(),
            adapters: &projection.adapters,
        }
    }
}

impl<'a, B: Backend> From<&'a Linear<B>> for ProjectionRef<'a, B> {
    /// Borrows the weight and the bias; Burn's module has no adapters.
    fn from(linear: &'a Linear<B>) -> Self {
        Self {
            weight: &linear.weight,
            bias: linear.bias.as_ref(),
            adapters: &[],
        }
    }
}

impl<'a, B: Backend> ProjectionRef<'a, B> {
    /// Returns the input and the output width.
    ///
    /// A weight that is still lazy stays so. Burn knows it by the shape of the record, which is
    /// `[output, input]` for the column layout. An exception is a weight with a load mapper of
    /// its own that does more than swap the axes: only drawing it tells its shape.
    #[must_use]
    pub fn widths(&self) -> [usize; 2] {
        checkpoint::drawn_shape(self.weight)
    }

    /// Returns the bias `[output]` that is added to every product.
    #[must_use]
    pub fn bias(&self) -> Option<Tensor<B, 1>> {
        self.bias.map(Param::val)
    }

    /// Returns the matrix that is applied, as dense numbers of `dtype`.
    ///
    /// See [`Projection::dense_weight`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Projection::dense_weight`].
    pub fn dense_weight(&self, dtype: DType) -> Result<Tensor<B, 2>> {
        self.merge_into(operations::unpack(self.weight.val(), dtype)?)
    }

    /// Returns the matrix with every adapter that it can include, and the other adapters.
    ///
    /// An adapter with a scale per batch row is another matrix in every row. It can only
    /// be multiplied with activations, for which the caller gets it back. Without such
    /// adapters the matrix is the one of [`Self::dense_weight`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`operations::unpack`] for a packed weight on an autodiff
    /// backend, and the shape, device and scale errors of adapters that do not fit.
    pub(crate) fn matrix_and_row_adapters(
        &self,
        dtype: DType,
    ) -> Result<(Tensor<B, 2>, Vec<&'a LowRank<B>>)> {
        let weight = operations::unpack(self.weight.val(), dtype)?;
        let (by_row, uniform): (Vec<_>, Vec<_>) = self
            .active_adapters()
            .partition(|adapter| adapter.rows.is_some());
        for adapter in &by_row {
            adapter.validate(weight.dims(), &weight.device())?;
            adapter.validate_range(dtype)?;
        }
        Ok((merge(weight, uniform)?, by_row))
    }

    /// Returns the same map without its bias.
    pub(crate) fn without_bias(mut self) -> Self {
        self.bias = None;
        self
    }

    /// Returns the dtype of the activations that this map takes, if its operands tell it.
    ///
    /// A packed weight does not, but its bias does.
    pub(crate) fn activation_dtype(&self) -> Option<DType> {
        let weight = self.weight.val().dtype();
        [Some(weight), self.bias.map(|bias| bias.val().dtype())]
            .into_iter()
            .flatten()
            .find(|dtype| !matches!(dtype, DType::QFloat(_)))
    }

    /// Returns whether any adapter contributes to the output.
    pub(crate) fn is_adapted(&self) -> bool {
        self.active_adapters().next().is_some()
    }

    /// Returns the matrix and the bias alone.
    pub(crate) fn unadapted(&self) -> ProjectionRef<'a, B> {
        ProjectionRef {
            weight: self.weight,
            bias: self.bias,
            adapters: &[],
        }
    }

    /// Checks every active adapter against flattened `[rows, input]` activations.
    ///
    /// `shape` is the activations' shape before flattening, whose leading axis tells
    /// the batch rows, and `output` the weight's output width. Reads nothing without
    /// an active adapter; runs before the base product so that a bad adapter fails
    /// early.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::fit_adapters`], and an error naming the
    /// adapter and factor for a dtype other than the activations'.
    pub(crate) fn validate_adapters(
        &self,
        activations: &Tensor<B, 2>,
        shape: &[usize],
        output: usize,
    ) -> Result<()> {
        let dtype = activations.dtype();
        self.fit_adapters(&activations.device(), dtype, shape, output)?;
        for adapter in self.active_adapters() {
            adapter.validate_dtype(dtype)?;
        }
        Ok(())
    }

    /// Checks every active adapter against activations of `shape` on `device`.
    ///
    /// `dtype` is the one in which the caller evaluates the terms. Unlike
    /// [`Self::validate_adapters`] this accepts factors of any float dtype, for
    /// callers that convert them.
    ///
    /// # Errors
    ///
    /// Returns an error naming the adapter for a multiplier that is not finite in
    /// `dtype`, a shape that does not fit `[input, output]`, another device, or
    /// scales per row that do not describe the rows of these activations.
    pub(crate) fn fit_adapters(
        &self,
        device: &B::Device,
        dtype: DType,
        shape: &[usize],
        output: usize,
    ) -> Result<()> {
        for adapter in self.active_adapters() {
            let input = shape.last().copied().unwrap_or_default();
            adapter.validate([input, output], device)?;
            adapter.validate_range(dtype)?;
            adapter.validate_rows(InputRows::of(shape))?;
        }
        Ok(())
    }

    /// Adds `Σ_a s_a g_a (x D_a) U_a` to the base `output`, `[rows, output]`.
    ///
    /// `activations` is `x`, `[rows, input]`, accepted by [`Self::fit_adapters`].
    /// Everything is evaluated in its dtype.
    pub(crate) fn add_adapters(
        &self,
        output: Tensor<B, 2>,
        activations: Tensor<B, 2>,
    ) -> Tensor<B, 2> {
        self.active_adapters().fold(output, |output, adapter| {
            output + adapter.term(activations.clone())
        })
    }

    /// Adds every active adapter's dense update to `weight`, in `weight`'s dtype.
    fn merge_into(&self, weight: Tensor<B, 2>) -> Result<Tensor<B, 2>> {
        merge(weight, self.active_adapters())
    }

    /// Iterates over the adapters that contribute to some row, in attachment order.
    pub(crate) fn active_adapters(&self) -> impl Iterator<Item = &'a LowRank<B>> {
        self.adapters.iter().filter(|adapter| adapter.is_active())
    }
}

/// Adds the dense updates of `adapters` to `weight`, in `weight`'s dtype.
fn merge<'a, B: Backend>(
    weight: Tensor<B, 2>,
    adapters: impl IntoIterator<Item = &'a LowRank<B>>,
) -> Result<Tensor<B, 2>> {
    let mut merged = weight;
    for adapter in adapters {
        if matches!(merged.dtype(), DType::QFloat(_)) {
            return Err(Error::BackendCapability(format!(
                "adapter {} is attached to a packed {:?} weight, whose matrix cannot be combined with it; only products with activations (operations::linear) support this pair",
                adapter.name,
                merged.dtype()
            )));
        }
        adapter.validate(merged.dims(), &merged.device())?;
        adapter.validate_range(merged.dtype())?;
        adapter.require_uniform()?;
        let delta = adapter.delta(merged.dtype());
        merged = merged + delta;
    }
    Ok(merged)
}

// ---------------------------------------------------------------------------
// Burn module implementation
//
// Written by hand because `#[derive(Module)]` would name the container after this
// type and always store an adapter list. For a plain projection every method below
// does what the derive generates for Burn's `Linear`.
// ---------------------------------------------------------------------------

/// Visits one field the way `#[derive(Module)]` does.
fn visit_field<B: Backend, M: Module<B>, V: ModuleVisitor<B>>(
    name: &str,
    container: &str,
    field: &M,
    visitor: &mut V,
) {
    visitor.enter_module(name, container);
    field.visit(visitor);
    visitor.exit_module(name, container);
}

/// Maps one field the way `#[derive(Module)]` does.
fn map_field<B: Backend, M: Module<B>, F: ModuleMapper<B>>(
    name: &str,
    container: &str,
    field: M,
    mapper: &mut F,
) -> M {
    mapper.enter_module(name, container);
    let field = field.map(mapper);
    mapper.exit_module(name, container);
    field
}

impl<B: Backend> Module<B> for Projection<B> {
    /// Burn's `LinearRecord` with an adapter list.
    type Record = ProjectionRecord<B>;

    /// Appends the devices of the weight, the bias and the adapter factors.
    ///
    /// Like Burn's modules, this draws the values of lazy parameters.
    fn collect_devices(&self, devices: Devices<B>) -> Devices<B> {
        let devices = self.weight.collect_devices(devices);
        let devices = self.bias.collect_devices(devices);
        self.adapters.collect_devices(devices)
    }

    /// Copies every parameter to `device` as a new autodiff leaf.
    fn fork(self, device: &B::Device) -> Self {
        Self {
            weight: self.weight.fork(device),
            bias: self.bias.fork(device),
            adapters: self.adapters.fork(device),
        }
    }

    /// Moves every parameter to `device` within the current autodiff graph.
    fn to_device(self, device: &B::Device) -> Self {
        Self {
            weight: self.weight.to_device(device),
            bias: self.bias.to_device(device),
            adapters: self.adapters.to_device(device),
        }
    }

    /// Visits `weight`, `bias` and, only if some are attached, `adapters`.
    fn visit<Visitor: ModuleVisitor<B>>(&self, visitor: &mut Visitor) {
        visit_field("weight", CONTAINER, &self.weight, visitor);
        visit_field("bias", CONTAINER, &self.bias, visitor);
        if !self.adapters.is_empty() {
            visit_field("adapters", CONTAINER, &self.adapters, visitor);
        }
    }

    /// Maps the parameters in the order of [`Self::visit`].
    fn map<Mapper: ModuleMapper<B>>(self, mapper: &mut Mapper) -> Self {
        Self {
            weight: map_field("weight", CONTAINER, self.weight, mapper),
            bias: map_field("bias", CONTAINER, self.bias, mapper),
            adapters: if self.adapters.is_empty() {
                self.adapters
            } else {
                map_field("adapters", CONTAINER, self.adapters, mapper)
            },
        }
    }

    /// Restores the saved weight, bias and adapters.
    ///
    /// Weight and bias load as in Burn's `Linear`. The record alone decides which
    /// adapters are attached afterwards: loading an adapted record into a plain
    /// projection attaches its adapters, and loading a plain record detaches any.
    /// To put adapters on saved base weights, load first and attach second. A
    /// saved adapter replaces an attached one of the same name in place, keeping
    /// that one's device and gradient policy; any other moves to the weight's
    /// device.
    fn load_record(self, record: Self::Record) -> Self {
        let device = self.weight.lazy_device();
        let mut attached = self.adapters;
        let adapters = record
            .adapters
            .into_iter()
            .map(|saved| {
                match attached
                    .iter()
                    .position(|adapter| adapter.name == saved.name)
                {
                    Some(index) => attached.remove(index).load_record(saved),
                    None => LowRank::from_record(saved, &device),
                }
            })
            .collect();
        Self {
            weight: self.weight.load_record(record.weight),
            bias: self.bias.load_record(record.bias),
            adapters,
        }
    }

    /// Moves every parameter, with the adapters' multipliers and names, into a record.
    fn into_record(self) -> Self::Record {
        ProjectionRecord {
            weight: self.weight.into_record(),
            bias: self.bias.into_record(),
            adapters: self.adapters.into_record(),
        }
    }
}

impl<B: AutodiffBackend> AutodiffModule<B> for Projection<B> {
    /// The same projection on the backend without gradient tracking.
    type InnerModule = Projection<B::InnerBackend>;

    /// Returns the inference projection, adapters included.
    fn valid(&self) -> Self::InnerModule {
        Projection {
            weight: self.weight.valid(),
            bias: self.bias.valid(),
            adapters: self.adapters.valid(),
        }
    }

    /// Lifts an inference projection back, restoring each parameter's gradient policy.
    fn from_inner(module: Self::InnerModule) -> Self {
        Self {
            weight: AutodiffModule::from_inner(module.weight),
            bias: AutodiffModule::from_inner(module.bias),
            adapters: AutodiffModule::from_inner(module.adapters),
        }
    }
}

impl<B: AutodiffBackend> HasAutodiffModule<B> for Projection<B::InnerBackend> {
    /// The projection on the backend that tracks gradients.
    type TrainModule = Projection<B>;
}

impl<B: Backend> fmt::Display for Projection<B> {
    /// Writes the one-line summary of [`ModuleDisplay::custom_content`].
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&ModuleDisplay::format(self, DisplaySettings::default()))
    }
}

impl<B: Backend> ModuleDisplayDefault for Projection<B> {
    /// Lists every field, for displays that ask for all attributes.
    fn content(&self, content: Content) -> Option<Content> {
        content
            .set_top_level_type("Projection")
            .add("weight", &self.weight)
            .add("bias", &self.bias)
            .add("adapters", &self.adapters)
            .optional()
    }

    /// Counts the entries of the weight, the bias and the adapter factors.
    fn num_params(&self) -> usize {
        Module::num_params(self)
    }
}

impl<B: Backend> ModuleDisplay for Projection<B> {
    /// Keeps the summary on one line, like Burn's `Linear`.
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    /// Lists the fields that Burn's `Linear` shows, then any adapters by name.
    fn custom_content(&self, content: Content) -> Option<Content> {
        let [d_input, d_output] = self.weight.shape().dims();
        let content = content
            .add("d_input", &d_input)
            .add("d_output", &d_output)
            .add("bias", &self.bias.is_some());
        if self.adapters.is_empty() {
            return content.optional();
        }
        let adapters: Vec<_> = self
            .adapters
            .iter()
            .map(|adapter| {
                format!(
                    "{} (rank {}, scale {})",
                    adapter.name,
                    adapter.rank(),
                    adapter.scale
                )
            })
            .collect();
        content.add("adapters", &adapters.join(", ")).optional()
    }
}

#[cfg(test)]
#[path = "projection_tests.rs"]
mod tests;
