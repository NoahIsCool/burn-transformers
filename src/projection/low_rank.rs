//! One low-rank adapter term beside a projection matrix.
//!
//! LoRA (Hu et al., 2021, arXiv:2106.09685) replaces a dense update `ΔW` of an
//! `[I, O]` matrix by two thin factors and a fixed scalar,
//!
//! `ΔW = s · D U`, with `D: [I, r]`, `U: [r, O]` and `r << min(I, O)`.
//!
//! For `T` activation rows `x: [T, I]`, [`LowRank`] evaluates
//! `x ΔW = ((x D) · s) U`. That costs `T · r · (I + O)` multiply-adds instead of
//! `T · I · O`, never forms `ΔW`, and trains only `r · (I + O)` numbers. The
//! scale multiplies the narrow `[T, r]` intermediate, the cheapest of the three
//! mathematically equivalent places.
//!
//! # Orientation
//!
//! This crate multiplies row vectors from the left, `y = x W`. The paper and
//! PEFT write column vectors, `y = W x + s B A x`, with `A: [r, I]` and
//! `B: [O, r]`. Therefore `D = Aᵀ` and `U = Bᵀ`: factors that come from such a
//! file must be transposed.
//!
//! # Scale
//!
//! `s` is a host scalar, usually `alpha / r`, or `alpha / sqrt(r)` for
//! rank-stabilized LoRA. It belongs to the adapter and may differ between the
//! projections of one model. The *strength* `g` multiplies it at run time and is
//! one by default, so that a strength of `0.5` halves the effect of a whole
//! adapter whatever its scales are. Both are configuration rather than trained
//! parameters, but they change the function, so records store them (exactly, as
//! `f64`) together with the adapter's name. A strength of zero disables the
//! adapter without detaching it: neither product runs, and under autodiff its
//! factors then receive no gradient.
//!
//! A batch may also weigh its rows differently, `s g w_b` for row `b`; the module
//! `rows` beside this one explains how. Such weights belong to the calls that
//! follow, not to the adapter, so records omit them.
//!
//! # Precision
//!
//! `x D`, the scaling, the product with `U` and the sum with the base result each
//! round once to the activation dtype. In half precision the scaling multiplies by
//! the unrounded `s · g` in F32, as PyTorch multiplies such a tensor by a number.
//! Rounding `s · g` first would change the strength of the whole adapter, in BF16 by
//! up to one part in 256.

use burn::{
    module::{
        AutodiffModule, Content, Devices, DisplaySettings, HasAutodiffModule, Module,
        ModuleDisplay, ModuleDisplayDefault, ModuleMapper, ModuleVisitor, Param,
    },
    record::Record,
    tensor::{
        DType, Tensor,
        backend::{AutodiffBackend, Backend},
        bf16, f16,
    },
};
use core::fmt;

use super::{
    map_field,
    rows::{InputRows, RowWeights},
    visit_field,
};
use crate::{Error, Result, feed_forward::evaluate_in_f32};

/// Returns whether activations of `dtype` can be multiplied by `value` without
/// rounding `value` to half precision first.
///
/// Every number qualifies for F32 and F64, whose own rounding is the convention for
/// scales in this crate.
pub(super) fn stays_exact(value: f64, dtype: DType) -> bool {
    match dtype {
        DType::F16 => f16::from_f64(value).to_f64() == value,
        DType::BF16 => bf16::from_f64(value).to_f64() == value,
        _ => true,
    }
}

/// Returns whether `value` is finite after rounding to the floating `dtype`.
pub(super) fn stays_finite(value: f64, dtype: DType) -> bool {
    match dtype {
        DType::F64 => value.is_finite(),
        DType::F16 => f16::from_f64(value).is_finite(),
        DType::BF16 => bf16::from_f64(value).is_finite(),
        _ => (value as f32).is_finite(),
    }
}

/// Container name under which Burn's visitors see the two factors.
const CONTAINER: &str = "Struct:LowRank";

/// A named low-rank update `s · g · D U` of an `[input, output]` projection matrix.
///
/// Attach it by pushing it onto [`Projection::adapters`](super::Projection::adapters).
/// As a Burn module its parameters are `down` and `up`; its record also holds the
/// scale, the strength and the name.
#[derive(Clone, Debug)]
pub struct LowRank<B: Backend> {
    /// Down-projection `D`, `[input, rank]` (the transpose of PEFT's `lora_A`).
    pub down: Param<Tensor<B, 2>>,
    /// Up-projection `U`, `[rank, output]` (the transpose of PEFT's `lora_B`).
    pub up: Param<Tensor<B, 2>>,
    /// Finite multiplier `s` that belongs to the adapter, usually `alpha / rank`.
    pub scale: f64,
    /// Finite multiplier `g` chosen at run time; one is "as trained", zero "off".
    pub strength: f64,
    /// Name that identifies the adapter in errors, displays and records.
    pub name: String,
    /// Weights of the batch rows of the next calls; `None` treats all rows alike.
    pub(crate) rows: Option<RowWeights<B>>,
}

/// Saved form of a [`LowRank`]: its factors, scale, strength and name.
///
/// Weights per batch row describe calls rather than the adapter and are not saved.
#[derive(Clone, Debug, Record)]
pub struct LowRankRecord<B: Backend> {
    /// Down-projection `[input, rank]`.
    pub down: Param<Tensor<B, 2>>,
    /// Up-projection `[rank, output]`.
    pub up: Param<Tensor<B, 2>>,
    /// Multiplier that belongs to the adapter.
    pub scale: f64,
    /// Multiplier chosen at run time.
    pub strength: f64,
    /// The adapter's name.
    pub name: String,
}

impl<B: Backend> LowRank<B> {
    /// Creates an adapter from `[input, rank]` and `[rank, output]` factors.
    ///
    /// Factors may still be uninitialized; only their declared shapes and
    /// devices are read here. Their dtype is checked when they are evaluated,
    /// because reading it would draw a lazy factor's random values.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for an empty name, a non-finite scale,
    /// or factors on different devices, and [`Error::Shape`] for a zero rank or
    /// factors whose ranks differ.
    pub fn new(
        name: impl Into<String>,
        down: Param<Tensor<B, 2>>,
        up: Param<Tensor<B, 2>>,
        scale: f64,
    ) -> Result<Self> {
        let [input, _] = down.lazy_shape().dims();
        let [_, output] = up.lazy_shape().dims();
        let device = down.lazy_device();
        let adapter = Self {
            down,
            up,
            scale,
            strength: 1.0,
            name: name.into(),
            rows: None,
        };
        if adapter.name.is_empty() {
            return Err(Error::configuration(
                "adapter.name",
                "an adapter needs a non-empty name",
            ));
        }
        adapter.validate([input, output], &device)?;
        Ok(adapter)
    }

    /// Returns the width `r` of the bottleneck between the two factors.
    #[must_use]
    pub fn rank(&self) -> usize {
        let [_, rank] = self.down.lazy_shape().dims();
        rank
    }

    /// Returns the multiplier `s · g` of the product `D U`.
    #[must_use]
    pub fn multiplier(&self) -> f64 {
        self.scale * self.strength
    }

    /// Returns whether the adapter contributes to the output of some row.
    ///
    /// That is the case when `s · g` is not zero and, if the batch rows have their
    /// own weights, some weight is not zero.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.multiplier() != 0.0 && self.rows.as_ref().is_none_or(RowWeights::is_active)
    }

    /// Gives every batch row of the following calls its own weight for this adapter.
    ///
    /// Row `b` then uses the multiplier `s · g · weights[b]`. The weights stay in
    /// force until they are replaced, [cleared](Self::clear_row_weights), or `s` or
    /// `g` changes, which calls report. Calls must have exactly `weights.len()` rows
    /// and a batch axis, `[batch, .., width]`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for an empty list and for a weight that is
    /// not finite; earlier weights then stay in force.
    pub fn set_row_weights(&mut self, weights: &[f64]) -> Result<()> {
        let factor = self.down.val();
        self.rows = Some(RowWeights::new(
            weights,
            self.multiplier(),
            factor.dtype(),
            &factor.device(),
        )?);
        Ok(())
    }

    /// Treats all batch rows alike again.
    pub fn clear_row_weights(&mut self) {
        self.rows = None;
    }

    /// Returns the weights set by [`Self::set_row_weights`], one per batch row.
    #[must_use]
    pub fn row_weights(&self) -> Option<&[f64]> {
        self.rows.as_ref().map(|rows| &**rows.weights())
    }

    /// Checks multipliers, factor shapes and devices against an `[input, output]` matrix.
    ///
    /// Reads host metadata only. The fields are public, so evaluation repeats
    /// this check instead of trusting the constructor.
    pub(crate) fn validate(&self, [input, output]: [usize; 2], device: &B::Device) -> Result<()> {
        for (field, value) in [("scale", self.scale), ("strength", self.strength)] {
            if !value.is_finite() {
                return Err(Error::configuration(
                    self.field(field),
                    format!("must be finite, found {value}"),
                ));
            }
        }
        let [down_input, rank] = self.down.lazy_shape().dims();
        if down_input != input || rank == 0 {
            return Err(Error::shape(
                self.field("down"),
                format!("[{input}, nonzero_rank]"),
                format!("[{down_input}, {rank}]"),
            ));
        }
        let [up_rank, up_output] = self.up.lazy_shape().dims();
        if up_rank != rank || up_output != output {
            return Err(Error::shape(
                self.field("up"),
                format!("[{rank}, {output}]"),
                format!("[{up_rank}, {up_output}]"),
            ));
        }
        for (factor, parameter) in self.factors() {
            if parameter.lazy_device() != *device {
                return Err(Error::configuration(
                    self.field(factor),
                    format!(
                        "adapter factors must live on {device:?} with the matrix they adapt, found {:?}",
                        parameter.lazy_device()
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Requires `s · g` to be finite in `dtype`, the one in which the term is evaluated.
    ///
    /// The scale and the strength may each be finite and their product not, or the
    /// product may round to infinity. That would turn every entry of the term into
    /// an infinity, or into NaN where the factors are zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] naming the scale of the adapter.
    pub(crate) fn validate_range(&self, dtype: DType) -> Result<()> {
        let multiplier = self.multiplier();
        if stays_finite(multiplier, dtype) {
            return Ok(());
        }
        Err(Error::configuration(
            self.field("scale"),
            format!("the product {multiplier:e} with the strength overflows {dtype:?}"),
        ))
    }

    /// Requires both factors to be stored in the activation `dtype`.
    ///
    /// Evaluation never converts factors: a silent cast on every call would hide
    /// both its cost and its rounding. Whatever loads an adapter converts it once.
    pub(super) fn validate_dtype(&self, dtype: DType) -> Result<()> {
        for (factor, parameter) in self.factors() {
            let found = parameter.val().dtype();
            if found != dtype {
                return Err(Error::BackendCapability(format!(
                    "{} dtype {found:?} must match activation dtype {dtype:?}; convert the adapter once when attaching it",
                    self.field(factor),
                )));
            }
        }
        Ok(())
    }

    /// Requires the weights per row, if any, to describe the rows of the input.
    ///
    /// # Errors
    ///
    /// Returns an error naming the adapter when they describe another number of
    /// rows, or when the input does not say which row its entries belong to.
    pub(crate) fn validate_rows(&self, input: InputRows) -> Result<()> {
        match &self.rows {
            Some(rows) => rows.check(&self.name, self.multiplier(), input),
            None => Ok(()),
        }
    }

    /// Requires one multiplier for the whole batch, as a dense update does.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] naming the adapter when its rows have
    /// their own weights: one matrix cannot represent those.
    pub(crate) fn require_uniform(&self) -> Result<()> {
        if self.rows.is_some() {
            return Err(Error::configuration(
                self.field("rows"),
                "the adapter has a scale per batch row, which one dense matrix cannot represent; clear the row scales first",
            ));
        }
        Ok(())
    }

    /// Evaluates `((x D) · s g) U` for validated `[rows, input]` activations.
    ///
    /// Computes in the dtype of `input` and converts factors of another one.
    pub(super) fn term(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let dtype = input.dtype();
        self.scaled(input.matmul(self.down.val().cast(dtype)))
            .matmul(self.up.val().cast(dtype))
    }

    /// Forms the dense update `(D · s g) U`, `[input, output]`, evaluated in `dtype`.
    ///
    /// The adapter must satisfy [`Self::require_uniform`].
    pub(crate) fn delta(&self, dtype: DType) -> Tensor<B, 2> {
        self.scaled_uniformly(self.down.val().cast(dtype))
            .matmul(self.up.val().cast(dtype))
    }

    /// Multiplies the leading axis of an intermediate by the adapter's multipliers.
    ///
    /// The leading axis is the batch, or the entries accepted by
    /// [`Self::validate_rows`].
    pub(crate) fn scaled<const D: usize>(&self, inner: Tensor<B, D>) -> Tensor<B, D> {
        match &self.rows {
            Some(rows) => rows.scale(inner),
            None => self.scaled_uniformly(inner),
        }
    }

    /// Multiplies an intermediate by `s · g`, skipping the identity.
    ///
    /// Half precision takes the detour through F32 only for a number that it cannot
    /// hold, which the usual powers of two are not.
    fn scaled_uniformly<const D: usize>(&self, inner: Tensor<B, D>) -> Tensor<B, D> {
        let multiplier = self.multiplier();
        if multiplier == 1.0 {
            inner
        } else if stays_exact(multiplier, inner.dtype()) {
            inner * multiplier
        } else {
            evaluate_in_f32(inner, |inner| inner * multiplier)
        }
    }

    /// Returns both factors with their field names, in storage order.
    fn factors(&self) -> [(&'static str, &Param<Tensor<B, 2>>); 2] {
        [("down", &self.down), ("up", &self.up)]
    }

    /// Returns the name under which errors report one field of this adapter.
    fn field(&self, field: &str) -> String {
        format!("adapter.{}.{field}", self.name)
    }
}

impl<B: Backend> LowRank<B> {
    /// Rebuilds a saved adapter on `device`, with new autodiff leaves.
    pub(super) fn from_record(record: LowRankRecord<B>, device: &B::Device) -> Self {
        Self {
            down: record.down.fork(device),
            up: record.up.fork(device),
            scale: record.scale,
            strength: record.strength,
            name: record.name,
            rows: None,
        }
    }
}

impl<B: Backend> Module<B> for LowRank<B> {
    /// Keeps the scale, the strength and the name with the factors.
    type Record = LowRankRecord<B>;

    /// Appends the devices of both factors, drawing lazy ones as Burn's modules do.
    fn collect_devices(&self, devices: Devices<B>) -> Devices<B> {
        let devices = self.down.collect_devices(devices);
        self.up.collect_devices(devices)
    }

    /// Copies both factors to `device` as new autodiff leaves.
    fn fork(self, device: &B::Device) -> Self {
        Self {
            down: self.down.fork(device),
            up: self.up.fork(device),
            rows: self.rows.as_ref().map(|rows| rows.to_device(device)),
            ..self
        }
    }

    /// Moves both factors to `device` within the current autodiff graph.
    fn to_device(self, device: &B::Device) -> Self {
        Self {
            down: self.down.to_device(device),
            up: self.up.to_device(device),
            rows: self.rows.as_ref().map(|rows| rows.to_device(device)),
            ..self
        }
    }

    /// Visits `down`, then `up`; the scale and the name are not parameters.
    fn visit<Visitor: ModuleVisitor<B>>(&self, visitor: &mut Visitor) {
        visit_field("down", CONTAINER, &self.down, visitor);
        visit_field("up", CONTAINER, &self.up, visitor);
    }

    /// Maps `down`, then `up`.
    fn map<Mapper: ModuleMapper<B>>(self, mapper: &mut Mapper) -> Self {
        Self {
            down: map_field("down", CONTAINER, self.down, mapper),
            up: map_field("up", CONTAINER, self.up, mapper),
            ..self
        }
    }

    /// Takes over the record's factors, multipliers and name; the target's devices
    /// and gradient policy stay, as for every Burn parameter. Weights per row are
    /// cleared, since they were set for the replaced adapter.
    fn load_record(self, record: Self::Record) -> Self {
        Self {
            down: self.down.load_record(record.down),
            up: self.up.load_record(record.up),
            scale: record.scale,
            strength: record.strength,
            name: record.name,
            rows: None,
        }
    }

    /// Converts the factors to their save layout and keeps everything but the row weights.
    fn into_record(self) -> Self::Record {
        LowRankRecord {
            down: self.down.into_record(),
            up: self.up.into_record(),
            scale: self.scale,
            strength: self.strength,
            name: self.name,
        }
    }
}

impl<B: AutodiffBackend> AutodiffModule<B> for LowRank<B> {
    /// The same adapter on the backend without gradient tracking.
    type InnerModule = LowRank<B::InnerBackend>;

    /// Returns the inference adapter.
    fn valid(&self) -> Self::InnerModule {
        LowRank {
            down: self.down.valid(),
            up: self.up.valid(),
            scale: self.scale,
            strength: self.strength,
            name: self.name.clone(),
            rows: self.rows.as_ref().map(RowWeights::valid),
        }
    }

    /// Lifts an inference adapter back, restoring each factor's gradient policy.
    fn from_inner(module: Self::InnerModule) -> Self {
        Self {
            down: Param::from_inner(module.down),
            up: Param::from_inner(module.up),
            scale: module.scale,
            strength: module.strength,
            name: module.name,
            rows: module.rows.map(RowWeights::from_inner),
        }
    }
}

impl<B: AutodiffBackend> HasAutodiffModule<B> for LowRank<B::InnerBackend> {
    /// The adapter on the backend that tracks gradients.
    type TrainModule = LowRank<B>;
}

impl<B: Backend> fmt::Display for LowRank<B> {
    /// Writes the one-line summary of [`ModuleDisplay::custom_content`].
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&ModuleDisplay::format(self, DisplaySettings::default()))
    }
}

impl<B: Backend> ModuleDisplayDefault for LowRank<B> {
    /// Lists every field, for displays that ask for all attributes.
    fn content(&self, content: Content) -> Option<Content> {
        content
            .set_top_level_type("LowRank")
            .add("down", &self.down)
            .add("up", &self.up)
            .add("scale", &self.scale)
            .add("strength", &self.strength)
            .add("name", &self.name)
            .optional()
    }

    /// Counts the entries of both factors.
    fn num_params(&self) -> usize {
        Module::num_params(self)
    }
}

impl<B: Backend> ModuleDisplay for LowRank<B> {
    /// Keeps the summary on one line, like Burn's `Linear`.
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    /// Shows the name, the rank and the multipliers instead of both factors.
    fn custom_content(&self, content: Content) -> Option<Content> {
        content
            .add("name", &self.name)
            .add("rank", &self.rank())
            .add("scale", &self.scale)
            .add("strength", &self.strength)
            .optional()
    }
}

#[cfg(test)]
#[path = "low_rank_tests.rs"]
mod tests;
