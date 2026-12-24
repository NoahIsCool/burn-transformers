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
//! rank-stabilized LoRA. It is configuration rather than a trained parameter,
//! but it changes the learned function, so records store it (exactly, as `f64`)
//! together with the adapter's name. A scale of zero disables the adapter
//! without detaching it: neither product runs, and under autodiff its factors
//! then receive no gradient.

use burn::{
    module::{
        AutodiffModule, Content, Devices, DisplaySettings, HasAutodiffModule, Module,
        ModuleDisplay, ModuleDisplayDefault, ModuleMapper, ModuleVisitor, Param,
    },
    record::Record,
    tensor::{
        DType, Tensor,
        backend::{AutodiffBackend, Backend},
    },
};
use core::fmt;

use super::{map_field, visit_field};
use crate::{Error, Result};

/// Container name under which Burn's visitors see the two factors.
const CONTAINER: &str = "Struct:LowRank";

/// A named low-rank update `s · D U` of an `[input, output]` projection matrix.
///
/// Attach it by pushing it onto [`Projection::adapters`](super::Projection::adapters).
/// As a Burn module its parameters are `down` and `up`. Its record is the
/// adapter itself, so saving a module keeps the scale and the name.
#[derive(Clone, Debug, Record)]
pub struct LowRank<B: Backend> {
    /// Down-projection `D`, `[input, rank]` (the transpose of PEFT's `lora_A`).
    pub down: Param<Tensor<B, 2>>,
    /// Up-projection `U`, `[rank, output]` (the transpose of PEFT's `lora_B`).
    pub up: Param<Tensor<B, 2>>,
    /// Finite multiplier `s` of the product; zero disables the adapter.
    pub scale: f64,
    /// Name that identifies the adapter in errors, displays and records.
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
            name: name.into(),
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

    /// Returns whether the adapter contributes to the output, that is `s != 0`.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.scale != 0.0
    }

    /// Checks scale, factor shapes and devices against an `[input, output]` matrix.
    ///
    /// Reads host metadata only. The fields are public, so evaluation repeats
    /// this check instead of trusting the constructor.
    pub(super) fn validate(&self, [input, output]: [usize; 2], device: &B::Device) -> Result<()> {
        if !self.scale.is_finite() {
            return Err(Error::configuration(
                self.field("scale"),
                format!("must be finite, found {}", self.scale),
            ));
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

    /// Evaluates `((x D) · s) U` for validated `[rows, input]` activations.
    pub(super) fn term(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        self.scaled(input.matmul(self.down.val()))
            .matmul(self.up.val())
    }

    /// Forms the dense update `(D · s) U`, `[input, output]`, evaluated in `dtype`.
    pub(super) fn delta(&self, dtype: DType) -> Tensor<B, 2> {
        self.scaled(self.down.val().cast(dtype))
            .matmul(self.up.val().cast(dtype))
    }

    /// Multiplies a `[.., rank]` intermediate by the scale, skipping the identity `s = 1`.
    fn scaled(&self, inner: Tensor<B, 2>) -> Tensor<B, 2> {
        if self.scale == 1.0 {
            inner
        } else {
            inner * self.scale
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

impl<B: Backend> Module<B> for LowRank<B> {
    /// The adapter itself, so that the scale and the name travel with the factors.
    type Record = Self;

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
            ..self
        }
    }

    /// Moves both factors to `device` within the current autodiff graph.
    fn to_device(self, device: &B::Device) -> Self {
        Self {
            down: self.down.to_device(device),
            up: self.up.to_device(device),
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

    /// Takes over the record's factors, scale and name; the target's devices and
    /// gradient policy stay, as for every Burn parameter.
    fn load_record(self, record: Self::Record) -> Self {
        Self {
            down: self.down.load_record(record.down),
            up: self.up.load_record(record.up),
            scale: record.scale,
            name: record.name,
        }
    }

    /// Converts the factors to their save layout and keeps the scale and the name.
    fn into_record(self) -> Self::Record {
        Self {
            down: self.down.into_record(),
            up: self.up.into_record(),
            ..self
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
            name: self.name.clone(),
        }
    }

    /// Lifts an inference adapter back, restoring each factor's gradient policy.
    fn from_inner(module: Self::InnerModule) -> Self {
        Self {
            down: Param::from_inner(module.down),
            up: Param::from_inner(module.up),
            scale: module.scale,
            name: module.name,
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

    /// Shows the name, the rank and the scale instead of both factors.
    fn custom_content(&self, content: Content) -> Option<Content> {
        content
            .add("name", &self.name)
            .add("rank", &self.rank())
            .add("scale", &self.scale)
            .optional()
    }
}

#[cfg(test)]
#[path = "low_rank_tests.rs"]
mod tests;
