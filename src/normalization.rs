//! Transformer normalization variants with explicit checkpoint conventions.
//!
//! RMS normalization rescales a vector without subtracting its mean:
//! `y = x / sqrt(mean(x^2) + epsilon) * scale`. Computing the reduction in
//! FP32 is important for F16 inference because squaring and summing a wide
//! residual stream otherwise loses significant dynamic range. Some recent
//! checkpoints store a zero-centered learned parameter and define
//! `scale = 1 + weight`; older checkpoints store `scale` directly. Although
//! `x / sqrt(m)`, `x * pow(m, -0.5)`, and `x * reciprocal(sqrt(m))` are
//! algebraically equal, their floating-point operation graphs can round
//! differently. The root mode therefore belongs to checkpoint compatibility.
//!
//! [`scale_free_rms_norm`] is the same normalization without a learned scale,
//! `y = x / sqrt(mean(x^2) + epsilon)`, used by weightless Q/K/V norms (Llama 4
//! L2 Q/K norm, Gemma value norm, Muse scale-free norms).
//!
//! [`LayerNorm`] subtracts the mean first and divides by the standard deviation. It
//! runs Burn's backend operation and has the record of `burn::nn::LayerNorm`. Unlike
//! that module it shows its epsilon, without which nobody can compute the divisor, and
//! it evaluates F16 and BF16 states in F32 on every backend.
//!
//! That matters because a residual stream can have channels far from the mean: up to
//! 3,000 in GPT-2. F16 ends at 65,504, so the square of any distance above 255 is
//! infinite there, the variance with it, and the normalized token is nothing but the
//! bias `β`. Every value stays finite, so nothing else gives the loss away. Burn's
//! Flex backend evaluates in F32 itself; the CubeCL backends (Metal, CUDA, ROCm, CPU)
//! and every backend that records gradients compute in the dtype of the input.
//!
//! # The divisor as an activation
//!
//! A normalization is linear apart from one number per token, its divisor `σ`:
//! `sqrt(mean(x^2) + epsilon)`, for LayerNorm after subtracting the mean `μ`. Linear
//! attribution holds this number fixed, and then every summand of the input has its own
//! share of the output:
//!
//! ```text
//! y = (x − μ) γ / σ + β        share(c) = (c − mean(c)) γ / σ        Σ_c share(c) + β = y
//! ```
//!
//! [`NormRef`] gives both kinds of norm one interface to this: the divisor, the share of
//! a summand, and a forward pass that emits the divisor as an activation. An edit that
//! turns `σ` into `σ'` changes the output into `(x − μ) γ / σ' + β`, evaluated as
//!
//! ```text
//! y' = y + (y − β) (σ − σ') / σ'
//! ```
//!
//! The second term is exactly zero for a token whose divisor nobody changed, so such
//! tokens keep every bit, whichever root mode the checkpoint needs.

use burn::{
    module::{Initializer, Module, Param},
    tensor::{DType, Tensor, TensorPrimitive, backend::Backend},
};

use crate::{
    Error, Result,
    intervention::{Hooks, Point},
    operations::is_inference_flex,
};

/// Floating-point operation graph used to apply an inverse RMS denominator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RmsNormRootMode {
    /// Divides the activation by `sqrt(mean_square + epsilon)`.
    #[default]
    DivideBySqrt,
    /// Multiplies by `pow(mean_square + epsilon, -0.5)`.
    ///
    /// Muse uses this form for its scale-free embedding/Q/K norms and its
    /// ordinary learned final norm to agree with its JAX reference.
    MultiplyByPower,
    /// Multiplies by `reciprocal(sqrt(mean_square + epsilon))`.
    ///
    /// This is Burn 0.21's portable expression of the `rsqrt` graph used by
    /// Muse's zero-centered sandwich norms and Nemotron-H RMSNorm.
    MultiplyByReciprocalSqrt,
}

/// Configuration for checkpoint-compatible RMS normalization.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RmsNormConfig {
    /// Width of the normalized final tensor axis.
    pub size: usize,
    /// Positive stabilizer added before the reciprocal square root.
    pub epsilon: f64,
    /// Whether the checkpoint parameter represents `scale - 1`.
    pub zero_centered: bool,
    /// Whether to round the normalized activation before learned scaling.
    ///
    /// Some architectures, including DeepSeek V2, Qwen3-MoE, and Nemotron-H,
    /// cast the unit-RMS activation back to the residual dtype before
    /// multiplying by the learned parameter. Others, including Qwen3.5/Qwen3.8,
    /// keep both operations in FP32 and round only the final result.
    #[serde(default)]
    pub round_before_scale: bool,
    /// Inverse-root operation graph required by the checkpoint implementation.
    #[serde(default)]
    pub root_mode: RmsNormRootMode,
}

impl RmsNormConfig {
    /// Creates a conventional RMSNorm configuration with epsilon `1e-6`.
    pub fn new(size: usize) -> Self {
        Self {
            size,
            epsilon: 1e-6,
            zero_centered: false,
            round_before_scale: false,
            root_mode: RmsNormRootMode::DivideBySqrt,
        }
    }

    /// Selects the numerical stabilizer used by the reciprocal root.
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Selects the `1 + weight` checkpoint convention.
    pub fn with_zero_centered(mut self, zero_centered: bool) -> Self {
        self.zero_centered = zero_centered;
        self
    }

    /// Selects rounding before learned scaling for architectures that require it.
    pub fn with_round_before_scale(mut self, round_before_scale: bool) -> Self {
        self.round_before_scale = round_before_scale;
        self
    }

    /// Selects the inverse-root floating-point operation graph.
    pub fn with_root_mode(mut self, root_mode: RmsNormRootMode) -> Self {
        self.root_mode = root_mode;
        self
    }

    /// Validates dimensions and numerical constants without allocating tensors.
    pub fn validate(&self) -> Result<()> {
        if self.size == 0 {
            return Err(Error::configuration("rms_norm.size", "must be non-zero"));
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(Error::configuration(
                "rms_norm.epsilon",
                "must be finite and greater than zero",
            ));
        }
        Ok(())
    }

    /// Initializes a trainable scale using the selected checkpoint convention.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Result<RmsNorm<B>> {
        self.validate()?;
        let initializer = if self.zero_centered {
            Initializer::Zeros
        } else {
            Initializer::Ones
        };
        Ok(RmsNorm {
            weight: initializer.init([self.size], device),
            epsilon: self.epsilon,
            zero_centered: self.zero_centered,
            round_before_scale: self.round_before_scale,
            root_mode: self.root_mode,
        })
    }
}

/// RMS normalization with explicit checkpoint-compatible precision ordering.
#[derive(Module, Debug)]
pub struct RmsNorm<B: Backend> {
    /// Learned scale, or learned scale minus one for zero-centered checkpoints.
    pub weight: Param<Tensor<B, 1>>,
    /// Stabilizer added to the FP32 mean square.
    pub epsilon: f64,
    /// Whether to add one to the learned parameter before scaling.
    pub zero_centered: bool,
    /// Whether the normalized activation is rounded before scale multiplication.
    pub round_before_scale: bool,
    /// Inverse-root operation graph excluded from checkpoint parameters.
    #[module(skip)]
    pub root_mode: RmsNormRootMode,
}

impl<B: Backend> RmsNorm<B> {
    /// Normalizes the last axis of a tensor of arbitrary rank.
    ///
    /// The input dtype is restored after the FP32 reduction so this method
    /// remains compatible with F16 Metal execution while preserving an FP32
    /// variance estimate. By default, normalization and learned scaling remain
    /// in FP32 until the final cast; this matches zero-centered Qwen RMSNorm.
    /// [`RmsNormConfig::with_round_before_scale`] instead reproduces
    /// architectures that round the normalized activation first.
    pub fn forward<const D: usize>(&self, input: Tensor<B, D>) -> Tensor<B, D> {
        let dtype = input.dtype();
        let scale = self.scale();
        let normalized = normalize_f32(input.cast(DType::F32), self.epsilon, self.root_mode);
        if self.round_before_scale {
            normalized.cast(dtype) * scale.cast(dtype).unsqueeze()
        } else {
            (normalized * scale.unsqueeze()).cast(dtype)
        }
    }

    /// Returns the learned factor `γ` of every channel in F32, whatever the checkpoint stores.
    fn scale(&self) -> Tensor<B, 1> {
        let weight = self.weight.val().cast(DType::F32);
        if self.zero_centered {
            weight + 1.0
        } else {
            weight
        }
    }

    /// Normalizes hidden states and emits every token's divisor at `point`.
    ///
    /// See [`NormRef::forward_with_hooks`].
    ///
    /// # Errors
    ///
    /// Returns the errors of the registered actions.
    pub fn forward_with_hooks(
        &self,
        hidden: Tensor<B, 3>,
        point: Point<3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        NormRef::Rms(self).forward_with_hooks(hidden, point, hooks)
    }
}

/// Configuration of an affine [`LayerNorm`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerNormConfig {
    /// Width of the normalized final tensor axis.
    pub size: usize,
    /// Positive stabilizer added to the variance.
    pub epsilon: f64,
    /// Whether a learned bias is added after scaling.
    pub bias: bool,
}

impl LayerNormConfig {
    /// Creates a configuration with epsilon `1e-5` and a bias.
    pub const fn new(size: usize) -> Self {
        Self {
            size,
            epsilon: 1e-5,
            bias: true,
        }
    }

    /// Selects the stabilizer added to the variance.
    pub const fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Selects whether the norm has a learned bias.
    pub const fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }

    /// Validates the width and the stabilizer without allocating tensors.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a width of zero, and for an epsilon that is
    /// not finite and positive.
    pub fn validate(&self) -> Result<()> {
        if self.size == 0 {
            return Err(Error::configuration("layer_norm.size", "must be non-zero"));
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(Error::configuration(
                "layer_norm.epsilon",
                "must be finite and greater than zero",
            ));
        }
        Ok(())
    }

    /// Allocates a scale of one and, if configured, a bias of zero.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::validate`].
    pub fn init<B: Backend>(&self, device: &B::Device) -> Result<LayerNorm<B>> {
        self.validate()?;
        Ok(LayerNorm {
            gamma: Initializer::Ones.init([self.size], device),
            beta: self
                .bias
                .then(|| Initializer::Zeros.init([self.size], device)),
            epsilon: self.epsilon,
        })
    }
}

/// Layer normalization `(x − mean(x)) γ / sqrt(var(x) + ε) + β` with the biased variance.
///
/// Saved records are those of `burn::nn::LayerNorm`, in both directions.
#[derive(Module, Debug)]
pub struct LayerNorm<B: Backend> {
    /// Learned scale `γ` of every channel.
    pub gamma: Param<Tensor<B, 1>>,
    /// Learned bias `β` of every channel, if the norm has one.
    pub beta: Option<Param<Tensor<B, 1>>>,
    /// Stabilizer `ε` added to the variance.
    pub epsilon: f64,
}

impl<B: Backend> LayerNorm<B> {
    /// Normalizes the last axis of a tensor of arbitrary rank.
    ///
    /// Runs the backend's fused operation. An F16 or BF16 `input` is evaluated in F32 and
    /// the result rounded once to its dtype, as PyTorch does; the
    /// [module documentation](self) explains why. The parameters may have another dtype
    /// than `input`.
    pub fn forward<const D: usize>(&self, input: Tensor<B, D>) -> Tensor<B, D> {
        let dtype = input.dtype();
        // Flex's own operation widens to F32 and rounds once, if all dtypes agree.
        let widens = dtype == self.gamma.val().dtype() && is_inference_flex::<B>(&input.device());
        let evaluated_in = match dtype {
            DType::F16 | DType::BF16 if !widens => DType::F32,
            _ => dtype,
        };
        let parameter = |values: &Param<Tensor<B, 1>>| {
            let values = values.val().cast(evaluated_in);
            values.into_primitive().tensor()
        };
        let normalized = B::layer_norm(
            input.cast(evaluated_in).into_primitive().tensor(),
            parameter(&self.gamma),
            self.beta.as_ref().map(parameter),
            self.epsilon,
        );
        Tensor::<B, D>::from_primitive(TensorPrimitive::Float(normalized)).cast(dtype)
    }

    /// Normalizes hidden states and emits every token's divisor at `point`.
    ///
    /// See [`NormRef::forward_with_hooks`].
    ///
    /// # Errors
    ///
    /// Returns the errors of the registered actions.
    pub fn forward_with_hooks(
        &self,
        hidden: Tensor<B, 3>,
        point: Point<3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        NormRef::Layer(self).forward_with_hooks(hidden, point, hooks)
    }
}

/// A normalization of hidden states, borrowed from the model that owns it.
///
/// Gives RMSNorm and LayerNorm one interface for linear attribution: with the divisor
/// held at the value it has in the full pass, the normalized state is a sum over the
/// parts of the residual stream (see the [module documentation](self)).
///
/// ```
/// use burn::{backend::Flex, tensor::{Tensor, Tolerance}};
/// use transformers::normalization::{NormRef, RmsNormConfig};
///
/// # fn main() -> transformers::Result<()> {
/// let device = Default::default();
/// let norm = RmsNormConfig::new(3).init::<Flex>(&device)?;
/// let norm = NormRef::Rms(&norm);
/// // Two components that write into the residual stream of one token.
/// let attention = Tensor::<Flex, 3>::from_floats([[[0.5, -1.0, 2.0]]], &device);
/// let mlp = Tensor::<Flex, 3>::from_floats([[[1.5, 0.25, -1.0]]], &device);
/// let residual = attention.clone() + mlp.clone();
///
/// let divisor = norm.divisor(residual.clone());
/// let shares = norm.share(attention, divisor.clone()) + norm.share(mlp, divisor);
/// let tolerance = Tolerance::<f32>::default();
/// shares.into_data().assert_approx_eq(&norm.forward(residual).into_data(), tolerance);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub enum NormRef<'a, B: Backend> {
    /// Root-mean-square normalization: `x γ / σ` with `σ = sqrt(mean(x^2) + epsilon)`.
    Rms(
        /// The module that a model owns.
        &'a RmsNorm<B>,
    ),
    /// Layer normalization: `(x − μ) γ / σ + β` with `σ = sqrt(var(x) + epsilon)`, biased.
    Layer(
        /// The module that a model owns.
        &'a LayerNorm<B>,
    ),
}

impl<B: Backend> Clone for NormRef<'_, B> {
    /// Borrows the same module again.
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for NormRef<'_, B> {}

impl<'a, B: Backend> From<&'a RmsNorm<B>> for NormRef<'a, B> {
    /// Borrows the module.
    fn from(norm: &'a RmsNorm<B>) -> Self {
        Self::Rms(norm)
    }
}

impl<'a, B: Backend> From<&'a LayerNorm<B>> for NormRef<'a, B> {
    /// Borrows the module.
    fn from(norm: &'a LayerNorm<B>) -> Self {
        Self::Layer(norm)
    }
}

impl<'a, B: Backend> NormRef<'a, B> {
    /// Returns the learned scale as the checkpoint stores it.
    const fn parameter(&self) -> &'a Param<Tensor<B, 1>> {
        match self {
            Self::Rms(norm) => &norm.weight,
            Self::Layer(norm) => &norm.gamma,
        }
    }

    /// Returns the number of channels this norm was built for.
    #[must_use]
    pub fn width(&self) -> usize {
        let [width] = self.parameter().shape().dims();
        width
    }

    /// Returns the dtype of the learned scale.
    pub(crate) fn dtype(&self) -> DType {
        self.parameter().val().dtype()
    }

    /// Returns the device that holds the learned scale.
    pub(crate) fn device(&self) -> B::Device {
        self.parameter().lazy_device()
    }

    /// Returns the bias `β` that a LayerNorm adds after the division.
    #[must_use]
    pub fn bias(&self) -> Option<Tensor<B, 1>> {
        match self {
            Self::Rms(_) => None,
            Self::Layer(norm) => norm.beta.as_ref().map(Param::val),
        }
    }

    /// Normalizes the last axis as the model does.
    #[must_use]
    pub fn forward<const D: usize>(&self, hidden: Tensor<B, D>) -> Tensor<B, D> {
        match self {
            Self::Rms(norm) => norm.forward(hidden),
            Self::Layer(norm) => norm.forward(hidden),
        }
    }

    /// Returns the divisor `σ` of every state, `[.., 1]` in F32.
    #[must_use]
    pub fn divisor<const D: usize>(&self, hidden: Tensor<B, D>) -> Tensor<B, D> {
        let hidden = hidden.cast(DType::F32);
        let (hidden, epsilon) = match self {
            Self::Rms(norm) => (hidden, norm.epsilon),
            Self::Layer(norm) => (centered(hidden), norm.epsilon),
        };
        (hidden.square().mean_dim(D - 1) + epsilon).sqrt()
    }

    /// Returns the share of the normalized state that one summand of the input has.
    ///
    /// `summand` is `[.., channel]`: a head's output, a neuron's, or one channel of a
    /// sparse dictionary. `divisor` broadcasts to `[.., 1]`; take it from
    /// [`Self::divisor`] of the complete residual, or capture the norm's scale point.
    /// The shares of all summands add up to the normalized state without the bias of a
    /// LayerNorm. Evaluated in F32 and returned in the dtype of `summand`.
    #[must_use]
    pub fn share<const D: usize>(
        &self,
        summand: Tensor<B, D>,
        divisor: Tensor<B, D>,
    ) -> Tensor<B, D> {
        let dtype = summand.dtype();
        let summand = summand.cast(DType::F32);
        let (summand, scale) = match self {
            Self::Rms(norm) => (summand, norm.scale()),
            Self::Layer(norm) => (centered(summand), norm.gamma.val().cast(DType::F32)),
        };
        (summand * scale.unsqueeze() / divisor.cast(DType::F32)).cast(dtype)
    }

    /// Normalizes hidden states and emits every token's divisor at `point`.
    ///
    /// The divisor is `[batch, token, 1]` in F32. Without an edit the result is that of
    /// [`Self::forward`]; an edited divisor takes the place of the computed one (see the
    /// [module documentation](self)). A divisor of zero, which is what padding reads,
    /// gives a token of zeros plus the bias of a LayerNorm.
    ///
    /// # Errors
    ///
    /// Returns the errors of the registered actions.
    pub fn forward_with_hooks(
        &self,
        hidden: Tensor<B, 3>,
        point: Point<3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        if !hooks.needs_point(point.info()) {
            let [batch, tokens, _] = hidden.dims();
            hooks.skip_point(point, [batch, tokens, 1], DType::F32, &hidden.device())?;
            return Ok(self.forward(hidden));
        }
        let changes = hooks.is_edited(point.info());
        let divisor = self.divisor(hidden.clone());
        let read = hooks.apply(point, divisor.clone())?;
        let output = self.forward(hidden);
        if !changes {
            return Ok(output);
        }
        let blank = read.clone().equal_elem(0.0);
        let change =
            ((divisor - read.clone()) / read.mask_fill(blank.clone(), 1.0)).mask_fill(blank, -1.0);
        let dtype = output.dtype();
        let output = output.cast(DType::F32);
        let scaled = match self.bias() {
            Some(bias) => output.clone() - bias.cast(DType::F32).unsqueeze(),
            None => output.clone(),
        };
        Ok((output + scaled * change).cast(dtype))
    }
}

/// Subtracts the mean over the channels from every state.
fn centered<B: Backend, const D: usize>(hidden: Tensor<B, D>) -> Tensor<B, D> {
    hidden.clone() - hidden.mean_dim(D - 1)
}

/// Normalizes the last axis to unit RMS without a learned scale.
///
/// Computes `x / sqrt(mean(x^2) + epsilon)` in F32 with the selected root
/// graph and restores the input dtype, exactly as [`RmsNorm::forward`] does
/// before its learned scale. `epsilon` must be finite and positive.
pub fn scale_free_rms_norm<B: Backend, const D: usize>(
    input: Tensor<B, D>,
    epsilon: f64,
    root_mode: RmsNormRootMode,
) -> Result<Tensor<B, D>> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(Error::configuration(
            "rms_norm.epsilon",
            "must be finite and greater than zero",
        ));
    }
    let dtype = input.dtype();
    Ok(normalize_f32(input.cast(DType::F32), epsilon, root_mode).cast(dtype))
}

/// Divides an F32 tensor by its last-axis RMS using the selected root graph.
fn normalize_f32<B: Backend, const D: usize>(
    input: Tensor<B, D>,
    epsilon: f64,
    root_mode: RmsNormRootMode,
) -> Tensor<B, D> {
    let mean_square = input.clone().square().mean_dim(D - 1) + epsilon;
    match root_mode {
        RmsNormRootMode::DivideBySqrt => input / mean_square.sqrt(),
        RmsNormRootMode::MultiplyByPower => input * mean_square.powf_scalar(-0.5),
        RmsNormRootMode::MultiplyByReciprocalSqrt => input * mean_square.sqrt().recip(),
    }
}

#[cfg(test)]
#[path = "normalization_tests.rs"]
mod tests;
