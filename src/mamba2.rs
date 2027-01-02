//! Mamba-2 selective state-space mixer: chunked SSD scan and recurrent decode.
//!
//! # Recurrence
//!
//! A Mamba-2 layer keeps one matrix state `S[h] ∈ R^{P×N}` per head `h`
//! (`P = head_dim` value channels, `N = state_size` state coordinates). For
//! token `t`, with `A[h] = -exp(A_log[h]) < 0` and an input-selected step
//! `dt_t[h] > 0`,
//!
//! ```text
//! S_t[h,p,n] = exp(dt_t[h] A[h]) S_{t-1}[h,p,n] + dt_t[h] x_t[h,p] B_t[g(h),n]
//! y_t[h,p]   = sum_n S_t[h,p,n] C_t[g(h),n] + D[h] x_t[h,p]
//! ```
//!
//! `B` and `C` are projected once per *group* `g` and shared by the
//! `num_heads / groups` contiguous heads `h` with `g(h) = h / (num_heads /
//! groups)`. The decay `exp(dt A)` lies in `(0, 1)`, so the state is a
//! learned exponential moving sum of outer products `x_t B_tᵀ`.
//!
//! # Layer graph
//!
//! The fused input projection emits `[z, x, B, C, dt]`. A depthwise causal
//! convolution of width `K` (with SiLU; see Precision) mixes the `x/B/C`
//! channels over the previous `K - 1` tokens; `dt = softplus(dt + dt_bias)`
//! is optionally clamped; the scan produces `y`; and the output is
//! `out_proj(RMSNorm_group(y * SiLU(z)))`. Decoding therefore carries two
//! states per layer: the matrix `S` and the last `K - 1` convolution inputs.
//!
//! # Execution modes
//!
//! [`Mamba2Mode::Recurrent`] is the transparent token loop of the reference
//! `selective_state_update`, used for single-token decode and as a golden
//! oracle. [`Mamba2Mode::ChunkedPrefill`] evaluates the same recurrence in
//! the state-space-duality (SSD) form: inside a chunk of `T` tokens,
//!
//! ```text
//! y_t = sum_{s<=t} (C_t · B_s) L[t,s] dt_s x_s + C_t S_0 exp(cum_t) + D x_t
//! L[t,s] = exp(sum_{u=s+1..t} dt_u A)   (zero for s > t)
//! ```
//!
//! a masked semiseparable matrix product. Like the reference SSD algorithm,
//! the scan evaluates many chunks at once: intra-chunk outputs and per-chunk
//! states for a whole block of chunks, then the chunk-entry states through one
//! segmented decay product. `C · Bᵀ` is formed once per *group* and broadcast
//! over the group's heads, so `B` and `C` are never copied per head. The
//! number of chunks `c` per block is chosen so that one
//! `[batch, heads, c, T, T]` F32 score plane holds at most `2^24` elements
//! (64 MiB), but a block always holds at least one chunk, so a plane holds
//! `max(2^24, batch·heads·T²)` elements and a block keeps a small constant
//! number of such planes alive. Only the terminal state crosses block
//! boundaries, so prefill memory is independent of the prompt length (it
//! still grows with `batch·heads·T²`).
//!
//! # Batched rows
//!
//! [`Mamba2::forward_rows`] advances a right-padded batch whose rows differ in
//! length and mode in one pass, with one scan per mode: padding is an identity
//! transition (`dt = 0`, zero inputs) and each row's convolution history is
//! taken at its own end. [`Mamba2::forward_rows_with_snapshots`] additionally
//! returns the state after every token, which lets a speculative verifier
//! evaluate all drafted tokens in one pass and commit any accepted prefix.
//!
//! # Precision
//!
//! The convolution's SiLU is evaluated in F32 and rounded once to the
//! activation dtype, as the reference's PyTorch path (`ACT2FN["silu"]`, that
//! is `F.silu`, of the rounded convolution) is; the optional fused CUDA
//! kernel, which also keeps the convolution sum in F32, is not reproduced.
//! The gated norm's `y * SiLU(z)` is F32 throughout.
//!
//! The chunked scan promotes `x`, `B`, `C`, `dt`, and all state arithmetic
//! to F32 and returns F32 outputs, like the reference `chunk_scan` fallback.
//! The recurrent path follows the reference single-step update: decay and
//! state accumulation are F32, but `(dt B) x`, the state-to-`C` contraction,
//! and the `D` skip keep the activation dtype. External state may be stored
//! as F32, F16, or BF16; a reduced-precision state is rounded after every
//! recurrent token, exactly as an in-place reference cache would be.
//!
//! # Masks and caches
//!
//! A [`TokenMask`] is semantic: `false` means no recurrent time passes, so
//! `dt = 0` and the state transition is an exact identity. (Transformers'
//! padding helper zeroes `x/B/C` but leaves `dt` active, which still decays
//! the state; stateful callers here compact padding away instead.) A masked
//! call keeps the reference convolution's physical-column history, so callers
//! that persist convolution state must not leave interior holes. Every path
//! returns a new [`Mamba2State`] instead of mutating its input, which lets an
//! architecture publish all cache layers atomically.
//!
//! # Looking inside
//!
//! [`Mamba2::forward_with_hooks`] and its relatives show what each token writes, forgets, and
//! reads to [`Hooks`], and take edits of it: `x_t`, `B_t`, `C_t`, `dt_t`, `exp(dt_t A)`, `y_t`,
//! and the output gate. [`RecurrencePoints`] describes them and what an edit of each one does.
//! They show the whole batch once, whether its rows run in one mode or in both.
//!
//! The scans derive the decay from the step. A pass that only looks at the decays still does,
//! so it computes the same numbers. An edited decay takes the place of `exp(dt_t A)`: the
//! recurrence multiplies by it, and the chunked scan multiplies the decays between two tokens
//! where it otherwise adds `dt_u A`, because zero has no logarithm.
//!
//! # Verified planning
//!
//! The integer bookkeeping (projection widths and the channel slices of the
//! fused projection and convolution, geometry and row-count checks, validity
//! flags, convolution-history and window gather indices, the mode grouping of
//! batched rows with its restore permutation, and the SSD scan's chunk
//! blocks) lives in the dependency-free `plan` submodule, whose functions
//! Verus proves exact through `verus/mixers.rs`.

use burn::{
    module::{Module, Param},
    nn::{
        Initializer, LinearConfig, LinearLayout, PaddingConfig1d,
        conv::{Conv1d, Conv1dConfig},
    },
    tensor::{Bool, DType, Int, Tensor, TensorData, activation, backend::Backend},
};
use serde::{Deserialize, Serialize};

use crate::{
    Error, Result,
    architecture::TokenMask,
    delta_net::{
        decay::{ChunkProducts, Decay, segment_products},
        softplus,
    },
    division::ceil_div_usize,
    intervention::{Axis, Hooks, PointInfo, RecurrenceHooks, RecurrencePoints, show_recurrence},
    layout, operations,
    projection::Projection,
};

mod plan;

use plan::{
    ConvolutionSlices, Mamba2GeometryViolation, ModePartition, ProjectionSlices, ScanBlock,
    WidthOverflow, check_mamba2_geometry, convolution_slices, heads_per_group, partition_modes,
    projection_slices, right_padded_flags, row_counts_fit, row_end_columns, rows_full,
    scan_block_chunks, scan_blocks, signed_rows, window_columns,
};
pub use plan::{Mamba2Mode, Mamba2Row};

/// Closed interval `[lower, upper]` for discretization steps; `upper = None` is `+inf`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimeStepLimits {
    /// Finite, non-negative lower bound.
    pub lower: f64,
    /// Optional finite upper bound, at least `lower`.
    pub upper: Option<f64>,
}

impl TimeStepLimits {
    /// Creates `[lower, +inf)`.
    #[must_use]
    pub const fn at_least(lower: f64) -> Self {
        Self { lower, upper: None }
    }

    /// Rejects non-finite, negative, or inverted bounds.
    fn validate(self, field: &str) -> Result<()> {
        if !self.lower.is_finite() || self.lower < 0.0 {
            return Err(Error::configuration(
                field,
                "lower discretization bound must be finite and non-negative",
            ));
        }
        if self
            .upper
            .is_some_and(|upper| !upper.is_finite() || upper < self.lower)
        {
            return Err(Error::configuration(
                field,
                "upper discretization bound must be finite and no smaller than the lower bound",
            ));
        }
        Ok(())
    }
}

/// Which execution paths clamp the discretization step `dt`, and to what interval.
///
/// Reference implementations disagree, so the policy is explicit data rather
/// than two loosely named scalars. At the pinned Hugging Face Transformers
/// revision (`cfa309cfa34b5497a32fd50af49aa97aac94c054`) every Mamba-2 family
/// fallback clamps only the chunked scan and leaves the single-token update
/// unclamped, but the interval differs by family:
///
/// - Nemotron-H and Zamba2 clamp to `[time_step_min, +inf)`;
/// - Mamba2, Bamba, GraniteMoeHybrid, and Falcon-H1 clamp to the configured
///   `time_step_limit` (default `[0, +inf)`).
///
/// Each family therefore builds [`TimeStepClamp::chunked_only`] with its own
/// interval. NVIDIA's Nemotron Nano remote code instead clamps both paths to
/// `time_step_limit` ([`TimeStepClamp::both`]). These bounds are runtime
/// limits and are unrelated to the `time_step_min/max` *initialization*
/// range of `dt_bias`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimeStepClamp {
    /// Interval applied by [`Mamba2Mode::ChunkedPrefill`]; `None` leaves `dt` unclamped.
    pub chunked: Option<TimeStepLimits>,
    /// Interval applied by [`Mamba2Mode::Recurrent`]; `None` leaves `dt` unclamped.
    pub recurrent: Option<TimeStepLimits>,
}

impl TimeStepClamp {
    /// Clamps neither path.
    #[must_use]
    pub const fn unclamped() -> Self {
        Self {
            chunked: None,
            recurrent: None,
        }
    }

    /// Clamps only chunked prefill, as every pinned Transformers Mamba-2 fallback does.
    ///
    /// The interval is family-specific: `[time_step_min, +inf)` for Nemotron-H
    /// and Zamba2, `time_step_limit` for Mamba2, Bamba, GraniteMoeHybrid, and
    /// Falcon-H1 (see the type documentation).
    #[must_use]
    pub const fn chunked_only(limits: TimeStepLimits) -> Self {
        Self {
            chunked: Some(limits),
            recurrent: None,
        }
    }

    /// Clamps both paths to one interval, as NVIDIA's Nemotron Nano remote code does.
    #[must_use]
    pub const fn both(limits: TimeStepLimits) -> Self {
        Self {
            chunked: Some(limits),
            recurrent: Some(limits),
        }
    }

    /// Returns the interval applied by `mode`, if any.
    #[must_use]
    pub const fn for_mode(self, mode: Mamba2Mode) -> Option<TimeStepLimits> {
        match mode {
            Mamba2Mode::Recurrent => self.recurrent,
            Mamba2Mode::ChunkedPrefill => self.chunked,
        }
    }

    /// Validates every configured interval.
    fn validate(self) -> Result<()> {
        if let Some(limits) = self.chunked {
            limits.validate("mamba2.time_step_clamp.chunked")?;
        }
        if let Some(limits) = self.recurrent {
            limits.validate("mamba2.time_step_clamp.recurrent")?;
        }
        Ok(())
    }
}

/// Numerical and tensor geometry of one Mamba-2 mixer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mamba2Config {
    /// Residual-stream width `H` consumed and produced by the mixer.
    pub hidden_size: usize,
    /// Number of independent state-space heads.
    pub num_heads: usize,
    /// Value channels `P` per head.
    pub head_dim: usize,
    /// State coordinates `N` retained for every head channel.
    pub state_size: usize,
    /// Number of groups sharing token-selected `B/C` vectors; divides `num_heads`.
    pub groups: usize,
    /// Width `K >= 2` of the depthwise causal convolution.
    pub convolution_kernel: usize,
    /// Maximum chunk width of the SSD prefill scan.
    pub chunk_size: usize,
    /// Runtime clamp of discretization steps per execution path.
    pub time_step_clamp: TimeStepClamp,
    /// Epsilon of the gated grouped RMS normalization.
    pub normalization_epsilon: f64,
    /// Whether the fused input and output projections carry a bias.
    pub projection_bias: bool,
    /// Whether the depthwise convolution carries a bias.
    pub convolution_bias: bool,
}

impl Mamba2Config {
    /// Returns the expanded value width `num_heads * head_dim`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when the product overflows `usize`.
    pub fn intermediate_size(&self) -> Result<usize> {
        self.num_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| Error::configuration("mamba2", "intermediate width overflows usize"))
    }

    /// Returns convolution channels `intermediate + 2 * groups * state_size` (`x`, `B`, `C`).
    ///
    /// # Errors
    ///
    /// Returns a configuration error when a product or sum overflows `usize`.
    pub fn convolution_channels(&self) -> Result<usize> {
        plan::convolution_width(self.num_heads, self.head_dim, self.groups, self.state_size)
            .map_err(width_overflow)
    }

    /// Returns the fused projection width of `[z, x, B, C, dt]`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when a sum overflows `usize`.
    pub fn projection_size(&self) -> Result<usize> {
        plan::projection_width(self.num_heads, self.head_dim, self.groups, self.state_size)
            .map_err(width_overflow)
    }

    /// Validates every divisibility, extent, and numerical invariant.
    ///
    /// # Errors
    ///
    /// Returns a contextual configuration error for zero widths, a kernel
    /// below two, groups that do not divide the heads, an invalid clamp, a
    /// non-positive epsilon, or overflowing projection widths.
    pub fn validate(&self) -> Result<()> {
        match check_mamba2_geometry(
            self.hidden_size,
            self.num_heads,
            self.head_dim,
            self.state_size,
            self.groups,
            self.convolution_kernel,
            self.chunk_size,
        ) {
            Ok(()) => {}
            Err(Mamba2GeometryViolation::ZeroWidth) => {
                return Err(Error::configuration(
                    "mamba2",
                    "all widths must be non-zero and convolution_kernel must be at least two",
                ));
            }
            Err(Mamba2GeometryViolation::Groups) => {
                return Err(Error::configuration(
                    "mamba2.groups",
                    "must divide num_heads exactly",
                ));
            }
        }
        self.time_step_clamp.validate()?;
        if !self.normalization_epsilon.is_finite() || self.normalization_epsilon <= 0.0 {
            return Err(Error::configuration(
                "mamba2.normalization_epsilon",
                "must be finite and greater than zero",
            ));
        }
        let _ = self.projection_size()?;
        Ok(())
    }

    /// Initializes one checkpoint-compatible mixer.
    ///
    /// Projections use the checkpoint-native `[out, in]` layout. `dt_bias`,
    /// `D`, and the norm scale start at one and `A_log = log(1..=num_heads)`,
    /// the Mamba-2 reference initialization of the decay magnitudes.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::validate`].
    pub fn init<B: Backend>(&self, device: &B::Device) -> Result<Mamba2<B>> {
        self.validate()?;
        let intermediate = self.intermediate_size()?;
        let convolution_channels = self.convolution_channels()?;
        let linear = |input, output, bias| {
            operations::init_linear(
                &LinearConfig::new(input, output)
                    .with_bias(bias)
                    .with_layout(LinearLayout::Col),
                device,
            )
        };
        let a = (1..=self.num_heads)
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        Ok(Mamba2 {
            in_proj: linear(
                self.hidden_size,
                self.projection_size()?,
                self.projection_bias,
            ),
            conv1d: Conv1dConfig::new(
                convolution_channels,
                convolution_channels,
                self.convolution_kernel,
            )
            .with_groups(convolution_channels)
            .with_bias(self.convolution_bias)
            .with_padding(PaddingConfig1d::Valid)
            .init(device),
            dt_bias: Initializer::Ones.init([self.num_heads], device),
            a_log: Param::from_tensor(
                Tensor::from_data(TensorData::new(a, [self.num_heads]), device).log(),
            ),
            d: Initializer::Ones.init([self.num_heads], device),
            norm: GatedGroupRmsNorm {
                weight: Initializer::Ones.init([intermediate], device),
                groups: self.groups,
                epsilon: self.normalization_epsilon,
            },
            out_proj: linear(intermediate, self.hidden_size, self.projection_bias),
            hidden_size: self.hidden_size,
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            state_size: self.state_size,
            groups: self.groups,
            convolution_kernel: self.convolution_kernel,
            chunk_size: self.chunk_size,
            time_step_clamp: self.time_step_clamp,
            convolution_channels,
        })
    }
}

/// Describes a width overflow of the fused projection layout.
fn width_overflow(overflow: WidthOverflow) -> Error {
    let width = match overflow {
        WidthOverflow::Intermediate => "intermediate width",
        WidthOverflow::StateChannels => "B/C channel width",
        WidthOverflow::Convolution => "convolution width",
        WidthOverflow::Projection => "projection width",
    };
    Error::configuration("mamba2", format!("{width} overflows usize"))
}

/// External terminal state of one Mamba-2 layer.
#[derive(Clone, Debug)]
pub struct Mamba2State<B: Backend> {
    /// Selective state `[batch, heads, head_dim, state_size]` in F32, F16, or BF16.
    pub recurrent: Tensor<B, 4>,
    /// The last `K - 1` projected convolution inputs `[batch, channels, K - 1]`.
    pub convolution: Tensor<B, 3>,
}

impl<B: Backend> Mamba2State<B> {
    /// Allocates F32 zero matrix state with an explicit convolution dtype.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::zeros_with_dtypes`].
    pub fn zeros(
        config: &Mamba2Config,
        batch_size: usize,
        convolution_dtype: DType,
        device: &B::Device,
    ) -> Result<Self> {
        Self::zeros_with_dtypes(config, batch_size, DType::F32, convolution_dtype, device)
    }

    /// Allocates zero state with explicit matrix and convolution dtypes.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an invalid config, a zero batch, a
    /// matrix dtype other than F32/F16/BF16, or a non-float convolution dtype.
    pub fn zeros_with_dtypes(
        config: &Mamba2Config,
        batch_size: usize,
        recurrent_dtype: DType,
        convolution_dtype: DType,
        device: &B::Device,
    ) -> Result<Self> {
        config.validate()?;
        if batch_size == 0 {
            return Err(Error::configuration(
                "mamba2.batch_size",
                "must be non-zero",
            ));
        }
        if !matches!(recurrent_dtype, DType::F32 | DType::F16 | DType::BF16)
            || !convolution_dtype.is_float()
        {
            return Err(Error::configuration(
                "mamba2.state_dtype",
                "recurrent storage must be F32/F16/BF16 and convolution storage must be floating-point",
            ));
        }
        Ok(Self {
            recurrent: Tensor::zeros(
                [
                    batch_size,
                    config.num_heads,
                    config.head_dim,
                    config.state_size,
                ],
                (device, recurrent_dtype),
            ),
            convolution: Tensor::zeros(
                [
                    batch_size,
                    config.convolution_channels()?,
                    config.convolution_kernel - 1,
                ],
                (device, convolution_dtype),
            ),
        })
    }
}

/// Groupwise RMS normalization of the SiLU-gated scan output.
#[derive(Module, Debug)]
pub struct GatedGroupRmsNorm<B: Backend> {
    /// Per-channel learned scale `[intermediate]`.
    pub weight: Param<Tensor<B, 1>>,
    /// Number of independent normalization groups.
    pub groups: usize,
    /// Positive denominator epsilon.
    pub epsilon: f64,
}

impl<B: Backend> GatedGroupRmsNorm<B> {
    /// Computes `RMSNorm_group(y * SiLU(gate))` with the Zamba2/Mamba-2 operation graph.
    ///
    /// Both the gate and the group variance are evaluated in F32. The unit-RMS
    /// activation is rounded back to the input dtype *before* the learned
    /// scale multiplies it, and the reciprocal square root is multiplied
    /// rather than divided by: the two are algebraically equivalent but differ
    /// by one F16 ULP, and the pinned reference multiplies.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a non-positive epsilon and a shape
    /// error when the gate, grouping, or scale do not match `values`.
    pub fn forward(&self, values: Tensor<B, 3>, gate: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        self.forward_activated(values, activation::silu(gate.cast(DType::F32)))
    }

    /// Computes [`Self::forward`] for a gate that already is `SiLU(gate)` in F32.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward`].
    fn forward_activated(&self, values: Tensor<B, 3>, gate: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let [batch, sequence, width] = values.dims();
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(Error::configuration(
                "mamba2.gated_norm.epsilon",
                "must be finite and greater than zero",
            ));
        }
        // The verified width exists exactly when the groups divide `width`.
        let group_width = match plan::group_width(width, self.groups) {
            Some(group_width)
                if gate.dims() == [batch, sequence, width]
                    && self.weight.shape().dims() == [width] =>
            {
                group_width
            }
            _ => {
                return Err(Error::shape(
                    "mamba2.gated_norm",
                    format!("matching [batch, sequence, {width}] tensors and {width} scale values"),
                    format!("values={:?}, gate={:?}", values.dims(), gate.dims()),
                ));
            }
        };
        let dtype = values.dtype();
        let gated = values.cast(DType::F32) * gate;
        let grouped = layout::reshape(gated, [batch, sequence, self.groups, group_width]);
        let inverse_rms = (grouped.clone().square().mean_dim(3) + self.epsilon)
            .sqrt()
            .recip();
        let normalized = (grouped * inverse_rms)
            .reshape([batch, sequence, width])
            .cast(dtype);
        Ok(normalized * self.weight.val().cast(dtype).reshape([1, 1, width]))
    }
}

/// Checkpoint-compatible Mamba-2 mixer with external state.
#[derive(Module, Debug)]
pub struct Mamba2<B: Backend> {
    /// Fused `[z, x, B, C, dt]` input projection.
    pub in_proj: Projection<B>,
    /// Depthwise causal convolution over the `x/B/C` channels.
    pub conv1d: Conv1d<B>,
    /// Learned inverse-softplus offset of the discretization step, `[num_heads]`.
    pub dt_bias: Param<Tensor<B, 1>>,
    /// Logarithm of the positive continuous-time decay magnitudes, `[num_heads]`.
    pub a_log: Param<Tensor<B, 1>>,
    /// Learned per-head direct skip coefficient `D`, `[num_heads]`.
    pub d: Param<Tensor<B, 1>>,
    /// Gated grouped RMS normalization before the output projection.
    pub norm: GatedGroupRmsNorm<B>,
    /// Projection from expanded head channels back to the residual stream.
    pub out_proj: Projection<B>,
    /// Residual-stream width.
    pub hidden_size: usize,
    /// State-space head count.
    pub num_heads: usize,
    /// Value channels per head.
    pub head_dim: usize,
    /// State coordinates per value channel.
    pub state_size: usize,
    /// Number of `B/C` sharing groups.
    pub groups: usize,
    /// Causal convolution kernel width.
    pub convolution_kernel: usize,
    /// Maximum SSD chunk width.
    pub chunk_size: usize,
    /// Runtime discretization clamp per execution path.
    #[module(skip)]
    pub time_step_clamp: TimeStepClamp,
    /// Number of `x/B/C` convolution channels.
    pub convolution_channels: usize,
}

impl<B: Backend> Mamba2<B> {
    /// Reconstructs the allocation configuration from the topology fields.
    ///
    /// The result is not validated here: a module built by
    /// [`Mamba2Config::init`] reproduces its valid configuration, while a
    /// manually edited module can yield one that [`Mamba2Config::validate`]
    /// rejects.
    pub fn config(&self) -> Mamba2Config {
        Mamba2Config {
            hidden_size: self.hidden_size,
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            state_size: self.state_size,
            groups: self.groups,
            convolution_kernel: self.convolution_kernel,
            chunk_size: self.chunk_size,
            time_step_clamp: self.time_step_clamp,
            normalization_epsilon: self.norm.epsilon,
            projection_bias: self.in_proj.bias.is_some(),
            convolution_bias: self.conv1d.bias.is_some(),
        }
    }

    /// Runs a stateless, differentiable segment from zero initial state.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when the zero state cannot be allocated:
    /// an empty batch, a topology reconstructed by [`Self::config`] that fails
    /// validation (for example a manually set zero chunk size), or an
    /// activation dtype that is not floating-point. Otherwise returns the
    /// errors of [`Self::forward_with_state`].
    pub fn forward(
        &self,
        hidden: Tensor<B, 3>,
        token_mask: Option<&TokenMask<B>>,
        mode: Mamba2Mode,
    ) -> Result<Tensor<B, 3>> {
        let state = Mamba2State::zeros(
            &self.config(),
            hidden.dims()[0],
            hidden.dtype(),
            &hidden.device(),
        )?;
        self.forward_with_state(hidden, token_mask, &state, mode)
            .map(|(output, _)| output)
    }

    /// Runs a prompt or decode segment from `state` and returns the unpublished terminal state.
    ///
    /// `hidden` is `[batch, sequence, hidden_size]`; the optional mask is
    /// `[batch, sequence]` with `true == valid`. The returned convolution state
    /// holds the last `K - 1` physical columns (see the module documentation).
    ///
    /// # Errors
    ///
    /// Returns shape errors for mismatched inputs or state, and a backend
    /// capability error for tensors on different devices. A manually
    /// assembled module can also return projection or gated-norm shape
    /// errors, a configuration error for a non-positive gated-norm epsilon,
    /// and, in chunked prefill, a `mamba2.chunk` configuration error for a
    /// zero `chunk_size`.
    pub fn forward_with_state(
        &self,
        hidden: Tensor<B, 3>,
        token_mask: Option<&TokenMask<B>>,
        state: &Mamba2State<B>,
        mode: Mamba2Mode,
    ) -> Result<(Tensor<B, 3>, Mamba2State<B>)> {
        self.run_segment(hidden, token_mask, state, mode, None)
    }

    /// Lists what the methods with hooks emit at `points`, in emission order.
    ///
    /// [`value`](RecurrencePoints::value), [`write`](RecurrencePoints::write),
    /// [`read`](RecurrencePoints::read), [`time_step`](RecurrencePoints::time_step),
    /// [`decay`](RecurrencePoints::decay), [`head_output`](RecurrencePoints::head_output), and
    /// [`output_gate`](RecurrencePoints::output_gate). Each states its heads, which are the
    /// groups for `write` and `read`, and, except for the step and the decay, its channels.
    #[must_use]
    pub fn activation_points(&self, points: RecurrencePoints) -> Vec<PointInfo> {
        let sized = |point: PointInfo, [heads, channels]: [usize; 2]| {
            let point = point.with_size(Axis::Head, heads);
            point.with_size(Axis::Channel, channels)
        };
        let heads = [self.num_heads, self.head_dim];
        let groups = [self.groups, self.state_size];
        vec![
            sized(points.value().info(), heads),
            sized(points.write().info(), groups),
            sized(points.read().info(), groups),
            sized(points.time_step().info(), heads),
            sized(points.decay().info(), heads),
            sized(points.head_output().info(), heads),
            sized(points.output_gate().info(), heads),
        ]
    }

    /// Runs a segment like [`Self::forward`] while emitting the points of its recurrence.
    ///
    /// Both modes emit them once for the whole segment, `[batch, head, token, ..]`. Captures
    /// leave each bit of the result as it is, and padding reads zero. Call it inside the
    /// caller's [`Hooks::run`] scope:
    ///
    /// ```
    /// use burn::{backend::Flex, tensor::{Distribution, Tensor}};
    /// use transformers::{
    ///     intervention::{Hooks, Layer},
    ///     mamba2::{Mamba2Config, Mamba2Mode, TimeStepClamp},
    /// };
    ///
    /// // Residual width 16; four heads of width 8 with eight state coordinates each.
    /// let device = Default::default();
    /// let mixer = Mamba2Config {
    ///     hidden_size: 16,
    ///     num_heads: 4,
    ///     head_dim: 8,
    ///     state_size: 8,
    ///     groups: 2,
    ///     convolution_kernel: 4,
    ///     chunk_size: 64,
    ///     time_step_clamp: TimeStepClamp::unclamped(),
    ///     normalization_epsilon: 1e-5,
    ///     projection_bias: false,
    ///     convolution_bias: true,
    /// }
    /// .init::<Flex>(&device)?;
    /// let hidden = Tensor::random([1, 5, 16], Distribution::Default, &device);
    ///
    /// let state = Layer::decoder(0).recurrence();
    /// let mut hooks = Hooks::new();
    /// let steps = hooks.capture(state.time_step());
    /// // Token 3 no longer sees what the state held before it.
    /// hooks.edit(state.decay().token(3), |decay| decay.zeros_like());
    /// let output = hooks.run(mixer.activation_points(state), |hooks| {
    ///     mixer.forward_with_hooks(hidden, None, Mamba2Mode::ChunkedPrefill, state, hooks)
    /// })?;
    /// assert_eq!(output.dims(), [1, 5, 16]);
    /// assert_eq!(hooks.get(&steps)?.dims(), [1, 4, 5]);
    /// # Ok::<(), transformers::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward`] and of [`Hooks::apply`].
    pub fn forward_with_hooks(
        &self,
        hidden: Tensor<B, 3>,
        token_mask: Option<&TokenMask<B>>,
        mode: Mamba2Mode,
        points: RecurrencePoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let state = Mamba2State::zeros(
            &self.config(),
            hidden.dims()[0],
            hidden.dtype(),
            &hidden.device(),
        )?;
        self.forward_with_state_and_hooks(hidden, token_mask, &state, mode, points, hooks)
            .map(|(output, _)| output)
    }

    /// Runs a segment like [`Self::forward_with_state`] while emitting the points of its
    /// recurrence.
    ///
    /// The returned state is the one that edits leave behind, so an edit of one token reaches
    /// every later call that continues from it. See [`Self::forward_with_hooks`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward_with_state`] and of [`Hooks::apply`].
    pub fn forward_with_state_and_hooks(
        &self,
        hidden: Tensor<B, 3>,
        token_mask: Option<&TokenMask<B>>,
        state: &Mamba2State<B>,
        mode: Mamba2Mode,
        points: RecurrencePoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Mamba2State<B>)> {
        self.run_segment(hidden, token_mask, state, mode, Some((points, hooks)))
    }

    /// Checks the mask of a segment whose rows run in one mode, and runs it.
    fn run_segment(
        &self,
        hidden: Tensor<B, 3>,
        token_mask: Option<&TokenMask<B>>,
        state: &Mamba2State<B>,
        mode: Mamba2Mode,
        hooks: Option<(RecurrencePoints, &mut Hooks<'_, B>)>,
    ) -> Result<(Tensor<B, 3>, Mamba2State<B>)> {
        let [batch, sequence, _] = self.validate_hidden(&hidden)?;
        let valid = match token_mask {
            Some(mask) => {
                if mask.as_tensor().dims() != [batch, sequence] {
                    return Err(Error::shape(
                        "mamba2.token_mask",
                        format!("[{batch}, {sequence}]"),
                        format!("{:?}", mask.as_tensor().dims()),
                    ));
                }
                if mask.as_tensor().device() != hidden.device() {
                    return Err(Error::BackendCapability(
                        "Mamba-2 input and token mask must share a device".into(),
                    ));
                }
                Some(mask.as_tensor().clone())
            }
            None => None,
        };
        let segment = Segment {
            hidden,
            valid,
            state,
            modes: RowModes::uniform(mode),
            tail: ConvolutionTail::Physical,
            snapshots: false,
        };
        let run = self.run(segment, hooks)?;
        Ok((run.output, run.state))
    }

    /// Advances right-padded rows that may differ in length and execution mode.
    ///
    /// Row `b` of `hidden` holds `rows[b].tokens` valid tokens in its first
    /// columns; later columns are padding that neither advances the state nor
    /// reaches the convolution history, whose last `K - 1` inputs are taken at
    /// each row's own end. A row with zero tokens keeps its state exactly and
    /// its outputs are unspecified. Rows are grouped by mode and each group
    /// runs one scan, so an ordinary decode step (every row recurrent) or
    /// prefill (every row chunked) needs only one.
    ///
    /// # Errors
    ///
    /// Returns a shape error when `rows` does not describe every batch row or
    /// claims more tokens than `hidden` has columns, and the errors of
    /// [`Self::forward_with_state`].
    pub fn forward_rows(
        &self,
        hidden: Tensor<B, 3>,
        rows: &[Mamba2Row],
        state: &Mamba2State<B>,
    ) -> Result<(Tensor<B, 3>, Mamba2State<B>)> {
        self.run_rows(hidden, rows, state, None)
    }

    /// Advances rows like [`Self::forward_rows`] while emitting the points of their recurrence.
    ///
    /// The points show the whole batch, `[batch, head, token, ..]`, whichever mode a row runs
    /// in, and zero behind the last token of a row. See [`Self::forward_with_state_and_hooks`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward_rows`] and of [`Hooks::apply`].
    pub fn forward_rows_with_hooks(
        &self,
        hidden: Tensor<B, 3>,
        rows: &[Mamba2Row],
        state: &Mamba2State<B>,
        points: RecurrencePoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Mamba2State<B>)> {
        self.run_rows(hidden, rows, state, Some((points, hooks)))
    }

    /// Checks right-padded rows, groups them by mode, and runs them.
    fn run_rows(
        &self,
        hidden: Tensor<B, 3>,
        rows: &[Mamba2Row],
        state: &Mamba2State<B>,
        hooks: Option<(RecurrencePoints, &mut Hooks<'_, B>)>,
    ) -> Result<(Tensor<B, 3>, Mamba2State<B>)> {
        let [batch, sequence, _] = self.validate_hidden(&hidden)?;
        let counts = rows.iter().map(|row| row.tokens).collect::<Vec<_>>();
        validate_row_counts(&counts, batch, sequence)?;
        let device = hidden.device();
        let segment = Segment {
            hidden,
            valid: right_padded_validity::<B>(&counts, sequence, &device),
            state,
            modes: RowModes::new(mode_groups(rows), &device)?,
            tail: ConvolutionTail::RowEnds(counts),
            snapshots: false,
        };
        let run = self.run(segment, hooks)?;
        Ok((run.output, run.state))
    }

    /// Advances right-padded rows token by token and returns the state after every token.
    ///
    /// This is the recurrent update applied to `token_counts[b]` tokens of row
    /// `b`, exactly as that many single-token decode calls would apply it
    /// (including rounding through a reduced-precision state dtype). Snapshot
    /// `t` of a row is its state after token `t`, which lets a speculative
    /// verifier commit any accepted prefix of one batched pass. Snapshots at
    /// or beyond a row's token count are unspecified.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward_rows`].
    pub fn forward_rows_with_snapshots(
        &self,
        hidden: Tensor<B, 3>,
        token_counts: &[usize],
        state: &Mamba2State<B>,
    ) -> Result<(Tensor<B, 3>, Mamba2Snapshots<B>)> {
        self.run_snapshots(hidden, token_counts, state, None)
    }

    /// Advances rows like [`Self::forward_rows_with_snapshots`] while emitting the points of
    /// their recurrence.
    ///
    /// Snapshots hold what edits leave behind. See [`Self::forward_rows_with_hooks`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward_rows_with_hooks`].
    pub fn forward_rows_with_snapshots_and_hooks(
        &self,
        hidden: Tensor<B, 3>,
        token_counts: &[usize],
        state: &Mamba2State<B>,
        points: RecurrencePoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Mamba2Snapshots<B>)> {
        self.run_snapshots(hidden, token_counts, state, Some((points, hooks)))
    }

    /// Checks right-padded rows and runs them token by token, recording every state.
    fn run_snapshots(
        &self,
        hidden: Tensor<B, 3>,
        token_counts: &[usize],
        state: &Mamba2State<B>,
        hooks: Option<(RecurrencePoints, &mut Hooks<'_, B>)>,
    ) -> Result<(Tensor<B, 3>, Mamba2Snapshots<B>)> {
        let [batch, sequence, _] = self.validate_hidden(&hidden)?;
        validate_row_counts(token_counts, batch, sequence)?;
        let valid = right_padded_validity::<B>(token_counts, sequence, &hidden.device());
        let segment = Segment {
            hidden,
            valid,
            state,
            modes: RowModes::uniform(Mamba2Mode::Recurrent),
            tail: ConvolutionTail::RowEnds(token_counts.to_vec()),
            snapshots: true,
        };
        let run = self.run(segment, hooks)?;
        let snapshots = run.snapshots.ok_or_else(|| {
            Error::shape(
                "mamba2.snapshots",
                "per-token recurrent states",
                "no recorded snapshots",
            )
        })?;
        Ok((run.output, snapshots))
    }

    /// Checks the `[batch>0, sequence>0, hidden_size]` input extent.
    fn validate_hidden(&self, hidden: &Tensor<B, 3>) -> Result<[usize; 3]> {
        let [batch, sequence, width] = hidden.dims();
        if batch == 0 || sequence == 0 || width != self.hidden_size {
            return Err(Error::shape(
                "mamba2.hidden",
                format!("[batch>0, sequence>0, {}]", self.hidden_size),
                format!("[{batch}, {sequence}, {width}]"),
            ));
        }
        Ok([batch, sequence, width])
    }

    /// Shared core of every entry point: projection, convolution, scan, norm, and output.
    ///
    /// Only what depends on the execution mode, the clamp of the steps and the scan with its
    /// rounding, runs once per group of rows. `hooks` see the points of
    /// [`Self::activation_points`], which show the whole batch.
    fn run(
        &self,
        segment: Segment<'_, B>,
        hooks: Option<(RecurrencePoints, &mut Hooks<'_, B>)>,
    ) -> Result<ScanRun<B>> {
        let Segment {
            hidden,
            valid,
            state,
            modes,
            tail,
            snapshots,
        } = segment;
        let [batch, sequence, _] = hidden.dims();
        let hidden_dtype = hidden.dtype();
        let device = hidden.device();
        let recurrent_dtype = state.recurrent.dtype();
        self.validate_state(state, batch, hidden_dtype, &device)?;
        // Invalid tokens are *replaced* by zeros rather than multiplied by a
        // zero mask, so a non-finite value in a padded slot (for example the
        // output of a fully masked attention row upstream) can never become
        // `0 * inf = NaN` and leak into the state.
        let invalid = valid.as_ref().map(|valid| valid.clone().bool_not());
        let masked = zero_invalid(hidden, invalid.as_ref());
        let projected = operations::linear(masked, &self.in_proj)?;
        // Verified tiling of `[z | xBC | dt]`: `0..I`, `I..I + channels`, then
        // `heads` steps; a validated configuration's projection width fits.
        let ProjectionSlices {
            intermediate,
            dt_start,
        } = projection_slices(self.num_heads, self.head_dim, self.convolution_channels);
        let gate = projected.clone().narrow(2, 0, intermediate);
        let xbc = projected
            .clone()
            .narrow(2, intermediate, self.convolution_channels)
            .swap_dims(1, 2);
        let dt = projected.narrow(2, dt_start, self.num_heads);

        // `joined` is `[batch, channels, (K - 1) + sequence]`: history, then inputs.
        let history = state.convolution.clone().cast(xbc.dtype());
        let joined = Tensor::cat(vec![history, xbc], 2);
        // Exactly Burn's `conv1d`; a one-token decode column skips Flex's
        // per-channel rayon fan-out (`operations::depthwise_conv1d`).
        let convolved = operations::depthwise_conv1d(
            joined.clone(),
            self.conv1d.weight.val(),
            self.conv1d.bias.as_ref().map(|bias| bias.val()),
            self.conv1d.groups,
        );
        let convolved = zero_invalid(
            // SiLU rounded once in F16/BF16, as the reference's `F.silu` is.
            crate::feed_forward::silu(convolved).swap_dims(1, 2),
            invalid.as_ref(),
        );
        // Verified tiling of `[x | B | C]`: `0..I`, then two `G * N` slices.
        let ConvolutionSlices {
            group_state_width,
            c_start,
        } = convolution_slices(intermediate, self.groups, self.state_size);
        let split = |channels: Tensor<B, 3>, heads, width| {
            layout::reshape(channels, [batch, sequence, heads, width])
        };
        let heads = |channels| split(channels, self.num_heads, self.head_dim);
        let groups = |channels| split(channels, self.groups, self.state_size);
        let x = heads(convolved.clone().narrow(2, 0, intermediate));
        let b = groups(convolved.clone().narrow(2, intermediate, group_state_width));
        let c = groups(convolved.narrow(2, c_start, group_state_width));

        let steps = modes.groups.iter().map(|(mode, rows)| {
            let limits = self.time_step_clamp.for_mode(*mode);
            discretization_steps(pick(rows, &dt), self.dt_bias.val(), limits)
        });
        let dt = zero_invalid(modes.join(steps.collect()), invalid.as_ref());
        let rates = -self.a_log.val().cast(DType::F32).exp();

        let mut hooks =
            hooks.map(|(points, hooks)| RecurrenceHooks::new(points, valid, device, hooks));
        let x = show_recurrence(&mut hooks, RecurrencePoints::value, x)?;
        let b = show_recurrence(&mut hooks, RecurrencePoints::write, b)?;
        let c = show_recurrence(&mut hooks, RecurrencePoints::read, c)?;
        let dt = show_recurrence(&mut hooks, RecurrencePoints::time_step, dt)?;
        let decay = StepDecay::Rates(rates).show(&dt, &mut hooks)?;

        let mut scans = Vec::with_capacity(modes.groups.len());
        let mut terminal = Vec::with_capacity(modes.groups.len());
        let mut matrices = None;
        for (mode, rows) in &modes.groups {
            let (x, b, c) = (pick(rows, &x), pick(rows, &b), pick(rows, &c));
            let (dt, decay) = (pick(rows, &dt), decay.pick(rows));
            let initial = pick(rows, &state.recurrent);
            let (scan, recurrent) = match mode {
                Mamba2Mode::Recurrent => {
                    let (scan, recurrent, recorded) =
                        recurrent_scan(x, b, c, dt, decay, self.d.val(), initial, snapshots)?;
                    matrices = recorded;
                    (scan, recurrent)
                }
                Mamba2Mode::ChunkedPrefill => {
                    let skip = self.d.val().cast(DType::F32);
                    let initial = initial.cast(DType::F32);
                    chunked_scan(x, b, c, dt, decay, skip, initial, self.chunk_size)?
                }
            };
            scans.push(scan);
            terminal.push(recurrent.cast(recurrent_dtype));
        }
        let scans = modes.show_scans(&mut hooks, scans)?;
        let gate = heads(activation::silu(gate.cast(DType::F32)));
        let gate = show_recurrence(&mut hooks, RecurrencePoints::output_gate, gate)?;
        let gate = gate.reshape([batch, sequence, intermediate]);
        let normalized = modes.groups.iter().zip(scans).map(|((_, rows), scan)| {
            let scan = scan.flatten(2, 3);
            let normalized = self.norm.forward_activated(scan, pick(rows, &gate))?;
            Ok(normalized.cast(hidden_dtype))
        });
        let normalized = modes.join(normalized.collect::<Result<_>>()?);
        let output = operations::linear(normalized, &self.out_proj)?;
        let width = self.convolution_kernel - 1;
        let snapshots = match matrices {
            Some(recurrent) => Some(Mamba2Snapshots {
                recurrent,
                convolution: convolution_windows(joined.clone(), sequence, width)?,
            }),
            None => None,
        };
        Ok(ScanRun {
            output,
            state: Mamba2State {
                recurrent: modes.join(terminal),
                convolution: tail.select(joined, sequence, width)?,
            },
            snapshots,
        })
    }

    /// Checks external matrix and convolution geometry, dtypes, and devices before tensor math.
    fn validate_state(
        &self,
        state: &Mamba2State<B>,
        batch: usize,
        convolution_dtype: DType,
        device: &B::Device,
    ) -> Result<()> {
        let recurrent = [batch, self.num_heads, self.head_dim, self.state_size];
        let convolution = [
            batch,
            self.convolution_channels,
            self.convolution_kernel - 1,
        ];
        if state.recurrent.dims() != recurrent
            || !matches!(
                state.recurrent.dtype(),
                DType::F32 | DType::F16 | DType::BF16
            )
        {
            return Err(Error::shape(
                "mamba2.state.recurrent",
                format!("{recurrent:?} F32/F16/BF16"),
                format!("{:?} {:?}", state.recurrent.dims(), state.recurrent.dtype()),
            ));
        }
        if state.convolution.dims() != convolution || state.convolution.dtype() != convolution_dtype
        {
            return Err(Error::shape(
                "mamba2.state.convolution",
                format!("{convolution:?} {convolution_dtype:?}"),
                format!(
                    "{:?} {:?}",
                    state.convolution.dims(),
                    state.convolution.dtype()
                ),
            ));
        }
        if &state.recurrent.device() != device || &state.convolution.device() != device {
            return Err(Error::BackendCapability(
                "Mamba-2 input and recurrent state must share a device".into(),
            ));
        }
        Ok(())
    }
}

/// The state of every row after each token of a recurrent segment.
#[derive(Clone, Debug)]
pub struct Mamba2Snapshots<B: Backend> {
    /// Matrices `[batch, tokens, heads, head_dim, state_size]` in the state dtype.
    pub recurrent: Tensor<B, 5>,
    /// Convolution histories `[batch, tokens, channels, K - 1]`.
    pub convolution: Tensor<B, 4>,
}

/// One mixer pass: the tokens, the state before them, and how to run them.
struct Segment<'a, B: Backend> {
    /// Residual states `[batch, sequence, hidden_size]`.
    hidden: Tensor<B, 3>,
    /// Which `[batch, sequence]` columns hold a token; `None` when all do.
    valid: Option<Tensor<B, 2, Bool>>,
    /// State before the first token.
    state: &'a Mamba2State<B>,
    /// Execution mode of every row.
    modes: RowModes<B>,
    /// Which `K - 1` convolution inputs become the next history.
    tail: ConvolutionTail,
    /// Whether to record the state after every token, which only recurrent rows can.
    snapshots: bool,
}

/// Output, terminal state, and optional per-token snapshots of one mixer pass.
struct ScanRun<B: Backend> {
    /// Mixer output `[batch, sequence, hidden_size]`.
    output: Tensor<B, 3>,
    /// Terminal state after every row's segment.
    state: Mamba2State<B>,
    /// States after every token, when requested in recurrent mode.
    snapshots: Option<Mamba2Snapshots<B>>,
}

/// Which `K - 1` convolution inputs become the next history.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ConvolutionTail {
    /// The last `K - 1` physical columns, whatever the mask says.
    Physical,
    /// Columns `count_b .. count_b + K - 1` of `[history, inputs]`: each row's own end.
    RowEnds(
        /// Valid tokens per row, all at the start of the row.
        Vec<usize>,
    ),
}

impl ConvolutionTail {
    /// Selects `[batch, channels, width]` history from `joined = [history, inputs]`.
    fn select<B: Backend>(
        &self,
        joined: Tensor<B, 3>,
        sequence: usize,
        width: usize,
    ) -> Result<Tensor<B, 3>> {
        let counts = match self {
            Self::RowEnds(counts) if !rows_full(counts, sequence) => counts,
            // Every row ends at the last column: the physical tail is the row tail.
            Self::Physical | Self::RowEnds(_) => {
                return Ok(joined.narrow(2, sequence, width));
            }
        };
        let [batch, channels, _] = joined.dims();
        // Row `b` reads joined columns `counts[b] .. counts[b] + width`.
        let starts = row_end_columns(counts, width).ok_or_else(index_range_error)?;
        let index = Tensor::<B, 3, Int>::from_data(
            TensorData::new(starts, [batch, 1, width]),
            &joined.device(),
        )
        .expand([batch, channels, width]);
        Ok(joined.gather(2, index))
    }
}

/// Returns `[batch, tokens, channels, width]` convolution histories after every token.
///
/// The history after token `t` is columns `t + 1 .. t + 1 + width` of
/// `joined = [history, inputs]`; one `select` gathers all of them.
fn convolution_windows<B: Backend>(
    joined: Tensor<B, 3>,
    sequence: usize,
    width: usize,
) -> Result<Tensor<B, 4>> {
    let [batch, channels, _] = joined.dims();
    // Token `t` reads joined columns `t + 1 .. t + 1 + width`.
    let columns = window_columns(sequence, width).ok_or_else(index_range_error)?;
    // The verified columns number exactly `sequence * width`.
    let count = columns.len();
    let index = Tensor::<B, 1, Int>::from_data(TensorData::new(columns, [count]), &joined.device());
    Ok(joined
        .select(2, index)
        .reshape([batch, channels, sequence, width])
        .swap_dims(1, 2))
}

/// Reports a host index beyond Burn's signed `i64` index range.
fn index_range_error() -> Error {
    Error::configuration("mamba2.index", "index exceeds the signed index range")
}

/// Uploads batch-row indices as a `[rows]` selector.
fn row_selector<B: Backend>(rows: &[usize], device: &B::Device) -> Result<Tensor<B, 1, Int>> {
    let values = signed_rows(rows).ok_or_else(index_range_error)?;
    Ok(Tensor::from_data(
        TensorData::new(values, [rows.len()]),
        device,
    ))
}

/// Checks one token count per row, none above the padded width.
fn validate_row_counts(counts: &[usize], batch: usize, sequence: usize) -> Result<()> {
    if !row_counts_fit(counts, batch, sequence) {
        return Err(Error::shape(
            "mamba2.rows",
            format!("{batch} token counts of at most {sequence}"),
            format!("{counts:?}"),
        ));
    }
    Ok(())
}

/// Builds the `[batch, sequence]` validity of right-padded rows, or `None` when all are full.
fn right_padded_validity<B: Backend>(
    counts: &[usize],
    sequence: usize,
    device: &B::Device,
) -> Option<Tensor<B, 2, Bool>> {
    if rows_full(counts, sequence) {
        return None;
    }
    // Row-major: column `c` of row `b` is valid exactly when `c < counts[b]`.
    let flags = right_padded_flags(counts, sequence);
    Some(Tensor::from_data(
        TensorData::new(flags, [counts.len(), sequence]),
        device,
    ))
}

/// Rows grouped by execution mode, and the permutation that restores batch order.
#[derive(Debug, PartialEq, Eq)]
struct RowGroups {
    /// Non-empty `(mode, ascending rows)` groups in first-appearance order of the modes.
    groups: Vec<(Mamba2Mode, Vec<usize>)>,
    /// `restore[b]` is row `b`'s position in the concatenation of the groups.
    restore: Vec<usize>,
}

/// Partitions rows by execution mode, in first-appearance order of the modes.
///
/// Inactive rows (zero tokens) are identity transitions under either mode, so
/// they join the first active row's group instead of forcing a second pass.
/// The verified [`partition_modes`] decides the groups and their inverse
/// permutation; this only drops an empty second group.
fn mode_groups(rows: &[Mamba2Row]) -> RowGroups {
    let ModePartition {
        first_mode,
        first,
        second_mode,
        second,
        restore,
    } = partition_modes(rows);
    let groups = [(first_mode, first), (second_mode, second)]
        .into_iter()
        .filter(|(_, members)| !members.is_empty())
        .collect();
    RowGroups { groups, restore }
}

/// The rows of one pass by execution mode, and the way back to batch order.
struct RowModes<B: Backend> {
    /// The modes in use, each with its `[rows]` in the batch; `None` stands for all rows.
    groups: Vec<(Mamba2Mode, RowSelector<B>)>,
    /// Position of every batch row in the concatenated groups; `None` for a single group.
    restore: RowSelector<B>,
}

/// Batch rows to select, or `None` for all of them in their order.
type RowSelector<B> = Option<Tensor<B, 1, Int>>;

/// Returns the selected rows of a batch-major tensor.
fn pick<B: Backend, const D: usize>(rows: &RowSelector<B>, tensor: &Tensor<B, D>) -> Tensor<B, D> {
    match rows {
        Some(rows) => tensor.clone().select(0, rows.clone()),
        None => tensor.clone(),
    }
}

impl<B: Backend> RowModes<B> {
    /// Runs every row in `mode`.
    fn uniform(mode: Mamba2Mode) -> Self {
        Self {
            groups: vec![(mode, None)],
            restore: None,
        }
    }

    /// Uploads the row indices of `groups`; a single group needs none.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a row beyond the signed index range.
    fn new(groups: RowGroups, device: &B::Device) -> Result<Self> {
        let RowGroups { groups, restore } = groups;
        if let [(mode, _)] = groups.as_slice() {
            return Ok(Self::uniform(*mode));
        }
        let groups = groups
            .into_iter()
            .map(|(mode, members)| Ok((mode, Some(row_selector::<B>(&members, device)?))))
            .collect::<Result<_>>()?;
        Ok(Self {
            groups,
            restore: Some(row_selector::<B>(&restore, device)?),
        })
    }

    /// Joins one batch-major tensor per group, all of one dtype, in batch order.
    fn join<const D: usize>(&self, mut parts: Vec<Tensor<B, D>>) -> Tensor<B, D> {
        if parts.len() == 1 {
            // The only group is the batch; `cat` would copy it.
            return parts.swap_remove(0);
        }
        pick(&self.restore, &Tensor::cat(parts, 0))
    }

    /// Shows what the heads of all rows read, one `[rows, token, head, channel]` scan per
    /// group, and returns the scans to carry on with.
    ///
    /// The scans round to different dtypes in the two modes. F32 holds the values of both, so
    /// a captured output has one dtype whatever the mode.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Hooks::apply`].
    fn show_scans(
        &self,
        hooks: &mut Option<RecurrenceHooks<'_, '_, B>>,
        scans: Vec<Tensor<B, 4>>,
    ) -> Result<Vec<Tensor<B, 4>>> {
        let (Some(hooks), Some(first)) = (hooks, scans.first()) else {
            return Ok(scans);
        };
        let mut shape = first.dims();
        shape[0] = scans.iter().map(|scan| scan.dims()[0]).sum();
        let point = hooks.points().head_output();
        let edited = hooks.show_derived(point, shape, DType::F32, || {
            let shown = scans.iter().map(|scan| scan.clone().cast(DType::F32));
            self.join(shown.collect())
        })?;
        let Some(edited) = edited else {
            return Ok(scans);
        };
        let groups = self.groups.iter().zip(scans);
        Ok(groups
            .map(|((_, rows), scan)| pick(rows, &edited).cast(scan.dtype()))
            .collect())
    }
}

/// Where the scans take the decay of every token from.
#[derive(Clone, Debug)]
pub(crate) enum StepDecay<B: Backend> {
    /// From the step: `exp(dt_t A)`.
    Rates(
        /// Continuous-time rates `A < 0`, `[heads]` in F32.
        Tensor<B, 1>,
    ),
    /// From an experiment, whatever the step is.
    Factors(
        /// Factors `[batch, sequence, heads]` in F32, one at padding.
        Tensor<B, 3>,
    ),
}

impl<B: Backend> StepDecay<B> {
    /// Shows the decays that follow from the `[batch, sequence, heads]` steps to the hooks, if
    /// there are any, and returns where to take them from after any edit.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Hooks::apply`].
    fn show(
        self,
        steps: &Tensor<B, 3>,
        hooks: &mut Option<RecurrenceHooks<'_, '_, B>>,
    ) -> Result<Self> {
        let (Some(hooks), Self::Rates(rates)) = (hooks, &self) else {
            return Ok(self);
        };
        let point = hooks.points().decay();
        let edited = hooks.show_derived(point, steps.dims(), DType::F32, || {
            (steps.clone().cast(DType::F32) * rates.clone().unsqueeze::<3>()).exp()
        })?;
        Ok(match edited {
            Some(factors) => Self::Factors(hooks.fill_padding(factors, 1.0)),
            None => self,
        })
    }

    /// Restricts the decays to the selected batch rows.
    fn pick(&self, rows: &RowSelector<B>) -> Self {
        match self {
            Self::Rates(rates) => Self::Rates(rates.clone()),
            Self::Factors(factors) => Self::Factors(pick(rows, factors)),
        }
    }
}

/// Applies the learned discretization bias, the positive-step transform, and the clamp.
///
/// The reference adds `dt_bias` and evaluates `softplus` while `dt` still has
/// the fused projection's dtype; PyTorch's reduced-precision softplus kernel
/// computes `x > 20 ? x : log1p(exp(x))` in F32 and rounds once. This
/// function reproduces that graph exactly: the bias addition rounds in the
/// projection dtype, the thresholded softplus (shared with Gated DeltaNet)
/// runs in F32, and the result returns to the projection dtype immediately.
/// Burn's own `softplus`, `log(exp(x) + 1)`, would overflow above `x = 88.7`
/// and round small F16 results to zero. Only the scan promotes the stored
/// result to F32. Callers give invalid semantic tokens `dt = 0`, an identity
/// transition, with [`zero_invalid`].
fn discretization_steps<B: Backend>(
    dt: Tensor<B, 3>,
    bias: Tensor<B, 1>,
    limits: Option<TimeStepLimits>,
) -> Tensor<B, 3> {
    let dtype = dt.dtype();
    let heads = dt.dims()[2];
    let biased = dt + bias.cast(dtype).reshape([1, 1, heads]);
    let mut dt = softplus(biased.cast(DType::F32)).cast(dtype);
    if let Some(limits) = limits {
        dt = dt.clamp_min(limits.lower);
        if let Some(upper) = limits.upper {
            dt = dt.clamp_max(upper);
        }
    }
    dt
}

/// Replaces every channel of invalid tokens (`invalid` is `[batch, sequence]`) with zero.
///
/// Valid entries are returned bit for bit, so this equals multiplying by a
/// `{0, 1}` mask for finite inputs while also clearing non-finite padding.
fn zero_invalid<B: Backend>(
    values: Tensor<B, 3>,
    invalid: Option<&Tensor<B, 2, Bool>>,
) -> Tensor<B, 3> {
    match invalid {
        Some(invalid) => {
            let invalid = layout::insert_axis::<_, 2, 3, _>(invalid.clone(), 2);
            let shape = values.dims();
            values.mask_fill(invalid.expand(shape), 0.0)
        }
        None => values,
    }
}

/// Expands one token's group-shared `B` or `C` `[batch, groups, state]` to every head.
///
/// Heads of a group are contiguous, so this is a broadcast followed by a
/// reshape to `[batch, heads, state]`; it materializes only one token.
fn heads_from_groups<B: Backend>(grouped: Tensor<B, 3>, heads: usize) -> Tensor<B, 3> {
    let [batch, groups, state] = grouped.dims();
    if groups == heads {
        return grouped;
    }
    // The validated geometry makes `groups` divide `heads`.
    grouped
        .unsqueeze_dim::<4>(2)
        .expand([batch, groups, heads_per_group(heads, groups), state])
        .reshape([batch, heads, state])
}

/// Executes the reference single-token selective-state update for every token.
///
/// Inputs are `x [b, t, h, p]`, group-shared `b/c [b, t, g, n]`, `dt [b, t, h]`,
/// the decay of every token, `d [h]`, and state `[b, h, p, n]`. The decay and the
/// accumulated state are F32. The input-dependent update is formed as
/// `(dt * B) * x` in the activation dtype, matching the reference's two
/// rounding points, before promotion into the state addition. For the output,
/// the new F32 state is rounded to `C`'s dtype before contraction and the
/// `D * x` skip is also evaluated there. When the state dtype is F16/BF16,
/// every iteration rounds through it, so a multi-token call equals repeated
/// single-token calls. With `collect`, the rounded state after every token is
/// returned as `[b, t, h, p, n]` snapshots.
///
/// Decode is one token, so the group-to-head expansion of `B` and `C` costs
/// one `[b, h, n]` copy per token and keeps the reference contraction layout.
/// The dominant non-GEMM cost is the `[b, h, p, n]` update itself: as a
/// broadcast product of `[b, h, 1, n]` by `[b, h, p, 1]`, Burn Flex 0.21 first
/// copies the stride-zero left operand with a scalar strided walk, about 18%
/// of a Nemotron-H decode step. On inference Flex the update is therefore
/// formed as a batched outer product with a single summand
/// ([`input_update`]), which rounds identically and is 16–19x faster there.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn recurrent_scan<B: Backend>(
    x: Tensor<B, 4>,
    b: Tensor<B, 4>,
    c: Tensor<B, 4>,
    dt: Tensor<B, 3>,
    decay: StepDecay<B>,
    d: Tensor<B, 1>,
    state: Tensor<B, 4>,
    collect: bool,
) -> Result<(Tensor<B, 4>, Tensor<B, 4>, Option<Tensor<B, 5>>)> {
    let outer_product_as_matmul = operations::is_inference_flex::<B>(&x.device());
    recurrent_scan_with(
        x,
        b,
        c,
        dt,
        decay,
        d,
        state,
        collect,
        outer_product_as_matmul,
    )
}

/// [`recurrent_scan`] with an explicit choice of [`input_update`] form.
///
/// Both forms round identically; tests and the timing benchmark call this to
/// compare them on one backend.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn recurrent_scan_with<B: Backend>(
    x: Tensor<B, 4>,
    b: Tensor<B, 4>,
    c: Tensor<B, 4>,
    dt: Tensor<B, 3>,
    decay: StepDecay<B>,
    d: Tensor<B, 1>,
    state: Tensor<B, 4>,
    collect: bool,
    outer_product_as_matmul: bool,
) -> Result<(Tensor<B, 4>, Tensor<B, 4>, Option<Tensor<B, 5>>)> {
    let [batch, sequence, heads, head_dim] = x.dims();
    let state_size = b.dims()[3];
    let activation_dtype = x.dtype();
    let state_dtype = state.dtype();
    let mut state = state.cast(DType::F32);
    let mut outputs = Vec::with_capacity(sequence);
    let mut snapshots = Vec::with_capacity(if collect { sequence } else { 0 });
    let d = d.cast(activation_dtype).reshape([1, heads, 1]);
    for token in 0..sequence {
        let x_t = x.clone().narrow(1, token, 1).squeeze_dim::<3>(1);
        let b_t = heads_from_groups(b.clone().narrow(1, token, 1).squeeze_dim::<3>(1), heads);
        let c_t = heads_from_groups(c.clone().narrow(1, token, 1).squeeze_dim::<3>(1), heads);
        let dt_t = dt.clone().narrow(1, token, 1).squeeze_dim::<2>(1);
        let decay = match &decay {
            StepDecay::Rates(a) => {
                (dt_t.clone().cast(DType::F32) * a.clone().reshape([1, heads])).exp()
            }
            StepDecay::Factors(factors) => factors.clone().narrow(1, token, 1).squeeze_dim::<2>(1),
        };
        let decay = layout::reshape(decay, [batch, heads, 1, 1]);
        let update = input_update(dt_t, b_t, x_t.clone(), outer_product_as_matmul);
        let next_state = state * decay + update.cast(DType::F32);

        let state_for_output =
            next_state
                .clone()
                .cast(c_t.dtype())
                .reshape([batch * heads, head_dim, state_size]);
        let c_for_output = c_t.reshape([batch * heads, state_size, 1]);
        let output = state_for_output
            .matmul(c_for_output)
            .reshape([batch, heads, head_dim])
            + x_t * d.clone();
        outputs.push(output.unsqueeze_dim::<4>(1));

        // `copy_(ssm_states.to(state.dtype))` in the reference makes reduced
        // cache precision observable on the next recurrent token.
        let stored = next_state.cast(state_dtype);
        if collect {
            snapshots.push(layout::insert_axis::<_, 4, 5, _>(stored.clone(), 1));
        }
        state = stored.cast(DType::F32);
    }
    if state.dims() != [batch, heads, head_dim, state_size] {
        return Err(Error::shape(
            "mamba2.scan_state",
            format!("[{batch}, {heads}, {head_dim}, {state_size}]"),
            format!("{:?}", state.dims()),
        ));
    }
    Ok((
        Tensor::cat(outputs, 1),
        state.cast(state_dtype),
        collect.then(|| Tensor::cat(snapshots, 1)),
    ))
}

/// Forms one token's input-dependent state update `(dt · B) ⊗ x`, shaped `[b, h, p, n]`.
///
/// `dt_t` is `[b, h]`, `b_t` the head-expanded `[b, h, n]`, and `x_t` is
/// `[b, h, p]`, all in the activation dtype. The reference rounds twice:
/// `dB = dt · B`, then `dB · x` (`modeling_mamba2.py`, `dB = dt * B` and
/// `dBx = dB * x`). Both forms keep exactly those roundings:
///
/// - the broadcast form multiplies `[b, h, 1, n]` by `[b, h, p, 1]`;
/// - the matmul form multiplies `x` as `[b·h, p, 1]` by `dB` as `[b·h, 1, n]`.
///   A product over a single summand is one correctly rounded product per
///   element (`x_i · dB_j`, and multiplication commutes exactly); half
///   precision GEMMs on Flex form that product in F32, where an F16 or BF16
///   product is exact, and round it once, like the elementwise kernels.
///
/// The matmul form avoids Burn Flex 0.21's scalar strided copy of the
/// stride-zero broadcast operand, so [`recurrent_scan`] selects it on
/// inference Flex (`outer_product_as_matmul`) and keeps the fused elementwise
/// product on CubeCL and autodiff backends. `mamba2_tests.rs` checks that the
/// two forms agree bit for bit in F32, F16, and BF16.
fn input_update<B: Backend>(
    dt_t: Tensor<B, 2>,
    b_t: Tensor<B, 3>,
    x_t: Tensor<B, 3>,
    outer_product_as_matmul: bool,
) -> Tensor<B, 4> {
    let [batch, heads, head_dim] = x_t.dims();
    let state_size = b_t.dims()[2];
    if outer_product_as_matmul {
        let discretized_b =
            (layout::insert_axis(dt_t, 2) * b_t).reshape([batch * heads, 1, state_size]);
        x_t.reshape([batch * heads, head_dim, 1])
            .matmul(discretized_b)
            .reshape([batch, heads, head_dim, state_size])
    } else {
        let discretized_b = layout::reshape(dt_t, [batch, heads, 1, 1]) * b_t.unsqueeze_dim::<4>(2);
        discretized_b * x_t.unsqueeze_dim::<4>(3)
    }
}

/// Score-plane element budget that bounds the number of chunks in one vectorized block.
///
/// A block of `c` chunks of width `l` materializes `[batch, heads, c, l, l]`
/// F32 transition and weighted-kernel planes (plus cumulative-sum and masking
/// temporaries of the same shape, and a group-shared `[batch, groups, c, l, l]`
/// `C · Bᵀ` plane). The scan picks `c = clamp(budget / (batch·heads·l²), 1,
/// chunks)`, so a plane holds at most `max(2^24, batch·heads·l²)` elements:
/// the budget bounds the chunks per block, but one chunk is always admitted,
/// so a single chunk larger than the budget (for example 64 heads with
/// `l = 128` at batch 32, `2^25` elements or 128 MiB per plane) still runs as
/// one block and the peak is a small constant multiple of that plane.
/// `2^24` elements (64 MiB per plane) admits 16 chunks of 128 tokens for 64
/// heads at batch one, which replaces 16 sequential chunk iterations of about
/// 40 kernels each by one batched pass. Memory stays independent of the
/// prompt length.
pub(crate) const SCAN_BLOCK_ELEMENTS: usize = 1 << 24;

/// Executes the SSD scan over blocks of chunks, carrying only terminal state between blocks.
///
/// Inputs are `x [b, t, h, p]`, group-shared `b/c [b, t, g, n]`, `dt [b, t, h]`,
/// the decay of every token, F32 `d [h]`, and the F32 initial state `[b, h, p, n]`.
/// Returns F32 outputs `[b, t, h, p]` and the F32 terminal state. Chunk
/// boundaries are at multiples of `chunk_size` from the segment start, as in
/// the reference; see [`scan_block`] for the per-block algebra.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunked_scan<B: Backend>(
    x: Tensor<B, 4>,
    b: Tensor<B, 4>,
    c: Tensor<B, 4>,
    dt: Tensor<B, 3>,
    decay: StepDecay<B>,
    d: Tensor<B, 1>,
    state: Tensor<B, 4>,
    chunk_size: usize,
) -> Result<(Tensor<B, 4>, Tensor<B, 4>)> {
    chunked_scan_with_budget(
        x,
        b,
        c,
        dt,
        decay,
        d,
        state,
        chunk_size,
        SCAN_BLOCK_ELEMENTS,
    )
}

/// [`chunked_scan`] with an explicit per-block score-plane budget.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunked_scan_with_budget<B: Backend>(
    x: Tensor<B, 4>,
    b: Tensor<B, 4>,
    c: Tensor<B, 4>,
    dt: Tensor<B, 3>,
    decay: StepDecay<B>,
    d: Tensor<B, 1>,
    mut state: Tensor<B, 4>,
    chunk_size: usize,
    budget: usize,
) -> Result<(Tensor<B, 4>, Tensor<B, 4>)> {
    let [batch, sequence, heads, head_dim] = x.dims();
    let groups = b.dims()[2];
    // `group_width` exists exactly when `groups > 0` divides `heads`, which is
    // `heads_per_group`'s precondition in every block.
    if sequence == 0 || chunk_size == 0 || plan::group_width(heads, groups).is_none() {
        return Err(Error::configuration(
            "mamba2.chunk",
            "the scan needs tokens, a non-zero chunk width, and groups dividing the heads",
        ));
    }
    let device = x.device();
    // Head-major F32 operands, permuted once for the whole segment.
    let x = x.cast(DType::F32).swap_dims(1, 2);
    let dt = dt.cast(DType::F32).swap_dims(1, 2);
    let b = b.cast(DType::F32).swap_dims(1, 2);
    let c = c.cast(DType::F32).swap_dims(1, 2);
    let decay = match decay {
        StepDecay::Rates(a) => StepDecay::Rates(a),
        StepDecay::Factors(factors) => StepDecay::Factors(factors.swap_dims(1, 2)),
    };
    let d = d.reshape([1, heads, 1, 1]);
    let chunks = ceil_div_usize(sequence, chunk_size);
    // `clamp(budget / plane, 1, chunks)` chunks per block, by the verified planners.
    let block_chunks = scan_block_chunks(batch, heads, chunk_size, budget, chunks);
    let masks = SegmentMasks::new(chunk_size, &device);
    let blocks = scan_blocks(sequence, chunk_size, block_chunks);
    let mut outputs = Vec::with_capacity(blocks.len());
    for ScanBlock {
        start,
        width,
        chunks: count,
        padding,
    } in blocks
    {
        // One number per head and token, `[b, h, c, l]`.
        let numbers = |steps: &Tensor<B, 3>, fill: f64| {
            let steps = pad_time(steps.clone().narrow(2, start, width), padding, fill);
            layout::reshape(steps, [batch, heads, count, chunk_size])
        };
        // One vector per head or group and token, `[b, h, c, l, p]` or `[b, g, c, l, n]`.
        let vectors = |steps: &Tensor<B, 4>| {
            let [_, rows, _, size] = steps.dims();
            let steps = pad_time(steps.clone().narrow(2, start, width), padding, 0.0);
            layout::reshape(steps, [batch, rows, count, chunk_size, size])
        };
        let dt = numbers(&dt, 0.0);
        let decay = match &decay {
            StepDecay::Rates(a) => {
                Decay::Logarithm(dt.clone() * a.clone().reshape([1, heads, 1, 1]))
            }
            StepDecay::Factors(factors) => Decay::Factor(numbers(factors, 1.0)),
        };
        let operands = BlockOperands {
            x: vectors(&x),
            dt,
            decay,
            b: vectors(&b),
            c: vectors(&c),
        };
        let x_block = operands.x.clone();
        let (output, next) = scan_block(operands, state, &masks)?;
        // `width + padding == count * chunk_size`, the block's padded length.
        let output = (output + x_block * d.clone().unsqueeze_dim::<5>(4))
            .reshape([batch, heads, width + padding, head_dim])
            .narrow(2, 0, width);
        outputs.push(output);
        state = next;
    }
    Ok((Tensor::cat(outputs, 2).swap_dims(1, 2), state))
}

/// Appends `padding` steps of `fill` along the time axis, dimension 2 of a head- or
/// group-major tensor.
///
/// Zero `x`, `B`, `C`, and `dt`, and a decay factor of one, are exact identity
/// transitions: they leave the state unchanged and their outputs are discarded.
fn pad_time<B: Backend, const D: usize>(
    tensor: Tensor<B, D>,
    padding: usize,
    fill: f64,
) -> Tensor<B, D> {
    if padding == 0 {
        return tensor;
    }
    let mut shape = tensor.dims();
    shape[2] = padding;
    let steps = Tensor::full(shape, fill, (&tensor.device(), tensor.dtype()));
    Tensor::cat(vec![tensor, steps], 2)
}

/// One block of `c` whole chunks of width `l`, head- or group-major, in F32.
struct BlockOperands<B: Backend> {
    /// Values `[b, h, c, l, p]`.
    x: Tensor<B, 5>,
    /// Discretization steps `[b, h, c, l]`.
    dt: Tensor<B, 4>,
    /// Decays `[b, h, c, l]`.
    decay: Decay<B, 4>,
    /// Group-shared input projections `[b, g, c, l, n]`.
    b: Tensor<B, 5>,
    /// Group-shared output projections `[b, g, c, l, n]`.
    c: Tensor<B, 5>,
}

/// Evaluates every chunk of a block at once and returns `(outputs, terminal_state)`.
///
/// With `ld = dt A`, within-chunk cumulative decays `cum`, and chunk totals
/// `D_k = cum_k[l - 1]`, the algorithm (Mamba-2's SSD "minimal" form) is:
///
/// 1. intra-chunk outputs `Y_diag = ((C Bᵀ) ⊙ L) (dt x)` with the stable
///    segmented transitions `L[t,s] = exp(sum_{s<u<=t} ld[u])`; `C Bᵀ` is
///    computed once per *group* and broadcast over its heads;
/// 2. each chunk's state from zero, `S_k = sum_t exp(D_k - cum_t) dt_t x_t B_tᵀ`;
/// 3. the chunk-entry states `S_in(k) = exp(D_{k-1}) S_in(k-1) + S_{k-1}`
///    for all `k` at once, as one `[c+1, c+1]` segmented-decay matrix
///    (the same stable segment sum over `[0, D_0, …, D_{c-1}]`) applied to
///    `[S_0, S_1, …]` with the block's initial state prepended;
/// 4. the carried-state outputs `Y_off[t] = exp(cum_t) C_t · S_in(k)`.
///
/// `B` and `C` stay group-shared throughout: the state contractions broadcast
/// them across the heads of their group instead of copying them per head.
fn scan_block<B: Backend>(
    operands: BlockOperands<B>,
    initial: Tensor<B, 4>,
    masks: &SegmentMasks<B>,
) -> Result<(Tensor<B, 5>, Tensor<B, 4>)> {
    let BlockOperands { x, dt, decay, b, c } = operands;
    let [batch, heads, chunks, width, head_dim] = x.dims();
    let [_, groups, _, _, state_size] = b.dims();
    // `chunked_scan_with_budget` checked that the groups split the heads.
    let per_group = heads_per_group(heads, groups);
    let BlockDecays {
        transitions,
        from_start,
        to_end,
        carry,
    } = BlockDecays::new(decay, masks);
    // C_t · B_s for every target/source pair, once per group: [b, g, c, l, l].
    let content = c.clone().matmul(b.clone().swap_dims(3, 4));
    // `[b, h, ..]` to `[b, g, h / g, ..]`, which matrices of a group, `[b, g, 1, ..]`, broadcast to.
    let by_group = |matrices: Tensor<B, 5>| {
        let [_, _, chunks, rows, columns] = matrices.dims();
        layout::reshape(matrices, [batch, groups, per_group, chunks, rows, columns])
    };
    let across_group = |matrices: Tensor<B, 5>| layout::insert_axis::<_, 5, 6, _>(matrices, 2);
    // `[b, h, c, l]` to `[b, h, c, l, 1]`, which scales the vectors of every token.
    let scales = |numbers: Tensor<B, 4>| layout::insert_axis::<_, 4, 5, _>(numbers, 4);

    let weighted = (by_group(transitions) * across_group(content))
        .reshape([batch, heads, chunks, width, width]);
    let input = x * scales(dt);
    let diagonal = weighted.matmul(input.clone());

    // Chunk-local states from zero: [b, h, c, p, n].
    let local = by_group(input * scales(to_end))
        .swap_dims(4, 5)
        .matmul(across_group(b))
        .reshape([batch, heads, chunks, head_dim * state_size]);

    // Chunk-entry states from the segmented chunk decays: [b, h, c + 1, p * n].
    let states = carry.matmul(Tensor::cat(
        vec![
            initial.reshape([batch, heads, 1, head_dim * state_size]),
            local,
        ],
        2,
    ));
    let terminal = states
        .clone()
        .narrow(2, chunks, 1)
        .reshape([batch, heads, head_dim, state_size]);
    let entry = layout::reshape(
        states.narrow(2, 0, chunks),
        [batch, groups, per_group, chunks, head_dim, state_size],
    );

    // Outputs carried from each chunk's entry state: [b, h, c, l, p].
    let carried = entry.matmul(across_group(c.swap_dims(3, 4)));
    let carried = if width == 1 {
        // The product is `[.., p, 1]`, and `[.., 1, p]` has the same order. After a swap, or with
        // `p = 1`, its gradient could be a view that ends in one element, which CubeCL backends
        // reshape wrongly in the backward pass (see `layout::reshape`). On the way through one
        // axis the gradient is copied in its order, and the product not at all.
        carried
            .flatten::<1>(0, 5)
            .reshape([batch, heads, chunks, 1, head_dim])
    } else {
        carried
            .reshape([batch, heads, chunks, head_dim, width])
            .swap_dims(3, 4)
    };
    let off_diagonal = carried * scales(from_start);
    Ok((diagonal + off_diagonal, terminal))
}

/// What the tokens of every chunk leave of the state, in the forms that [`scan_block`] reads.
///
/// `cum_t` is the sum of `ld = dt A` from the start of the chunk to token `t`, and `D` its last
/// entry.
struct BlockDecays<B: Backend> {
    /// `L[t, s]`: from token `s` to token `t` of a chunk, `[b, h, c, l, l]`.
    transitions: Tensor<B, 5>,
    /// `exp(cum_t)`: from before the chunk to token `t`, `[b, h, c, l]`.
    from_start: Tensor<B, 4>,
    /// `exp(D - cum_t)`: from token `t` to the end of the chunk, `[b, h, c, l]`.
    to_end: Tensor<B, 4>,
    /// The same as `transitions` for whole chunks behind the block's initial state,
    /// `[b, h, c + 1, c + 1]`.
    carry: Tensor<B, 4>,
}

impl<B: Backend> BlockDecays<B> {
    /// Joins the `[b, h, c, l]` decays of consecutive tokens.
    ///
    /// Logarithms are added and factors, which an experiment set, multiplied. `masks` belong to
    /// the chunk width `l`.
    fn new(decay: Decay<B, 4>, masks: &SegmentMasks<B>) -> Self {
        match decay {
            Decay::Logarithm(log_decay) => {
                let last = log_decay.dims()[3] - 1;
                let cumulative = log_decay.clone().cumsum(3);
                let totals = cumulative.clone().narrow(3, last, 1);
                let chunks = behind_initial_state(totals.clone(), 0.0);
                let carry = SegmentMasks::new(chunks.dims()[3], &chunks.device());
                Self {
                    transitions: masks.transitions(log_decay),
                    from_start: cumulative.clone().exp(),
                    to_end: (totals - cumulative).exp(),
                    carry: carry.transitions(chunks).squeeze_dim(2),
                }
            }
            Decay::Factor(factor) => {
                let last = factor.dims()[3] - 1;
                let products = ChunkProducts::new(factor);
                let totals = products.from_start.clone().narrow(3, last, 1);
                Self {
                    transitions: products.between,
                    from_start: products.from_start,
                    to_end: products.to_end,
                    carry: segment_products(behind_initial_state(totals, 1.0)).squeeze_dim(2),
                }
            }
        }
    }
}

/// Lines up the decays of whole chunks, `[b, h, c, 1]`, as the steps `[b, h, 1, c + 1]` of one
/// sequence.
///
/// Its first step is `identity`: the initial state of the block stands where the first chunk's
/// local state would stand, and nothing decays before it.
fn behind_initial_state<B: Backend>(totals: Tensor<B, 4>, identity: f64) -> Tensor<B, 4> {
    let [batch, heads, ..] = totals.dims();
    let place = (&totals.device(), totals.dtype());
    let first = Tensor::full([batch, heads, 1, 1], identity, place);
    Tensor::cat(vec![first, totals.swap_dims(2, 3)], 3)
}

/// Triangular tables for stable segmented sums over one chunk width, built once per scan.
///
/// Both tables are flattened `[1, 1, 1, w·w]` F32 rows indexed `u · w + s`
/// for target (term) row `u` and source column `s`. On inference Flex the
/// terms are multiplied in that flattened layout: a single row shared by
/// every leading position is the broadcast Burn Flex 0.21 evaluates with its
/// SIMD kernels, whereas the former Boolean `[1, 1, 1, w, w]` masks were
/// expanded to the full `[b, h, c, w, w]` plane and copied byte by byte inside
/// each of two `mask_fill` calls per block. Other backends broadcast the same
/// tables as `[1, 1, 1, w, w]` views, which they read natively, so they do
/// one elementwise pass per table exactly as the masks did.
pub(crate) struct SegmentMasks<B: Backend> {
    /// `1.0` where `s < u` (the term `ld[u]` belongs to segment `(s, t]`), else `0.0`.
    inside: Tensor<B, 4>,
    /// `-inf` where `s > u` (a future source), else `0.0`.
    future_bias: Tensor<B, 4>,
    /// Width `w`.
    width: usize,
}

impl<B: Backend> SegmentMasks<B> {
    /// Builds both tables for width `width` on the host and uploads them to `device`.
    pub(crate) fn new(width: usize, device: &B::Device) -> Self {
        let mut inside = Vec::with_capacity(width * width);
        let mut future_bias = Vec::with_capacity(width * width);
        for row in 0..width {
            for column in 0..width {
                inside.push(if column < row { 1.0_f32 } else { 0.0 });
                future_bias.push(if column > row { f32::NEG_INFINITY } else { 0.0 });
            }
        }
        let upload = |values: Vec<f32>| {
            Tensor::from_data(
                TensorData::new(values, [1, 1, 1, width * width]),
                (device, DType::F32),
            )
        };
        Self {
            inside: upload(inside),
            future_bias: upload(future_bias),
            width,
        }
    }

    /// Returns `[b, h, c, w, w]` transitions `exp(sum_{s<u<=t} ld[u])`, zero for `s > t`.
    ///
    /// A difference of two cumulative sums would lose every local decay after
    /// a very large earlier one; the masked cumulative sum of the per-step
    /// terms is the stable formulation of the reference SSD algorithm. Terms
    /// outside a segment are removed by multiplying with the `inside` table
    /// and future sources by adding the `-inf` bias, which equals the
    /// reference's two `mask_fill`s bit for bit when every log decay is
    /// finite: `ld · 0` is a signed zero, and a signed zero changes neither a
    /// non-zero cumulative sum nor `exp` (`exp(±0) = 1`), while `x - inf` is
    /// `-inf` for finite `x`. The scan's log decays `dt · A` are finite for
    /// finite inputs (padding uses `dt = 0`); a non-finite `dt` already makes
    /// the scan output non-finite through `x · dt`, whichever form is used.
    pub(crate) fn transitions(&self, log_decay: Tensor<B, 4>) -> Tensor<B, 5> {
        let flattened = operations::is_inference_flex::<B>(&log_decay.device());
        self.transitions_with(log_decay, flattened)
    }

    /// [`Self::transitions`] with an explicit operand layout.
    ///
    /// `flattened` multiplies a materialized `[b, h, c, w·w]` term plane by
    /// the flattened rows (the Flex layout); otherwise the `[b, h, c, w, 1]` terms
    /// broadcast against `[1, 1, 1, w, w]` views of the same rows. Both
    /// evaluate the same elementwise operations in the same order, so they
    /// are bit-identical; tests compare them with the former masks.
    fn transitions_with(&self, log_decay: Tensor<B, 4>, flattened: bool) -> Tensor<B, 5> {
        let [batch, heads, chunks, width] = log_decay.dims();
        debug_assert_eq!(width, self.width, "segment masks built for another width");
        let shape = [batch, heads, chunks, width, width];
        let flat = [batch, heads, chunks, width * width];
        let dtype = log_decay.dtype();
        let table = |table: &Tensor<B, 4>| {
            if table.dtype() == dtype {
                table.clone()
            } else {
                table.clone().cast(dtype)
            }
        };
        if !flattened {
            let square = [1, 1, 1, width, width];
            let terms = layout::insert_axis::<_, 4, 5, _>(log_decay, 4)
                * table(&self.inside).reshape(square);
            return (terms.cumsum(3) + table(&self.future_bias).reshape(square)).exp();
        }
        // Reshaping the expanded `[.., w, 1 -> w]` view materializes it; Flex
        // collapses that copy to a 2-D `[b·h·c·w, w]` tiled copy with a
        // stride-zero column, several times faster than `repeat_dim`'s
        // one-element chunks.
        let terms = layout::insert_axis::<_, 4, 5, _>(log_decay, 4)
            .expand(shape)
            .reshape(flat)
            * table(&self.inside);
        (terms.reshape(shape).cumsum(3).reshape(flat) + table(&self.future_bias))
            .exp()
            .reshape(shape)
    }
}

#[cfg(test)]
mod hooks_tests;

#[cfg(test)]
#[path = "mamba2_tests.rs"]
mod tests;
