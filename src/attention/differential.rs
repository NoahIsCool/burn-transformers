//! Differential attention (DIFF Transformer, DiffLlama).
//!
//! Differential attention subtracts a second softmax map to cancel common-mode
//! attention noise. With `H` query heads split into halves, pair `i < H / 2`
//! combines heads `i` and `i + H / 2`:
//!
//! `out_i = (1 - lambda_init) * RMS((A_i - lambda * A_(i + H/2)) [V_a ; V_b])`
//!
//! where `A_h = softmax(Q_h K_kv(h)^T / sqrt(d) + mask)`, `[V_a ; V_b]` is the
//! channel concatenation (`2d` wide) of the values of query heads `i` and
//! `i + H / 2`, `RMS` is a weightless RMS norm over those `2d` channels, and
//! `lambda = exp(lq1 . lk1) - exp(lq2 . lk2) + lambda_init` is reparameterized
//! from four learned `d`-vectors. The pairs flatten to `H / 2 * 2d = H * d`
//! channels for the output projection.
//!
//! # Native KV heads
//!
//! The reference repeats K/V to query heads and builds per-head paired values.
//! With an even number `kv` of KV heads, query head `h` of KV head `j` always
//! pairs `V_j` with its partner `V_(j +- kv / 2)`, so the paired value is a
//! property of the KV head: `W_j = [V_(j mod kv/2) ; V_(j mod kv/2 + kv/2)]`.
//! Evaluation therefore runs one grouped attention call over native KV heads
//! with `2d`-wide values (no repetition), giving `A_h W_kv(h)` for every head at
//! once. A single shared KV head pairs with itself; an odd count above one has
//! no per-KV-head pairing and falls back to repeating K/V to query heads.
//!
//! # Hooks
//!
//! [`DifferentialAttention::attend_with_hooks`] shows what the single query heads compute.
//! Scores and probabilities are those of each map `A_h`, before the two maps of a pair are
//! subtracted. After that a pair has one result with the channels of two values, of which
//! the first `d` come from the values of head `i` and the others from those of
//! `i + H / 2`. The *head context* of a head is its half, normalized and scaled:
//!
//! `c_i = out_i[..d]`, `c_(i + H/2) = out_i[d..]`.
//!
//! So the head outputs `c_h W_h`, with the matrices of [`DifferentialAttention::weights`], add
//! up to the attention output, as in every other attention of this crate. An edit of the
//! probabilities of one head moves the context of both heads of its pair.

use burn::{
    module::{Initializer, Module, Param},
    nn::{LinearConfig, LinearLayout},
    tensor::{Bool, DType, Tensor, backend::Backend, ops::AttentionModuleOptions},
};

use super::{
    AttentionPrecisionMode, AttentionProjection, AttentionWeights, HeadProjections,
    dispatch::{
        Operands, causal_exclusion, default_scale, emit_probabilities, evaluate, grouped_mix,
        repeat_key_value, scaled_scores,
    },
    grouping::{ValuePairing, value_pairing},
    heads::{HeadProducts, emit_head_products, project_each_head},
    mask::union_exclusions,
    widths::{PairedWidthError, ProjectionWidths, paired_projection_widths},
};
use crate::{
    Error, Result,
    intervention::{AttentionPoints, Axis, Hooks, Layer, Point, PointInfo},
    layout,
    normalization::{RmsNormRootMode, scale_free_rms_norm},
    operations,
    projection::Projection,
};

/// Returns the DIFF Transformer depth schedule `0.8 - 0.6 * exp(-0.3 * layer)`.
///
/// `layer_index` is zero-based, matching DiffLlama's `lambda_init_fn`.
#[must_use]
pub fn depth_lambda_init(layer_index: usize) -> f64 {
    0.8 - 0.6 * (-0.3 * layer_index as f64).exp()
}

/// Configuration of one differential-attention layer.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DifferentialAttentionConfig {
    /// Input and output residual-stream width.
    pub hidden_size: usize,
    /// Query heads; must be even because heads are used in pairs.
    pub query_heads: usize,
    /// Native key/value heads; must divide `query_heads`.
    pub key_value_heads: usize,
    /// Query/key/value width per head.
    pub head_dim: usize,
    /// Constant `lambda_init` added to the learned lambda and used as `1 - lambda_init` scale.
    pub lambda_init: f64,
    /// Stabilizer of the weightless RMS norm over each `2 * head_dim` pair.
    ///
    /// DiffLlama uses the model's `rms_norm_eps` (default `1e-5`); set it from
    /// the checkpoint configuration.
    pub norm_epsilon: f64,
    /// Whether all four projections carry additive biases.
    pub bias: bool,
    /// Numerical graph of the two attention maps.
    #[serde(default)]
    pub precision_mode: AttentionPrecisionMode,
}

impl DifferentialAttentionConfig {
    /// Creates a bias-free layer with the depth schedule's `lambda_init` and epsilon `1e-5`.
    ///
    /// The epsilon matches DiffLlama's default `rms_norm_eps`; checkpoints that
    /// configure another value must override [`Self::norm_epsilon`].
    #[must_use]
    pub fn new(
        hidden_size: usize,
        query_heads: usize,
        key_value_heads: usize,
        head_dim: usize,
        layer_index: usize,
    ) -> Self {
        Self {
            hidden_size,
            query_heads,
            key_value_heads,
            head_dim,
            lambda_init: depth_lambda_init(layer_index),
            norm_epsilon: 1e-5,
            bias: false,
            precision_mode: AttentionPrecisionMode::BackendDefault,
        }
    }

    /// Validates widths, head pairing, and numerical constants.
    ///
    /// The integer checks are verified with Verus (`paired_projection_widths`):
    /// success implies representable projections, grouped heads, and an even
    /// query-head count, which the pairing plan of [`Self::init`]'s layer needs.
    pub fn validate(&self) -> Result<()> {
        self.validated_widths().map(|_| ())
    }

    /// Validates the configuration and returns the verified projection widths.
    ///
    /// The checks and their order are those documented on [`Self::validate`];
    /// [`Self::init`] allocates every projection from the returned widths.
    fn validated_widths(&self) -> Result<ProjectionWidths> {
        let widths = paired_projection_widths(
            self.hidden_size,
            self.query_heads,
            self.key_value_heads,
            self.head_dim,
        )
        .map_err(|error| match error {
            PairedWidthError::Widths(_) => Error::configuration(
                "differential_attention",
                "widths must be non-zero, key_value_heads must divide query_heads, and projections must fit usize",
            ),
            PairedWidthError::OddQueryHeads => Error::configuration(
                "differential_attention.query_heads",
                "must be even because heads are used in pairs",
            ),
        })?;
        if !self.lambda_init.is_finite() {
            return Err(Error::configuration(
                "differential_attention.lambda_init",
                "must be finite",
            ));
        }
        if !self.norm_epsilon.is_finite() || self.norm_epsilon <= 0.0 {
            return Err(Error::configuration(
                "differential_attention.norm_epsilon",
                "must be finite and greater than zero",
            ));
        }
        Ok(widths)
    }

    /// Initializes `[out, in]` checkpoint-layout projections and zero lambda vectors.
    ///
    /// Every projection width comes from the verified widths of validation.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Result<DifferentialAttention<B>> {
        let ProjectionWidths {
            query_width,
            key_value_width,
            ..
        } = self.validated_widths()?;
        let linear = |input, output| {
            operations::init_linear(
                &LinearConfig::new(input, output)
                    .with_bias(self.bias)
                    .with_layout(LinearLayout::Col),
                device,
            )
        };
        let lambda = || Initializer::Zeros.init([self.head_dim], device);
        Ok(DifferentialAttention {
            q_proj: linear(self.hidden_size, query_width),
            k_proj: linear(self.hidden_size, key_value_width),
            v_proj: linear(self.hidden_size, key_value_width),
            o_proj: linear(query_width, self.hidden_size),
            lambda_q1: lambda(),
            lambda_k1: lambda(),
            lambda_q2: lambda(),
            lambda_k2: lambda(),
            hidden_size: self.hidden_size,
            query_heads: self.query_heads,
            key_value_heads: self.key_value_heads,
            head_dim: self.head_dim,
            lambda_init: self.lambda_init,
            norm_epsilon: self.norm_epsilon,
            precision_mode: self.precision_mode,
        })
    }
}

/// Trainable differential-attention layer with DiffLlama parameter names.
#[derive(Module, Debug)]
pub struct DifferentialAttention<B: Backend> {
    /// Query projection to `query_heads * head_dim`.
    pub q_proj: Projection<B>,
    /// Native key-head projection.
    pub k_proj: Projection<B>,
    /// Native value-head projection.
    pub v_proj: Projection<B>,
    /// Output projection from `query_heads * head_dim`.
    pub o_proj: Projection<B>,
    /// First lambda query vector, `[head_dim]`.
    pub lambda_q1: Param<Tensor<B, 1>>,
    /// First lambda key vector, `[head_dim]`.
    pub lambda_k1: Param<Tensor<B, 1>>,
    /// Second lambda query vector, `[head_dim]`.
    pub lambda_q2: Param<Tensor<B, 1>>,
    /// Second lambda key vector, `[head_dim]`.
    pub lambda_k2: Param<Tensor<B, 1>>,
    /// Residual-stream width.
    pub hidden_size: usize,
    /// Query heads (even).
    pub query_heads: usize,
    /// Native key/value heads.
    pub key_value_heads: usize,
    /// Per-head channel width.
    pub head_dim: usize,
    /// Constant added to the learned lambda; the output is scaled by `1 - lambda_init`.
    pub lambda_init: f64,
    /// Stabilizer of the weightless pair RMS norm.
    pub norm_epsilon: f64,
    /// Numerical graph of the attention maps.
    pub precision_mode: AttentionPrecisionMode,
}

impl<B: Backend> DifferentialAttention<B> {
    /// Returns the layer's matrices and biases, split by query head.
    ///
    /// Heads `i` and `i + H / 2` form a pair and share the difference of their two
    /// attention maps. `output[h]` reads the channels that come from the values of head
    /// `h`, wherever they lie in the pair. Between the two, the pair's channels pass a
    /// norm without weights and the factor `1 - lambda_init`.
    ///
    /// # Errors
    ///
    /// Returns the errors of
    /// [`GroupedQueryAttention::weights`](super::GroupedQueryAttention::weights).
    pub fn weights(&self) -> Result<AttentionWeights<B>> {
        let mut weights = HeadProjections {
            query: (&self.q_proj).into(),
            key: (&self.k_proj).into(),
            value: (&self.v_proj).into(),
            gate: None,
            output: (&self.o_proj).into(),
            heads: self.query_heads,
            key_value_heads: self.key_value_heads,
        }
        .weights(DType::F32)?;
        weights.output = by_query_head(weights.output);
        Ok(weights)
    }

    /// Lists the points this attention emits at `points`, in emission order.
    ///
    /// They are those of [`Self::project_with_hooks`] and [`Self::attend_with_hooks`], with
    /// the head counts and widths.
    #[must_use]
    pub fn activation_points(&self, points: AttentionPoints) -> Vec<PointInfo> {
        let (heads, native) = (self.query_heads, self.key_value_heads);
        let of_heads = |point: Point<4>, heads| point.info().with_size(Axis::Head, heads);
        let sized = |point, heads, width| of_heads(point, heads).with_size(Axis::Channel, width);
        vec![
            sized(points.query_input(), heads, self.hidden_size),
            sized(points.key_input(), native, self.hidden_size),
            sized(points.value_input(), native, self.hidden_size),
            sized(points.query(), heads, self.head_dim),
            sized(points.key(), native, self.head_dim),
            sized(points.value(), native, self.head_dim),
            of_heads(points.scores(), heads),
            of_heads(points.pattern(), heads),
            sized(points.head_context(), heads, self.head_dim),
            sized(points.head_output(), heads, self.hidden_size),
        ]
    }

    /// Projects self-attention Q/K/V without a position transform.
    pub fn project_self(&self, hidden: Tensor<B, 3>) -> Result<AttentionProjection<B>> {
        self.project(hidden.clone(), hidden)
    }

    /// Projects queries and independent key/value sources to `[batch, head, token, head_dim]`.
    pub fn project(
        &self,
        query_hidden: Tensor<B, 3>,
        key_value_hidden: Tensor<B, 3>,
    ) -> Result<AttentionProjection<B>> {
        let points = Layer::decoder(0).self_attention();
        self.project_with_hooks(query_hidden, key_value_hidden, points, &mut Hooks::new())
    }

    /// [`Self::project`] with the state that each head reads as an activation.
    ///
    /// Emits the input of every query head and of every native key and value head,
    /// `[batch, head, token, hidden]`. The copies are equal until an action edits one, and
    /// what they add to the projections costs nothing until then.
    ///
    /// # Errors
    ///
    /// Returns a shape error for inputs that do not fit, and the errors of the registered
    /// actions.
    pub fn project_with_hooks(
        &self,
        query_hidden: Tensor<B, 3>,
        key_value_hidden: Tensor<B, 3>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<AttentionProjection<B>> {
        let [batch, _, query_width] = query_hidden.dims();
        let [key_batch, _, key_width] = key_value_hidden.dims();
        if query_width != self.hidden_size || key_width != self.hidden_size || key_batch != batch {
            return Err(Error::shape(
                "differential_attention.input",
                format!("query and source [batch, token, {}]", self.hidden_size),
                format!(
                    "query={:?}, source={:?}",
                    query_hidden.dims(),
                    key_value_hidden.dims()
                ),
            ));
        }
        let (heads, native) = (self.query_heads, self.key_value_heads);
        let source = key_value_hidden;
        let mut project = |hidden, projection, heads, point| -> Result<Tensor<B, 4>> {
            let projected = project_each_head(hidden, projection, heads, point, hooks)?;
            Ok(layout::split_heads(projected, heads))
        };
        Ok(AttentionProjection {
            query: project(query_hidden, &self.q_proj, heads, points.query_input())?,
            key: project(source.clone(), &self.k_proj, native, points.key_input())?,
            value: project(source, &self.v_proj, native, points.value_input())?,
            gate: None,
        })
    }

    /// Returns `lambda = exp(lq1 . lk1) - exp(lq2 . lk2) + lambda_init` as `[1]` in `dtype`.
    ///
    /// Follows DiffLlama's operation order exactly: elementwise products in the
    /// parameter dtype, then an F32 sum and exponential, cast to `dtype` before
    /// the two terms combine. (For reduced-precision parameters the products
    /// round once in that dtype, as in the reference.)
    pub fn lambda(&self, dtype: DType) -> Tensor<B, 1> {
        let term = |query: &Param<Tensor<B, 1>>, key: &Param<Tensor<B, 1>>| {
            (query.val() * key.val())
                .cast(DType::F32)
                .sum()
                .exp()
                .cast(dtype)
        };
        term(&self.lambda_q1, &self.lambda_k1) - term(&self.lambda_q2, &self.lambda_k2)
            + self.lambda_init
    }

    /// Evaluates differential attention after the caller applies positional transforms.
    ///
    /// `mask` uses `true == excluded` with shape `[batch, query_head, query, key]`;
    /// causality is bottom-right aligned. Keys and values keep native KV heads
    /// and `head_dim` channels. Differential attention has no output gate, so
    /// a projection carrying one is rejected rather than silently ignored.
    pub fn attend(
        &self,
        projection: AttentionProjection<B>,
        mask: Option<Tensor<B, 4, Bool>>,
        causal: bool,
    ) -> Result<Tensor<B, 3>> {
        let points = Layer::decoder(0).self_attention();
        self.attend_with_hooks(projection, mask, causal, points, &mut Hooks::new())
    }

    /// [`Self::attend`] with the activations of the single heads.
    ///
    /// Emits the projection as it is supplied, then per query head the scores, the
    /// probabilities, the context, and what the head adds to the output (see the module
    /// documentation for the two halves of a pair). Requesting scores or probabilities evaluates
    /// this call with the graph of [`AttentionPrecisionMode::EagerFp32Softmax`], because fused
    /// kernels do not expose them. Probabilities need not stay normalized; excluded links are
    /// zeroed again after every edit.
    ///
    /// # Errors
    ///
    /// Returns shape errors, a configuration error for a projection with a gate, and the
    /// errors of the registered actions.
    pub fn attend_with_hooks(
        &self,
        projection: AttentionProjection<B>,
        mask: Option<Tensor<B, 4, Bool>>,
        causal: bool,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        self.validate_projection(&projection)?;
        let projection = match hooks.has_work() {
            true => projection.with_hooks(points, hooks)?,
            false => projection,
        };
        let context = self.map_values(projection, mask, causal, points, hooks)?;
        let pairs = self.query_heads / 2;
        let lambda = self.lambda(context.dtype()).unsqueeze::<4>();
        let first = context.clone().narrow(1, 0, pairs);
        let second = context.narrow(1, pairs, pairs);
        let difference = first - second * lambda;
        let normalized = scale_free_rms_norm(
            difference,
            self.norm_epsilon,
            RmsNormRootMode::MultiplyByReciprocalSqrt,
        )? * (1.0 - self.lambda_init);
        self.project_pairs(normalized, points, hooks)
    }

    /// Checks a projection against the layer before anything runs.
    ///
    /// # Errors
    ///
    /// Returns a shape error, or a configuration error for a projection with a gate.
    fn validate_projection(&self, projection: &AttentionProjection<B>) -> Result<()> {
        let AttentionProjection {
            query,
            key,
            value,
            gate,
        } = projection;
        if gate.is_some() {
            return Err(Error::configuration(
                "differential_attention.projection.gate",
                "differential attention has no output gate",
            ));
        }
        let [_, query_heads, _, head_dim] = query.dims();
        if query_heads != self.query_heads
            || head_dim != self.head_dim
            || key.dims()[1] != self.key_value_heads
            || value.dims()[1] != self.key_value_heads
            || value.dims()[3] != self.head_dim
        {
            return Err(Error::shape(
                "differential_attention.projection",
                format!(
                    "query [batch, {}, query, {}] and K/V [batch, {}, key, {}]",
                    self.query_heads, self.head_dim, self.key_value_heads, self.head_dim
                ),
                format!(
                    "query={:?}, key={:?}, value={:?}",
                    query.dims(),
                    key.dims(),
                    value.dims()
                ),
            ));
        }
        Ok(())
    }

    /// Multiplies every head's map by the values of its pair, `[batch, head, query, 2 · head_dim]`.
    ///
    /// # Errors
    ///
    /// Returns the errors of the attention kernel and of the registered actions.
    fn map_values(
        &self,
        projection: AttentionProjection<B>,
        mask: Option<Tensor<B, 4, Bool>>,
        causal: bool,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 4>> {
        let AttentionProjection {
            query, key, value, ..
        } = projection;
        let (key, value) = paired_values(key, value, self.query_heads)?;
        let [batch, heads, queries, _] = query.dims();
        let matrix = [batch, heads, queries, key.dims()[2]];
        let (dtype, device) = (query.dtype(), query.device());
        let operands = Operands {
            query,
            key,
            value,
            mask,
            bias: None,
            sinks: None,
        };
        if !hooks.needs_point(points.scores().info()) && !hooks.needs_point(points.pattern().info())
        {
            let matrix_dtype = self.precision_mode.matrix_dtype(dtype);
            hooks.skip_point(points.scores(), matrix, matrix_dtype, &device)?;
            hooks.skip_point(points.pattern(), matrix, matrix_dtype, &device)?;
            let options = AttentionModuleOptions {
                scale: None,
                softcap: None,
                is_causal: causal,
            };
            return evaluate(operands, options, self.precision_mode);
        }
        let causal = causal_exclusion(causal, operands.geometry()?, &device)?;
        let operands = operands.for_matrices(self.precision_mode);
        let exclusion = union_exclusions(operands.mask, causal);
        let scale = default_scale(self.head_dim);
        let scores = scaled_scores(operands.query, operands.key, scale, None);
        let pattern = emit_probabilities(scores, exclusion.as_ref(), None, points, hooks)?;
        Ok(grouped_mix(pattern, operands.value).cast(dtype))
    }

    /// Projects the results `[batch, pair, query, 2 · head_dim]` of all pairs to the residual width.
    ///
    /// # Errors
    ///
    /// Returns the errors of the output projection and of the registered actions.
    fn project_pairs(
        &self,
        pairs: Tensor<B, 4>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        if !hooks.needs_point(points.head_context().info())
            && !hooks.needs_point(points.head_output().info())
        {
            let [batch, _, queries, _] = pairs.dims();
            let (dtype, device) = (pairs.dtype(), pairs.device());
            let shape = |width| [batch, self.query_heads, queries, width];
            hooks.skip_point(points.head_context(), shape(self.head_dim), dtype, &device)?;
            hooks.skip_point(
                points.head_output(),
                shape(self.hidden_size),
                dtype,
                &device,
            )?;
            return operations::linear(layout::join_heads(pairs), &self.o_proj);
        }
        let context = hooks.apply(points.head_context(), fold_halves(pairs, 3, 1))?;
        let pairs = fold_halves(context.clone(), 1, 3);
        let output = operations::linear(layout::join_heads(pairs), &self.o_proj)?;
        let dtype = context.dtype();
        let products = || {
            let stored = HeadProducts::of_output(&self.o_proj, self.query_heads, dtype)?;
            Ok(stored.reordered(by_query_head))
        };
        emit_head_products(products, context, output, points.head_output(), hooks)
    }
}

/// Orders output matrices `[head, width, channel]`, or their factors, by query head.
///
/// The projection stores them pair by pair: head `i` of the first half, then head `i + H / 2`.
fn by_query_head<B: Backend>(stored: Tensor<B, 3>) -> Tensor<B, 3> {
    let [heads, width, channels] = stored.dims();
    let pairs = layout::reshape(stored, [heads / 2, 2, width, channels]);
    layout::reshape(pairs.swap_dims(0, 1), [heads, width, channels])
}

/// Halves the dimension `from` and puts the second half behind the first along `to`.
///
/// `fold_halves(t, 3, 1)` turns the results `[batch, pair, query, 2d]` of all pairs into the
/// contexts `[batch, head, query, d]` of the heads, and `fold_halves(t, 1, 3)` turns them back.
fn fold_halves<B: Backend>(tensor: Tensor<B, 4>, from: usize, to: usize) -> Tensor<B, 4> {
    let half = tensor.dims()[from] / 2;
    let halves = [0, half].map(|start| tensor.clone().narrow(from, start, half));
    Tensor::cat(halves.into(), to)
}

/// Builds `2d`-wide paired values over native KV heads (see the module docs).
///
/// Returns the keys and paired values to attend with: native heads when the
/// pairing is a property of each KV head, otherwise K/V repeated to query heads.
/// Every query head then reads its reference pair `[V_kv(i) ; V_kv(i + H/2)]`.
/// Verus proves this for native pairing; after repetition it follows from the
/// verified repeat layout (repeated head `m` reads source head `m / g`, see
/// [`value_pairing`] and `grouping::head_groups`), and the tensor slicing is
/// covered by tests.
fn paired_values<B: Backend>(
    key: Tensor<B, 4>,
    value: Tensor<B, 4>,
    query_heads: usize,
) -> Result<(Tensor<B, 4>, Tensor<B, 4>)> {
    let key_value_heads = value.dims()[1];
    let (key, value, half) = match value_pairing(query_heads, key_value_heads) {
        ValuePairing::Shared => return Ok((key, Tensor::cat(vec![value.clone(), value], 3))),
        ValuePairing::Native { half } => (key, value, half),
        // An odd head count above one pairs different partners within one
        // KV group, so pairing must happen per query head.
        ValuePairing::Repeated { half } => (
            repeat_key_value(key, query_heads)?,
            repeat_key_value(value, query_heads)?,
            half,
        ),
    };
    let low = Tensor::cat(
        vec![
            value.clone().narrow(1, 0, half),
            value.narrow(1, half, half),
        ],
        3,
    );
    // Heads j and j + half share the same pair [V_j ; V_(j + half)].
    Ok((key, Tensor::cat(vec![low.clone(), low], 1)))
}

#[cfg(test)]
#[path = "differential_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "differential/hooks_tests.rs"]
mod hooks_tests;
