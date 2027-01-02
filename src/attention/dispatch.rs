//! Attention evaluation over native key/value heads.
//!
//! # Mathematics
//!
//! For query head `h`, attention computes
//! `context_h = softmax(scale * Q_h K_kv(h)^T + bias_h, masked) V_kv(h)`,
//! where grouped-query attention maps query head `h` to key/value head
//! `kv(h) = floor(h / g)` with `g = query_heads / key_value_heads`. Query heads
//! of one group are contiguous: `h = kv * g + j` for `j in 0..g`.
//!
//! # Folding groups instead of repeating K/V
//!
//! Every query head in a group reads the same `K_kv` and `V_kv`, so the group's
//! queries can be stacked as extra *rows* of one attention call:
//! `[batch, query_head, query, d] -> [batch, kv_head, g * query, d]`, where
//! folded row `j * query + t` is token `t` of group member `j`. The reshape is
//! a view of a contiguous tensor, masks and biases fold the same way, and the
//! context unfolds back with the inverse reshape. Softmax is row-wise, so the
//! result is mathematically identical to repeating each KV head `g` times, but
//! it never allocates `g` copies of the key/value history. This matters most
//! for cached decoding, where repetition costs `O(g * key * d)` per layer and
//! token while the folded call reads the cache once.
//!
//! Folding needs an explicit row mask whenever causality applies, because a
//! folded row index is not a token position. Square causal planes on the
//! backend-native graph without sinks (every prefill) therefore keep the
//! backend's `is_causal` flag (fused kernels then skip fully masked tiles) and
//! repeat K/V; every other call folds, including decode and cached suffixes.
//!
//! # Causal alignment
//!
//! Causality is bottom-right aligned: query row `i` of `Q` rows sits at key
//! position `i + K - Q`. Burn's fallback and Flex kernels agree, but CubeCL's
//! flash kernels (selected by autotuning) align top-left. The native path
//! therefore passes `is_causal` only for square planes, where both alignments
//! coincide, and materializes the bottom-right mask otherwise. One query row
//! (`Q == 1`) sees every key under bottom-right alignment, so causality is a
//! no-op there and costs nothing.
//!
//! # Precision and exclusions
//!
//! [`AttentionPrecisionMode::BackendDefault`] evaluates F16 and BF16 operands in F32
//! and rounds the output once, as PyTorch's `scaled_dot_product_attention` does:
//! `out = round(softmax_f32(scale * Q K^T + bias) V)`. That is no luxury. The products
//! `q . k` of Pythia-160m reach 680,000 before scaling and 85,000 after, and F16 ends at
//! 65,504; an infinite score turns the row into NaN, or drops the link without a trace.
//! In BF16 such scores survive, but its spacing at 85,000 is 512. Burn's operation
//! widens the operands on Flex. Its composed form keeps scores and softmax in the
//! operand dtype ([upstream report 29]). Every autodiff backend runs that form, and so
//! does CubeCL unless Burn's `autotune` feature selects a fused kernel. Outside Flex,
//! [`Operands::widened`] therefore casts the operands first. A call that must show
//! scores and probabilities to hooks forms both in F32 as well.
//!
//! [upstream report 29]: https://github.com/NoahIsCool/burn-transformers/blob/main/docs/upstream/29-attention-half-precision.md
//!
//! [`AttentionPrecisionMode::EagerFp32Softmax`] materializes input-dtype
//! scores, fills exclusions with `-inf`, adds the bias, runs softmax in F32,
//! and casts probabilities back before the value product. Fully excluded rows
//! are defined as zero probability (and zero context). Additive bias must be
//! finite or `-inf`; `+inf`/NaN bias is unsupported. Backend-native kernels
//! define fully excluded rows themselves (Burn's fallback and Flex return zero).
//!
//! In F16 and BF16 the eager graph rounds where Transformers' eager attention
//! (`eager_attention_forward`) does, five times per output:
//!
//! - `p = round(Q K^T)`, the matrix product summed in F32 and rounded once,
//!   as `torch.matmul` sums half-precision operands;
//! - `s = round(p * scale)`, the product times the unrounded scale in F32, as
//!   PyTorch multiplies a tensor by a Python float;
//! - `t = round(s + bias)`, the bias (Transformers' additive mask) added in
//!   the dtype, with exclusions at `-inf`;
//! - `P = round(softmax_f32(t))`, as `softmax(..., dtype=torch.float32).to(dtype)`;
//! - `out = round(P V)`, summed in F32 and rounded once.
//!
//! Burn's BF16 products on Flex and its F16 products on Metal are F32 sums
//! rounded once. Burn Flex 0.21's F16 products are not: they keep F16 partial
//! sums in every layout on an AArch64 CPU with FP16 arithmetic (Apple
//! silicon), and in some layouts on every other CPU, for example for a single
//! row of probabilities times the values. On inference Flex the two F16
//! products are therefore widened to F32 and rounded once
//! ([`f32_accumulated_matmul`]). `dispatch_tests.rs` compares the
//! probabilities and outputs with an emulation of these five points bit for
//! bit.
//!
//! # Attention sinks
//!
//! A learned per-head sink logit `s_h` adds one extra softmax column that is
//! dropped after normalization (gpt-oss, StreamingLLM):
//! `p_j = exp(z_j) / (exp(s_h) + sum_k exp(z_k))`. Rows therefore sum to
//! `1 - p_sink`, and a row whose keys are all excluded attends only to the sink
//! and yields zero context. The eager path appends the column explicitly. The
//! native path stays a single backend attention call by appending one zero-value
//! *sink key* per KV head and `g` selector channels: folded row `j * Q + t`
//! carries a one-hot `e_j`, real keys carry zeros, and the sink key carries
//! `s_(kv*g+j) / scale` in channel `j`, so its score is `s_h` up to rounding.
//! The stored channel is `round(s_h / scale)` in the operand dtype, so the
//! effective sink logit equals `s_h` exactly when `scale` is a power of two
//! (head width 64 or 256, as in gpt-oss) and otherwise differs by one rounding
//! of `s_h / scale` (relative `2^-24` in F32, `2^-11` in F16, `2^-8` in BF16;
//! at head width 128 about `3e-3` in F16 for `|s_h| = 6`), comparable to the
//! eager graph's own score rounding. This copies K/V once per call
//! (`O(key * (d + g))`) instead of materializing the score plane; it requires
//! an explicit scale and rejects softcapping, which would otherwise also cap
//! the sink logit.
//!
//! # Reduced precision
//!
//! Folding changes only matmul shapes, never operand rounding. Every
//! half-precision product of the eager graph is an F32 sum rounded once, so
//! the folded and repeated graphs can differ only where F32 sums in another
//! order round differently; on the reduced-precision fixtures they are equal
//! on Flex, and both stay within the same distance of an F64 reference (see
//! the reduced-precision tests for calibrated tolerances).

use burn::tensor::{
    BasicOps, Bool, DType, Int, Tensor, activation::softmax, backend::Backend, module::attention,
    ops::AttentionModuleOptions,
};

pub(crate) use super::geometry::HeadGeometry;
use super::{
    AttentionPrecisionMode,
    geometry::{NativeRoute, OperandFault, causal_mask_needed, native_route, operand_geometry},
    grouping,
    mask::{bottom_right_causal_mask, union_exclusions},
};
use crate::{
    Error, Result,
    intervention::{AttentionPoints, Hooks},
    layout,
    operations::is_inference_flex,
};

#[cfg(test)]
#[path = "fused_audit.rs"]
pub(crate) mod fused_audit;

/// Tensors consumed by one attention evaluation over native KV heads.
pub(crate) struct Operands<B: Backend> {
    /// Queries `[batch, query_head, query, head_dim]`.
    pub(crate) query: Tensor<B, 4>,
    /// Native keys `[batch, kv_head, key, head_dim]`.
    pub(crate) key: Tensor<B, 4>,
    /// Native values `[batch, kv_head, key, value_dim]`.
    pub(crate) value: Tensor<B, 4>,
    /// Optional exclusions `[batch, query_head, query, key]`, `true == excluded`.
    pub(crate) mask: Option<Tensor<B, 4, Bool>>,
    /// Optional additive logits `[1 or batch, query_head, query, key]`.
    pub(crate) bias: Option<Tensor<B, 4>>,
    /// Optional learned sink logits `[query_head]` in the query dtype.
    pub(crate) sinks: Option<Tensor<B, 1>>,
}

/// Returns an F16 or BF16 tensor in F32, and any other tensor unchanged.
pub(crate) fn widened<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Tensor<B, D> {
    match tensor.dtype() {
        DType::F16 | DType::BF16 => tensor.cast(DType::F32),
        _ => tensor,
    }
}

impl<B: Backend> Operands<B> {
    /// Returns the operands from which `mode` forms score and probability matrices.
    ///
    /// They have the dtype [`AttentionPrecisionMode::matrix_dtype`].
    pub(crate) fn for_matrices(self, mode: AttentionPrecisionMode) -> Self {
        match mode {
            AttentionPrecisionMode::BackendDefault => self.widened(),
            AttentionPrecisionMode::EagerFp32Softmax => self,
        }
    }

    /// Casts F16 and BF16 operands to F32; the caller rounds the result once.
    ///
    /// The copies cost four bytes per element of the queries, keys, values, and biases
    /// while the call runs.
    fn widened(self) -> Self {
        Self {
            query: widened(self.query),
            key: widened(self.key),
            value: widened(self.value),
            mask: self.mask,
            bias: self.bias.map(widened),
            sinks: self.sinks.map(widened),
        }
    }

    /// Checks every operand against one grouped geometry before backend dispatch.
    ///
    /// The shape checks are the verified [`operand_geometry`]: it accepts
    /// exactly consistent grouped shapes and reports the first failed check.
    pub(crate) fn geometry(&self) -> Result<HeadGeometry> {
        let fault = match operand_geometry(
            self.query.dims(),
            self.key.dims(),
            self.value.dims(),
            self.mask.as_ref().map(Tensor::dims),
            self.bias.as_ref().map(Tensor::dims),
            self.sinks.as_ref().map(|sinks| sinks.dims()[0]),
        ) {
            Ok(geometry) => return Ok(geometry),
            Err(fault) => fault,
        };
        let [batch, query_heads, query_sequence, head_dim] = self.query.dims();
        let [_, key_value_heads, key_sequence, _] = self.key.dims();
        Err(match fault {
            OperandFault::EmptyAxis => Error::shape(
                "attention.operands",
                "non-empty query, key, and value axes",
                format!(
                    "query={:?}, key={:?}, value={:?}",
                    self.query.dims(),
                    self.key.dims(),
                    self.value.dims()
                ),
            ),
            OperandFault::UngroupedHeads => Error::configuration(
                "attention.head_grouping",
                format!(
                    "query_heads ({query_heads}) must be non-zero and divisible by key_value_heads ({key_value_heads})"
                ),
            ),
            OperandFault::KeyValueShape => Error::shape(
                "attention.operands",
                format!(
                    "key [{batch}, kv_heads, key, {head_dim}] and value [{batch}, kv_heads, key, value_dim]"
                ),
                format!("key={:?}, value={:?}", self.key.dims(), self.value.dims()),
            ),
            OperandFault::MaskShape => Error::shape(
                "attention.mask",
                format!("{:?}", [batch, query_heads, query_sequence, key_sequence]),
                format!(
                    "{:?}",
                    self.mask.as_ref().map(Tensor::dims).unwrap_or_default()
                ),
            ),
            OperandFault::BiasShape => Error::shape(
                "attention.bias",
                format!(
                    "[batch in {{1, {batch}}}, {query_heads}, {query_sequence}, {key_sequence}]"
                ),
                format!(
                    "{:?}",
                    self.bias.as_ref().map(Tensor::dims).unwrap_or_default()
                ),
            ),
            OperandFault::SinkShape => Error::shape(
                "attention.sinks",
                format!("[{query_heads}]"),
                format!(
                    "{:?}",
                    self.sinks.as_ref().map(Tensor::dims).unwrap_or_default()
                ),
            ),
        })
    }
}

/// Evaluates attention for query heads grouped over native key/value heads.
///
/// `query` is `[batch, query_head, query, d]`; `key` and `value` keep their
/// native `[batch, kv_head, key, d]` heads, where `kv_head` divides
/// `query_head`. `mask` (`true == excluded`) is `[batch, query_head, query, key]`
/// and `bias` is `[1 or batch, query_head, query, key]`. The result is the
/// per-head context `[batch, query_head, query, value_dim]`.
///
/// Groups are folded into query rows rather than repeating K/V (see the
/// module documentation), and causal attention is bottom-right aligned on
/// every backend. Operands must share one dense floating dtype and device; no
/// implicit dtype conversion is performed.
pub fn grouped_query_attention<B: Backend>(
    query: Tensor<B, 4>,
    key: Tensor<B, 4>,
    value: Tensor<B, 4>,
    mask: Option<Tensor<B, 4, Bool>>,
    bias: Option<Tensor<B, 4>>,
    options: AttentionModuleOptions,
    precision_mode: AttentionPrecisionMode,
) -> Result<Tensor<B, 4>> {
    evaluate(
        Operands {
            query,
            key,
            value,
            mask,
            bias,
            sinks: None,
        },
        options,
        precision_mode,
    )
}

/// Dispatches attention whose K/V already have one head per query head.
///
/// Kept for callers that repeat K/V themselves; prefer
/// [`grouped_query_attention`], which accepts native KV heads directly.
pub(crate) fn dispatch_attention<B: Backend>(
    query: Tensor<B, 4>,
    key: Tensor<B, 4>,
    value: Tensor<B, 4>,
    mask: Option<Tensor<B, 4, Bool>>,
    bias: Option<Tensor<B, 4>>,
    options: AttentionModuleOptions,
    precision_mode: AttentionPrecisionMode,
) -> Result<Tensor<B, 4>> {
    grouped_query_attention(query, key, value, mask, bias, options, precision_mode)
}

/// Validates operands and evaluates them with the selected operation graph.
pub(crate) fn evaluate<B: Backend>(
    operands: Operands<B>,
    options: AttentionModuleOptions,
    precision_mode: AttentionPrecisionMode,
) -> Result<Tensor<B, 4>> {
    let geometry = operands.geometry()?;
    match precision_mode {
        AttentionPrecisionMode::BackendDefault => {
            #[cfg(test)]
            fused_audit::record();
            let dtype = operands.query.dtype();
            // Flex's own operation widens its operands and rounds once.
            let operands = if is_inference_flex::<B>(&operands.query.device()) {
                operands
            } else {
                operands.widened()
            };
            Ok(native(operands, options, geometry)?.cast(dtype))
        }
        AttentionPrecisionMode::EagerFp32Softmax => eager(operands, options, geometry),
    }
}

/// Repeats native KV heads into contiguous query-head groups.
///
/// This materializes `[batch, query_heads, sequence, head_dim]`. Attention in
/// this crate folds groups instead; repetition remains for callers that need
/// an explicit per-query-head K/V tensor and for square native causal calls.
pub fn repeat_key_value<B: Backend>(
    tensor: Tensor<B, 4>,
    query_heads: usize,
) -> Result<Tensor<B, 4>> {
    let [_, key_value_heads, _, _] = tensor.dims();
    let Some(groups) = grouping::head_groups(query_heads, key_value_heads) else {
        return Err(Error::configuration(
            "attention.head_grouping",
            format!(
                "query_heads ({query_heads}) must be non-zero and divisible by key_value_heads ({key_value_heads})"
            ),
        ));
    };
    // Verified: query head `h` gets the KV head `h / groups`.
    Ok(layout::repeat_heads(tensor, groups))
}

// ---------------------------------------------------------------------------
// Eager reference graph
// ---------------------------------------------------------------------------

/// Evaluates the explicitly ordered eager graph over native KV heads.
fn eager<B: Backend>(
    operands: Operands<B>,
    options: AttentionModuleOptions,
    geometry: HeadGeometry,
) -> Result<Tensor<B, 4>> {
    let Operands {
        query,
        key,
        value,
        mask,
        bias,
        sinks,
    } = operands;
    let device = query.device();
    let scale = options
        .scale
        .unwrap_or_else(|| default_scale(geometry.head_dim));
    let scores = scaled_scores(query, key, scale, options.softcap);
    let exclusion = union_exclusions(
        mask,
        causal_exclusion(options.is_causal, geometry, &device)?,
    );
    let probabilities = eager_probabilities(scores, exclusion.as_ref(), bias, sinks);
    Ok(grouped_mix(probabilities, value))
}

/// Returns Burn's default score scale `1 / sqrt(head_dim)`.
pub(crate) fn default_scale(head_dim: usize) -> f64 {
    (head_dim as f64).sqrt().recip()
}

/// Computes `scale * Q K^T`, optionally soft-capped, as `[batch, query_head, query, key]`.
///
/// Keys keep native heads: grouped queries are folded into rows for the
/// matmul and the result is reshaped (a free view) back to per-head scores.
/// Softcapping applies `cap * tanh(scores / cap)` before any exclusion, so
/// `-inf` masking is never mapped to a finite value.
///
/// In F16 and BF16 the product `Q K^T` is summed in F32 and rounded to the
/// operand dtype ([`f32_accumulated_matmul`]), as in Transformers' eager
/// `torch.matmul(query, key.T) * scaling`, and is then multiplied by the
/// unrounded scale in F32 and rounded once
/// ([`crate::feed_forward::evaluate_in_f32`]). This is the convention of
/// PyTorch's CPU kernel, which multiplies a half-precision tensor by a Python
/// float in F32 opmath: with torch 2.10.0, `x * (1 / sqrt(128))` equals
/// `(x.float() * s).to(dtype)` on all 65,280 finite BF16 and all 63,488
/// finite F16 values. On MPS it holds for every F16 value, but 1,120 BF16
/// values differ: in each the F32 product is subnormal and MPS flushes it to
/// zero (1,118 would round to a BF16 subnormal, 2 to the smallest normal)
/// (`acceptance/measurements/half-precision-review-20261018/probes/probe_torch_half.log`).
/// Burn's `tensor * scalar` would round the scalar to the tensor dtype
/// first, which for `1 / sqrt(128)` moves 1,508 of the finite BF16 and 8,722
/// of the finite F16 products by one unit in the last place (140 of 5,938
/// BF16 and 7,384 of 47,506 F16 inputs of the earlier Flex probe,
/// `half-precision-envelope-20261018/probes/probe_half.log`). F32 and F64
/// multiply in their own dtype, unchanged.
pub(crate) fn scaled_scores<B: Backend>(
    query: Tensor<B, 4>,
    key: Tensor<B, 4>,
    scale: f64,
    softcap: Option<f64>,
) -> Tensor<B, 4> {
    let [batch, query_heads, query_sequence, _] = query.dims();
    let [_, key_value_heads, key_sequence, _] = key.dims();
    let product = f32_accumulated_matmul(fold_groups(query, key_value_heads), key.swap_dims(2, 3));
    let scores = crate::feed_forward::evaluate_in_f32(product, |product| product * scale)
        .reshape([batch, query_heads, query_sequence, key_sequence]);
    match softcap {
        Some(softcap) => (scores / softcap).tanh() * softcap,
        None => scores,
    }
}

/// Returns the bottom-right causal exclusion for a call, or `None` when it is a no-op.
///
/// One query row aligned with the final key sees every key, so `Q == 1`
/// needs no mask at all.
pub(crate) fn causal_exclusion<B: Backend>(
    causal: bool,
    geometry: HeadGeometry,
    device: &B::Device,
) -> Result<Option<Tensor<B, 4, Bool>>> {
    // Verified: a skipped mask (one query row) excludes no link.
    if !causal_mask_needed(causal, geometry.query_sequence) {
        return Ok(None);
    }
    bottom_right_causal_mask(
        geometry.batch,
        geometry.query_heads,
        geometry.query_sequence,
        geometry.key_sequence,
        device,
    )
    .map(Some)
}

/// Applies exclusions, additive bias, optional sinks, and the FP32 softmax.
///
/// Order matches eager reference graphs: excluded scores become `-inf`, bias
/// is added, an optional sink column joins the row, the row is normalized in
/// F32, the sink column is dropped, and probabilities return to the score
/// dtype. `bias` may broadcast over the score plane.
pub(crate) fn eager_probabilities<B: Backend>(
    scores: Tensor<B, 4>,
    exclusion: Option<&Tensor<B, 4, Bool>>,
    bias: Option<Tensor<B, 4>>,
    sinks: Option<Tensor<B, 1>>,
) -> Tensor<B, 4> {
    let scores = match exclusion {
        Some(exclusion) => scores.mask_fill(exclusion.clone(), f32::NEG_INFINITY),
        None => scores,
    };
    let scores = match bias {
        Some(bias) => scores + bias,
        None => scores,
    };
    let Some(sinks) = sinks else {
        return fp32_softmax(scores);
    };
    let [batch, heads, queries, keys] = scores.dims();
    let sink_column = sinks
        .reshape([1, heads, 1, 1])
        .expand([batch, heads, queries, 1]);
    fp32_softmax(Tensor::cat(vec![scores, sink_column], 3)).narrow(3, 0, keys)
}

/// Normalizes the last axis in F32 and defines all-`-inf` rows as zero.
///
/// Callers must already have filled excluded links with `-inf`: `exp(-inf)`
/// then gives those links an exact zero, so no separate exclusion pass is
/// needed. A row with no finite score is unsupported by softmax (it would be
/// NaN); it is zeroed before and after normalization instead. The result is
/// cast back to the input dtype.
pub(crate) fn fp32_softmax<B: Backend>(scores: Tensor<B, 4>) -> Tensor<B, 4> {
    let dtype = scores.dtype();
    let shape = scores.dims();
    let unsupported_row = scores
        .clone()
        .equal_elem(f32::NEG_INFINITY)
        .all_dim(3)
        .expand(shape);
    softmax(
        scores
            .mask_fill(unsupported_row.clone(), 0.0)
            .cast(DType::F32),
        3,
    )
    .mask_fill(unsupported_row, 0.0)
    .cast(dtype)
}

/// Restores exact zeros on excluded links after a pattern edit or transform.
pub(crate) fn zero_excluded<B: Backend>(
    pattern: Tensor<B, 4>,
    exclusion: Option<&Tensor<B, 4, Bool>>,
) -> Tensor<B, 4> {
    match exclusion {
        Some(exclusion) => pattern.mask_fill(exclusion.clone(), 0.0),
        None => pattern,
    }
}

/// Emits scores, turns them into probabilities, and emits those.
///
/// `scores` are scaled `[batch, head, query, key]` in the layer's dtype, before `bias`.
/// Links that `exclusion` marks (`true == excluded`) become `-inf` in the input dtype,
/// which the shared F32 softmax maps to exact zeros; rows without any visible key become
/// zero rows. The links are zeroed again after every edit of the pattern.
///
/// # Errors
///
/// Returns the errors of the registered actions.
pub(crate) fn emit_probabilities<B: Backend>(
    scores: Tensor<B, 4>,
    exclusion: Option<&Tensor<B, 4, Bool>>,
    bias: Option<Tensor<B, 4>>,
    points: AttentionPoints,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, 4>> {
    let scores = hooks.apply(points.scores(), scores)?;
    let pattern = eager_probabilities(scores, exclusion, bias, None);
    hooks.apply_constrained(points.pattern(), pattern, |pattern| {
        Ok(zero_excluded(pattern, exclusion))
    })
}

/// Multiplies per-head probabilities by native-head values: `[b, qh, q, k] x [b, kvh, k, dv]`.
///
/// In F16 and BF16 the products are summed in F32 and rounded once
/// ([`f32_accumulated_matmul`]), as Transformers' eager
/// `torch.matmul(attn_weights, value)` sums them.
pub(crate) fn grouped_mix<B: Backend>(
    probabilities: Tensor<B, 4>,
    value: Tensor<B, 4>,
) -> Tensor<B, 4> {
    let query_heads = probabilities.dims()[1];
    let key_value_heads = value.dims()[1];
    unfold_groups(
        f32_accumulated_matmul(fold_groups(probabilities, key_value_heads), value),
        query_heads,
    )
}

/// Multiplies `lhs` by `rhs` with an F32 sum rounded once to a half-precision dtype, as `torch.matmul` sums F16 and BF16.
///
/// PyTorch's CPU and MPS products accumulate F16 and BF16 operands in F32
/// and round each element once. Burn's BF16 products on Flex (which widens
/// them to F32 operands) and its F16 products on Metal do too
/// (`operations_tests.rs`: `flex_f16_matmul_keeps_f16_partial_sums` and
/// `metal_f16_matmul_is_an_f32_sum_rounded_once`), and are returned
/// unchanged. Burn Flex 0.21's F16 products depend on the CPU and the layout.
/// On AArch64 with FP16 arithmetic they add in F16. Elsewhere, x86-64
/// included, they add in F32 but still round partial sums to F16 in some
/// layouts: for example after every term for a single row times a row-major
/// matrix (`P V` for one query), and once per cache block of terms for
/// several rows and columns. So on inference Flex, whatever the CPU, an F16
/// product is formed from F32 copies of both operands and rounded once; an
/// exact sum then rounds exactly as PyTorch's does, and other sums differ from
/// it only by F32 summation order. The copies cost four bytes per operand
/// element for the duration of the call. Other backends, including autodiff
/// ones (half precision is not a training contract), use their own products.
pub(crate) fn f32_accumulated_matmul<B: Backend>(
    lhs: Tensor<B, 4>,
    rhs: Tensor<B, 4>,
) -> Tensor<B, 4> {
    if lhs.dtype() == DType::F16 && crate::operations::is_inference_flex::<B>(&lhs.device()) {
        return lhs
            .cast(DType::F32)
            .matmul(rhs.cast(DType::F32))
            .cast(DType::F16);
    }
    lhs.matmul(rhs)
}

// ---------------------------------------------------------------------------
// Backend-native dispatch
// ---------------------------------------------------------------------------

/// Evaluates attention with the backend's own kernels over native KV heads.
fn native<B: Backend>(
    operands: Operands<B>,
    options: AttentionModuleOptions,
    geometry: HeadGeometry,
) -> Result<Tensor<B, 4>> {
    // Verified routing: the backend's causal flag only on square planes,
    // where top-left and bottom-right alignment exclude the same links.
    let route = native_route(
        options.is_causal,
        operands.sinks.is_some(),
        geometry.query_sequence,
        geometry.key_sequence,
    );
    let explicit_options = AttentionModuleOptions {
        is_causal: false,
        ..options
    };
    if let NativeRoute::Sinks { causal } = route {
        return native_with_sinks(operands, explicit_options, causal, geometry);
    }
    let Operands {
        query,
        key,
        value,
        mask,
        bias,
        ..
    } = operands;
    let causal = match route {
        NativeRoute::Folded { causal } | NativeRoute::Sinks { causal } => causal,
        NativeRoute::SquareCausal => {
            // Square planes are the one case where every backend's `is_causal`
            // alignment agrees; fused kernels then skip masked tiles entirely.
            let key = repeat_key_value(key, geometry.query_heads)?;
            let value = repeat_key_value(value, geometry.query_heads)?;
            return Ok(attention(query, key, value, mask, bias, options));
        }
    };
    let exclusion = union_exclusions(mask, causal_exclusion(causal, geometry, &query.device())?);
    let kv_heads = geometry.key_value_heads;
    let context = attention(
        fold_groups(query, kv_heads),
        key,
        value,
        exclusion.map(|mask| fold_groups(mask, kv_heads)),
        bias.map(|bias| fold_groups(bias, kv_heads)),
        explicit_options,
    );
    Ok(unfold_groups(context, geometry.query_heads))
}

/// Evaluates native attention with one appended zero-value sink key per KV head.
///
/// See the module documentation for the selector-channel construction that
/// gives every folded query row the sink score `s_h` (exactly for
/// power-of-two scales, otherwise up to one rounding of `s_h / scale`).
fn native_with_sinks<B: Backend>(
    operands: Operands<B>,
    options: AttentionModuleOptions,
    causal: bool,
    geometry: HeadGeometry,
) -> Result<Tensor<B, 4>> {
    if options.softcap.is_some() {
        return Err(Error::BackendCapability(
            "attention sinks cannot be combined with logit softcapping: a fused kernel would also cap the sink logit".into(),
        ));
    }
    let Operands {
        query,
        key,
        value,
        mask,
        bias,
        sinks,
    } = operands;
    let sinks =
        sinks.ok_or_else(|| Error::configuration("attention.sinks", "missing sink logits"))?;
    let HeadGeometry {
        batch,
        query_heads,
        key_value_heads,
        query_sequence,
        key_sequence,
        head_dim,
    } = geometry;
    let groups = geometry.groups();
    // Verified: `groups * query_sequence`, with folded row `j * Q + t` holding member `j`.
    let folded_rows = grouping::folded_rows(query_heads, key_value_heads, query_sequence);
    let device = query.device();
    let dtype = query.dtype();
    let scale = options.scale.unwrap_or_else(|| default_scale(head_dim));
    let exclusion = union_exclusions(mask, causal_exclusion(causal, geometry, &device)?);

    // Queries: [b, kvh, g*q, d] plus a one-hot group selector [.., .., g*q, g].
    let selector = group_selector::<B>(groups, query_sequence, folded_rows, dtype, &device)
        .expand([batch, key_value_heads, folded_rows, groups]);
    let query = Tensor::cat(vec![fold_groups(query, key_value_heads), selector], 3);

    // Keys: real keys gain g zero channels; each KV head gains one sink key
    // whose channel j holds s_(kv*g + j) / scale.
    let sink_channels = (sinks / scale).reshape([1, key_value_heads, 1, groups]);
    let sink_key = Tensor::cat(
        vec![
            Tensor::zeros([1, key_value_heads, 1, head_dim], (&device, dtype)),
            sink_channels,
        ],
        3,
    )
    .expand([batch, key_value_heads, 1, head_dim + groups]);
    let key = Tensor::cat(
        vec![
            Tensor::cat(
                vec![
                    key,
                    Tensor::zeros(
                        [batch, key_value_heads, key_sequence, groups],
                        (&device, dtype),
                    ),
                ],
                3,
            ),
            sink_key,
        ],
        2,
    );
    let value_dim = value.dims()[3];
    let value = Tensor::cat(
        vec![
            value,
            Tensor::zeros([batch, key_value_heads, 1, value_dim], (&device, dtype)),
        ],
        2,
    );
    // The sink column is never excluded and carries no bias.
    let mask = exclusion.map(|mask| {
        Tensor::cat(
            vec![
                fold_groups(mask, key_value_heads),
                Tensor::<B, 4, Bool>::zeros([batch, key_value_heads, folded_rows, 1], &device),
            ],
            3,
        )
    });
    let bias = bias.map(|bias| {
        let bias_batch = bias.dims()[0];
        Tensor::cat(
            vec![
                fold_groups(bias, key_value_heads),
                Tensor::zeros(
                    [bias_batch, key_value_heads, folded_rows, 1],
                    (&device, dtype),
                ),
            ],
            3,
        )
    });
    let context = attention(
        query,
        key,
        value,
        mask,
        bias,
        AttentionModuleOptions {
            scale: Some(scale),
            softcap: None,
            is_causal: false,
        },
    );
    Ok(unfold_groups(context, query_heads))
}

/// One-hot `[1, 1, g * q, g]` selector: folded row `j * q + t` selects channel `j`.
///
/// `folded_rows` is `g * q` from [`grouping::folded_rows`], which proves that
/// the member `floor(r / q)` of every folded row `r` is a channel below `g`.
fn group_selector<B: Backend>(
    groups: usize,
    query_sequence: usize,
    folded_rows: usize,
    dtype: DType,
    device: &B::Device,
) -> Tensor<B, 4> {
    let member = Tensor::<B, 1, Int>::arange(0..folded_rows as i64, device)
        .div_scalar(query_sequence as i64)
        .reshape([folded_rows, 1]);
    let channel = Tensor::<B, 1, Int>::arange(0..groups as i64, device).reshape([1, groups]);
    Tensor::<B, 2>::zeros([folded_rows, groups], (device, dtype))
        .mask_fill(member.equal(channel), 1.0)
        .reshape([1, 1, folded_rows, groups])
}

// ---------------------------------------------------------------------------
// Group folding
// ---------------------------------------------------------------------------

/// Folds `[b, kvh * g, rows, x]` into `[b, kvh, g * rows, x]` (row `j * rows + t`).
///
/// Query heads of one group are contiguous, so this is a view of a contiguous
/// tensor: [`grouping::folded_rows`] proves that the reshape keeps every flat
/// index and maps `(head, token)` bijectively onto `(kv head, folded row)`.
/// It is the identity when every query head has its own KV head.
pub(crate) fn fold_groups<B: Backend, K: BasicOps<B>>(
    tensor: Tensor<B, 4, K>,
    key_value_heads: usize,
) -> Tensor<B, 4, K> {
    let [batch, query_heads, rows, width] = tensor.dims();
    if query_heads == key_value_heads {
        return tensor;
    }
    let folded_rows = grouping::folded_rows(query_heads, key_value_heads, rows);
    tensor.reshape([batch, key_value_heads, folded_rows, width])
}

/// Inverts [`fold_groups`]: `[b, kvh, g * rows, x]` to `[b, query_heads, rows, x]`.
pub(crate) fn unfold_groups<B: Backend, K: BasicOps<B>>(
    tensor: Tensor<B, 4, K>,
    query_heads: usize,
) -> Tensor<B, 4, K> {
    let [batch, key_value_heads, folded_rows, width] = tensor.dims();
    if query_heads == key_value_heads {
        return tensor;
    }
    let rows = grouping::unfolded_rows(query_heads, key_value_heads, folded_rows);
    tensor.reshape([batch, query_heads, rows, width])
}

#[cfg(test)]
#[path = "dispatch_tests.rs"]
mod tests;
