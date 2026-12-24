//! Feature activation rules on `[token, feature]` pre-activations.
//!
//! # JumpReLU and its straight-through gradient
//!
//! The forward pass is exact: `f = max(h, 0) · [h > θ]`. The indicator is
//! constant on both sides of the threshold, so its derivative carries no
//! information for training `θ`. Rajamanoharan et al. (arXiv:2407.14435)
//! replace the derivative by a kernel estimate. With
//! `K(u) = [−½ < u < ½]` and bandwidth `ε`,
//!
//! ```text
//! ∂f/∂h = [h > θ]                          (exact almost everywhere)
//! ∂f/∂θ ≈ −(θ / ε) · K((h − θ) / ε)
//! ∂[h > θ]/∂θ ≈ −(1 / ε) · K((h − θ) / ε)   (for an L0 penalty)
//! ```
//!
//! This matches SAELens' `JumpReLU` and `Step` functions (commit
//! `a8a5e60999d8`), with its default of no kernel term for `h`. The graph
//! is built without a custom backward pass: for a coefficient `c` computed
//! outside the graph, `θ·c − detach(θ·c)` is exactly zero in the forward pass
//! and has gradient `c` with respect to `θ`.
//!
//! # Ranking rules
//!
//! TopK and GroupMax choose positions on the host (see [`super::select`]);
//! the chosen values are then gathered on the device, so gradients flow to
//! them exactly as through an ordinary ReLU, and all other positions receive
//! none.

use burn::tensor::{DType, Int, Tensor, TensorData, activation, backend::Backend};

use crate::{Error, Result};

use super::select::{self, Rank, Unordered};

/// Feature positions kept for each token, with their rectified values.
///
/// Both tensors have shape `[token, kept]`. Positions within a row are
/// distinct; values may be zero, where the kept pre-activation was negative.
#[derive(Clone, Debug)]
pub(super) struct Selection<B: Backend> {
    /// Selected feature indices, best first.
    pub(super) indices: Tensor<B, 2, Int>,
    /// `max(h, 0)` at those indices, connected to the graph of `h`.
    pub(super) values: Tensor<B, 2>,
}

impl<B: Backend> Selection<B> {
    /// Writes the values into a zero tensor of shape `[token, features]`.
    pub(super) fn to_dense(&self, features: usize) -> Tensor<B, 2> {
        let [tokens, _] = self.values.dims();
        Tensor::zeros(
            [tokens, features],
            (&self.values.device(), self.values.dtype()),
        )
        .scatter(
            1,
            self.indices.clone(),
            self.values.clone(),
            burn::tensor::IndexingUpdateOp::Add,
        )
    }
}

/// `max(h, 0)` of every element, with NaN kept.
///
/// Burn's CPU backend evaluates its own ReLU of NaN as zero. A dictionary that
/// replaces an invalid activation would then turn it into an ordinary-looking
/// reconstruction and hide the fault from everything downstream. Gradients are
/// those of ReLU, with zero at zero.
pub(super) fn rectify<B: Backend>(values: Tensor<B, 2>) -> Tensor<B, 2> {
    let closed = values.clone().lower_equal_elem(0.0);
    values.mask_fill(closed, 0.0)
}

/// JumpReLU `max(h, 0) · [h > θ]` for `h: [token, feature]` and `θ: [feature]` or `[1]`.
///
/// NaN pre-activations stay NaN, as in [`rectify`].
///
/// `bandwidth` selects the straight-through threshold gradient of the module
/// documentation; `None` treats the threshold as a constant. The gradient
/// term is built only when the threshold itself requires gradients.
pub(super) fn jump_relu<B: Backend>(
    pre_activations: Tensor<B, 2>,
    threshold: Tensor<B, 1>,
    bandwidth: Option<f64>,
) -> Tensor<B, 2> {
    let row = threshold.clone().unsqueeze::<2>();
    // One comparison covers both factors: a feature is closed where h ≤ max(θ, 0).
    let bound = row.clone().detach().clamp_min(0.0);
    let closed = pre_activations
        .clone()
        .lower_equal(bound.expand(pre_activations.dims()));
    let features = pre_activations.clone().mask_fill(closed, 0.0);
    match bandwidth {
        Some(bandwidth) if threshold.is_require_grad() => {
            let kernel = rectangle(pre_activations.detach(), row.clone().detach(), bandwidth);
            let coefficient = kernel * row.clone().detach() * (-1.0 / bandwidth);
            features + (row.clone() - row.detach()) * coefficient
        }
        _ => features,
    }
}

/// Number of active features per token, `Σ_j [h_j > θ_j]`, with the kernel gradient for `θ`.
///
/// Input `[token, feature]`, output `[token]`. The value is an exact count;
/// only `θ` receives a gradient.
pub(super) fn jump_relu_count<B: Backend>(
    pre_activations: Tensor<B, 2>,
    threshold: Tensor<B, 1>,
    bandwidth: f64,
) -> Tensor<B, 1> {
    let [tokens, _] = pre_activations.dims();
    let pre_activations = pre_activations.detach();
    let row = threshold.unsqueeze::<2>();
    let active = pre_activations
        .clone()
        .greater(row.clone().detach().expand(pre_activations.dims()));
    let count = Tensor::zeros_like(&pre_activations).mask_fill(active, 1.0);
    let coefficient =
        rectangle(pre_activations, row.clone().detach(), bandwidth) * (-1.0 / bandwidth);
    let count = count + (row.clone() - row.detach()) * coefficient;
    count.sum_dim(1).reshape([tokens])
}

/// Kernel `K((h − θ)/ε)`: one where `−½ < (h − θ)/ε < ½`, else zero.
fn rectangle<B: Backend>(
    pre_activations: Tensor<B, 2>,
    threshold: Tensor<B, 2>,
    bandwidth: f64,
) -> Tensor<B, 2> {
    let distance = (pre_activations - threshold) / bandwidth;
    let inside = distance
        .clone()
        .greater_elem(-0.5)
        .bool_and(distance.clone().lower_elem(0.5));
    distance.zeros_like().mask_fill(inside, 1.0)
}

/// Ranking rule applied to the pre-activations of one token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ranking {
    /// The `k` largest values.
    Largest(
        /// Values kept per token.
        usize,
    ),
    /// The largest value of each of so many equal consecutive groups.
    PerGroup(
        /// Number of groups, a divisor of the feature count.
        usize,
    ),
}

impl Ranking {
    /// Number of positions kept per token.
    const fn kept(self) -> usize {
        match self {
            Self::Largest(k) => k,
            Self::PerGroup(groups) => groups,
        }
    }

    /// Ranks every row of a host copy and returns `rows × kept` feature positions.
    ///
    /// `first_token` is the position of the first row, with which a NaN is reported.
    fn select<T: Rank>(
        self,
        values: &[T],
        features: usize,
        first_token: usize,
    ) -> Result<Vec<usize>> {
        let mut selected = Vec::with_capacity(values.len() / features.max(1) * self.kept());
        for (token, row) in values.chunks_exact(features).enumerate() {
            match self {
                Self::Largest(k) => select::top_k(row, k, &mut selected),
                Self::PerGroup(groups) => select::group_max(row, groups, &mut selected),
            }
            .map_err(|Unordered(feature)| unordered(first_token + token, feature))?;
        }
        Ok(selected)
    }
}

/// Applies a ranking rule to `[token, feature]` pre-activations, then ReLU.
///
/// Reads the pre-activations to the host once. The caller bounds the number
/// of tokens and says which token is the first of these. F16 and BF16 values
/// are ranked after exact conversion to F32.
///
/// # Errors
///
/// Returns a capability error if the device read fails, and a configuration
/// error naming the token and feature of a NaN pre-activation, whose rank is
/// undefined.
pub(super) fn rank_features<B: Backend>(
    pre_activations: Tensor<B, 2>,
    ranking: Ranking,
    first_token: usize,
) -> Result<Selection<B>> {
    let [tokens, features] = pre_activations.dims();
    let operation = HostRead {
        ranking,
        features,
        first_token,
    };
    let indices = with_host_values(&pre_activations, operation)?;
    let device = pre_activations.device();
    let indices = indices_tensor(indices, [tokens, ranking.kept()], &device)?;
    let values = activation::relu(pre_activations.gather(1, indices.clone()));
    Ok(Selection { indices, values })
}

/// Deferred ranking of values whose host type is known only after the read.
struct HostRead {
    /// Rule applied to every row.
    ranking: Ranking,
    /// Row length.
    features: usize,
    /// Position of the first row among all tokens.
    first_token: usize,
}

/// Runs a host operation on the values of a tensor in their exact ordering type.
trait HostOperation {
    /// Processes the row-major values.
    fn run<T: Rank>(self, values: &[T]) -> Result<Vec<usize>>;
}

impl HostOperation for HostRead {
    /// Ranks every row.
    fn run<T: Rank>(self, values: &[T]) -> Result<Vec<usize>> {
        self.ranking.select(values, self.features, self.first_token)
    }
}

/// Batch-wide selection of the largest positive values.
struct BatchRead {
    /// Total number of values to keep.
    count: usize,
    /// Row length, used to name a NaN.
    features: usize,
}

impl HostOperation for BatchRead {
    /// Ranks the whole batch, and reports a NaN with its row and feature.
    fn run<T: Rank>(self, values: &[T]) -> Result<Vec<usize>> {
        select::batch_top_k(values, self.count).map_err(|Unordered(position)| {
            unordered(position / self.features, position % self.features)
        })
    }
}

/// Copies a tensor to the host and passes its values to `operation` without rounding.
fn with_host_values<B: Backend>(
    tensor: &Tensor<B, 2>,
    operation: impl HostOperation,
) -> Result<Vec<usize>> {
    let data = read(tensor.clone().detach())?;
    if data.dtype == DType::F64 {
        let values = data.iter::<f64>().collect::<Vec<_>>();
        return operation.run(&values);
    }
    match data.as_slice::<f32>() {
        Ok(values) => operation.run(values),
        // F16 and BF16 convert to F32 exactly.
        Err(_) => operation.run(&data.iter::<f32>().collect::<Vec<_>>()),
    }
}

/// Reads a tensor's row-major values, reporting a failed device transfer.
pub(super) fn read<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Result<TensorData> {
    tensor.try_into_data().map_err(|error| {
        Error::BackendCapability(format!("failed to read dictionary values: {error}"))
    })
}

/// Zeroes all but the `count` largest positive pre-activations of the whole batch, then applies ReLU.
///
/// `[token, feature]` in and out. Returns the dense features and the smallest
/// kept value, from which training updates the inference threshold; `None`
/// when nothing is positive. Rows that must not compete have to be zeroed or
/// negative before the call.
pub(super) fn batch_top_k<B: Backend>(
    pre_activations: Tensor<B, 2>,
    count: usize,
) -> Result<(Tensor<B, 2>, Option<Tensor<B, 1>>)> {
    let [tokens, features] = pre_activations.dims();
    let device = pre_activations.device();
    let kept = with_host_values(&pre_activations, BatchRead { count, features })?;
    let shape = [tokens, features];
    if kept.is_empty() {
        return Ok((pre_activations.zeros_like(), None));
    }
    let count = kept.len();
    let indices = indices_tensor(kept, [1, count], &device)?;
    let flat = activation::relu(pre_activations).reshape([1, tokens * features]);
    let values = flat.clone().gather(1, indices.clone());
    let smallest = values.clone().detach().min().reshape([1]);
    let dense = flat
        .zeros_like()
        .scatter(1, indices, values, burn::tensor::IndexingUpdateOp::Add);
    Ok((dense.reshape(shape), Some(smallest)))
}

/// Uploads host indices as an integer tensor of the backend's default integer type.
///
/// # Errors
///
/// Returns a capability error for an index above `i32::MAX`, because backends
/// may store integers in 32 bits.
pub(super) fn indices_tensor<B: Backend, const D: usize>(
    indices: Vec<usize>,
    shape: [usize; D],
    device: &B::Device,
) -> Result<Tensor<B, D, Int>> {
    let values = indices
        .into_iter()
        .map(|index| {
            i32::try_from(index).map(i64::from).map_err(|_| {
                Error::BackendCapability(format!(
                    "dictionary position {index} exceeds 32-bit integer tensors; use fewer tokens per batch"
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Tensor::from_data(TensorData::new(values, shape), device))
}

/// Error for a pre-activation that cannot be ranked.
fn unordered(token: usize, feature: usize) -> Error {
    Error::configuration(
        "dictionary.pre_activations",
        format!(
            "feature {feature} of flattened token {token} is NaN and cannot be ranked; check the activation for non-finite values"
        ),
    )
}

#[cfg(test)]
#[path = "activation_tests.rs"]
mod tests;
