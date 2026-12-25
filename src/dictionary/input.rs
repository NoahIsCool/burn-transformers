//! Token rows, input normalization, and the map from normalized space back to activations.
//!
//! Public methods take `[batch, token, channel]`. Internally every operation
//! acts on rows `[n, channel]` with `n = batch · token`, because no step mixes
//! tokens. Reshaping contiguous activations does not copy them.

use burn::tensor::{Bool, DType, Tensor, backend::Backend};

use crate::{Error, Result, TokenMask, architecture::tensor_bool_values, layout};

use super::config::{InputNormalization, InputPolicy, LAYER_NORM_EPSILON};

/// Extents of a `[batch, token, channel]` activation, kept while its rows are processed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TokenGrid {
    /// Number of sequences.
    pub(super) batch: usize,
    /// Physical sequence length, padding included.
    pub(super) tokens: usize,
}

impl TokenGrid {
    /// Number of rows of the flattened activation.
    pub(super) const fn rows(self) -> usize {
        self.batch * self.tokens
    }

    /// Checks `[batch, token, width]` and returns the extents with the flattened rows.
    ///
    /// The rows are cast to `dtype`, the storage type of the dictionary's
    /// parameters, before anything else happens to them.
    ///
    /// # Errors
    ///
    /// Returns a shape error naming `tensor` for an empty activation, a
    /// different channel count, or too many tokens to index, and a capability
    /// error for quantized activations.
    pub(super) fn flatten<B: Backend>(
        tensor: &str,
        activation: Tensor<B, 3>,
        width: usize,
        dtype: DType,
    ) -> Result<(Self, Tensor<B, 2>)> {
        let [batch, tokens, channels] = activation.dims();
        let rows = batch.checked_mul(tokens).filter(|rows| *rows > 0);
        let Some(rows) = rows.filter(|_| channels == width) else {
            return Err(Error::shape(
                tensor,
                format!("[nonzero batch, nonzero token, {width}]"),
                format!("{:?}", activation.dims()),
            ));
        };
        require_float(tensor, activation.dtype())?;
        let rows = activation.reshape([rows, width]).cast(dtype);
        Ok((Self { batch, tokens }, rows))
    }

    /// Restores `[batch, token, channel]` from rows.
    pub(super) fn restore<B: Backend>(self, rows: Tensor<B, 2>) -> Tensor<B, 3> {
        let [_, channels] = rows.dims();
        // One feature read from many is a view with one channel (see `layout::reshape`).
        layout::reshape(rows, [self.batch, self.tokens, channels])
    }

    /// [`Self::restore`] after setting the rows of excluded tokens to zero.
    ///
    /// # Errors
    ///
    /// As [`zero_excluded_rows`].
    pub(super) fn restore_included<B: Backend>(
        self,
        rows: Tensor<B, 2>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<Tensor<B, 3>> {
        Ok(self.restore(zero_excluded_rows(rows, mask, self)?))
    }
}

/// Checks that an activation holds floating numbers and is not quantized.
///
/// # Errors
///
/// Returns a capability error naming `tensor`.
pub(super) fn require_float(tensor: &str, dtype: DType) -> Result<()> {
    if dtype.is_float() {
        return Ok(());
    }
    Err(Error::BackendCapability(format!(
        "{tensor} must be a floating activation, found {dtype:?}"
    )))
}

/// Per-token statistics that map a reconstruction back to activation space.
///
/// `x̂ = scale ⊙ ŷ + offset` for a reconstruction `ŷ` in the dictionary's
/// normalized space. Both tensors have shape `[batch, token, 1]`. A dictionary
/// that does not normalize has neither, and the map is the identity.
///
/// Obtain it from [`super::SparseAutoencoder::token_scale`]; it depends on the
/// activation, not on the features, so edited features are decoded with the
/// scale of the original activation, as in the reference.
#[derive(Clone, Debug)]
pub struct TokenScale<B: Backend> {
    /// Multiplier per token, `σ` or `1/c`.
    pub(super) scale: Option<Tensor<B, 3>>,
    /// Channel mean per token.
    pub(super) offset: Option<Tensor<B, 3>>,
}

impl<B: Backend> TokenScale<B> {
    /// Multiplier of each token, `[batch, token, 1]`, or `None` for one.
    pub const fn scale(&self) -> Option<&Tensor<B, 3>> {
        self.scale.as_ref()
    }

    /// Value added to every channel of each token, `[batch, token, 1]`, or `None` for zero.
    pub const fn offset(&self) -> Option<&Tensor<B, 3>> {
        self.offset.as_ref()
    }
}

/// [`TokenScale`] on flattened rows, `[n, 1]`.
#[derive(Clone, Debug)]
pub(super) struct RowScale<B: Backend> {
    /// Multiplier per row.
    scale: Option<Tensor<B, 2>>,
    /// Offset per row.
    offset: Option<Tensor<B, 2>>,
}

impl<B: Backend> RowScale<B> {
    /// Flattens a public scale, checking that it belongs to `grid`.
    pub(super) fn from_tokens(
        scale: &TokenScale<B>,
        grid: TokenGrid,
        dtype: DType,
    ) -> Result<Self> {
        let flatten = |tensor: &Option<Tensor<B, 3>>| {
            tensor
                .as_ref()
                .map(|tensor| {
                    let expected = [grid.batch, grid.tokens, 1];
                    if tensor.dims() != expected {
                        return Err(Error::shape(
                            "dictionary.token_scale",
                            format!("{expected:?}"),
                            format!("{:?}", tensor.dims()),
                        ));
                    }
                    Ok(tensor.clone().reshape([grid.rows(), 1]).cast(dtype))
                })
                .transpose()
        };
        Ok(Self {
            scale: flatten(&scale.scale)?,
            offset: flatten(&scale.offset)?,
        })
    }

    /// Restores the token axes for the public type.
    pub(super) fn into_tokens(self, grid: TokenGrid) -> TokenScale<B> {
        TokenScale {
            scale: self.scale.map(|scale| grid.restore(scale)),
            offset: self.offset.map(|offset| grid.restore(offset)),
        }
    }

    /// Maps reconstructions `[n, channel]` to activation space, `s ŷ + o`.
    pub(super) fn denormalize(&self, rows: Tensor<B, 2>) -> Tensor<B, 2> {
        let rows = self.rescale(rows);
        match &self.offset {
            Some(offset) => rows + offset.clone(),
            None => rows,
        }
    }

    /// Maps *differences* of reconstructions to activation space, `s Δŷ`.
    ///
    /// The offset cancels in a difference.
    pub(super) fn rescale(&self, rows: Tensor<B, 2>) -> Tensor<B, 2> {
        match &self.scale {
            Some(scale) => rows * scale.clone(),
            None => rows,
        }
    }
}

/// Applies centering and normalization to rows, keeping the statistics that undo them.
///
/// The decoder bias is *not* subtracted here. Statistics are computed in F32
/// for narrower dtypes and rounded once to the row dtype.
pub(super) fn normalize_rows<B: Backend>(
    rows: Tensor<B, 2>,
    policy: InputPolicy,
) -> (Tensor<B, 2>, RowScale<B>) {
    if !policy.uses_token_statistics() {
        return (
            rows,
            RowScale {
                scale: None,
                offset: None,
            },
        );
    }
    let dtype = rows.dtype();
    let [_, channels] = rows.dims();
    let mut values = rows.cast(wide_dtype(dtype));
    let centers = policy.center_channels || policy.normalization == InputNormalization::LayerNorm;
    let offset = centers.then(|| {
        let mean = values.clone().mean_dim(1);
        values = values.clone() - mean.clone();
        mean
    });
    let scale = match policy.normalization {
        InputNormalization::None => None,
        InputNormalization::ConstantNorm => {
            // c = √d / ‖x‖, so 1/c = √(Σx²/d). A zero token keeps c = 1.
            let scale = root_mean(values.clone(), channels as f64, 1.0);
            values = values / scale.clone();
            Some(scale)
        }
        InputNormalization::LayerNorm => {
            // The rows are already centered, so the unbiased variance is Σx²/(d−1).
            let deviation = root_mean(values.clone(), channels as f64 - 1.0, 0.0);
            values = values / (deviation.clone() + LAYER_NORM_EPSILON);
            Some(deviation)
        }
    };
    (
        values.cast(dtype),
        RowScale {
            scale: scale.map(|scale| scale.cast(dtype)),
            offset: offset.map(|offset| offset.cast(dtype)),
        },
    )
}

// Token masks.

/// Checks that a mask covers `grid` on the device of the rows it applies to.
fn check_mask<B: Backend>(
    mask: &TokenMask<B>,
    grid: TokenGrid,
    device: Option<&B::Device>,
) -> Result<()> {
    let mask = mask.as_tensor();
    let expected = [grid.batch, grid.tokens];
    if mask.dims() != expected {
        return Err(Error::shape(
            "dictionary.token_mask",
            format!("{expected:?}"),
            format!("{:?}", mask.dims()),
        ));
    }
    if device.is_some_and(|device| mask.device() != *device) {
        return Err(Error::configuration(
            "dictionary.token_mask",
            "the mask and the activation must share a device",
        ));
    }
    Ok(())
}

/// Sets the rows of excluded tokens to zero, whatever they contained.
///
/// Rows are `[n, channel]`; the mask is `[batch, token]` with `true` for a
/// token in scope. Without a mask the rows are returned unchanged.
///
/// # Errors
///
/// Returns a shape error for a mask of other extents and a configuration
/// error for a mask on another device.
pub(super) fn zero_excluded_rows<B: Backend>(
    rows: Tensor<B, 2>,
    mask: Option<&TokenMask<B>>,
    grid: TokenGrid,
) -> Result<Tensor<B, 2>> {
    let Some(mask) = mask else {
        return Ok(rows);
    };
    check_mask(mask, grid, Some(&rows.device()))?;
    let excluded = mask
        .as_tensor()
        .clone()
        .bool_not()
        .reshape([grid.rows(), 1])
        .expand(rows.dims());
    Ok(rows.mask_fill(excluded, 0.0))
}

/// `activation` with every excluded token set to zero, `[batch, token, channel]`.
///
/// # Errors
///
/// As [`zero_excluded_rows`].
pub(super) fn zero_excluded_tokens<B: Backend>(
    activation: Tensor<B, 3>,
    mask: Option<&TokenMask<B>>,
) -> Result<Tensor<B, 3>> {
    Ok(match excluded_tokens(&activation, mask)? {
        Some(excluded) => activation.mask_fill(excluded, 0.0),
        None => activation,
    })
}

/// `changed` for tokens in scope and `original` for excluded ones, both `[batch, token, channel]`.
///
/// # Errors
///
/// As [`zero_excluded_rows`], and a shape error when the two activations
/// have different extents.
pub(super) fn keep_excluded_tokens<B: Backend>(
    original: Tensor<B, 3>,
    changed: Tensor<B, 3>,
    mask: Option<&TokenMask<B>>,
) -> Result<Tensor<B, 3>> {
    let Some(excluded) = excluded_tokens(&original, mask)? else {
        return Ok(changed);
    };
    if original.dims() != changed.dims() {
        return Err(Error::shape(
            "dictionary.output",
            format!("{:?}", original.dims()),
            format!("{:?}", changed.dims()),
        ));
    }
    Ok(changed.mask_where(excluded, original))
}

/// Checked mask of excluded tokens, expanded over the channels of `activation`.
fn excluded_tokens<B: Backend>(
    activation: &Tensor<B, 3>,
    mask: Option<&TokenMask<B>>,
) -> Result<Option<Tensor<B, 3, Bool>>> {
    let Some(mask) = mask else {
        return Ok(None);
    };
    let [batch, tokens, _] = activation.dims();
    check_mask(
        mask,
        TokenGrid { batch, tokens },
        Some(&activation.device()),
    )?;
    // In cached generation the mask can be one column of a wider one.
    let excluded = layout::insert_axis::<_, 2, 3, _>(mask.as_tensor().clone().bool_not(), 2);
    Ok(Some(excluded.expand(activation.dims())))
}

/// Host copy of a mask as one flag per flattened token; all true without a mask.
pub(super) fn read_included<B: Backend>(
    mask: Option<&TokenMask<B>>,
    grid: TokenGrid,
) -> Result<Vec<bool>> {
    match mask {
        None => Ok(vec![true; grid.rows()]),
        Some(mask) => {
            check_mask(mask, grid, None)?;
            tensor_bool_values(mask.as_tensor().clone(), "dictionary token mask")
        }
    }
}

/// Dtype in which sums of squares are formed: F64 stays, everything narrower uses F32.
///
/// The square of an ordinary residual activation can exceed the largest F16.
pub(super) const fn wide_dtype(dtype: DType) -> DType {
    match dtype {
        DType::F64 => DType::F64,
        _ => DType::F32,
    }
}

/// `√(Σ_c x_c² / divisor)` per row, `[n, 1]`, or `at_zero` for a row of zeros.
///
/// The derivative of the square root at zero is infinite, so a padded (zero)
/// token would turn every gradient into NaN. Zero rows therefore bypass the
/// root and receive a zero gradient.
///
/// The sum is multiplied by the reciprocal of `divisor`, not divided by it:
/// Burn 0.21 differentiates a division by a scalar through `1.0_f32 / divisor`,
/// which would limit F64 gradients to F32 accuracy.
pub(super) fn root_mean<B: Backend>(
    rows: Tensor<B, 2>,
    divisor: f64,
    at_zero: f64,
) -> Tensor<B, 2> {
    let sum = rows.square().sum_dim(1);
    let zero = sum.clone().equal_elem(0.0);
    (sum.mask_fill(zero.clone(), 1.0) * divisor.recip())
        .sqrt()
        .mask_fill(zero, at_zero)
}

#[cfg(test)]
#[path = "input_tests.rs"]
mod tests;
