//! Conventions of training code, folded into the weights.
//!
//! Some files describe a computation that the modules do not have, but that
//! equals theirs with other weights. The loaders change the weights once, so
//! that every later method, including steering and single features, needs no
//! special case. Each function states the identity it uses; all arithmetic is
//! in the dtype of the parameters.

use burn::tensor::{Tensor, TensorData, backend::Backend};

use super::super::{
    autoencoder::{divide_rows, replace_value},
    decoder::FeatureDecoder,
    encoder::FeatureEncoder,
};

/// The two halves of a dictionary, owned so that no copy of a matrix is kept.
pub(super) type Halves<B> = (FeatureEncoder<B>, FeatureDecoder<B>);

/// Dictionary for raw activations from one trained on activations times `scale`.
///
/// With `x_train = s·x`, the features `f = rule((s·x − b_dec) W_enc + b_enc)`
/// and the reconstruction `(f W_dec + b_dec) / s` are those of the weights
///
/// ```text
/// W_enc ← s·W_enc,   W_dec ← W_dec / s,   b_dec ← b_dec / s.
/// ```
///
/// The features keep their training values. Without a subtracted `b_dec` the
/// same three replacements hold.
pub(super) fn input_scale<B: Backend>(halves: Halves<B>, scale: f64) -> Halves<B> {
    scales(halves, scale, scale)
}

/// Dictionary trained on inputs times `input` and targets times `output`.
///
/// `W_enc ← input·W_enc`, `W_dec ← W_dec / output`, `b_dec ← b_dec / output`,
/// where `b_dec` is not subtracted from the input unless both scales agree.
pub(super) fn scales<B: Backend>(
    (encoder, decoder): Halves<B>,
    input: f64,
    output: f64,
) -> Halves<B> {
    let encoder = FeatureEncoder {
        weight: replace_value(encoder.weight, |weight| weight * input),
        ..encoder
    };
    let decoder = FeatureDecoder {
        weight: replace_value(decoder.weight, |weight| weight / output),
        bias: replace_value(decoder.bias, |bias| bias / output),
    };
    (encoder, decoder)
}

/// Dictionary whose features are multiplied by their decoder norms *before* they are ranked.
///
/// SAELens' `rescale_acts_by_decoder_norm` computes, with `n_j = ‖d_j‖₂`,
/// `f = rule(h ⊙ n)` and decodes with `d_j / n_j` (a zero row stays zero):
///
/// ```text
/// W_enc[:, j] ← n_j W_enc[:, j],   b_enc[j] ← n_j b_enc[j],   d_j ← d_j / n_j.
/// ```
///
/// A scalar BatchTopK threshold is compared with the multiplied values, so it
/// keeps its value.
pub(super) fn decoder_norms<B: Backend>((encoder, decoder): Halves<B>) -> Halves<B> {
    let norms = decoder.norms();
    let zero = norms.clone().equal_elem(0.0);
    let divisors = norms.clone().mask_fill(zero, 1.0);
    let columns = norms.clone().unsqueeze::<2>();
    let encoder = FeatureEncoder {
        weight: replace_value(encoder.weight, |weight| weight * columns),
        bias: replace_value(encoder.bias, |bias| bias * norms),
        ..encoder
    };
    let decoder = FeatureDecoder {
        weight: divide_rows(decoder.weight, divisors),
        ..decoder
    };
    (encoder, decoder)
}

/// Dictionary that decodes `f ⊙ factors`: `d_j ← factors_j · d_j`.
///
/// This is SAELens' `finetuning_scaling_factor`, fitted after training to undo
/// the shrinkage that an L1 penalty causes.
pub(super) fn feature_factors<B: Backend>(
    (encoder, decoder): Halves<B>,
    factors: &[f64],
) -> Halves<B> {
    let decoder = FeatureDecoder {
        weight: replace_value(decoder.weight, |weight| {
            let data = TensorData::new(factors.to_vec(), [factors.len(), 1]);
            let factors = Tensor::from_data(data, (&weight.device(), weight.dtype()));
            weight * factors
        }),
        ..decoder
    };
    (encoder, decoder)
}

/// Sets every threshold to `value`; the encoder's rule must have one.
///
/// For files that state the threshold as one number or in other units. No
/// tensor was loaded for that parameter, so it still has the dtype of a new
/// module; here it takes the dtype of the encoder's matrix.
pub(super) fn constant_threshold<B: Backend>(halves: Halves<B>, value: f64) -> Halves<B> {
    let dtype = halves.0.weight.val().dtype();
    threshold(halves, |initial| initial.cast(dtype).full_like(value))
}

/// Replaces the threshold; the encoder's rule must have one.
pub(super) fn threshold<B: Backend>(
    (encoder, decoder): Halves<B>,
    change: impl FnOnce(Tensor<B, 1>) -> Tensor<B, 1>,
) -> Halves<B> {
    let threshold = encoder
        .threshold
        .map(|threshold| replace_value(threshold, change));
    (
        FeatureEncoder {
            threshold,
            ..encoder
        },
        decoder,
    )
}

#[cfg(test)]
#[path = "fold_tests.rs"]
mod tests;
