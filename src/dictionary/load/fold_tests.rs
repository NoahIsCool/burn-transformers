//! Tests of the identities that fold conventions into weights.
//!
//! Every test evaluates the original computation with the scalar oracle and
//! compares it with the folded module. F64 parameters leave no rounding to
//! hide a wrong factor behind.

use burn::{
    module::Param,
    tensor::{DType, Tensor},
};

use super::*;
use crate::dictionary::{
    FeatureActivation, InputPolicy, SparseAutoencoder, Transcoder,
    test_support::{
        Cpu, Matrix, Reference, assert_close, every_rule, matrix, sorted, tensor, values,
    },
};

/// Relative rounding of a few F64 operations on values of about one.
const F64_TOLERANCE: f64 = 1e-12;

/// Seeded tokens of four channels.
fn tokens() -> Matrix {
    matrix(70, 12, 4)
}

/// The tokens as one F64 batch.
fn input() -> Tensor<Cpu, 3> {
    tensor(&tokens().concat(), [3, 4, 4], DType::F64)
}

/// An autoencoder with changed weights.
fn folded(
    reference: &Reference,
    change: impl FnOnce(Halves<Cpu>) -> Halves<Cpu>,
) -> SparseAutoencoder<Cpu> {
    let module = reference.autoencoder::<Cpu>(DType::F64);
    let (encoder, decoder) = change((module.encoder, module.decoder));
    SparseAutoencoder {
        encoder,
        decoder,
        input: module.input,
    }
}

/// Seeded parameters with four channels and eight features.
fn reference(activation: FeatureActivation, subtract_decoder_bias: bool) -> Reference {
    let policy = InputPolicy {
        subtract_decoder_bias,
        ..InputPolicy::default()
    };
    Reference::new(80, [4, 8, 4], activation, policy)
}

/// The folded dictionary on `x` equals the original on `s·x`, with its output divided by `s`, for
/// every rule and with and without a subtracted bias.
#[test]
fn an_input_scale_moves_into_the_weights() {
    let scale = 0.37;
    for activation in every_rule() {
        for subtract in [false, true] {
            let reference = reference(activation, subtract);
            let module = folded(&reference, |halves| input_scale(halves, scale));
            let (mut features, mut output) = (Vec::new(), Vec::new());
            for token in tokens() {
                let scaled: Vec<f64> = token.iter().map(|x| x * scale).collect();
                let expected = reference.token(&scaled);
                features.extend(expected.features);
                output.extend(expected.reconstruction.iter().map(|x| x / scale));
            }
            assert_close(
                &values(module.encode(input()).unwrap()),
                &features,
                F64_TOLERANCE,
            );
            assert_close(
                &values(module.reconstruct(input()).unwrap()),
                &output,
                F64_TOLERANCE,
            );
        }
    }
}

/// A transcoder's input and output scales fold independently.
#[test]
fn inputs_and_targets_may_have_different_scales() {
    let (scale_in, scale_out) = (3.0, 0.2);
    let reference = Reference::new(
        81,
        [4, 8, 3],
        FeatureActivation::jump_relu(),
        InputPolicy::default(),
    );
    let module = reference.transcoder::<Cpu>(DType::F64);
    let (encoder, decoder) = scales((module.encoder, module.decoder), scale_in, scale_out);
    let module = Transcoder {
        encoder,
        decoder,
        skip: None,
        input: module.input,
    };
    let mut output = Vec::new();
    for token in tokens() {
        let scaled: Vec<f64> = token.iter().map(|x| x * scale_in).collect();
        let expected = reference.token(&scaled).reconstruction;
        output.extend(expected.iter().map(|x| x / scale_out));
    }
    assert_close(
        &values(module.predict(input()).unwrap()),
        &output,
        F64_TOLERANCE,
    );
}

/// `h ⊙ n`, the `k` largest of it, and the decoder's unit vectors.
fn ranked_by_norm(reference: &Reference, token: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let norm = |row: &Vec<f64>| row.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norms: Vec<f64> = reference.decoder.iter().map(norm).collect();
    let scaled: Vec<f64> = reference
        .token(token)
        .pre_activations
        .iter()
        .zip(&norms)
        .map(|(h, norm)| h * norm)
        .collect();
    let mut features = vec![0.0; scaled.len()];
    for feature in sorted(&scaled, 0..scaled.len(), k) {
        features[feature] = scaled[feature].max(0.0);
    }
    let mut output = reference.decoder_bias.clone();
    for (feature, value) in features.iter().enumerate() {
        for (channel, sum) in output.iter_mut().enumerate() {
            let divisor = if norms[feature] == 0.0 {
                1.0
            } else {
                norms[feature]
            };
            *sum += value * reference.decoder[feature][channel] / divisor;
        }
    }
    (features, output)
}

/// TopK over `h ⊙ ‖d‖` becomes ordinary TopK, also with an empty decoder row, for data in which the
/// norms change the selected features.
#[test]
fn features_can_be_ranked_by_their_contribution() {
    let k = 3;
    let mut reference = reference(FeatureActivation::TopK { k }, true);
    // A long, a short, and an empty decoder row change the ranking.
    reference.decoder[2] = reference.decoder[2].iter().map(|x| x * 40.0).collect();
    reference.decoder[4] = reference.decoder[4].iter().map(|x| x * 0.01).collect();
    reference.decoder[5] = vec![0.0; 4];
    let module = folded(&reference, decoder_norms);
    let (features, output): (Vec<_>, Vec<_>) = tokens()
        .iter()
        .map(|token| ranked_by_norm(&reference, token, k))
        .unzip();
    let plain: Vec<_> = tokens()
        .iter()
        .map(|token| reference.token(token).features)
        .collect();
    let active = |features: &[Vec<f64>]| -> Vec<bool> {
        features.concat().iter().map(|value| *value > 0.0).collect()
    };
    assert_ne!(
        active(&features),
        active(&plain),
        "the norms must change the ranking"
    );
    assert_close(
        &values(module.encode(input()).unwrap()),
        &features.concat(),
        F64_TOLERANCE,
    );
    assert_close(
        &values(module.reconstruct(input()).unwrap()),
        &output.concat(),
        F64_TOLERANCE,
    );
    let norms = values(module.decoder_norms());
    for (feature, norm) in norms.iter().enumerate() {
        let expected = if feature == 5 { 0.0 } else { 1.0 };
        assert!(
            (norm - expected).abs() < F64_TOLERANCE,
            "feature {feature}: {norm}"
        );
    }
}

/// Fine-tuning factors change the reconstruction and leave the features alone.
#[test]
fn feature_factors_scale_the_decoder_only() {
    let reference = reference(FeatureActivation::Relu, true);
    let factors: Vec<f64> = (1..=8).map(|index| f64::from(index) / 4.0).collect();
    let module = folded(&reference, |halves| feature_factors(halves, &factors));
    let (mut features, mut output) = (Vec::new(), Vec::new());
    for token in tokens() {
        let expected = reference.token(&token).features;
        let mut sum = reference.decoder_bias.clone();
        for (feature, value) in expected.iter().enumerate() {
            for (channel, sum) in sum.iter_mut().enumerate() {
                *sum += value * factors[feature] * reference.decoder[feature][channel];
            }
        }
        features.extend(expected);
        output.extend(sum);
    }
    assert_close(
        &values(module.encode(input()).unwrap()),
        &features,
        F64_TOLERANCE,
    );
    assert_close(
        &values(module.reconstruct(input()).unwrap()),
        &output,
        F64_TOLERANCE,
    );
}

/// The change reaches JumpReLU thresholds and does nothing for ReLU.
#[test]
fn thresholds_change_only_where_the_rule_has_one() {
    let reference = reference(FeatureActivation::jump_relu(), true);
    let module = folded(&reference, |halves| threshold(halves, Tensor::exp));
    let expected: Vec<f64> = reference
        .threshold
        .iter()
        .map(|value| value.exp())
        .collect();
    assert_close(
        &values(module.encoder.threshold.unwrap().val()),
        &expected,
        F64_TOLERANCE,
    );
    let other = self::reference(FeatureActivation::Relu, true);
    let module = folded(&other, |halves| threshold(halves, Tensor::exp));
    assert!(module.encoder.threshold.is_none());
}

/// No folding step promotes or lowers the parameters' dtype.
#[test]
fn folded_parameters_stay_in_their_dtype() {
    for dtype in [DType::F16, DType::F32, DType::F64] {
        let reference = reference(FeatureActivation::jump_relu(), true);
        let module = reference.autoencoder::<Cpu>(dtype);
        let halves = input_scale((module.encoder, module.decoder), 0.5);
        let halves = feature_factors(decoder_norms(halves), &[2.0; 8]);
        let (mut encoder, decoder) = halves;
        // A threshold for which nothing was loaded has the dtype of a new module.
        let fresh = Tensor::ones([8], (&Default::default(), DType::F32));
        encoder.threshold = Some(Param::from_tensor(fresh));
        let (encoder, decoder) = constant_threshold((encoder, decoder), 0.25);
        assert_eq!(values(encoder.threshold.as_ref().unwrap().val()), [0.25; 8]);
        for found in [
            encoder.weight.val().dtype(),
            encoder.bias.val().dtype(),
            encoder.threshold.unwrap().val().dtype(),
            decoder.weight.val().dtype(),
            decoder.bias.val().dtype(),
        ] {
            assert_eq!(found, dtype);
        }
    }
}
