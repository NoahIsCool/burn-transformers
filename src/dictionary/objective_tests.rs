//! Losses against nested loops, gradients against finite differences, and fidelity measures.

use burn::tensor::{DType, TensorData};

use super::*;
use crate::dictionary::{
    InputNormalization, InputPolicy,
    test_support::{
        Cpu, F32_TOLERANCE, Matrix, Reference, assert_close, every_rule, matrix, tensor, values,
    },
};

/// Channels of the test activations.
const WIDTH: usize = 4;
/// Dictionary size of the test modules.
const FEATURES: usize = 8;
/// Weight of the sparsity term.
const LAMBDA: f64 = 0.3;

/// Policy that exercises every step of the input processing.
fn full_policy() -> InputPolicy {
    InputPolicy {
        normalization: InputNormalization::ConstantNorm,
        ..InputPolicy::subtracting_decoder_bias()
    }
}

/// Seeded parameters for one rule.
fn reference(rule: FeatureActivation) -> Reference {
    Reference::new(200, [WIDTH, FEATURES, WIDTH], rule, full_policy())
}

/// Sparsity weight that a rule accepts.
fn weight_for(rule: FeatureActivation) -> f64 {
    match rule {
        FeatureActivation::Relu | FeatureActivation::Gated | FeatureActivation::JumpRelu { .. } => {
            LAMBDA
        }
        _ => 0.0,
    }
}

/// Scalar evaluation of the module's loss table: `(reconstruction, sparsity, auxiliary)`.
fn scalar_loss(reference: &Reference, tokens: &[&Vec<f64>]) -> (f64, f64, f64) {
    let count = tokens.len() as f64;
    let norms = reference
        .decoder
        .iter()
        .map(|row| row.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect::<Vec<_>>();
    let decode = |features: &[f64], scale: f64, offset: f64| {
        (0..WIDTH)
            .map(|channel| {
                let sum = features
                    .iter()
                    .zip(&reference.decoder)
                    .map(|(value, row)| value * row[channel])
                    .sum::<f64>();
                (sum + reference.decoder_bias[channel]) * scale + offset
            })
            .collect::<Vec<_>>()
    };
    let distance = |target: &[f64], output: &[f64]| {
        target
            .iter()
            .zip(output)
            .map(|(target, output)| (target - output).powi(2))
            .sum::<f64>()
    };
    let (mut reconstruction, mut sparsity, mut auxiliary) = (0.0, 0.0, 0.0);
    for token in tokens {
        let expected = reference.token(token);
        reconstruction += distance(token, &expected.reconstruction) / count;
        let h = &expected.pre_activations;
        let penalized = match reference.activation {
            FeatureActivation::Relu => expected.features.clone(),
            FeatureActivation::Gated => {
                let gate = h.iter().map(|h| h.max(0.0)).collect::<Vec<_>>();
                let output = decode(&gate, expected.scale, expected.offset);
                auxiliary += distance(token, &output) / count;
                gate
            }
            FeatureActivation::JumpRelu { .. } => {
                let active = h
                    .iter()
                    .zip(&reference.threshold)
                    .filter(|(h, threshold)| h > threshold)
                    .count();
                sparsity += active as f64 / count;
                Vec::new()
            }
            _ => Vec::new(),
        };
        sparsity += penalized
            .iter()
            .zip(&norms)
            .map(|(value, norm)| value * norm)
            .sum::<f64>()
            / count;
    }
    (reconstruction, sparsity, auxiliary)
}

/// Reads a one-element loss.
fn scalar<B: Backend>(loss: Tensor<B, 1>) -> f64 {
    assert_eq!(loss.dims(), [1]);
    values(loss)[0]
}

/// Every term equals its scalar formula, and padding changes neither terms nor averages.
#[test]
fn losses_match_the_documented_terms() {
    let tokens = matrix(210, 10, WIDTH);
    let mut poisoned = tokens.clone();
    poisoned[7] = vec![f64::NAN; WIDTH];
    let mut flags = [[true; 5]; 2];
    flags[1][2] = false;
    let mask = TokenMask::new(Tensor::from_data(
        TensorData::from(flags),
        &Default::default(),
    ));
    let everything = tokens.iter().collect::<Vec<_>>();
    let in_scope = tokens
        .iter()
        .enumerate()
        .filter(|(token, _)| *token != 7)
        .map(|(_, token)| token)
        .collect::<Vec<_>>();
    for rule in every_rule() {
        if matches!(rule, FeatureActivation::BatchTopK { .. }) {
            continue; // Its training selection has its own test.
        }
        let reference = reference(rule);
        let module = reference.autoencoder::<Cpu>(DType::F32);
        let weight = weight_for(rule);
        for (tokens, input, mask) in [
            (&everything, &tokens, None),
            (&in_scope, &poisoned, Some(&mask)),
        ] {
            let input = tensor::<Cpu, 3>(&input.concat(), [2, 5, WIDTH], DType::F32);
            let loss = module.loss(input, mask, weight).unwrap();
            let (reconstruction, sparsity, auxiliary) = scalar_loss(&reference, tokens);
            let close = |actual, expected: f64| {
                assert!((scalar(actual) - expected).abs() < 1e-4, "{rule:?}");
            };
            close(loss.reconstruction, reconstruction);
            assert_eq!(loss.sparsity.is_some(), weight != 0.0);
            assert_eq!(
                loss.auxiliary.is_some(),
                matches!(rule, FeatureActivation::Gated)
            );
            if let Some(term) = loss.sparsity {
                close(term, sparsity);
            }
            if let Some(term) = loss.auxiliary {
                close(term, auxiliary);
            }
            close(loss.total, reconstruction + weight * sparsity + auxiliary);
            assert!(loss.smallest_kept.is_none());
        }
    }
}

/// BatchTopK trains on the batch selection rather than on the inference threshold.
#[test]
fn batch_top_k_loss_uses_the_batch_selection() {
    let module = reference(FeatureActivation::BatchTopK { k: 2 }).autoencoder::<Cpu>(DType::F32);
    let tokens = matrix(211, 6, WIDTH);
    let input = tensor::<Cpu, 3>(&tokens.concat(), [1, 6, WIDTH], DType::F32);
    let loss = module.loss(input.clone(), None, 0.0).unwrap();
    let batch = module.encode_batch(input.clone(), None).unwrap();
    let scale = module.token_scale(input.clone()).unwrap();
    let decoded = module.decode_with_scale(batch.features, &scale).unwrap();
    let expected = values((input - decoded).square().sum())[0] / 6.0;
    assert!((scalar(loss.reconstruction) - expected).abs() < 1e-5);
    assert_eq!(
        scalar(loss.smallest_kept.unwrap()),
        scalar(batch.smallest_kept.unwrap())
    );
}

/// A transcoder's loss compares its complete prediction, skip term included, with the target.
#[test]
fn transcoder_loss_uses_the_target() {
    let widths = [WIDTH, FEATURES, 3];
    let reference =
        Reference::new(212, widths, FeatureActivation::Relu, InputPolicy::default()).with_skip(213);
    let module = reference.transcoder::<Cpu>(DType::F32);
    let input = tensor::<Cpu, 3>(&matrix(214, 5, WIDTH).concat(), [1, 5, WIDTH], DType::F32);
    let target = tensor::<Cpu, 3>(&matrix(215, 5, 3).concat(), [1, 5, 3], DType::F32);
    let loss = module
        .loss(input.clone(), target.clone(), None, LAMBDA)
        .unwrap();
    let error = module.forward(input.clone(), target).unwrap().error;
    let expected = values(error.square().sum())[0] / 5.0;
    assert!((scalar(loss.reconstruction) - expected).abs() < F32_TOLERANCE);
    let wrong = Tensor::zeros([1, 4, 3], &Default::default());
    assert!(module.loss(input, wrong, None, LAMBDA).is_err());
}

/// The gate of a gated transcoder alone must predict the target, together with the skip term.
#[test]
fn gated_transcoder_loss_scores_the_gate_on_the_target() {
    let widths = [WIDTH, FEATURES, 3];
    let (inputs, targets) = (matrix(216, 5, WIDTH), matrix(217, 5, 3));
    let input = tensor::<Cpu, 3>(&inputs.concat(), [1, 5, WIDTH], DType::F32);
    let target = tensor::<Cpu, 3>(&targets.concat(), [1, 5, 3], DType::F32);
    let plain = Reference::new(
        218,
        widths,
        FeatureActivation::Gated,
        InputPolicy::default(),
    );
    for reference in [plain.clone(), plain.with_skip(219)] {
        let module = reference.transcoder::<Cpu>(DType::F32);
        let loss = module
            .loss(input.clone(), target.clone(), None, LAMBDA)
            .unwrap();
        let mut expected = 0.0;
        for (token, target) in inputs.iter().zip(&targets) {
            let gate = reference.token(token).pre_activations;
            let skip = reference.skip_term(token);
            for (channel, target) in target.iter().enumerate() {
                let decoded = gate
                    .iter()
                    .zip(&reference.decoder)
                    .map(|(h, row)| h.max(0.0) * row[channel])
                    .sum::<f64>();
                let output = decoded + reference.decoder_bias[channel] + skip[channel];
                expected += (target - output).powi(2) / 5.0;
            }
        }
        let auxiliary = scalar(loss.auxiliary.unwrap());
        assert!((auxiliary - expected).abs() < 1e-4, "{auxiliary}");
        let terms = scalar(loss.reconstruction) + LAMBDA * scalar(loss.sparsity.unwrap());
        assert!((scalar(loss.total) - terms - expected).abs() < 1e-4);
    }
}

/// Weights that cannot be used and batches without tokens are refused.
#[test]
fn unusable_losses_are_refused() {
    let device = Default::default();
    let input = || Tensor::<Cpu, 3>::ones([1, 2, WIDTH], &device);
    let relu = reference(FeatureActivation::Relu).autoencoder::<Cpu>(DType::F32);
    for weight in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(relu.loss(input(), None, weight).is_err());
    }
    let nothing = TokenMask::new(Tensor::from_data([[false, false]], &device));
    let error = relu.loss(input(), Some(&nothing), 0.0).unwrap_err();
    assert!(error.to_string().contains("at least one token"), "{error}");
    let top_k = reference(FeatureActivation::TopK { k: 2 }).autoencoder::<Cpu>(DType::F32);
    let error = top_k.loss(input(), None, LAMBDA).unwrap_err();
    assert!(error.to_string().contains("fixes the number"), "{error}");
}

/// `Σ_t ‖y_t − ȳ‖²` of all rows, in F64.
fn deviation(rows: &Matrix) -> f64 {
    let count = rows.len() as f64;
    (0..rows[0].len())
        .map(|channel| {
            let mean = rows.iter().map(|row| row[channel]).sum::<f64>() / count;
            rows.iter()
                .map(|row| (row[channel] - mean).powi(2))
                .sum::<f64>()
        })
        .sum()
}

/// Statistics over several batches equal those of all tokens together.
#[test]
fn statistics_match_the_complete_formula() {
    let (targets, errors) = (matrix(220, 9, WIDTH), matrix(221, 9, WIDTH));
    let mut statistics = ReconstructionStatistics::new();
    assert_eq!(statistics.mean_squared_error(), None);
    assert_eq!(statistics.explained_variance(), None);
    let mut upload = |range: core::ops::Range<usize>, dtype| {
        let shape = [1, range.len(), WIDTH];
        let part = |rows: &Matrix| tensor::<Cpu, 3>(&rows[range.clone()].concat(), shape, dtype);
        statistics
            .record(part(&targets), part(&errors), None)
            .unwrap();
    };
    upload(0..4, DType::F32);
    upload(4..9, DType::F64);
    let squares = |rows: &Matrix| rows.concat().iter().map(|value| value * value).sum::<f64>();
    assert_eq!(statistics.tokens(), 9);
    let mean_error = statistics.mean_squared_error().unwrap();
    assert!((mean_error - squares(&errors) / 9.0).abs() < 1e-6);
    let explained = statistics.explained_variance().unwrap();
    assert!((explained - (1.0 - squares(&errors) / deviation(&targets))).abs() < 1e-6);
}

/// Neither a mean far larger than the spread nor an unusual token costs precision.
///
/// The first tokens of a text often have a norm a hundred times that of the
/// others, and some channels of a model are nearly constant.
#[test]
fn statistics_are_precise_far_from_zero() {
    let errors = matrix(223, 600, WIDTH);
    // Offset of all tokens, their spread, and a factor for one token.
    for (offset, spread, factor) in [(300.0, 1.0, 1.0), (1000.0, 0.1, 1.0), (2.0, 1.0, 1e4)] {
        for unusual in [0, 5, 599] {
            let mut targets = matrix(222, 600, WIDTH);
            for (index, row) in targets.iter_mut().enumerate() {
                let factor = if index == unusual { factor } else { 1.0 };
                for value in row {
                    // Rounded here, so that the reference sees what F32 holds.
                    *value = f64::from(((offset + spread * *value) * factor) as f32);
                }
            }
            // One batch, or three of different sizes, given by where each ends.
            for ends in [&[600][..], &[1, 8, 600]] {
                let mut statistics = ReconstructionStatistics::new();
                let mut start = 0;
                for &end in ends {
                    let shape = [1, end - start, WIDTH];
                    let part = |rows: &Matrix| {
                        tensor::<Cpu, 3>(&rows[start..end].concat(), shape, DType::F32)
                    };
                    statistics
                        .record(part(&targets), part(&errors), None)
                        .unwrap();
                    start = end;
                }
                let expected = deviation(&targets);
                let relative = (statistics.deviation - expected).abs() / expected;
                assert!(relative < 1e-5, "{offset} {spread} {factor}: {relative}");
            }
        }
    }
}

/// Tokens that are all the same have no variance, whatever their value is.
///
/// Rounding must not leave a remainder, by which the error would be divided.
#[test]
fn equal_tokens_have_no_variance() {
    let mut statistics = ReconstructionStatistics::new();
    for tokens in [3, 1, 7] {
        let token = [0.1, -1234.567, 3e-20, 0.7].repeat(tokens);
        let target = tensor::<Cpu, 3>(&token, [1, tokens, WIDTH], DType::F32);
        statistics
            .record(target.clone(), target.ones_like(), None)
            .unwrap();
    }
    assert_eq!(statistics.tokens(), 11);
    assert_eq!(statistics.mean_squared_error(), Some(WIDTH as f64));
    assert_eq!(statistics.explained_variance(), None);
}

/// A refused batch and one without tokens in scope change nothing; NaN stays visible.
#[test]
fn statistics_change_only_with_a_complete_batch() {
    let device = Default::default();
    let batch = |value: f64| tensor::<Cpu, 3>(&[1.0, value], [1, 2, 1], DType::F32);
    let mask = |included: [bool; 2]| TokenMask::new(Tensor::from_data([included], &device));
    let mut statistics = ReconstructionStatistics::new();
    // The first token in scope is not the first token.
    let last = mask([false, true]);
    let unusual = tensor::<Cpu, 3>(&[f64::NAN, 1.0], [1, 2, 1], DType::F32);
    statistics.record(unusual, batch(0.5), Some(&last)).unwrap();
    statistics.record(batch(3.0), batch(1.0), None).unwrap();
    assert_eq!(statistics.tokens(), 3);
    assert!((statistics.deviation - 8.0 / 3.0).abs() < 1e-6);
    let before = statistics.clone();

    let nothing = mask([false, false]);
    statistics
        .record(batch(f64::NAN), batch(1.0), Some(&nothing))
        .unwrap();
    assert_eq!(statistics, before);
    let misshapen = TokenMask::new(Tensor::from_data([[true, true, true]], &device));
    assert!(
        statistics
            .record(batch(3.0), batch(1.0), Some(&misshapen))
            .is_err()
    );
    assert_eq!(statistics, before);

    statistics
        .record(batch(f64::NAN), batch(1.0), None)
        .unwrap();
    assert!(statistics.explained_variance().unwrap().is_nan());
}

/// Excluded tokens do not count, and mismatched or constant activations are handled.
#[test]
fn statistics_respect_masks_and_shapes() {
    let device = Default::default();
    let mask = TokenMask::new(Tensor::from_data([[true, true, false]], &device));
    let target = tensor::<Cpu, 3>(&[1.0, 3.0, f64::NAN], [1, 3, 1], DType::F32);
    let error = tensor::<Cpu, 3>(&[0.0, 1.0, f64::NAN], [1, 3, 1], DType::F32);
    let mut statistics = ReconstructionStatistics::new();
    statistics
        .record(target.clone(), error.clone(), Some(&mask))
        .unwrap();
    assert_eq!(statistics.tokens(), 2);
    assert_eq!(statistics.mean_squared_error(), Some(0.5));
    // The two tokens lie one above and one below their mean: variance sum 2.
    assert_eq!(statistics.explained_variance(), Some(0.5));
    let other = Tensor::<Cpu, 3>::zeros([1, 3, 2], &device);
    assert!(statistics.record(target, other.clone(), None).is_err());
    assert!(
        statistics.record(other.clone(), other, None).is_err(),
        "the channel count is fixed by the first batch"
    );
    let mut constant = ReconstructionStatistics::new();
    let ones = Tensor::<Cpu, 3>::ones([1, 3, 1], &device);
    constant.record(ones.clone(), ones, None).unwrap();
    assert_eq!(constant.explained_variance(), None);
}

/// The recovered fraction has its documented fixed points and refuses undefined cases.
#[test]
fn recovered_loss_has_fixed_points() {
    let recovered = |clean, spliced, ablated| {
        SplicedLoss {
            clean,
            spliced,
            ablated,
        }
        .recovered()
    };
    assert_eq!(recovered(2.0, 2.0, 10.0), Some(1.0));
    assert_eq!(recovered(2.0, 10.0, 10.0), Some(0.0));
    assert_eq!(recovered(2.0, 4.0, 10.0), Some(0.75));
    assert_eq!(recovered(2.0, 12.0, 10.0), Some(-0.25));
    assert_eq!(recovered(2.0, 3.0, 2.0), None);
    assert_eq!(recovered(2.0, f64::NAN, 4.0), None);
    assert_eq!(recovered(2.0, 3.0, f64::INFINITY), None);
}

/// Host values used by the statistics keep their order and precision.
#[test]
fn host_values_are_row_major() {
    let source = [1.5, -2.25, 3.0, 4.0];
    let read = host_values(tensor::<Cpu, 2>(&source, [2, 2], DType::F64)).unwrap();
    assert_close(&read, &source, 0.0);
}

#[cfg(feature = "autodiff")]
mod gradients {
    //! Loss gradients of every parameter against finite differences in F64.

    use burn::{backend::Autodiff, module::Param};

    use super::*;
    use crate::dictionary::TranscoderConfig;

    /// Differentiable backend; the tensors below are F64.
    type Ad = Autodiff<Cpu>;

    /// Half the distance between the two evaluations of a central difference.
    const STEP: f64 = 1e-5;

    /// Largest accepted difference from a central difference.
    ///
    /// Its truncation error is `O(STEP²)` and its rounding error about
    /// `1e-16 / STEP`, both below `1e-9` for losses of magnitude ten.
    const TOLERANCE: f64 = 1e-7;

    /// Compares one parameter's gradient with central differences of `evaluate`.
    #[track_caller]
    fn check(
        name: &str,
        gradient: Vec<f64>,
        reference: &Reference,
        entry: impl Fn(&mut Reference, usize) -> &mut f64,
        evaluate: impl Fn(&Reference) -> f64,
    ) {
        for (index, gradient) in gradient.into_iter().enumerate() {
            let shifted = |step: f64| {
                let mut reference = reference.clone();
                *entry(&mut reference, index) += step;
                evaluate(&reference)
            };
            let expected = (shifted(STEP) - shifted(-STEP)) / (2.0 * STEP);
            assert!(
                (gradient - expected).abs() < TOLERANCE,
                "{name}[{index}]: {gradient} is not {expected}"
            );
        }
    }

    /// Gradient of a parameter as host values.
    fn gradient<const D: usize>(
        parameter: &Param<Tensor<Ad, D>>,
        gradients: &<Ad as burn::tensor::backend::AutodiffBackend>::Gradients,
    ) -> Vec<f64> {
        values(parameter.val().grad(gradients).expect("a gradient"))
    }

    /// Every smooth parameter's gradient is the derivative of the scalar loss.
    ///
    /// Thresholds are excluded: their gradient is a kernel estimate, checked
    /// with the activation rules. The gated decoder's derivative is taken
    /// without the auxiliary term, which holds the decoder constant.
    #[test]
    fn gradients_match_finite_differences() {
        let tokens = matrix(230, 6, WIDTH);
        let references = tokens.iter().collect::<Vec<_>>();
        for rule in every_rule() {
            if matches!(rule, FeatureActivation::BatchTopK { .. }) {
                continue; // Trained through its batch selection, checked below.
            }
            let reference = reference(rule);
            let module = reference.autoencoder::<Ad>(DType::F64);
            let weight = weight_for(rule);
            let input = tensor::<Ad, 3>(&tokens.concat(), [2, 3, WIDTH], DType::F64);
            let gradients = module.loss(input, None, weight).unwrap().total.backward();
            let terms = |reference: &Reference| {
                let (reconstruction, sparsity, auxiliary) = scalar_loss(reference, &references);
                // The count of a JumpReLU penalty is piecewise constant.
                (reconstruction + weight * sparsity, auxiliary)
            };
            let total = |reference: &Reference| {
                let (main, auxiliary) = terms(reference);
                main + auxiliary
            };
            let main = |reference: &Reference| terms(reference).0;
            check(
                "encoder",
                gradient(&module.encoder.weight, &gradients),
                &reference,
                |reference, index| &mut reference.encoder[index / FEATURES][index % FEATURES],
                total,
            );
            check(
                "encoder bias",
                gradient(&module.encoder.bias, &gradients),
                &reference,
                |reference, index| &mut reference.encoder_bias[index],
                total,
            );
            check(
                "decoder",
                gradient(&module.decoder.weight, &gradients),
                &reference,
                |reference, index| &mut reference.decoder[index / WIDTH][index % WIDTH],
                main,
            );
            if let (Some(scale), Some(bias)) = (
                &module.encoder.magnitude_scale,
                &module.encoder.magnitude_bias,
            ) {
                check(
                    "magnitude scale",
                    gradient(scale, &gradients),
                    &reference,
                    |reference, index| &mut reference.magnitude_scale[index],
                    total,
                );
                check(
                    "magnitude bias",
                    gradient(bias, &gradients),
                    &reference,
                    |reference, index| &mut reference.magnitude_bias[index],
                    total,
                );
            } else {
                // The gated decoder bias also enters the frozen decoder's input.
                check(
                    "decoder bias",
                    gradient(&module.decoder.bias, &gradients),
                    &reference,
                    |reference, index| &mut reference.decoder_bias[index],
                    total,
                );
            }
        }
    }

    /// A JumpReLU threshold is trained by both loss terms.
    #[test]
    fn jump_relu_thresholds_are_trained() {
        // A wide kernel reaches every pre-activation of this small example.
        let rule = FeatureActivation::JumpRelu { bandwidth: 4.0 };
        let module = reference(rule).autoencoder::<Ad>(DType::F32);
        let tokens = matrix(231, 6, WIDTH);
        let input = tensor::<Ad, 3>(&tokens.concat(), [2, 3, WIDTH], DType::F32);
        let threshold = |weight| {
            let loss = module.loss(input.clone(), None, weight).unwrap();
            let gradients = loss.total.backward();
            gradient(module.encoder.threshold.as_ref().unwrap(), &gradients)
        };
        let (without, with) = (threshold(0.0), threshold(1.0));
        assert!(without.iter().any(|value| *value != 0.0));
        // The penalty can only push thresholds up.
        assert!(
            with.iter()
                .zip(&without)
                .all(|(with, without)| with < without)
        );
    }

    /// BatchTopK trains its matrices and biases, and leaves the threshold to its running mean.
    #[test]
    fn batch_top_k_trains_everything_but_the_threshold() {
        let module = reference(FeatureActivation::BatchTopK { k: 3 }).autoencoder::<Ad>(DType::F32);
        let tokens = matrix(232, 6, WIDTH);
        let input = tensor::<Ad, 3>(&tokens.concat(), [2, 3, WIDTH], DType::F32);
        let gradients = module.loss(input, None, 0.0).unwrap().total.backward();
        for gradient in [
            gradient(&module.encoder.weight, &gradients),
            gradient(&module.encoder.bias, &gradients),
            gradient(&module.decoder.weight, &gradients),
            gradient(&module.decoder.bias, &gradients),
        ] {
            assert!(gradient.iter().any(|value| *value != 0.0));
        }
        let threshold = module.encoder.threshold.as_ref().unwrap().val();
        assert!(threshold.grad(&gradients).is_none());
    }

    /// The first update of a transcoder, whose decoder starts at zero, is finite and nonzero.
    #[test]
    fn a_zero_decoder_has_finite_gradients() {
        let module = TranscoderConfig::new(WIDTH, FEATURES, FeatureActivation::Relu)
            .with_skip(true)
            .init::<Ad>(&Default::default())
            .unwrap();
        let input = tensor::<Ad, 3>(&matrix(233, 6, WIDTH).concat(), [2, 3, WIDTH], DType::F32);
        let target = tensor(&matrix(234, 6, WIDTH).concat(), [2, 3, WIDTH], DType::F32);
        let loss = module.loss(input, target, None, LAMBDA).unwrap();
        let gradients = loss.total.backward();
        for gradient in [
            gradient(&module.decoder.weight, &gradients),
            gradient(&module.decoder.bias, &gradients),
            gradient(module.skip.as_ref().unwrap(), &gradients),
        ] {
            assert!(gradient.iter().all(|value| value.is_finite()));
            assert!(gradient.iter().any(|value| *value != 0.0));
        }
        let encoder = gradient(&module.encoder.weight, &gradients);
        assert!(encoder.iter().all(|value| value.is_finite()));
    }
}
