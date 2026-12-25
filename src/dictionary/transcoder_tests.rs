//! Transcoder predictions, skip connections, and output edits against scalar oracles.

use burn::tensor::{DType, TensorData, quantization::QuantScheme};

use super::*;
use crate::dictionary::{
    FeatureActivation, InputNormalization,
    test_support::{
        Cpu, F32_TOLERANCE, Matrix, Reference, assert_close, every_rule, matrix, tensor, values,
    },
};

/// `[input, features, output]` widths, all different.
const WIDTHS: [usize; 3] = [4, 8, 3];

/// Ten input tokens and their targets.
fn activations() -> (Matrix, Matrix) {
    (matrix(41, 10, WIDTHS[0]), matrix(42, 10, WIDTHS[2]))
}

/// Uploads ten tokens as two sequences of five.
fn upload(tokens: &Matrix) -> Tensor<Cpu, 3> {
    tensor(&tokens.concat(), [2, 5, tokens[0].len()], DType::F32)
}

/// Predictions add the skip term to the decoder output, and errors are target minus prediction.
#[test]
fn predictions_match_the_documented_equations() {
    let (inputs, targets) = activations();
    for rule in every_rule() {
        for skip in [false, true] {
            for normalization in [InputNormalization::None, InputNormalization::LayerNorm] {
                let policy = InputPolicy {
                    normalization,
                    ..InputPolicy::default()
                };
                let mut reference = Reference::new(43, WIDTHS, rule, policy);
                if skip {
                    reference = reference.with_skip(44);
                }
                let module = reference.transcoder::<Cpu>(DType::F32);
                assert_eq!(module.config().skip, skip);
                let mut pre_activations = Vec::new();
                let mut features = Vec::new();
                let mut predictions = Vec::new();
                for token in &inputs {
                    let expected = reference.token(token);
                    pre_activations.extend(expected.pre_activations);
                    features.extend(expected.features);
                    let skip = reference.skip_term(token);
                    predictions.extend(expected.reconstruction.iter().zip(skip).map(
                        // The oracle maps an autoencoder's output back through the
                        // input statistics; a transcoder's output is not.
                        |(output, skip)| (output - expected.offset) / expected.scale + skip,
                    ));
                }
                assert_close(
                    &values(module.pre_activations(upload(&inputs)).unwrap()),
                    &pre_activations,
                    F32_TOLERANCE,
                );
                let output = module.forward(upload(&inputs), upload(&targets)).unwrap();
                assert_close(&values(output.features), &features, F32_TOLERANCE);
                assert_close(&values(output.reconstruction), &predictions, F32_TOLERANCE);
                let errors = targets
                    .concat()
                    .iter()
                    .zip(&predictions)
                    .map(|(target, prediction)| target - prediction)
                    .collect::<Vec<_>>();
                assert_close(&values(output.error), &errors, F32_TOLERANCE);
                assert_close(
                    &values(module.predict(upload(&inputs)).unwrap()),
                    &predictions,
                    F32_TOLERANCE,
                );
                // Decoding features and adding the skip term gives the same sum.
                let decoded = module
                    .decode(module.encode(upload(&inputs)).unwrap())
                    .unwrap();
                let contribution = module.skip_contribution(upload(&inputs)).unwrap();
                assert_eq!(contribution.is_some(), skip);
                let total = match contribution {
                    Some(contribution) => decoded + contribution,
                    None => decoded,
                };
                assert_close(&values(total), &predictions, F32_TOLERANCE);
            }
        }
    }
}

/// Old skip transcoders subtract the decoder bias of their equally wide output from the input.
#[test]
fn equal_widths_allow_bias_subtraction() {
    let widths = [4, 8, 4];
    let reference = Reference::new(
        45,
        widths,
        FeatureActivation::TopK { k: 3 },
        InputPolicy::subtracting_decoder_bias(),
    )
    .with_skip(46);
    let module = reference.transcoder::<Cpu>(DType::F32);
    let tokens = matrix(47, 2, 4);
    let expected = tokens
        .iter()
        .flat_map(|token| {
            let output = reference.token(token).reconstruction;
            let skip = reference.skip_term(token);
            output
                .into_iter()
                .zip(skip)
                .map(|(output, skip)| output + skip)
        })
        .collect::<Vec<_>>();
    let prediction = module
        .predict(tensor(&tokens.concat(), [1, 2, 4], DType::F32))
        .unwrap();
    assert_close(&values(prediction), &expected, F32_TOLERANCE);
}

/// Edits read features from the input and move the output, with or without its error term.
#[test]
fn edits_move_the_output() {
    let (inputs, targets) = activations();
    let policy = InputPolicy {
        normalization: InputNormalization::ConstantNorm,
        ..InputPolicy::default()
    };
    for rule in every_rule() {
        let reference = Reference::new(48, WIDTHS, rule, policy).with_skip(49);
        let module = reference.transcoder::<Cpu>(DType::F32);
        let edits = [FeatureEdit::ablate(2), FeatureEdit::add(5, 1.5)];
        let change = inputs
            .iter()
            .flat_map(|token| {
                let features = reference.token(token).features;
                (0..WIDTHS[2])
                    .map(|channel| {
                        1.5 * reference.decoder[5][channel]
                            - features[2] * reference.decoder[2][channel]
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let (input, target) = (upload(&inputs), upload(&targets));
        let effect = module.edit_effect(input.clone(), &edits).unwrap();
        assert_close(&values(effect), &change, F32_TOLERANCE);
        let sum = |base: Vec<f64>| {
            base.iter()
                .zip(&change)
                .map(|(base, change)| base + change)
                .collect::<Vec<_>>()
        };
        let edited = module.edit(input.clone(), target, &edits).unwrap();
        assert_close(&values(edited), &sum(targets.concat()), F32_TOLERANCE);
        let prediction = values(module.predict(input.clone()).unwrap());
        let replaced = module.predict_edited(input, &edits).unwrap();
        assert_close(&values(replaced), &sum(prediction), F32_TOLERANCE);
    }
}

/// Masked tokens are zero in all results, and NaN targets there do not matter.
#[test]
fn excluded_tokens_are_zero() {
    let (inputs, mut targets) = activations();
    targets[9] = vec![f64::NAN; WIDTHS[2]];
    let mut flags = [[true; 5]; 2];
    flags[1][4] = false;
    let mask = TokenMask::new(Tensor::from_data(
        TensorData::from(flags),
        &Default::default(),
    ));
    let module = Reference::new(50, WIDTHS, FeatureActivation::Relu, InputPolicy::default())
        .with_skip(51)
        .transcoder::<Cpu>(DType::F32);
    let output = module
        .forward_masked(upload(&inputs), upload(&targets), Some(&mask))
        .unwrap();
    for (tensor, width) in [
        (output.features, WIDTHS[1]),
        (output.reconstruction, WIDTHS[2]),
        (output.error, WIDTHS[2]),
    ] {
        let values = values(tensor);
        assert_eq!(values[9 * width..], vec![0.0; width]);
        assert!(values[..9 * width].iter().all(|value| value.is_finite()));
    }
    let sparse = module.encode_sparse(upload(&inputs), Some(&mask)).unwrap();
    assert!(sparse.token(1, 4).unwrap().is_empty());
}

/// Mismatched targets, outputs, and features are refused with their names.
#[test]
fn unsuitable_arguments_are_refused() {
    let device = Default::default();
    let module = Reference::new(52, WIDTHS, FeatureActivation::Relu, InputPolicy::default())
        .transcoder::<Cpu>(DType::F32);
    let zeros = |shape| Tensor::<Cpu, 3>::zeros(shape, &device);
    let text = |error: Error| error.to_string();
    let input = zeros([1, 2, 4]);
    for target in [[1, 3, 3], [2, 1, 3], [1, 2, 4]] {
        let error = module.forward(input.clone(), zeros(target)).unwrap_err();
        assert!(text(error).contains("dictionary.target"));
    }
    let error = module
        .edit(input.clone(), zeros([1, 3, 3]), &[])
        .unwrap_err();
    assert!(text(error).contains("dictionary.output"));
    let packed = tensor::<Cpu, 3>(&matrix(54, 2, 3).concat(), [1, 2, 3], DType::F32)
        .quantize_dynamic(&QuantScheme::default());
    let error = module.edit(input.clone(), packed, &[]).unwrap_err();
    assert!(matches!(error, Error::BackendCapability(_)), "{error}");
    assert!(text(error).contains("dictionary.output must be a floating activation"));
    assert!(text(module.decode(zeros([1, 2, 4])).unwrap_err()).contains("dictionary.features"));
    assert!(module.read_features(input.clone(), &[8]).is_err());
    // A skip matrix of another dtype cannot be added to the prediction.
    let mut module = module;
    let skip = Tensor::zeros([4, 3], (&device, DType::F64));
    module.skip = Some(Param::from_tensor(skip));
    let error = text(module.predict(input).unwrap_err());
    assert!(error.contains("dictionary.skip"), "{error}");
}

/// Directions and norms describe the output side for the decoder and the input side for the encoder.
#[test]
fn directions_have_the_width_of_their_side() {
    let reference = Reference::new(53, WIDTHS, FeatureActivation::Relu, InputPolicy::default());
    let module = reference.transcoder::<Cpu>(DType::F32);
    assert_eq!(
        (
            module.input_width(),
            module.features(),
            module.output_width()
        ),
        (4, 8, 3)
    );
    assert_close(
        &values(module.decoder_directions(&[6, 1]).unwrap()),
        &[reference.decoder[6].clone(), reference.decoder[1].clone()].concat(),
        1e-7,
    );
    assert_eq!(module.encoder_directions(&[6, 1]).unwrap().dims(), [2, 4]);
    let norms = reference
        .decoder
        .iter()
        .map(|row| row.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect::<Vec<_>>();
    assert_close(&values(module.decoder_norms()), &norms, 1e-6);
}
