//! Autoencoder results against scalar oracles, for every rule, policy, and dtype.
//!
//! The unit-test chunk limit is 64 elements, so the dictionaries here (eight
//! features, ten tokens) run in chunks of eight tokens and the selected
//! decoder rows in chunks of one.

use burn::{
    record::{BinBytesRecorder, FullPrecisionSettings, Recorder},
    tensor::{DType, TensorData},
};
use proptest::prelude::*;

use super::*;
use crate::dictionary::{
    InputNormalization,
    test_support::{
        Cpu, F32_TOLERANCE, Matrix, Reference, TokenReference, assert_close, every_policy,
        every_rule, matrix, tensor, values,
    },
};

/// Channels of the test activations.
const WIDTH: usize = 4;
/// Dictionary size of the test modules.
const FEATURES: usize = 8;

/// Two sequences of five seeded tokens.
fn tokens() -> Matrix {
    matrix(31, 10, WIDTH)
}

/// Uploads ten tokens as `[2, 5, 4]`.
fn activation(tokens: &Matrix, dtype: DType) -> Tensor<Cpu, 3> {
    tensor(&tokens.concat(), [2, 5, WIDTH], dtype)
}

/// Concatenates one field of every token's oracle.
fn field(expected: &[TokenReference], pick: impl Fn(&TokenReference) -> &Vec<f64>) -> Vec<f64> {
    expected
        .iter()
        .flat_map(|token| pick(token).clone())
        .collect()
}

/// Seeded parameters for one rule and policy.
fn reference(activation: FeatureActivation, policy: InputPolicy) -> Reference {
    Reference::new(32, [WIDTH, FEATURES, WIDTH], activation, policy)
}

/// A mask that excludes the first token of the second sequence.
fn padding_mask() -> TokenMask<Cpu> {
    let mut flags = [[true; 5]; 2];
    flags[1][0] = false;
    TokenMask::new(Tensor::from_data(
        TensorData::from(flags),
        &Default::default(),
    ))
}

/// Pre-activations, features, reconstruction, and error match nested loops.
#[test]
fn forward_matches_the_documented_equations() {
    let tokens = tokens();
    for rule in every_rule() {
        for policy in every_policy() {
            let reference = reference(rule, policy);
            let module = reference.autoencoder::<Cpu>(DType::F32);
            let input = activation(&tokens, DType::F32);
            let expected = tokens
                .iter()
                .map(|token| reference.token(token))
                .collect::<Vec<_>>();
            let reconstruction = field(&expected, |token| &token.reconstruction);

            let h = module.pre_activations(input.clone()).unwrap();
            assert_eq!(h.dims(), [2, 5, FEATURES]);
            assert_close(
                &values(h),
                &field(&expected, |token| &token.pre_activations),
                F32_TOLERANCE,
            );
            let output = module.forward(input.clone()).unwrap();
            assert_close(
                &values(output.features.clone()),
                &field(&expected, |token| &token.features),
                F32_TOLERANCE,
            );
            assert_close(
                &values(output.reconstruction.clone()),
                &reconstruction,
                F32_TOLERANCE,
            );
            let error = tokens
                .concat()
                .iter()
                .zip(&reconstruction)
                .map(|(x, reconstruction)| x - reconstruction)
                .collect::<Vec<_>>();
            assert_close(&values(output.error), &error, F32_TOLERANCE);

            // The separate methods return the same values.
            assert_eq!(
                values(module.encode(input.clone()).unwrap()),
                values(output.features.clone())
            );
            let scale = module.token_scale(input.clone()).unwrap();
            let decoded = module.decode_with_scale(output.features, &scale).unwrap();
            assert_close(&values(decoded), &reconstruction, F32_TOLERANCE);
            assert_close(
                &values(module.reconstruct(input).unwrap()),
                &reconstruction,
                F32_TOLERANCE,
            );
        }
    }
}

/// Decoding without token statistics works only where none are needed.
#[test]
fn decoding_requires_the_statistics_it_uses() {
    let input = activation(&tokens(), DType::F32);
    for policy in every_policy() {
        let module = reference(FeatureActivation::Relu, policy).autoencoder::<Cpu>(DType::F32);
        let output = module.forward(input.clone()).unwrap();
        let sparse = module.encode_sparse(input.clone(), None).unwrap();
        let decoded = module.decode(output.features);
        let from_sparse = module.decode_sparse(&sparse, None);
        if policy.uses_token_statistics() {
            let error = decoded.unwrap_err().to_string();
            assert!(error.contains("token_scale"), "{error}");
            assert!(from_sparse.unwrap_err().to_string().contains("token_scale"));
        } else {
            let expected = values(output.reconstruction);
            assert_close(&values(decoded.unwrap()), &expected, F32_TOLERANCE);
            assert_close(&values(from_sparse.unwrap()), &expected, F32_TOLERANCE);
        }
    }
}

/// Host features hold exactly the nonzero dense values and decode to the same output.
#[test]
fn sparse_features_equal_the_dense_ones() {
    let input = activation(&tokens(), DType::F32);
    let device = Default::default();
    for rule in every_rule() {
        let policy = InputPolicy {
            normalization: InputNormalization::LayerNorm,
            ..InputPolicy::subtracting_decoder_bias()
        };
        let module = reference(rule, policy).autoencoder::<Cpu>(DType::F32);
        let output = module.forward(input.clone()).unwrap();
        let sparse = module.encode_sparse(input.clone(), None).unwrap();
        let dense = values(output.features);
        assert_eq!(values(sparse.to_dense::<Cpu>(&device)), dense);
        assert_eq!(
            sparse.active(),
            dense.iter().filter(|value| **value != 0.0).count()
        );
        let scale = module.token_scale(input.clone()).unwrap();
        let decoded = module.decode_sparse(&sparse, Some(&scale)).unwrap();
        assert_close(
            &values(decoded),
            &values(output.reconstruction),
            F32_TOLERANCE,
        );
    }
}

/// A dictionary whose features never fire reconstructs its bias.
#[test]
fn inactive_dictionaries_decode_to_the_bias() {
    let mut reference = reference(
        FeatureActivation::Relu,
        InputPolicy::subtracting_decoder_bias(),
    );
    reference.encoder_bias = vec![-100.0; FEATURES];
    let module = reference.autoencoder::<Cpu>(DType::F32);
    let input = activation(&tokens(), DType::F32);
    let sparse = module.encode_sparse(input.clone(), None).unwrap();
    assert_eq!((sparse.active(), sparse.mean_active()), (0, 0.0));
    let expected = values(module.decoder.bias.val()).repeat(10);
    assert_eq!(
        values(module.decode_sparse(&sparse, None).unwrap()),
        expected
    );
    assert_eq!(values(module.reconstruct(input).unwrap()), expected);
}

/// Excluded tokens are zero in every result, and their contents cannot matter.
#[test]
fn excluded_tokens_are_zero_everywhere() {
    let clean = tokens();
    let mut poisoned = clean.clone();
    poisoned[5] = vec![f64::NAN; WIDTH];
    let mask = padding_mask();
    for rule in every_rule() {
        let module =
            reference(rule, InputPolicy::subtracting_decoder_bias()).autoencoder::<Cpu>(DType::F32);
        let input = activation(&poisoned, DType::F32);
        let output = module.forward_masked(input.clone(), Some(&mask)).unwrap();
        let unmasked = module.forward(activation(&clean, DType::F32)).unwrap();
        let sparse = module.encode_sparse(input, Some(&mask)).unwrap();
        assert!(sparse.token(1, 0).unwrap().is_empty());
        assert_eq!(sparse.included_tokens(), 9);
        for (masked, clean, width) in [
            (output.features, unmasked.features, FEATURES),
            (output.reconstruction, unmasked.reconstruction, WIDTH),
            (output.error, unmasked.error, WIDTH),
        ] {
            let (masked, clean) = (values(masked), values(clean));
            for token in 0..10 {
                let range = token * width..(token + 1) * width;
                if token == 5 {
                    assert_eq!(masked[range], vec![0.0; width]);
                } else {
                    assert_eq!(masked[range.clone()], clean[range]);
                }
            }
        }
    }
}

/// A token with a NaN yields NaN or an error, never a plausible reconstruction, and no other token changes.
#[test]
fn invalid_activations_are_not_hidden() {
    /// The last token, which is in the second chunk.
    const INVALID: usize = 9;
    let clean = tokens();
    let mut poisoned = clean.clone();
    poisoned[INVALID][1] = f64::NAN;
    for rule in every_rule() {
        for policy in every_policy() {
            let module = reference(rule, policy).autoencoder::<Cpu>(DType::F32);
            let input = activation(&poisoned, DType::F32);
            if rule.ranks_features() {
                let error = module.reconstruct(input.clone()).unwrap_err().to_string();
                assert!(error.contains("of flattened token 9 is NaN"), "{error}");
                assert!(module.encode_sparse(input, None).is_err());
                continue;
            }
            let output = module.forward(input.clone()).unwrap();
            let expected = module.forward(activation(&clean, DType::F32)).unwrap();
            for (actual, expected, width) in [
                (output.features, expected.features, FEATURES),
                (output.reconstruction, expected.reconstruction, WIDTH),
            ] {
                for (token, (actual, expected)) in values(actual)
                    .chunks(width)
                    .zip(values(expected).chunks(width))
                    .enumerate()
                {
                    if token == INVALID {
                        assert!(actual.iter().all(|value| value.is_nan()), "{rule:?}");
                    } else {
                        assert_eq!(actual, expected, "{rule:?}");
                    }
                }
            }
            let sparse = module.encode_sparse(input, None).unwrap();
            let entries = sparse.token(1, 4).unwrap();
            assert_eq!(entries.len(), FEATURES);
            assert!(entries.iter().all(|entry| entry.value.is_nan()));
        }
    }
}

/// Edits change the activation by the documented sum, whatever the rule and normalization.
#[test]
fn edits_match_the_documented_change() {
    let tokens = tokens();
    let edits = [
        FeatureEdit::ablate(1),
        FeatureEdit::scale(4, 3.0),
        FeatureEdit::set(6, 0.5),
        FeatureEdit::add(7, -0.25),
    ];
    let edited = |features: &[f64]| {
        let mut features = features.to_vec();
        features[1] = 0.0;
        features[4] *= 3.0;
        features[6] = 0.5;
        features[7] -= 0.25;
        features
    };
    for rule in every_rule() {
        for policy in every_policy() {
            let reference = reference(rule, policy);
            let module = reference.autoencoder::<Cpu>(DType::F32);
            let input = activation(&tokens, DType::F32);
            let mut kept = Vec::new();
            let mut replaced = Vec::new();
            for token in &tokens {
                let expected = reference.token(token);
                let new = edited(&expected.features);
                for channel in 0..WIDTH {
                    let change = new
                        .iter()
                        .zip(&expected.features)
                        .zip(&reference.decoder)
                        .map(|((new, old), row)| (new - old) * row[channel])
                        .sum::<f64>()
                        * expected.scale;
                    kept.push(token[channel] + change);
                    replaced.push(expected.reconstruction[channel] + change);
                }
            }
            assert_close(
                &values(module.edit(input.clone(), &edits).unwrap()),
                &kept,
                F32_TOLERANCE,
            );
            assert_close(
                &values(module.reconstruct_edited(input, &edits).unwrap()),
                &replaced,
                F32_TOLERANCE,
            );
        }
    }
}

/// An edit that changes nothing returns the original bits, also for a wider activation dtype.
#[test]
fn ineffective_edits_keep_every_bit() {
    let module = reference(
        FeatureActivation::Relu,
        InputPolicy::subtracting_decoder_bias(),
    )
    .autoencoder::<Cpu>(DType::F16);
    // One third is not representable in F16.
    let input = tensor::<Cpu, 3>(&[1.0 / 3.0; 8], [1, 2, WIDTH], DType::F32);
    for edits in [vec![], vec![FeatureEdit::scale(2, 1.0)]] {
        let output = module.edit(input.clone(), &edits).unwrap();
        assert_eq!(output.dtype(), DType::F32);
        assert_eq!(values(output), values(input.clone()));
    }
}

/// Steering adds a multiple of the decoder direction; ablation removes the measured activation.
#[test]
fn steering_and_ablation_move_along_one_direction() {
    let module = reference(
        FeatureActivation::jump_relu(),
        InputPolicy::subtracting_decoder_bias(),
    )
    .autoencoder::<Cpu>(DType::F32);
    let input = activation(&tokens(), DType::F32);
    let direction = module.decoder_directions(&[3]).unwrap();
    assert_eq!(direction.dims(), [1, WIDTH]);
    let direction = direction.unsqueeze::<3>();
    let steered = module.steer(input.clone(), 3, 2.5).unwrap();
    assert_close(
        &values(steered),
        &values(input.clone() + direction.clone() * 2.5),
        F32_TOLERANCE,
    );
    let feature = module.read_features(input.clone(), &[3]).unwrap();
    assert_eq!(feature.dims(), [2, 5, 1]);
    let ablated = module.ablate(input.clone(), 3).unwrap();
    assert_close(
        &values(ablated),
        &values(input - feature * direction),
        F32_TOLERANCE,
    );
}

/// Directions are rows of the decoder and columns of the encoder, in the requested order.
#[test]
fn directions_belong_to_their_features() {
    let reference = reference(FeatureActivation::Relu, InputPolicy::default());
    let module = reference.autoencoder::<Cpu>(DType::F32);
    let features = [5, 0, 5];
    let written = module.decoder_directions(&features).unwrap();
    let read = module.encoder_directions(&features).unwrap();
    let row = |feature: usize| reference.decoder[feature].clone();
    assert_eq!(values(written), features.map(row).concat());
    let column =
        |feature: usize| -> Vec<f64> { reference.encoder.iter().map(|row| row[feature]).collect() };
    assert_eq!(values(read), features.map(column).concat());
}

/// Results use the parameter dtype; edited activations keep their own.
#[test]
fn dtypes_follow_the_documented_rule() {
    let module = reference(
        FeatureActivation::TopK { k: 2 },
        InputPolicy::subtracting_decoder_bias(),
    )
    .autoencoder::<Cpu>(DType::F32);
    let input = activation(&tokens(), DType::F16);
    let output = module.forward(input.clone()).unwrap();
    assert_eq!(output.features.dtype(), DType::F32);
    assert_eq!(output.reconstruction.dtype(), DType::F32);
    assert_eq!(output.error.dtype(), DType::F32);
    assert_eq!(
        module.steer(input.clone(), 0, 1.0).unwrap().dtype(),
        DType::F16
    );
    // A half-precision dictionary computes in half precision.
    let half =
        reference(FeatureActivation::Relu, InputPolicy::default()).autoencoder::<Cpu>(DType::F16);
    assert_eq!(half.encode(input).unwrap().dtype(), DType::F16);
}

/// A change to one parameter of a module.
type Change = fn(&mut SparseAutoencoder<Cpu>);

/// Casts one parameter to F64.
fn widen<const D: usize>(parameter: &mut Param<Tensor<Cpu, D>>) {
    *parameter = replace_value(parameter.clone(), |value| value.cast(DType::F64));
}

/// A parameter of another dtype is reported by its name; Burn itself would panic.
#[test]
fn parameters_of_different_dtypes_are_reported() {
    let input = activation(&tokens(), DType::F32);
    let features = Tensor::zeros([2, 5, FEATURES], &input.device());
    let (jump, gated) = (FeatureActivation::jump_relu(), FeatureActivation::Gated);
    // The matrix sets the dtype, so changing it makes the bias the first misfit.
    let changes: [(_, _, Change); 7] = [
        (jump, "encoder.bias", |module| {
            widen(&mut module.encoder.weight);
        }),
        (jump, "encoder.bias", |module| {
            widen(&mut module.encoder.bias);
        }),
        (jump, "encoder.threshold", |module| {
            widen(module.encoder.threshold.as_mut().unwrap());
        }),
        (gated, "encoder.magnitude_scale", |module| {
            widen(module.encoder.magnitude_scale.as_mut().unwrap());
        }),
        (gated, "encoder.magnitude_bias", |module| {
            widen(module.encoder.magnitude_bias.as_mut().unwrap());
        }),
        (jump, "decoder.weight", |module| {
            widen(&mut module.decoder.weight);
        }),
        (jump, "decoder.bias", |module| {
            widen(&mut module.decoder.bias);
        }),
    ];
    for (rule, name, change) in changes {
        let mut module = reference(rule, InputPolicy::default()).autoencoder::<Cpu>(DType::F32);
        change(&mut module);
        for error in [
            module.forward(input.clone()).unwrap_err(),
            module.encode_sparse(input.clone(), None).unwrap_err(),
            module.read_features(input.clone(), &[1]).unwrap_err(),
            module.decode(features.clone()).unwrap_err(),
            module.normalize_decoder().unwrap_err(),
        ] {
            let error = error.to_string();
            assert!(error.contains(&format!("dictionary.{name}")), "{error}");
            assert!(error.contains("F64") && error.contains("F32"), "{error}");
        }
    }
}

/// Unit decoder rows leave every reconstruction unchanged and scale the features.
#[test]
fn normalizing_the_decoder_preserves_the_function() {
    let input = activation(&tokens(), DType::F32);
    for rule in every_rule() {
        let mut reference = reference(rule, InputPolicy::subtracting_decoder_bias());
        reference.decoder[2] = vec![0.0; WIDTH];
        let module = reference.autoencoder::<Cpu>(DType::F32);
        let before = module.forward(input.clone()).unwrap();
        let norms = values(module.decoder_norms());
        let competes = rule.ranks_features() || matches!(rule, FeatureActivation::BatchTopK { .. });
        if competes {
            assert!(module.normalize_decoder().is_err(), "{rule:?}");
            continue;
        }
        let module = module.normalize_decoder().unwrap();
        let mut unit = vec![1.0; FEATURES];
        unit[2] = 0.0;
        assert_close(&values(module.decoder_norms()), &unit, 1e-6);
        let after = module.forward(input.clone()).unwrap();
        assert_close(
            &values(after.reconstruction),
            &values(before.reconstruction),
            F32_TOLERANCE,
        );
        let expected = values(before.features)
            .chunks(FEATURES)
            .flat_map(|row| {
                row.iter()
                    .zip(&norms)
                    .map(|(value, norm)| value * if *norm == 0.0 { 1.0 } else { *norm })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_close(&values(after.features), &expected, F32_TOLERANCE);
    }
}

/// Norms of half-precision rows are finite where the sum of squares is not a half-precision number.
#[test]
fn norms_of_large_half_precision_rows_are_finite() {
    let mut reference = reference(FeatureActivation::Relu, InputPolicy::default());
    reference.decoder = vec![vec![200.0; WIDTH]; FEATURES];
    reference.decoder[1] = vec![0.0; WIDTH];
    let mut expected = vec![400.0; FEATURES];
    expected[1] = 0.0;
    for dtype in [DType::F16, DType::BF16, DType::F32] {
        let norms = reference.autoencoder::<Cpu>(dtype).decoder_norms();
        assert_eq!(norms.dtype(), dtype);
        assert_eq!(values(norms), expected, "{dtype:?}");
    }
}

/// The batch budget counts tokens in scope, and padding cannot win a place.
#[test]
fn batch_selection_ignores_padding() {
    let mut reference = reference(
        FeatureActivation::BatchTopK { k: 2 },
        InputPolicy::default(),
    );
    reference.encoder_bias = vec![0.0; FEATURES];
    let module = reference.autoencoder::<Cpu>(DType::F32);
    let mut tokens = tokens();
    // Without the mask this token would take most of the budget.
    tokens[5] = vec![100.0, -100.0, 100.0, -100.0];
    let mask = padding_mask();
    let batch = module
        .encode_batch(activation(&tokens, DType::F32), Some(&mask))
        .unwrap();
    let features = values(batch.features);
    assert_eq!(features[5 * FEATURES..6 * FEATURES], [0.0; FEATURES]);
    // The oracle keeps the 2·9 largest positive pre-activations of nine tokens.
    let mut positive = tokens
        .iter()
        .enumerate()
        .filter(|(token, _)| *token != 5)
        .flat_map(|(_, token)| reference.token(token).pre_activations)
        .filter(|h| *h > 0.0)
        .collect::<Vec<_>>();
    positive.sort_by(|left, right| right.total_cmp(left));
    assert!(positive.len() > 18, "the budget must bind");
    let kept = features.iter().filter(|value| **value != 0.0).count();
    assert_eq!(kept, 18);
    let smallest = values(batch.smallest_kept.unwrap())[0];
    assert!((smallest - positive[17]).abs() < F32_TOLERANCE);
}

/// The inference threshold follows the running mean and other rules have none.
#[test]
fn batch_threshold_is_a_running_mean() {
    let module = reference(
        FeatureActivation::BatchTopK { k: 2 },
        InputPolicy::default(),
    )
    .autoencoder::<Cpu>(DType::F32);
    let start = values(module.encoder.threshold.as_ref().unwrap().val())[0];
    let smallest = || Some(tensor::<Cpu, 1>(&[2.0], [1], DType::F32));
    let updated = module
        .clone()
        .update_batch_threshold(smallest(), 0.25)
        .unwrap();
    assert_close(
        &values(updated.encoder.threshold.as_ref().unwrap().val()),
        &[0.75 * start + 0.5],
        1e-6,
    );
    // A statistic of another dtype does not change that of the threshold.
    let wide = Some(tensor::<Cpu, 1>(&[2.0], [1], DType::F64));
    let updated = module.clone().update_batch_threshold(wide, 0.25).unwrap();
    let threshold = updated.encoder.threshold.unwrap().val();
    assert_eq!(threshold.dtype(), DType::F32);
    assert_close(&values(threshold), &[0.75 * start + 0.5], 1e-6);
    let unchanged = module.clone().update_batch_threshold(None, 0.25).unwrap();
    assert_eq!(values(unchanged.encoder.threshold.unwrap().val()), [start]);
    assert!(module.update_batch_threshold(smallest(), 1.5).is_err());
    let relu =
        reference(FeatureActivation::Relu, InputPolicy::default()).autoencoder::<Cpu>(DType::F32);
    assert!(
        relu.clone()
            .update_batch_threshold(smallest(), 0.1)
            .is_err()
    );
    assert!(
        relu.encode_batch(activation(&tokens(), DType::F32), None)
            .is_err()
    );
}

/// Unsuitable activations, features, and indices are refused before any product.
#[test]
fn unsuitable_arguments_are_refused() {
    let device = Default::default();
    let module =
        reference(FeatureActivation::Relu, InputPolicy::default()).autoencoder::<Cpu>(DType::F32);
    let zeros = |shape| Tensor::<Cpu, 3>::zeros(shape, &device);
    let text = |error: Error| error.to_string();
    assert!(text(module.encode(zeros([1, 2, 5])).unwrap_err()).contains("dictionary.input"));
    assert!(text(module.decode(zeros([1, 2, 7])).unwrap_err()).contains("dictionary.features"));
    let input = zeros([1, 2, WIDTH]);
    assert!(text(module.read_features(input.clone(), &[]).unwrap_err()).contains("at least one"));
    assert!(text(module.ablate(input.clone(), 8).unwrap_err()).contains("feature 8"));
    assert!(module.decoder_directions(&[8]).is_err());
    assert!(module.encoder_directions(&[8]).is_err());
    let other = SparseAutoencoderConfig::new(WIDTH, 4, FeatureActivation::Relu)
        .init::<Cpu>(&device)
        .unwrap();
    let sparse = other.encode_sparse(input, None).unwrap();
    assert!(text(module.decode_sparse(&sparse, None).unwrap_err()).contains("dictionary.features"));
}

/// Records restore the parameters of every rule into a module built from its configuration.
#[test]
fn records_round_trip() {
    let device = Default::default();
    let input = activation(&tokens(), DType::F32);
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    for rule in every_rule() {
        let policy = InputPolicy {
            normalization: InputNormalization::ConstantNorm,
            ..InputPolicy::subtracting_decoder_bias()
        };
        let module = reference(rule, policy).autoencoder::<Cpu>(DType::F32);
        let bytes = recorder.record(module.clone().into_record(), ()).unwrap();
        let record = recorder.load(bytes, &device).unwrap();
        let restored = module
            .config()
            .init::<Cpu>(&device)
            .unwrap()
            .load_record(record);
        assert_eq!(restored.config(), module.config());
        assert_eq!(
            values(restored.reconstruct(input.clone()).unwrap()),
            values(module.reconstruct(input.clone()).unwrap())
        );
    }
}

proptest! {
    /// Tied activations keep the smallest feature indices, and zero tokens keep zero features.
    #[test]
    fn top_k_resolves_ties_and_zeros(
        cells in prop::collection::vec(-2_i8..=2, 12),
        k in 1_usize..=4,
    ) {
        // An identity encoder makes pre-activations equal the activation.
        let identity = (0..WIDTH)
            .map(|row| (0..WIDTH).map(|column| f64::from(row == column)).collect())
            .collect::<Matrix>();
        let mut reference = Reference::new(
            1,
            [WIDTH, WIDTH, WIDTH],
            FeatureActivation::TopK { k },
            InputPolicy::default(),
        );
        reference.encoder = identity.clone();
        reference.encoder_bias = vec![0.0; WIDTH];
        reference.decoder = identity;
        let module = reference.autoencoder::<Cpu>(DType::F32);
        let cells = cells.into_iter().map(f64::from).collect::<Vec<_>>();
        let features = values(
            module
                .encode(tensor(&cells, [1, 3, WIDTH], DType::F32))
                .unwrap(),
        );
        for (token, features) in cells.chunks(WIDTH).zip(features.chunks(WIDTH)) {
            prop_assert_eq!(features, &reference.token(token).features[..]);
            prop_assert!(features.iter().filter(|value| **value != 0.0).count() <= k);
        }
    }

    /// Host features under any mask are the dense ones, for rules read as rows and as selections.
    #[test]
    fn sparse_features_match_dense_ones(
        flags in prop::collection::vec(any::<bool>(), 10),
        rule in 0_usize..6,
    ) {
        let module = reference(every_rule()[rule], InputPolicy::default())
            .autoencoder::<Cpu>(DType::F32);
        let input = activation(&tokens(), DType::F32);
        let mask = TokenMask::new(
            Tensor::<Cpu, 1, burn::tensor::Bool>::from_data(
                TensorData::from(flags.as_slice()),
                &Default::default(),
            )
            .reshape([2, 5]),
        );
        let sparse = module.encode_sparse(input.clone(), Some(&mask)).unwrap();
        let dense = module.forward_masked(input, Some(&mask)).unwrap().features;
        prop_assert_eq!(
            values(sparse.to_dense::<Cpu>(&Default::default())),
            values(dense)
        );
        prop_assert_eq!(
            sparse.included_tokens(),
            flags.iter().filter(|flag| **flag).count()
        );
    }

    /// Any mask zeroes exactly the excluded tokens and changes no other.
    #[test]
    fn masks_select_tokens(flags in prop::collection::vec(any::<bool>(), 10)) {
        let module = reference(FeatureActivation::Relu, InputPolicy::default())
            .autoencoder::<Cpu>(DType::F32);
        let input = activation(&tokens(), DType::F32);
        let mask = TokenMask::new(
            Tensor::<Cpu, 1, burn::tensor::Bool>::from_data(
                TensorData::from(flags.as_slice()),
                &Default::default(),
            )
            .reshape([2, 5]),
        );
        let masked = values(
            module
                .forward_masked(input.clone(), Some(&mask))
                .unwrap()
                .reconstruction,
        );
        let full = values(module.forward(input).unwrap().reconstruction);
        for (token, included) in flags.iter().enumerate() {
            for channel in token * WIDTH..(token + 1) * WIDTH {
                let expected = if *included { full[channel] } else { 0.0 };
                prop_assert_eq!(masked[channel], expected);
            }
        }
    }
}
