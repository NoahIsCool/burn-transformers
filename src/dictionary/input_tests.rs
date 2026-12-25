//! Row flattening, normalization, and mask application against scalar formulas.

use burn::tensor::{TensorData, quantization::QuantScheme};

use super::*;
use crate::dictionary::FeatureActivation;
use crate::dictionary::test_support::{
    Cpu, F32_TOLERANCE, Reference, assert_close, every_policy, matrix, tensor, upload, values,
};

/// Policy with one normalization and nothing else.
fn policy(normalization: InputNormalization) -> InputPolicy {
    InputPolicy {
        normalization,
        ..InputPolicy::default()
    }
}

/// Builds a `[batch, token]` mask from flags.
fn mask<const B: usize, const T: usize>(flags: [[bool; T]; B]) -> TokenMask<Cpu> {
    TokenMask::new(Tensor::from_data(
        TensorData::from(flags),
        &Default::default(),
    ))
}

/// Flattening keeps token order and restores the same tensor.
#[test]
fn flattening_and_restoring_are_inverse() {
    let source = tensor::<Cpu, 3>(&matrix(1, 6, 4).concat(), [2, 3, 4], DType::F32);
    let (grid, rows) = TokenGrid::flatten("x", source.clone(), 4, DType::F32).unwrap();
    assert_eq!((grid.batch, grid.tokens, grid.rows()), (2, 3, 6));
    assert_eq!(rows.dims(), [6, 4]);
    assert_eq!(values(grid.restore(rows)), values(source));
}

/// Empty activations and other channel counts are refused with the tensor's name.
#[test]
fn unsuitable_activations_are_refused() {
    let device = Default::default();
    for shape in [[0, 3, 4], [2, 0, 4], [2, 3, 5]] {
        let error = TokenGrid::flatten(
            "dictionary.input",
            Tensor::<Cpu, 3>::zeros(shape, &device),
            4,
            DType::F32,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("dictionary.input"), "{error}");
        assert!(
            error.contains("[nonzero batch, nonzero token, 4]"),
            "{error}"
        );
    }
}

/// A quantized activation is refused with its dtype instead of being expanded silently.
#[test]
fn quantized_activations_are_refused() {
    let packed = tensor::<Cpu, 3>(&matrix(2, 6, 4).concat(), [2, 3, 4], DType::F32)
        .quantize_dynamic(&QuantScheme::default());
    let error = TokenGrid::flatten("dictionary.input", packed, 4, DType::F32).unwrap_err();
    assert!(matches!(error, Error::BackendCapability(_)), "{error}");
    let error = error.to_string();
    assert!(error.contains("dictionary.input must be a floating activation"));
    assert!(error.contains("QFloat"), "{error}");
}

/// Normalized rows and their statistics match the scalar formulas for every policy.
#[test]
fn normalization_matches_the_formulas() {
    let rows = matrix(3, 5, 4);
    for policy in every_policy() {
        let reference = Reference::new(9, [4, 8, 4], FeatureActivation::Relu, policy);
        let (normalized, scale) = normalize_rows(upload::<Cpu>(&rows, DType::F32), policy);
        let grid = TokenGrid {
            batch: 1,
            tokens: 5,
        };
        let restored = scale.denormalize(normalized.clone());
        let scale = scale.into_tokens(grid);
        let expected = rows
            .iter()
            .map(|row| reference.token(row))
            .collect::<Vec<_>>();
        if let Some(scale) = scale.scale() {
            let expected = expected.iter().map(|token| token.scale).collect::<Vec<_>>();
            assert_close(&values(scale.clone()), &expected, F32_TOLERANCE);
        }
        if let Some(offset) = scale.offset() {
            let expected = expected
                .iter()
                .map(|token| token.offset)
                .collect::<Vec<_>>();
            assert_close(&values(offset.clone()), &expected, F32_TOLERANCE);
        }
        assert_eq!(
            scale.scale().is_some() || scale.offset().is_some(),
            policy.uses_token_statistics()
        );
        // The LayerNorm denominator has an extra 1e-5, so the round trip is
        // only that close.
        assert_close(&values(restored), &rows.concat(), 5e-5);
    }
}

/// Constant-norm rows have length `√d`; layer-normalized rows have mean zero and variance one.
#[test]
fn normalized_rows_have_the_documented_moments() {
    let rows = upload::<Cpu>(&matrix(5, 3, 6), DType::F32);
    let (constant, _) = normalize_rows(rows.clone(), policy(InputNormalization::ConstantNorm));
    for row in values(constant).chunks(6) {
        let square = row.iter().map(|x| x * x).sum::<f64>();
        assert!((square - 6.0).abs() < 1e-5, "{square}");
    }
    let (layer, _) = normalize_rows(rows, policy(InputNormalization::LayerNorm));
    for row in values(layer).chunks(6) {
        let mean = row.iter().sum::<f64>() / 6.0;
        let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 5.0;
        assert!(mean.abs() < 1e-6 && (variance - 1.0).abs() < 1e-4);
    }
}

/// A zero token normalizes to zero and is restored to zero.
#[test]
fn zero_tokens_stay_zero() {
    for normalization in [
        InputNormalization::ConstantNorm,
        InputNormalization::LayerNorm,
    ] {
        let rows = Tensor::<Cpu, 2>::zeros([2, 4], &Default::default());
        let (normalized, scale) = normalize_rows(rows, policy(normalization));
        assert_eq!(values(normalized.clone()), [0.0; 8]);
        assert_eq!(values(scale.denormalize(normalized)), [0.0; 8]);
    }
}

/// Large F16 rows keep a finite norm because the sum of squares runs in F32.
#[test]
fn half_precision_statistics_do_not_overflow() {
    // Four channels of 300 have a squared norm of 360,000, above F16's 65,504.
    let rows = tensor::<Cpu, 2>(&[300.0; 4], [1, 4], DType::F16);
    let (normalized, scale) = normalize_rows(rows, policy(InputNormalization::ConstantNorm));
    assert_eq!(normalized.dtype(), DType::F16);
    assert_eq!(values(normalized.clone()), [1.0; 4]);
    assert_eq!(values(scale.denormalize(normalized)), [300.0; 4]);
}

/// Excluded rows become zero even when they hold NaN.
#[test]
fn masks_zero_excluded_rows() {
    let grid = TokenGrid {
        batch: 1,
        tokens: 3,
    };
    let rows = tensor::<Cpu, 2>(
        &[1.0, 2.0, f64::NAN, f64::INFINITY, 5.0, 6.0],
        [3, 2],
        DType::F32,
    );
    let mask = mask([[true, false, true]]);
    let zeroed = zero_excluded_rows(rows.clone(), Some(&mask), grid).unwrap();
    assert_eq!(values(zeroed), [1.0, 2.0, 0.0, 0.0, 5.0, 6.0]);
    assert_eq!(
        read_included(Some(&mask), grid).unwrap(),
        [true, false, true]
    );
    assert_eq!(read_included::<Cpu>(None, grid).unwrap(), [true; 3]);
    let kept = zero_excluded_rows(rows, None, grid).unwrap();
    assert!(values(kept)[2].is_nan(), "no mask leaves rows unchanged");
}

/// A mask of other extents is a shape error for tensor and host use.
#[test]
fn masks_must_cover_the_activation() {
    let grid = TokenGrid {
        batch: 1,
        tokens: 2,
    };
    let mask = mask([[true, false, true]]);
    let rows = Tensor::<Cpu, 2>::zeros([2, 2], &Default::default());
    for error in [
        zero_excluded_rows(rows, Some(&mask), grid).unwrap_err(),
        read_included(Some(&mask), grid).unwrap_err(),
    ] {
        assert!(
            error.to_string().contains("dictionary.token_mask"),
            "{error}"
        );
    }
}

/// Token statistics of another activation are refused.
#[test]
fn scales_must_match_the_grid() {
    let scale = TokenScale::<Cpu> {
        scale: Some(Tensor::ones([1, 3, 1], &Default::default())),
        offset: None,
    };
    let grid = |tokens| TokenGrid { batch: 1, tokens };
    RowScale::from_tokens(&scale, grid(3), DType::F32).unwrap();
    let error = RowScale::from_tokens(&scale, grid(2), DType::F32).unwrap_err();
    assert!(
        error.to_string().contains("dictionary.token_scale"),
        "{error}"
    );
}

/// Gradients of a normalized zero (padded) row are finite.
#[cfg(feature = "autodiff")]
#[test]
fn zero_rows_have_finite_gradients() {
    use burn::backend::Autodiff;
    for normalization in [
        InputNormalization::ConstantNorm,
        InputNormalization::LayerNorm,
    ] {
        let rows = tensor::<Autodiff<Cpu>, 2>(&[0.0, 0.0, 0.0, 1.0, 2.0, 4.0], [2, 3], DType::F32)
            .require_grad();
        let (normalized, scale) = normalize_rows(rows.clone(), policy(normalization));
        let weights = tensor(&[1.0, -2.0, 0.5, 0.3, 1.5, -1.0], [2, 3], DType::F32);
        let gradients = (scale.denormalize(normalized.square()) * weights)
            .sum()
            .backward();
        let gradient = values(rows.grad(&gradients).unwrap());
        assert!(
            gradient.iter().all(|value| value.is_finite()),
            "{gradient:?}"
        );
        assert!(gradient[3..].iter().any(|value| *value != 0.0));
    }
}
