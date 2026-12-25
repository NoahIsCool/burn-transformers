//! Threshold and ranking rules, their gradients, and their NaN reports.

use super::*;
use crate::dictionary::test_support::{Cpu, matrix, sorted, tensor, upload, values};

/// Pre-activations below, at, just above, and far above a threshold of one half.
const AROUND_THRESHOLD: [f64; 5] = [-1.0, 0.25, 0.5, 0.500_000_1, 2.0];

/// The threshold itself does not fire, and the value above it passes unchanged.
#[test]
fn jump_relu_is_strict_at_its_threshold() {
    let h = tensor::<Cpu, 2>(&AROUND_THRESHOLD, [1, 5], DType::F32);
    let threshold = tensor::<Cpu, 1>(&[0.5], [1], DType::F32);
    let features = values(jump_relu(h.clone(), threshold.clone(), None));
    assert_eq!(features[..3], [0.0; 3]);
    assert!(features[3] > 0.5 && features[4] == 2.0);
    // A threshold below zero still rectifies.
    let negative = tensor::<Cpu, 1>(&[-3.0], [1], DType::F32);
    assert_eq!(values(jump_relu(h.clone(), negative, None))[0], 0.0);
    assert_eq!(values(jump_relu_count(h, threshold, 0.1)), [2.0]);
}

/// Rectification and thresholds pass NaN and infinity on instead of hiding them as zero.
#[test]
fn invalid_values_stay_visible() {
    for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
        let h = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 2.0];
        let h = tensor::<Cpu, 2>(&h, [1, 5], dtype);
        let threshold = |value| tensor::<Cpu, 1>(&[value], [1], dtype);
        for features in [
            rectify(h.clone()),
            jump_relu(h.clone(), threshold(0.5), None),
            jump_relu(h.clone(), threshold(-0.5), Some(0.1)),
        ] {
            assert_eq!(features.dtype(), dtype);
            let features = values(features);
            assert!(features[0].is_nan(), "{dtype:?}: {features:?}");
            assert_eq!(features[1..], [f64::INFINITY, 0.0, 0.0, 2.0], "{dtype:?}");
        }
    }
}

/// One threshold per feature applies to its own column.
#[test]
fn jump_relu_thresholds_are_per_feature() {
    let h = tensor::<Cpu, 2>(&[1.0, 1.0, 1.0, 3.0, 3.0, 3.0], [2, 3], DType::F32);
    let threshold = tensor::<Cpu, 1>(&[0.0, 1.0, 5.0], [3], DType::F32);
    assert_eq!(
        values(jump_relu(h, threshold, Some(0.05))),
        [1.0, 0.0, 0.0, 3.0, 3.0, 0.0]
    );
}

/// Selected positions and values equal a complete sort for each storage dtype.
#[test]
fn ranking_matches_a_sort_in_every_float_dtype() {
    for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
        let h = upload::<Cpu>(&matrix(11, 7, 12), dtype);
        // Compare in the rounded values the implementation sees.
        let rounded = values(h.clone());
        let selection = rank_features(h, Ranking::Largest(4), 0).unwrap();
        assert_eq!(selection.values.dtype(), dtype);
        let indices = selection
            .indices
            .clone()
            .into_data()
            .iter::<i64>()
            .map(|index| index as usize)
            .collect::<Vec<_>>();
        let dense = values(selection.to_dense(12));
        for (token, row) in rounded.chunks(12).enumerate() {
            let expected = sorted(row, 0..12, 4);
            assert_eq!(indices[token * 4..token * 4 + 4], expected[..]);
            for (feature, value) in row.iter().enumerate() {
                let kept = if expected.contains(&feature) {
                    value.max(0.0)
                } else {
                    0.0
                };
                assert_eq!(dense[token * 12 + feature], kept);
            }
        }
    }
}

/// A NaN pre-activation is reported with its token and feature.
#[test]
fn ranking_reports_nan_positions() {
    let mut h = vec![0.5; 8];
    h[6] = f64::NAN;
    let h = tensor::<Cpu, 2>(&h, [2, 4], DType::F32);
    for ranking in [Ranking::Largest(2), Ranking::PerGroup(2)] {
        // These rows are a chunk that starts at token 40.
        let error = rank_features(h.clone(), ranking, 40)
            .unwrap_err()
            .to_string();
        assert!(error.contains("feature 2 of flattened token 41"), "{error}");
    }
    let error = batch_top_k(h, 3).unwrap_err().to_string();
    assert!(error.contains("feature 2 of flattened token 1"), "{error}");
}

/// Batch selection keeps the largest values wherever they are and reports the smallest one.
#[test]
fn batch_selection_crosses_tokens() {
    let h = tensor::<Cpu, 2>(&[5.0, 4.0, 3.0, 1.0, -1.0, 2.0], [2, 3], DType::F32);
    let (features, smallest) = batch_top_k(h.clone(), 4).unwrap();
    assert_eq!(values(features), [5.0, 4.0, 3.0, 0.0, 0.0, 2.0]);
    assert_eq!(values(smallest.unwrap()), [2.0]);
    let (features, smallest) = batch_top_k(h * -0.0, 4).unwrap();
    assert_eq!(values(features), [0.0; 6]);
    assert!(smallest.is_none());
}

/// Positions beyond 32-bit integers are refused instead of wrapping.
#[test]
fn oversized_positions_are_refused() {
    let error = indices_tensor::<Cpu, 1>(vec![usize::MAX], [1], &Default::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("32-bit"), "{error}");
}

#[cfg(feature = "autodiff")]
mod gradients {
    //! Straight-through and exact gradients against the documented formulas.

    use burn::backend::Autodiff;

    use super::*;
    use crate::dictionary::test_support::assert_close;

    /// Differentiable F32 backend.
    type Ad = Autodiff<Cpu>;

    /// Threshold used by the kernel tests.
    const THETA: f64 = 0.5;
    /// Kernel width, so that the kernel covers `0.3 < h < 0.7`.
    const BANDWIDTH: f64 = 0.4;
    /// Pre-activations left of, inside, and right of the kernel.
    const VALUES: [f64; 5] = [0.29, 0.4, 0.6, 0.71, 3.0];

    /// Output cotangents that differ per element.
    const COTANGENT: [f64; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];

    /// The threshold receives `−(θ/ε) Σ K g`, the input `[h > θ] g`, and the value stays exact.
    #[test]
    fn jump_relu_gradients_follow_the_kernel() {
        let h = tensor::<Ad, 2>(&VALUES, [1, 5], DType::F32).require_grad();
        let threshold = tensor::<Ad, 1>(&[THETA], [1], DType::F32).require_grad();
        let features = jump_relu(h.clone(), threshold.clone(), Some(BANDWIDTH));
        assert_eq!(
            values(features.clone()),
            values(jump_relu(h.clone(), threshold.clone(), None)),
            "the gradient term changes no value"
        );
        let cotangent = tensor(&COTANGENT, [1, 5], DType::F32);
        let gradients = (features * cotangent).sum().backward();
        assert_eq!(
            values(h.grad(&gradients).unwrap()),
            [0.0, 0.0, 3.0, 4.0, 5.0]
        );
        let expected = -(THETA / BANDWIDTH) * (2.0 + 3.0);
        assert_close(
            &values(threshold.grad(&gradients).unwrap()),
            &[expected],
            1e-5,
        );
    }

    /// Without a bandwidth, or with a frozen threshold, no threshold gradient exists.
    #[test]
    fn constant_thresholds_receive_no_gradient() {
        for (bandwidth, trainable) in [(None, true), (Some(BANDWIDTH), false)] {
            let h = tensor::<Ad, 2>(&VALUES, [1, 5], DType::F32).require_grad();
            let threshold = tensor::<Ad, 1>(&[THETA], [1], DType::F32).set_require_grad(trainable);
            let gradients = jump_relu(h, threshold.clone(), bandwidth).sum().backward();
            assert!(threshold.grad(&gradients).is_none());
        }
    }

    /// The count's threshold gradient is `−(1/ε) Σ K g`, and the input receives none.
    #[test]
    fn count_gradients_follow_the_kernel() {
        let h = tensor::<Ad, 2>(&VALUES, [1, 5], DType::F32).require_grad();
        let threshold = tensor::<Ad, 1>(&[THETA; 5], [5], DType::F32).require_grad();
        let count = jump_relu_count(h.clone(), threshold.clone(), BANDWIDTH);
        assert_eq!(values(count.clone()), [3.0]);
        let gradients = (count * 2.0).sum().backward();
        let inside = -2.0 / BANDWIDTH;
        assert_close(
            &values(threshold.grad(&gradients).unwrap()),
            &[0.0, inside, inside, 0.0, 0.0],
            1e-5,
        );
        assert!(h.grad(&gradients).is_none());
    }

    /// Only kept, positive values pass a gradient through a ranking rule.
    #[test]
    fn ranking_passes_gradients_to_kept_values() {
        let h =
            tensor::<Ad, 2>(&[3.0, 1.0, 2.0, -1.0, -3.0, -2.0], [2, 3], DType::F32).require_grad();
        let selection = rank_features(h.clone(), Ranking::Largest(2), 0).unwrap();
        let cotangent = tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3], DType::F32);
        let gradients = (selection.to_dense(3) * cotangent).sum().backward();
        assert_eq!(
            values(h.grad(&gradients).unwrap()),
            [1.0, 0.0, 3.0, 0.0, 0.0, 0.0]
        );
    }

    /// Batch selection passes gradients to the same entries it keeps.
    #[test]
    fn batch_selection_passes_gradients_to_kept_values() {
        let h = tensor::<Ad, 2>(&[3.0, 1.0, 2.0, 4.0], [2, 2], DType::F32).require_grad();
        let (features, smallest) = batch_top_k(h.clone(), 2).unwrap();
        assert_eq!(values(smallest.unwrap()), [3.0]);
        let gradients = (features * 2.0).sum().backward();
        assert_eq!(values(h.grad(&gradients).unwrap()), [2.0, 0.0, 0.0, 2.0]);
    }
}
