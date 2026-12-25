//! Low-rank adapter tests: construction checks, evaluation order, and the Burn module contract.

use burn::{
    backend::Flex,
    module::Initializer,
    record::{BinBytesRecorder, FullPrecisionSettings, HalfPrecisionSettings, Recorder},
    tensor::{Tensor, TensorData, Tolerance},
};

use super::{
    super::test_support::{Trace, adapter, floats, matrix, rounded},
    *,
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Construction checks names, scales and factor shapes without drawing lazy factors.
#[test]
fn construction_validates_metadata_and_keeps_factors_lazy() {
    let device = Default::default();
    let factor = |shape: [usize; 2]| Initializer::Ones.init::<B, 2, _>(shape, &device);
    let lazy = LowRank::new("style", factor([6, 2]), factor([2, 5]), 0.5).unwrap();
    assert_eq!(lazy.rank(), 2);
    assert!(lazy.is_active());
    assert!(!lazy.down.is_initialized() && !lazy.up.is_initialized());

    let empty = |rows: usize, columns: usize| {
        let data = TensorData::new(Vec::<f32>::new(), [rows, columns]);
        Param::from_tensor(Tensor::<B, 2>::from_data(data, &device))
    };
    let cases = [
        (
            LowRank::new("", factor([6, 2]), factor([2, 5]), 0.5),
            "invalid configuration at adapter.name",
        ),
        (
            LowRank::new("style", factor([6, 2]), factor([2, 5]), f64::INFINITY),
            "adapter.style.scale: must be finite, found inf",
        ),
        (
            LowRank::new("style", factor([6, 2]), factor([3, 5]), 0.5),
            "adapter.style.up: expected [2, 5], found [3, 5]",
        ),
        (
            LowRank::new("style", empty(6, 0), empty(0, 5), 0.5),
            "adapter.style.down: expected [6, nonzero_rank], found [6, 0]",
        ),
    ];
    for (result, expected) in cases {
        let error = result.unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}

/// A multiplier beyond the range of the activations is an error instead of infinity.
#[test]
fn multipliers_must_fit_the_evaluation_dtype() {
    for (value, dtype, fits) in [
        (65504.0, DType::F16, true),
        (65520.0, DType::F16, false),
        (1e38, DType::BF16, true),
        (3.5e38, DType::BF16, false),
        (3.5e38, DType::F32, false),
        (3.5e38, DType::F64, true),
    ] {
        assert_eq!(stays_finite(value, dtype), fits, "{value} in {dtype:?}");
    }
    let mut style = adapter::<B>("style", [6, 2, 5], 1e300, 1.0);
    let error = style.validate_range(DType::F32).unwrap_err().to_string();
    assert!(error.contains("adapter.style.scale"), "{error}");
    assert!(style.validate_range(DType::F64).is_ok());
    // Two finite numbers may have an infinite product.
    style.strength = 1e300;
    assert!(style.validate_range(DType::F64).is_err());
    style.strength = 1e-300;
    assert!(style.validate_range(DType::F32).is_ok());
}

/// A multiplier that half precision cannot hold is not rounded; only its product is.
#[test]
fn half_precision_multipliers_are_not_rounded() {
    let above_one = 1.0 + 2f64.powi(-10);
    for (value, dtype, exact) in [
        (0.75, DType::BF16, true),
        (above_one, DType::F16, true),
        (above_one, DType::BF16, false),
        (0.1, DType::F16, false),
        (0.1, DType::F32, true),
    ] {
        assert_eq!(stays_exact(value, dtype), exact, "{value} in {dtype:?}");
    }
    let style = adapter::<B>("style", [6, 2, 5], 4.0 / 3.0, 1.0);
    for dtype in [DType::F16, DType::BF16] {
        let inner = matrix::<B>(16, 8, 0.2).cast(dtype);
        let expected: Vec<f32> = floats(inner.clone())
            .into_iter()
            .map(|value| rounded(value * (4.0 / 3.0) as f32, dtype))
            .collect();
        // Burn's product with a number rounds the number first.
        assert_ne!(floats(inner.clone() * (4.0 / 3.0)), expected, "{dtype:?}");
        assert_eq!(floats(style.scaled(inner)), expected, "{dtype:?}");
    }
}

/// The two-product term and the product with the dense update agree; a unit scale adds no step.
#[test]
fn term_equals_the_dense_update() {
    let input = matrix::<B>(3, 6, 2.0);
    let style = adapter::<B>("style", [6, 2, 5], -0.75, 1.0);
    let delta = style.delta(DType::F32);
    assert_eq!(delta.dims(), [6, 5]);
    style
        .term(input.clone())
        .into_data()
        .assert_approx_eq::<f32>(
            &input.clone().matmul(delta).into_data(),
            Tolerance::absolute(1e-5),
        );
    assert_eq!(style.delta(DType::F16).dtype(), DType::F16);

    let unit = LowRank {
        scale: 1.0,
        ..style
    };
    let expected = input
        .clone()
        .matmul(unit.down.val())
        .matmul(unit.up.val())
        .into_data();
    assert_eq!(unit.term(input).into_data(), expected);
}

/// Only the factors are parameters; the display names the adapter instead of its values.
#[test]
fn factors_are_the_only_parameters() {
    let style = adapter::<B>("style", [6, 2, 5], 0.25, 1.0);
    let expected = [
        "enter Struct:LowRank.down".to_owned(),
        format!("rank-2 parameter {}", style.down.id),
        "exit Struct:LowRank.down".to_owned(),
        "enter Struct:LowRank.up".to_owned(),
        format!("rank-2 parameter {}", style.up.id),
        "exit Struct:LowRank.up".to_owned(),
    ];
    assert_eq!(Trace::visit::<B, _>(&style), expected);
    assert_eq!(Trace::map::<B, _>(style.clone()), expected);
    assert_eq!(Module::<B>::num_params(&style), 2 * (6 + 5));
    assert_eq!(
        style.to_string(),
        "LowRank {name: style, rank: 2, scale: 0.25, strength: 1, params: 22}"
    );
}

/// A record restores factors, identities, the exact multipliers and the name into any adapter.
#[test]
fn records_keep_the_multipliers_and_the_name() {
    let device = Default::default();
    let mut saved = adapter::<B>("Stil \u{e4}ndern", [6, 2, 5], 1.0 / 3.0, 1.0);
    saved.strength = 0.7;
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    let bytes = recorder.record(saved.clone().into_record(), ()).unwrap();
    let restored = adapter::<B>("other", [6, 2, 5], 1.0, 9.0)
        .load_record(recorder.load(bytes, &device).unwrap());
    assert_eq!(restored.name, saved.name);
    assert_eq!(restored.scale.to_bits(), saved.scale.to_bits());
    assert_eq!(restored.strength.to_bits(), saved.strength.to_bits());
    assert_eq!(
        (restored.down.id, restored.up.id),
        (saved.down.id, saved.up.id)
    );
    assert_eq!(
        restored.down.val().into_data(),
        saved.down.val().into_data()
    );
    assert_eq!(restored.up.val().into_data(), saved.up.val().into_data());

    // Half precision rounds the factors but not the scale.
    let recorder = BinBytesRecorder::<HalfPrecisionSettings>::default();
    let bytes = recorder.record(saved.clone().into_record(), ()).unwrap();
    let rounded: LowRankRecord<B> = recorder.load(bytes, &device).unwrap();
    assert_ne!(rounded.down.val().into_data(), saved.down.val().into_data());
    assert_eq!(rounded.scale.to_bits(), saved.scale.to_bits());
}

/// Moving between training and inference backends keeps the scale and the name.
#[cfg(feature = "autodiff")]
#[test]
fn backend_changes_keep_the_scale_and_the_name() {
    use burn::backend::Autodiff;
    /// Differentiable CPU backend.
    type Ad = Autodiff<B>;

    let style = adapter::<Ad>("style", [6, 2, 5], 0.25, 1.0);
    let inference: LowRank<B> = style.valid();
    assert_eq!((inference.name.as_str(), inference.scale), ("style", 0.25));
    // Cloning first would drop the trainable flag, as for every Burn 0.21 parameter.
    let training: LowRank<Ad> = inference.train();
    assert_eq!((training.name.as_str(), training.scale), ("style", 0.25));
    assert!(training.down.val().is_require_grad() && training.up.val().is_require_grad());
}
