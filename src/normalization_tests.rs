//! Normalization tests for formula parity, finite-precision behavior, and configuration validation.

use core::ops::RangeInclusive;

use burn::{
    backend::Flex,
    module::Param,
    tensor::{DType, Tensor, TensorData, Tolerance, backend::Backend, bf16, f16},
};

use super::{
    LayerNormConfig, NormRef, RmsNorm, RmsNormConfig, RmsNormRootMode, scale_free_rms_norm,
};
use crate::{
    generation::SplitMix64,
    intervention::{Axis, Hooks, Layer, Point},
    projection::test_support::matrix,
};

/// Conventional and zero-centered initialization both begin with unit scale.
#[test]
fn initialization_conventions_have_identical_functions() {
    let device = Default::default();
    let ordinary = RmsNormConfig::new(3)
        .init::<Flex>(&device)
        .expect("ordinary norm should initialize");
    let zero_centered = RmsNormConfig::new(3)
        .with_zero_centered(true)
        .init::<Flex>(&device)
        .expect("zero-centered norm should initialize");
    let input = Tensor::<Flex, 2>::from_floats([[1.0, 2.0, 3.0], [2.0, 0.0, -2.0]], &device);

    let ordinary = ordinary.forward(input.clone()).to_data();
    let zero_centered = zero_centered.forward(input).to_data();
    assert_eq!(ordinary, zero_centered);
}

/// Zero vectors remain finite because epsilon bounds the denominator.
#[test]
fn zero_input_has_no_nan() {
    let device = Default::default();
    let norm = RmsNormConfig::new(4)
        .init::<Flex>(&device)
        .expect("norm should initialize");
    let output = norm
        .forward(Tensor::<Flex, 3>::zeros([2, 3, 4], &device))
        .to_data();
    assert_eq!(output, burn::tensor::TensorData::zeros::<f32, _>([2, 3, 4]));
}

/// FP32 checkpoint scales are cast back to an F16 activation's dtype.
#[test]
fn mixed_precision_scale_preserves_activation_dtype() {
    use burn::tensor::DType;

    let device = Default::default();
    let norm = RmsNormConfig::new(4)
        .init::<Flex>(&device)
        .expect("norm should initialize");
    let input = Tensor::<Flex, 2>::ones([2, 4], (&device, DType::F16));
    let output = norm.forward(input);
    assert_eq!(output.dtype(), DType::F16);
}

/// Architectures can round before reduced-precision learned scaling.
#[test]
fn round_before_scale_matches_early_rounding_operation_order() {
    let device = Default::default();
    let mut early = RmsNormConfig::new(3)
        .with_round_before_scale(true)
        .init::<Flex>(&device)
        .unwrap();
    let mut late = RmsNormConfig::new(3).init::<Flex>(&device).unwrap();
    let weight = Tensor::<Flex, 1>::from_floats([0.731, 1.337, -0.419], &device).cast(DType::F16);
    early.weight = Param::from_tensor(weight.clone());
    late.weight = Param::from_tensor(weight.clone());
    let input = Tensor::<Flex, 2>::from_floats([[0.337, 1.719, -2.113]], &device).cast(DType::F16);

    let fp32 = input.clone().cast(DType::F32);
    let rms = (fp32.clone().square().mean_dim(1) + 1e-6).sqrt();
    let expected = (fp32 / rms).cast(DType::F16) * weight.unsqueeze();
    let actual = early.forward(input.clone());
    assert_eq!(actual.to_data(), expected.to_data());
    assert_ne!(actual.to_data(), late.forward(input).to_data());
}

/// Muse inverse-root graphs reproduce adversarial pinned F16 oracle bits.
#[test]
fn muse_inverse_root_modes_match_pinned_f16_oracles() {
    let device = Default::default();
    let input =
        Tensor::<Flex, 2>::from_floats([[0.096_557_62, 2.664_062_5]], &device).cast(DType::F16);

    let power = RmsNormConfig::new(2)
        .with_epsilon(1e-5)
        .with_root_mode(RmsNormRootMode::MultiplyByPower)
        .init::<Flex>(&device)
        .unwrap();
    let divided = RmsNormConfig::new(2)
        .with_epsilon(1e-5)
        .init::<Flex>(&device)
        .unwrap();
    let power_bits = power
        .forward(input.clone())
        .into_data()
        .to_vec::<f16>()
        .unwrap()
        .into_iter()
        .map(f16::to_bits)
        .collect::<Vec<_>>();
    let divided_bits = divided
        .forward(input.clone())
        .into_data()
        .to_vec::<f16>()
        .unwrap()
        .into_iter()
        .map(f16::to_bits)
        .collect::<Vec<_>>();
    assert_eq!(power_bits, [0x2a8f, 0x3da7]);
    assert_eq!(divided_bits, [0x2a8e, 0x3da7]);

    let centered_weight =
        Tensor::<Flex, 1>::from_floats([-0.875, 2.529_296_9], &device).cast(DType::F16);
    let mut reciprocal = RmsNormConfig::new(2)
        .with_epsilon(1e-5)
        .with_zero_centered(true)
        .with_root_mode(RmsNormRootMode::MultiplyByReciprocalSqrt)
        .init::<Flex>(&device)
        .unwrap();
    reciprocal.weight = Param::from_tensor(centered_weight.clone());
    let mut divided_centered = RmsNormConfig::new(2)
        .with_epsilon(1e-5)
        .with_zero_centered(true)
        .init::<Flex>(&device)
        .unwrap();
    divided_centered.weight = Param::from_tensor(centered_weight);
    let reciprocal_bits = reciprocal
        .forward(input.clone())
        .into_data()
        .to_vec::<f16>()
        .unwrap()
        .into_iter()
        .map(f16::to_bits)
        .collect::<Vec<_>>();
    let divided_centered_bits = divided_centered
        .forward(input)
        .into_data()
        .to_vec::<f16>()
        .unwrap()
        .into_iter()
        .map(f16::to_bits)
        .collect::<Vec<_>>();
    assert_eq!(reciprocal_bits, [0x1e8f, 0x44fd]);
    assert_eq!(divided_centered_bits, [0x1e8e, 0x44fd]);
}

/// T5 normalization divides by RMS without subtracting the feature mean.
#[test]
fn t5_scale_only_norm_matches_closed_form() {
    let device = Default::default();
    let mut norm = RmsNormConfig::new(2)
        .with_epsilon(1e-6)
        .init::<Flex>(&device)
        .expect("valid T5 norm");
    norm.weight = Param::from_tensor(Tensor::from_floats([2.0, 0.5], &device));
    let input = Tensor::<Flex, 2>::from_floats([[3.0, 4.0]], &device);
    let denominator = (12.5_f32 + 1e-6).sqrt();
    norm.forward(input).into_data().assert_approx_eq::<f32>(
        &TensorData::from([[6.0 / denominator, 2.0 / denominator]]),
        Tolerance::absolute(1e-6),
    );
}

/// Invalid dimensions fail before an initializer reaches the backend.
#[test]
fn invalid_config_is_rejected() {
    let error = RmsNormConfig::new(0)
        .validate()
        .expect_err("zero width must fail");
    assert!(error.to_string().contains("rms_norm.size"));

    // Non-finite, zero, and negative epsilons can make the denominator
    // sqrt(mean(x^2) + eps) zero, NaN, or infinite.
    for epsilon in [f64::NAN, f64::INFINITY, 0.0, -1e-6] {
        let error = RmsNormConfig::new(4)
            .with_epsilon(epsilon)
            .validate()
            .expect_err("invalid epsilon must fail");
        assert!(
            matches!(&error, crate::Error::Configuration { field, reason }
                if field == "rms_norm.epsilon" && reason == "must be finite and greater than zero"),
            "{epsilon}: {error:?}"
        );
    }
    assert!(
        RmsNormConfig::new(4)
            .with_epsilon(f64::MIN_POSITIVE)
            .validate()
            .is_ok()
    );
}

/// Scale-free normalization equals a unit-scale RmsNorm and the closed form, in every root graph.
#[test]
fn scale_free_rms_norm_matches_unit_scale_norm_and_closed_form() {
    let device = Default::default();
    let input = Tensor::<Flex, 2>::from_floats([[3.0, -4.0, 0.0], [1.0, 1.0, 1.0]], &device);
    for root_mode in [
        RmsNormRootMode::DivideBySqrt,
        RmsNormRootMode::MultiplyByPower,
        RmsNormRootMode::MultiplyByReciprocalSqrt,
    ] {
        let unit = RmsNormConfig::new(3)
            .with_epsilon(1e-6)
            .with_root_mode(root_mode)
            .init::<Flex>(&device)
            .unwrap()
            .forward(input.clone());
        let scale_free = scale_free_rms_norm(input.clone(), 1e-6, root_mode).unwrap();
        assert_eq!(scale_free.clone().into_data(), unit.into_data());
        let rms = (25.0_f32 / 3.0 + 1e-6).sqrt();
        scale_free.into_data().assert_approx_eq::<f32>(
            &TensorData::from([[3.0 / rms, -4.0 / rms, 0.0], [1.0, 1.0, 1.0]]),
            Tolerance::absolute(1e-5),
        );
    }
}

/// The power-root graph reproduces the scale-free formula used by Muse-style norms exactly.
#[test]
fn scale_free_power_root_matches_reference_operation_order() {
    let device = Default::default();
    let input =
        Tensor::<Flex, 3>::from_floats([[[0.3, -1.7, 2.9, 0.01]]], &device).cast(DType::F16);
    let reference = {
        let float = input.clone().cast(DType::F32);
        let inverse = (float.clone().square().mean_dim(2) + 1e-6).powf_scalar(-0.5);
        (float * inverse).cast(DType::F16)
    };
    let actual = scale_free_rms_norm(input, 1e-6, RmsNormRootMode::MultiplyByPower).unwrap();
    assert_eq!(actual.dtype(), DType::F16);
    assert_eq!(actual.into_data(), reference.into_data());
}

/// Non-finite and non-positive stabilizers are rejected with context.
#[test]
fn scale_free_rms_norm_rejects_invalid_epsilon() {
    let device = Default::default();
    for epsilon in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let error = scale_free_rms_norm(
            Tensor::<Flex, 1>::ones([2], &device),
            epsilon,
            RmsNormRootMode::DivideBySqrt,
        )
        .unwrap_err();
        assert!(error.to_string().contains("rms_norm.epsilon"));
    }
}

/// Rounds an F32 value to a 16-bit float `dtype`, to nearest with ties to even, as PyTorch's casts do.
fn round_half(dtype: DType, value: f32) -> f32 {
    match dtype {
        DType::BF16 => bf16::from_f32(value).to_f32(),
        DType::F16 => f16::from_f32(value).to_f32(),
        other => unreachable!("no 16-bit float {other:?}"),
    }
}

/// Rounds like [`round_half`] after clearing the three lowest F32 bits, as Flex casts where `half` converts in software.
///
/// Burn Flex 0.21 casts F32 to a 16-bit float through F64, and `half`'s
/// software conversion reads only the upper 32 bits of the F64 value, which
/// hold the F32 significand without its three lowest bits. A value one to
/// seven F32 units above a midpoint is then rounded as the midpoint itself.
/// Every BF16 cast takes this path
/// (`flex_bf16_cast_rounds_values_just_above_a_tie_down` in
/// `feed_forward_tests.rs`), and so do F16 casts on a CPU without a
/// conversion instruction (F16C on x86, FP16 on AArch64). Clearing bits moves
/// a value toward zero, so the result is never farther from zero than
/// [`round_half`]'s.
fn round_half_truncated(dtype: DType, value: f32) -> f32 {
    round_half(dtype, f32::from_bits(value.to_bits() & !0b111))
}

/// Clearing the three lowest F32 bits reproduces `half`'s software conversion from F64 around every midpoint of both formats.
///
/// `from_f64_const` runs the software conversion on every CPU, so this checks
/// [`round_half_truncated`] for F16 also where Flex's F16 cast uses an
/// instruction. The values lie `-1`, `0`, `1`, `7`, and `8` F32 units from
/// the midpoint of each pair of adjacent 16-bit values, subnormal ones
/// included. Midpoints that are subnormal in F32 are left out: F64 stores
/// them normalized, so other bits are lost there. A correct conversion
/// ([`round_half`]) differs only at the distances `1` and `7`, and only when
/// the pair's lower value is the even one.
#[test]
fn truncated_rounding_is_the_software_conversion_from_f64() {
    for (dtype, largest) in [
        (DType::BF16, bf16::MAX.to_bits()),
        (DType::F16, f16::MAX.to_bits()),
    ] {
        let widen = |bits: u16| match dtype {
            DType::BF16 => bf16::from_bits(bits).to_f32(),
            _ => f16::from_bits(bits).to_f32(),
        };
        let software = |value: f32| match dtype {
            DType::BF16 => bf16::from_f64_const(f64::from(value)).to_f32(),
            _ => f16::from_f64_const(f64::from(value)).to_f32(),
        };
        for lower in 0..largest {
            let midpoint = widen(lower) / 2.0 + widen(lower + 1) / 2.0;
            if !midpoint.is_normal() {
                continue;
            }
            for distance in [-1_i32, 0, 1, 7, 8] {
                let value = f32::from_bits(midpoint.to_bits().wrapping_add_signed(distance));
                let truncated = round_half_truncated(dtype, value);
                assert_eq!(truncated, software(value), "{dtype:?} {value:e}");
                assert_eq!(
                    truncated != round_half(dtype, value),
                    matches!(distance, 1 | 7) && lower % 2 == 0,
                    "{dtype:?} {value:e} against a correct conversion"
                );
            }
        }
    }
}

/// Returns how many representable values of the 16-bit float `dtype` lie between `a` and `b` (both representable).
///
/// The bit patterns are mapped to a monotone integer line (negative values
/// mirrored below zero), so adjacent values are one apart and `+0` and `-0`
/// coincide.
fn units_apart(dtype: DType, a: f32, b: f32) -> u32 {
    let ordered = |value: f32| -> i32 {
        let bits = i32::from(match dtype {
            DType::BF16 => bf16::from_f32(value).to_bits(),
            _ => f16::from_f32(value).to_bits(),
        });
        if bits & 0x8000 != 0 {
            -(bits & 0x7fff)
        } else {
            bits
        }
    };
    ordered(a).abs_diff(ordered(b))
}

/// Where a half-precision RMSNorm rounds to the activation dtype, and how its weight `w` becomes the scale.
///
/// `v` is the unit-RMS value, computed in F32; `round` rounds to the
/// activation dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Convention {
    /// `round(round(v) * w)`: `round_before_scale`, the Llama family's graph.
    RoundThenScale,
    /// `round(v * w)`: scale in F32 and round once, gpt-oss's graph.
    ScaleThenRound,
    /// `round(v * (1 + w))`: scale in F32 by a zero-centered weight and round once, Gemma's graph.
    ZeroCentered,
}

/// Every [`Convention`].
const CONVENTIONS: [Convention; 3] = [
    Convention::RoundThenScale,
    Convention::ScaleThenRound,
    Convention::ZeroCentered,
];

/// Every inverse-root graph of the crate's RMSNorm.
const ROOT_MODES: [RmsNormRootMode; 3] = [
    RmsNormRootMode::DivideBySqrt,
    RmsNormRootMode::MultiplyByPower,
    RmsNormRootMode::MultiplyByReciprocalSqrt,
];

/// One row of half-precision RMSNorm: what the crate returns for it, and what the reference graph allows.
///
/// Notation: `x` is the row and `n` its width, `w` the weight,
/// `v = x / sqrt(mean(x^2) + epsilon)` the unit-RMS value, and `u = 2^-24` the
/// largest relative error of one rounding to F32.
///
/// The references compute `v` in F32 and round to the activation dtype where
/// [`Convention`] says. They do not fix the order in which F32 adds the `n`
/// squares: PyTorch's and Flex's kernels add in as many lanes as the CPU's
/// vectors hold. The F32 value of `v` therefore differs by a few units between
/// CPUs, and next to a midpoint of two 16-bit values it can round to either.
/// So the reference allows a set of outputs, not one, and
/// [`HalfNorm::intervals`] bounds that set.
struct HalfNorm {
    /// Activation and weight dtype, F16 or BF16.
    dtype: DType,
    /// Where the graph rounds to `dtype`.
    convention: Convention,
    /// The row `x`, exactly representable in `dtype`.
    row: Vec<f32>,
    /// The weight `w`, exactly representable in `dtype`.
    weight: Vec<f32>,
}

impl HalfNorm {
    /// Stabilizer of every norm here, the default of [`RmsNormConfig::new`].
    const EPSILON: f64 = 1e-6;

    /// Rounds a row and a weight of the same width to `dtype`.
    fn new(dtype: DType, convention: Convention, row: &[f32], weight: &[f32]) -> Self {
        assert_eq!(row.len(), weight.len());
        let round = |values: &[f32]| values.iter().map(|&x| round_half(dtype, x)).collect();
        Self {
            dtype,
            convention,
            row: round(row),
            weight: round(weight),
        }
    }

    /// Draws `width` row entries from `[-30, 30)` and weights from `[-2, 2)`, as the property test does.
    fn random(dtype: DType, convention: Convention, width: usize, stream: &mut SplitMix64) -> Self {
        let mut draw = |bound: f64| -> Vec<f32> {
            (0..width)
                .map(|_| ((2.0 * stream.next_unit_f64() - 1.0) * bound) as f32)
                .collect()
        };
        let (row, weight) = (draw(30.0), draw(2.0));
        Self::new(dtype, convention, &row, &weight)
    }

    /// Evaluates the crate's [`RmsNorm`](super::RmsNorm) on Flex in `dtype` and widens its output to F32.
    fn forward(&self, root_mode: RmsNormRootMode) -> Vec<f32> {
        let device = Default::default();
        let width = self.row.len();
        let mut norm = RmsNormConfig::new(width)
            .with_epsilon(Self::EPSILON)
            .with_round_before_scale(self.convention == Convention::RoundThenScale)
            .with_zero_centered(self.convention == Convention::ZeroCentered)
            .with_root_mode(root_mode)
            .init::<Flex>(&device)
            .unwrap();
        norm.weight = Param::from_tensor(
            Tensor::<Flex, 1>::from_data(TensorData::new(self.weight.clone(), [width]), &device)
                .cast(self.dtype),
        );
        let input =
            Tensor::<Flex, 2>::from_data(TensorData::new(self.row.clone(), [1, width]), &device)
                .cast(self.dtype);
        let output = norm.forward(input);
        assert_eq!(output.dtype(), self.dtype);
        output.cast(DType::F32).into_data().to_vec::<f32>().unwrap()
    }

    /// Evaluates the reference graph with its F32 value `1 + relative` times the exact one, rounded to `dtype` by `cast`.
    ///
    /// The F32 value is the one that the graph casts: `v` for
    /// [`Convention::RoundThenScale`], the scaled `v` otherwise. It is
    /// computed in F64, whose own rounding is negligible next to `u`, and
    /// rounded to F32. The scale `1 + w` is an F32 sum, as in the references
    /// and the crate. The product of the rounded `v` and `w` is exact in F32
    /// (two significands of at most 11 bits) and is rounded correctly: only
    /// tensor casts take the software path of [`round_half_truncated`].
    fn reference(&self, relative: f64, cast: fn(DType, f32) -> f32) -> Vec<f32> {
        let squares = self.row.iter().map(|&x| f64::from(x).powi(2));
        let mean_square = squares.sum::<f64>() / self.row.len() as f64;
        let factor = (1.0 + relative) / (mean_square + Self::EPSILON).sqrt();
        self.row
            .iter()
            .zip(&self.weight)
            .map(|(&x, &w)| {
                let unit = f64::from(x) * factor;
                let scaled = |scale: f32| cast(self.dtype, (unit * f64::from(scale)) as f32);
                match self.convention {
                    Convention::RoundThenScale => {
                        round_half(self.dtype, cast(self.dtype, unit as f32) * w)
                    }
                    Convention::ScaleThenRound => scaled(w),
                    Convention::ZeroCentered => scaled(1.0 + w),
                }
            })
            .collect()
    }

    /// Bounds the relative error of the F32 value that the graph casts to `dtype`: `gamma = (n / 2 + 8) u`.
    ///
    /// Every correctly rounded F32 operation multiplies its exact result by a
    /// factor within `u` of one. Following `normalize_f32`:
    ///
    /// - The squares are exact: a 16-bit float has at most 11 significant
    ///   bits, its square at most 22, and F32 holds 24.
    /// - In a sum of `n` numbers, each number passes through at most `n - 1`
    ///   additions, whatever the order. The squares are not negative, so the
    ///   relative error of their sum is at most `(n - 1) u`.
    /// - Dividing by `n` and adding epsilon round once each, which gives
    ///   `(n + 1) u`. Rounding epsilon itself to F32 changes that term by at
    ///   most `u`, no more than the mean's own error.
    /// - The square root halves the relative error and rounds once:
    ///   `(n + 1) u / 2 + u`.
    /// - Dividing `x` by the root rounds once. The other root graphs take one
    ///   `u` more: they take the reciprocal and multiply, or raise to `-1/2`
    ///   (within one unit in the last place, `2 u`) and multiply.
    /// - Scaling in F32 rounds once more.
    ///
    /// The total is at most `(n / 2 + 4.5) u`. The remaining `3.5 u` cover the
    /// second-order terms (below `0.4 u` for `n <= 4096`), a mean formed by
    /// multiplying with the rounded `1 / n`, and a less accurate power
    /// function. The bound assumes that no F32 result is subnormal: squares of
    /// nonzero F16 values are at least `2^-48`, and the BF16 rows here are
    /// zero or far above `2^-63`.
    fn relative_error_bound(&self) -> f64 {
        (self.row.len() as f64 / 2.0 + 8.0) * 2.0_f64.powi(-24)
    }

    /// Returns, for every entry, the closed interval of outputs that the reference graph allows.
    ///
    /// Any F32 evaluation casts a value between `1 - gamma` and `1 + gamma`
    /// times the exact one. Rounding, clearing low bits, and multiplying by a
    /// fixed weight keep the order of two values (a negative weight reverses
    /// it), so the graph's outputs at the two ends enclose the outputs of all
    /// evaluations in between. The end nearer zero is cast by
    /// [`round_half_truncated`] and the other one by [`round_half`], so the
    /// interval holds for a truncating cast and for a correct one.
    ///
    /// The two ends give the same output unless a midpoint of two 16-bit
    /// values lies between them, which is rare
    /// (`rms_norm_intervals_are_single_values_for_almost_every_entry`). All
    /// other entries must equal that one output.
    fn intervals(&self) -> Vec<RangeInclusive<f32>> {
        let gamma = self.relative_error_bound();
        let near_zero = self.reference(-gamma, round_half_truncated);
        let far = self.reference(gamma, round_half);
        near_zero
            .into_iter()
            .zip(far)
            .map(|(a, b)| a.min(b)..=a.max(b))
            .collect()
    }

    /// Returns the indices of the entries of `output` that the reference graph does not allow.
    fn misses(&self, output: &[f32]) -> Vec<usize> {
        assert_eq!(output.len(), self.row.len());
        let allowed = self.intervals();
        (0..output.len())
            .filter(|&index| !allowed[index].contains(&output[index]))
            .collect()
    }
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(256))]

    /// Half-precision RMSNorm returns an output that the reference graph allows, for every convention and root graph.
    ///
    /// [`HalfNorm::intervals`] derives the allowed outputs. They leave no
    /// freedom but the F32 rounding errors of the graph itself and Flex's
    /// truncating cast, and they tell the two rounding points apart. A
    /// tolerance of one unit in the last place around the rounded F64 value
    /// does neither: it accepts the wrong rounding point
    /// (`rms_norm_intervals_separate_the_rounding_points`) and rejects correct
    /// outputs, which can lie two units away
    /// (`rms_norm_outputs_of_two_summation_orders_are_allowed_two_units_apart`).
    #[test]
    fn half_precision_rms_norm_follows_the_reference_rounding_points(
        width in 1_usize..96,
        row in proptest::collection::vec(-30.0_f32..30.0, 96),
        weight in proptest::collection::vec(-2.0_f32..2.0, 96),
        dtype in proptest::sample::select(vec![DType::F16, DType::BF16]),
        convention in proptest::sample::select(CONVENTIONS.to_vec()),
        root_mode in proptest::sample::select(ROOT_MODES.to_vec()),
    ) {
        let norm = HalfNorm::new(dtype, convention, &row[..width], &weight[..width]);
        let actual = norm.forward(root_mode);
        for (index, (value, allowed)) in actual.iter().zip(norm.intervals()).enumerate() {
            proptest::prop_assert!(
                allowed.contains(value),
                "{:?} {:?} {:?} entry {} of {}: {} outside {:?}",
                dtype, convention, root_mode, index, width, value, allowed
            );
        }
    }
}

/// Adding three squares in the opposite order moves an F16 output by two units, and both outputs are allowed.
///
/// In the row `[3, 0.2, 1]` the last unit-RMS value lies next to the midpoint
/// of the F16 values `0.54638672` and `0.546875`. Adding the squares from the
/// left puts the F32 value one F32 unit below the midpoint, so it rounds
/// down. Adding them from the right puts it on the midpoint, a tie that rounds
/// up to `0.546875`, the even one of the two. The weight `1.5` turns the one
/// unit between the two rounded values into one and a half, and rounding the
/// products makes that two. (No weight makes it more: the factor `|w|`,
/// counted in units of the product, stays below two.) The F64 value, rounded
/// to F32 and then to F16, agrees with the second order, so a tolerance of one
/// unit around it rejects the first, which is Flex's order for fewer than four
/// entries on every CPU. In CI a random row of 88 entries failed the same way.
#[test]
fn rms_norm_outputs_of_two_summation_orders_are_allowed_two_units_apart() {
    let dtype = DType::F16;
    let norm = HalfNorm::new(
        dtype,
        Convention::RoundThenScale,
        &[3.0, 0.2, 1.0],
        &[1.5; 3],
    );
    let [a, b, c] = [0, 1, 2].map(|index: usize| norm.row[index] * norm.row[index]);
    let units = [(a + b) + c, (c + b) + a]
        .map(|sum| norm.row[2] / (sum / 3.0 + HalfNorm::EPSILON as f32).sqrt());
    let midpoint = (0.546_386_7_f32 + 0.546_875) / 2.0;
    assert_eq!(units, [midpoint.next_down(), midpoint]);
    let outputs = units.map(|unit| round_half(dtype, round_half(dtype, unit) * norm.weight[2]));
    assert_eq!(outputs, [0.819_335_94, 0.820_312_5]);
    assert_eq!(units_apart(dtype, outputs[0], outputs[1]), 2);
    assert_eq!(norm.reference(0.0, round_half)[2], outputs[1]);
    assert_eq!(norm.intervals()[2], outputs[0]..=outputs[1]);
    for root_mode in ROOT_MODES {
        assert!(
            norm.misses(&norm.forward(root_mode)).is_empty(),
            "{root_mode:?}"
        );
    }
}

/// A truncating and a correct BF16 cast of the same F32 value give outputs two units apart, and both are allowed.
///
/// `3 / sqrt((3^2 + 111^2) / 2 + epsilon)` in F32 lies seven units above the
/// midpoint of the BF16 values `0.038085938` and `0.038330078`, so a correct
/// cast rounds it up and Flex's cast ([`round_half_truncated`]) rounds it
/// down. The weight `1.5` turns that one unit into two, as in
/// `rms_norm_outputs_of_two_summation_orders_are_allowed_two_units_apart`.
#[test]
fn rms_norm_outputs_of_both_bf16_casts_are_allowed_two_units_apart() {
    let dtype = DType::BF16;
    let norm = HalfNorm::new(dtype, Convention::RoundThenScale, &[3.0, 111.0], &[1.5; 2]);
    let unit = 3.0 / ((9.0 + 12_321.0) / 2.0 + HalfNorm::EPSILON as f32).sqrt();
    let midpoint = (0.038_085_938_f32 + 0.038_330_078) / 2.0;
    assert_eq!(unit.to_bits() - midpoint.to_bits(), 7);
    let outputs = [round_half_truncated(dtype, unit), round_half(dtype, unit)]
        .map(|unit| round_half(dtype, unit * 1.5));
    assert_eq!(outputs, [0.057_128_906, 0.057_617_188]);
    assert_eq!(units_apart(dtype, outputs[0], outputs[1]), 2);
    assert_eq!(norm.intervals()[0], outputs[0]..=outputs[1]);
    for root_mode in ROOT_MODES {
        assert!(
            norm.misses(&norm.forward(root_mode)).is_empty(),
            "{root_mode:?}"
        );
    }
}

/// The allowed outputs tell rounding before the scale from rounding after it.
///
/// The two conventions round the same product twice or once, so their outputs
/// differ by at most one unit, and a tolerance of one unit accepts either for
/// the other. Here the two conventions' intervals are disjoint for 14 of the
/// 64 entries in F16 and for 10 in BF16. On those entries every output that
/// one convention allows, whatever the CPU's summation order, misses the
/// other's interval.
#[test]
fn rms_norm_intervals_separate_the_rounding_points() {
    for dtype in [DType::F16, DType::BF16] {
        // One row and one weight under both conventions.
        let [before, after] = [Convention::RoundThenScale, Convention::ScaleThenRound]
            .map(|convention| HalfNorm::random(dtype, convention, 64, &mut SplitMix64::new(0)));
        let disjoint = before
            .intervals()
            .iter()
            .zip(after.intervals())
            .filter(|(a, b)| a.end() < b.start() || b.end() < a.start())
            .count();
        assert!(disjoint >= 8, "{dtype:?}: {disjoint} disjoint intervals");
        for (norm, other) in [(&before, &after), (&after, &before)] {
            let output = norm.forward(RmsNormRootMode::DivideBySqrt);
            assert!(norm.misses(&output).is_empty());
            assert!(other.misses(&output).len() >= disjoint, "{dtype:?}");
        }
        let farthest = before
            .reference(0.0, round_half)
            .iter()
            .zip(after.reference(0.0, round_half))
            .map(|(&a, b)| units_apart(dtype, a, b))
            .max();
        assert_eq!(farthest, Some(1), "{dtype:?}");
    }
}

/// The allowed interval is one value for more than 99% of F16 entries and 99.8% of BF16 entries, and never spans more than two units.
///
/// The rows have every width of the property test and entries from the same
/// ranges. Of the 22,800 entries per dtype and convention, `99.3%` to `99.4%`
/// have one allowed value in F16 and `99.9%` in BF16, whose spacing is eight
/// times wider. The intervals come from correctly rounded F64 operations, not
/// from Flex, so these shares are the same on every CPU.
#[test]
fn rms_norm_intervals_are_single_values_for_almost_every_entry() {
    for (dtype, required) in [(DType::F16, 0.99), (DType::BF16, 0.998)] {
        for convention in CONVENTIONS {
            let mut stream = SplitMix64::new(1);
            let spans: Vec<u32> = (0..5 * 95)
                .flat_map(|row| {
                    HalfNorm::random(dtype, convention, 1 + row % 95, &mut stream).intervals()
                })
                .map(|allowed| units_apart(dtype, *allowed.start(), *allowed.end()))
                .collect();
            let single = spans.iter().filter(|&&span| span == 0).count();
            let share = single as f64 / spans.len() as f64;
            assert!(share > required, "{dtype:?} {convention:?}: {share}");
            assert!(spans.iter().all(|&span| span <= 2));
        }
    }
}

/// A norm evaluated in the activation dtype instead of F32 misses the allowed outputs, on long rows and on short ones.
///
/// Summing 4096 unit squares one at a time in BF16 stalls at `256`, where
/// adding one is a tie that rounds back to `256`; the mean square is then
/// `1/16` instead of `1`, and the unit-RMS value `4` instead of `1`, the only
/// allowed output. On rows of four entries no sum stalls, but every operation
/// rounds to the dtype: each entry of these two rows ends up one unit from the
/// only allowed output, where a tolerance of one unit accepts it.
#[test]
fn half_precision_rms_norm_arithmetic_misses_the_bound() {
    // The whole norm in `dtype`, with unit weights and a sum from left to right.
    let evaluate_in_dtype = |norm: &HalfNorm| -> Vec<f32> {
        let round = |value: f32| round_half(norm.dtype, value);
        let squares = norm.row.iter().map(|&x| round(x * x));
        let sum = squares.fold(0.0, |sum, square| round(sum + square));
        let mean_square = round(sum / norm.row.len() as f32);
        let root = round(round(mean_square + round(HalfNorm::EPSILON as f32)).sqrt());
        norm.row.iter().map(|&x| round(x / root)).collect()
    };

    let norm = HalfNorm::new(
        DType::BF16,
        Convention::RoundThenScale,
        &[1.0; 4096],
        &[1.0; 4096],
    );
    assert_eq!(evaluate_in_dtype(&norm), [4.0; 4096]);
    assert_eq!(norm.intervals(), vec![1.0..=1.0; 4096]);
    assert!(
        norm.misses(&norm.forward(RmsNormRootMode::DivideBySqrt))
            .is_empty()
    );

    for (dtype, row) in [
        (DType::F16, [1.0, 1.0, 2.0, 4.0]),
        (DType::BF16, [1.0, 1.0, 1.0, 4.0]),
    ] {
        let norm = HalfNorm::new(dtype, Convention::RoundThenScale, &row, &[1.0; 4]);
        let defect = evaluate_in_dtype(&norm);
        assert_eq!(norm.misses(&defect), [0, 1, 2, 3], "{dtype:?}");
        for (value, allowed) in defect.iter().zip(norm.intervals()) {
            assert_eq!(allowed.start(), allowed.end());
            assert_eq!(units_apart(dtype, *value, *allowed.start()), 1);
        }
        assert!(
            norm.misses(&norm.forward(RmsNormRootMode::DivideBySqrt))
                .is_empty()
        );
    }
}

// ---------------------------------------------------------------------------
// LayerNorm
// ---------------------------------------------------------------------------

/// The crate's LayerNorm is Burn's in every bit, and each loads the other's records.
#[test]
fn layer_norm_equals_the_module_of_burn() {
    use burn::{
        module::Module,
        record::{BinBytesRecorder, FullPrecisionSettings, NamedMpkBytesRecorder, Recorder},
    };

    /// Loads into `target` what `recorder` saved from `source`.
    fn transfer<
        S: Module<Flex>,
        T: Module<Flex>,
        R: Recorder<Flex, RecordArgs = (), LoadArgs = Vec<u8>, RecordOutput = Vec<u8>>,
    >(
        recorder: &R,
        source: S,
        target: T,
    ) -> T {
        let bytes = recorder.record(source.into_record(), ()).unwrap();
        let record = recorder.load(bytes, &Default::default()).unwrap();
        target.load_record(record)
    }

    let device = Default::default();
    for bias in [true, false] {
        let config = burn::nn::LayerNormConfig::new(5)
            .with_epsilon(1.0e-3)
            .with_bias(bias);
        let mut theirs = config.init::<Flex>(&device);
        theirs.gamma = Param::from_tensor(matrix::<Flex>(1, 5, 2.0).reshape([5]));
        if bias {
            theirs.beta = Some(Param::from_tensor(matrix::<Flex>(1, 5, 3.0).reshape([5])));
        }
        let new = || {
            let config = LayerNormConfig::new(5).with_epsilon(1.0e-3);
            config.with_bias(bias).init::<Flex>(&device).unwrap()
        };
        let binary = BinBytesRecorder::<FullPrecisionSettings>::default();
        let named = NamedMpkBytesRecorder::<FullPrecisionSettings>::default();
        for ours in [
            transfer(&binary, theirs.clone(), new()),
            transfer(&named, theirs.clone(), new()),
        ] {
            let back = transfer(&binary, ours.clone(), config.init::<Flex>(&device));
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let cast = |norm: &burn::nn::LayerNorm<Flex>| {
                    let mut norm = norm.clone();
                    norm.gamma = norm.gamma.map(|gamma| gamma.cast(dtype));
                    norm.beta = norm.beta.map(|beta| beta.map(|beta| beta.cast(dtype)));
                    norm.forward(states(dtype)).into_data()
                };
                let expected = cast(&theirs);
                assert_eq!(cast(&back), expected);
                let mut ours = ours.clone();
                ours.gamma = ours.gamma.map(|gamma| gamma.cast(dtype));
                ours.beta = ours.beta.map(|beta| beta.map(|beta| beta.cast(dtype)));
                assert_eq!(ours.forward(states(dtype)).into_data(), expected);
            }
        }
    }
}

/// Channels of three states, exact in F16 and BF16. Two of them have an outlier.
///
/// The residual streams of GPT-2 and OPT look like that. The square of a distance of 2,257
/// or 284 from the mean is infinite in F16.
const OUTLIERS: [[f32; 4]; 3] = [
    [3008.0, -12.5, 0.75, 4.0],
    [-378.0, 3.0, -1.5, 0.125],
    [0.5, 0.25, -0.75, 1.0],
];

/// Scale and bias of the LayerNorm for [`OUTLIERS`], exact in F16 and BF16.
const OUTLIER_NORM: [[f32; 4]; 2] = [[1.5, -0.5, 2.0, 0.75], [0.25, 1.0, -0.5, 0.125]];

/// Normalizes [`OUTLIERS`] in F64 on the host: `(x − μ) γ / sqrt(var(x) + ε) + β`.
fn normalized_outliers() -> Vec<f64> {
    let [gamma, beta] = OUTLIER_NORM;
    let normalize = |state: &[f32; 4]| {
        let mean = state.iter().map(|x| f64::from(*x)).sum::<f64>() / 4.0;
        let centered = state.map(|x| f64::from(x) - mean);
        let deviation = (centered.iter().map(|x| x * x).sum::<f64>() / 4.0 + 1.0e-5).sqrt();
        [0, 1, 2, 3].map(|c| centered[c] / deviation * f64::from(gamma[c]) + f64::from(beta[c]))
    };
    OUTLIERS.iter().flat_map(normalize).collect()
}

/// Checks that half-precision states are normalized in F32, whatever dtype the parameters have.
///
/// Every output is the F64 result rounded once: at most half a unit in the last place away, and
/// one percent of that for the F32 arithmetic. The formula in F16 returns the bias alone for the
/// first two states.
fn assert_half_precision_layer_norms_are_evaluated_in_f32<B: Backend>() {
    let device = B::Device::default();
    let expected = TensorData::new(normalized_outliers(), [1, 3, 4]).convert::<f32>();
    for (dtype, half_unit) in [
        (DType::F16, 2.0_f32.powi(-11)),
        (DType::BF16, 2.0_f32.powi(-8)),
    ] {
        if !B::supports_dtype(&device, dtype) {
            continue;
        }
        let input = Tensor::<B, 2>::from_data(OUTLIERS, (&device, DType::F32));
        let input = input.reshape([1, 3, 4]).cast(dtype);
        for parameters in [dtype, DType::F32] {
            let mut norm = LayerNormConfig::new(4).init::<B>(&device).unwrap();
            let [gamma, beta] = OUTLIER_NORM.map(|values| {
                let values = Tensor::<B, 1>::from_data(values, (&device, DType::F32));
                Param::from_tensor(values.cast(parameters))
            });
            (norm.gamma, norm.beta) = (gamma, Some(beta));
            let output = norm.forward(input.clone());
            assert_eq!(output.dtype(), dtype);
            let output = output.cast(DType::F32).into_data();
            output.assert_approx_eq::<f32>(&expected, Tolerance::relative(1.01 * half_unit));
        }
    }
}

/// An outlier in a half-precision state does not erase the other channels.
#[test]
fn half_precision_layer_norms_are_evaluated_in_f32() {
    assert_half_precision_layer_norms_are_evaluated_in_f32::<Flex>();
}

/// Nor does it where gradients are recorded: there Burn runs its formula on every backend.
///
/// The gradients in F16 are those in F32, rounded.
#[cfg(feature = "autodiff")]
#[test]
fn half_precision_layer_norms_are_differentiated_in_f32() {
    /// Autodiff over the CPU backend.
    type Ad = burn::backend::Autodiff<Flex>;

    /// The gradients of a weighted sum of the output with respect to the input and the scale.
    fn gradients(dtype: DType) -> [Vec<f32>; 2] {
        let device = Default::default();
        let tensor = |values: [f32; 4]| {
            let values = Tensor::<Ad, 1>::from_floats(values, &device);
            Param::from_tensor(values.cast(dtype))
        };
        let mut norm = LayerNormConfig::new(4).init::<Ad>(&device).unwrap();
        (norm.gamma, norm.beta) = (tensor(OUTLIER_NORM[0]), Some(tensor(OUTLIER_NORM[1])));
        let input = Tensor::<Ad, 2>::from_floats(OUTLIERS, &device)
            .cast(dtype)
            .detach()
            .require_grad();
        let weights = matrix::<Ad>(3, 4, 0.7);
        let output = norm.forward(input.clone()).cast(DType::F32);
        let gradients = (output * weights).sum().backward();
        let read = |values: TensorData| values.convert::<f32>().to_vec::<f32>().unwrap();
        [
            read(input.grad(&gradients).unwrap().into_data()),
            read(norm.gamma.val().grad(&gradients).unwrap().into_data()),
        ]
    }

    assert_half_precision_layer_norms_are_evaluated_in_f32::<Ad>();
    let [reference, half] = [DType::F32, DType::F16].map(gradients);
    for (reference, half) in reference.iter().zip(&half) {
        let largest = reference
            .iter()
            .fold(0.0_f32, |largest, x| largest.max(x.abs()));
        assert!(largest > 0.1);
        for (reference, half) in reference.iter().zip(half) {
            // F16 resolves 2⁻¹⁰ of a number and 2⁻²⁴ near zero.
            let allowed = reference.abs() * 2.0_f32.powi(-10) + 2.0_f32.powi(-22);
            assert!(
                (reference - half).abs() <= allowed,
                "{half} is not {reference}"
            );
        }
    }
}

/// Metal runs the formula too, and the fix holds there.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a Metal device"]
fn metal_half_precision_layer_norms_are_evaluated_in_f32() {
    assert_half_precision_layer_norms_are_evaluated_in_f32::<burn::backend::Metal>();
}

/// CUDA runs the formula too, and the fix holds there.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_half_precision_layer_norms_are_evaluated_in_f32() {
    assert_half_precision_layer_norms_are_evaluated_in_f32::<burn::backend::Cuda>();
}

/// CubeCL's CPU backend runs the formula of the GPU backends.
#[cfg(feature = "cpu")]
#[test]
fn cubecl_cpu_half_precision_layer_norms_are_evaluated_in_f32() {
    assert_half_precision_layer_norms_are_evaluated_in_f32::<burn::backend::Cpu>();
}

/// A LayerNorm needs a width and a positive, finite stabilizer.
#[test]
fn layer_norm_configurations_are_validated() {
    assert!(LayerNormConfig::new(1).validate().is_ok());
    let field = |config: LayerNormConfig| match config.init::<Flex>(&Default::default()) {
        Err(crate::Error::Configuration { field, .. }) => field,
        other => panic!("{other:?}"),
    };
    assert_eq!(field(LayerNormConfig::new(0)), "layer_norm.size");
    for epsilon in [0.0, -1.0e-5, f64::NAN, f64::INFINITY] {
        let config = LayerNormConfig::new(5).with_epsilon(epsilon);
        assert_eq!(field(config), "layer_norm.epsilon", "{epsilon}");
    }
}

// ---------------------------------------------------------------------------
// The divisor as an activation
// ---------------------------------------------------------------------------

/// Two rows of three states with five channels, one of them zero.
fn states(dtype: DType) -> Tensor<Flex, 3> {
    let blank = Tensor::zeros([1, 5], &Default::default());
    Tensor::cat(vec![matrix::<Flex>(5, 5, 0.4) * 3.0, blank], 0)
        .reshape([2, 3, 5])
        .cast(dtype)
}

/// An RMSNorm of width five with distinct scales, in `dtype`.
fn scaled_norm(config: RmsNormConfig, dtype: DType) -> RmsNorm<Flex> {
    let mut norm = config.init::<Flex>(&Default::default()).unwrap();
    norm.weight = Param::from_tensor(matrix::<Flex>(1, 5, 2.0).reshape([5]).cast(dtype));
    norm
}

/// Runs one normalization in a scope of its divisor.
fn normalized(
    hooks: &mut Hooks<'_, Flex>,
    normalize: impl FnOnce(&mut Hooks<'_, Flex>) -> crate::Result<Tensor<Flex, 3>>,
) -> Tensor<Flex, 3> {
    let point = divisor_point().info().with_size(Axis::Channel, 1);
    hooks.run(vec![point], normalize).unwrap()
}

/// The point that these tests emit divisors at.
fn divisor_point() -> Point<3> {
    Layer::decoder(0).attention_norm_scale()
}

/// Reads a tensor's numbers as F32.
fn numbers(tensor: Tensor<Flex, 3>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().to_vec().unwrap()
}

/// Every root mode, dtype, and scale convention emits the divisor and computes what it always did.
#[test]
fn captured_divisors_leave_every_bit_of_the_result() {
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for root in [
            RmsNormRootMode::DivideBySqrt,
            RmsNormRootMode::MultiplyByPower,
        ] {
            for zero_centered in [false, true] {
                let config = RmsNormConfig::new(5)
                    .with_root_mode(root)
                    .with_zero_centered(zero_centered);
                let norm = scaled_norm(config, dtype);
                let input = states(dtype);
                let mut hooks = Hooks::new();
                let divisor = hooks.capture(divisor_point());
                let output = normalized(&mut hooks, |hooks| {
                    norm.forward_with_hooks(input.clone(), divisor_point(), hooks)
                });
                assert_eq!(output.into_data(), norm.forward(input.clone()).into_data());
                let divisor = hooks.get(&divisor).unwrap();
                assert_eq!((divisor.dims(), divisor.dtype()), ([2, 3, 1], DType::F32));
                let rows = numbers(input);
                for (row, sigma) in rows.chunks(5).zip(numbers(divisor)) {
                    let square = row
                        .iter()
                        .map(|value| f64::from(value * value))
                        .sum::<f64>();
                    let expected = (square / 5.0 + norm.epsilon).sqrt() as f32;
                    assert!((sigma - expected).abs() <= expected * 1.0e-6);
                }
            }
        }
    }
}

/// A new divisor divides the token by itself; writing the old one back changes nothing.
#[test]
fn an_edited_divisor_takes_the_place_of_the_computed_one() {
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let norm = scaled_norm(RmsNormConfig::new(5), dtype);
        let input = states(dtype);
        let plain = norm.forward(input.clone());
        let mut same = Hooks::new();
        same.edit(divisor_point(), |sigma| sigma + 0.0);
        let output = normalized(&mut same, |hooks| {
            norm.forward_with_hooks(input.clone(), divisor_point(), hooks)
        });
        assert_eq!(output.to_data(), plain.to_data());
        let mut hooks = Hooks::new();
        hooks.edit(divisor_point().token(1), |sigma| sigma * 2.0);
        let output = normalized(&mut hooks, |hooks| {
            norm.forward_with_hooks(input.clone(), divisor_point(), hooks)
        });
        assert_eq!(output.dtype(), dtype);
        for token in 0..3 {
            let of = |tensor: &Tensor<Flex, 3>| tensor.clone().narrow(1, token, 1);
            let expected = if token == 1 {
                of(&plain) / 2.0
            } else {
                of(&plain)
            };
            // Halving is exact, and so are the unedited tokens.
            assert_eq!(of(&output).into_data(), expected.into_data());
        }
    }
}

/// With the divisor held at another input's value the normalization is linear.
#[test]
fn a_held_divisor_makes_the_normalization_linear() {
    let norm = scaled_norm(RmsNormConfig::new(5), DType::F32);
    let [first, second] = [matrix::<Flex>(6, 5, 0.4), matrix::<Flex>(6, 5, 1.9)]
        .map(|states| states.reshape([2, 3, 5]));
    let held = |input: Tensor<Flex, 3>| {
        let mut hooks = Hooks::new();
        hooks.edit(divisor_point(), |sigma| sigma.full_like(1.7));
        normalized(&mut hooks, |hooks| {
            norm.forward_with_hooks(input, divisor_point(), hooks)
        })
    };
    let sum = held(first.clone() + second.clone()).into_data();
    (held(first.clone()) + held(second))
        .into_data()
        .assert_approx_eq::<f32>(&sum, Tolerance::absolute(1.0e-6));
    let scale = norm.weight.val().unsqueeze();
    (first.clone() * scale / 1.7)
        .into_data()
        .assert_approx_eq::<f32>(&held(first).into_data(), Tolerance::absolute(1.0e-6));
}

/// LayerNorm subtracts the mean first and keeps its bias whatever the divisor is.
#[test]
fn layer_norm_divisors_leave_the_mean_and_the_bias_alone() {
    let config = LayerNormConfig::new(5).with_epsilon(1.0e-3);
    let mut norm = config.init::<Flex>(&Default::default()).unwrap();
    norm.gamma = Param::from_tensor(matrix::<Flex>(1, 5, 2.0).reshape([5]));
    let bias = matrix::<Flex>(1, 5, 3.0).reshape::<1, _>([5]);
    norm.beta = Some(Param::from_tensor(bias.clone()));
    let input = states(DType::F32);
    let plain = norm.forward(input.clone());
    let run = |hooks: &mut Hooks<'_, Flex>| {
        normalized(hooks, |hooks| {
            norm.forward_with_hooks(input.clone(), divisor_point(), hooks)
        })
    };
    let mut hooks = Hooks::new();
    let divisor = hooks.capture(divisor_point());
    assert_eq!(run(&mut hooks).into_data(), plain.to_data());
    let divisor = hooks.get(&divisor).unwrap();
    let centered = input.clone() - input.clone().mean_dim(2);
    (centered / divisor * norm.gamma.val().unsqueeze() + bias.clone().unsqueeze())
        .into_data()
        .assert_approx_eq::<f32>(&plain.to_data(), Tolerance::absolute(1.0e-6));
    let mut hooks = Hooks::new();
    hooks.edit(divisor_point().token(0), |sigma| sigma * 4.0);
    let output = run(&mut hooks);
    let shift = bias.unsqueeze::<3>();
    let expected = (plain.clone() - shift.clone()) / 4.0 + shift;
    output
        .clone()
        .narrow(1, 0, 1)
        .into_data()
        .assert_approx_eq::<f32>(
            &expected.narrow(1, 0, 1).into_data(),
            Tolerance::absolute(1.0e-6),
        );
    assert_eq!(
        output.narrow(1, 1, 2).into_data(),
        plain.narrow(1, 1, 2).into_data()
    );
}

/// The shares of the summands of a state add up to its normalization, for both kinds of norm.
#[test]
fn shares_of_the_summands_add_up_to_the_normalized_state() {
    for dtype in [DType::F32, DType::F16] {
        let config = LayerNormConfig::new(5).with_epsilon(1.0e-3);
        let mut layer = config.init::<Flex>(&Default::default()).unwrap();
        layer.gamma = Param::from_tensor(matrix::<Flex>(1, 5, 2.0).reshape([5]).cast(dtype));
        let bias = matrix::<Flex>(1, 5, 3.0).reshape::<1, _>([5]).cast(dtype);
        layer.beta = Some(Param::from_tensor(bias));
        let plain = scaled_norm(RmsNormConfig::new(5), dtype);
        let centered = scaled_norm(RmsNormConfig::new(5).with_zero_centered(true), dtype);
        for norm in [
            NormRef::Rms(&plain),
            NormRef::Rms(&centered),
            NormRef::Layer(&layer),
        ] {
            assert_eq!(norm.width(), 5);
            // Three summands per state, `[batch, summand, token, channel]`.
            let summands = matrix::<Flex>(18, 5, 0.9).reshape([2, 3, 3, 5]).cast(dtype);
            let state = summands.clone().sum_dim(1).squeeze_dim::<3>(1);
            let divisor = norm.divisor(state.clone());
            assert_eq!((divisor.dims(), divisor.dtype()), ([2, 3, 1], DType::F32));
            let shares = norm.share(summands, divisor.unsqueeze_dim(1));
            assert_eq!(shares.dtype(), dtype);
            let mut sum = shares.cast(DType::F32).sum_dim(1).squeeze_dim::<3>(1);
            assert_eq!(norm.bias().is_some(), matches!(norm, NormRef::Layer(_)));
            if let Some(bias) = norm.bias() {
                sum = sum + bias.cast(DType::F32).unsqueeze();
            }
            let expected = norm.forward(state).cast(DType::F32);
            let tolerance = if dtype == DType::F32 { 1.0e-6 } else { 4.0e-3 };
            sum.into_data()
                .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::absolute(tolerance));
        }
    }
}

/// A divisor of zero blanks its token instead of dividing by zero.
#[test]
fn a_divisor_of_zero_gives_a_blank_token() {
    let norm = scaled_norm(RmsNormConfig::new(5), DType::F32);
    let input = states(DType::F32);
    let mut hooks = Hooks::new();
    hooks.edit(divisor_point().token(0), |sigma| sigma.zeros_like());
    let output = normalized(&mut hooks, |hooks| {
        norm.forward_with_hooks(input.clone(), divisor_point(), hooks)
    });
    assert!(
        numbers(output.clone().narrow(1, 0, 1))
            .iter()
            .all(|value| *value == 0.0)
    );
    assert_eq!(
        output.narrow(1, 1, 2).into_data(),
        norm.forward(input).narrow(1, 1, 2).into_data()
    );
}

/// The gradient at a divisor is that of the formula, and it does not cut the path to the input.
#[cfg(feature = "autodiff")]
#[test]
fn divisors_are_differentiable() {
    use burn::backend::Autodiff;
    /// Differentiable backend of this test.
    type Ad = Autodiff<Flex>;
    let mut norm = RmsNormConfig::new(5)
        .init::<Ad>(&Default::default())
        .unwrap();
    norm.weight = Param::from_tensor(matrix::<Ad>(1, 5, 2.0).reshape([5]));
    let input = matrix::<Ad>(6, 5, 0.4).reshape([2, 3, 5]).require_grad();
    let probe = || matrix::<Ad>(6, 5, 7.0).reshape([2, 3, 5]);
    let expected = (norm.forward(input.clone()) * probe()).sum().backward();
    let expected = input.grad(&expected).unwrap();
    let mut hooks = Hooks::new();
    let divisor = hooks.capture_with_grad(divisor_point());
    let output = hooks
        .run(vec![divisor_point().info()], |hooks| {
            norm.forward_with_hooks(input.clone(), divisor_point(), hooks)
        })
        .unwrap();
    let gradients = (output.clone() * probe()).sum().backward();
    let tolerance = Tolerance::<f32>::absolute(1.0e-5);
    input
        .grad(&gradients)
        .unwrap()
        .into_data()
        .assert_approx_eq::<f32>(&expected.into_data(), tolerance);
    // d/dσ Σ probe · x γ / σ = −Σ probe · y / σ.
    let sigma = hooks.get(&divisor).unwrap().inner();
    let by_hand = (output * probe()).inner().sum_dim(2) / sigma * -1.0;
    hooks
        .gradient(&divisor, &gradients)
        .unwrap()
        .into_data()
        .assert_approx_eq::<f32>(&by_hand.into_data(), tolerance);
}
