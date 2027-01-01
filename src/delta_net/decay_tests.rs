//! Checks of the products of decay factors against loops over their definition.

use burn::{backend::Flex, tensor::TensorData};
use proptest::prelude::*;

use super::*;
use crate::moe::host::Host;

/// CPU backend with F32 activations.
type TestBackend = Flex<f32, i32>;

/// Multiplies `d_{s+1} ... d_t` of the factors of one chunk; zero for `t < s`.
fn product(factors: &[f32], t: usize, s: usize) -> f64 {
    if t < s {
        return 0.0;
    }
    factors[s + 1..=t].iter().map(|&d| f64::from(d)).product()
}

/// Asserts that a product of at most `factors` factors is right up to one rounding each.
fn assert_product(context: &str, actual: f32, expected: f64, factors: usize) {
    let bound = factors as f64 * f64::from(f32::EPSILON) * expected.abs();
    assert!(
        (f64::from(actual) - expected).abs() <= bound,
        "{context}: {actual}, expected {expected}"
    );
}

/// Chooses factors that an edit may set: cuts, no decay, growth, a changed sign, and usual ones.
fn factor() -> impl Strategy<Value = f32> {
    prop_oneof![
        Just(0.0_f32),
        Just(1.0_f32),
        Just(1.5_f32),
        Just(-0.5_f32),
        0.01_f32..1.0,
    ]
}

/// Chooses `[2, heads, chunks, width]` factors with their shape.
fn factors() -> impl Strategy<Value = (Vec<f32>, [usize; 4])> {
    (1_usize..4, 1_usize..4, 1_usize..18).prop_flat_map(|(heads, chunks, width)| {
        let shape = [2, heads, chunks, width];
        let count = shape.iter().product::<usize>();
        (prop::collection::vec(factor(), count), Just(shape))
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Every form equals the product written out, for any width and any factors.
    #[test]
    fn products_follow_their_definition((factors, shape) in factors()) {
        let width = shape[3];
        let tensor = Tensor::<TestBackend, 4>::from_data(
            TensorData::new(factors.clone(), shape),
            &Default::default(),
        );
        let products = ChunkProducts::new(tensor);
        let between = Host::read(products.between);
        let from_start = Host::read(products.from_start);
        let to_end = Host::read(products.to_end);
        for (chunk, factors) in factors.chunks_exact(width).enumerate() {
            let place = [
                chunk / (shape[1] * shape[2]),
                chunk / shape[2] % shape[1],
                chunk % shape[2],
            ];
            for t in 0..width {
                let row = between.at(&[&place[..], &[t]].concat());
                for (s, &actual) in row.iter().enumerate() {
                    assert_product("between", actual, product(factors, t, s), width);
                    // Nothing decays between a token and itself.
                    prop_assert!(s != t || actual == 1.0);
                }
                let expected = f64::from(factors[0]) * product(factors, t, 0);
                assert_product("from start", from_start.at(&place)[t], expected, width);
                let expected = product(factors, width - 1, t);
                assert_product("to end", to_end.at(&place)[t], expected, width);
            }
        }
    }
}

/// The gradient is right where factors are zero, one or several in a chunk.
///
/// The loss is `sum_ts w_ts P[t, s]`. The derivative of a product by one of its factors is
/// the product of the others.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_pass_through_cuts() {
    /// The differentiable test backend.
    type Ad = burn::backend::Autodiff<TestBackend>;
    let device = Default::default();
    for factors in [
        [0.5_f32, 0.9, 0.7, 1.5, 0.3],
        [0.5, 0.9, 0.0, 1.5, 0.3],
        [0.0, 0.9, 0.0, 0.0, -0.3],
    ] {
        let width = factors.len();
        let weight = |t: usize, s: usize| ((3 * t + s) as f32 * 0.7).sin();
        let weights = (0..width * width).map(|index| weight(index / width, index % width));
        let weights = TensorData::new(weights.collect::<Vec<_>>(), [1, 1, 1, width, width]);
        let tensor = Tensor::<Ad, 1>::from_floats(factors, &device).require_grad();
        let products = segment_products(tensor.clone().reshape([1, 1, 1, width]));
        let loss = (products * Tensor::from_data(weights, &device)).sum();
        let gradient = Host::read(tensor.grad(&loss.backward()).unwrap());
        for (u, &actual) in gradient.values.iter().enumerate() {
            let mut expected = 0.0;
            for t in u..width {
                for s in 0..u {
                    let others = (s + 1..=t).filter(|&v| v != u);
                    let others = others.map(|v| f64::from(factors[v])).product::<f64>();
                    expected += f64::from(weight(t, s)) * others;
                }
            }
            assert!(
                (f64::from(actual) - expected).abs() < 1e-6,
                "factor {u} of {factors:?}: {actual}, expected {expected}"
            );
        }
    }
}

/// Added entries leave a state as it is, whichever form the decay has.
#[test]
fn padding_is_the_identity_in_both_forms() {
    let entries = Tensor::<TestBackend, 1>::from_floats([-0.5, -2.0], &Default::default());
    for (decay, own) in [
        (Decay::Logarithm(entries.clone()), entries.clone().exp()),
        (Decay::Factor(entries.clone()), entries),
    ] {
        let padded = decay.map(|entries, identity| {
            let padding = entries.full_like(identity);
            Tensor::cat(vec![entries, padding], 0)
        });
        let expected = Tensor::cat(vec![own.clone(), own.ones_like()], 0);
        assert_eq!(padded.factor().into_data(), expected.into_data());
    }
}
