//! Neuron matrices against the MLPs they come from.

use burn::{backend::Flex, tensor::Tensor};

use super::*;
use crate::{
    architecture::Activation,
    checkpoint::quantization::SymmetricQuantization,
    feed_forward::{DenseFeedForwardConfig, GatedFeedForwardConfig, apply_activation},
    models::shared::test_support::max_gap,
    projection::test_support::{adapter, matrix, packed, plain},
};

/// Deterministic CPU backend.
type Cpu = Flex<f32, i32>;

/// Largest difference between the numbers of two matrices of one shape.
fn gap<const D: usize>(left: Tensor<Cpu, D>, right: Tensor<Cpu, D>) -> f32 {
    assert_eq!(left.dims(), right.dims());
    let values = |tensor: Tensor<Cpu, D>| {
        let data = tensor.into_data().convert::<f32>();
        data.to_vec::<f32>().unwrap()
    };
    max_gap(&values(left), &values(right))
}

/// Gated MLP with distinct matrices of width `channels` and `neurons`.
fn gated(channels: usize, neurons: usize, bias: bool) -> GatedFeedForward<Cpu> {
    let config = GatedFeedForwardConfig::new(channels, neurons);
    let mut mlp = config.init(&Default::default()).unwrap();
    mlp.gate_proj = plain([channels, neurons], bias);
    mlp.up_proj = plain([channels, neurons], bias);
    mlp.up_proj.weight = mlp.up_proj.weight.map(|matrix| matrix * 0.5 + 0.1);
    mlp.down_proj = plain([neurons, channels], bias);
    mlp
}

/// Evaluates the documented sum over neurons.
fn evaluate(
    weights: &MlpWeights<Cpu>,
    input: Tensor<Cpu, 2>,
    activation: Activation,
) -> Tensor<Cpu, 2> {
    let affine = |matrix: &Tensor<Cpu, 2>, bias: &Option<Tensor<Cpu, 1>>, state: Tensor<Cpu, 2>| {
        let product = state.matmul(matrix.clone());
        match bias {
            Some(bias) => product + bias.clone().unsqueeze(),
            None => product,
        }
    };
    let content = affine(&weights.input, &weights.input_bias, input.clone());
    let neurons = match &weights.gate {
        Some(gate) => {
            apply_activation(affine(gate, &weights.gate_bias, input), activation) * content
        }
        None => apply_activation(content, activation),
    };
    affine(&weights.output, &weights.output_bias, neurons)
}

/// Gated and ungated MLPs, with and without biases, are the documented sum over neurons.
#[test]
fn neurons_add_up_to_the_mlp() {
    for bias in [false, true] {
        let input = matrix::<Cpu>(5, 6, 0.8);
        let mlp = gated(6, 10, bias);
        let weights = mlp.weights().unwrap();
        assert_eq!(weights.neurons(), 10);
        assert_eq!(weights.gate_bias.is_some(), bias);
        let expected = mlp.forward(input.clone()).unwrap();
        assert!(gap(evaluate(&weights, input.clone(), mlp.activation), expected) < 1e-5);

        let config = DenseFeedForwardConfig::new(6, 10).with_activation(Activation::Gelu);
        let mut mlp = config.init::<Cpu>(&Default::default()).unwrap();
        mlp.up_proj = plain([6, 10], bias);
        mlp.down_proj = plain([10, 6], bias);
        let weights = mlp.weights().unwrap();
        assert!(weights.gate.is_none() && weights.gate_bias.is_none());
        let expected = mlp.forward(input.clone()).unwrap();
        assert!(gap(evaluate(&weights, input, mlp.activation), expected) < 1e-5);
    }
}

/// An attached adapter changes the matrices like it changes the output.
#[test]
fn adapters_are_part_of_the_matrices() {
    let mut mlp = gated(6, 10, false);
    let input = matrix::<Cpu>(5, 6, 0.8);
    let before = mlp.forward(input.clone()).unwrap();
    mlp.gate_proj
        .adapters
        .push(adapter("a", [6, 2, 10], 0.5, 0.1));
    mlp.up_proj
        .adapters
        .push(adapter("a", [6, 2, 10], 0.7, 0.2));
    mlp.down_proj
        .adapters
        .push(adapter("a", [10, 2, 6], 0.9, 0.3));
    let after = mlp.forward(input.clone()).unwrap();
    assert!(gap(before, after.clone()) > 0.1);
    let weights = mlp.weights().unwrap();
    assert!(gap(evaluate(&weights, input, mlp.activation), after) < 1e-4);
}

/// Packed matrices are unpacked to the dtype of a dense one, or to F32.
#[test]
fn packed_matrices_are_unpacked() {
    let scheme = SymmetricQuantization::Q8;
    let mut mlp = gated(32, 64, false);
    mlp.up_proj = packed([32, 64], scheme, 0.1);
    mlp.gate_proj = packed([32, 64], scheme, 0.2);
    mlp.down_proj = packed([64, 32], scheme, 0.3);
    let weights = mlp.weights().unwrap();
    assert_eq!(weights.input.dtype(), DType::F32);
    assert_eq!(
        gap(weights.input, mlp.up_proj.weight.val().dequantize()),
        0.0
    );
    assert_eq!(
        gap(weights.output, mlp.down_proj.weight.val().dequantize()),
        0.0
    );

    mlp.down_proj = plain([64, 32], false);
    mlp.down_proj.weight = mlp.down_proj.weight.map(|matrix| matrix.cast(DType::F16));
    let weights = mlp.weights().unwrap();
    let gate = weights.gate.expect("a gate");
    for dtype in [weights.input.dtype(), gate.dtype(), weights.output.dtype()] {
        assert_eq!(dtype, DType::F16);
    }
}

/// An autodiff backend cannot unpack a matrix and says so.
#[cfg(feature = "autodiff")]
#[test]
fn packed_matrices_are_refused_on_an_autodiff_backend() {
    use crate::projection::test_support::packed_on_autodiff;

    let mlp = MlpRef {
        input: (&packed_on_autodiff([32, 64])).into(),
        gate: None,
        output: (&packed_on_autodiff([64, 32])).into(),
    }
    .weights();
    let error = mlp.unwrap_err();
    assert!(
        matches!(error, crate::Error::BackendCapability(_)),
        "{error}"
    );
}
