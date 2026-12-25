//! Expert matrices against the sparse layers they come from.

use burn::{backend::Flex, tensor::Tensor};
use proptest::prelude::*;

use super::*;
use crate::{
    models::shared::test_support::max_gap,
    moe::SparseMoeConfig,
    projection::{
        Projection,
        test_support::{adapter, matrix, plain},
    },
};

/// Deterministic CPU backend.
type Cpu = Flex<f32, i32>;

/// Width of hidden states.
const CHANNELS: usize = 6;
/// Width of the latent space of some experts.
const LATENT: usize = 4;

/// Largest difference between the numbers of two tensors of one shape.
fn gap<const D: usize>(left: Tensor<Cpu, D>, right: Tensor<Cpu, D>) -> f32 {
    assert_eq!(left.dims(), right.dims());
    let values = |tensor: Tensor<Cpu, D>| tensor.into_data().to_vec::<f32>().unwrap();
    max_gap(&values(left), &values(right))
}

/// Projection with matrix entries and biases that depend on `salt`.
fn projection([input, output]: [usize; 2], bias: bool, salt: f32) -> Projection<Cpu> {
    let mut projection = plain([input, output], bias);
    projection.weight = projection.weight.map(|_| matrix(input, output, salt));
    projection
}

/// Evaluates `x W + b` with borrowed operands.
fn affine(
    states: &Tensor<Cpu, 2>,
    matrix: &Tensor<Cpu, 2>,
    bias: &Option<Tensor<Cpu, 1>>,
) -> Tensor<Cpu, 2> {
    let product = states.clone().matmul(matrix.clone());
    match bias {
        Some(bias) => product + bias.clone().unsqueeze(),
        None => product,
    }
}

/// Values of an expert's neurons before any nonlinearity: `(gate, content)`.
fn read(weights: &MlpWeights<Cpu>, states: &Tensor<Cpu, 2>) -> [Tensor<Cpu, 2>; 2] {
    let gate = weights.gate.as_ref().expect("a gated expert");
    [
        affine(states, gate, &weights.gate_bias),
        affine(states, &weights.input, &weights.input_bias),
    ]
}

/// A sparse layer lends its router and all experts in order.
#[test]
fn a_sparse_layer_lends_router_and_experts() {
    let mut config = SparseMoeConfig::new(CHANNELS, 5, 3, 2);
    config.shared_experts = 2;
    let layer = config.init::<Cpu>(&Default::default()).unwrap();
    let experts = ExpertsRef::from(&layer);
    assert_eq!((experts.len(), experts.shared_len()), (3, 2));
    assert!(!experts.is_empty());
    assert_eq!(
        gap(experts.router_matrix().unwrap(), layer.router.weight.val()),
        0.0
    );
    assert!(experts.router_bias().is_none() && experts.output_bias().is_none());
    for (index, expert) in layer.routed.iter().enumerate() {
        let weights = experts.expert(index).unwrap();
        assert_eq!(weights.neurons(), 5);
        assert_eq!(gap(weights.input, expert.up_proj.weight.val()), 0.0);
        assert_eq!(
            gap(weights.gate.unwrap(), expert.gate_proj.weight.val()),
            0.0
        );
        assert_eq!(gap(weights.output, expert.down_proj.weight.val()), 0.0);
    }
    for (index, expert) in layer.shared.iter().enumerate() {
        let weights = experts.shared(index).unwrap();
        assert_eq!(gap(weights.output, expert.down_proj.weight.val()), 0.0);
    }
    for (result, bank) in [(experts.expert(3), "routed"), (experts.shared(2), "shared")] {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::Configuration { .. }));
        assert!(error.to_string().contains(bank), "{error}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// An expert in a latent space reads and writes the same hidden states as its products.
    ///
    /// Every combination of biases, on both projections and on the expert. The bias of the
    /// projection back up is the layer's own, outside of the expert.
    #[test]
    fn latent_experts_are_expressed_in_hidden_states(
        [down_bias, up_bias, expert_bias, adapted] in any::<[bool; 4]>(),
    ) {
        let mut down = projection([CHANNELS, LATENT], down_bias, 0.1);
        let up = projection([LATENT, CHANNELS], up_bias, 0.2);
        if adapted {
            down.adapters.push(adapter("a", [CHANNELS, 2, LATENT], 0.5, 0.3));
        }
        let [content, gate] = [0.4, 0.5].map(|salt| projection([LATENT, 5], expert_bias, salt));
        let output = projection([5, LATENT], expert_bias, 0.6);
        let expert = MlpRef {
            input: (&content).into(),
            gate: Some((&gate).into()),
            output: (&output).into(),
        };
        let router = projection([CHANNELS, 1], true, 0.7);
        let experts = ExpertsRef::new(&router, [expert]).with_latent(&down, &up);
        prop_assert!(experts.router_bias().is_some());
        let states = matrix::<Cpu>(4, CHANNELS, 0.9);
        let weights = experts.expert(0).unwrap();

        // The same through the latent space, step by step.
        let latent = affine(&states, &down.effective_weight().unwrap(), &down_bias.then(|| {
            down.bias.as_ref().unwrap().val()
        }));
        let inside = expert.weights().unwrap();
        for (direct, stepwise) in read(&weights, &states).into_iter().zip(read(&inside, &latent)) {
            prop_assert!(gap(direct, stepwise) < 1e-4);
        }
        let neurons = matrix::<Cpu>(4, 5, 1.1);
        let written = affine(&neurons, &weights.output, &weights.output_bias);
        let latent = affine(&neurons, &inside.output, &inside.output_bias);
        let stepwise = latent.matmul(up.weight.val());
        prop_assert!(gap(written, stepwise) < 1e-4);
        prop_assert_eq!(experts.output_bias().is_some(), up_bias);
        if let Some(bias) = experts.output_bias() {
            prop_assert_eq!(gap(bias, up.bias.as_ref().unwrap().val()), 0.0);
        }
    }
}
