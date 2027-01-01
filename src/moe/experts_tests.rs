//! Checks of the two halves of every kind of expert.

use burn::{
    backend::Flex,
    module::{Module, ModuleMapper, Param},
    tensor::{DType, Tensor, TensorData, backend::Backend},
};

use super::*;
use crate::{
    architecture::Activation,
    feed_forward::{DenseFeedForwardConfig, GatedFeedForwardConfig},
    models::shared::test_support::deterministic_parameters,
    moe::host::{HostExpert, assert_close},
};

/// Width of the states that the experts read.
const WIDTH: usize = 6;
/// Neurons per expert.
const NEURONS: usize = 9;
/// Rows of the test input.
const ROWS: usize = 5;

/// Returns `[ROWS, WIDTH]` states in a dtype, large enough to reach both clamps of a unit.
fn states(dtype: DType) -> Tensor<Flex, 2> {
    let values = (0..ROWS * WIDTH).map(|index| 3.0 * (1.3 * index as f32).sin());
    let data = TensorData::new(values.collect::<Vec<_>>(), [ROWS, WIDTH]);
    Tensor::<Flex, 2>::from_data(data, &Default::default()).cast(dtype)
}

/// Converts every parameter to one dtype.
struct Cast(
    /// The dtype after the conversion.
    DType,
);

impl<B: Backend> ModuleMapper<B> for Cast {
    /// Casts one parameter.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|tensor| tensor.cast(self.0))
    }
}

/// Draws two gated experts with biases.
fn gated(activation: Activation, dtype: DType) -> Vec<GatedFeedForward<Flex>> {
    let config = GatedFeedForwardConfig::new(WIDTH, NEURONS)
        .with_activation(activation)
        .with_bias(true);
    let experts = (0..2).map(|_| config.init::<Flex>(&Default::default()).unwrap());
    deterministic_parameters(experts.collect::<Vec<_>>(), 11).map(&mut Cast(dtype))
}

/// Draws two experts without a gate.
fn dense(dtype: DType) -> Vec<DenseFeedForward<Flex>> {
    let config = DenseFeedForwardConfig::new(WIDTH, NEURONS)
        .with_activation(Activation::ReluSquared)
        .with_bias(true);
    let experts = (0..2).map(|_| config.init::<Flex>(&Default::default()).unwrap());
    deterministic_parameters(experts.collect::<Vec<_>>(), 12).map(&mut Cast(dtype))
}

/// Asserts that both halves together give every bit of the whole expert.
fn assert_halves_compose(bank: &impl ExpertBank<Flex>, dtype: DType) {
    assert_eq!(bank.count(), 2);
    for expert in 0..bank.count() {
        let whole = bank.run(expert, states(dtype), None).unwrap();
        let neurons = bank.neurons(expert, states(dtype), None).unwrap();
        assert_eq!(neurons.dims(), [ROWS, NEURONS]);
        assert_eq!(neurons.dtype(), dtype);
        let composed = operations::linear(neurons, bank.output_projection(expert)).unwrap();
        assert_eq!(
            composed.into_data(),
            whole.into_data(),
            "{dtype:?}, expert {expert}"
        );
    }
}

/// Asserts that the first half follows the equation of the expert.
fn assert_neurons_match(bank: &impl ExpertBank<Flex>, expected: &[HostExpert]) {
    for (expert, expected) in expected.iter().enumerate() {
        let neurons = bank.neurons(expert, states(DType::F32), None).unwrap();
        let rows = states(DType::F32).into_data().to_vec::<f32>().unwrap();
        for (row, neurons) in rows.chunks(WIDTH).zip(neurons.iter_dim(0)) {
            let input = row.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
            let neurons = neurons.into_data().to_vec::<f32>().unwrap();
            let context = format!("neurons of expert {expert}");
            assert_close(&context, &neurons, &expected.neurons(&input), 1e-6);
        }
    }
}

/// A looked-into expert computes what a whole one does, in full and in half precision.
#[test]
fn both_halves_give_every_bit_of_the_expert() {
    let unit = ClampedSwiGlu::new(1.5)
        .with_alpha(1.702)
        .with_up_offset(1.0);
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        for activation in [Activation::Silu, Activation::GeluTanh, Activation::Relu] {
            let experts = &gated(activation, dtype);
            assert_halves_compose(
                &GatedExperts {
                    experts,
                    unit: None,
                },
                dtype,
            );
        }
        let experts = &gated(Activation::Silu, dtype);
        let unit = Some(&unit);
        assert_halves_compose(&GatedExperts { experts, unit }, dtype);
        assert_halves_compose(&DenseExperts(&dense(dtype)), dtype);
    }
}

/// Neurons are gate times content, the clamped unit of both, or the activated content.
#[test]
fn neurons_follow_their_equations() {
    let experts = &gated(Activation::Silu, DType::F32);
    let unit = ClampedSwiGlu::new(1.5)
        .with_alpha(1.702)
        .with_up_offset(1.0);
    for unit in [None, Some(&unit)] {
        let expected = experts.iter().map(|expert| HostExpert::gated(expert, unit));
        let bank = GatedExperts { experts, unit };
        assert_neurons_match(&bank, &expected.collect::<Vec<_>>());
    }
    let experts = &dense(DType::F32);
    let expected = experts.iter().map(HostExpert::dense).collect::<Vec<_>>();
    assert_neurons_match(&DenseExperts(experts), &expected);
}

/// An invalid unit is the same error from the whole expert and from its first half.
#[test]
fn both_halves_refuse_an_invalid_unit() {
    let experts = &gated(Activation::Silu, DType::F32);
    let unit = Some(&ClampedSwiGlu::new(0.0));
    let bank = GatedExperts { experts, unit };
    let whole = bank
        .run(0, states(DType::F32), None)
        .unwrap_err()
        .to_string();
    let half = bank
        .neurons(0, states(DType::F32), None)
        .unwrap_err()
        .to_string();
    assert!(whole.contains("feed_forward.glu.limit"), "{whole}");
    assert_eq!(half, whole);
}
