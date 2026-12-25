//! GPT-2 parameters against the activations and the logits of a run.

use burn::backend::Flex;

use super::*;
use crate::models::{
    gpt2::Gpt2Config,
    shared::weight_conformance::{Anatomy, assert_causal_weights_explain, varied_parameters},
};

/// Deterministic CPU backend.
type TestBackend = Flex<f32, i32>;

/// Two blocks with three heads and twenty neurons each.
fn model() -> Gpt2ForCausalLm<TestBackend> {
    let config = Gpt2Config {
        vocab_size: 32,
        n_embd: 12,
        n_layer: 2,
        n_head: 3,
        n_positions: 16,
        n_inner: Some(20),
        ..Gpt2Config::default()
    };
    varied_parameters(
        Gpt2ForCausalLm::init(config, &Default::default()).unwrap(),
        13,
    )
}

/// Learned positions, biases everywhere, and LayerNorms, whose mean and bias count too.
#[test]
fn parameters_explain_every_activation() {
    assert_causal_weights_explain(&model(), &Anatomy::dense(2));
}

/// The final LayerNorm's bias is what no part of the residual accounts for.
#[test]
fn the_final_bias_is_the_constant_part() {
    let model = model();
    let readout = model.readout().unwrap();
    let bias = readout.norm().unwrap().bias().expect("a LayerNorm's bias");
    let expected = readout.unembed(bias).unwrap();
    let constant = readout.constant_logits().unwrap().expect("a constant part");
    assert_eq!(constant.dims(), [32]);
    assert_eq!(constant.into_data(), expected.into_data());
}
