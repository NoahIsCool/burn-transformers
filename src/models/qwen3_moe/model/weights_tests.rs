//! Qwen3-MoE parameters against the activations and the logits of a run.

use burn::backend::Flex;

use super::*;
use crate::models::{
    qwen3_moe::Qwen3MoeConfig,
    shared::weight_conformance::{Anatomy, assert_causal_weights_explain, varied_parameters},
};

/// Deterministic CPU backend.
type TestBackend = Flex<f32, i32>;

/// A dense block before and after one with four experts.
fn model(norm_topk_prob: bool) -> Qwen3MoeForCausalLm<TestBackend> {
    let config = Qwen3MoeConfig {
        vocab_size: 32,
        hidden_size: 8,
        intermediate_size: 12,
        num_hidden_layers: 3,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 32,
        rope_theta: Some(1_000_000.0),
        max_window_layers: 3,
        decoder_sparse_step: 2,
        moe_intermediate_size: 6,
        num_experts: 4,
        num_experts_per_tok: 2,
        norm_topk_prob,
        ..Default::default()
    };
    let model = Qwen3MoeForCausalLm::init(config, &Default::default()).unwrap();
    varied_parameters(model, 8)
}

/// The experts of a sparse block add up to its output, with and without renormalization.
#[test]
fn parameters_explain_every_activation() {
    for renormalize in [true, false] {
        let model = model(renormalize);
        let mut anatomy = Anatomy::dense(3);
        anatomy.query_key_norm = true;
        (anatomy.mlps, anatomy.experts) = (vec![0, 2], vec![1]);
        anatomy.route = Box::new(|layer, input| {
            let experts = model.model.layers[layer.index()].sparse_mlp.as_ref();
            let output = experts.expect("a sparse block").forward(input).unwrap();
            (output.selected_experts, output.selected_weights)
        });
        assert_causal_weights_explain(&model, &anatomy);
    }
}
