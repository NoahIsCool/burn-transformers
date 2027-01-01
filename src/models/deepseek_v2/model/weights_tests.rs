//! DeepSeek-V2 parameters against the activations and the logits of a run.

use super::*;
use crate::models::{
    deepseek_v2::model::tests_support::tiny_config,
    shared::weight_conformance::{Anatomy, assert_causal_weights_explain, varied_parameters},
};

/// Deterministic CPU backend.
type TestBackend = burn::backend::Flex<f32, i32>;

/// Builds a small model with a dense and a sparse block.
fn model(q_lora_rank: Option<usize>) -> DeepseekV2ForCausalLm<TestBackend> {
    let mut config = tiny_config();
    config.q_lora_rank = q_lora_rank;
    // Another factor than one, which belongs to the mixture weights.
    config.routed_scaling_factor = 1.5;
    let model = DeepseekV2ForCausalLm::init(config, &Default::default()).unwrap();
    varied_parameters(model, 9)
}

/// Routed and shared experts add up; latent attention has no matrices to compare.
#[test]
fn parameters_explain_every_activation() {
    for q_lora_rank in [None, Some(5)] {
        let model = model(q_lora_rank);
        let mut anatomy = Anatomy::dense(2);
        anatomy.heads = Vec::new();
        (anatomy.mlps, anatomy.experts) = (vec![0], vec![1]);
        anatomy.route = Box::new(|layer, input| {
            let sparse = model.model.layers[layer.index()].sparse_mlp.as_ref();
            let routed = sparse
                .expect("a sparse block")
                .routed
                .forward(input)
                .unwrap();
            (routed.selected_experts, routed.selected_weights)
        });
        assert_causal_weights_explain(&model, &anatomy);
    }
}

/// The checkpoint's two shared experts are one network of twice the width.
#[test]
fn shared_experts_count_as_one() {
    let model = model(None);
    let experts = model.experts(Layer::decoder(1)).unwrap();
    assert_eq!((experts.len(), experts.shared_len()), (4, 1));
    assert_eq!(experts.expert(0).unwrap().neurons(), 6);
    assert_eq!(experts.shared(0).unwrap().neurons(), 12);
}

/// The error says why latent attention has no key and value matrices.
#[test]
fn latent_attention_has_no_matrices() {
    let attention = Layer::decoder(0).self_attention();
    let error = model(None).attention_weights(attention).unwrap_err();
    assert!(matches!(error, crate::Error::BackendCapability(_)));
    assert!(error.to_string().contains("latent attention"), "{error}");
}
