//! Qwen3.5 parameters against the activations and the logits of a run.

use burn::backend::Flex;

use super::*;
use crate::models::{
    qwen3_5::{Qwen3_5LayerType, Qwen3_5TextConfig},
    shared::weight_conformance::{Anatomy, assert_causal_weights_explain, varied_parameters},
};

/// Deterministic CPU backend.
type TestBackend = Flex<f32, i32>;

/// One Gated DeltaNet and one gated attention block, with a tied or an independent head.
fn model(tie_word_embeddings: bool) -> Qwen3_5ForCausalLm<TestBackend> {
    let config = Qwen3_5TextConfig {
        vocab_size: 32,
        hidden_size: 8,
        intermediate_size: 16,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 64,
        layer_types: vec![
            Qwen3_5LayerType::LinearAttention,
            Qwen3_5LayerType::FullAttention,
        ],
        linear_key_head_dim: 4,
        linear_value_head_dim: 4,
        linear_num_key_heads: 1,
        linear_num_value_heads: 2,
        linear_conv_kernel_dim: 3,
        partial_rotary_factor: Some(1.0),
        rope_theta: Some(10_000.0),
        mtp_num_hidden_layers: 0,
        tie_word_embeddings,
        ..Default::default()
    };
    let model = Qwen3_5ForCausalLm::init(config, &Default::default()).unwrap();
    varied_parameters(model, 7)
}

/// Full attention has a gate per channel; Gated DeltaNet has no heads with matrices.
#[test]
fn parameters_explain_every_activation() {
    let mut anatomy = Anatomy::dense(2);
    anatomy.heads = vec![1];
    anatomy.query_key_norm = true;
    for tied in [false, true] {
        let model = model(tied);
        assert_eq!(model.lm_head.is_none(), tied);
        assert_causal_weights_explain(&model, &anatomy);
    }
    let attention = Layer::decoder(1).self_attention();
    let weights = model(false).attention_weights(attention).unwrap();
    assert_eq!(weights.gate.expect("a gate").dims(), [2, 8, 4]);
}

/// A recurrent block says what it has instead of heads.
#[test]
fn a_recurrent_block_names_its_mixer() {
    let attention = Layer::decoder(0).self_attention();
    let error = model(false).attention_weights(attention).unwrap_err();
    assert!(error.to_string().contains("Gated DeltaNet"), "{error}");
}
