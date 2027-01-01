//! Muse Glimmer parameters against the activations and the logits of a run.

use burn::backend::Flex;

use super::*;
use crate::models::{
    muse_glimmer::MuseGlimmerTextConfig,
    shared::weight_conformance::{Anatomy, assert_causal_weights_explain, varied_parameters},
};

/// Deterministic CPU backend.
type TestBackend = Flex<f32, i32>;

/// Two blocks, with a tied or an independent head.
fn model(tie_word_embeddings: bool) -> MuseGlimmerForCausalLm<TestBackend> {
    let config = MuseGlimmerTextConfig {
        vocab_size: 32,
        hidden_size: 8,
        intermediate_size: 12,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        max_position_embeddings: 32,
        sliding_window: Some(3),
        bos_token_id: None,
        eos_token_id: None,
        tie_word_embeddings,
        ..Default::default()
    };
    let model = MuseGlimmerForCausalLm::init(config, &Default::default()).unwrap();
    varied_parameters(model, 12)
}

/// The normalized embedding, gated heads, four norms per block, the multiplier, and the cap.
#[test]
fn parameters_explain_every_activation() {
    let mut anatomy = Anatomy::dense(2);
    anatomy.query_key_norm = true;
    for tied in [false, true] {
        let model = model(tied);
        assert_eq!(model.lm_head.is_none(), tied);
        assert_causal_weights_explain(&model, &anatomy);
    }
}

/// Queries, keys, and gates come from the projections of their name.
///
/// Queries and keys pass a norm before they are emitted, so a run cannot tell their
/// matrices apart from a multiple.
#[test]
fn heads_split_the_named_projections() {
    let model = model(false);
    let attention = &model.model.layers[1].self_attn;
    let weights = model
        .attention_weights(Layer::decoder(1).self_attention())
        .unwrap();
    let whole = |heads: Tensor<TestBackend, 3>| {
        let [count, channels, width] = heads.dims();
        heads.swap_dims(0, 1).reshape([channels, count * width])
    };
    for (heads, projection) in [
        (weights.query, &attention.q_proj),
        (weights.key, &attention.k_proj),
        (weights.value, &attention.v_proj),
        (weights.gate.unwrap(), &attention.gate_proj),
    ] {
        assert_eq!(
            whole(heads).into_data(),
            projection.weight.val().into_data()
        );
    }
}
