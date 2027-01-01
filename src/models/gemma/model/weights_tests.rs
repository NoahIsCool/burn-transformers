//! Gemma parameters against the activations and the logits of a run.

use super::*;
use crate::models::{
    gemma::{
        GemmaVariant,
        model::test_support::{B as TestBackend, tiny_config},
    },
    shared::weight_conformance::{Anatomy, assert_causal_weights_explain, varied_parameters},
};

/// Both variants: the scaled embedding, four norms per block, and Gemma 2's soft cap.
#[test]
fn parameters_explain_every_activation() {
    for variant in GemmaVariant::ALL {
        let config = tiny_config(variant);
        let model = GemmaForCausalLm::<TestBackend>::init(config, &Default::default()).unwrap();
        let model = varied_parameters(model, 6);
        let mut anatomy = Anatomy::dense(4);
        anatomy.query_key_norm = variant == GemmaVariant::Gemma3Text;
        assert_causal_weights_explain(&model, &anatomy);
    }
}

/// The tied head reads the embedding table without the factor that the embedding gets.
#[test]
fn a_tied_head_leaves_out_the_embedding_scale() {
    let config = tiny_config(GemmaVariant::Gemma2);
    let model = GemmaForCausalLm::<TestBackend>::init(config, &Default::default()).unwrap();
    assert!(model.lm_head.is_none());
    let model = varied_parameters(model, 6);
    let table = model.model.embed_tokens.weight.val();
    let read = model.readout().unwrap().unembedding_matrix().unwrap();
    assert_eq!(read.transpose().into_data(), table.clone().into_data());
    // The width is 16.
    let written = model.embedding_matrix(Stack::Decoder).unwrap();
    assert_eq!(written.into_data(), (table * 4.0).into_data());
}
