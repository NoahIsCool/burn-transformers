//! T5 parameters against the activations and the logits of a run.

use burn::{
    backend::Flex,
    tensor::{Int, Tensor},
};

use super::*;
use crate::{
    CausalLmInput, Seq2SeqInput,
    models::{
        shared::weight_conformance::{
            Anatomy, Run, assert_readout_explains, assert_stack_weights_explain, varied_parameters,
        },
        t5::{T5Config, T5FeedForwardProjection},
    },
};

/// Deterministic CPU backend.
type TestBackend = Flex<f32, i32>;

/// Two encoder blocks and one decoder block.
fn config(projection: T5FeedForwardProjection, tie_word_embeddings: bool) -> T5Config {
    T5Config {
        vocab_size: 24,
        d_model: 8,
        d_kv: 4,
        d_ff: 16,
        num_layers: 2,
        num_decoder_layers: Some(1),
        num_heads: 2,
        relative_attention_num_buckets: 8,
        relative_attention_max_distance: 16,
        feed_forward_proj: projection,
        tie_word_embeddings,
        ..T5Config::default()
    }
}

/// Both stacks and the cross attention, for the dense MLP of v1.0 and the gated one of v1.1.
#[test]
fn parameters_explain_both_stacks() {
    for (projection, tied) in [
        (T5FeedForwardProjection::Relu, true),
        (T5FeedForwardProjection::GatedGelu, false),
    ] {
        let config = config(projection, tied);
        let model = T5ForConditionalGeneration::<TestBackend>::init(config, &Default::default());
        let model = varied_parameters(model.unwrap(), 15);
        let device = Default::default();
        let source =
            Tensor::<TestBackend, 2, Int>::from_ints([[3, 4, 5, 6], [8, 2, 7, 1]], &device);
        let target = Tensor::<TestBackend, 2, Int>::from_ints([[0, 7, 9], [0, 11, 4]], &device);
        let input = Seq2SeqInput {
            encoder: CausalLmInput::new(source.clone()),
            decoder: CausalLmInput::new(target.clone()),
        };
        let run = Run::of(&model, input, |output| output.decoder.logits);
        let encoder = Anatomy::dense(2);
        assert_stack_weights_explain(&model, Stack::Encoder, &source, &run, None, &encoder);
        let memory = run.get(Stack::Encoder.final_norm());
        let decoder = Anatomy::dense(1);
        let parts = assert_stack_weights_explain(
            &model,
            Stack::Decoder,
            &target,
            &run,
            Some(&memory),
            &decoder,
        );
        assert_readout_explains(&model, &run, parts);
    }
}

/// An encoder on its own has the encoder's parameters, but nothing of the decoder.
#[test]
fn an_encoder_has_no_decoder_parameters() {
    let config = config(T5FeedForwardProjection::GatedGelu, true);
    let recipe = crate::models::t5::T5EncoderRecipe::from_config(config).unwrap();
    let model = recipe.init::<TestBackend>(&Default::default()).unwrap();
    let layer = Layer::encoder(1);
    assert!(model.norms(layer.attention()).unwrap().input.is_some());
    assert_eq!(model.mlp_weights(layer).unwrap().neurons(), 16);
    let attention = model.attention_weights(layer.self_attention()).unwrap();
    assert_eq!(attention.heads(), 2);
    assert!(model.final_norm(Stack::Encoder).unwrap().is_some());
    for error in [
        model.readout().map(|_| ()),
        model.embedding_matrix(Stack::Decoder).map(|_| ()),
        model.final_norm(Stack::Decoder).map(|_| ()),
        model.norms(Layer::decoder(0).mlp()).map(|_| ()),
        model.mlp_weights(Layer::decoder(0)).map(|_| ()),
        model.attention_weights(layer.cross_attention()).map(|_| ()),
    ] {
        assert!(matches!(error, Err(Error::Configuration { .. })));
    }
}

/// A tied head divides its input by the square root of the width.
#[test]
fn a_tied_head_scales_its_input() {
    let config = config(T5FeedForwardProjection::Relu, true);
    let model = T5ForConditionalGeneration::<TestBackend>::init(config, &Default::default());
    let model = varied_parameters(model.unwrap(), 15);
    let matrix = model.readout().unwrap().unembedding_matrix().unwrap();
    let scale = 1.0 / 8.0_f64.sqrt();
    let expected = model.shared.weight.val().transpose().mul_scalar(scale);
    assert_eq!(matrix.into_data(), expected.into_data());
}
