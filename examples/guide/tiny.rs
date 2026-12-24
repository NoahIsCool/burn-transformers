//! A tiny random decoder on which the checkpoint examples are tested.

use burn::tensor::{Tensor, backend::Backend};
use transformers::{
    architecture::{
        AttentionSpec, DecoderLayerSpec, DecoderSpec, FeedForwardSpec, MixerSpec, NormPlacement,
        NormalizationSpec, PositionEncodingSpec, ResidualTopology, RopeScaling,
    },
    models::custom::ModularCausalLm,
};

/// Residual width of the tiny model.
pub const WIDTH: usize = 16;

/// Builds `layers` attention-only blocks over an 11-token vocabulary, from a fixed seed.
pub fn model<B: Backend>(layers: usize, device: &B::Device) -> ModularCausalLm<B> {
    let norm = NormalizationSpec::Rms {
        epsilon: 1e-6,
        zero_centered: false,
    };
    let block = DecoderLayerSpec {
        mixer: MixerSpec::Attention(AttentionSpec {
            query_heads: 2,
            key_value_heads: 2,
            head_dim: 8,
            query_key_norm: false,
            output_gate: false,
            position: PositionEncodingSpec::Rope {
                theta: 10_000.0,
                rotary_dim: 8,
                scaling: RopeScaling::None,
            },
        }),
        feed_forward: FeedForwardSpec::None,
        mixer_norm: norm,
        feed_forward_norm: norm,
        norm_placement: NormPlacement::Pre,
        residual: ResidualTopology::Add,
    };
    let spec = DecoderSpec {
        vocabulary_size: 11,
        hidden_size: WIDTH,
        layers: vec![block; layers],
        final_norm: norm,
        tie_word_embeddings: false,
        max_position_embeddings: 32,
        embedding_scale: None,
        final_logit_softcap: None,
    };
    B::seed(device, 1);
    ModularCausalLm::init(spec, device).expect("the tiny specification is valid")
}

/// The output direction of one token as `[1, 1, channel]`.
#[allow(dead_code)] // only the steering tests need it
pub fn unembedding<B: Backend>(model: &ModularCausalLm<B>, token: usize) -> Tensor<B, 3> {
    let head = model.lm_head.as_ref().expect("the embeddings are untied");
    // Burn stores linear weights as `[input, output]`.
    head.weight.val().narrow(1, token, 1).reshape([1, 1, WIDTH])
}
