//! Parameters of composed models against the activations and the logits of a run.

use burn::tensor::{Int, Tensor, activation};

use super::*;
use crate::{
    CausalLmInput, Seq2SeqInput,
    architecture::{
        Activation, AttentionOptions, AttentionSpec, ClampedSwiGluSpec, DecoderLayerSpec,
        DenseFeedForwardSpec, DifferentialAttentionSpec, FeedForwardSpec, Mamba2Spec, MixerSpec,
        MixtureOfExpertsSpec, MlaSpec, ModelWeights, NormPlacement, NormalizationSpec,
        PositionEncodingSpec, RopeScaling, ScoreScale,
    },
    attention::AttentionConnectivity,
    intervention::Stack,
    models::{
        custom::{
            ModularCausalLm, ModularSeq2SeqLm,
            test_support::{TestBackend, attention, decoder, layer, seq2seq_spec},
        },
        shared::weight_conformance::{
            Anatomy, Run, assert_causal_weights_explain, assert_readout_explains,
            assert_stack_weights_explain, varied_parameters,
        },
    },
};

/// Rotary positions over the whole head.
fn rope() -> PositionEncodingSpec {
    PositionEncodingSpec::Rope {
        theta: 10_000.0,
        rotary_dim: 4,
        scaling: RopeScaling::None,
    }
}

/// Two query heads that share one key/value head.
fn heads(query_key_norm: bool, output_gate: bool) -> MixerSpec {
    MixerSpec::Attention(AttentionSpec {
        query_heads: 2,
        key_value_heads: 1,
        head_dim: 4,
        query_key_norm,
        output_gate,
        position: rope(),
    })
}

/// Four experts, two per token, with biased matrices.
fn experts(shared_experts: usize) -> FeedForwardSpec {
    FeedForwardSpec::MixtureOfExperts(MixtureOfExpertsSpec {
        routed_experts: 4,
        experts_per_token: 2,
        shared_experts,
        expert_intermediate_size: 6,
        activation: Activation::Silu,
        renormalize_selected: true,
        routed_scale: 1.5,
        routing: Default::default(),
        shared_expert_gate: false,
        expert_bias: true,
    })
}

/// A dense network with biases.
fn biased(activation: Activation) -> DenseFeedForwardSpec {
    DenseFeedForwardSpec {
        intermediate_size: 12,
        activation,
        bias: true,
    }
}

/// Initializes a composed decoder with parameters that show every mistake.
fn causal(layers: Vec<DecoderLayerSpec>, tied: bool) -> ModularCausalLm<TestBackend> {
    let mut spec = decoder(layers);
    spec.tie_word_embeddings = tied;
    if tied {
        spec.embedding_scale = Some(2.0);
        spec.final_logit_softcap = Some(5.0);
    }
    let model = ModularCausalLm::init(spec, &Default::default()).unwrap();
    varied_parameters(model, 21)
}

/// Every place of a norm, both kinds of norms, and every feed-forward network with a role.
#[test]
fn parameters_explain_every_activation() {
    let layer_norm = NormalizationSpec::Layer {
        epsilon: 1e-5,
        bias: true,
    };
    let zero_centered = NormalizationSpec::Rms {
        epsilon: 1e-6,
        zero_centered: true,
    };
    let block = |mixer, feed_forward, norm, norm_placement| DecoderLayerSpec {
        feed_forward,
        mixer_norm: norm,
        feed_forward_norm: norm,
        norm_placement,
        ..layer(mixer)
    };
    // Each head has the matrix that reads its half of the pair.
    let pairs = MixerSpec::DifferentialAttention(DifferentialAttentionSpec {
        query_heads: 4,
        key_value_heads: 2,
        head_dim: 4,
        lambda_init: 0.3,
        position: rope(),
        connectivity: AttentionConnectivity::default(),
        bias: true,
    });
    for tied in [false, true] {
        let model = causal(
            vec![
                block(
                    heads(false, true),
                    FeedForwardSpec::Dense(biased(Activation::Silu)),
                    layer_norm,
                    NormPlacement::Pre,
                ),
                block(
                    heads(false, false),
                    FeedForwardSpec::Ungated(biased(Activation::Gelu)),
                    layer_norm,
                    NormPlacement::Post,
                ),
                block(
                    heads(false, false),
                    experts(2),
                    zero_centered,
                    NormPlacement::Sandwich,
                ),
                block(
                    pairs.clone(),
                    FeedForwardSpec::Dense(biased(Activation::Silu)),
                    layer_norm,
                    NormPlacement::Pre,
                ),
            ],
            tied,
        );
        let mut anatomy = Anatomy::dense(4);
        (anatomy.mlps, anatomy.experts) = (vec![0, 1, 3], vec![2]);
        anatomy.route = Box::new(|layer, input| {
            let feed_forward = &model.layers()[layer.index()].feed_forward;
            let ModularFeedForward::MixtureOfExperts(experts) = feed_forward else {
                panic!("{layer} has experts");
            };
            let output = experts.forward(input).unwrap();
            (output.selected_experts, output.selected_weights)
        });
        assert_causal_weights_explain(&model, &anatomy);
    }
}

/// Mixers without heads, a block without an MLP, and what each of them says.
#[test]
fn mixers_without_heads_are_named() {
    let delta_net = MixerSpec::DeltaNet {
        key_heads: 1,
        value_heads: 2,
        key_head_dim: 4,
        value_head_dim: 4,
        convolution_kernel: 2,
    };
    let mamba = MixerSpec::Mamba2(Mamba2Spec {
        heads: 4,
        head_dim: 4,
        state_dim: 3,
        convolution_kernel: 3,
        group_size: 2,
    });
    let latent = MixerSpec::Mla(MlaSpec {
        query_heads: 2,
        content_head_dim: 3,
        rotary_head_dim: 2,
        value_head_dim: 4,
        key_value_lora_rank: 5,
        query_lora_rank: None,
        latent_norm_epsilon: None,
        position: PositionEncodingSpec::Rope {
            theta: 10_000.0,
            rotary_dim: 2,
            scaling: RopeScaling::None,
        },
        score_scale: ScoreScale::default(),
        connectivity: AttentionConnectivity::default(),
    });
    let attention_only = DecoderLayerSpec {
        feed_forward: FeedForwardSpec::None,
        ..layer(heads(true, false))
    };
    let model = causal(
        vec![
            layer(delta_net),
            layer(mamba),
            layer(latent),
            attention_only,
        ],
        false,
    );
    let mut anatomy = Anatomy::dense(4);
    anatomy.query_key_norm = true;
    (anatomy.heads, anatomy.mlps) = (vec![3], vec![0, 1, 2]);
    assert_causal_weights_explain(&model, &anatomy);
    for (index, name) in [(0, "Gated DeltaNet"), (1, "Mamba-2"), (2, "latent")] {
        let attention = Layer::decoder(index).self_attention();
        let error = model.attention_weights(attention).unwrap_err();
        assert!(error.to_string().contains(name), "{error}");
    }
}

/// Clamped units are explained by the same matrices and the block's own unit.
#[test]
fn clamped_units_have_the_matrices_of_a_gated_mlp() {
    let clamped = DecoderLayerSpec {
        feed_forward: FeedForwardSpec::ClampedSwiGlu(ClampedSwiGluSpec {
            intermediate_size: 12,
            bias: true,
            limit: 0.5,
            alpha: 1.7,
            up_offset: 1.0,
        }),
        ..layer(heads(true, false))
    };
    let model = causal(vec![clamped], false);
    let ids = Tensor::<TestBackend, 2, Int>::from_ints([[3, 7, 1]], &Default::default());
    let run = Run::of(&model, CausalLmInput::new(ids), |output| output.logits);
    let layer = Layer::decoder(0);
    let weights = model.mlp_weights(layer).unwrap();
    let input = run.get(layer.mlp_input()).squeeze_dim::<2>(0);
    let affine = |matrix: Tensor<TestBackend, 2>, bias: Option<Tensor<TestBackend, 1>>| {
        input.clone().matmul(matrix) + bias.unwrap().unsqueeze()
    };
    let gate = affine(weights.gate.unwrap(), weights.gate_bias).clamp_max(0.5);
    let content = affine(weights.input, weights.input_bias).clamp(-0.5, 0.5) + 1.0;
    let neurons = activation::sigmoid(gate.clone() * 1.7) * gate * content;
    let output = neurons.matmul(weights.output) + weights.output_bias.unwrap().unsqueeze();
    let gap = (output - run.get(layer.mlp_output()).squeeze_dim::<2>(0)).abs();
    assert!(gap.max().into_scalar() < 1e-5);
    assert!(model.experts(layer).is_err());
}

/// Differential attention returns its matrices, and clamped experts theirs.
#[test]
fn rarer_blocks_return_their_matrices() {
    let differential = MixerSpec::DifferentialAttention(DifferentialAttentionSpec {
        query_heads: 4,
        key_value_heads: 2,
        head_dim: 2,
        lambda_init: 0.8,
        position: PositionEncodingSpec::None,
        connectivity: AttentionConnectivity::default(),
        bias: false,
    });
    let FeedForwardSpec::MixtureOfExperts(bank) = experts(1) else {
        unreachable!("a bank of experts");
    };
    let clamped = FeedForwardSpec::ClampedMixtureOfExperts {
        experts: bank,
        limit: 7.0,
        alpha: 1.0,
        up_offset: 0.0,
    };
    let block = DecoderLayerSpec {
        feed_forward: clamped,
        ..layer(differential)
    };
    let model = causal(vec![block], false);
    let layer = Layer::decoder(0);
    let weights = model.attention_weights(layer.self_attention()).unwrap();
    assert_eq!(weights.output.dims(), [4, 2, 8]);
    assert_eq!(weights.value.dims(), [2, 8, 2]);
    let experts = model.experts(layer).unwrap();
    assert_eq!((experts.len(), experts.shared_len()), (4, 1));
    assert!(model.mlp_weights(layer).is_err());
}

/// Both stacks and the cross attention of a composed encoder-decoder.
#[test]
fn parameters_explain_both_stacks() {
    for tied in [false, true] {
        let mut spec = seq2seq_spec();
        for stack in [&mut spec.encoder, &mut spec.decoder] {
            stack.tie_word_embeddings = tied;
            stack.layers = vec![
                layer(attention(PositionEncodingSpec::None)),
                DecoderLayerSpec {
                    norm_placement: NormPlacement::Sandwich,
                    ..layer(heads(true, false))
                },
            ];
        }
        spec.encoder.embedding_scale = Some(3.0);
        spec.decoder.embedding_scale = Some(2.0);
        spec.cross_attention_options = AttentionOptions::default();
        let model = ModularSeq2SeqLm::<TestBackend>::init(spec, &Default::default()).unwrap();
        let model = varied_parameters(model, 22);
        let device = Default::default();
        let source =
            Tensor::<TestBackend, 2, Int>::from_ints([[3, 4, 5, 6], [8, 2, 7, 1]], &device);
        let target = Tensor::<TestBackend, 2, Int>::from_ints([[0, 7, 9], [0, 11, 4]], &device);
        let input = Seq2SeqInput {
            encoder: CausalLmInput::new(source.clone()),
            decoder: CausalLmInput::new(target.clone()),
        };
        let run = Run::of(&model, input, |output| output.decoder.logits);
        let mut anatomy = Anatomy::dense(2);
        anatomy.query_key_norm = true;
        assert_stack_weights_explain(&model, Stack::Encoder, &source, &run, None, &anatomy);
        let memory = run.get(Stack::Encoder.final_norm());
        let parts = assert_stack_weights_explain(
            &model,
            Stack::Decoder,
            &target,
            &run,
            Some(&memory),
            &anatomy,
        );
        assert_readout_explains(&model, &run, parts);
    }
}
