//! Name parsing and structural resolution of published activations.

use super::*;
use crate::{
    architecture::{
        Activation, AttentionOptions, ClampedSwiGluSpec, DenseFeedForwardSpec,
        DifferentialAttentionSpec, Mamba2Spec, MixtureOfExpertsSpec, MlaSpec, PositionEncodingSpec,
        ResidualTopology, ScoreScale, SlidingWindowSpec,
    },
    attention::AttentionConnectivity,
    dictionary::test_support::Cpu,
    models::custom::ModularCausalLm,
    moe::RoutingPolicy,
};

/// RMS normalization of the test layouts.
const RMS: NormalizationSpec = NormalizationSpec::Rms {
    epsilon: 1e-6,
    zero_centered: false,
};

/// Shorthand for parsing a hook name.
fn parse(name: &str) -> Result<PublishedSite> {
    name.parse()
}

/// All heads of a layer.
const fn heads(layer: usize) -> PublishedSite {
    PublishedSite::AttentionHeads { layer, head: None }
}

/// Every TransformerLens name in published dictionaries has its documented meaning.
#[test]
fn transformer_lens_names_are_parsed() {
    use PublishedSite::*;
    for (name, expected) in [
        ("hook_embed", TokenEmbedding),
        ("blocks.8.hook_resid_pre", ResidualPre(8)),
        ("blocks.0.hook_resid_mid", ResidualMid(0)),
        ("blocks.12.hook_resid_post", ResidualPost(12)),
        ("blocks.3.hook_attn_out", AttentionContribution(3)),
        ("blocks.3.attn.hook_z", heads(3)),
        ("blocks.3.hook_mlp_in", MlpResidualInput(3)),
        ("blocks.3.ln2.hook_normalized", MlpNormalizedInput(3)),
        ("blocks.3.mlp.hook_in", MlpInput(3)),
        ("blocks.3.mlp.hook_pre", MlpPreActivation(3)),
        ("blocks.3.mlp.hook_post", MlpActivation(3)),
        ("blocks.3.mlp.hook_out", MlpModule(3)),
        ("blocks.3.hook_mlp_out", MlpContribution(3)),
    ] {
        assert_eq!(parse(name).unwrap(), expected, "{name}");
    }
    assert_eq!(
        PublishedSite::from_block_hook(2, "hook_resid_mid").unwrap(),
        ResidualMid(2)
    );
}

/// Gemma Scope 2 and module-path names parse with their side.
#[test]
fn module_names_are_parsed() {
    use PublishedSite::*;
    for (name, expected) in [
        ("model.layers.5.output", ResidualPost(5)),
        ("model.layers.5.input", ResidualPre(5)),
        ("model.layers.5.self_attn.o_proj.input", heads(5)),
        ("model.layers.5.self_attn.output", AttentionModule(5)),
        ("model.layers.5.self_attn.input", AttentionInput(5)),
        ("model.layers.5.input_layernorm.output", AttentionInput(5)),
        (
            "model.layers.5.post_attention_layernorm.output",
            PostAttentionNorm(5),
        ),
        (
            "model.layers.5.pre_feedforward_layernorm.output",
            MlpInput(5),
        ),
        (
            "model.layers.5.post_feedforward_layernorm.output",
            MlpContribution(5),
        ),
        ("model.language_model.layers.5.mlp.output", MlpModule(5)),
        ("model.embed_tokens.output", EmbeddingModule),
        ("transformer.h.0.ln_2.output", MlpInput(0)),
        ("transformer.h.0.attn.c_proj.input", heads(0)),
        ("gpt_neox.layers.0.attention.dense.input", heads(0)),
    ] {
        assert_eq!(parse(name).unwrap(), expected, "{name}");
    }
    let module = |path, side| PublishedSite::from_module(path, side).unwrap();
    assert_eq!(module("layers.7.mlp", ModuleSide::Input), MlpInput(7));
    assert_eq!(module("layers.7.mlp", ModuleSide::Output), MlpModule(7));
    assert_eq!(module("h.7", ModuleSide::Output), ResidualPost(7));
    assert_eq!(
        module("layers.7.attention", ModuleSide::Output),
        AttentionModule(7)
    );
}

/// Names that are close to supported ones are refused rather than guessed.
#[test]
fn unknown_names_are_refused() {
    for name in [
        "",
        "hook_pos_embed",
        "blocks.hook_resid_pre",
        "blocks.x.hook_resid_pre",
        "blocks.08.hook_resid_pre",
        "blocks.+8.hook_resid_pre",
        "blocks.8.hook_resid",
        "blocks.8",
        "blocks.99999999999999999999999.hook_resid_pre",
        "layers.8.mlp",
        "model.layers.all.output",
        "model.layers.8.mlp.gate_proj.output",
        "model.layers.8.input_layernorm.input",
        "encoder.layers.8.output",
        "model.embed_tokens.input",
    ] {
        let error = parse(name).unwrap_err().to_string();
        assert!(error.contains("dictionary.site"), "{name}: {error}");
    }
}

/// Gemma Scope repositories and folders determine both sides.
#[test]
fn gemma_scope_folders_are_parsed() {
    use PublishedSite::*;
    let parse = PublishedSite::from_gemma_scope;
    let folder = "layer_12/width_16k/average_l0_82";
    for (repository, expected) in [
        (
            "gemma-scope-2b-pt-res",
            (ResidualPost(12), ResidualPost(12)),
        ),
        (
            "google/gemma-scope-9b-it-res",
            (ResidualPost(12), ResidualPost(12)),
        ),
        (
            "gemma-scope-2b-pt-mlp",
            (MlpContribution(12), MlpContribution(12)),
        ),
        ("gemma-scope-2b-pt-att", (heads(12), heads(12))),
        (
            "gemma-scope-2b-pt-transcoders",
            (MlpNormalizedInput(12), MlpContribution(12)),
        ),
    ] {
        assert_eq!(parse(repository, folder).unwrap(), expected, "{repository}");
    }
    let embedding = "embedding/width_4k/average_l0_6";
    assert_eq!(
        parse("gemma-scope-2b-pt-res", embedding).unwrap(),
        (TokenEmbedding, TokenEmbedding)
    );
    for (repository, folder) in [
        ("gemma-scope-2b-pt-mlp", embedding),
        ("gemma-scope-2b-pt-res", "width_16k/layer_12"),
        ("gemma-scope-2b-pt-res", "layer_/width_16k"),
        ("gemma-scope-2b-pt-crosscoders", folder),
        ("some-other-res", folder),
    ] {
        assert!(parse(repository, folder).is_err(), "{repository} {folder}");
    }
}

/// A head can be chosen only where heads exist.
#[test]
fn heads_are_selected_where_they_exist() {
    assert_eq!(
        heads(4).with_head(7).unwrap(),
        PublishedSite::AttentionHeads {
            layer: 4,
            head: Some(7)
        }
    );
    let error = PublishedSite::ResidualPre(4).with_head(7).unwrap_err();
    assert!(error.to_string().contains("entering layer 4"), "{error}");
}

/// Every variant that belongs to a layer, for exhaustive layout tests.
fn layer_sites(layer: usize) -> [PublishedSite; 15] {
    use PublishedSite::*;
    [
        ResidualPre(layer),
        ResidualMid(layer),
        ResidualPost(layer),
        AttentionInput(layer),
        heads(layer),
        AttentionModule(layer),
        AttentionContribution(layer),
        PostAttentionNorm(layer),
        MlpResidualInput(layer),
        MlpNormalizedInput(layer),
        MlpInput(layer),
        MlpPreActivation(layer),
        MlpActivation(layer),
        MlpModule(layer),
        MlpContribution(layer),
    ]
}

/// The sites of `layer_sites` that a layout cannot provide.
fn missing(layout: &BlockLayout) -> Vec<PublishedSite> {
    layer_sites(3)
        .into_iter()
        .filter(|site| layout.site(*site).is_err())
        .collect()
}

/// An input-normalized sequential block provides everything but the gated MLP's product.
#[test]
fn pre_norm_blocks_resolve_to_points() {
    use PublishedSite::*;
    let layout = BlockLayout::pre_norm(RMS);
    let layer = Layer::decoder(3);
    assert_eq!(missing(&layout), [MlpActivation(3)]);
    let site = |published| layout.site(published).unwrap();
    for (published, point) in [
        (ResidualPre(3), layer.residual_pre()),
        (ResidualPost(3), layer.residual_post()),
        (AttentionInput(3), layer.attention_input()),
        (AttentionModule(3), layer.attention_output()),
        (AttentionContribution(3), layer.attention_output()),
        (PostAttentionNorm(3), layer.mlp_input()),
        (MlpInput(3), layer.mlp_input()),
        (MlpPreActivation(3), layer.mlp_pre_activation()),
        (MlpModule(3), layer.mlp_output()),
        (MlpContribution(3), layer.mlp_output()),
        (TokenEmbedding, Stack::Decoder.embedding()),
        (EmbeddingModule, Stack::Decoder.embedding()),
    ] {
        assert_eq!(site(published), point.into(), "{published}");
    }
    let context = layer.self_attention().head_context();
    assert_eq!(site(heads(3)), ActivationSite::heads(context.clone()));
    assert_eq!(
        site(heads(3).with_head(2).unwrap()),
        ActivationSite::head(context, 2)
    );
    let mid = ActivationSite::residual_mid(layer);
    assert_eq!(site(ResidualMid(3)), mid);
    assert_eq!(site(MlpResidualInput(3)), mid.clone().read_only());
    assert_eq!(site(MlpNormalizedInput(3)), mid.normalized(RMS).unwrap());
}

/// Output normalization separates module outputs from residual contributions.
#[test]
fn output_norms_distinguish_modules_and_contributions() {
    use PublishedSite::*;
    let before = BlockLayout {
        output_norm: OutputNorm::BeforePoint,
        ..BlockLayout::pre_norm(RMS)
    };
    assert_eq!(
        missing(&before),
        [AttentionModule(3), MlpActivation(3), MlpModule(3)]
    );
    assert_eq!(
        before.site(PostAttentionNorm(3)).unwrap(),
        Layer::decoder(3).attention_output().into()
    );
    let after = BlockLayout {
        output_norm: OutputNorm::AfterPoint,
        ..before
    };
    assert_eq!(
        missing(&after),
        [
            ResidualMid(3),
            AttentionContribution(3),
            PostAttentionNorm(3),
            MlpResidualInput(3),
            MlpNormalizedInput(3),
            MlpActivation(3),
            MlpContribution(3),
        ]
    );
}

/// Parallel blocks have no middle residual; their MLP reads the block's input.
#[test]
fn parallel_blocks_read_their_input_twice() {
    use PublishedSite::*;
    let layer_norm = NormalizationSpec::Layer {
        epsilon: 1e-5,
        bias: true,
    };
    let layout = BlockLayout {
        residual: ResidualOrder::Parallel,
        mlp: MlpForm::Plain,
        ..BlockLayout::pre_norm(layer_norm)
    };
    // `ln2.hook_normalized` of a LayerNorm depends on the publisher's settings.
    assert_eq!(missing(&layout), [ResidualMid(3), MlpNormalizedInput(3)]);
    let error = layout.site(MlpNormalizedInput(3)).unwrap_err().to_string();
    assert!(error.contains("folded"), "{error}");
    let read = layout.site(MlpResidualInput(3)).unwrap();
    assert_eq!(
        read,
        ActivationSite::from(Layer::decoder(3).residual_pre()).read_only()
    );
}

/// Blocks with one sublayer have the activations of a mixer or of an MLP, never both.
#[test]
fn single_sublayers_have_no_middle() {
    use PublishedSite::*;
    let mlp = BlockLayout {
        residual: ResidualOrder::Single,
        heads: HeadForm::Absent,
        mlp: MlpForm::Plain,
        ..BlockLayout::pre_norm(RMS)
    };
    assert_eq!(
        missing(&mlp),
        [
            ResidualMid(3),
            AttentionInput(3),
            heads(3),
            AttentionModule(3),
            AttentionContribution(3),
            PostAttentionNorm(3),
        ]
    );
    let before = ActivationSite::from(Layer::decoder(3).residual_pre());
    assert_eq!(
        mlp.site(MlpResidualInput(3)).unwrap(),
        before.clone().read_only()
    );
    assert_eq!(
        mlp.site(MlpNormalizedInput(3)).unwrap(),
        before.normalized(RMS).unwrap()
    );
    let mixer = BlockLayout {
        mlp: MlpForm::Absent,
        ..mlp
    };
    let available = [
        ResidualPre(3),
        ResidualPost(3),
        AttentionInput(3),
        AttentionModule(3),
        AttentionContribution(3),
    ];
    let resolved = layer_sites(3)
        .into_iter()
        .filter(|site| mixer.site(*site).is_ok())
        .collect::<Vec<_>>();
    assert_eq!(resolved, available);
}

/// Blocks without input normalization expose the residual stream as the MLP's input.
#[test]
fn unnormalized_inputs_are_the_residual_stream() {
    use PublishedSite::*;
    let layout = BlockLayout {
        output_norm: OutputNorm::BeforePoint,
        mlp_norm: None,
        ..BlockLayout::pre_norm(RMS)
    };
    let site = layout.site(MlpResidualInput(3)).unwrap();
    assert_eq!(site, Layer::decoder(3).mlp_input().into());
    assert!(site.is_writable(), "only the MLP reads this point");
    assert!(layout.site(MlpNormalizedInput(3)).is_err());
    assert_eq!(
        layout.site(ResidualMid(3)).unwrap(),
        ActivationSite::residual_mid(Layer::decoder(3))
    );
}

/// Heads, experts, and embeddings without an equal activation say why.
#[test]
fn structural_gaps_are_explained() {
    use PublishedSite::*;
    let base = BlockLayout::pre_norm(RMS);
    let reason = |layout: BlockLayout, site| layout.site(site).unwrap_err().to_string();
    let gated = BlockLayout {
        heads: HeadForm::Gated,
        ..base
    };
    assert!(reason(gated, heads(3)).contains("gate multiplies"));
    let recurrent = BlockLayout {
        heads: HeadForm::Absent,
        ..base
    };
    assert!(reason(recurrent, heads(3)).contains("does not emit head outputs"));
    let experts = BlockLayout {
        mlp: MlpForm::Experts,
        ..base
    };
    for site in [MlpPreActivation(3), MlpActivation(3)] {
        assert!(reason(experts, site).contains("every expert"));
    }
    let attention_only = BlockLayout {
        mlp: MlpForm::Absent,
        ..base
    };
    for site in [MlpInput(3), MlpContribution(3), MlpResidualInput(3)] {
        assert!(reason(attention_only, site).contains("no feed-forward"));
    }
    let scaled = BlockLayout {
        embedding: EmbeddingForm::ScaledTokens,
        ..base
    };
    assert!(scaled.site(TokenEmbedding).is_ok());
    assert!(reason(scaled, EmbeddingModule).contains("scaled embeddings"));
    let learned = BlockLayout {
        embedding: EmbeddingForm::TokensAndPositions,
        ..base
    };
    for site in [TokenEmbedding, EmbeddingModule] {
        assert!(reason(learned, site).contains("position embeddings"));
    }
}

/// Every kind of mixer that a composed block can have, with the form of its heads.
fn mixers() -> Vec<(MixerSpec, HeadForm)> {
    let attention = |output_gate| AttentionSpec {
        query_heads: 2,
        key_value_heads: 1,
        head_dim: 4,
        position: PositionEncodingSpec::None,
        query_key_norm: false,
        output_gate,
    };
    let sliding = |output_gate| {
        MixerSpec::SlidingAttention(SlidingWindowSpec {
            attention: attention(output_gate),
            window: 2,
        })
    };
    let with_options = |output_gate| MixerSpec::AttentionWithOptions {
        attention: attention(output_gate),
        options: AttentionOptions::default(),
    };
    vec![
        (MixerSpec::Attention(attention(false)), HeadForm::Direct),
        (MixerSpec::Attention(attention(true)), HeadForm::Gated),
        (sliding(false), HeadForm::Direct),
        (sliding(true), HeadForm::Gated),
        (with_options(false), HeadForm::Direct),
        (with_options(true), HeadForm::Gated),
        (
            MixerSpec::Mla(MlaSpec {
                query_heads: 2,
                content_head_dim: 4,
                rotary_head_dim: 4,
                value_head_dim: 4,
                key_value_lora_rank: 4,
                query_lora_rank: None,
                position: PositionEncodingSpec::None,
                score_scale: ScoreScale::Auto,
                connectivity: AttentionConnectivity::Global,
                latent_norm_epsilon: None,
            }),
            HeadForm::Direct,
        ),
        (
            MixerSpec::DifferentialAttention(DifferentialAttentionSpec {
                query_heads: 4,
                key_value_heads: 2,
                head_dim: 2,
                lambda_init: 0.5,
                position: PositionEncodingSpec::None,
                connectivity: AttentionConnectivity::Global,
                bias: false,
            }),
            HeadForm::Absent,
        ),
        (
            MixerSpec::DeltaNet {
                key_heads: 1,
                value_heads: 2,
                key_head_dim: 4,
                value_head_dim: 4,
                convolution_kernel: 2,
            },
            HeadForm::Absent,
        ),
        (
            MixerSpec::Mamba2(Mamba2Spec {
                heads: 2,
                head_dim: 4,
                state_dim: 8,
                convolution_kernel: 2,
                group_size: 1,
            }),
            HeadForm::Absent,
        ),
    ]
}

/// Every kind of feed-forward sublayer that a composed block can have, with its form.
fn feed_forwards() -> Vec<(FeedForwardSpec, MlpForm)> {
    let dense = DenseFeedForwardSpec {
        intermediate_size: 6,
        activation: Activation::Silu,
        bias: false,
    };
    let experts = MixtureOfExpertsSpec {
        routed_experts: 3,
        experts_per_token: 2,
        shared_experts: 0,
        expert_intermediate_size: 4,
        activation: Activation::Silu,
        renormalize_selected: true,
        routed_scale: 1.0,
        routing: RoutingPolicy::default(),
        shared_expert_gate: false,
        expert_bias: false,
    };
    let (limit, alpha, up_offset) = (7.0, 1.702, 1.0);
    vec![
        (FeedForwardSpec::Dense(dense.clone()), MlpForm::Gated),
        (FeedForwardSpec::Ungated(dense), MlpForm::Plain),
        (
            FeedForwardSpec::ClampedSwiGlu(ClampedSwiGluSpec {
                intermediate_size: 6,
                bias: false,
                limit,
                alpha,
                up_offset,
            }),
            MlpForm::Gated,
        ),
        (
            FeedForwardSpec::MixtureOfExperts(experts.clone()),
            MlpForm::Experts,
        ),
        (
            FeedForwardSpec::ClampedMixtureOfExperts {
                experts,
                limit,
                alpha,
                up_offset,
            },
            MlpForm::Experts,
        ),
        (FeedForwardSpec::None, MlpForm::Absent),
    ]
}

/// Whatever a composed block is made of, its layout promises only activations that the model emits.
#[test]
fn composed_layouts_agree_with_the_emitted_points() {
    let (mixers, feed_forwards) = (mixers(), feed_forwards());
    let layers = (0..mixers.len().max(feed_forwards.len()))
        .map(|layer| DecoderLayerSpec {
            mixer: mixers[layer % mixers.len()].0.clone(),
            feed_forward: feed_forwards[layer % feed_forwards.len()].0.clone(),
            mixer_norm: RMS,
            feed_forward_norm: RMS,
            norm_placement: NormPlacement::Pre,
            residual: ResidualTopology::Add,
        })
        .collect::<Vec<_>>();
    let spec = DecoderSpec {
        vocabulary_size: 8,
        hidden_size: 8,
        layers,
        final_norm: RMS,
        tie_word_embeddings: false,
        max_position_embeddings: 16,
        embedding_scale: None,
        final_logit_softcap: None,
    };
    let model = ModularCausalLm::<Cpu>::init(spec.clone(), &Default::default()).unwrap();
    let emitted = model.activation_points();
    for layer in 0..spec.layers.len() {
        let layout = spec.block_layout(layer).unwrap();
        assert_eq!(layout.heads, mixers[layer % mixers.len()].1);
        assert_eq!(layout.mlp, feed_forwards[layer % feed_forwards.len()].1);
        let point = Layer::decoder(layer);
        let heads = point.self_attention().head_context().info();
        assert_eq!(layout.heads != HeadForm::Absent, emitted.contains(&heads));
        assert_eq!(
            layout.mlp != MlpForm::Absent,
            emitted.contains(&point.mlp_output().info())
        );
        for published in layer_sites(layer) {
            let Ok(site) = layout.site(published) else {
                continue;
            };
            for point in site.points() {
                assert!(emitted.contains(&point), "{published} needs {point:?}");
            }
        }
    }
}

/// Composed specifications determine their own layouts.
#[test]
fn layouts_follow_composed_specifications() {
    let feed_forward = DenseFeedForwardSpec {
        intermediate_size: 16,
        activation: Activation::Silu,
        bias: false,
    };
    let attention = AttentionSpec {
        query_heads: 2,
        key_value_heads: 1,
        head_dim: 4,
        position: PositionEncodingSpec::None,
        query_key_norm: false,
        output_gate: false,
    };
    let block = |norm_placement, feed_forward, output_gate| DecoderLayerSpec {
        mixer: MixerSpec::Attention(AttentionSpec {
            output_gate,
            ..attention.clone()
        }),
        feed_forward,
        mixer_norm: RMS,
        feed_forward_norm: RMS,
        norm_placement,
        residual: ResidualTopology::Add,
    };
    let layers = vec![
        block(
            NormPlacement::Pre,
            FeedForwardSpec::Dense(feed_forward.clone()),
            false,
        ),
        block(
            NormPlacement::Sandwich,
            FeedForwardSpec::Ungated(feed_forward),
            true,
        ),
        block(NormPlacement::Post, FeedForwardSpec::None, false),
    ];
    let spec = DecoderSpec {
        vocabulary_size: 8,
        hidden_size: 8,
        layers,
        final_norm: RMS,
        tie_word_embeddings: false,
        max_position_embeddings: 16,
        embedding_scale: Some(2.0),
        final_logit_softcap: None,
    };
    let base = BlockLayout {
        embedding: EmbeddingForm::ScaledTokens,
        ..BlockLayout::pre_norm(RMS)
    };
    let layout = |layer| BlockLayout::from_spec(&spec, layer).unwrap();
    assert_eq!(layout(0), base);
    assert_eq!(
        layout(1),
        BlockLayout {
            output_norm: OutputNorm::BeforePoint,
            mlp: MlpForm::Plain,
            heads: HeadForm::Gated,
            ..base
        }
    );
    assert_eq!(
        layout(2),
        BlockLayout {
            output_norm: OutputNorm::AfterPoint,
            mlp_norm: None,
            mlp: MlpForm::Absent,
            ..base
        }
    );
    assert!(BlockLayout::from_spec(&spec, 3).is_err());

    // The specification resolves names layer by layer.
    let contribution = |layer| spec.published_site(PublishedSite::AttentionContribution(layer));
    let module = |layer| spec.published_site(PublishedSite::AttentionModule(layer));
    let refused = |site: Result<_>| site.map(|_: ActivationSite| ()).unwrap_err().to_string();
    assert_eq!(contribution(0).unwrap(), module(0).unwrap());
    assert!(contribution(1).is_ok());
    assert!(refused(module(1)).contains("after the output"));
    assert!(module(2).is_ok());
    assert!(refused(contribution(2)).contains("before the output"));
    assert!(refused(contribution(3)).contains("the model has 3"));
    let embedding = spec.published_site(PublishedSite::TokenEmbedding).unwrap();
    assert_eq!(embedding, Stack::Decoder.embedding().into());
    // A single layout stands for every layer.
    assert_eq!(base.block_layout(70).unwrap(), base);
}
