//! Layers of a consumer in composed decoders and encoder-decoders.
//!
//! Every computation that a composed model offers is wrapped once and replaced once. The
//! model must then compute what the untouched one computes with a hook that changes the
//! computation's output in the same way.

use burn::{
    module::{Module, ModuleDisplay, Param},
    tensor::{Int, Tensor, backend::Backend},
};

use super::{
    ModularCausalLm, ModularSeq2SeqLm,
    test_support::{DeterministicParameters, TestBackend, attention, decoder, layer, seq2seq_spec},
};
use crate::{
    CausalLmInput, ForwardOptions, Result, Seq2SeqInput,
    architecture::{
        Activation, FeedForwardSpec, HookedModel, MaskedInput, MixerSpec, MixtureOfExpertsSpec,
        PositionEncodingSpec,
    },
    extension::{ExtendedModel, LayerStep, TokenLayer},
    intervention::{Component, Hooks, Layer},
    moe::RoutingPolicy,
};

/// Factor of every channel in the test layer.
///
/// They differ because the final norm of a stack would undo a common factor.
const FACTORS: [f32; 8] = [0.5, 2.0, -1.0, 0.25, 1.5, 0.75, -0.5, 1.0];

/// Scales what it wraps, or its own input where it wraps nothing.
#[derive(Module, Debug)]
struct Scale<B: Backend> {
    /// One factor per channel, `[8]`.
    factors: Param<Tensor<B, 1>>,
    /// Whether the layer runs the computation at its place.
    wraps: bool,
}

/// Builds the test layer.
fn scale(wraps: bool) -> Scale<TestBackend> {
    Scale {
        factors: Param::from_data(FACTORS, &Default::default()),
        wraps,
    }
}

impl<B: Backend> TokenLayer for Scale<B> {
    /// Any backend.
    type Backend = B;

    /// Scales the wrapped output or the input.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let state = if self.wraps {
            step.original(hidden)?
        } else {
            hidden
        };
        Ok(state * self.factors.val().unsqueeze())
    }
}

/// Computes what the test layer makes of a state.
fn scaled(state: Tensor<TestBackend, 3>) -> Tensor<TestBackend, 3> {
    state * Tensor::<TestBackend, 1>::from_floats(FACTORS, &Default::default()).unsqueeze()
}

/// Mixture of three experts, of which every token uses two.
fn experts() -> FeedForwardSpec {
    FeedForwardSpec::MixtureOfExperts(MixtureOfExpertsSpec {
        routed_experts: 3,
        experts_per_token: 2,
        shared_experts: 1,
        expert_intermediate_size: 4,
        activation: Activation::Silu,
        renormalize_selected: true,
        routed_scale: 1.0,
        routing: RoutingPolicy::default(),
        shared_expert_gate: false,
        expert_bias: false,
    })
}

/// A decoder of an attention, a recurrent, and an attention-only block; the second has experts.
fn causal() -> ModularCausalLm<TestBackend> {
    let mut recurrent = layer(MixerSpec::DeltaNet {
        key_heads: 1,
        value_heads: 2,
        key_head_dim: 4,
        value_head_dim: 4,
        convolution_kernel: 2,
    });
    recurrent.feed_forward = experts();
    let mut attention_only = layer(attention(PositionEncodingSpec::None));
    attention_only.feed_forward = FeedForwardSpec::None;
    let first = layer(attention(PositionEncodingSpec::None));
    let spec = decoder(vec![first, recurrent, attention_only]);
    ModularCausalLm::init(spec, &Default::default())
        .unwrap()
        .map(&mut DeterministicParameters::default())
}

/// A one-block encoder with a one-block decoder.
fn seq2seq() -> ModularSeq2SeqLm<TestBackend> {
    ModularSeq2SeqLm::init(seq2seq_spec(), &Default::default())
        .unwrap()
        .map(&mut DeterministicParameters::default())
}

/// Complete rows of tokens without padding.
fn tokens<const N: usize>(rows: [[i32; N]; 2]) -> CausalLmInput<TestBackend> {
    CausalLmInput::new(Tensor::<TestBackend, 2, Int>::from_ints(
        rows,
        &Default::default(),
    ))
}

/// Source and target of the encoder-decoder.
fn pair() -> Seq2SeqInput<TestBackend> {
    Seq2SeqInput {
        encoder: tokens([[1, 2, 3], [4, 5, 6]]),
        decoder: tokens([[7, 8], [9, 10]]),
    }
}

/// Wraps and replaces every component of `model`, and compares with edits of its output.
fn assert_components_conform<M>(
    model: &M,
    input: impl Fn() -> M::Input,
    logits: impl Fn(M::Output) -> Tensor<TestBackend, 3>,
) where
    M: HookedModel<TestBackend> + Module<TestBackend> + ModuleDisplay,
    M::Input: MaskedInput<TestBackend>,
{
    let options = ForwardOptions::default();
    let catalog = model.activation_points().unwrap();
    let mut changed = 0;
    for component in model.components().unwrap() {
        // Both changes, as actions of an untouched model.
        let mut hooks = Hooks::new();
        let read = hooks.capture(component.input());
        let plain = logits(
            model
                .forward_with_hooks(input(), &options, &mut hooks)
                .unwrap(),
        );
        let read = hooks.get(&read).unwrap();
        for wraps in [true, false] {
            let mut hooks = Hooks::new();
            if wraps {
                hooks.edit(component.output(), scaled);
            } else {
                hooks.replace(component.output(), scaled(read.clone()));
            }
            let expected = logits(
                model
                    .forward_with_hooks(input(), &options, &mut hooks)
                    .unwrap(),
            );

            let mut extended = ExtendedModel::new(model.clone());
            let added = if wraps {
                extended.wrap(component, scale(true))
            } else {
                extended.replace(component, scale(false))
            };
            added.unwrap();
            let actual = extended
                .forward_with_hooks(input(), &options, &mut Hooks::new())
                .unwrap();
            let actual = logits(actual);
            actual.to_data().assert_eq(&expected.to_data(), true);
            let gap = (actual - plain.clone()).abs().max().into_scalar();
            changed += usize::from(gap > 1e-4);

            // The points inside a replaced computation leave the catalog, and only those.
            let listed = extended.activation_points().unwrap();
            for point in &catalog {
                let gone = !wraps && component.contains(point);
                assert_eq!(listed.contains(point), !gone, "{component}: {}", point.name);
            }
        }
    }
    assert_eq!(
        changed,
        2 * model.components().unwrap().len(),
        "every addition must matter"
    );
}

/// The replaceable parts are the blocks and the branches that each block has.
#[test]
fn composed_models_offer_every_block_and_branch() {
    let [first, second, third] = [0, 1, 2].map(Layer::decoder);
    let expected: Vec<Component> = vec![
        first.block(),
        first.attention(),
        first.mlp(),
        second.block(),
        second.attention(),
        second.mlp(),
        third.block(),
        third.attention(),
    ];
    assert_eq!(causal().components().unwrap(), expected);
    let (encoder, decoder) = (Layer::encoder(0), Layer::decoder(0));
    let expected = vec![
        encoder.block(),
        encoder.attention(),
        encoder.mlp(),
        decoder.block(),
        decoder.attention(),
        decoder.cross(),
        decoder.mlp(),
    ];
    assert_eq!(seq2seq().components().unwrap(), expected);
}

/// Every mixer, feed-forward network, and block of a mixed decoder can be wrapped and replaced.
#[test]
fn parts_of_a_composed_decoder_can_be_wrapped_and_replaced() {
    let input = || tokens([[1, 2, 3, 4], [5, 6, 7, 8]]);
    assert_components_conform(&causal(), input, |output| output.logits);
}

/// The same holds for both stacks of an encoder-decoder and for its cross attention.
#[test]
fn parts_of_a_composed_encoder_decoder_can_be_wrapped_and_replaced() {
    assert_components_conform(&seq2seq(), pair, |output| output.decoder.logits);
}

/// Experts that never run report no routing, and wrapped experts still do.
#[test]
fn replaced_experts_report_no_routing() {
    let options = ForwardOptions {
        router_logits: true,
        auxiliary_losses: true,
        ..ForwardOptions::default()
    };
    let experts = Layer::decoder(1);
    for (component, wraps, routers) in [
        (experts.mlp(), true, 1),
        (experts.mlp(), false, 0),
        (experts.block(), true, 1),
        (experts.block(), false, 0),
    ] {
        let mut model = ExtendedModel::new(causal());
        let added = if wraps {
            model.wrap(component, scale(true))
        } else {
            model.replace(component, scale(false))
        };
        added.unwrap();
        let output = model
            .forward_with_hooks(tokens([[1, 2, 3], [4, 5, 6]]), &options, &mut Hooks::new())
            .unwrap();
        assert_eq!(
            output.routers.len(),
            routers,
            "{component} wrapped: {wraps}"
        );
    }
}
