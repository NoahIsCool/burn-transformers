//! Tests of the calls of an extended model: which of them reach the added layers, and what they refuse.

use burn::{
    module::Module,
    tensor::{Int, Tensor, backend::Backend},
};

use super::super::{TokenLayer, test_support::*};
use super::*;
use crate::{
    intervention::{KeyAxis, Layer},
    models::llama::{
        LlamaVariant,
        model::test_support::{B, host, input, ints, mask, max_gap, tiny_model},
    },
};

/// Options that ask for attention probabilities.
fn with_attentions() -> ForwardOptions {
    ForwardOptions {
        attentions: true,
        ..ForwardOptions::default()
    }
}

/// Two rows of four tokens.
fn tokens() -> Tensor<B, 2, Int> {
    ints([[3, 17, 8, 25], [12, 5, 30, 9]])
}

/// Everything that one decode sequence returns: logits and attentions of every call.
type Returned = Vec<(Vec<f32>, Vec<([usize; 4], Vec<f32>)>)>;

/// Runs a complete pass, a prompt, a step in which one row ends, and a step without any token.
fn call_everything<M: CausalLanguageModel<B>>(model: &M, options: &ForwardOptions) -> Returned {
    let cache = CacheConfig::new(2, 8).unwrap();
    let mut state = model
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    let step = |valid| DecodeInput::new(ints([[4], [6]])).with_mask(mask(valid));
    let mut outputs = vec![
        model.forward(input(tokens(), None, None), options),
        model.prefill(input(tokens(), None, None), &mut state, options),
        model.decode(step([[true], [false]]), &mut state, options),
        model.decode(step([[false], [false]]), &mut state, options),
    ];
    assert_eq!(state.lengths(), [5, 4]);
    outputs
        .drain(..)
        .map(|output| {
            let output = output.unwrap();
            let attentions = output.attentions.into_iter();
            let attentions = attentions.map(|pattern| (pattern.dims(), host(pattern)));
            (host(output.logits), attentions.collect())
        })
        .collect()
}

/// Returns its input, and shows an attention pattern of its own that looks everywhere.
#[derive(Module, Debug)]
struct Identity<B: Backend> {
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl Identity<B> {
    /// The only value.
    const NEW: Self = Self {
        backend: core::marker::PhantomData,
    };
}

impl<B: Backend> TokenLayer for Identity<B> {
    /// Any backend.
    type Backend = B;

    /// Lists the pattern.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        vec![layer.self_attention().pattern().info()]
    }

    /// Emits a pattern over the tokens of the pass and changes nothing.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let [batch, tokens, _] = hidden.dims();
        let pattern = Tensor::ones([batch, 1, tokens, tokens], &hidden.device());
        let point = step.layer().self_attention().pattern();
        let keys = KeyAxis::stored(step.positions(), step.valid().cloned());
        step.hooks()
            .with_keys(|| Ok(keys), |hooks| hooks.apply(point, pattern))?;
        Ok(hidden)
    }
}

// Attention probabilities.

/// The attentions of an extended model are those of its blocks, in calls without a token too.
///
/// The added layer shows a pattern of its own, which is not one of them.
#[test]
fn attentions_are_those_of_the_original_blocks() {
    for variant in [LlamaVariant::Llama, LlamaVariant::Mistral] {
        let model = tiny_model(variant, 41);
        let expected = call_everything(&model, &with_attentions());
        let empty = ExtendedModel::<B, _, Identity<B>>::new(model.clone());
        let mut extended = empty.clone();
        extended
            .insert(Layer::decoder(0).residual_post(), Identity::NEW)
            .unwrap();
        for model in [empty, extended] {
            let actual = call_everything(&model, &with_attentions());
            for ((logits, attentions), (expected_logits, expected)) in actual.iter().zip(&expected)
            {
                assert!(max_gap(logits, expected_logits) < 1e-5);
                assert_eq!(attentions.len(), expected.len());
                for (actual, expected) in attentions.iter().zip(expected) {
                    assert_eq!(actual.0, expected.0);
                    assert!(max_gap(&actual.1, &expected.1) < 1e-5);
                }
            }
        }
    }
}

/// A replaced attention has no pattern to return, however deep it lies and whatever is called.
#[test]
fn attentions_are_refused_where_a_layer_replaces_one() {
    /// Requires the same refusal from every call of a model.
    fn assert_refused<M>(model: &M, component: &str)
    where
        M: HookedCausalLanguageModel<B>,
    {
        let options = with_attentions();
        let cache = CacheConfig::new(2, 8).unwrap();
        let mut state = model
            .new_decode_state_for(cache, &Default::default())
            .unwrap();
        let prompt = || input(tokens(), None, None);
        model
            .prefill(prompt(), &mut state, &ForwardOptions::default())
            .unwrap();
        let step = |valid| DecodeInput::new(ints([[4], [6]])).with_mask(mask(valid));
        let refused = [
            model.forward(prompt(), &options),
            model.prefill(prompt(), &mut state, &options),
            model.decode(step([[true], [true]]), &mut state, &options),
            model.decode(step([[false], [false]]), &mut state, &options),
        ];
        for result in refused {
            let Err(Error::BackendCapability(reason)) = result else {
                panic!("expected a capability error, found {result:?}");
            };
            let blamed = format!("decoder.added.1 replaces {component}");
            assert!(reason.contains(&blamed), "{reason}");
            assert!(reason.contains("attention.pattern points"), "{reason}");
        }
        assert_eq!(state.lengths(), [4, 4]);

        // The advice works: the other patterns can be captured.
        let catalog = HookedModel::activation_points(model).unwrap();
        let mut hooks = Hooks::new();
        let captures = catalog
            .into_iter()
            .filter(|point| {
                point.name.ends_with("attention.pattern") && !point.name.contains(".added.")
            })
            .map(|point| hooks.capture_dynamic(point))
            .collect::<Vec<_>>();
        assert_eq!(captures.len(), 2);
        model
            .forward_with_hooks(prompt(), &ForwardOptions::default(), &mut hooks)
            .unwrap();
        assert!(
            captures
                .iter()
                .all(|capture| hooks.get_dynamic(capture).is_ok())
        );
    }
    let block = Layer::decoder(1);
    for component in [block.attention(), block.block()] {
        let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 42));
        let place = Layer::decoder(0).residual_post();
        model.insert(place.clone(), Identity::NEW).unwrap();
        model.replace(component, Identity::NEW).unwrap();
        assert_refused(&model, &component.to_string());
        let mut nested = ExtendedModel::<B, _, Identity<B>>::new(model);
        assert_refused(&nested, &component.to_string());
        nested.insert(place, Identity::NEW).unwrap();
        let nested = ExtendedModel::<B, _, Identity<B>>::new(nested);
        assert_refused(&nested, &component.to_string());
    }

    // Other replacements leave every attention in place.
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 42));
    model.replace(block.mlp(), Identity::NEW).unwrap();
    let output = model
        .forward(input(tokens(), None, None), &with_attentions())
        .unwrap();
    assert_eq!(output.attentions.len(), 3);
}

// Decode states.

/// A state works only with the layers it was allocated for, also with none.
#[test]
fn a_state_of_other_layers_is_refused_by_every_call() {
    let original = tiny_model(LlamaVariant::Llama, 43);
    let empty = ExtendedModel::new(original.clone());
    let mut first = empty.clone();
    first
        .insert(Layer::decoder(0).residual_post(), Identity::NEW)
        .unwrap();
    let mut second = empty.clone();
    second
        .insert(Layer::decoder(1).residual_post(), Identity::NEW)
        .unwrap();
    let models = [empty, first, second];
    let options = ForwardOptions::default();
    let cache = CacheConfig::new(2, 8).unwrap();
    for (owner, model) in models.iter().enumerate() {
        for (user, other) in models.iter().enumerate() {
            let mut state = model
                .new_decode_state_for(cache, &Default::default())
                .unwrap();
            let step = || DecodeInput::new(ints([[4], [6]]));
            let hooks = &mut Hooks::new();
            let results = [
                other.prefill(input(tokens(), None, None), &mut state, &options),
                other.decode(step(), &mut state, &options),
                other.prefill_with_hooks(
                    input(tokens(), None, None),
                    &mut {
                        let state = model.new_decode_state_for(cache, &Default::default());
                        state.unwrap()
                    },
                    &options,
                    hooks,
                ),
                other.decode_with_hooks(step(), &mut state, &options, hooks),
            ];
            for result in results {
                if owner == user {
                    result.unwrap();
                } else {
                    let refused = error(result);
                    assert!(refused.contains("other added layers"), "{refused}");
                }
            }
            let expected = if owner == user { [6, 6] } else { [0, 0] };
            assert_eq!(state.lengths(), expected);
        }
    }
}
