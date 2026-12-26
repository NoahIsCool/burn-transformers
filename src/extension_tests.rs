//! Tests of extended models on tiny Llama and Gemma checkpoints.
//!
//! The strongest check is the conformance suite of `models::shared::hook_conformance`:
//! an extended model has to pass it like a built-in one, which covers captures,
//! edits, failures, and generation at every point, those of the added layers
//! included. The other tests compare an added layer with the same computation done
//! through hooks, and pin the rules for places, states, and errors.

use std::cell::RefCell;

use burn::{
    module::{Module, Param, list_param_ids},
    tensor::{DType, Tensor, TensorData, backend::Backend},
};
use proptest::{prelude::*, sample::Index};

use super::{test_support::*, *};
use crate::{
    CausalGenerationRequest, CausalLmInput, DecodeInput, ForwardOptions, GenerationConfig,
    architecture::{
        CausalLanguageModel, DecodeState, HookedCausalLanguageModel, MaskedInput, StagedModel,
        TokenMask,
    },
    cache::{CacheConfig, RowCopy},
    delta_net::{GatedDeltaNet, GatedDeltaNetConfig},
    generate_causal,
    intervention::Hooks,
    models::{
        gemma::{GemmaVariant, model::test_support as gemma},
        gpt_oss::model::test_support as gpt_oss,
        llama::{
            LlamaVariant,
            model::test_support::{B, VOCABULARY, host, input, ints, mask, max_gap, tiny_model},
        },
        shared::{
            hook_conformance::{
                HookCase, assert_cached_attentions_conform, assert_cached_hooks_conform,
                assert_catalog_order, assert_generation_hooks_conform,
            },
            mixer_host,
        },
    },
    operations::insert_axis,
    serving::{Engine, EngineConfig, Event, Request},
};

// What an added layer computes.

/// A model without added layers computes what it computed before.
#[test]
fn an_extended_model_without_layers_is_the_original() {
    let model = extend(LlamaVariant::Qwen3, 1);
    let tokens = ints([[3, 17, 8, 25], [12, 5, 30, 9]]);
    assert_eq!(
        logits(&model, tokens.clone()),
        logits(model.model(), tokens)
    );
    assert_eq!(
        HookedModel::activation_points(&model).unwrap(),
        HookedModel::activation_points(model.model()).unwrap()
    );
}

/// An inserted layer changes the model exactly as an edit with the same function does.
#[test]
fn an_inserted_layer_equals_an_edit() {
    let tokens = ints([[3, 17, 8, 25], [12, 5, 30, 9]]);
    let mut model = extend(LlamaVariant::Llama, 2);
    let place = Layer::decoder(1).residual_post();
    model.insert(place.clone(), low_rank(9)).unwrap();
    let Probe::LowRank(edit) = &model.layers()[0] else {
        unreachable!("the layer that was inserted");
    };
    let mut hooks = Hooks::new();
    hooks.edit(place, |hidden| {
        let latent = hidden.clone().matmul(edit.read.val().unsqueeze());
        hidden + latent.matmul(edit.write.val().unsqueeze())
    });
    let expected = hooked_logits(model.model(), tokens.clone(), &mut hooks);
    let actual = logits(&model, tokens.clone());
    assert!(max_gap(&actual, &expected) < 1e-6);
    assert!(max_gap(&actual, &logits(model.model(), tokens)) > 1e-3);
}

/// A wrapper changes the input and the output of the computation that it runs.
///
/// Both families normalize the output of a branch, inside the wrapped computation.
#[test]
fn a_wrapped_computation_equals_edits_of_its_input_and_output() {
    /// Compares a wrapper with edits, at the MLP and at the attention of a block.
    fn assert_equal<M: HookedCausalLanguageModel<B> + ModuleDisplay>(original: &M) {
        let tokens = ints([[3, 17, 8, 25], [12, 5, 30, 9]]);
        let layer = Layer::decoder(1);
        for (component, input, output) in [
            (layer.mlp(), layer.mlp_input(), layer.mlp_output()),
            (
                layer.attention(),
                layer.attention_input(),
                layer.attention_output(),
            ),
        ] {
            let mut model = ExtendedModel::new(original.clone());
            model.wrap(component, around(5)).unwrap();
            let Probe::Around(wrapper) = &model.layers()[0] else {
                unreachable!("the layer that was added");
            };
            let mut hooks = Hooks::new();
            hooks.edit(input, |hidden| hidden * wrapper.scale.val().unsqueeze());
            hooks.edit(output, |hidden| hidden + wrapper.bias.val().unsqueeze());
            let expected = hooked_logits(original, tokens.clone(), &mut hooks);
            let gap = max_gap(&logits(&model, tokens.clone()), &expected);
            assert!(gap < 1e-6, "{component}: {gap:e}");
        }
    }
    assert_equal(&tiny_model(LlamaVariant::Olmo2, 3));
    assert_equal(&gemma::tiny_model(GemmaVariant::Gemma2, 3));
}

/// Runs the computation that it wraps on the directions `h / |h|` of its input.
#[derive(Module, Debug)]
struct Directions<B: Backend> {
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl<B: Backend> TokenLayer for Directions<B> {
    /// Any backend.
    type Backend = B;

    /// Divides every state by its length, which leaves nothing defined of a state of zero.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let length = hidden.clone().powi_scalar(2).sum_dim(2).sqrt();
        step.original(hidden / length)
    }
}

/// Undefined states that a wrapper hands on at padding reach no token.
///
/// The states of padding are zero, and so without a direction, where an action reads them
/// and behind another layer.
#[test]
fn undefined_padding_reaches_no_token_of_a_wrapped_computation() {
    /// Wraps every computation of the second block of `original` in turn.
    fn check<M>(name: &str, original: &M)
    where
        M: HookedCausalLanguageModel<B> + StagedModel<B> + ModuleDisplay,
    {
        let directions = || Directions {
            backend: core::marker::PhantomData,
        };
        let block = Layer::decoder(1);
        for component in [block.attention(), block.mlp(), block.block()] {
            let context = format!("{name}, {component}");
            let mut model = ExtendedModel::new(original.clone());
            model.wrap(component, directions()).unwrap();
            assert_padding_reaches_no_token(&context, &model, |_| {});
            assert_padding_reaches_no_token(&context, &model, |hooks| {
                hooks.capture(component.input());
            });
            let mut inner = ExtendedModel::new(original.clone());
            inner.insert(component.input(), low_rank(3)).unwrap();
            let mut model = ExtendedModel::new(inner);
            model.wrap(component, directions()).unwrap();
            assert_padding_reaches_no_token(&context, &model, |_| {});
        }
    }
    check("Llama", &tiny_model(LlamaVariant::Llama, 32));
    check("OLMo 2", &tiny_model(LlamaVariant::Olmo2, 32));
    check("Gemma 2", &gemma::tiny_model(GemmaVariant::Gemma2, 32));
}

/// Hooks carry an activation from one layer to a later one of the same pass, also with a cache.
#[test]
fn hooks_connect_two_layers_of_one_pass() {
    let mut model = extend(LlamaVariant::Llama, 30);
    let (early, late) = (Layer::decoder(0), Layer::decoder(2));
    let first = model.insert(early.residual_post(), low_rank(1)).unwrap();
    let second = model.insert(late.residual_post(), low_rank(3)).unwrap();
    let [Probe::LowRank(reader), Probe::LowRank(writer)] = model.layers() else {
        unreachable!("the layers that were added");
    };

    // The same computation as edits of the original model.
    let carried = RefCell::new(None);
    let mut hooks = Hooks::new();
    hooks.edit(early.residual_post(), |hidden| {
        let latent = hidden.clone().matmul(reader.read.val().unsqueeze());
        carried.replace(Some(latent.clone()));
        hidden + latent.matmul(reader.write.val().unsqueeze())
    });
    hooks.edit(late.residual_post(), |hidden| {
        let latent: Tensor<B, 3> = carried.take().expect("the earlier block ran");
        hidden + latent.matmul(writer.write.val().unsqueeze())
    });
    let tokens = ints([[3, 17, 8, 25], [12, 5, 30, 9]]);
    let expected = hooked_logits(model.model(), tokens.clone(), &mut hooks);

    let carried = RefCell::new(None);
    let mut hooks = Hooks::new();
    hooks.edit(latents(first), |latent| {
        carried.replace(Some(latent.clone()));
        latent
    });
    hooks.edit(latents(second), |latent| carried.take().unwrap_or(latent));
    let connected = hooked_logits(&model, tokens.clone(), &mut hooks);
    assert!(max_gap(&connected, &expected) < 1e-5);
    assert!(max_gap(&connected, &logits(&model, tokens)) > 1e-3);

    let cache = CacheConfig::new(2, 4).unwrap();
    let mut state = model
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    let options = ForwardOptions::default();
    let prompt = input(ints([[3, 17, 8], [12, 5, 30]]), None, None);
    model
        .prefill_with_hooks(prompt, &mut state, &options, &mut hooks)
        .unwrap();
    let last = DecodeInput::new(ints([[25], [9]]));
    let last = model.decode_with_hooks(last, &mut state, &options, &mut hooks);
    assert!(max_gap(&host(last.unwrap().logits), &connected) < 1e-5);
}

/// A replacement computes from the component's input, and nothing else of the component runs.
#[test]
fn a_replaced_computation_does_not_run() {
    let tokens = ints([[3, 17, 8, 25], [12, 5, 30, 9]]);
    for component in [
        Layer::decoder(1).mlp(),
        Layer::decoder(1).attention(),
        Layer::decoder(1).block(),
    ] {
        let mut model = extend(LlamaVariant::Llama, 4);
        let added = model.replace(component, low_rank(6)).unwrap();
        let catalog = HookedModel::activation_points(&model).unwrap();
        assert!(!catalog.iter().any(|point| component.contains(point)));
        for point in [component.input(), component.output(), added.output()] {
            assert!(catalog.contains(&point.info()), "{component}");
        }

        // Its input and its result, observed inside the extended model.
        let mut hooks = Hooks::new();
        let read = hooks.capture(component.input());
        let returned = hooks.capture(component.output());
        let actual = hooked_logits(&model, tokens.clone(), &mut hooks);
        let Probe::LowRank(edit) = &model.layers()[0] else {
            unreachable!("the layer that was added");
        };
        let read = hooks.get(&read).unwrap();
        let expected = read.clone()
            + read
                .matmul(edit.read.val().unsqueeze())
                .matmul(edit.write.val().unsqueeze());
        let returned = hooks.get(&returned).unwrap();
        assert!(max_gap(&host(returned.clone()), &host(expected)) < 1e-6);

        // The original model reaches the same logits when hooks replace the output.
        let mut donor = Hooks::new();
        donor.replace(component.output(), returned);
        let expected = hooked_logits(model.model(), tokens.clone(), &mut donor);
        assert!(max_gap(&actual, &expected) < 1e-5, "{component}");
    }
}

/// Layers after one point run in insertion order, and the latest wrapper is the outermost.
///
/// It makes no difference which of them belong to the inner one of two nested models.
#[test]
fn layers_at_one_place_run_in_order() {
    /// Adds the layer with this number to a model.
    fn add<M>(model: &mut ExtendedModel<B, M, Probe<B>>, number: usize) -> Layer
    where
        M: HookedModel<B> + Module<B> + ModuleDisplay,
        M::Input: MaskedInput<B>,
    {
        let added = match number {
            0 | 1 => model.insert(Layer::decoder(0).residual_post(), low_rank(number as u64)),
            // Behind the result of the first layer, so before the second one.
            2 => model.insert(Stack::Decoder.added(0).output(), low_rank(2)),
            _ => model.wrap(Layer::decoder(1).mlp(), around(number as u64)),
        };
        added.unwrap()
    }
    for split in 0..=5 {
        let mut inner = extend(LlamaVariant::Llama, 5);
        let mut layers = Vec::new();
        layers.extend((0..split).map(|number| add(&mut inner, number)));
        let mut model = ExtendedModel::<B, _, Probe<B>>::new(inner);
        layers.extend((split..5).map(|number| add(&mut model, number)));
        let expected = [0, 2, 1, 3, 4].map(|number: usize| layers[number]);

        let order = RefCell::new(Vec::new());
        let mut hooks = Hooks::new();
        for layer in layers {
            let order = &order;
            hooks.observe(layer.output(), move |_| order.borrow_mut().push(layer));
        }
        hooked_logits(&model, ints([[3, 17, 8]]), &mut hooks);
        drop(hooks);
        let context = format!("{split} layers in the inner model");
        assert_eq!(order.into_inner(), expected, "{context}");
        // The catalog lists them in the same order.
        let outputs = HookedModel::activation_points(&model)
            .unwrap()
            .into_iter()
            .filter(|point| point.name.ends_with(".output") && point.name.contains(".added."))
            .collect::<Vec<_>>();
        let expected = expected.map(|layer| layer.output().info());
        assert_eq!(outputs, expected, "{context}");
    }
}

/// Runs one random addition: a layer after a point, around a component, or instead of one.
///
/// Returns the address of the new layer or the reason why the model refused it.
fn add_random<M>(
    model: &mut ExtendedModel<B, M, Probe<B>>,
    (kind, place, seed): &(usize, Index, u64),
) -> core::result::Result<Layer, String>
where
    M: HookedModel<B> + Module<B> + ModuleDisplay,
    M::Input: MaskedInput<B>,
{
    let components = HookedModel::components(model).unwrap();
    let points = HookedModel::activation_points(model).unwrap();
    let points = points
        .into_iter()
        .filter(|point| matches!(point.axes.as_slice(), [Axis::Batch, Axis::Token, _]))
        // The layers take 16 channels, which leaves out the insides of MLPs and all divisors.
        .filter(|point| match point.size(Axis::Channel) {
            Some(width) => width == WIDTH,
            None => !point.name.contains("latents"),
        })
        .map(|point| Point::try_from(point).unwrap())
        .collect::<Vec<Point<3>>>();
    let added = match kind {
        0 => model.insert(place.get(&points).clone(), low_rank(*seed)),
        1 => model.insert(place.get(&points).clone(), trace(*seed)),
        2 => model.wrap(*place.get(&components), around(*seed)),
        _ => model.replace(*place.get(&components), low_rank(*seed)),
    };
    added.map_err(|error| error.to_string())
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(24))]

    /// However the layers are divided between two nested models, both act as one model does.
    #[test]
    fn extended_models_nest(
        additions in prop::collection::vec((0_usize..4, any::<Index>(), 0_u64..50), 1..8),
        split in any::<Index>(),
    ) {
        let (first, second) = additions.split_at(split.index(additions.len() + 1));
        let mut flat = extend(LlamaVariant::Llama, 6);
        let mut inner = extend(LlamaVariant::Llama, 6);
        for addition in first {
            prop_assert_eq!(add_random(&mut inner, addition), add_random(&mut flat, addition));
        }
        let mut nested = ExtendedModel::<B, _, Probe<B>>::new(inner);
        for addition in second {
            prop_assert_eq!(add_random(&mut nested, addition), add_random(&mut flat, addition));
        }

        prop_assert_eq!(HookedModel::added_layers(&nested), HookedModel::added_layers(&flat));
        let components = HookedModel::components(&nested).unwrap();
        prop_assert_eq!(components, HookedModel::components(&flat).unwrap());
        let catalog = HookedModel::activation_points(&nested).unwrap();
        prop_assert_eq!(&catalog, &HookedModel::activation_points(&flat).unwrap());
        let tokens = ints([[3, 17, 8], [12, 5, 30]]);
        prop_assert_eq!(logits(&nested, tokens.clone()), logits(&flat, tokens));
        assert_catalog_order(&nested, &padded_case(), &catalog);
    }
}

/// A layer that the inner model got after the outer one was extended takes a used address.
#[test]
fn only_the_outermost_model_takes_layers() {
    let place = Layer::decoder(0).residual_post();
    let mut inner = extend(LlamaVariant::Llama, 7);
    inner.insert(place.clone(), low_rank(1)).unwrap();
    let mut nested = ExtendedModel::<B, _, Probe<B>>::new(inner);
    let outer = nested.insert(place.clone(), low_rank(2)).unwrap();
    assert_eq!(
        nested.model_mut().insert(place, low_rank(3)).unwrap(),
        outer
    );
    let tokens = input(ints([[3, 17]]), None, None);
    let refused = error(nested.forward(tokens, &ForwardOptions::default()));
    assert!(refused.contains("outermost"), "{refused}");
    assert!(refused.contains("decoder.added.1.output"), "{refused}");
}

// Conformance of cached passes, generation, and staged calls.

/// Every point of an extended model behaves in cached passes as in the stateless one.
#[test]
fn cached_passes_conform() {
    // Mistral keeps every layer in a ring, SmolLM3 has a layer without rotation.
    for variant in [
        LlamaVariant::Llama,
        LlamaVariant::Mistral,
        LlamaVariant::SmolLm3,
    ] {
        let mut model = extend(variant, 7);
        add_everywhere(&mut model);
        for case in [dense_case(), padded_case()] {
            let untracked = assert_cached_hooks_conform(&model, &case);
            assert!(untracked.is_empty(), "{variant:?}: {untracked:?}");
        }
        assert_cached_attentions_conform(&model, &dense_case());
    }
}

/// The same for the Gemma family, whose blocks normalize every branch's output.
#[test]
fn cached_gemma_passes_conform() {
    let mut model = ExtendedModel::new(gemma::tiny_model(GemmaVariant::Gemma2, 8));
    add_everywhere(&mut model);
    for case in [dense_case(), padded_case()] {
        assert!(assert_cached_hooks_conform(&model, &case).is_empty());
    }
}

/// Replaced computations leave the cache of the other layers intact.
#[test]
fn cached_passes_conform_with_replaced_computations() {
    for variant in [LlamaVariant::Llama, LlamaVariant::Qwen2] {
        let mut model = extend(variant, 9);
        model.replace(Layer::decoder(0).mlp(), low_rank(1)).unwrap();
        model
            .replace(Layer::decoder(1).attention(), trace(2))
            .unwrap();
        for case in [dense_case(), padded_case()] {
            assert!(assert_cached_hooks_conform(&model, &case).is_empty());
        }
    }
    let mut model = extend(LlamaVariant::Mistral, 10);
    model.replace(Layer::decoder(1).block(), trace(3)).unwrap();
    assert!(assert_cached_hooks_conform(&model, &padded_case()).is_empty());
}

/// Generation runs the added layers and their hooks on every token.
#[test]
fn generation_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, None, Some(8), Some(25)],
        &[None, None, Some(5), Some(30), Some(9)],
    ];
    let mut model = extend(LlamaVariant::Qwen2, 11);
    add_everywhere(&mut model);
    assert_generation_hooks_conform(&model, &HookCase::new(&rows, 5).chunked(2), 5, VOCABULARY);
}

/// The stages of an extended model add up to its stateless pass.
///
/// A recurrence runs in every stage, so each of them has to know the padding of the text,
/// in front as well as behind.
#[test]
fn stages_run_the_layers_of_their_blocks() {
    let mut model = extend(LlamaVariant::Llama, 12);
    let place = Stack::Decoder.embedding();
    let edited = model.insert(place.clone(), low_rank(3)).unwrap();
    let traced = model.insert(place, trace(4)).unwrap();
    assert!(model.layer(edited).is_some());
    add_everywhere(&mut model);
    let options = ForwardOptions {
        hidden_states: true,
        ..ForwardOptions::default()
    };
    for valid in [
        [[false, true, true, true], [true; 4]],
        [[true, true, false, false], [true; 4]],
    ] {
        let tokens = input(
            ints([[3, 17, 8, 25], [12, 5, 30, 9]]),
            Some(mask(valid)),
            None,
        );
        let mut hooks = Hooks::new();
        let embedded = hooks.capture(traced.output());
        let complete = model
            .forward_with_hooks(tokens.clone(), &options, &mut hooks)
            .unwrap();
        // The library zeroes the result of a layer at padding, so all entries are defined.
        let state = model.embed(tokens).unwrap();
        let embedded = host(hooks.get(&embedded).unwrap());
        assert!(max_gap(&host(state.hidden.clone()), &embedded) < 1e-6);
        let state = model.run_layers(state, 0..1).unwrap();
        let state = model.run_layers(state, 1..model.num_layers()).unwrap();
        let state = model.normalize(state).unwrap();
        let expected = host(complete.final_hidden_state.unwrap());
        assert!(max_gap(&host(state.hidden), &expected) < 1e-6);
    }
}

// Tokens as a layer sees them.

/// A layer that reports its positions and mask as its output.
#[derive(Module, Debug)]
struct Report<B: Backend> {
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl<B: Backend> TokenLayer for Report<B> {
    /// Any backend.
    type Backend = B;

    /// Returns `position + 1` in the first channel and the context extent in the second.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let context = step.context()?;
        assert_eq!(context.token_mask.is_some(), step.valid().is_some());
        let position: Tensor<B, 3> = insert_axis(step.positions().float(), 2);
        let position = position + 1.0;
        let extent = position.full_like(context.evaluated_context as f32);
        let rest = hidden.zeros_like().narrow(2, 2, WIDTH - 2);
        Ok(Tensor::cat(vec![position, extent, rest], 2))
    }
}

/// Positions count a row's own tokens in every kind of pass, and padding reads as zero.
#[test]
fn positions_continue_through_the_cache() {
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 13));
    let report = Report {
        backend: core::marker::PhantomData,
    };
    let added = model
        .insert(Layer::decoder(0).residual_post(), report)
        .unwrap();
    let prompt = || {
        input(
            ints([[0, 0, 8, 25], [0, 5, 30, 9]]),
            Some(mask([
                [false, false, true, true],
                [false, true, true, true],
            ])),
            None,
        )
    };
    let options = ForwardOptions::default();
    let read = |hooks: &Hooks<'_, B>, capture| {
        let report: Tensor<B, 3> = hooks.get(capture).unwrap();
        let tokens = report.dims()[1];
        let values = host(report.narrow(2, 0, 2));
        let rows = values.chunks(2 * tokens);
        rows.map(|row| row.chunks(2).map(|entry| [entry[0], entry[1]]).collect())
            .collect::<Vec<Vec<[f32; 2]>>>()
    };
    // Entries are `[position + 1, extent]`; the extent covers the longest row.
    let none = [0.0, 0.0];
    let expected = vec![
        vec![none, none, [1.0, 3.0], [2.0, 3.0]],
        vec![none, [1.0, 3.0], [2.0, 3.0], [3.0, 3.0]],
    ];
    let mut hooks = Hooks::new();
    let capture = hooks.capture(added.output());
    model
        .forward_with_hooks(prompt(), &options, &mut hooks)
        .unwrap();
    assert_eq!(read(&hooks, &capture), expected);

    let cache = CacheConfig::new(2, 6).unwrap();
    let mut state = model
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    model
        .prefill_with_hooks(prompt(), &mut state, &options, &mut hooks)
        .unwrap();
    assert_eq!(read(&hooks, &capture), expected);
    // The first row has finished; only the second one reads another token.
    let step = DecodeInput::new(ints([[0], [21]])).with_mask(mask([[false], [true]]));
    model
        .decode_with_hooks(step, &mut state, &options, &mut hooks)
        .unwrap();
    assert_eq!(read(&hooks, &capture), vec![vec![none], vec![[4.0, 4.0]]]);
}

// Decode states.

/// Reads the average of a state's only recurrent layer.
fn average_of<S>(state: &ExtendedDecodeState<S, Option<Average<B>>>) -> Vec<f32> {
    host(state.layers()[0].as_ref().unwrap().0.clone())
}

/// Reorder, truncate, and reset reach the layers' states, and a refusal changes nothing.
#[test]
fn state_operations_are_all_or_nothing() {
    let mut model = extend(LlamaVariant::Llama, 14);
    model
        .insert(Layer::decoder(1).residual_post(), trace(1))
        .unwrap();
    let options = ForwardOptions::default();
    let cache = CacheConfig::new(2, 8).unwrap();
    let mut state = model
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    let prompt = input(ints([[3, 17, 8], [12, 5, 30]]), None, None);
    model.prefill(prompt, &mut state, &options).unwrap();
    let before = average_of(&state);

    // The average cannot run backwards, so the cache keeps its tokens as well.
    let refused = error(state.truncate(&[2, 2]));
    for part in [
        "decoder.added.0: ",
        "cannot forget",
        "`LayerState::truncate` for",
        "Average",
    ] {
        assert!(refused.contains(part), "{refused}");
    }
    assert_eq!(state.lengths(), [3, 3]);
    assert_eq!(average_of(&state), before);
    state.truncate(&[3, 3]).unwrap();
    for indices in [&[0, 2][..], &[0][..]] {
        assert!(state.reorder(indices).is_err());
        assert_eq!(average_of(&state), before);
    }

    state.reorder(&[1, 0]).unwrap();
    let (first, second) = before.split_at(WIDTH);
    assert_eq!(average_of(&state), [second, first].concat());
    let next = |rows: [i64; 2]| DecodeInput::new(ints([[rows[0]], [rows[1]]]));
    let swapped = model.decode(next([9, 25]), &mut state, &options).unwrap();
    let text = input(ints([[12, 5, 30, 9], [3, 17, 8, 25]]), None, None);
    let complete = model.forward(text, &options).unwrap();
    assert!(max_gap(&host(swapped.logits), &host(complete.logits)) < 2e-5);

    state.reset().unwrap();
    assert_eq!(state.lengths(), [0, 0]);
    assert!(average_of(&state).iter().all(|&value| value == 0.0));
}

/// Layers without a memory are served: every request gets what it generates alone.
#[test]
fn layers_without_a_memory_are_served() {
    let mut model = extend(LlamaVariant::Llama, 16);
    model
        .insert(Layer::decoder(0).residual_post(), low_rank(1))
        .unwrap();
    model.wrap(Layer::decoder(1).mlp(), around(3)).unwrap();
    let device = Default::default();
    let context = 20;
    let mut config = EngineConfig::new(VOCABULARY, context);
    config.slots = 3;
    config.prompt_tokens = 4;
    config.minimum_reuse = 2;
    let mut engine = Engine::new(&model, config, &device).unwrap();
    let requests: Vec<_> = (0..8_u32)
        .map(|index| {
            let own = (0..=index % 5).map(|place| (3 + 7 * index + 11 * place) % 31);
            let prompt: Vec<u32> = [2, 9, 4].into_iter().chain(own).collect();
            let generation = GenerationConfig {
                max_new_tokens: 4 + index as usize,
                ..GenerationConfig::default()
            };
            let request = Request::new(prompt.clone(), generation.clone());
            (engine.submit(request).unwrap(), prompt, generation)
        })
        .collect();
    let mut served = std::collections::HashMap::<_, Vec<u32>>::new();
    while !engine.is_idle() {
        for event in engine.step() {
            match event {
                Event::Token {
                    request, token_id, ..
                } => served.entry(request).or_default().push(token_id),
                Event::Failed { request, error } => panic!("{request:?}: {error}"),
                _ => {}
            }
        }
    }
    assert!(engine.statistics().reused_tokens > 0);
    for (id, prompt, generation) in requests {
        let ids: Vec<i64> = prompt.iter().map(|&token| i64::from(token)).collect();
        let ids = Tensor::from_data(TensorData::new(ids, [1, prompt.len()]), &device);
        let request = CausalGenerationRequest {
            prompt: CausalLmInput::new(ids),
            cache: CacheConfig::new(1, context).unwrap(),
            generation,
            prefill_chunk_size: None,
            vocabulary_size: VOCABULARY,
        };
        let alone = generate_causal(&model, request).unwrap();
        assert_eq!(served[&id], alone.sequences[0].token_ids, "{prompt:?}");
    }
}

/// A layer that remembers tokens cannot be served, which the engine says at once.
#[test]
fn layers_with_a_memory_refuse_operations_on_single_rows() {
    let mut model = extend(LlamaVariant::Llama, 17);
    model
        .insert(Layer::decoder(1).residual_post(), trace(1))
        .unwrap();
    let device = Default::default();
    let refused = error(Engine::new(
        &model,
        EngineConfig::new(VOCABULARY, 8),
        &device,
    ));
    assert!(refused.contains("remembers earlier tokens"), "{refused}");

    let cache = CacheConfig::new(2, 8).unwrap();
    let mut state = model.new_decode_state_for(cache, &device).unwrap();
    let prompt = input(ints([[3, 17, 8], [12, 5, 30]]), None, None);
    let options = ForwardOptions::default();
    model.prefill(prompt, &mut state, &options).unwrap();
    let before = average_of(&state);
    assert!(state.clear_rows(&[0]).is_err());
    assert!(state.copy_rows_within(&[RowCopy::whole(0, 1)]).is_err());
    assert!(state.focus_rows(0..1).is_err());
    assert!(!state.keeps_every_prefix() && !state.decode_matches_prefill());
    assert_eq!(state.lengths(), [3, 3]);

    // A copy has the averages, too, and goes its own way.
    let mut fork = state.fork().unwrap();
    let next = DecodeInput::new(ints([[9], [25]]));
    model.decode(next, &mut fork, &options).unwrap();
    assert_eq!(state.lengths(), [3, 3]);
    assert_eq!(fork.lengths(), [4, 4]);
    assert_eq!(average_of(&state), before);
    assert_ne!(average_of(&fork), before);
}

/// A state only works with the layers it was allocated for.
#[test]
fn a_state_belongs_to_its_layers() {
    let mut model = extend(LlamaVariant::Llama, 15);
    let cache = CacheConfig::new(1, 8).unwrap();
    let mut state = model
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    model
        .insert(Layer::decoder(0).residual_post(), low_rank(1))
        .unwrap();
    let prompt = input(ints([[3, 17]]), None, None);
    let options = ForwardOptions::default();
    let refused = error(model.prefill(prompt, &mut state, &options));
    assert!(refused.contains("other added layers"), "{refused}");
}

// Precision, parameters, and training.

/// A layer computes in the type of its first parameter, whatever the model's is.
#[test]
fn a_layer_keeps_its_own_precision() {
    /// Requires its input in double precision and returns it.
    #[derive(Module, Debug)]
    struct Double<B: Backend> {
        /// A double-precision parameter.
        weight: Param<Tensor<B, 1>>,
        /// A parameter in half precision, which decides nothing.
        rest: Param<Tensor<B, 1>>,
    }
    impl<B: Backend> TokenLayer for Double<B> {
        /// Any backend.
        type Backend = B;

        /// Multiplies by one in double precision, also around the original computation.
        fn forward(
            &self,
            hidden: Tensor<B, 3>,
            step: &mut LayerStep<'_, '_, B>,
        ) -> Result<Tensor<B, 3>> {
            assert_eq!(hidden.dtype(), DType::F64);
            assert_eq!(self.rest.val().dtype(), DType::F16);
            let output = step.original(hidden * self.weight.val().unsqueeze())?;
            assert_eq!(output.dtype(), DType::F64);
            Ok(output)
        }
    }
    let tokens = ints([[3, 17, 8]]);
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 16));
    let one = |dtype: DType| {
        let one = Tensor::<B, 1>::ones([1], &Default::default());
        Param::from_tensor(one.cast(dtype))
    };
    let layer = Double {
        weight: one(DType::F64),
        rest: one(DType::F16),
    };
    model.wrap(Layer::decoder(1).mlp(), layer).unwrap();
    assert_eq!(
        logits(&model, tokens.clone()),
        logits(model.model(), tokens)
    );
}

/// A recurrent layer continues its state in the type of its parameters, whatever that is.
///
/// A cached pass may hand the layer a state that differs in the last F32 bit, which can
/// round to the next 16-bit number, so the tolerance is a few of its steps.
#[test]
fn a_state_has_the_precision_of_its_layer() {
    let options = ForwardOptions {
        logits: crate::LogitsSelection::All,
        ..ForwardOptions::default()
    };
    for dtype in [DType::F16, DType::BF16, DType::F64] {
        let step = dtype.finfo().unwrap().epsilon as f32;
        let tolerance = (4.0 * step).max(1e-5);
        let mut model = extend(LlamaVariant::Llama, 26);
        let gain = values::<B, 1>(1, [WIDTH]).val().cast(dtype);
        let layer = Probe::Trace(Trace {
            gain: Param::from_tensor(gain),
        });
        let place = Layer::decoder(1).residual_post();
        model.insert(place, layer).unwrap();
        let text = input(ints([[3, 17, 8, 25, 9]]), None, None);
        let complete = model.forward(text, &options).unwrap();

        let cache = CacheConfig::new(1, 8).unwrap();
        let mut state = model
            .new_decode_state_for(cache, &Default::default())
            .unwrap();
        let prompt = input(ints([[3, 17, 8]]), None, None);
        let prompt = model.prefill(prompt, &mut state, &options).unwrap();
        let rest = DecodeInput::new(ints([[25, 9]]));
        let rest = model.decode(rest, &mut state, &options).unwrap();
        let average = &state.layers()[0].as_ref().unwrap().0;
        assert_eq!(average.dtype(), dtype);
        let cached = [host(prompt.logits), host(rest.logits)].concat();
        let gap = max_gap(&cached, &host(complete.logits));
        assert!(gap < tolerance, "{dtype:?}: {gap}");
    }
}

/// Whatever copies or maps an extended model keeps the layers at their places.
#[test]
fn copies_of_a_model_keep_its_layers() {
    let device = Default::default();
    let tokens = ints([[3, 17, 8, 25]]);
    let mut model = extend(LlamaVariant::Llama, 28);
    let added = add_everywhere(&mut model);
    let places = HookedModel::added_layers(&model);
    let expected = logits(&model, tokens.clone());
    for copy in [
        model.clone().map_model(Module::no_grad),
        model.clone().no_grad(),
        model.clone().fork(&device),
        model.clone().to_device(&device),
    ] {
        assert_eq!(HookedModel::added_layers(&copy), places);
        for layer in &added {
            assert!(copy.layer(*layer).is_some(), "{layer}");
        }
        assert!(max_gap(&logits(&copy, tokens.clone()), &expected) < 1e-5);
    }
}

/// With the model frozen, gradients reach every added layer and nothing else.
#[cfg(feature = "autodiff")]
#[test]
fn only_the_added_layers_train() {
    use burn::{backend::Autodiff, module::AutodiffModule, optim::GradientsParams, tensor::Int};

    use crate::{CausalLmInput, models::llama::LlamaForCausalLm};

    /// The differentiable test backend.
    type Ad = Autodiff<B>;
    let model = LlamaForCausalLm::<Ad>::from_inner(tiny_model(LlamaVariant::Llama, 18));
    let mut model = ExtendedModel::<Ad, _, Probe<Ad>>::new(model).map_model(Module::no_grad);
    model
        .insert(Layer::decoder(0).residual_post(), low_rank(1))
        .unwrap();
    model
        .insert(Layer::decoder(1).attention_input(), trace(2))
        .unwrap();
    model.wrap(Layer::decoder(2).mlp(), around(3)).unwrap();
    let tokens = Tensor::<Ad, 2, Int>::from_data([[3, 17, 8, 25]], &Default::default());
    let output = model
        .forward(CausalLmInput::new(tokens), &ForwardOptions::default())
        .unwrap();
    let loss = output.logits.powi_scalar(2).mean();
    let gradients = GradientsParams::from_grads(loss.backward(), &model);
    // Two matrices, one gain, one scale, and one bias.
    assert_eq!(gradients.len(), 5);
}

/// Adapters address the original model, whether they come before or after the layers.
#[test]
fn adapters_attach_to_the_original_model() {
    use crate::adapter::{AdapterTargets, RowScales, test_support::full_set};

    let tokens = ints([[3, 17, 8, 25], [12, 5, 30, 9]]);
    let mut extended = extend(LlamaVariant::Llama, 21);
    add_everywhere(&mut extended);
    let plain = logits(&extended, tokens.clone());
    let layout = extended.adapter_layout().unwrap();
    assert_eq!(layout, extended.model().adapter_layout().unwrap());
    assert_eq!(extended.activation_dtype(), DType::F32);
    let set = full_set("style", &layout, 2, 0.5, 0.0);
    extended.attach(&set).unwrap();
    let adapted = logits(&extended, tokens.clone());
    assert!(max_gap(&adapted, &plain) > 1e-3);

    let mut model = tiny_model(LlamaVariant::Llama, 21);
    model.attach(&set).unwrap();
    let mut other = ExtendedModel::new(model);
    add_everywhere(&mut other);
    assert_eq!(logits(&other, tokens.clone()), adapted);

    // The second row alone uses the adapter, also after a prompt pass.
    let scales = RowScales::one_each(&[None, Some("style")]);
    extended.set_row_scales(&scales).unwrap();
    let mixed = logits(&extended, tokens.clone());
    let half = mixed.len() / 2;
    assert!(max_gap(&mixed[..half], &plain[..half]) < 1e-5);
    assert!(max_gap(&mixed[half..], &adapted[half..]) < 1e-5);
    let options = ForwardOptions::default();
    let cache = CacheConfig::new(2, 4).unwrap();
    let mut state = extended
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    let prompt = tokens.clone().slice([0..2, 0..3]);
    extended
        .prefill(input(prompt, None, None), &mut state, &options)
        .unwrap();
    let step = DecodeInput::new(tokens.clone().slice([0..2, 3..4]));
    let step = host(extended.decode(step, &mut state, &options).unwrap().logits);
    let width = step.len() / 2;
    let last = |row: usize| &mixed[(row + 1) * half - width..(row + 1) * half];
    assert!(max_gap(&step[..width], last(0)) < 1e-5);
    assert!(max_gap(&step[width..], last(1)) < 1e-5);

    extended.detach("style").unwrap();
    assert_eq!(logits(&extended, tokens), plain);
}

/// Training an adapter leaves the original matrices and the added layers alone.
#[cfg(feature = "autodiff")]
#[test]
fn adapters_train_behind_added_layers() {
    use crate::{
        CausalLmInput,
        adapter::{AdapterTargets, LoraConfig, train_only_adapters},
        models::llama::LlamaForCausalLm,
    };
    use burn::{backend::Autodiff, module::AutodiffModule, optim::GradientsParams, tensor::Int};

    /// The differentiable test backend.
    type Ad = Autodiff<B>;
    let model = LlamaForCausalLm::<Ad>::from_inner(tiny_model(LlamaVariant::Llama, 22));
    let mut model = ExtendedModel::<Ad, _, Probe<Ad>>::new(model);
    model
        .insert(Layer::decoder(1).residual_post(), low_rank(1))
        .unwrap();
    let config = LoraConfig::new(2, 4.0).with_modules(["q_proj"]);
    let set = config.init("style", &model).unwrap();
    let adapted = model.attach(&set).unwrap().projections;
    let model = train_only_adapters(model, |_| true).unwrap();
    let tokens = Tensor::<Ad, 2, Int>::from_data([[3, 17, 8, 25]], &Default::default());
    let output = model
        .forward(CausalLmInput::new(tokens), &ForwardOptions::default())
        .unwrap();
    let loss = output.logits.powi_scalar(2).mean();
    let gradients = GradientsParams::from_grads(loss.backward(), &model);
    // Two factors for every adapted projection.
    assert_eq!(gradients.len(), 2 * adapted);
}

// Rejected places and misbehaving layers.

/// A layer needs a place that exists and holds one state per token.
#[test]
fn unknown_places_are_rejected() {
    let mut model = extend(LlamaVariant::Llama, 19);
    let missing = error(model.insert(Layer::decoder(3).residual_post(), low_rank(1)));
    assert!(missing.contains("emits no such activation"), "{missing}");
    let axes = [Axis::Batch, Axis::Head, Axis::Channel];
    let heads = error(model.insert(Point::custom("heads", axes), low_rank(1)));
    assert!(
        heads.contains("one state per batch row and token"),
        "{heads}"
    );
    for result in [
        model.replace(Layer::decoder(3).mlp(), low_rank(1)),
        model.wrap(Layer::encoder(0).mlp(), around(1)),
    ] {
        let missing = error(result);
        assert!(missing.contains("offers no such computation"), "{missing}");
    }
    assert!(model.layers().is_empty());
}

/// A layer after the numbers of the experts could change nothing, so none may be added.
#[test]
fn a_layer_cannot_follow_a_read_only_point() {
    let mut model = ExtendedModel::new(gpt_oss::tiny_model(1));
    let refused = error(model.insert(Layer::decoder(0).expert_ids(), low_rank(1)));
    assert!(refused.contains("mlp.expert_ids"), "{refused}");
    assert!(refused.contains("never reads it"), "{refused}");
    assert!(model.layers().is_empty());
    let network = Layer::decoder(0).mlp_output();
    model.insert(network, low_rank(1)).unwrap();
}

/// Replacing a computation must not silence a layer that runs inside it.
#[test]
fn a_replacement_must_not_silence_another_layer() {
    let block = Layer::decoder(1);
    let mut model = extend(LlamaVariant::Llama, 20);
    let inside = model.insert(block.mlp_activation(), wide(1)).unwrap();
    let behind = model.insert(inside.output(), wide(2)).unwrap();
    for component in [block.mlp(), block.block()] {
        let refused = error(model.replace(component, low_rank(3)));
        let reason = format!("{inside} runs inside this computation and would never run again");
        assert!(refused.contains(&reason), "{refused}");
    }
    // Other computations and the places around this one stay available.
    model.replace(block.attention(), low_rank(3)).unwrap();
    model.insert(block.mlp_output(), low_rank(4)).unwrap();
    model.wrap(block.mlp(), around(5)).unwrap();
    assert!(
        logits(&model, ints([[3, 17]]))
            .iter()
            .all(|x| x.is_finite())
    );
    assert_eq!(behind, Stack::Decoder.added(1));

    // A replaced computation can still be wrapped, but not replaced again.
    let twice = error(model.replace(block.attention(), low_rank(6)));
    assert!(twice.contains("decoder.added.2"), "{twice}");
    model.wrap(block.attention(), around(6)).unwrap();
    // The parts of a replaced block no longer exist.
    let mut model = extend(LlamaVariant::Llama, 20);
    model.replace(block.block(), low_rank(1)).unwrap();
    assert!(model.wrap(block.mlp(), around(1)).is_err());
    assert!(model.insert(block.mlp_output(), low_rank(1)).is_err());
}

/// Builds a low-rank edit for the 24 channels of the tiny MLP.
fn wide(seed: u64) -> Probe<B> {
    Probe::LowRank(LowRank {
        read: values(seed, [24, 3]),
        write: values(seed + 1, [3, 24]),
    })
}

/// An action on a point that no longer exists fails before any computation.
#[test]
fn actions_inside_a_replaced_computation_are_rejected() {
    let mut model = extend(LlamaVariant::Llama, 21);
    model.replace(Layer::decoder(1).mlp(), low_rank(1)).unwrap();
    let mut hooks = Hooks::new();
    hooks.capture(Layer::decoder(1).mlp_activation());
    let tokens = input(ints([[3, 17]]), None, None);
    let refused = error(model.forward_with_hooks(tokens, &ForwardOptions::default(), &mut hooks));
    assert!(refused.contains("decoder.layers.1.mlp"), "{refused}");
    assert!(refused.contains("replaces"), "{refused}");
}

/// Residual states, all of them of tokens.
struct States(
    /// Activations `[batch, token, channel]`.
    Tensor<B, 3>,
);

impl MaskedInput<B> for States {
    /// Finds no padding.
    fn token_mask(&self, _stack: Stack) -> Option<&TokenMask<B>> {
        None
    }
}

/// A model of one recurrent mixer, which consumers can replace.
#[derive(Module, Debug)]
struct Recurrent<B: Backend> {
    /// The mixer.
    mixer: GatedDeltaNet<B>,
}

impl HookedModel<B> for Recurrent<B> {
    /// The states that enter the mixer.
    type Input = States;
    /// The states that leave it.
    type Output = Tensor<B, 3>;

    /// Lists the points of the mixer between its input and output.
    fn activation_points(&self) -> Result<Vec<PointInfo>> {
        let layer = Layer::decoder(0);
        let inner = self.mixer.activation_points(layer.recurrence());
        let (input, output) = (layer.mixer_input(), layer.mixer_output());
        Ok([vec![input.info()], inner, vec![output.info()]].concat())
    }

    /// Offers the mixer.
    fn components(&self) -> Result<Vec<Component>> {
        Ok(vec![Layer::decoder(0).attention()])
    }

    /// Runs the mixer where a layer can take it over.
    fn forward_with_hooks(
        &self,
        input: States,
        _options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let layer = Layer::decoder(0);
        hooks.run(self.activation_points()?, |hooks| {
            let hidden = hooks.apply(layer.mixer_input(), input.0)?;
            let mixed = hooks.around(layer.attention(), hidden, |hidden, hooks| {
                let points = layer.recurrence();
                self.mixer.forward_with_hooks(hidden, None, points, hooks)
            })?;
            hooks.apply(layer.mixer_output(), mixed)
        })
    }
}

/// A layer instead of a recurrent mixer takes the points of the recurrence away, and one
/// around the mixer keeps them.
#[test]
fn a_replaced_mixer_shows_no_recurrence() {
    let mixer = mixer_host::delta_net(GatedDeltaNetConfig::new(WIDTH, 1, 2, 4, 4), 5);
    let model = Recurrent { mixer };
    let component = Layer::decoder(0).attention();
    let decay = Layer::decoder(0).recurrence().decay();
    let states = || States(mixer_host::states([1, 3, WIDTH], 6));

    let mut wrapped = ExtendedModel::new(model.clone());
    wrapped.wrap(component, around(1)).unwrap();
    let mut hooks = Hooks::new();
    let decays = hooks.capture(&decay);
    let options = ForwardOptions::default();
    wrapped
        .forward_with_hooks(states(), &options, &mut hooks)
        .unwrap();
    assert_eq!(hooks.get(&decays).unwrap().dims(), [1, 2, 3]);

    let mut replaced = ExtendedModel::new(model);
    let added = replaced.replace(component, low_rank(1)).unwrap();
    let layer = Layer::decoder(0);
    let (input, output) = (layer.mixer_input(), layer.mixer_output());
    let expected = [
        input.info(),
        latents(added).info(),
        added.output().info(),
        output.info(),
    ];
    assert_eq!(HookedModel::activation_points(&replaced).unwrap(), expected);
    let refused = error(replaced.forward_with_hooks(states(), &options, &mut hooks));
    assert!(refused.contains("replaces"), "{refused}");
}

/// What a misbehaving layer does.
#[derive(Clone, Copy, Debug)]
enum Fault {
    /// Returns an error of its own.
    Fails,
    /// Drops the last token.
    Shortens,
    /// Runs the original computation twice.
    RunsTwice,
    /// Leaves the original computation out.
    Skips,
    /// Runs the original computation on fewer tokens.
    ShortensOriginal,
    /// Lists a point of the model instead of its own.
    BorrowsPoint,
    /// Lists a point twice.
    RepeatsPoint,
    /// Lists its result, which the library adds itself.
    ListsOutput,
}

/// A layer with one fault.
#[derive(Module, Debug)]
struct Faulty<B: Backend> {
    /// The fault.
    #[module(skip)]
    fault: Fault,
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl Faulty<B> {
    /// Builds a layer that misbehaves as `fault` says.
    const fn new(fault: Fault) -> Self {
        Self {
            fault,
            backend: core::marker::PhantomData,
        }
    }
}

impl<B: Backend> TokenLayer for Faulty<B> {
    /// Any backend.
    type Backend = B;

    /// Lists what the last three faults list.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        match self.fault {
            Fault::BorrowsPoint => vec![Layer::decoder(0).mlp_output().info()],
            Fault::RepeatsPoint => vec![latents(layer).info(); 2],
            Fault::ListsOutput => vec![layer.output().info()],
            _ => Vec::new(),
        }
    }

    /// Misbehaves.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let tokens = hidden.dims()[1];
        match self.fault {
            Fault::Fails => Err(Error::BackendCapability("out of order".into())),
            Fault::Shortens => Ok(hidden.narrow(1, 0, tokens - 1)),
            Fault::RunsTwice => {
                let once = step.original(hidden)?;
                step.original(once)
            }
            Fault::ShortensOriginal => step.original(hidden.narrow(1, 0, tokens - 1)),
            _ => Ok(hidden),
        }
    }
}

/// Every fault stops the pass with an error that names the place, and leaves the cache alone.
#[test]
fn misbehaving_layers_are_reported() {
    let component = Layer::decoder(1).mlp();
    for (fault, expected) in [
        (Fault::Fails, "out of order"),
        (Fault::Shortens, "must keep the shape"),
        (Fault::RunsTwice, "only once per pass"),
        (Fault::Skips, "did not run it"),
        (Fault::ShortensOriginal, "needs an input of shape"),
    ] {
        let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 22));
        model.wrap(component, Faulty::new(fault)).unwrap();
        let options = ForwardOptions::default();
        let prompt = || input(ints([[3, 17, 8]]), None, None);
        let stateless = model.forward(prompt(), &options);
        assert!(
            matches!(&stateless, Err(Error::Intervention { .. })),
            "{fault:?}"
        );
        let message = error(stateless);
        assert!(message.contains(expected), "{fault:?}: {message}");

        let cache = CacheConfig::new(1, 4).unwrap();
        let mut state = model
            .new_decode_state_for(cache, &Default::default())
            .unwrap();
        let message = error(model.prefill(prompt(), &mut state, &options));
        assert!(message.contains(expected), "{fault:?}: {message}");
        assert_eq!(state.lengths(), [0]);
    }
}

/// A layer that wraps nothing has no original computation to run.
#[test]
fn only_a_wrapper_has_an_original() {
    let tokens = || input(ints([[3, 17, 8]]), None, None);
    let mut inserted = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 23));
    let place = Layer::decoder(1).mlp_output();
    inserted
        .insert(place, Faulty::new(Fault::RunsTwice))
        .unwrap();
    let mut replacing = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 23));
    replacing
        .replace(Layer::decoder(1).mlp(), Faulty::new(Fault::RunsTwice))
        .unwrap();
    for model in [inserted, replacing] {
        let message = error(model.forward(tokens(), &ForwardOptions::default()));
        assert!(message.contains("wraps no computation"), "{message}");
    }
}

/// A layer's points must carry its own address and be different from each other, so that
/// every name stands for one activation.
#[test]
fn points_must_belong_to_the_layer() {
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 24));
    for (fault, expected) in [
        (Fault::BorrowsPoint, "decoder.added.0"),
        (Fault::RepeatsPoint, "decoder.added.0.latents"),
        (Fault::ListsOutput, "decoder.added.0.output"),
    ] {
        let place = Layer::decoder(1).mlp_output();
        let refused = error(model.insert(place, Faulty::new(fault)));
        assert!(refused.contains(expected), "{fault:?}: {refused}");
        assert!(HookedModel::added_layers(&model).is_empty());
    }
    // The rule also holds for a layer that takes the place of another one.
    let place = Layer::decoder(1).mlp_output();
    let layer = model.insert(place, Faulty::new(Fault::Fails)).unwrap();
    for fault in [Fault::BorrowsPoint, Fault::RepeatsPoint, Fault::ListsOutput] {
        let refused = error(model.set_layer(layer, Faulty::new(fault)));
        assert!(refused.contains("different points"), "{fault:?}: {refused}");
        assert!(matches!(model.layers()[0].fault, Fault::Fails));
    }
}

/// The catalog lists a wrapper's own points behind those of the computation that it runs.
#[test]
fn a_wrappers_points_follow_the_computation_in_the_catalog() {
    /// Emits a point before it runs the original computation.
    #[derive(Module, Debug)]
    struct Early<B: Backend> {
        /// Keeps the backend; the layer has no parameters.
        backend: core::marker::PhantomData<B>,
    }
    impl<B: Backend> TokenLayer for Early<B> {
        /// Any backend.
        type Backend = B;

        /// Lists the input that the layer shows.
        fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
            vec![latents(layer).info()]
        }

        /// Shows its input and runs the computation.
        fn forward(
            &self,
            hidden: Tensor<B, 3>,
            step: &mut LayerStep<'_, '_, B>,
        ) -> Result<Tensor<B, 3>> {
            let hidden = step.apply(latents(step.layer()), hidden)?;
            step.original(hidden)
        }
    }
    let mlp = Layer::decoder(1).mlp();
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 29));
    let early = Early {
        backend: core::marker::PhantomData,
    };
    let layer = model.wrap(mlp, early).unwrap();
    let names = |points: &[PointInfo]| {
        let names = points.iter().map(|point| point.name.clone());
        names.collect::<Vec<_>>()
    };
    let catalog = names(&HookedModel::activation_points(&model).unwrap());
    let place = |point: &PointInfo| catalog.iter().position(|name| *name == point.name);
    let inside = place(&Layer::decoder(1).mlp_activation().info()).unwrap();
    let [early, output, result] = [
        latents(layer).info(),
        layer.output().info(),
        mlp.output().info(),
    ]
    .map(|point| place(&point).unwrap());
    assert!(inside < early);
    assert_eq!([output, result], [early + 1, early + 2]);
}

/// Another layer takes over the address and the place of an added one, which comes back.
#[test]
fn a_layer_can_be_exchanged() {
    let tokens = || ints([[3, 17, 8, 25]]);
    let build = |seed| {
        let mut model = extend(LlamaVariant::Llama, 33);
        let place = Layer::decoder(0).residual_post();
        let address = model.insert(place, low_rank(seed)).unwrap();
        model.insert(address.output(), trace(9)).unwrap();
        (model, address)
    };
    let (mut model, address) = build(1);
    let places = HookedModel::added_layers(&model);
    let first = logits(&model, tokens());
    let second = logits(&build(5).0, tokens());
    assert!(max_gap(&first, &second) > 1e-3);

    let old = model.set_layer(address, low_rank(5)).unwrap();
    assert!(max_gap(&logits(&model, tokens()), &second) < 1e-5);
    assert_eq!(HookedModel::added_layers(&model), places);
    // Nothing else has the parameters of the old layer, so they keep their identifiers.
    let ids = list_param_ids(&old);
    model.set_layer(address, old).unwrap();
    assert!(max_gap(&logits(&model, tokens()), &first) < 1e-5);
    assert_eq!(list_param_ids(model.layer(address).unwrap()), ids);
}

/// An exchange that another layer would not survive is refused, and so is a wrong address.
#[test]
fn an_exchange_takes_no_place_away() {
    let mut model = extend(LlamaVariant::Llama, 34);
    let place = Layer::decoder(0).residual_post();
    let address = model.insert(place.clone(), low_rank(1)).unwrap();
    let narrow = Probe::LowRank(LowRank {
        read: values(3, [3, 3]),
        write: values(4, [3, 3]),
    });
    model.insert(latents(address), narrow).unwrap();
    let refused = error(model.set_layer(address, trace(1)));
    for part in [
        "decoder.added.0.latents",
        "decoder.added.1 runs after this activation",
    ] {
        assert!(refused.contains(part), "{refused}");
    }
    assert!(matches!(model.layer(address), Some(Probe::LowRank(_))));
    model.set_layer(address, low_rank(2)).unwrap();

    // A block, a layer of the model inside, and nothing at all.
    let mut outer = ExtendedModel::new(model);
    let own = outer.insert(place, low_rank(5)).unwrap();
    for other in [Layer::decoder(0), address, Stack::Decoder.added(7)] {
        let refused = error(outer.set_layer(other, low_rank(6)));
        for part in [
            other.to_string().as_str(),
            "holds no added layer at this address",
        ] {
            assert!(refused.contains(part), "{refused}");
        }
    }
    // Nothing follows the latents of this one.
    outer.set_layer(own, trace(1)).unwrap();
}

/// Parts, addresses, and mutable access lead to the same layers.
#[test]
fn layers_are_found_by_address() {
    let mut model = extend(LlamaVariant::Llama, 25);
    let added = add_everywhere(&mut model);
    assert!(matches!(model.layer(added[1]), Some(Probe::Trace(_))));
    assert!(model.layer(Layer::decoder(0)).is_none());
    assert!(model.layer(Stack::Decoder.added(6)).is_none());
    let places = HookedModel::added_layers(&model);
    assert_eq!(
        places.iter().map(|added| added.layer).collect::<Vec<_>>(),
        added
    );
    assert_eq!(places[2].place, Place::Wrapping(Layer::decoder(1).mlp()));

    // Addresses go on counting in a model around this one, which holds only its own layers.
    let mut nested = ExtendedModel::<B, _, Probe<B>>::new(model.clone());
    let place = Layer::decoder(0).residual_post();
    let outer = nested.insert(place, around(7)).unwrap();
    assert!(matches!(nested.layer(outer), Some(Probe::Around(_))));
    assert!(added.iter().all(|&layer| nested.layer(layer).is_none()));
    assert!(nested.model().layer(outer).is_none());

    let (original, layers) = model.into_parts();
    assert_eq!(layers.len(), 6);
    assert!(HookedModel::added_layers(&original).is_empty());
}
