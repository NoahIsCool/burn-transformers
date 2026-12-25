//! Tests of extended models on tiny Llama and Gemma checkpoints.
//!
//! The strongest check is the conformance suite of `models::shared::hook_conformance`:
//! an extended model has to pass it like a built-in one, which covers captures,
//! edits, failures, and generation at every point, those of the added layers
//! included. The other tests compare an added layer with the same computation done
//! through hooks, and pin the rules for places, states, and errors.

use burn::{
    module::{Module, Param},
    tensor::{DType, Int, Tensor, TensorData, backend::Backend},
};
use proptest::{prelude::*, sample::Index};

use super::*;
use crate::{
    CausalLmInput, DecodeInput, ForwardOptions,
    architecture::{
        CausalLanguageModel, DecodeState, HookedCausalLanguageModel, MaskedInput, StagedModel,
        TokenMask,
    },
    cache::CacheConfig,
    delta_net::{GatedDeltaNet, GatedDeltaNetConfig},
    intervention::Hooks,
    models::{
        gemma::{GemmaVariant, model::test_support as gemma},
        gpt_oss::model::test_support as gpt_oss,
        llama::{
            LlamaForCausalLm, LlamaVariant,
            model::test_support::{B, VOCABULARY, host, input, ints, mask, max_gap, tiny_model},
        },
        shared::{
            hook_conformance::{
                HookCase, assert_cached_attentions_conform, assert_cached_hooks_conform,
                assert_catalog_order, assert_generation_hooks_conform,
            },
            mixer_host,
            test_support::deterministic_parameters,
        },
    },
};

/// Width of the tiny models' residual stream.
const WIDTH: usize = 16;

// Layers under test.

/// A small set of layers whose computations differ in what they use of a step.
#[derive(Module, Debug)]
enum Probe<B: Backend> {
    /// `h + W(R h)` through three latent channels, which are a point of the layer.
    LowRank(LowRank<B>),
    /// Runs the wrapped computation on a scaled input and adds a bias to its result.
    Around(Around<B>),
    /// Adds an exponential average of the row's earlier states.
    Trace(Trace<B>),
}

/// Parameters of a low-rank edit.
#[derive(Module, Debug)]
struct LowRank<B: Backend> {
    /// Residual to latent, `[16, 3]`.
    read: Param<Tensor<B, 2>>,
    /// Latent to residual, `[3, 16]`.
    write: Param<Tensor<B, 2>>,
}

/// Parameters of a wrapper.
#[derive(Module, Debug)]
struct Around<B: Backend> {
    /// Factor of the input, `[16]`.
    scale: Param<Tensor<B, 1>>,
    /// Addend of the output, `[16]`.
    bias: Param<Tensor<B, 1>>,
}

/// Parameters of a recurrent layer.
#[derive(Module, Debug)]
struct Trace<B: Backend> {
    /// Weight of the average, `[16]`.
    gain: Param<Tensor<B, 1>>,
}

/// The average after each row's latest token.
#[derive(Clone, Debug)]
struct Average<B: Backend>(
    /// Averages, `[batch, 1, 16]`.
    Tensor<B, 3>,
);

/// Uploads values in `(-0.5, 0.5)` that depend only on `seed` and the position.
fn values<B: Backend, const D: usize>(seed: u64, shape: [usize; D]) -> Param<Tensor<B, D>> {
    let count = shape.iter().product::<usize>() as u64;
    let values = (0..count)
        .map(|index| ((seed * 37 + index * 61) % 97) as f32 / 97.0 - 0.5)
        .collect::<Vec<_>>();
    Param::from_data(TensorData::new(values, shape), &Default::default())
}

/// Builds the low-rank edit of `seed`.
fn low_rank<B: Backend>(seed: u64) -> Probe<B> {
    Probe::LowRank(LowRank {
        read: values(seed, [WIDTH, 3]),
        write: values(seed + 1, [3, WIDTH]),
    })
}

/// Builds the wrapper of `seed`.
fn around<B: Backend>(seed: u64) -> Probe<B> {
    Probe::Around(Around {
        scale: values(seed, [WIDTH]),
        bias: values(seed + 1, [WIDTH]),
    })
}

/// Builds the recurrent layer of `seed`.
fn trace<B: Backend>(seed: u64) -> Probe<B> {
    Probe::Trace(Trace {
        gain: values(seed, [WIDTH]),
    })
}

/// Addresses the latents of a low-rank edit.
fn latents(layer: Layer) -> Point<3> {
    layer.point("latents", [Axis::Batch, Axis::Token, Axis::Channel])
}

impl<B: Backend> LayerState for Average<B> {
    /// Returns to the average of no token.
    fn reset(&mut self) -> Result<()> {
        self.0 = self.0.zeros_like();
        Ok(())
    }

    /// Gathers rows.
    fn reorder(&mut self, rows: &[usize]) -> Result<()> {
        let rows = rows.iter().map(|&row| row as i64).collect::<Vec<_>>();
        let count = rows.len();
        let rows = Tensor::from_data(TensorData::new(rows, [count]), &self.0.device());
        self.0 = self.0.clone().select(0, rows);
        Ok(())
    }
}

impl<B: Backend> SequenceLayer for Probe<B> {
    /// Any backend.
    type Backend = B;
    /// Only the recurrent layer remembers anything.
    type State = Option<Average<B>>;

    /// Starts every row at a zero average.
    fn new_state(&self, cache: &CacheConfig, device: &B::Device) -> Result<Self::State> {
        Ok(match self {
            Self::Trace(_) => {
                let shape = [cache.sequence_count(), 1, WIDTH];
                Some(Average(Tensor::zeros(shape, device)))
            }
            _ => None,
        })
    }

    /// Lists the latents of a low-rank edit.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        match self {
            Self::LowRank(_) => vec![latents(layer).info()],
            _ => Vec::new(),
        }
    }

    /// Runs the variant's computation.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        state: Option<&mut Self::State>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        match self {
            Self::LowRank(edit) => {
                let latent = hidden.clone().matmul(edit.read.val().unsqueeze());
                let latent = step.apply(latents(step.layer()), latent)?;
                Ok(hidden + latent.matmul(edit.write.val().unsqueeze()))
            }
            Self::Around(wrapper) => {
                let output = step.original(hidden * wrapper.scale.val().unsqueeze())?;
                Ok(output + wrapper.bias.val().unsqueeze())
            }
            Self::Trace(layer) => {
                let state = state.map(|state| state.as_mut().expect("the layer's own state"));
                let average = trace_average(hidden.clone(), state, step);
                Ok(hidden + average * layer.gain.val().unsqueeze())
            }
        }
    }
}

/// Returns `a_t = 0.7 a_{t-1} + 0.3 h_t` over the valid tokens of every row, updating the state.
fn trace_average<B: Backend>(
    hidden: Tensor<B, 3>,
    state: Option<&mut Average<B>>,
    step: &LayerStep<'_, '_, B>,
) -> Tensor<B, 3> {
    let [batch, tokens, width] = hidden.dims();
    let mut average = match &state {
        Some(state) => state.0.clone(),
        None => Tensor::zeros([batch, 1, width], &hidden.device()),
    };
    let mut averages = Vec::with_capacity(tokens);
    for token in 0..tokens {
        let next = average.clone() * 0.7 + hidden.clone().narrow(1, token, 1) * 0.3;
        average = match step.valid() {
            Some(valid) => {
                let real = valid.clone().narrow(1, token, 1).unsqueeze_dim::<3>(2);
                average.mask_where(real.expand([batch, 1, width]), next)
            }
            None => next,
        };
        averages.push(average.clone());
    }
    if let Some(state) = state {
        state.0 = average;
    }
    Tensor::cat(averages, 1)
}

// Texts and helpers.

/// A tiny Llama model with layers of the test's own.
type Extended = ExtendedModel<B, LlamaForCausalLm<B>, Probe<B>>;

/// Extends the seeded tiny model of `variant` without adding a layer.
fn extend(variant: LlamaVariant, seed: u64) -> Extended {
    ExtendedModel::new(tiny_model(variant, seed))
}

/// Adds one layer of every kind at every kind of place.
fn add_everywhere<M>(model: &mut ExtendedModel<B, M, Probe<B>>) -> Vec<Layer>
where
    M: HookedCausalLanguageModel<B> + burn::module::ModuleDisplay,
{
    let (first, second) = (Layer::decoder(0), Layer::decoder(1));
    let edit = model.insert(first.residual_post(), low_rank(1)).unwrap();
    let state = model.insert(second.attention_input(), trace(2)).unwrap();
    let mlp = model.wrap(second.mlp(), around(3)).unwrap();
    let attention = model.wrap(first.attention(), around(4)).unwrap();
    let block = model.wrap(Layer::decoder(2).block(), around(5)).unwrap();
    let last = model.insert(Stack::Decoder.final_norm(), trace(6)).unwrap();
    vec![edit, state, mlp, attention, block, last]
}

/// Two unpadded rows, read in one prompt pass of four tokens and three steps.
fn dense_case() -> HookCase {
    HookCase::new(
        &[
            &[3, 17, 8, 25, 11, 4, 29].map(Some),
            &[12, 5, 30, 9, 21, 14, 7].map(Some),
        ],
        4,
    )
}

/// Left padding, chunks without any token of a row, and a row that ends early.
fn padded_case() -> HookCase {
    let rows: [&[Option<i64>]; 2] = [
        &[
            None,
            None,
            None,
            Some(12),
            Some(5),
            Some(30),
            Some(9),
            Some(21),
        ],
        &[
            None,
            Some(17),
            Some(8),
            Some(25),
            Some(11),
            Some(4),
            None,
            None,
        ],
    ];
    HookCase::new(&rows, 5).chunked(2)
}

/// Reads the logits of a stateless pass.
fn logits<M: CausalLanguageModel<B>>(model: &M, tokens: Tensor<B, 2, Int>) -> Vec<f32> {
    let options = ForwardOptions::default();
    host(
        model
            .forward(input(tokens, None, None), &options)
            .unwrap()
            .logits,
    )
}

/// Reads the logits of a hooked stateless pass.
fn hooked_logits<M>(model: &M, tokens: Tensor<B, 2, Int>, hooks: &mut Hooks<'_, B>) -> Vec<f32>
where
    M: HookedCausalLanguageModel<B>,
{
    let input = input(tokens, None, None);
    let output = model.forward_with_hooks(input, &ForwardOptions::default(), hooks);
    host(output.unwrap().logits)
}

/// Returns the error of `result`, which must have failed.
fn error<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(error) => error.to_string(),
    }
}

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
#[test]
fn a_wrapped_computation_equals_edits_of_its_input_and_output() {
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
        let mut model = extend(LlamaVariant::Olmo2, 3);
        model.wrap(component, around(5)).unwrap();
        let Probe::Around(wrapper) = &model.layers()[0] else {
            unreachable!("the layer that was added");
        };
        let mut hooks = Hooks::new();
        hooks.edit(input, |hidden| hidden * wrapper.scale.val().unsqueeze());
        hooks.edit(output, |hidden| hidden + wrapper.bias.val().unsqueeze());
        let expected = hooked_logits(model.model(), tokens.clone(), &mut hooks);
        let actual = logits(&model, tokens.clone());
        assert!(max_gap(&actual, &expected) < 1e-6, "{component}");
    }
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
#[test]
fn layers_at_one_place_run_in_order() {
    let tokens = ints([[3, 17, 8]]);
    let place = Layer::decoder(0).residual_post();
    let mut model = extend(LlamaVariant::Llama, 5);
    let first = model.insert(place.clone(), low_rank(1)).unwrap();
    let second = model.insert(place, low_rank(2)).unwrap();
    // A layer behind the first one's result runs before the second one.
    let between = model.insert(first.output(), low_rank(3)).unwrap();
    let inner = model.wrap(Layer::decoder(1).mlp(), around(4)).unwrap();
    let outer = model.wrap(Layer::decoder(1).mlp(), around(5)).unwrap();

    let order = std::cell::RefCell::new(Vec::new());
    let mut hooks = Hooks::new();
    for layer in [first, second, between, inner, outer] {
        let order = &order;
        hooks.observe(layer.output(), move |_| order.borrow_mut().push(layer));
    }
    hooked_logits(&model, tokens, &mut hooks);
    drop(hooks);
    assert_eq!(order.into_inner(), [first, between, second, inner, outer]);
    // The catalog lists them in the same order.
    let outputs = HookedModel::activation_points(&model)
        .unwrap()
        .into_iter()
        .filter(|point| point.name.ends_with(".output") && point.name.contains(".added."))
        .collect::<Vec<_>>();
    let expected = [first, between, second, inner, outer].map(|layer| layer.output().info());
    assert_eq!(outputs, expected);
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
        // The sublayers see 16 channels everywhere but between the matrices of an MLP.
        .filter(|point| !point.name.contains("activation") && !point.name.contains("latents"))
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
#[test]
fn stages_run_the_layers_of_their_blocks() {
    let mut model = extend(LlamaVariant::Llama, 12);
    model
        .insert(Stack::Decoder.embedding(), low_rank(3))
        .unwrap();
    add_everywhere(&mut model);
    let tokens = input(
        ints([[0, 17, 8, 25], [12, 5, 30, 9]]),
        Some(mask([[false, true, true, true], [true; 4]])),
        None,
    );
    let options = ForwardOptions {
        hidden_states: true,
        ..ForwardOptions::default()
    };
    let complete = model.forward(tokens.clone(), &options).unwrap();
    let state = model.embed(tokens).unwrap();
    let state = model.run_layers(state, 0..1).unwrap();
    let state = model.run_layers(state, 1..model.num_layers()).unwrap();
    let state = model.normalize(state).unwrap();
    let expected = complete.final_hidden_state.unwrap();
    assert!(max_gap(&host(state.hidden), &host(expected)) < 1e-6);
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
        let [batch, tokens, _] = hidden.dims();
        let context = step.context()?;
        assert_eq!(context.token_mask.is_some(), step.valid().is_some());
        let position = step.positions().float().reshape([batch, tokens, 1]) + 1.0;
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
    assert!(refused.contains("cannot forget"), "{refused}");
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

/// A layer computes in the type of its parameters, whatever the model's is.
#[test]
fn a_layer_keeps_its_own_precision() {
    /// Requires its input in double precision and returns it.
    #[derive(Module, Debug)]
    struct Double<B: Backend> {
        /// A double-precision parameter.
        weight: Param<Tensor<B, 1>>,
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
            let output = step.original(hidden * self.weight.val().unsqueeze())?;
            assert_eq!(output.dtype(), DType::F64);
            Ok(output)
        }
    }
    let tokens = ints([[3, 17, 8]]);
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 16));
    let one = Tensor::<B, 1>::ones([1], &Default::default()).cast(DType::F64);
    let layer = Double {
        weight: Param::from_tensor(one),
    };
    model.wrap(Layer::decoder(1).mlp(), layer).unwrap();
    assert_eq!(
        logits(&model, tokens.clone()),
        logits(model.model(), tokens)
    );
}

/// The added layers can be saved and loaded without the model.
#[test]
fn layers_save_and_load_without_the_model() {
    let tokens = ints([[3, 17, 8, 25]]);
    let mut model = extend(LlamaVariant::Llama, 17);
    add_everywhere(&mut model);
    let expected = logits(&model, tokens.clone());
    let record = model.layers().to_vec().into_record();

    let mut other = extend(LlamaVariant::Llama, 17);
    add_everywhere(&mut other);
    let changed = deterministic_parameters(other.layers().to_vec(), 99);
    other.layers_mut().clone_from_slice(&changed);
    assert!(max_gap(&logits(&other, tokens.clone()), &expected) > 1e-3);
    let restored = other.layers().to_vec().load_record(record);
    other.layers_mut().clone_from_slice(&restored);
    assert_eq!(logits(&other, tokens), expected);
}

/// With the model frozen, gradients reach every added layer and nothing else.
#[cfg(feature = "autodiff")]
#[test]
fn only_the_added_layers_train() {
    use burn::{backend::Autodiff, module::AutodiffModule, optim::GradientsParams};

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
        assert!(refused.contains("would never run again"), "{refused}");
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
    /// Emits a point of the model instead of its own.
    BorrowsPoint,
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

    /// Lists a point of the model for the last fault.
    fn activation_points(&self, _layer: Layer) -> Vec<PointInfo> {
        match self.fault {
            Fault::BorrowsPoint => vec![Layer::decoder(0).mlp_output().info()],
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
            Fault::Skips | Fault::BorrowsPoint => Ok(hidden),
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

/// A layer's points must carry its own address, so that two layers never share one.
#[test]
fn points_must_belong_to_the_layer() {
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 24));
    let borrowed = Faulty::new(Fault::BorrowsPoint);
    let refused = error(model.insert(Layer::decoder(1).mlp_output(), borrowed));
    assert!(refused.contains("decoder.added.0"), "{refused}");
    assert!(HookedModel::added_layers(&model).is_empty());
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
    let (original, layers) = model.into_parts();
    assert_eq!(layers.len(), 6);
    assert!(HookedModel::added_layers(&original).is_empty());
}
