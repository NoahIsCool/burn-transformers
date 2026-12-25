//! Tests of the calls of an extended model: which of them reach the added layers, what the
//! layers receive, and what the calls refuse.

use std::sync::{Arc, Mutex};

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
/// The added layers show patterns of their own, which are not among them at any depth.
#[test]
fn attentions_are_those_of_the_original_blocks() {
    /// Requires `expected` from every call of a model.
    fn assert_returns<M: CausalLanguageModel<B>>(model: &M, expected: &Returned) {
        let actual = call_everything(model, &with_attentions());
        for ((logits, attentions), (expected_logits, expected)) in actual.iter().zip(expected) {
            assert!(max_gap(logits, expected_logits) < 1e-5);
            assert_eq!(attentions.len(), expected.len());
            for (actual, expected) in attentions.iter().zip(expected) {
                assert_eq!(actual.0, expected.0);
                assert!(max_gap(&actual.1, &expected.1) < 1e-5);
            }
        }
    }
    let place = Layer::decoder(0).residual_post();
    for variant in [LlamaVariant::Llama, LlamaVariant::Mistral] {
        let model = tiny_model(variant, 41);
        let expected = call_everything(&model, &with_attentions());
        let mut extended = ExtendedModel::<B, _, Identity<B>>::new(model);
        assert_returns(&extended, &expected);
        extended.insert(place.clone(), Identity::NEW).unwrap();
        assert_returns(&extended, &expected);
        let mut nested = ExtendedModel::new(extended);
        nested.insert(place.clone(), Identity::NEW).unwrap();
        assert_returns(&nested, &expected);
    }
}

/// Asking for patterns switches no layer off, not even beside a row that has ended.
#[test]
fn attentions_change_no_logits() {
    let mut model = extend(LlamaVariant::Llama, 41);
    let place = Layer::decoder(0).residual_post();
    model.insert(place, low_rank(1)).unwrap();
    let expected = call_everything(&model, &ForwardOptions::default());
    let actual = call_everything(&model, &with_attentions());
    for (call, ((actual, _), (expected, _))) in actual.iter().zip(&expected).enumerate() {
        let gap = max_gap(actual, expected);
        assert!(gap < 1e-5, "call {call}: {gap}");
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

// Padding.

/// Inputs of a [`Recorder`], one flattened tensor per pass.
type Inputs = Arc<Mutex<Vec<Vec<f32>>>>;

/// Returns its input and keeps a copy.
#[derive(Module, Debug)]
struct Recorder<B: Backend> {
    /// The inputs so far, shared by every copy of the layer.
    #[module(skip)]
    seen: Inputs,
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl<B: Backend> TokenLayer for Recorder<B> {
    /// Any backend.
    type Backend = B;

    /// Records the states of the pass.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        _step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let states = hidden.clone().into_data().to_vec().unwrap();
        self.seen.lock().unwrap().push(states);
        Ok(hidden)
    }
}

/// Splits `[2, 4, 16]` states of [`padded_text`] into those of tokens and those of padding.
fn tokens_and_padding(states: &[f32]) -> [Vec<f32>; 2] {
    let real = [2, 3, 4, 5, 6];
    let pick = |wanted: bool| {
        let columns = states.chunks(WIDTH).enumerate();
        let columns = columns.filter(|(column, _)| real.contains(column) == wanted);
        columns.flat_map(|(_, states)| states.to_vec()).collect()
    };
    [pick(true), pick(false)]
}

/// A layer receives what the model computed, at padding too, unless something zeroed it.
#[test]
fn a_layer_receives_the_activation_as_the_model_computed_it() {
    let place = Layer::decoder(1).mlp_output();
    let seen = Inputs::default();
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 44));
    let recorder = Recorder {
        seen: Arc::clone(&seen),
        backend: core::marker::PhantomData,
    };
    model.insert(place.clone(), recorder.clone()).unwrap();
    let options = ForwardOptions::default();
    let last = || {
        let mut seen = seen.lock().unwrap();
        let states = seen.pop().expect("the layer ran");
        assert!(seen.is_empty(), "once per pass");
        tokens_and_padding(&states)
    };

    model.forward(padded_text(), &options).unwrap();
    let [tokens, padding] = last();
    let states = padding.chunks(WIDTH);
    assert!(
        states
            .map(|state| max_gap(state, &[0.0; WIDTH]))
            .all(|gap| gap > 1e-4)
    );
    // A staged run hands over the same states, and so does a pass with an action behind.
    let state = model.embed(padded_text()).unwrap();
    model.run_layers(state, 0..model.num_layers()).unwrap();
    let staged = last();
    let mut hooks = Hooks::new();
    hooks.capture(Layer::decoder(2).residual_pre());
    model
        .forward_with_hooks(padded_text(), &options, &mut hooks)
        .unwrap();
    for [other_tokens, other_padding] in [staged, last()] {
        assert!(max_gap(&other_tokens, &tokens) < 1e-5);
        assert!(max_gap(&other_padding, &padding) < 1e-5);
    }

    // An action at the place reads zero there, and the layer behind it does too.
    hooks.capture(place.clone());
    model
        .forward_with_hooks(padded_text(), &options, &mut hooks)
        .unwrap();
    let read_first = last();
    // So does a layer behind another one.
    let mut first = ExtendedModel::new(model.model().clone());
    first.insert(place.clone(), Identity::NEW).unwrap();
    let mut second = ExtendedModel::new(first);
    second.insert(place, recorder).unwrap();
    second.forward(padded_text(), &options).unwrap();
    for [other_tokens, other_padding] in [read_first, last()] {
        assert!(max_gap(&other_tokens, &tokens) < 1e-5);
        assert!(other_padding.iter().all(|&value| value == 0.0));
    }
}

#[cfg(feature = "autodiff")]
mod normalizing {
    //! Gradients of a layer that divides by the length of its result.

    use burn::{backend::Autodiff, module::AutodiffModule};

    use super::*;

    /// The differentiable test backend.
    type Ad = Autodiff<B>;

    /// Adds the direction of `W h` to `h`.
    #[derive(Module, Debug)]
    struct Direction<B: Backend> {
        /// The matrix `W`, `[16, 16]`.
        weight: Param<Tensor<B, 2>>,
        /// Least square of a length, if the layer guards it.
        #[module(skip)]
        least: Option<f64>,
    }

    impl<B: Backend> TokenLayer for Direction<B> {
        /// Any backend.
        type Backend = B;

        /// Computes `h + h W / |h W|`.
        fn forward(
            &self,
            hidden: Tensor<B, 3>,
            _step: &mut LayerStep<'_, '_, B>,
        ) -> Result<Tensor<B, 3>> {
            let image = hidden.clone().matmul(self.weight.val().unsqueeze());
            let squares = image.clone().powi_scalar(2).sum_dim(2);
            let squares = match self.least {
                Some(least) => squares.clamp_min(least),
                None => squares,
            };
            Ok(hidden + image / squares.sqrt())
        }
    }

    /// Returns the gradient of `W` for the mean square of the final states at real tokens.
    ///
    /// `states` runs the model over a padded batch and returns its final states.
    fn gradient(
        least: Option<f64>,
        states: impl FnOnce(
            &ExtendedModel<Ad, crate::models::llama::LlamaForCausalLm<Ad>, Direction<Ad>>,
        ) -> Tensor<Ad, 3>,
    ) -> Vec<f32> {
        let model = tiny_model(LlamaVariant::Llama, 45);
        let model = crate::models::llama::LlamaForCausalLm::<Ad>::from_inner(model).no_grad();
        let mut model = ExtendedModel::new(model);
        let layer = Direction {
            weight: values(3, [WIDTH, WIDTH]),
            least,
        };
        model
            .insert(Layer::decoder(1).residual_post(), layer)
            .unwrap();
        let states = states(&model);
        let real = padded_text::<Ad>().token_mask.unwrap().into_tensor();
        let real = real.float().unsqueeze_dim::<3>(2);
        let gradients = (states * real).powi_scalar(2).mean().backward();
        let weight = model.layers()[0].weight.val();
        let gradient = weight.grad(&gradients).expect("a gradient of the layer");
        host(gradient)
    }

    /// Padding does not make a gradient infinite, and a staged run trains like a complete pass.
    #[test]
    fn a_padded_batch_trains_a_layer_that_normalizes() {
        let options = ForwardOptions {
            hidden_states: true,
            ..ForwardOptions::default()
        };
        let complete = gradient(None, |model| {
            let output = model.forward(padded_text(), &options).unwrap();
            output.final_hidden_state.unwrap()
        });
        assert!(complete.iter().all(|value| value.is_finite()));
        assert!(max_gap(&complete, &vec![0.0; complete.len()]) > 1e-6);
        let staged = gradient(None, |model| {
            let state = model.embed(padded_text()).unwrap();
            let state = model.run_layers(state, 0..model.num_layers()).unwrap();
            model.normalize(state).unwrap().hidden
        });
        assert!(max_gap(&complete, &staged) < 1e-6);

        // An action at the layer's place makes padding zero. The advised bound helps there.
        let guarded = gradient(Some(1e-12), |model| {
            let mut hooks = Hooks::new();
            hooks.capture(Layer::decoder(1).residual_post());
            let output = model.forward_with_hooks(padded_text(), &options, &mut hooks);
            output.unwrap().final_hidden_state.unwrap()
        });
        assert!(max_gap(&complete, &guarded) < 1e-6);
    }
}

// Positions.

/// What a [`Reader`] saw of the tokens of one pass, padding left out.
#[derive(Clone, Debug, PartialEq)]
struct Numbers {
    /// The positions of every row's tokens for the model.
    positions: Vec<Vec<i64>>,
    /// The places of every row's tokens.
    places: Vec<Vec<i64>>,
    /// Whether the attention at the layer's place would be causal.
    causal: bool,
}

/// Returns its input and notes how the tokens are numbered.
#[derive(Module, Debug)]
struct Reader<B: Backend> {
    /// One entry per pass, shared by every copy of the layer.
    #[module(skip)]
    seen: Arc<Mutex<Vec<Numbers>>>,
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl<B: Backend> TokenLayer for Reader<B> {
    /// Any backend.
    type Backend = B;

    /// Reads the positions, the places, and the attention policy of the pass.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let valid = step.valid().cloned().map(|valid| {
            let valid = tensor_bool_values(valid, "test mask");
            valid.unwrap()
        });
        let tokens = |ids: Tensor<B, 2, Int>| {
            let [_, slots] = ids.dims();
            let ids = ids.into_data().convert::<i64>().to_vec::<i64>().unwrap();
            let rows = ids.chunks(slots).enumerate();
            let rows = rows.map(|(row, ids)| {
                let real = |slot: usize| valid.as_ref().is_none_or(|valid| valid[slot]);
                let ids = ids.iter().enumerate();
                let ids = ids.filter(|(slot, _)| real(row * slots + slot));
                ids.map(|(_, &id)| id).collect()
            });
            rows.collect()
        };
        let context = step.context()?;
        self.seen.lock().unwrap().push(Numbers {
            positions: tokens(step.position_ids()),
            places: tokens(step.positions()),
            causal: context.attention_for(step.layer(), true).causal,
        });
        Ok(hidden)
    }
}

/// The caller's positions and attention policies reach a layer in every kind of pass.
#[test]
fn a_layer_reads_the_positions_of_the_caller() {
    let seen: [Arc<Mutex<Vec<Numbers>>>; 2] = Default::default();
    let [embedding, attention] = seen.clone().map(|seen| Reader {
        seen,
        backend: core::marker::PhantomData,
    });
    let block = Layer::decoder(1);
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 47));
    let place = Stack::Decoder.embedding();
    model.insert(place, embedding).unwrap();
    model.replace(block.attention(), attention).unwrap();
    // What the layer at the embedding and the one in the block saw since the last look.
    let last = || {
        seen.each_ref().map(|seen| {
            let mut seen = seen.lock().unwrap();
            let numbers = seen.pop();
            assert!(seen.is_empty(), "once per pass");
            numbers
        })
    };
    let both = |numbers: &Numbers| [Some(numbers.clone()), Some(numbers.clone())];
    let numbers = |positions: [&[i64]; 2], places: [&[i64]; 2], causal| Numbers {
        positions: positions.map(<[i64]>::to_vec).to_vec(),
        places: places.map(<[i64]>::to_vec).to_vec(),
        causal,
    };
    let options = ForwardOptions::default();
    let cache = CacheConfig::new(2, 8).unwrap();
    // Two tokens behind padding and three in front of it, numbered by the model or by the caller.
    let places: [&[i64]; 2] = [&[0, 1], &[0, 1, 2]];
    let given: [&[i64]; 2] = [&[5, 6], &[7, 8, 9]];
    for explicit in [false, true] {
        let text = || CausalLmInput {
            position_ids: explicit.then(|| ints([[30, 31, 5, 6], [7, 8, 9, 32]])),
            ..padded_text()
        };
        let prompt = numbers(if explicit { given } else { places }, places, true);
        model.forward(text(), &options).unwrap();
        assert_eq!(last(), both(&prompt), "complete pass");

        let state = model.embed(text()).unwrap();
        assert_eq!(last(), [Some(prompt.clone()), None], "embedding stage");
        model.run_layers(state.clone(), 0..2).unwrap();
        assert_eq!(last(), [None, Some(prompt.clone())], "stage of the blocks");
        let mut free = state;
        let policy = crate::experiment::AttentionPolicy::bidirectional();
        free.context = free.context.with_layer_attention(block, policy);
        model.run_layers(free, 0..2).unwrap();
        let expected = Numbers {
            causal: false,
            ..prompt.clone()
        };
        assert_eq!(last(), [None, Some(expected)], "stage with a policy");

        let device = Default::default();
        let mut state = model.new_decode_state_for(cache, &device).unwrap();
        model.prefill(text(), &mut state, &options).unwrap();
        assert_eq!(last(), both(&prompt), "prompt");
        let mut step = |valid, positions| {
            let step = DecodeInput {
                position_ids: explicit.then(|| ints(positions)),
                ..DecodeInput::new(ints([[4], [6]])).with_mask(mask(valid))
            };
            model.decode(step, &mut state, &options).unwrap();
            last()
        };
        let places: [&[i64]; 2] = [&[2], &[3]];
        let given: [&[i64]; 2] = [&[17], &[20]];
        let expected = numbers(if explicit { given } else { places }, places, true);
        let grown = step([[true], [true]], [[17], [20]]);
        assert_eq!(grown, both(&expected), "a step");
        let places: [&[i64]; 2] = [&[], &[4]];
        let given: [&[i64]; 2] = [&[], &[21]];
        let expected = numbers(if explicit { given } else { places }, places, true);
        let finished = step([[false], [true]], [[31], [21]]);
        assert_eq!(finished, both(&expected), "a step in which a row ended");
    }
}

// Decode states.

/// Runs the computation that it wraps, and returns its input when that fails.
#[derive(Module, Debug)]
struct Fallback<B: Backend> {
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl<B: Backend> TokenLayer for Fallback<B> {
    /// Any backend.
    type Backend = B;

    /// Hides an error of the original computation.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        Ok(step.original(hidden.clone()).unwrap_or(hidden))
    }
}

/// A pass that failed inside a wrapped computation changes no decode state, whatever the wrapper does.
#[test]
fn a_wrapper_cannot_hide_a_failed_attention() {
    let layer = Layer::decoder(1);
    let original = tiny_model(LlamaVariant::Llama, 46);
    let mut model = ExtendedModel::new(original.clone());
    let fallback = Fallback {
        backend: core::marker::PhantomData,
    };
    model.wrap(layer.attention(), fallback).unwrap();
    let options = ForwardOptions::default();
    let cache = CacheConfig::new(2, 8).unwrap();
    let mut state = model
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    let step = || DecodeInput::new(ints([[4], [6]]));
    model
        .prefill(input(tokens(), None, None), &mut state, &options)
        .unwrap();

    let mut failing = Hooks::new();
    failing.try_edit(layer.self_attention().key(), |_| {
        Err(Error::Generation("no such head".into()))
    });
    let results = [
        model.forward_with_hooks(input(tokens(), None, None), &options, &mut failing),
        model.decode_with_hooks(step(), &mut state, &options, &mut failing),
    ];
    for result in results {
        let refused = error(result);
        assert!(refused.contains("no such head"), "{refused}");
    }
    assert_eq!(state.lengths(), [4, 4]);

    // The same step without the failing edit continues as if nothing had happened.
    let continued = model.decode(step(), &mut state, &options).unwrap();
    let text = input(ints([[3, 17, 8, 25, 4], [12, 5, 30, 9, 6]]), None, None);
    let complete = original.forward(text, &options).unwrap();
    assert!(max_gap(&host(continued.logits), &host(complete.logits)) < 1e-5);
}

/// Returns its input and shows it, but only in passes without a cache.
#[derive(Module, Debug)]
struct Shy<B: Backend> {
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl<B: Backend> SequenceLayer for Shy<B> {
    /// Any backend.
    type Backend = B;
    /// Tells a cached pass from a complete one.
    type State = Count;

    /// Counts nothing.
    fn new_state(&self, cache: &CacheConfig, _device: &B::Device) -> Result<Count> {
        Ok(Count(vec![0; cache.sequence_count()]))
    }

    /// Lists the input.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        vec![latents(layer).info()]
    }

    /// Emits the input in a complete pass.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        state: Option<&mut Count>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        match state {
            None => step.apply(latents(step.layer()), hidden),
            Some(_) => Ok(hidden),
        }
    }
}

/// A cached pass that never reaches the place of a layer fails, as a complete one does.
#[test]
fn a_cached_pass_may_not_miss_a_layer() {
    let shy = Shy {
        backend: core::marker::PhantomData,
    };
    let mut model = ExtendedModel::new(tiny_model(LlamaVariant::Llama, 48));
    let address = model
        .insert(Layer::decoder(0).residual_post(), shy)
        .unwrap();
    let mut model = ExtendedModel::new(model);
    model.insert(latents(address), Counting::NEW).unwrap();
    let options = ForwardOptions::default();
    let prompt = || input(tokens(), None, None);
    model.forward(prompt(), &options).unwrap();
    let cache = CacheConfig::new(2, 8).unwrap();
    let mut state = model
        .new_decode_state_for(cache, &Default::default())
        .unwrap();
    let refused = error(model.prefill(prompt(), &mut state, &options));
    assert!(refused.contains("the added layer did not run"), "{refused}");
    assert_eq!(state.lengths(), [0, 0]);
}

/// The layers hear of a rollback only when the cache can follow it and every row is long enough.
#[test]
fn a_refused_rollback_reaches_no_layer() {
    // Mistral's ring has dropped what a return from five tokens to four would need.
    for (variant, refused) in [
        (LlamaVariant::Mistral, &[4, 4][..]),
        (LlamaVariant::Llama, &[6, 5]),
        (LlamaVariant::Llama, &[4]),
    ] {
        let mut model = ExtendedModel::new(tiny_model(variant, 47));
        model
            .insert(Layer::decoder(0).residual_post(), Counting::NEW)
            .unwrap();
        let cache = CacheConfig::new(2, 8).unwrap();
        let mut state = model
            .new_decode_state_for(cache, &Default::default())
            .unwrap();
        let prompt = ints([[3, 17, 8, 25, 11], [12, 5, 30, 9, 21]]);
        let prompt = input(prompt, None, None);
        model
            .prefill(prompt, &mut state, &ForwardOptions::default())
            .unwrap();
        for _ in 0..2 {
            assert_eq!(state.lengths(), [5, 5]);
            assert_eq!(state.layers(), [Count(vec![5, 5])]);
            assert!(state.truncate(refused).is_err(), "{variant:?}: {refused:?}");
        }
        state.truncate(&[5, 0]).unwrap();
        assert_eq!(state.lengths(), [5, 0]);
        assert_eq!(state.layers(), [Count(vec![5, 0])]);
    }
}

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
            let idle = step().with_mask(mask([[false], [false]]));
            let hooks = &mut Hooks::new();
            let results = [
                other.prefill(input(tokens(), None, None), &mut state, &options),
                other.decode(idle, &mut state, &with_attentions()),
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
