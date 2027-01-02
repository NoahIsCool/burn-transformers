//! Added layers in every registered family, in the families without a registry entry, and in T5.
//!
//! The tests of [`crate::extension`] look closely at Llama and Gemma, and every family
//! whose cached passes run layers checks them in its `hooked_decode_tests`. These hold the
//! rules that do not depend on a family against all of them: wrapping changes nothing, an
//! inserted layer computes what an edit computes, only a replaced attention costs the
//! attention patterns, and a family that cannot run layers in cached passes says so before a
//! prompt is read.

use std::sync::{Arc, Mutex};

use burn::module::{Module, ModuleDisplay};

use super::*;
use crate::{
    CausalGenerationOutput, CausalGenerationRequest, CausalLmOutput, Seq2SeqInput,
    architecture::{DecodeState, MaskedInput},
    attention::GroupedQueryAttentionConfig,
    experiment::{AttentionPolicy, ExecutionContext},
    extension::{AttentionLayer, ExtendedModel, LayerStep, TokenLayer},
    generate_causal,
    generation::generate_causal_with_hooks,
    intervention::{Axis, Point, PointInfo},
    models::{
        gpt_neox::{GptNeoXConfig, GptNeoXForCausalLm},
        gpt2::{Gpt2Config, Gpt2ForCausalLm},
        shared::hook_conformance::{HookCase, assert_policies_conform, assert_stages_conform},
        t5::{T5Encoder, T5EncoderRecipe, T5ForConditionalGeneration},
    },
};

/// Computes `h / 2 + h^2 / 4`, at any width.
#[derive(Module, Debug)]
struct Bend<B: Backend> {
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

/// The only [`Bend`].
const BEND: Bend<TestBackend> = Bend {
    backend: core::marker::PhantomData,
};

/// The function of [`Bend`], for edits.
fn bend<B: Backend>(hidden: Tensor<B, 3>) -> Tensor<B, 3> {
    hidden.clone() * 0.5 + hidden.clone() * hidden * 0.25
}

impl<B: Backend> TokenLayer for Bend<B> {
    /// Any backend.
    type Backend = B;

    /// Returns the bent states.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        _step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        Ok(bend(hidden))
    }
}

/// Extends a model with room for [`Bend`] layers.
fn extendable<M: Module<TestBackend>>(
    model: M,
) -> ExtendedModel<TestBackend, M, Bend<TestBackend>> {
    ExtendedModel::new(model)
}

/// Two GPT-2 blocks.
fn tiny_gpt2() -> Gpt2Config {
    Gpt2Config {
        vocab_size: 32,
        n_embd: 8,
        n_layer: 2,
        n_head: 2,
        n_positions: 16,
        n_inner: Some(12),
        ..Gpt2Config::default()
    }
}

/// Two GPT-NeoX blocks.
fn tiny_gpt_neox() -> GptNeoXConfig {
    GptNeoXConfig {
        vocab_size: 32,
        hidden_size: 8,
        intermediate_size: 12,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        max_position_embeddings: 16,
        // Half of a head's four channels rotate, a pair as RoPE needs.
        rotary_pct: Some(0.5),
        ..GptNeoXConfig::default()
    }
}

/// Every registered family as a tiny model with fixed weights.
fn families() -> impl Iterator<Item = (AutoCausalConfig, AutoCausalLm<TestBackend>)> {
    AutoCausalConfig::ALL.iter().map(|&family| {
        let model = tiny_family_model(family, &Default::default());
        (family, deterministic_parameters(model, 11))
    })
}

// Extended models without layers.

/// A generation request for two short prompts.
fn request(vocabulary_size: usize) -> CausalGenerationRequest<TestBackend> {
    CausalGenerationRequest {
        prompt: registry_tokens([[1, 2], [3, 4]], &Default::default()),
        cache: CacheConfig::new(2, 5).unwrap(),
        generation: GenerationConfig {
            max_new_tokens: 3,
            ..GenerationConfig::default()
        },
        prefill_chunk_size: None,
        vocabulary_size,
    }
}

/// Requires the same tokens with the same probabilities.
#[track_caller]
fn assert_same_text(
    name: &str,
    actual: &CausalGenerationOutput,
    expected: &CausalGenerationOutput,
) {
    assert_eq!(actual.sequences.len(), expected.sequences.len(), "{name}");
    for (actual, expected) in actual.sequences.iter().zip(&expected.sequences) {
        assert_eq!(actual.token_ids, expected.token_ids, "{name}");
        let pairs = actual
            .log_probabilities
            .iter()
            .zip(&expected.log_probabilities);
        for (actual, expected) in pairs {
            assert!(
                (actual - expected).abs() < 1e-5,
                "{name}: {actual}, {expected}"
            );
        }
    }
}

/// Wrapping a model changes nothing in any family, with or without hooks in cached passes.
#[test]
fn wrapping_a_model_changes_nothing_in_any_family() {
    for (family, model) in families() {
        let name = family.model_type();
        let extended = extendable(model.clone());
        let request = request(model.config().vocabulary_size());
        let expected = generate_causal(&model, request.clone()).unwrap();
        let actual = generate_causal(&extended, request.clone()).unwrap();
        assert_same_text(name, &actual, &expected);
        let hooked = generate_causal_with_hooks(&extended, request, &mut Hooks::new());
        assert_same_text(name, &hooked.unwrap(), &expected);

        // Whatever a caller asks for: some families refuse attentions, with the same words.
        for (attentions, hidden_states) in [(false, true), (true, false)] {
            let options = ForwardOptions {
                attentions,
                hidden_states,
                ..ForwardOptions::default()
            };
            let input = || registry_tokens([[1, 2, 3], [4, 5, 6]], &Default::default());
            let (actual, expected) = match (
                extended.forward(input(), &options),
                model.forward(input(), &options),
            ) {
                (Ok(actual), Ok(expected)) => (actual, expected),
                (Err(actual), Err(expected)) => {
                    assert_eq!(actual.to_string(), expected.to_string(), "{name}");
                    continue;
                }
                (actual, expected) => panic!("{name}: {actual:?} instead of {expected:?}"),
            };
            assert!(
                max_difference(actual.logits, expected.logits) < 1e-5,
                "{name}"
            );
            assert_eq!(
                actual.hidden_states.len(),
                expected.hidden_states.len(),
                "{name}"
            );
            for (actual, expected) in actual.hidden_states.into_iter().zip(expected.hidden_states) {
                assert!(max_difference(actual, expected) < 1e-5, "{name}");
            }
            assert_eq!(actual.attentions.len(), expected.attentions.len(), "{name}");
            for (actual, expected) in actual.attentions.into_iter().zip(expected.attentions) {
                assert_eq!(actual.dims(), expected.dims(), "{name}");
                let gap = max_difference(actual.flatten(1, 2), expected.flatten(1, 2));
                assert!(gap < 1e-5, "{name}: {gap}");
            }
        }
    }
}

/// A family whose cached passes run no hooks refuses a decode state for added layers at once.
///
/// Its complete passes run them. The other families generate with the layer.
#[test]
fn a_family_without_cached_hooks_refuses_layers_before_a_prompt() {
    for (family, model) in families() {
        let name = family.model_type();
        let vocabulary = model.config().vocabulary_size();
        let mut extended = extendable(model.clone());
        extended.insert(Stack::Decoder.embedding(), BEND).unwrap();
        let options = ForwardOptions::default();
        let input = || registry_tokens([[1, 2, 3], [4, 5, 6]], &Default::default());
        let changed = max_difference(
            extended.forward(input(), &options).unwrap().logits,
            model.forward(input(), &options).unwrap().logits,
        );
        assert!(changed > 1e-3, "{name}: the layer ran");

        let cache = CacheConfig::new(2, 5).unwrap();
        let state = extended.new_decode_state_for(cache, &Default::default());
        let generated = generate_causal(&extended, request(vocabulary));
        if family.supports_cached_hooks() {
            assert_eq!(state.unwrap().lengths(), [0, 0], "{name}");
            generated.unwrap();
            continue;
        }
        for refused in [state.map(|_| ()), generated.map(|_| ())] {
            let Err(Error::BackendCapability(reason)) = refused else {
                panic!("{name}: expected a capability error, found {refused:?}");
            };
            for part in ["do not run in cached passes", name] {
                assert!(reason.contains(part), "{name}: {reason}");
            }
        }
    }
}

/// The refusal to replace or wrap a computation says what the family can do instead.
#[test]
fn a_refused_component_comes_with_advice() {
    for (family, model) in families() {
        let name = family.model_type();
        let advice = if HookedModel::components(&model).unwrap().is_empty() {
            "insert the layer after one of its activation_points()"
        } else {
            "inspect components()"
        };
        let mut extended = extendable(model);
        // None of these models has an encoder.
        let nowhere = Layer::encoder(0).mlp();
        for refused in [
            extended.replace(nowhere, BEND),
            extended.wrap(nowhere, BEND),
        ] {
            let refused = refused.expect_err(name).to_string();
            for part in [advice, "encoder.layers.0.mlp"] {
                assert!(refused.contains(part), "{name}: {refused}");
            }
        }
    }
}

/// A family without attention patterns cannot return them for its extended model either.
#[test]
fn attentions_of_a_model_without_patterns_are_an_error() {
    let config = NemotronHConfig {
        layers_block_type: vec![NemotronHBlockType::LinearAttention, NemotronHBlockType::Mlp],
        num_hidden_layers: Some(2),
        ..tiny_nemotron()
    };
    let model = NemotronHForCausalLm::init(config, &Default::default()).unwrap();
    let mut model = extendable(AutoCausalLm::from(model));
    model
        .insert(Layer::decoder(0).residual_post(), BEND)
        .unwrap();
    let options = ForwardOptions {
        attentions: true,
        ..ForwardOptions::default()
    };
    let input = registry_tokens([[1, 2, 3], [4, 5, 6]], &Default::default());
    let Err(Error::BackendCapability(reason)) = model.forward(input, &options) else {
        panic!("expected a capability error");
    };
    assert!(reason.contains("lists no attention patterns"), "{reason}");
}

/// Only a layer in the place of an attention costs an extended model its attention patterns.
///
/// A hybrid also has recurrences, which have no pattern, and blocks without any mixer. Every
/// component of every family is replaced once, and the result extended once more.
#[test]
fn attentions_are_refused_only_where_an_attention_was_replaced() {
    /// Requires `patterns` as attentions of complete and cached passes, or a refusal.
    fn assert_attentions<M: HookedCausalLanguageModel<TestBackend>>(
        context: &str,
        model: &M,
        patterns: &[PointInfo],
        refused: bool,
    ) {
        let options = ForwardOptions {
            attentions: true,
            ..ForwardOptions::default()
        };
        let input = || registry_tokens([[1, 2, 3], [4, 5, 6]], &Default::default());
        let cache = CacheConfig::new(2, 5).unwrap();
        let state = model.new_decode_state_for(cache, &Default::default());
        let outputs = [
            model.forward(input(), &options),
            model.prefill(input(), &mut state.unwrap(), &options),
        ];
        if refused {
            for output in outputs {
                let Err(Error::BackendCapability(reason)) = output else {
                    panic!("{context}: expected a capability error, found {output:?}");
                };
                assert!(reason.contains("of every block"), "{context}: {reason}");
            }
            return;
        }
        let mut hooks = Hooks::new();
        let captures = patterns.iter().cloned();
        let captures = captures.map(|point| hooks.capture_dynamic(point));
        let captures = captures.collect::<Vec<_>>();
        model
            .forward_with_hooks(input(), &ForwardOptions::default(), &mut hooks)
            .unwrap();
        for output in outputs {
            let attentions = output.expect(context).attentions;
            assert_eq!(attentions.len(), captures.len(), "{context}");
            for (attention, capture) in attentions.into_iter().zip(&captures) {
                let expected = hooks.get_dynamic(capture).unwrap();
                let expected = expected.into_tensor::<4>().unwrap();
                assert_eq!(attention.dims(), expected.dims(), "{context}");
                let gap = max_difference(attention.flatten(1, 2), expected.flatten(1, 2));
                assert!(gap < 1e-5, "{context}: {gap}");
            }
        }
    }
    let (mut kept, mut lost) = (Vec::new(), Vec::new());
    for (family, model) in families() {
        let mut patterns = model.activation_points().unwrap();
        patterns.retain(|point| point.name.ends_with(".attention.pattern"));
        for component in HookedModel::components(&model).unwrap() {
            let refused = patterns.iter().any(|pattern| component.contains(pattern));
            let context = format!("{} without {component}", family.model_type());
            let mut extended = extendable(model.clone());
            extended.replace(component, BEND).unwrap();
            assert_attentions(&context, &extended, &patterns, refused);
            assert_attentions(&context, &extendable(extended), &patterns, refused);
            if refused { &mut lost } else { &mut kept }.push(context);
        }
    }
    // Both kinds occur, and a recurrence is among those that leave every pattern in place.
    for (places, expected) in [
        (&lost, "qwen3_5_text without decoder.layers.1.attention"),
        (&kept, "qwen3_5_text without decoder.layers.0.attention"),
        (&kept, "nemotron_h without decoder.layers.0.attention"),
        (&kept, "nemotron_h without decoder.layers.2.block"),
    ] {
        assert!(places.iter().any(|place| place == expected), "{places:?}");
    }
}

/// Text that a loaded bundle generates goes through the layers of its model.
#[cfg(feature = "tokenizers")]
#[test]
fn a_loaded_bundle_generates_text_with_its_layers() {
    use tokenizers::{Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace};

    let directory = tempfile::tempdir().unwrap();
    let words = (0..32_u32).map(|id| (format!("w{id}"), id));
    let words = WordLevel::builder()
        .vocab(words.collect())
        .unk_token("w0".into())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(words);
    tokenizer.with_pre_tokenizer(Some(whitespace::Whitespace {}));
    let path = directory.path().join("tokenizer.json");
    tokenizer.save(path, false).unwrap();
    let tokenizer = crate::LocalTokenizer::from_directory(directory.path()).unwrap();

    let model = tiny_family_model(AutoCausalConfig::Llama, &Default::default());
    let model = deterministic_parameters(model, 11);
    let place = Layer::decoder(0).residual_post();
    let mut loaded = LoadedModel::new(
        model.clone(),
        Some(tokenizer),
        GenerationConfig {
            max_new_tokens: 5,
            ..GenerationConfig::default()
        },
        crate::ModelSourceMetadata::local(directory.path(), "llama").unwrap(),
        crate::checkpoint::LoadReport::new(),
        32,
    )
    .unwrap()
    .map_model(extendable);
    loaded.model_mut().insert(place.clone(), BEND).unwrap();

    // The steps of a caller that has only the bundle.
    let tokenizer = loaded.tokenizer().unwrap();
    let encoded = tokenizer.encode("w3 w17 w8", &Default::default()).unwrap();
    let request = CausalGenerationRequest {
        prompt: encoded.to_causal_input(&Default::default()).unwrap(),
        cache: CacheConfig::new(1, 8).unwrap(),
        generation: loaded.generation_defaults().clone(),
        prefill_chunk_size: None,
        vocabulary_size: 32,
    };
    let text = |output: CausalGenerationOutput| {
        let tokens = &output.sequences[0].token_ids;
        assert_eq!(tokens.len(), 5);
        tokenizer.decode(tokens, false).unwrap()
    };
    let generated = text(generate_causal(loaded.model(), request.clone()).unwrap());

    let mut hooks = Hooks::new();
    hooks.edit(place, bend);
    let edited = generate_causal_with_hooks(&model, request.clone(), &mut hooks);
    assert_eq!(generated, text(edited.unwrap()));
    assert_ne!(generated, text(generate_causal(&model, request).unwrap()));
}

// Inserted layers.

/// Two rows, of which one has padding in front of its tokens and the other behind them.
fn padded_rows() -> CausalLmInput<TestBackend> {
    padded(
        [[0, 7, 8, 5], [12, 5, 0, 0]],
        [[false, true, true, true], [true, true, false, false]],
    )
}

/// Two rows for a check of the shared contract, one with padding before and between its tokens.
fn rows_with_holes() -> HookCase {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(7), Some(8), None, Some(5)],
        &[12, 5, 3, 9, 1].map(Some),
    ];
    HookCase::new(&rows, 5)
}

/// Rows of tokens with a mask.
fn padded<const S: usize>(ids: [[i32; S]; 2], valid: [[bool; S]; 2]) -> CausalLmInput<TestBackend> {
    CausalLmInput {
        token_mask: Some(TokenMask::new(Tensor::from_data(
            valid,
            &Default::default(),
        ))),
        ..registry_tokens(ids, &Default::default())
    }
}

/// Requires that a layer inserted at every point of a model equals an edit with its function.
///
/// `read` returns the logits at the real tokens, zero elsewhere. Layers and edits may
/// differ at padding: the library zeroes a layer's result there, and not every
/// family zeroes its own activations.
fn assert_inserted_layers_equal_edits<M>(
    name: &str,
    model: &M,
    input: impl Fn() -> M::Input,
    read: impl Fn(M::Output) -> Tensor<TestBackend, 3>,
) where
    M: HookedModel<TestBackend> + Module<TestBackend> + ModuleDisplay,
    M::Input: MaskedInput<TestBackend>,
{
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    };
    let mut places = 0;
    for point in model.activation_points().unwrap() {
        if !matches!(point.axes.as_slice(), [Axis::Batch, Axis::Token, _]) {
            continue;
        }
        let context = format!("{name}: {}", point.name);
        let read_only = point.is_read_only();
        let place = Point::<3>::try_from(point).unwrap();
        if read_only {
            // The model derives these numbers and never reads them.
            assert!(
                extendable(model.clone()).insert(place, BEND).is_err(),
                "{context}"
            );
            continue;
        }
        places += 1;
        let mut hooks = Hooks::new();
        hooks.edit(&place, bend);
        let expected = model.forward_with_hooks(input(), &options, &mut hooks);
        let mut extended = extendable(model.clone());
        let added = extended.insert(place, BEND).expect(&context);
        let mut hooks = Hooks::new();
        let output = hooks.capture(added.output());
        let actual = extended.forward_with_hooks(input(), &options, &mut hooks);
        let gap = max_difference(read(actual.expect(&context)), read(expected.unwrap()));
        assert!(gap < 1e-5, "{context}: {gap}");
        // The layer's result is zero where its own stack has padding.
        let mask = input()
            .token_mask(added.stack())
            .unwrap()
            .as_tensor()
            .clone();
        let output = hooks.get(&output).unwrap();
        let padding = mask.bool_not().unsqueeze_dim::<3>(2).expand(output.dims());
        let leaked = output.mask_fill(padding.bool_not(), 0.0).abs().max();
        assert_eq!(leaked.into_scalar(), 0.0, "{context}");
    }
    assert!(places >= 4, "{name} offers {places} places");
}

/// Reads logits at the real tokens of `mask`.
fn at_tokens(
    logits: Tensor<TestBackend, 3>,
    mask: &TokenMask<TestBackend>,
) -> Tensor<TestBackend, 3> {
    let padding = mask.as_tensor().clone().bool_not().unsqueeze_dim::<3>(2);
    let shape = logits.dims();
    logits.mask_fill(padding.expand(shape), 0.0)
}

/// An inserted layer equals an edit wherever a causal family takes one.
#[test]
fn an_inserted_layer_equals_an_edit_in_every_family() {
    let input = padded_rows;
    let mask = input().token_mask.unwrap();
    let read = |output: CausalLmOutput<TestBackend>| at_tokens(output.logits, &mask);
    for (family, model) in families() {
        assert_inserted_layers_equal_edits(family.model_type(), &model, input, read);
    }

    // Models that the registry does not know and that have no decode cache.
    let device = Default::default();
    let gpt2 = Gpt2ForCausalLm::init(tiny_gpt2(), &device).unwrap();
    assert_inserted_layers_equal_edits("gpt2", &deterministic_parameters(gpt2, 11), input, read);
    let neox = GptNeoXForCausalLm::init(tiny_gpt_neox(), &device).unwrap();
    assert_inserted_layers_equal_edits(
        "gpt_neox",
        &deterministic_parameters(neox, 11),
        input,
        read,
    );
}

/// An inserted layer equals an edit in both stacks of T5, whose texts have their own padding.
#[test]
fn an_inserted_layer_equals_an_edit_in_both_stacks_of_t5() {
    let input = || Seq2SeqInput {
        encoder: padded_rows(),
        decoder: padded(
            [[0, 4, 9], [0, 5, 0]],
            [[true, true, true], [true, true, false]],
        ),
    };
    let mask = input().decoder.token_mask.unwrap();
    let model = T5ForConditionalGeneration::init(tiny_t5(), &Default::default()).unwrap();
    let model = AutoSeq2SeqLm::from(deterministic_parameters(model, 5));
    assert_inserted_layers_equal_edits("t5", &model, input, |output| {
        at_tokens(output.decoder.logits, &mask)
    });
    let points = model.activation_points().unwrap();
    for stack in ["encoder.", "decoder."] {
        assert!(points.iter().any(|point| point.name.starts_with(stack)));
    }
}

/// The encoder of T5 alone, two blocks deep.
fn t5_encoder() -> T5Encoder<TestBackend> {
    let config = T5Config {
        num_layers: 2,
        ..tiny_t5()
    };
    let recipe = T5EncoderRecipe::from_config(config).unwrap();
    deterministic_parameters(recipe.init(&Default::default()).unwrap(), 6)
}

/// The layers of an encoder that stands alone run in its complete and in its staged passes.
#[test]
fn an_encoder_alone_takes_layers() {
    let model = t5_encoder();
    let mask = padded_rows().token_mask.unwrap();
    assert_inserted_layers_equal_edits("t5 encoder", &model, padded_rows, |state| {
        at_tokens(state.hidden_state, &mask)
    });

    let mut extended = extendable(model);
    extended
        .insert(Layer::encoder(0).residual_post(), BEND)
        .unwrap();
    let options = ForwardOptions::default();
    let mut hooks = Hooks::new();
    let complete = extended.forward_with_hooks(padded_rows(), &options, &mut hooks);
    let state = extended.embed(padded_rows()).unwrap();
    let state = extended.run_layers(state, 0..2).unwrap();
    let staged = extended.normalize(state).unwrap();
    let gap = max_difference(
        at_tokens(staged.hidden, &mask),
        at_tokens(complete.unwrap().hidden_state, &mask),
    );
    assert!(gap < 1e-5, "{gap}");
}

/// Shows the position of every token, counted from one.
#[derive(Module, Debug)]
struct Positions<B: Backend> {
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl<B: Backend> TokenLayer for Positions<B> {
    /// Any backend.
    type Backend = B;

    /// Returns `position + 1` on every channel, and checks the mask.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let positions = step.positions().float().unsqueeze_dim::<3>(2) + 1.0;
        let valid = step.valid().cloned().expect("both texts have padding");
        let real = valid.float().unsqueeze_dim::<3>(2);
        Ok((positions * real).expand(hidden.dims()))
    }
}

/// A layer sees the padding and the positions of its own stack's text.
#[test]
fn layers_of_t5_see_the_text_of_their_own_stack() {
    let model = T5ForConditionalGeneration::init(tiny_t5(), &Default::default()).unwrap();
    let mut model = ExtendedModel::<_, _, Positions<TestBackend>>::new(AutoSeq2SeqLm::from(model));
    let mut insert = |stack: Stack| {
        let layer = Positions {
            backend: core::marker::PhantomData,
        };
        model.insert(stack.layer(0).residual_post(), layer).unwrap()
    };
    let added = [insert(Stack::Encoder), insert(Stack::Decoder)];
    // Both texts have the same shape, so nothing but the values tells them apart.
    let input = Seq2SeqInput {
        encoder: padded(
            [[0, 7, 8], [12, 0, 0]],
            [[false, true, true], [true, false, false]],
        ),
        decoder: padded(
            [[0, 4, 9], [0, 5, 0]],
            [[true, true, true], [true, true, false]],
        ),
    };
    let mut hooks = Hooks::new();
    let seen = added.map(|layer| hooks.capture(layer.output()));
    model
        .forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)
        .unwrap();
    let [encoder, decoder] = seen.map(|capture| {
        let states = hooks.get(&capture).unwrap();
        let last = states.dims()[2] - 1;
        let channel = states.narrow(2, last, 1).into_data();
        channel.to_vec::<f32>().unwrap()
    });
    assert_eq!(encoder, [0.0, 1.0, 2.0, 1.0, 0.0, 0.0]);
    assert_eq!(decoder, [1.0, 2.0, 3.0, 1.0, 2.0, 0.0]);
}

// Attention policies.

/// The addresses of the layers that ran, each with the causality of its attention policy, if it
/// has one, and with that of its cross-attention policy.
type Told = Arc<Mutex<Vec<(Layer, Option<bool>, bool)>>>;

/// Returns its input and notes the policies that the caller gave it.
#[derive(Module, Debug)]
struct Listener<B: Backend> {
    /// One entry per run, shared by every copy of the layer.
    #[module(skip)]
    told: Told,
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl<B: Backend> TokenLayer for Listener<B> {
    /// Any backend.
    type Backend = B;

    /// Notes the policies.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let own = step.attention_policy().map(|policy| policy.causal);
        let cross = step.context()?.cross_attention_for(step.layer()).causal;
        self.told.lock().unwrap().push((step.layer(), own, cross));
        Ok(hidden)
    }
}

/// Requires that the policies for one of five added layers reach it and no other one.
///
/// The layers belong to two models around `model` and outnumber its blocks, so that no
/// address could stand for a block. The blocks run one by one, and the last layer runs
/// after the final norm: a policy has to outlast every stage before. A policy for a layer
/// that nobody added is refused, with `refusal` in the message.
fn assert_policies_reach_added_layers<M>(name: &str, model: M, refusal: &str)
where
    M: HookedModel<TestBackend, Input = CausalLmInput<TestBackend>> + StagedModel<TestBackend>,
    M: Module<TestBackend> + ModuleDisplay,
{
    /// The context of a staged run.
    type Context = ExecutionContext<TestBackend>;
    /// Runs every stage of a model, with a context that `choose` gave policies.
    fn run<M: StagedModel<TestBackend>>(
        model: &M,
        choose: impl FnOnce(Context) -> Context,
    ) -> Result<()> {
        let mut state = model.embed(padded_rows())?;
        state.context = choose(state.context);
        for block in 0..model.num_layers() {
            state = model.run_layers(state, block..block + 1)?;
        }
        model.normalize(state).map(drop)
    }
    let told = Told::default();
    let listener = || Listener {
        told: Arc::clone(&told),
        backend: core::marker::PhantomData,
    };
    let (stack, blocks) = (model.stack(), model.num_layers());
    assert!(blocks < 5, "{name} has {blocks} blocks");
    let mut inner = ExtendedModel::new(model.clone());
    for block in [0, 0, 0, blocks - 1] {
        let place = stack.layer(block).residual_post();
        inner.insert(place, listener()).unwrap();
    }
    let mut outer = ExtendedModel::new(inner);
    outer.insert(stack.final_norm(), listener()).unwrap();
    let causal = AttentionPolicy::causal;
    for chosen in 0..5 {
        let layer = stack.added(chosen);
        let outcome = run(&outer, |context| {
            // The later one of two policies for a layer counts.
            context
                .with_layer_attention(layer, AttentionPolicy::bidirectional())
                .with_layer_attention(layer, causal())
                .with_layer_cross_attention(layer, causal())
        });
        outcome.unwrap_or_else(|error| panic!("{name}: {error}"));
        let seen = core::mem::take(&mut *told.lock().unwrap());
        let expected = (0..5).map(|number| {
            let own = number == chosen;
            // Without a policy, a cross-attention sees its whole source.
            (stack.added(number), own.then_some(true), own)
        });
        assert_eq!(seen, expected.collect::<Vec<_>>(), "{name}");
    }
    let refused = |outcome: Result<()>, expected: &str| {
        let message = outcome.expect_err(name).to_string();
        assert!(message.contains(expected), "{name}: {message}");
    };
    let nobody = stack.added(5);
    let own = |context: Context| context.with_layer_attention(nobody, causal());
    refused(run(&outer, own), refusal);
    let cross = |context: Context| context.with_layer_cross_attention(nobody, causal());
    refused(run(&outer, cross), "cross-attention");
    // The model has a block with this index, but no added layer.
    let first = |context: Context| context.with_layer_attention(stack.added(0), causal());
    refused(run(&model, first), refusal);
}

/// A staged run may give any added layer a policy of its own, in every family.
#[test]
fn policies_reach_added_layers_in_every_family() {
    for (family, model) in families() {
        let name = family.model_type();
        assert_policies_reach_added_layers(name, model, ".execution.layer_attention");
    }
    assert_policies_reach_added_layers("t5 encoder", t5_encoder(), "t5.encoder.attention");
    // These two take no policies for their own blocks, and still pass on those of added layers.
    let device = Default::default();
    let refusal = "attention policies, cross-attention, and encoders are not supported";
    let gpt2 = Gpt2ForCausalLm::init(tiny_gpt2(), &device).unwrap();
    assert_policies_reach_added_layers("gpt2", gpt2, refusal);
    let neox = GptNeoXForCausalLm::init(tiny_gpt_neox(), &device).unwrap();
    assert_policies_reach_added_layers("gpt_neox", neox, refusal);
}

/// A policy of a staged run shapes the attention of any block as documented, in every family.
///
/// Muse Glimmer has tests of its own, because it does not show its attention matrices.
#[test]
fn staged_policies_conform_in_every_family() {
    let others = families().filter(|(family, _)| *family != AutoCausalConfig::MuseGlimmer);
    for (family, model) in others {
        eprintln!("{}", family.model_type());
        assert_policies_conform(&model, &rows_with_holes());
    }
}

/// Stages show and edit every point as the complete pass does, in every family.
#[test]
fn stages_conform_in_every_family() {
    for (family, model) in families() {
        eprintln!("{}", family.model_type());
        assert_stages_conform(&model, &rows_with_holes());
    }
}

/// An encoder has no window: its tokens see later ones, from which nothing counts back.
///
/// A policy of a staged run takes the place of the window.
#[test]
fn an_attention_with_a_window_is_refused_in_an_encoder() {
    let config = GroupedQueryAttentionConfig::new(tiny_t5().d_model, 2, 2, 4);
    let attention = config.init(&Default::default()).unwrap();
    let attention = AttentionLayer::<TestBackend>::new(attention);
    let mut model = ExtendedModel::new(t5_encoder());
    let place = Layer::encoder(0).residual_post();
    let layer = model
        .insert(place, attention.with_window(2).unwrap())
        .unwrap();

    let mut state = model.embed(padded_rows()).unwrap();
    let refused = [
        model
            .forward_with_hooks(padded_rows(), &ForwardOptions::default(), &mut Hooks::new())
            .map(drop),
        model.run_layers(state.clone(), 0..1).map(drop),
    ];
    for refused in refused {
        let message = refused.unwrap_err().to_string();
        for part in ["encoder.added.0", "a window counts back"] {
            assert!(message.contains(part), "{message}");
        }
    }
    let policy = AttentionPolicy::causal();
    state.context = state.context.with_layer_attention(layer, policy);
    model.run_layers(state, 0..1).unwrap();
}

/// An added attention sees later tokens in an encoder, but not in a decoder, and never padding.
#[test]
fn added_attentions_follow_the_order_of_their_stack() {
    let device = Default::default();
    let model = T5ForConditionalGeneration::init(tiny_t5(), &device).unwrap();
    let config = GroupedQueryAttentionConfig::new(tiny_t5().d_model, 2, 2, 4);
    let mut model = ExtendedModel::new(AutoSeq2SeqLm::<TestBackend>::from(model));
    let mut insert = |stack: Stack| {
        let attention = AttentionLayer::new(config.init(&device).unwrap());
        let place = stack.layer(0).residual_post();
        model.insert(place, attention).unwrap()
    };
    let added = [insert(Stack::Encoder), insert(Stack::Decoder)];
    let valid = [[false, true, true], [true, true, false]];
    let input = Seq2SeqInput {
        encoder: padded([[0, 7, 8], [12, 4, 0]], valid),
        decoder: padded([[0, 4, 9], [6, 5, 0]], valid),
    };
    let mut hooks = Hooks::new();
    let patterns = added.map(|layer| hooks.capture(layer.self_attention().pattern()));
    model
        .forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)
        .unwrap();
    for (layer, pattern) in added.into_iter().zip(&patterns) {
        let pattern = hooks.get(pattern).unwrap();
        assert_eq!(pattern.dims(), [2, 2, 3, 3], "[batch, head, query, key]");
        let weights = pattern.into_data().to_vec::<f32>().unwrap();
        for (link, weight) in weights.into_iter().enumerate() {
            let (row, query, key) = (link / 18, link / 3 % 3, link % 3);
            let ordered = layer.stack() == Stack::Encoder || key <= query;
            let visible = ordered && valid[row][query] && valid[row][key];
            assert_eq!(
                weight > 0.0,
                visible,
                "{layer}: {query} to {key} of row {row}"
            );
        }
    }
}

// Padding.

/// What a [`Witness`] saw of one pass: its input, and the points that need masks or actions.
type Seen = (Vec<f32>, Vec<PointInfo>);

/// Returns its input and notes what it saw.
#[derive(Module, Debug)]
struct Witness<B: Backend> {
    /// The points of the model.
    #[module(skip)]
    catalog: Vec<PointInfo>,
    /// One entry per pass, shared by every copy of the layer.
    #[module(skip)]
    seen: Arc<Mutex<Vec<Seen>>>,
    /// Keeps the backend; the layer has no parameters.
    backend: core::marker::PhantomData<B>,
}

impl<B: Backend> TokenLayer for Witness<B> {
    /// Any backend.
    type Backend = B;

    /// Notes the states and the points.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let states = hidden.clone().into_data().to_vec().unwrap();
        let catalog = self.catalog.iter().cloned();
        let needed = catalog.filter(|point| step.hooks().needs_point(point.clone()));
        let needed = needed.collect();
        self.seen.lock().unwrap().push((states, needed));
        Ok(hidden)
    }
}

/// A model with a [`Witness`], and the notes of the latter.
type Watched<M> = (
    ExtendedModel<TestBackend, M, Witness<TestBackend>>,
    Arc<Mutex<Vec<Seen>>>,
);

/// Puts a [`Witness`] after `place`.
fn watched<M>(model: M, place: Point<3>) -> Watched<M>
where
    M: HookedModel<TestBackend> + Module<TestBackend> + ModuleDisplay,
    M::Input: MaskedInput<TestBackend>,
{
    let seen = Arc::default();
    let witness = Witness {
        catalog: model.activation_points().unwrap(),
        seen: Arc::clone(&seen),
        backend: core::marker::PhantomData,
    };
    let mut model = ExtendedModel::new(model);
    model.insert(place, witness).unwrap();
    (model, seen)
}

/// A padded pass masks only what an action reads, and a layer gets what the model computed.
#[test]
fn padding_costs_nothing_without_an_action_in_any_family() {
    let input = padded_rows;
    let options = ForwardOptions::default();
    let read = Layer::decoder(0).residual_pre();
    let place = Layer::decoder(0).residual_post();
    for (family, model) in families() {
        let name = family.model_type();
        let (model, seen) = watched(model, place.clone());
        let last = || seen.lock().unwrap().pop().expect(name);
        model.forward(input(), &options).unwrap();
        let (complete, needed) = last();
        assert_eq!(needed, [], "{name}");
        // A staged run hands over the same states, those of padding included.
        let state = model.embed(input()).unwrap();
        model.run_layers(state, 0..1).unwrap();
        let (staged, needed) = last();
        assert_eq!(needed, [], "{name}");
        let gap = crate::models::shared::test_support::max_gap(&complete, &staged);
        assert!(gap < 1e-5, "{name}: {gap}");

        let mut hooks = Hooks::new();
        hooks.capture(&read);
        model
            .forward_with_hooks(input(), &options, &mut hooks)
            .unwrap();
        assert_eq!(last().1, [read.info()], "{name}");
    }

    let model = T5ForConditionalGeneration::init(tiny_t5(), &Default::default()).unwrap();
    let (model, seen) = watched(AutoSeq2SeqLm::from(model), place);
    let mut hooks = Hooks::new();
    for expected in [vec![], vec![read.info()]] {
        let input = Seq2SeqInput {
            encoder: input(),
            decoder: input(),
        };
        model
            .forward_with_hooks(input, &options, &mut hooks)
            .unwrap();
        assert_eq!(seen.lock().unwrap().pop().expect("t5").1, expected);
        hooks.capture(&read);
    }
}

/// Names the `[batch, token, channel]` points whose captures hold more than zeros at padding.
fn unmasked_points<M>(model: &M, input: M::Input) -> Vec<String>
where
    M: HookedModel<TestBackend>,
    M::Input: MaskedInput<TestBackend>,
{
    let mask = |stack| input.token_mask(stack).unwrap().as_tensor().clone();
    let (encoder, decoder) = (mask(Stack::Encoder), mask(Stack::Decoder));
    let mut hooks = Hooks::new();
    let mut captures = Vec::new();
    for point in model.activation_points().unwrap() {
        if matches!(point.axes.as_slice(), [Axis::Batch, Axis::Token, _]) {
            let name = point.name.clone();
            captures.push((name, hooks.capture(Point::<3>::try_from(point).unwrap())));
        }
    }
    let options = ForwardOptions::default();
    model
        .forward_with_hooks(input, &options, &mut hooks)
        .unwrap();
    captures.retain(|(name, capture)| {
        let activation = hooks.get(capture).unwrap();
        let mask = if name.starts_with("encoder.") {
            &encoder
        } else {
            &decoder
        };
        let real = mask.clone().unsqueeze_dim::<3>(2).expand(activation.dims());
        activation.mask_fill(real, 0.0).abs().max().into_scalar() > 0.0
    });
    captures.into_iter().map(|(name, _)| name).collect()
}

/// The built-in points read zero at padding in the families that the guide names, not in others.
#[test]
fn padding_of_captures_is_zero_only_where_the_guide_says_so() {
    let input = padded_rows;
    for (family, model) in families() {
        let masked = matches!(
            family,
            AutoCausalConfig::Llama
                | AutoCausalConfig::Gemma
                | AutoCausalConfig::Qwen3Moe
                | AutoCausalConfig::GptOss
                | AutoCausalConfig::NemotronH
                | AutoCausalConfig::DeepseekV2
                | AutoCausalConfig::Qwen3_5
        );
        let unmasked = unmasked_points(&model, input());
        let name = family.model_type();
        assert_eq!(unmasked.is_empty(), masked, "{name}: {unmasked:?}");
    }

    // Of T5 only the decoder has masks.
    let model = T5ForConditionalGeneration::init(tiny_t5(), &Default::default()).unwrap();
    let input = Seq2SeqInput {
        encoder: input(),
        decoder: padded(
            [[0, 4, 9], [0, 5, 0]],
            [[true, true, true], [true, true, false]],
        ),
    };
    let unmasked = unmasked_points(&deterministic_parameters(model, 5), input);
    assert!(!unmasked.is_empty());
    let encoder = unmasked.iter().filter(|name| name.starts_with("encoder."));
    assert_eq!(encoder.count(), unmasked.len(), "{unmasked:?}");
}
