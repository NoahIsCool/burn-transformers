//! Hooks around complete generations: what the loop adds to a model's cached passes.
//!
//! That captures and edits agree with stateless passes is checked for every
//! family by `models::shared::hook_conformance`. These tests are about the loop
//! itself: token selection, stopping, streaming and positions work as without
//! hooks, callbacks learn where they are, and a generation that ends early or
//! fails says so.

use core::cell::RefCell;

use burn::tensor::{Int, Tensor};

use super::{
    CausalGenerationOutput, CausalGenerationRequest, generate_causal,
    generate_causal_streaming_with_hooks, generate_causal_with_hooks,
};
use crate::{
    CausalLmInput, Error, FinishReason, GenerationConfig, SamplingStrategy,
    cache::CacheConfig,
    intervention::{Axis, Hooks, Layer, Stack},
    models::llama::{
        LlamaVariant,
        model::test_support::{B, VOCABULARY, host, input, ints, mask, tiny_model},
    },
};

/// Asks for a greedy continuation of `prompt` by `max_new_tokens` tokens.
fn request(prompt: CausalLmInput<B>, max_new_tokens: usize) -> CausalGenerationRequest<B> {
    let [batch, columns] = prompt.token_ids.dims();
    CausalGenerationRequest {
        prompt,
        cache: CacheConfig::new(batch, columns + max_new_tokens).unwrap(),
        generation: GenerationConfig {
            max_new_tokens,
            ..GenerationConfig::default()
        },
        prefill_chunk_size: None,
        vocabulary_size: VOCABULARY,
    }
}

/// One row of five tokens.
fn text() -> CausalLmInput<B> {
    input(ints([[3, 17, 8, 25, 11]]), None, None)
}

/// Two rows, the first with two columns of left padding.
fn padded_text() -> CausalLmInput<B> {
    let valid = mask([[false, false, true, true, true], [true; 5]]);
    let tokens = ints([[0, 0, 21, 4, 13], [8, 30, 7, 11, 5]]);
    input(tokens, Some(valid), None)
}

/// Returns the generated tokens of one row.
fn tokens(output: &CausalGenerationOutput, row: usize) -> &[u32] {
    &output.sequences[row].token_ids
}

/// Selection, penalties and stop conditions see the same scores when hooks change nothing.
#[test]
fn hooks_without_effect_change_no_generation() {
    /// Changes the settings of a greedy request.
    type Setting<'a> = &'a dyn Fn(&mut CausalGenerationRequest<B>);
    let model = tiny_model(LlamaVariant::Mistral, 71);
    let greedy = generate_causal(&model, request(padded_text(), 8)).unwrap();
    let end = tokens(&greedy, 0)[1];
    let stop = tokens(&greedy, 1)[1..3].to_vec();
    let settings: [(&str, bool, Setting); 9] = [
        ("greedy", false, &|_| {}),
        ("prompt chunks", false, &|request| {
            request.prefill_chunk_size = Some(2);
        }),
        ("one token", true, &|request| {
            request.generation.max_new_tokens = 1;
        }),
        ("end of text", true, &|request| {
            request.generation.eos_token_ids = vec![end];
        }),
        ("stop sequence", true, &|request| {
            request.generation.stop_sequences = vec![stop.clone()];
        }),
        ("minimum length", true, &|request| {
            request.generation.eos_token_ids = vec![end];
            request.generation.min_new_tokens = 4;
        }),
        ("penalties", true, &|request| {
            request.generation.repetition_penalty = 5.0;
            request.generation.presence_penalty = 2.0;
            request.generation.frequency_penalty = 2.0;
        }),
        ("top-k sampling", true, &|request| {
            request.generation.strategy = SamplingStrategy::Sample;
            request.generation.top_k = Some(9);
            request.generation.seed = 3;
        }),
        ("top-p sampling", true, &|request| {
            request.generation.strategy = SamplingStrategy::Sample;
            request.generation.temperature = 1.5;
            request.generation.top_p = Some(0.8);
            request.generation.seed = 4;
        }),
    ];
    for (name, changes_output, setting) in settings {
        let mut request = request(padded_text(), 8);
        setting(&mut request);
        let plain = generate_causal(&model, request.clone()).unwrap();
        // Prompt chunks may round log probabilities differently, but choose the same tokens.
        let same_tokens = (0..2).all(|row| tokens(&plain, row) == tokens(&greedy, row));
        let expected = if changes_output {
            plain != greedy
        } else {
            same_tokens
        };
        assert!(expected, "{name}: no contrast");
        let mut hooks = Hooks::new();
        hooks.edit(Layer::decoder(0).residual_post(), |hidden| hidden);
        let _states = hooks.capture(Stack::Decoder.final_norm());
        let hooked = generate_causal_with_hooks(&model, request, &mut hooks).unwrap();
        assert_eq!(hooked, plain, "{name}");
    }
}

/// Callbacks learn which pass runs and which columns it holds; every prompt chunk is a pass.
#[test]
fn sites_tell_the_pass_and_its_columns() {
    let model = tiny_model(LlamaVariant::Llama, 72);
    let seen = RefCell::new(Vec::new());
    let mut hooks = Hooks::new();
    let later = Layer::decoder(0).residual_post().tokens(1..);
    hooks.edit_at(later, |hidden, site| {
        let selected = hidden.dims()[1];
        let site = (site.pass, site.columns.clone(), selected);
        seen.borrow_mut().push(site);
        hidden
    });
    let mut request = request(text(), 3);
    request.prefill_chunk_size = Some(2);
    generate_causal_with_hooks(&model, request, &mut hooks).unwrap();
    drop(hooks);
    let expected = [
        (0, 1..2, 1),
        (1, 2..4, 2),
        (2, 4..5, 1),
        (3, 5..6, 1),
        (4, 6..7, 1),
    ];
    assert_eq!(seen.into_inner(), expected);
}

/// A hooked generation streams every token once, in order, with its finish reason.
#[test]
fn hooked_streaming_reports_every_token_once() {
    let model = tiny_model(LlamaVariant::Llama, 73);
    let mut hooks = Hooks::new();
    let generated = Layer::decoder(0).residual_post().tokens(5..);
    hooks.edit(generated, |hidden| hidden * 0.5 + 0.25);
    let mut streamed = Vec::new();
    let output =
        generate_causal_streaming_with_hooks(&model, request(text(), 4), &mut hooks, |token| {
            streamed.push(token);
            Ok(())
        })
        .unwrap();
    assert_eq!(streamed.len(), 4);
    for (step, token) in streamed.iter().enumerate() {
        assert_eq!((token.sequence, token.step), (0, step));
        assert_eq!(token.token_id, tokens(&output, 0)[step]);
        let last = (step == 3).then_some(FinishReason::Length);
        assert_eq!(token.finish_reason, last);
    }
}

/// The model never reads the last token of a generation, so its column is reported as unreached.
#[test]
fn the_last_generated_token_has_no_activations() {
    let model = tiny_model(LlamaVariant::Llama, 74);
    let residual = Layer::decoder(1).residual_post();
    let mut hooks = Hooks::new();
    let read = hooks.capture(residual.tokens(5..7));
    let open = hooks.capture(residual.tokens(5..));
    let beyond = hooks.capture(residual.tokens(5..8));
    generate_causal_with_hooks(&model, request(text(), 3), &mut hooks).unwrap();
    assert_eq!(hooks.get(&read).unwrap().dims(), [1, 2, 16]);
    assert_eq!(hooks.get(&open).unwrap().dims(), [1, 2, 16]);
    let error = hooks.get(&beyond).unwrap_err().to_string();
    assert!(error.contains("ended after 7 processed columns"), "{error}");
    let [unreached] = hooks.unreached() else {
        panic!("one action has no last token: {:?}", hooks.unreached());
    };
    assert_eq!(unreached.point, residual.info());
    let selection = (unreached.axis, unreached.start, unreached.end);
    assert_eq!(selection, (Axis::Token, 5, Some(8)));

    // No budget can reach a ninth column, which is known before the model runs.
    let mut hooks = Hooks::new();
    hooks.edit(residual.tokens(5..9), |_| panic!("no pass may start"));
    let error = generate_causal_with_hooks(&model, request(text(), 3), &mut hooks).unwrap_err();
    assert!(matches!(error, Error::Configuration { .. }), "{error}");
}

/// A generation may end before the tokens of an action, which then has no effect and is listed.
#[test]
fn generations_may_end_before_an_action_starts() {
    let model = tiny_model(LlamaVariant::Llama, 75);
    let residual = Layer::decoder(1).residual_post();
    let pattern = Layer::decoder(1).self_attention().pattern();
    let first = tokens(&generate_causal(&model, request(text(), 1)).unwrap(), 0)[0];
    let mut ended = request(text(), 4);
    ended.generation.eos_token_ids = vec![first];
    for request in [request(text(), 1), ended] {
        let plain = generate_causal(&model, request.clone()).unwrap();
        let mut hooks = Hooks::new();
        let selections = [residual.tokens(5..), residual.tokens(5..6)];
        for selection in &selections {
            hooks.edit(selection.clone(), |_| panic!("no generated token is read"));
        }
        let captures = selections.map(|selection| hooks.capture(selection));
        let keys = hooks.capture(pattern.keys(5..6));
        let prompt = hooks.capture(residual.tokens(..5));
        let output = generate_causal_with_hooks(&model, request, &mut hooks).unwrap();
        assert_eq!(tokens(&output, 0), tokens(&plain, 0));
        assert_eq!(
            output.sequences[0].finish_reason,
            plain.sequences[0].finish_reason
        );
        for capture in &captures {
            assert!(hooks.get(capture).is_err());
        }
        assert!(hooks.get(&keys).is_err());
        assert_eq!(hooks.get(&prompt).unwrap().dims(), [1, 5, 16]);
        assert_eq!(hooks.unreached().len(), 5, "{:?}", hooks.unreached());
    }
}

/// From its last token on, a row that has ended reads zero while the others continue.
#[test]
fn finished_rows_read_zero() {
    let model = tiny_model(LlamaVariant::Llama, 73);
    let prompt = || input(ints([[3, 17, 8], [12, 5, 30]]), None, None);
    let free = generate_causal(&model, request(prompt(), 6)).unwrap();
    let step = |row: usize, token| {
        let step = tokens(&free, row).iter().position(|&other| other == token);
        step.unwrap_or(5)
    };
    // The token that one row emits longest before the other.
    let ids = [tokens(&free, 0), tokens(&free, 1)].concat();
    let end = ids
        .into_iter()
        .max_by_key(|&id| step(0, id).abs_diff(step(1, id)));
    let end = end.unwrap();
    let mut ended = request(prompt(), 6);
    ended.generation.eos_token_ids = vec![end];
    let mut hooks = Hooks::new();
    let states = hooks.capture(Layer::decoder(2).residual_post());
    let output = generate_causal_with_hooks(&model, ended, &mut hooks).unwrap();
    let read = [0, 1].map(|row| 3 + tokens(&output, row).len() - 1);
    assert_ne!(read[0], read[1], "both rows end at the same step");
    let states = hooks.get(&states).unwrap();
    assert_eq!(states.dims(), [2, read[0].max(read[1]), 16]);
    let columns = states.dims()[1];
    for (index, state) in host(states).chunks(16).enumerate() {
        let (row, column) = (index / columns, index % columns);
        let zero = state.iter().all(|&value| value == 0.0);
        assert_eq!(zero, column >= read[row], "row {row}, column {column}");
    }
}

/// A capture of nothing but padding does not depend on how the prompt is split.
///
/// The prompt ends in two columns of padding, and no decode pass follows it. In
/// chunks of two columns, none of the passes holds any of the selected columns.
#[test]
fn padding_reads_zero_whatever_the_chunk_size() {
    let model = tiny_model(LlamaVariant::Llama, 51);
    let attention = Layer::decoder(0).self_attention();
    for chunk in [None, Some(3), Some(2), Some(1)] {
        let valid = mask([[true, true, true, true, false, false]]);
        let mut request = request(input(ints([[3, 17, 8, 25, 0, 0]]), Some(valid), None), 1);
        request.prefill_chunk_size = chunk;
        let mut hooks = Hooks::new();
        let residual = hooks.capture(Layer::decoder(0).residual_post().tokens(4..6));
        let queries = hooks.capture(attention.pattern().tokens(4..6));
        let keys = hooks.capture(attention.pattern().keys(4..6));
        let open = hooks.capture(attention.head_context().tokens(4..));
        generate_causal_with_hooks(&model, request, &mut hooks).unwrap();
        assert!(hooks.unreached().is_empty(), "chunks of {chunk:?}");
        let residual = hooks.get(&residual).unwrap();
        assert_eq!(residual.dims(), [1, 2, 16], "chunks of {chunk:?}");
        let [queries, keys, open] = [queries, keys, open].map(|read| hooks.get(&read).unwrap());
        assert_eq!(queries.dims(), [1, 4, 2, 6], "chunks of {chunk:?}");
        assert_eq!(keys.dims(), [1, 4, 6, 2], "chunks of {chunk:?}");
        assert_eq!(open.dims(), [1, 4, 2, 4], "chunks of {chunk:?}");
        let values = [host(residual), host(queries), host(keys), host(open)].concat();
        assert!(values.iter().all(|&value| value == 0.0));
    }
}

/// A selection that no activation can hold fails in the first pass, however late its tokens come.
#[test]
fn impossible_heads_are_reported_before_their_tokens_come() {
    let model = tiny_model(LlamaVariant::Llama, 52);
    let attention = Layer::decoder(1).self_attention();
    for point in [
        attention.query(),
        attention.scores(),
        attention.pattern(),
        attention.head_context(),
    ] {
        let mut hooks = Hooks::new();
        let steps = RefCell::new(0);
        hooks.observe(Layer::decoder(2).residual_post(), |_| {
            *steps.borrow_mut() += 1;
        });
        hooks.edit(point.tokens(7..).head(4), |heads| heads);
        let error = generate_causal_with_hooks(&model, request(text(), 4), &mut hooks).unwrap_err();
        assert!(error.to_string().contains("outside extent 4"), "{error}");
        drop(hooks);
        assert_eq!(*steps.borrow(), 0, "the first pass must fail");
    }
}

/// Generated tokens continue the explicit positions of the prompt, with and without hooks.
#[test]
fn hooked_generations_continue_explicit_positions() {
    let model = tiny_model(LlamaVariant::Llama, 76);
    let generate = |positions: Option<Tensor<B, 2, Int>>, hooked: bool| {
        let mut request = request(text(), 4);
        request.prompt.position_ids = positions;
        let mut hooks = Hooks::new();
        if hooked {
            hooks.edit(Layer::decoder(0).residual_post(), |hidden| hidden);
        }
        generate_causal_with_hooks(&model, request, &mut hooks).unwrap()
    };
    let positions = || Some(ints([[4, 6, 9, 13, 20]]));
    assert_eq!(generate(positions(), true), generate(positions(), false));
    assert_ne!(generate(positions(), true), generate(None, true));
}

/// A cancelled or refused generation leaves no captures, neither its own nor earlier ones.
#[test]
fn failed_generations_leave_no_captures() {
    let model = tiny_model(LlamaVariant::Llama, 77);
    let mut hooks = Hooks::new();
    let prompt = hooks.capture(Layer::decoder(0).residual_post().tokens(..2));
    let _output = generate_causal_with_hooks(&model, request(text(), 3), &mut hooks).unwrap();
    assert!(hooks.get(&prompt).is_ok());

    let error =
        generate_causal_streaming_with_hooks(&model, request(text(), 3), &mut hooks, |token| {
            if token.step == 1 {
                return Err(Error::Generation("cancelled".into()));
            }
            Ok(())
        })
        .unwrap_err();
    assert!(error.to_string().contains("cancelled"), "{error}");
    assert!(hooks.get(&prompt).is_err(), "cancelled");

    let _output = generate_causal_with_hooks(&model, request(text(), 3), &mut hooks).unwrap();
    assert!(hooks.get(&prompt).is_ok(), "usable again");
    let mut refused = request(text(), 3);
    refused.cache = CacheConfig::new(1, 2).unwrap();
    let error = generate_causal_with_hooks(&model, refused, &mut hooks).unwrap_err();
    assert!(error.to_string().contains("cache capacity"), "{error}");
    assert!(hooks.get(&prompt).is_err(), "refused");
}

/// One collection serves any number of generations, each of which starts from nothing.
#[test]
fn hooks_serve_several_generations() {
    let model = tiny_model(LlamaVariant::Mistral, 78);
    let mut hooks = Hooks::new();
    let generated = Layer::decoder(0).residual_post().tokens(5..);
    hooks.edit(generated, |hidden| hidden * 0.5 + 0.25);
    let states = hooks.capture(Layer::decoder(2).residual_post());
    let mut generate = |prompt, budget| {
        let request = request(prompt, budget);
        let output = generate_causal_with_hooks(&model, request, &mut hooks).unwrap();
        (output, host(hooks.get(&states).unwrap()))
    };
    let first = generate(text(), 4);
    let other = generate(padded_text(), 6);
    assert_ne!(first.1.len(), other.1.len());
    assert_eq!(generate(text(), 4), first);
}
