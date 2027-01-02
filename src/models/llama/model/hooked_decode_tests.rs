//! Hooks in cached Llama-family passes: every point, padding layout, and cache storage.
//!
//! Most checks are `models::shared::hook_conformance`; this file chooses the
//! texts. Between them the variants cover global and sliding layers, ring storage
//! that wraps (window 3 under longer texts), Q/K norms, output norms, and a layer
//! without rotation. The other tests are about calls that a caller's own loop
//! can make: steps outside a sequence, sequences over a cache that already holds
//! tokens, and calls that a sequence must refuse.

use proptest::{prelude::*, sample::Index};

use super::super::test_support::{
    B, VOCABULARY, assert_close, host, input, ints, mask, tiny_model,
};
use super::*;
use crate::{
    architecture::HookedModel,
    cache::CacheConfig,
    intervention::{Layer, SequencePlan, random_actions::random_actions},
    models::{
        llama::LlamaVariant,
        shared::hook_conformance::{
            HookCase, assert_abandoned_passes_leave_the_cache, assert_cached_attentions_conform,
            assert_cached_hooks_conform, assert_calls_without_a_token_conform,
            assert_explicit_positions_conform, assert_generation_hooks_conform,
            assert_half_precision_hooks_conform, assert_mixing_edits_conform,
            assert_padding_captures_conform, assert_padding_links_conform,
            assert_random_actions_conform, assert_refused_calls_conform,
            assert_unrequested_matrices_stay_fused, random_cases,
        },
    },
};

/// Allocates a state for `batch` rows of up to `capacity` tokens.
fn state_for(model: &LlamaForCausalLm<B>, batch: usize, capacity: usize) -> LlamaDecodeState<B> {
    let config = CacheConfig::new(batch, capacity).unwrap();
    model
        .new_decode_state_for(config, &Default::default())
        .unwrap()
}

/// A dense batch: slots are columns and keys are chronological.
#[test]
fn dense_batches_conform_in_every_variant() {
    let case = HookCase::new(
        &[
            &[3, 17, 8, 25, 11, 4, 29].map(Some),
            &[12, 5, 30, 9, 21, 14, 7].map(Some),
        ],
        4,
    );
    for variant in LlamaVariant::ALL {
        let model = tiny_model(variant, 31);
        assert!(
            assert_cached_hooks_conform(&model, &case).is_empty(),
            "{variant:?}"
        );
        assert_cached_attentions_conform(&model, &case);
    }
}

/// Left padding, chunks without any token of a row, and a row that ends early.
#[test]
fn padded_chunks_and_finished_rows_conform() {
    let rows: [&[Option<i64>]; 3] = [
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
        &[
            None,
            Some(3),
            Some(28),
            Some(2),
            Some(6),
            Some(19),
            Some(1),
            Some(10),
        ],
    ];
    // Mistral keeps every layer in a ring, Qwen2 only some, Llama none.
    for variant in [
        LlamaVariant::Mistral,
        LlamaVariant::Qwen2,
        LlamaVariant::Llama,
    ] {
        let model = tiny_model(variant, 32);
        for case in [
            HookCase::new(&rows, 5).chunked(2),
            // A second turn: several columns at once after the prompt, over rows of unequal length.
            HookCase::new(&rows, 3).stepped(2),
        ] {
            assert!(
                assert_cached_hooks_conform(&model, &case).is_empty(),
                "{variant:?}"
            );
            assert_cached_attentions_conform(&model, &case);
        }
    }
}

/// Calls in which no row holds a token return zero probabilities of the usual shape.
#[test]
fn attentions_of_calls_without_a_token_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, Some(8), Some(25), None, Some(4), None],
        &[None, None, None, Some(9), None, None, None],
    ];
    for variant in [LlamaVariant::Mistral, LlamaVariant::Llama] {
        let model = tiny_model(variant, 38);
        assert_cached_attentions_conform(&model, &HookCase::new(&rows, 4).chunked(2));
    }
}

/// Calls in which no row has a token return zeros of the usual shapes and dtypes.
#[test]
fn outputs_of_calls_without_a_token_conform() {
    for variant in LlamaVariant::ALL {
        assert_calls_without_a_token_conform(&tiny_model(variant, 59));
    }
}

/// Attention captures of nothing but padding are zeros of the usual shape.
#[test]
fn attention_to_padding_conforms() {
    for variant in LlamaVariant::ALL {
        assert_padding_links_conform(&tiny_model(variant, 39));
    }
}

/// Captures of padding have their usual shape, whatever else the same passes compute.
#[test]
fn captures_of_padding_conform_beside_every_point() {
    for variant in LlamaVariant::ALL {
        assert_padding_captures_conform(&tiny_model(variant, 39));
    }
}

/// F16 and BF16 models keep their dtype and give the stateless results up to rounding.
#[test]
fn half_precision_hooks_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[Some(12), Some(5), Some(30), Some(9), Some(21), None],
    ];
    for variant in [LlamaVariant::Mistral, LlamaVariant::Llama] {
        let model = tiny_model(variant, 39);
        let case = HookCase::new(&rows, 4).chunked(3);
        assert_half_precision_hooks_conform(&model, &case);
    }
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(96))]

    /// Any actions on any text, however it is padded and split, act as in one stateless pass.
    #[test]
    fn random_actions_conform(
        variant in prop::sample::select(LlamaVariant::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        actions in random_actions(),
    ) {
        assert_random_actions_conform(&tiny_model(variant, 40), &case, &actions);
    }

    /// Edits may combine rows, heads, and channels.
    #[test]
    fn mixing_edits_conform(
        variant in prop::sample::select(LlamaVariant::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        point in any::<Index>(),
        axis in any::<Index>(),
    ) {
        assert_mixing_edits_conform(&tiny_model(variant, 50), &case, point, axis);
    }

    /// Nothing that a failed pass wrote reaches a later one.
    #[test]
    fn abandoned_passes_leave_the_cache(
        variant in prop::sample::select(LlamaVariant::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        failing in any::<Index>(),
    ) {
        assert_abandoned_passes_leave_the_cache(&tiny_model(variant, 51), &case, failing);
    }
}

/// Refused calls leave no captures of an earlier one, and fail as they do without hooks.
#[test]
fn refused_calls_conform() {
    for variant in LlamaVariant::ALL {
        assert_refused_calls_conform(&tiny_model(variant, 52));
    }
}

/// Attention materializes its matrix only in the passes in which an action needs it.
#[test]
fn unrequested_matrices_stay_fused() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[12, 5, 30, 9, 21, 7].map(Some),
    ];
    for variant in LlamaVariant::ALL {
        let case = HookCase::new(&rows, 3);
        assert_unrequested_matrices_stay_fused(&tiny_model(variant, 53), &case);
    }
}

/// Interior padding is compacted into a gathered block, yet hooks address the caller's columns.
#[test]
fn interior_padding_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[Some(3), None, Some(8), Some(25), Some(11), Some(4)],
        &[Some(12), Some(5), None, Some(9), Some(21), Some(14)],
    ];
    let model = tiny_model(LlamaVariant::Qwen2, 33);
    assert!(assert_cached_hooks_conform(&model, &HookCase::new(&rows, 4)).is_empty());
}

/// A skipped all-padding chunk keeps the address of every later token.
#[test]
fn hooked_generation_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, None, Some(8), Some(25)],
        &[None, None, Some(5), Some(30), Some(9)],
    ];
    let mut uneven = false;
    for variant in LlamaVariant::ALL {
        let model = tiny_model(variant, 34);
        let prompt = HookCase::new(&rows, 5).chunked(2);
        let lengths = assert_generation_hooks_conform(&model, &prompt, 5, VOCABULARY);
        uneven |= lengths[0] != lengths[1];
    }
    assert!(uneven, "no model ends its rows at different steps");
}

/// A call in which no row has a token has nothing to hook, except inside a sequence.
#[test]
fn inactive_calls_reject_actions_of_their_own() {
    let model = tiny_model(LlamaVariant::Llama, 35);
    let options = ForwardOptions::default();
    let mut state = state_for(&model, 1, 4);
    model
        .prefill(input(ints([[1, 2]]), None, None), &mut state, &options)
        .unwrap();
    let inactive = || DecodeInput::new(ints([[0]])).with_mask(mask([[false]]));
    let mut hooks = Hooks::new();
    hooks
        .run(Vec::new(), |hooks| {
            model.decode_with_hooks(inactive(), &mut state, &options, hooks)
        })
        .expect("nothing is registered");
    let _capture = hooks.capture(Layer::decoder(0).residual_post());
    let error = model
        .decode_with_hooks(inactive(), &mut state, &options, &mut hooks)
        .unwrap_err();
    assert!(
        error.to_string().contains("no activation to act on"),
        "{error}"
    );
    assert_eq!(state.lengths(), [2]);
}

/// One pass on its own addresses its input columns and all cache positions.
#[test]
fn a_single_decode_step_sees_the_whole_history() {
    let model = tiny_model(LlamaVariant::Mistral, 36);
    let options = ForwardOptions::default();
    let mut state = state_for(&model, 1, 8);
    let prompt: CausalLmInput<B> = input(ints([[3, 17, 8, 25]]), None, None);
    model.prefill(prompt, &mut state, &options).unwrap();
    let pattern = Layer::decoder(1).self_attention().pattern();
    let residual = Layer::decoder(1).residual_post();
    let mut hooks = Hooks::new();
    let links = hooks.capture(&pattern);
    let hidden = hooks.capture(residual.token(0));
    let step = DecodeInput::new(ints([[11]]));
    model
        .decode_with_hooks(step, &mut state, &options, &mut hooks)
        .unwrap();
    assert_eq!(hooks.get(&hidden).unwrap().dims(), [1, 1, 16]);
    let links = hooks.get(&links).unwrap();
    assert_eq!(
        links.dims(),
        [1, 4, 1, 5],
        "one query, five cache positions"
    );

    // The window of three excludes the two oldest positions; the rest match the stateless pass.
    let mut hooks = Hooks::new();
    let complete = hooks.capture(pattern.query_token(4));
    let text = input(ints([[3, 17, 8, 25, 11]]), None, None);
    HookedModel::forward_with_hooks(&model, text, &options, &mut hooks).unwrap();
    let expected = hooks.get(&complete).unwrap();
    links.into_data().assert_approx_eq::<f32>(
        &expected.into_data(),
        burn::tensor::Tolerance::absolute(2e-5),
    );
}

/// Rows of unequal length: a pass on its own names every row's keys by cache position.
#[test]
fn a_single_decode_step_names_keys_by_cache_position() {
    let tokens = [[0, 3, 17, 8], [12, 5, 30, 9]];
    let prompt = || {
        let valid = mask([[false, true, true], [true, true, true]]);
        input(ints(tokens).narrow(1, 0, 3), Some(valid), None)
    };
    let pattern = Layer::decoder(1).self_attention().pattern();
    let options = ForwardOptions::default();
    for variant in [LlamaVariant::Mistral, LlamaVariant::Llama] {
        let model = tiny_model(variant, 61);
        let mut reference = Hooks::new();
        let complete = reference.capture(pattern.query_token(3));
        let valid = mask([[false, true, true, true], [true; 4]]);
        let text = input(ints(tokens), Some(valid), None);
        HookedModel::forward_with_hooks(&model, text, &options, &mut reference).unwrap();
        let expected = host(reference.get(&complete).unwrap());

        let mut state = state_for(&model, 2, 6);
        model.prefill(prompt(), &mut state, &options).unwrap();
        let mut hooks = Hooks::new();
        let links = hooks.capture(&pattern);
        let step = DecodeInput::new(ints([[8], [9]]));
        model
            .decode_with_hooks(step, &mut state, &options, &mut hooks)
            .unwrap();
        let links = hooks.get(&links).unwrap();
        assert_eq!(links.dims(), [2, 4, 1, 4], "{variant:?}");
        for (index, link) in host(links).into_iter().enumerate() {
            // The first row starts at column 1: its position p is column p + 1, and p = 3 is empty.
            let expected = match (index / 16, index % 4) {
                (0, 3) => 0.0,
                (0, _) => expected[index + 1],
                _ => expected[index],
            };
            assert!((link - expected).abs() < 2e-5, "{variant:?}, link {index}");
        }

        // A finished row keeps its keys, also when it is the longest.
        let mut state = state_for(&model, 2, 6);
        model.prefill(prompt(), &mut state, &options).unwrap();
        let step = DecodeInput::new(ints([[8], [0]])).with_mask(mask([[true], [false]]));
        let mut hooks = Hooks::new();
        let links = hooks.capture(&pattern);
        model
            .decode_with_hooks(step, &mut state, &options, &mut hooks)
            .unwrap();
        assert_eq!(state.lengths(), [3, 3]);
        assert_eq!(hooks.get(&links).unwrap().dims(), [2, 4, 1, 3]);
    }
}

/// Inside a sequence, a call without any token still counts its columns.
#[test]
fn calls_without_a_token_keep_the_address_of_later_ones() {
    let model = tiny_model(LlamaVariant::Llama, 41);
    let options = ForwardOptions::default();
    let residual = Layer::decoder(1).residual_post();
    let mut state = state_for(&model, 1, 4);
    let mut hooks = Hooks::new();
    let actual = hooks.capture(&residual);
    let points = model.cached_activation_points().unwrap();
    hooks
        .run_passes(points, SequencePlan::new(4), |hooks| {
            let prompt = input(ints([[3, 17]]), None, None);
            model.prefill_with_hooks(prompt, &mut state, &options, hooks)?;
            let nothing = DecodeInput::new(ints([[0]])).with_mask(mask([[false]]));
            model.decode_with_hooks(nothing, &mut state, &options, hooks)?;
            model.decode_with_hooks(DecodeInput::new(ints([[8]])), &mut state, &options, hooks)
        })
        .unwrap();
    let actual = hooks.get(&actual).unwrap();
    assert_eq!(actual.dims(), [1, 4, 16]);

    let mut hooks = Hooks::new();
    let expected = hooks.capture(&residual);
    let valid = mask([[true, true, false, true]]);
    let text = input(ints([[3, 17, 0, 8]]), Some(valid), None);
    HookedModel::forward_with_hooks(&model, text, &options, &mut hooks).unwrap();
    let expected = hooks.get(&expected).unwrap();
    assert_close(actual, expected, 2e-5, "with a call without a token");
}

/// Whatever changes the cache behind a sequence's back is refused instead of misread.
#[test]
fn sequences_refuse_a_cache_they_cannot_account_for() {
    /// The tested model.
    type Model = LlamaForCausalLm<B>;
    /// Its cache.
    type State = LlamaDecodeState<B>;
    /// Something that happens to the cache between two hooked passes.
    type Change<'a> = &'a dyn Fn(&Model, &mut State) -> crate::Result<()>;
    let model = tiny_model(LlamaVariant::Llama, 42);
    let options = ForwardOptions::default();
    let prompt = || {
        let valid = mask([[false, true, true], [true, true, true]]);
        input(ints([[0, 3, 17], [12, 5, 30]]), Some(valid), None)
    };
    let step = || DecodeInput::new(ints([[8], [9]]));
    let decode = |model: &Model, state: &mut State| {
        let output = model.decode(step(), state, &ForwardOptions::default());
        output.map(|_| ())
    };
    let changes: [(&str, Change<'_>); 4] = [
        ("a plain call", &decode),
        ("truncation", &|_, state| state.truncate(&[1, 3])),
        ("reordering", &|_, state| state.reorder(&[1, 1])),
        ("reset", &|_, state| state.reset()),
    ];
    let pattern = Layer::decoder(1).self_attention().pattern();
    for (name, change) in changes {
        let mut state = state_for(&model, 2, 8);
        let mut hooks = Hooks::new();
        let links = hooks.capture(&pattern);
        let points = model.cached_activation_points().unwrap();
        let error = hooks
            .run_passes(points, SequencePlan::new(8), |hooks| {
                model.prefill_with_hooks(prompt(), &mut state, &options, hooks)?;
                change(&model, &mut state)?;
                model.decode_with_hooks(step(), &mut state, &options, hooks)
            })
            .unwrap_err();
        assert!(
            error.to_string().contains("this sequence account for"),
            "{name}: {error}"
        );
        assert!(hooks.get(&links).is_err(), "{name}");
    }

    // Tokens from before the sequence must be declared.
    let mut state = state_for(&model, 2, 8);
    model.prefill(prompt(), &mut state, &options).unwrap();
    let mut hooks = Hooks::new();
    let _links = hooks.capture(&pattern);
    let points = model.cached_activation_points().unwrap();
    let error = hooks
        .run_passes(points, SequencePlan::new(8), |hooks| {
            model.decode_with_hooks(step(), &mut state, &options, hooks)
        })
        .unwrap_err();
    assert!(error.to_string().contains("SequencePlan::after"), "{error}");
    assert_eq!(state.lengths(), [2, 3]);
}

/// Keys and values that a failed step wrote ahead of the committed ones never reach a later step.
#[test]
fn failed_steps_leave_no_trace_in_later_ones() {
    let model = tiny_model(LlamaVariant::Llama, 43);
    let options = ForwardOptions::default();
    let filled = || {
        let mut state = state_for(&model, 2, 8);
        let valid = mask([[false, true, true], [true, true, true]]);
        let prompt = input(ints([[0, 3, 17], [12, 5, 30]]), Some(valid), None);
        model.prefill(prompt, &mut state, &options).unwrap();
        state
    };
    let step = |state: &mut _| {
        let step = DecodeInput::new(ints([[8], [9]]));
        model.decode(step, state, &options).unwrap().logits
    };
    let expected = step(&mut filled());
    let mut state = filled();
    let mut hooks = Hooks::new();
    let value = Layer::decoder(0).self_attention().value();
    hooks.edit(value, |values| values * f32::INFINITY);
    hooks.try_edit(Stack::Decoder.final_norm(), |_| {
        Err(Error::Generation("deliberate".into()))
    });
    let longer = DecodeInput::new(ints([[1, 2], [3, 4]]));
    let error = model
        .decode_with_hooks(longer, &mut state, &options, &mut hooks)
        .unwrap_err();
    assert!(matches!(error, Error::Intervention { .. }), "{error}");
    assert_close(step(&mut state), expected, 2e-5, "after a failed step");
}

/// Explicit positions of a cached call reach the rotary tables, with and without hooks.
#[test]
fn cached_calls_use_explicit_positions() {
    for variant in LlamaVariant::ALL {
        assert_explicit_positions_conform(&tiny_model(variant, 44));
    }
}

/// Attention probabilities come from the options of a plain call or from hooks, not from both.
#[test]
fn hooked_calls_reject_the_attention_option() {
    let model = tiny_model(LlamaVariant::Llama, 45);
    let options = ForwardOptions {
        attentions: true,
        ..ForwardOptions::default()
    };
    let mut state = state_for(&model, 1, 4);
    let prompt = input(ints([[3, 17]]), None, None);
    let error = model
        .prefill_with_hooks(prompt, &mut state, &options, &mut Hooks::new())
        .unwrap_err();
    assert!(matches!(error, Error::BackendCapability(_)), "{error}");
    assert_eq!(state.lengths(), [0]);
}

/// Gradients flow from a generated token through the cache to activations of earlier passes.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_through_the_cache_conform() {
    use burn::{backend::Autodiff, module::AutodiffModule};

    use crate::models::shared::hook_conformance::assert_cached_gradients_conform;
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[
            Some(12),
            Some(5),
            Some(30),
            Some(9),
            Some(21),
            Some(14),
            Some(7),
        ],
    ];
    for variant in [LlamaVariant::Mistral, LlamaVariant::Llama] {
        let model = LlamaForCausalLm::<Autodiff<B>>::from_inner(tiny_model(variant, 37));
        assert_cached_gradients_conform(&model, &HookCase::new(&rows, 5).chunked(2));
    }
}
