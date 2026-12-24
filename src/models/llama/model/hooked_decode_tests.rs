//! Hooks in cached Llama-family passes: every point, padding layout, and cache storage.
//!
//! The checks themselves are `models::shared::hook_conformance`; this file
//! chooses the texts. Between them the variants cover global and sliding
//! layers, ring storage that wraps (window 3 under longer texts), Q/K norms,
//! output norms, and a layer without rotation.

use super::super::test_support::{B, VOCABULARY, input, ints, mask, tiny_model};
use super::*;
use crate::{
    architecture::HookedModel,
    cache::CacheConfig,
    intervention::Layer,
    models::{
        llama::LlamaVariant,
        shared::hook_conformance::{
            HookCase, assert_cached_attentions_conform, assert_cached_hooks_conform,
            assert_generation_hooks_conform,
        },
    },
};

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
        let case = HookCase::new(&rows, 5).chunked(2);
        assert!(
            assert_cached_hooks_conform(&model, &case).is_empty(),
            "{variant:?}"
        );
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
    for variant in LlamaVariant::ALL {
        let model = tiny_model(variant, 34);
        assert_generation_hooks_conform(&model, &HookCase::new(&rows, 5).chunked(2), 5, VOCABULARY);
    }
}

/// A call in which no row has a token has nothing to hook, except inside a sequence.
#[test]
fn inactive_calls_reject_actions_of_their_own() {
    let model = tiny_model(LlamaVariant::Llama, 35);
    let options = ForwardOptions::default();
    let mut state = model
        .new_decode_state_for(CacheConfig::new(1, 4).unwrap(), &Default::default())
        .unwrap();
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
    let device = Default::default();
    let mut state = model
        .new_decode_state_for(CacheConfig::new(1, 8).unwrap(), &device)
        .unwrap();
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
