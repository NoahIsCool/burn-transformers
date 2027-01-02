//! Hooks in cached Gemma passes, through the shared dense-decoder step.
//!
//! The checks are `models::shared::hook_conformance`. Gemma adds output norms
//! after both branches, soft-capped scores, a scaled embedding, and alternating
//! ring and full storage to what the Llama family covers.

use proptest::{prelude::*, sample::Index};

use super::super::test_support::{VOCABULARY, tiny_model};
use crate::{
    intervention::random_actions::random_actions,
    models::{
        gemma::GemmaVariant,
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

/// Dense and padded texts, one pass and several, give the stateless results.
#[test]
fn cached_hooks_conform_in_every_variant() {
    let dense = HookCase::new(
        &[
            &[3, 17, 8, 25, 11, 4, 29].map(Some),
            &[12, 5, 30, 9, 21, 14, 7].map(Some),
        ],
        4,
    );
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[
            Some(12),
            Some(5),
            Some(30),
            Some(9),
            Some(21),
            Some(14),
            None,
        ],
    ];
    for variant in GemmaVariant::ALL {
        let model = tiny_model(variant, 41);
        for case in [
            dense.clone(),
            HookCase::new(&rows, 5).chunked(2),
            // A second turn: several columns at once, over rows of unequal length.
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

/// Calls in which no row has a token return zeros of the usual shapes and dtypes.
#[test]
fn outputs_of_calls_without_a_token_conform() {
    for variant in GemmaVariant::ALL {
        assert_calls_without_a_token_conform(&tiny_model(variant, 59));
    }
}

/// Attention captures of nothing but padding are zeros of the usual shape.
#[test]
fn attention_to_padding_conforms() {
    for variant in GemmaVariant::ALL {
        assert_padding_links_conform(&tiny_model(variant, 47));
    }
}

/// Captures of padding have their usual shape, whatever else the same passes compute.
#[test]
fn captures_of_padding_conform_beside_every_point() {
    for variant in GemmaVariant::ALL {
        assert_padding_captures_conform(&tiny_model(variant, 47));
    }
}

/// F16 and BF16 models keep their dtype and give the stateless results up to rounding.
#[test]
fn half_precision_hooks_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[Some(12), Some(5), Some(30), Some(9), Some(21), None],
    ];
    for variant in GemmaVariant::ALL {
        let model = tiny_model(variant, 43);
        let case = HookCase::new(&rows, 4).chunked(3);
        assert_half_precision_hooks_conform(&model, &case);
    }
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(48))]

    /// Any actions on any text, however it is padded and split, act as in one stateless pass.
    #[test]
    fn random_actions_conform(
        variant in prop::sample::select(GemmaVariant::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        actions in random_actions(),
    ) {
        assert_random_actions_conform(&tiny_model(variant, 44), &case, &actions);
    }

    /// Edits may combine rows, heads, and channels.
    #[test]
    fn mixing_edits_conform(
        variant in prop::sample::select(GemmaVariant::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        point in any::<Index>(),
        axis in any::<Index>(),
    ) {
        assert_mixing_edits_conform(&tiny_model(variant, 50), &case, point, axis);
    }

    /// Nothing that a failed pass wrote reaches a later one.
    #[test]
    fn abandoned_passes_leave_the_cache(
        variant in prop::sample::select(GemmaVariant::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        failing in any::<Index>(),
    ) {
        assert_abandoned_passes_leave_the_cache(&tiny_model(variant, 51), &case, failing);
    }
}

/// Refused calls leave no captures of an earlier one, and fail as they do without hooks.
#[test]
fn refused_calls_conform() {
    for variant in GemmaVariant::ALL {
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
    for variant in GemmaVariant::ALL {
        let case = HookCase::new(&rows, 3);
        assert_unrequested_matrices_stay_fused(&tiny_model(variant, 53), &case);
    }
}

/// A hooked generation equals the stateless pass over the text it produced.
#[test]
fn hooked_generation_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, None, Some(8), Some(25)],
        &[None, None, Some(5), Some(30), Some(9)],
    ];
    for variant in GemmaVariant::ALL {
        let model = tiny_model(variant, 42);
        let prompt = HookCase::new(&rows, 5).chunked(2);
        let _lengths = assert_generation_hooks_conform(&model, &prompt, 5, VOCABULARY);
    }
}

/// Explicit positions of a cached call reach both rotary tables, with and without hooks.
#[test]
fn cached_calls_use_explicit_positions() {
    for variant in GemmaVariant::ALL {
        assert_explicit_positions_conform(&tiny_model(variant, 45));
    }
}

/// Gradients flow from a generated token through the cache to activations of earlier passes.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_through_the_cache_conform() {
    use burn::{backend::Autodiff, module::AutodiffModule};

    use super::super::test_support::B;
    use crate::models::{
        gemma::GemmaForCausalLm, shared::hook_conformance::assert_cached_gradients_conform,
    };
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[12, 5, 30, 9, 21, 14, 7].map(Some),
    ];
    for variant in GemmaVariant::ALL {
        let model = GemmaForCausalLm::<Autodiff<B>>::from_inner(tiny_model(variant, 46));
        assert_cached_gradients_conform(&model, &HookCase::new(&rows, 5).chunked(2));
    }
}
