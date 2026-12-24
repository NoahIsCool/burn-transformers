//! Hooks in cached Gemma passes, through the shared dense-decoder step.
//!
//! The checks are `models::shared::hook_conformance`. Gemma adds output norms
//! after both branches, soft-capped scores, a scaled embedding, and alternating
//! ring and full storage to what the Llama family covers.

use proptest::prelude::*;

use super::super::test_support::{VOCABULARY, tiny_model};
use crate::{
    intervention::random_actions::random_actions,
    models::{
        gemma::GemmaVariant,
        shared::hook_conformance::{
            HookCase, assert_cached_attentions_conform, assert_cached_hooks_conform,
            assert_generation_hooks_conform, assert_half_precision_hooks_conform,
            assert_padding_links_conform, assert_random_actions_conform, random_cases,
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

/// Attention captures of nothing but padding are zeros of the usual shape.
#[test]
fn attention_to_padding_conforms() {
    for variant in GemmaVariant::ALL {
        assert_padding_links_conform(&tiny_model(variant, 47));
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
        let case = HookCase::new(&rows, 4).chunked(3).with_tolerance(0.25);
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
