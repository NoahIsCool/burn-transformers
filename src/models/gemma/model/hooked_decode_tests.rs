//! Hooks in cached Gemma passes, through the shared dense-decoder step.
//!
//! The checks are `models::shared::hook_conformance`. Gemma adds output norms
//! after both branches, soft-capped scores, a scaled embedding, and alternating
//! ring and full storage to what the Llama family covers.

use super::super::test_support::{VOCABULARY, tiny_model};
use crate::models::{
    gemma::GemmaVariant,
    shared::hook_conformance::{
        HookCase, assert_cached_attentions_conform, assert_cached_hooks_conform,
        assert_generation_hooks_conform,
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
        assert!(
            assert_cached_hooks_conform(&model, &dense).is_empty(),
            "{variant:?}"
        );
        assert_cached_attentions_conform(&model, &dense);
        let padded = HookCase::new(&rows, 5).chunked(2);
        assert!(
            assert_cached_hooks_conform(&model, &padded).is_empty(),
            "{variant:?}"
        );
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
        assert_generation_hooks_conform(&model, &HookCase::new(&rows, 5).chunked(2), 5, VOCABULARY);
    }
}
