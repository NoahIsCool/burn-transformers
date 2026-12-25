//! Hooks in adapted models, in one pass and in cached passes.
//!
//! An adapter changes the output of a projection before any hook sees it. The checks of
//! `models::shared::hook_conformance` must therefore hold for adapted models as they do
//! for others, also when every row of a batch has adapters of its own. They compare every
//! capture, one edit of each kind, and complete generations of cached passes with what a
//! single stateless pass gives.

use super::{
    AdapterTargets, BaseWeights, RowScales,
    test_support::{TestBackend, full_set, gap, gemma_config, llama_config, magnitude, prompt},
};
use crate::{
    CausalLmInput, ForwardOptions,
    architecture::HookedCausalLanguageModel,
    intervention::{Hooks, Layer},
    models::{
        gemma::GemmaForCausalLm,
        llama::{LlamaForCausalLm, LlamaVariant},
        shared::{
            hook_conformance::{
                HookCase, assert_cached_hooks_conform, assert_generation_hooks_conform,
            },
            test_support::deterministic_parameters,
        },
    },
};

/// Checks a model without adapters after it got one per batch row, and then both merged.
fn check<M>(base: M)
where
    M: AdapterTargets<TestBackend> + Clone + HookedCausalLanguageModel<TestBackend>,
{
    let mut model = base.clone();
    let layout = model.adapter_layout().unwrap();
    for (name, salt) in [("a", 0.0), ("b", 50.0)] {
        let set = full_set(name, &layout, 2, 0.25, salt);
        model.attach(&set).unwrap();
    }

    let rows = RowScales::one_each(&[Some("a"), Some("b")]);
    model.set_row_scales(&rows).unwrap();
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(3), Some(8), Some(5), Some(7), Some(4)],
        &[Some(6), Some(2), Some(9), Some(1), Some(4), Some(8)],
    ];
    let uncompared = assert_cached_hooks_conform(&model, &HookCase::new(&rows, 4));
    assert!(uncompared.is_empty(), "{uncompared:?}");
    let prompts = [&rows[0][..4], &rows[1][..4]];
    let vocabulary = 32;
    let _lengths =
        assert_generation_hooks_conform(&model, &HookCase::new(&prompts, 4), 3, vocabulary);

    let captured = |model: &M| {
        let mut hooks = Hooks::new();
        let hidden = hooks.capture(Layer::decoder(1).residual_post());
        let input = CausalLmInput::new(prompt(2, 6));
        model
            .forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)
            .unwrap();
        hooks.get(&hidden).unwrap()
    };
    model.clear_row_scales().unwrap();
    let adapted = captured(&model);
    for name in ["a", "b"] {
        model.merge(name, BaseWeights::Discard).unwrap();
    }
    let allowed = 4e-5 * (1.0 + magnitude(adapted.clone()));
    assert!(gap(captured(&model), adapted.clone()) <= allowed);
    assert!(gap(captured(&base), adapted) > 100.0 * allowed);
}

/// Hooks in the Llama family see and change adapted activations in every pass.
#[test]
fn hooks_conform_in_an_adapted_llama() {
    let model = LlamaForCausalLm::init(llama_config(LlamaVariant::Llama), &Default::default());
    check(deterministic_parameters(model.unwrap(), 11));
}

/// Hooks in Gemma, whose layers keep rings and complete caches, do so as well.
#[test]
fn hooks_conform_in_an_adapted_gemma() {
    let model = GemmaForCausalLm::init(gemma_config(), &Default::default());
    check(deterministic_parameters(model.unwrap(), 11));
}
