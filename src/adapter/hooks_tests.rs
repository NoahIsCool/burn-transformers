//! Hooks in adapted models, in one pass and in cached passes.
//!
//! An adapter changes the output of a projection before any hook sees it. The checks of
//! `models::shared::hook_conformance` must therefore hold for adapted models as they do
//! for others, also when every row of a batch has adapters of its own. They compare every
//! capture, one edit of each kind, and complete generations of cached passes with what a
//! single stateless pass gives.
//!
//! Quantized models take adapters and hooks as well. So the checks run again on a copy with
//! packed matrices, and hooks must see in it what they see beside the same numbers in F32.

use burn::tensor::Tensor;

use super::{
    AdapterTargets, BaseWeights, RowScales,
    test_support::{
        TestBackend, full_set, gap, gemma_config, gpt_oss_config, llama_config, magnitude,
        nemotron_h_config, packed_matrices, prompt, qwen3_5_config, qwen3_moe_config,
        unpacked_matrices,
    },
};
use crate::{
    CausalLmInput, ForwardOptions,
    architecture::HookedCausalLanguageModel,
    intervention::{Hooks, Layer},
    models::{
        deepseek_v2::model::tests_support::Design,
        gemma::GemmaForCausalLm,
        gpt_oss::GptOssForCausalLm,
        llama::{LlamaForCausalLm, LlamaVariant},
        nemotron_h::NemotronHForCausalLm,
        qwen3_5::Qwen3_5ForCausalLm,
        qwen3_moe::Qwen3MoeForCausalLm,
        shared::{
            hook_conformance::{
                HookCase, assert_cached_hooks_conform, assert_every_split_conforms,
                assert_generation_hooks_conform, assert_same_activations,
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
    // The second row ends first, and the first goes on in passes of two columns.
    let ended: [&[Option<i64>]; 2] = [rows[0], &[Some(6), Some(2), Some(9), Some(1), None, None]];
    for case in [HookCase::new(&rows, 4), HookCase::new(&ended, 3).stepped(2)] {
        let uncompared = assert_cached_hooks_conform(&model, &case);
        assert!(uncompared.is_empty(), "{uncompared:?}");
    }
    let prompts = [&rows[0][..4], &rows[1][..4]];
    assert_every_split_conforms(&model, &prompts);
    let vocabulary = 32;
    let _lengths =
        assert_generation_hooks_conform(&model, &HookCase::new(&prompts, 4), 3, vocabulary);
    check_packed_copy(&model, &HookCase::new(&rows, 4));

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

/// Checks a copy of an adapted model with packed matrices, alone and against the numbers that
/// its codes stand for.
fn check_packed_copy<M: HookedCausalLanguageModel<TestBackend>>(model: &M, case: &HookCase) {
    let packed = packed_matrices(model);
    let uncompared = assert_cached_hooks_conform(&packed, case);
    assert!(uncompared.is_empty(), "{uncompared:?}");
    assert_same_activations(&packed, &unpacked_matrices(&packed), case);
}

/// Runs the adapted model with an edit in single heads and returns what every head adds,
/// `[batch, head, token, channel]`, and the layer's output, `[batch, token, channel]`.
fn heads_with_edits(
    model: &LlamaForCausalLm<TestBackend>,
) -> (Tensor<TestBackend, 4>, Tensor<TestBackend, 3>) {
    let layer = Layer::decoder(0);
    let attention = layer.self_attention();
    let mut hooks = Hooks::new();
    // One head, one token, and one kind of input each, so that no edit reaches another.
    for (point, head) in [
        (attention.query_input(), 0),
        (attention.key_input(), 0),
        (attention.value_input(), 0),
        (attention.head_output(), 1),
    ] {
        hooks.edit(point.head(head).tokens(3..=3), |states| states * 1.5);
    }
    let heads = hooks.capture(attention.head_output());
    let output = hooks.capture(layer.attention_output());
    let input = CausalLmInput::new(prompt(2, 6));
    model
        .forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)
        .unwrap();
    (hooks.get(&heads).unwrap(), hooks.get(&output).unwrap())
}

/// In a batch whose rows use different adapters, a head reads and adds in every row what
/// it does when the model has only that row's adapter.
///
/// One adapter for the whole batch is a part of the matrices of the heads, so the
/// expected numbers never come from the split factors that this test is about. The
/// second adapter has rank one, whose factors are columns and rows of one number.
#[test]
fn single_heads_use_the_adapter_of_their_row() {
    let model = LlamaForCausalLm::init(llama_config(LlamaVariant::Llama), &Default::default());
    let mut model = deterministic_parameters(model.unwrap(), 11);
    let layout = model.adapter_layout().unwrap();
    for (name, rank, salt) in [("a", 2, 0.0), ("b", 1, 50.0)] {
        model
            .attach(&full_set(name, &layout, rank, 0.25, salt))
            .unwrap();
    }
    model
        .set_row_scales(&RowScales::one_each(&[Some("a"), Some("b")]))
        .unwrap();
    let (mixed, output) = heads_with_edits(&model);
    let sum = mixed.clone().sum_dim(1).squeeze_dim::<3>(1);
    let bias = output.clone() - sum;
    let first = bias.clone().narrow(1, 0, 1).expand(bias.dims());
    assert!(gap(bias, first) <= 1e-5, "the heads sum to the output");
    model.clear_row_scales().unwrap();
    let mut alone = Vec::new();
    for (row, name) in ["a", "b"].into_iter().enumerate() {
        for other in ["a", "b"] {
            model.set_scale(other, f64::from(other == name)).unwrap();
        }
        let (heads, _) = heads_with_edits(&model);
        let expected = heads.clone().narrow(0, row, 1);
        assert!(
            gap(mixed.clone().narrow(0, row, 1), expected) <= 1e-5,
            "{name}"
        );
        alone.push(heads);
    }
    assert!(
        gap(alone.remove(0), alone.remove(0)) > 1e-2,
        "the adapters differ"
    );
}

/// Experts read tokens of several texts at once, and each token uses the adapters of its text.
#[test]
fn hooks_conform_in_an_adapted_qwen3_moe() {
    let model = Qwen3MoeForCausalLm::init(qwen3_moe_config(), &Default::default());
    check(deterministic_parameters(model.unwrap(), 11));
}

/// The same with learned sinks, a ring, and the clamped experts of gpt-oss.
#[test]
fn hooks_conform_in_an_adapted_gpt_oss() {
    let model = GptOssForCausalLm::init(gpt_oss_config(), &Default::default());
    check(deterministic_parameters(model.unwrap(), 11));
}

/// Hooks in the Llama family see and change adapted activations in every pass.
#[test]
fn hooks_conform_in_an_adapted_llama() {
    let model = LlamaForCausalLm::init(llama_config(LlamaVariant::Llama), &Default::default());
    check(deterministic_parameters(model.unwrap(), 11));
}

/// Latent attention has adapters in both of its kernels and in what its cache expands.
///
/// The first edit of a key or a value makes the state expand the latents of all earlier
/// tokens, with the adapter of each row.
#[test]
fn hooks_conform_in_an_adapted_deepseek() {
    for design in Design::ALL {
        check(design.model(11));
    }
}

/// Hooks in Gemma, whose layers keep rings and complete caches, do so as well.
#[test]
fn hooks_conform_in_an_adapted_gemma() {
    let model = GemmaForCausalLm::init(gemma_config(), &Default::default());
    check(deterministic_parameters(model.unwrap(), 11));
}

/// Hooks in Qwen3.5 see and change what adapters do inside a gated delta rule.
#[test]
fn hooks_conform_in_an_adapted_qwen3_5() {
    let model = Qwen3_5ForCausalLm::init(qwen3_5_config(), &Default::default());
    check(deterministic_parameters(model.unwrap(), 11));
}

/// Hooks in Nemotron-H do so inside Mamba-2 and in experts, which see the tokens of all rows
/// in one list.
#[test]
fn hooks_conform_in_an_adapted_nemotron_h() {
    let model = NemotronHForCausalLm::init(nemotron_h_config(), &Default::default());
    check(deterministic_parameters(model.unwrap(), 11));
}
