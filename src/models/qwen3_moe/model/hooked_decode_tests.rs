//! Hooks and added layers in cached Qwen3-MoE passes, for every kind of block.
//!
//! Most checks are `models::shared::hook_conformance`; this file chooses the texts. The
//! tiny models cover dense and routed networks in one stack, renormalized and raw mixture
//! weights, and sliding windows shorter than the texts. The other tests are about what
//! only a routed decoder returns, and about calls that a caller's own loop can make.

use proptest::{prelude::*, sample::Index};

use super::super::test_support::{Schedule, VOCABULARY, tiny_model};
use super::*;
use crate::{
    architecture::HookedModel,
    extension::{AttentionLayer, ExtendedModel},
    intervention::{Layer, SequencePlan, Stack, random_actions::random_actions},
    models::{
        llama::model::test_support::{B, assert_close, host, input, ints, mask, max_gap},
        qwen3_moe::qwen3_moe_load_balancing_loss,
        shared::{
            extension_conformance::{
                Detour, assert_components_conform, assert_copied_attentions_conform,
                assert_layers_with_memory_conform,
            },
            hook_conformance::{
                HookCase, assert_abandoned_passes_leave_the_cache,
                assert_cached_attentions_conform, assert_cached_hooks_conform,
                assert_calls_without_a_token_conform, assert_every_split_conforms,
                assert_explicit_positions_conform, assert_generation_hooks_conform,
                assert_half_precision_hooks_conform, assert_mixing_edits_conform,
                assert_padding_captures_conform, assert_padding_links_conform,
                assert_policies_conform, assert_random_actions_conform,
                assert_rearranged_caches_conform, assert_refused_calls_conform,
                assert_stages_conform, assert_unrequested_matrices_stay_fused, random_cases,
                sessions::{SessionStates, assert_session_conforms, random_sessions},
            },
        },
    },
};

/// The tested model.
type Model = Qwen3MoeForCausalLm<B>;

/// Allocates a state for `batch` rows of up to `capacity` tokens.
fn state_for<M: HookedCausalLanguageModel<B>>(
    model: &M,
    batch: usize,
    capacity: usize,
) -> M::State {
    let config = CacheConfig::new(batch, capacity).unwrap();
    model
        .new_decode_state_for(config, &Default::default())
        .unwrap()
}

/// How random sessions drive the decode states, which hold no proposals.
const STATES: SessionStates<Model> = SessionStates {
    allocate: |model, config, _| model.new_decode_state_for(config, &Default::default()),
    tensors: |state| &mut state.tensors,
    proposes: false,
    proposals_extend: false,
};

// The shared contract.

/// A dense batch: slots are columns and keys are chronological.
#[test]
fn dense_batches_conform_in_every_schedule() {
    let case = HookCase::new(
        &[
            &[3, 17, 8, 25, 11, 4, 29].map(Some),
            &[12, 5, 30, 9, 21, 14, 7].map(Some),
        ],
        4,
    );
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 31);
        assert!(
            assert_cached_hooks_conform(&model, &case).is_empty(),
            "{schedule:?}"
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
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 32);
        for case in [
            HookCase::new(&rows, 5).chunked(2),
            // A second turn: several columns at once after the prompt, over rows of unequal length.
            HookCase::new(&rows, 3).stepped(2),
        ] {
            assert!(
                assert_cached_hooks_conform(&model, &case).is_empty(),
                "{schedule:?}"
            );
            assert_cached_attentions_conform(&model, &case);
        }
    }
}

/// Interior padding is compacted away, and a sliding window counts tokens, not columns.
#[test]
fn interior_padding_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[Some(3), None, Some(8), Some(25), Some(11), Some(4)],
        &[Some(12), Some(5), None, Some(9), Some(21), Some(14)],
    ];
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 33);
        let case = HookCase::new(&rows, 4);
        assert!(
            assert_cached_hooks_conform(&model, &case).is_empty(),
            "{schedule:?}"
        );
        assert_cached_attentions_conform(&model, &case);
    }
}

/// Calls in which no row holds a token return zero probabilities of the usual shape.
#[test]
fn attentions_of_calls_without_a_token_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, Some(8), Some(25), None, Some(4), None],
        &[None, None, None, Some(9), None, None, None],
    ];
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 38);
        assert_cached_attentions_conform(&model, &HookCase::new(&rows, 4).chunked(2));
    }
}

/// The other outputs of such calls have the usual shapes and dtypes too.
#[test]
fn outputs_of_calls_without_a_token_conform() {
    for schedule in Schedule::ALL {
        assert_calls_without_a_token_conform(&tiny_model(schedule, 59));
    }
}

/// Attention captures of nothing but padding are zeros of the usual shape.
#[test]
fn attention_to_padding_conforms() {
    for schedule in Schedule::ALL {
        assert_padding_links_conform(&tiny_model(schedule, 39));
    }
}

/// Captures of padding have their usual shape, whatever else the same passes compute.
#[test]
fn captures_of_padding_conform_beside_every_point() {
    for schedule in Schedule::ALL {
        assert_padding_captures_conform(&tiny_model(schedule, 39));
    }
}

/// F16 and BF16 models keep their dtype and give the stateless results up to rounding.
///
/// On x86-64, rounding moves numbers of the first sparse model by ten units, and makes passes of
/// the second one choose another expert.
#[test]
fn half_precision_hooks_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[Some(12), Some(5), Some(30), Some(9), Some(21), None],
    ];
    let case = HookCase::new(&rows, 4).chunked(3);
    for schedule in Schedule::ALL {
        for seed in [39, 13] {
            assert_half_precision_hooks_conform(&tiny_model(schedule, seed), &case);
        }
    }
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(96))]

    /// Any actions on any text, however it is padded and split, act as in one stateless pass.
    #[test]
    fn random_actions_conform(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        actions in random_actions(),
    ) {
        assert_random_actions_conform(&tiny_model(schedule, 40), &case, &actions);
    }

    /// Edits may combine rows, heads, experts, and channels.
    #[test]
    fn mixing_edits_conform(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        point in any::<Index>(),
        axis in any::<Index>(),
    ) {
        assert_mixing_edits_conform(&tiny_model(schedule, 50), &case, point, axis);
    }

    /// Nothing that a failed pass wrote reaches a later one.
    #[test]
    fn abandoned_passes_leave_the_cache(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        failing in any::<Index>(),
    ) {
        assert_abandoned_passes_leave_the_cache(&tiny_model(schedule, 51), &case, failing);
    }

    /// Every row goes on from its own tokens and their edits, however the rows moved and
    /// ended before.
    #[test]
    fn sessions_conform(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        session in random_sessions(VOCABULARY),
    ) {
        assert_session_conforms(&tiny_model(schedule, 65), &session, &STATES);
    }
}

/// Rows with padding in front of, between, and behind their tokens.
fn rows_with_holes() -> HookCase {
    let rows: [&[Option<i64>]; 3] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[Some(12), None, Some(30), Some(9), None, Some(21)],
        &[Some(7), Some(2), Some(19), None, None, None],
    ];
    HookCase::new(&rows, 6)
}

/// Passes in stages show and edit what a complete pass does.
#[test]
fn stages_conform() {
    for schedule in Schedule::ALL {
        assert_stages_conform(&tiny_model(schedule, 59), &rows_with_holes());
    }
}

/// An attention policy takes the place of a block's rule, its window included.
#[test]
fn policies_conform() {
    for schedule in Schedule::ALL {
        assert_policies_conform(&tiny_model(schedule, 59), &rows_with_holes());
    }
}

/// An edit inside attention reaches all later passes, for every way to split a padded text.
#[test]
fn every_split_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), None, Some(25), Some(11)],
        &[12, 5, 30, 9, 21].map(Some),
    ];
    for schedule in Schedule::ALL {
        assert_every_split_conforms(&tiny_model(schedule, 58), &rows);
    }
}

/// Hooks see the text that is left after rows moved or lost tokens, and nothing of the rest.
#[test]
fn rearranged_caches_conform() {
    // The full storage of every schedule can drop any number of tokens.
    for schedule in Schedule::ALL {
        assert_rearranged_caches_conform(&tiny_model(schedule, 57), [4, 1, 0]);
    }
}

/// Refused calls leave no captures of an earlier one, and fail as they do without hooks.
#[test]
fn refused_calls_conform() {
    for schedule in Schedule::ALL {
        assert_refused_calls_conform(&tiny_model(schedule, 52));
    }
}

/// Attention materializes its matrix only in the passes in which an action needs it.
#[test]
fn unrequested_matrices_stay_fused() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[12, 5, 30, 9, 21, 7].map(Some),
    ];
    for schedule in Schedule::ALL {
        let case = HookCase::new(&rows, 3);
        assert_unrequested_matrices_stay_fused(&tiny_model(schedule, 53), &case);
    }
}

/// A skipped all-padding chunk keeps the address of every later token.
#[test]
fn hooked_generation_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, None, Some(8), Some(25)],
        &[None, None, Some(5), Some(30), Some(9)],
    ];
    let mut uneven = false;
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 34);
        let prompt = HookCase::new(&rows, 5).chunked(2);
        let lengths = assert_generation_hooks_conform(&model, &prompt, 5, VOCABULARY);
        uneven |= lengths[0] != lengths[1];
    }
    assert!(uneven, "no model ends its rows at different steps");
}

/// Explicit positions of a cached call reach the rotary tables, with and without hooks.
#[test]
fn cached_calls_use_explicit_positions() {
    for schedule in Schedule::ALL {
        assert_explicit_positions_conform(&tiny_model(schedule, 44));
    }
}

/// Gradients flow from a generated token through the cache to activations of earlier passes.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_through_the_cache_conform() {
    use burn::{backend::Autodiff, module::AutodiffModule};

    use crate::models::shared::hook_conformance::assert_cached_gradients_conform;
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[12, 5, 30, 9, 21, 14, 7].map(Some),
    ];
    for schedule in Schedule::ALL {
        let model = Qwen3MoeForCausalLm::<Autodiff<B>>::from_inner(tiny_model(schedule, 37));
        assert_cached_gradients_conform(&model, &HookCase::new(&rows, 5).chunked(2));
    }
}

// Added layers.

/// Layers can wrap and replace every block, attention, dense network, and set of experts.
#[test]
fn every_component_conforms() {
    let rows = [
        [None, Some(12), Some(5), Some(30), Some(9), Some(21)].to_vec(),
        [Some(17), Some(8), Some(25), Some(11), Some(4), None].to_vec(),
    ];
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 60);
        let expected = (0..3).map(Layer::decoder);
        let expected = expected.flat_map(|layer| [layer.block(), layer.attention(), layer.mlp()]);
        let components = HookedModel::components(&model).unwrap();
        assert_eq!(components, expected.collect::<Vec<_>>());
        assert_components_conform(&model, &rows, 4);
    }
}

/// Copies of the attentions, their norms included, compute what the originals do.
#[test]
fn copied_attentions_conform() {
    let rows = [
        [None, Some(12), Some(5), Some(30), Some(9), Some(21)].to_vec(),
        [Some(17), Some(8), None, Some(11), Some(4), None].to_vec(),
    ];
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 66);
        let window = model.config().layer_sliding_window(0);
        let copies = model.model.layers.iter().map(|block| {
            let copy = AttentionLayer::new(block.self_attn.clone());
            let mut copy = copy.with_rope(model.model.rope).unwrap();
            copy.window = window.and_then(NonZeroUsize::new);
            copy
        });
        assert_copied_attentions_conform(&model, copies, &rows, 4);
    }
}

/// Layers may keep a cache of their own, whose rows follow those of the model's.
#[test]
fn layers_with_memory_conform() {
    let rows = [
        [None, Some(12), Some(5), Some(30), Some(9), Some(21)].to_vec(),
        [Some(17), None, Some(25), Some(11), Some(4), None].to_vec(),
    ];
    for schedule in Schedule::ALL {
        assert_layers_with_memory_conform(&tiny_model(schedule, 61), &rows, 4, [4, 1, 0]);
    }
}

/// Requests the scores of the routers and the loss over them.
fn with_routers() -> ForwardOptions {
    ForwardOptions {
        router_logits: true,
        auxiliary_losses: true,
        ..ForwardOptions::default()
    }
}

/// Two rows of four columns, the first with padding in front of its three tokens.
fn padded_text() -> CausalLmInput<B> {
    let valid = mask([[false, true, true, true], [true; 4]]);
    input(ints([[0, 3, 17, 8], [12, 5, 30, 9]]), Some(valid), None)
}

/// Router scores, their edits, and the loss over them are those of the complete pass.
#[test]
fn routers_of_cached_passes_conform() {
    // Row 0 has no token in column 0, where a cached pass returns zeros.
    let padding = 4;
    let scores = |output: &CausalLmOutput<B>| {
        let routers = output.routers.iter();
        let routers = routers.map(|router| host(router.logits.clone().unwrap()));
        routers.collect::<Vec<_>>()
    };
    let options = with_routers();
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 54);
        let edited = Layer::decoder(1).router_logits();
        let register = |hooks: &mut Hooks<'_, B>| {
            hooks.edit(edited.token(2), |scores| scores * -1.0);
            hooks.capture(&edited)
        };
        let plain = scores(&model.forward(padded_text(), &options).unwrap());
        let mut hooks = Hooks::new();
        let _shown = register(&mut hooks);
        let complete = model.forward_with_hooks(padded_text(), &options, &mut hooks);
        let complete = complete.unwrap();
        let mut hooks = Hooks::new();
        let shown = register(&mut hooks);
        let mut state = state_for(&model, 2, 4);
        let cached = model.prefill_with_hooks(padded_text(), &mut state, &options, &mut hooks);
        let cached = cached.unwrap();

        let (actual, expected) = (scores(&cached), scores(&complete));
        let experts = schedule.sparse_blocks().map(usize::from);
        assert_eq!(actual.len(), experts.iter().sum::<usize>(), "{schedule:?}");
        for (router, actual) in actual.iter().enumerate() {
            assert_eq!(actual[..padding], [0.0; 4]);
            let gap = |other: &[f32]| max_gap(&actual[padding..], &other[padding..]);
            assert!(gap(&expected[router]) < 2e-5, "{schedule:?}: {router}");
            // Everything behind the edited router changes; block 0 is in front of it.
            let changes = router >= experts[0];
            assert_eq!(
                gap(&plain[router]) > 1e-3,
                changes,
                "{schedule:?}: {router}"
            );
        }
        let shown = host(hooks.get(&shown).unwrap());
        assert_eq!(shown, actual[experts[0]], "a capture and the diagnostics");
        let [actual, expected] =
            [cached, complete].map(|output| output.load_balancing_loss.unwrap());
        assert_close(actual, expected, 2e-5, "loss");
    }
}

/// A block whose experts a layer replaced reports no scores, and the loss leaves it out.
#[test]
fn a_replaced_router_reports_no_scores() {
    let model = tiny_model(Schedule::Sparse, 55);
    let options = with_routers();
    let (replaced, kept) = (Layer::decoder(1), [0, 2]);
    for component in [replaced.mlp(), replaced.block()] {
        let mut extended = ExtendedModel::new(model.clone());
        extended.replace(component, Detour::INSTEAD).unwrap();
        let complete = extended.forward(padded_text(), &options).unwrap();
        let mut state = state_for(&extended, 2, 8);
        let cached = extended
            .prefill(padded_text(), &mut state, &options)
            .unwrap();
        // Nobody has a token in the last call, which computes no block.
        let nothing = DecodeInput::new(ints([[0], [0]])).with_mask(mask([[false], [false]]));
        let without_loss = ForwardOptions {
            auxiliary_losses: false,
            ..with_routers()
        };
        let inactive = extended.decode(nothing, &mut state, &without_loss).unwrap();
        assert_eq!(inactive.routers.len(), 3);
        for output in [complete, cached] {
            let routers = output.routers.into_iter().map(|router| router.logits);
            let routers = routers.collect::<Vec<_>>();
            assert_eq!(routers.len(), 3);
            assert!(routers[replaced.index()].is_none(), "{component}");
            let ran = kept.map(|index| routers[index].clone().expect("this router ran"));
            let mask = padded_text().token_mask;
            let expected = qwen3_moe_load_balancing_loss(&ran, 2, mask.as_ref()).unwrap();
            assert_close(output.load_balancing_loss.unwrap(), expected, 0.0, "loss");
        }
    }
}

/// Without any router there is no loss, and the failed call leaves the state as it was.
#[test]
fn a_loss_without_routers_is_an_error() {
    let mut model = ExtendedModel::new(tiny_model(Schedule::Mixed, 56));
    let experts = Layer::decoder(1).mlp();
    model.replace(experts, Detour::INSTEAD).unwrap();
    let mut state = state_for(&model, 2, 4);
    for result in [
        model.forward(padded_text(), &with_routers()),
        model.prefill(padded_text(), &mut state, &with_routers()),
    ] {
        let Err(Error::Configuration { reason, .. }) = result else {
            panic!("expected a configuration error, found {result:?}");
        };
        assert!(
            reason.contains("at least one sparse-layer router"),
            "{reason}"
        );
    }
    assert_eq!(state.lengths(), [0, 0]);
}

// Calls of a caller's own loop.

/// A call in which no row has a token has nothing to hook, except inside a sequence.
#[test]
fn inactive_calls_reject_actions_of_their_own() {
    let model = tiny_model(Schedule::Mixed, 35);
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
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 61);
        let mut reference = Hooks::new();
        let complete = reference.capture(pattern.query_token(3));
        model
            .forward_with_hooks(padded_text(), &options, &mut reference)
            .unwrap();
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
        assert_eq!(links.dims(), [2, 4, 1, 4], "{schedule:?}");
        for (index, link) in host(links).into_iter().enumerate() {
            // The first row starts at column 1: its position p is column p + 1, and p = 3 is empty.
            let expected = match (index / 16, index % 4) {
                (0, 3) => 0.0,
                (0, _) => expected[index + 1],
                _ => expected[index],
            };
            assert!((link - expected).abs() < 2e-5, "{schedule:?}, link {index}");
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
    let model = tiny_model(Schedule::Sparse, 41);
    let options = ForwardOptions::default();
    let chosen = Layer::decoder(1).router_weights();
    let mut state = state_for(&model, 1, 4);
    let mut hooks = Hooks::new();
    let actual = hooks.capture(&chosen);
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
    assert_eq!(actual.dims(), [1, 4, 2]);

    let mut hooks = Hooks::new();
    let expected = hooks.capture(&chosen);
    let valid = mask([[true, true, false, true]]);
    let text = input(ints([[3, 17, 0, 8]]), Some(valid), None);
    model
        .forward_with_hooks(text, &options, &mut hooks)
        .unwrap();
    let expected = hooks.get(&expected).unwrap();
    assert_close(actual, expected, 2e-5, "with a call without a token");
}

/// Whatever changes the cache behind a sequence's back is refused instead of misread.
#[test]
fn sequences_refuse_a_cache_they_cannot_account_for() {
    /// The cache of the tested model.
    type State = Qwen3MoeDecodeState<B>;
    /// Something that happens to the cache between two hooked passes.
    type Change<'a> = &'a dyn Fn(&Model, &mut State) -> Result<()>;
    let model = tiny_model(Schedule::Mixed, 42);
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
}

/// Keys and values that a failed step wrote ahead of the committed ones never reach a later step.
#[test]
fn failed_steps_leave_no_trace_in_later_ones() {
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 43);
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
        // Routers refuse scores that are not finite, and this pass has to reach its end.
        for block in (0..3).map(Layer::decoder) {
            let value = block.self_attention().value();
            hooks.edit(value, |values| values * f32::INFINITY);
            hooks.edit(block.attention_output(), |output| output.zeros_like());
        }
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
}

/// Attention probabilities come from the options of a plain call or from hooks, not from both.
#[test]
fn hooked_calls_reject_the_attention_option() {
    let model = tiny_model(Schedule::Sparse, 45);
    let options = ForwardOptions {
        attentions: true,
        ..ForwardOptions::default()
    };
    let mut state = state_for(&model, 2, 4);
    let mut hooks = Hooks::new();
    for result in [
        model.prefill_with_hooks(padded_text(), &mut state, &options, &mut hooks),
        model.forward_with_hooks(padded_text(), &options, &mut Hooks::new()),
    ] {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::BackendCapability(_)), "{error}");
    }
    assert_eq!(state.lengths(), [0, 0]);
}
