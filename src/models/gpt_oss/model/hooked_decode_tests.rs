//! Hooks and added layers in cached gpt-oss passes, over full storage and over rings.
//!
//! Most checks are `models::shared::hook_conformance`; this file chooses the texts. They
//! are longer than the window of three tokens, so the blocks that slide keep a ring and
//! forget keys. The other tests are about what only this family has: learned sinks beside
//! the keys, two kinds of storage in one decode state, and tails that may be unclean.

use burn::tensor::{Int, Tensor, TensorData};
use proptest::{prelude::*, sample::Index};

use super::super::test_support::{
    B, Schedule, VOCABULARY, WINDOW, assert_close, host, input, ints, mask, max_gap, model_from,
};
use super::*;
use crate::{
    DecodeState,
    architecture::HookedModel,
    extension::{AttentionLayer, ExtendedModel},
    intervention::{Layer, SequencePlan, Stack, random_actions::random_actions},
    models::{
        gpt_oss::gpt_oss_load_balancing_loss,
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
type Model = GptOssForCausalLm<B>;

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

/// Uploads one row of tokens.
fn row(tokens: &[i64]) -> Tensor<B, 2, Int> {
    let shape = [1, tokens.len()];
    Tensor::from_data(TensorData::new(tokens.to_vec(), shape), &Default::default())
}

/// How random sessions drive the decode states, which hold no proposals.
const STATES: SessionStates<Model> = SessionStates {
    allocate: |model, config, _| model.new_decode_state_for(config, &Default::default()),
    tensors: |state| &mut state.tensors,
    proposes: false,
    proposals_extend: false,
};

// The shared contract.

/// The schedules decide how many blocks share the ring of a state longer than the window.
#[test]
fn schedules_cover_every_kind_of_storage() {
    let rings = Schedule::ALL.map(|schedule| {
        let model = schedule.model(30);
        assert_eq!(state_for(&model, 1, WINDOW).ring_layers(), 0);
        state_for(&model, 1, WINDOW + 1).ring_layers()
    });
    assert_eq!(rings, [2, 0, 3]);
}

/// A dense batch: slots are columns, and the keys of full storage are chronological.
#[test]
fn dense_batches_conform_in_every_schedule() {
    let rows: [&[Option<i64>]; 2] = [
        &[3, 17, 8, 25, 11, 4, 29, 6].map(Some),
        &[12, 5, 30, 9, 21, 14, 7, 2].map(Some),
    ];
    for schedule in Schedule::ALL {
        let model = schedule.model(31);
        for case in [
            HookCase::new(&rows, 4),
            // A prompt that fits the window, and later passes longer than one token.
            HookCase::new(&rows, 2).stepped(4),
        ] {
            assert!(
                assert_cached_hooks_conform(&model, &case).is_empty(),
                "{schedule:?}"
            );
            assert_cached_attentions_conform(&model, &case);
        }
    }
}

/// Texts within the window live in full storage, also in blocks that slide.
#[test]
fn texts_within_the_window_conform() {
    let rows: [&[Option<i64>]; 2] = [&[3, 17, 8].map(Some), &[None, Some(5), Some(30)]];
    for schedule in Schedule::ALL {
        let model = schedule.model(36);
        let case = HookCase::new(&rows, 2);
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
        let model = schedule.model(32);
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
        let model = schedule.model(33);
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
        let model = schedule.model(38);
        assert_cached_attentions_conform(&model, &HookCase::new(&rows, 4).chunked(2));
    }
}

/// The other outputs of such calls have the usual shapes and dtypes too.
#[test]
fn outputs_of_calls_without_a_token_conform() {
    for schedule in Schedule::ALL {
        assert_calls_without_a_token_conform(&schedule.model(59));
    }
}

/// Attention captures of nothing but padding are zeros of the usual shape.
#[test]
fn attention_to_padding_conforms() {
    for schedule in Schedule::ALL {
        assert_padding_links_conform(&schedule.model(39));
    }
}

/// Captures of padding have their usual shape, whatever else the same passes compute.
#[test]
fn captures_of_padding_conform_beside_every_point() {
    for schedule in Schedule::ALL {
        assert_padding_captures_conform(&schedule.model(39));
    }
}

/// F16 and BF16 models keep their dtype and give the stateless results up to rounding.
///
/// On x86-64, rounding makes passes of two models of the second seed choose another expert.
#[test]
fn half_precision_hooks_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[Some(12), Some(5), Some(30), Some(9), Some(21), None],
    ];
    let case = HookCase::new(&rows, 4).chunked(3);
    for schedule in Schedule::ALL {
        for seed in [39, 68] {
            assert_half_precision_hooks_conform(&schedule.model(seed), &case);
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
        assert_random_actions_conform(&schedule.model(40), &case, &actions);
    }

    /// Edits may combine rows, heads, experts, and channels.
    #[test]
    fn mixing_edits_conform(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        point in any::<Index>(),
        axis in any::<Index>(),
    ) {
        assert_mixing_edits_conform(&schedule.model(50), &case, point, axis);
    }

    /// Nothing that a failed pass wrote reaches a later one.
    #[test]
    fn abandoned_passes_leave_the_cache(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        failing in any::<Index>(),
    ) {
        assert_abandoned_passes_leave_the_cache(&schedule.model(51), &case, failing);
    }

    /// Every row goes on from its own tokens and their edits, however the rows moved and
    /// ended before.
    #[test]
    fn sessions_conform(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        session in random_sessions(VOCABULARY),
    ) {
        assert_session_conforms(&schedule.model(65), &session, &STATES);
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
        assert_stages_conform(&schedule.model(59), &rows_with_holes());
    }
}

/// An attention policy takes the place of a block's rule, its window included.
#[test]
fn policies_conform() {
    for schedule in Schedule::ALL {
        assert_policies_conform(&schedule.model(59), &rows_with_holes());
    }
}

/// An edit inside attention reaches all later passes, for every way to split a padded text.
///
/// The second row is longer than the window, so a ring has dropped its first tokens.
#[test]
fn every_split_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), None, Some(25), Some(11)],
        &[12, 5, 30, 9, 21].map(Some),
    ];
    for schedule in Schedule::ALL {
        assert_every_split_conforms(&schedule.model(58), &rows);
    }
}

/// Hooks see the text that is left after rows moved or lost tokens, and nothing of the rest.
#[test]
fn rearranged_caches_conform() {
    // The rings of rows 0 and 2 are full, so these rows drop nothing or everything.
    for schedule in Schedule::ALL {
        assert_rearranged_caches_conform(&schedule.model(67), [6, 1, 0]);
    }
}

/// Refused calls leave no captures of an earlier one, and fail as they do without hooks.
#[test]
fn refused_calls_conform() {
    for schedule in Schedule::ALL {
        assert_refused_calls_conform(&schedule.model(52));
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
        assert_unrequested_matrices_stay_fused(&schedule.model(53), &case);
    }
}

/// Generation skips a chunk without tokens, wraps the rings, and ends its rows one by one.
#[test]
fn hooked_generation_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, None, Some(8), Some(25)],
        &[None, None, Some(5), Some(30), Some(9)],
    ];
    for schedule in Schedule::ALL {
        let prompt = HookCase::new(&rows, 5).chunked(2);
        let model = schedule.model(47);
        let lengths = assert_generation_hooks_conform(&model, &prompt, 5, VOCABULARY);
        assert_ne!(lengths[0], lengths[1], "rows end at different steps");
    }
}

/// Explicit positions of a cached call reach the rotary tables, with and without hooks.
#[test]
fn cached_calls_use_explicit_positions() {
    for schedule in Schedule::ALL {
        assert_explicit_positions_conform(&schedule.model(44));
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
        let model = GptOssForCausalLm::<Autodiff<B>>::from_inner(schedule.model(37));
        assert_cached_gradients_conform(&model, &HookCase::new(&rows, 5).chunked(2));
    }
}

// Sinks.

/// Cached passes show how much every query gives to the sink: what its pattern leaves.
///
/// A knocked out link goes to nobody, so it counts there as well, and no action can
/// change the share itself.
#[test]
fn sinks_take_what_the_pattern_leaves() {
    let links = Layer::decoder(1).self_attention();
    let heads = 4;
    for schedule in Schedule::ALL {
        let model = schedule.model(62);
        let mut state = state_for(&model, 2, 8);
        let options = ForwardOptions::default();
        let before = links.pattern().head(2);
        let mut hooks = Hooks::new();
        hooks.edit(before, |links| links * 0.5);
        let pattern = hooks.capture(links.pattern());
        let sink = hooks.capture(links.sink_probability());
        // Row 0 has padding in front, so its longest pattern row holds three links.
        let valid = mask([[false, true, true, true], [true; 4]]);
        let prompt = input(ints([[0, 3, 17, 8], [12, 5, 30, 9]]), Some(valid), None);
        model
            .prefill_with_hooks(prompt, &mut state, &options, &mut hooks)
            .unwrap();
        let (pattern, sink) = (hooks.get(&pattern).unwrap(), hooks.get(&sink).unwrap());
        assert_eq!(pattern.dims(), [2, heads, 4, 4]);
        assert_eq!(sink.dims(), [2, heads, 4]);
        for (index, (links, sink)) in host(pattern).chunks(4).zip(host(sink)).enumerate() {
            let (row, head, query) = (index / 16, index / 4 % 4, index % 4);
            let left = 1.0 - links.iter().sum::<f32>();
            if (row, query) == (0, 0) {
                assert_eq!(sink, 0.0, "a query without a token");
                continue;
            }
            assert!(
                (sink - left).abs() < 1e-6,
                "{schedule:?}: {sink} and {left}"
            );
            // The untouched softmax leaves the sink a share, and halving links adds to it.
            let least = if head == 2 { 0.5 } else { 0.0 };
            assert!(sink > least && sink < 1.0, "{schedule:?}, {head}: {sink}");
        }

        let lengths = state.lengths().to_vec();
        let mut hooks = Hooks::new();
        hooks.edit(links.sink_probability(), |sink| sink * 0.5);
        let step = DecodeInput::new(ints([[8], [9]]));
        let error = model
            .decode_with_hooks(step, &mut state, &options, &mut hooks)
            .unwrap_err();
        assert!(error.to_string().contains("read-only"), "{error}");
        assert_eq!(state.lengths(), lengths);
    }
}

// Rings and tails.

/// Every key that a ring has forgotten reads zero, and the others keep their cache position.
///
/// The text is five windows long, so every slot of a ring held five tokens in turn.
#[test]
fn wrapped_rings_name_keys_by_cache_position() {
    let text = (0..5 * WINDOW as i64)
        .map(|index| (index * 7) % 31 + 1)
        .collect::<Vec<_>>();
    let options = ForwardOptions::default();
    let patterns = || (0..3).map(|index| Layer::decoder(index).self_attention().pattern());
    let model = Schedule::Alternating.model(63);
    let mut reference = Hooks::new();
    let complete = patterns().map(|pattern| reference.capture(pattern));
    let complete = complete.collect::<Vec<_>>();
    let all = input(row(&text), None, None);
    model
        .forward_with_hooks(all, &options, &mut reference)
        .unwrap();

    let mut state = state_for(&model, 1, 32);
    assert_eq!(state.ring_layers(), 2);
    let (prompt, rest) = text.split_at(4);
    model
        .prefill(input(row(prompt), None, None), &mut state, &options)
        .unwrap();
    for (query, &token) in (prompt.len()..).zip(rest) {
        let mut hooks = Hooks::new();
        let shown = patterns().map(|pattern| hooks.capture(pattern));
        let shown = shown.collect::<Vec<_>>();
        let step = DecodeInput::new(row(&[token]));
        model
            .decode_with_hooks(step, &mut state, &options, &mut hooks)
            .unwrap();
        for (layer, (shown, complete)) in shown.iter().zip(&complete).enumerate() {
            let shown = hooks.get(shown).unwrap();
            assert_eq!(shown.dims(), [1, 4, 1, query + 1]);
            let expected = reference.get(complete).unwrap();
            let expected = expected.narrow(2, query, 1).narrow(3, 0, query + 1);
            let links = host(shown.clone());
            assert_close(shown, expected, 2e-5, &format!("layer {layer}, {query}"));
            let seen = if layer == 1 { query + 1 } else { WINDOW };
            for head in links.chunks(query + 1) {
                assert_eq!(head.iter().filter(|&&link| link > 0.0).count(), seen);
            }
        }
    }
}

/// A value that a ring keeps from a dropped token is never read, even if it is infinite.
///
/// A step reads the ring up to its longest row. Row 1 keeps its tokens, so what row 0 drops
/// lies in the part that is read. The pass that stores the values replaces everything that it
/// read itself, so only the ring could pass them on.
#[test]
fn rings_never_read_the_values_of_dropped_tokens() {
    let options = ForwardOptions::default();
    let model = Schedule::Sliding.model(66);
    let layer = Layer::decoder(0);
    let step_after = |stored: f32| {
        let mut state = state_for(&model, 2, 8);
        assert_eq!(state.ring_layers(), 3);
        let mut hooks = Hooks::new();
        let dropped = layer.self_attention().value().batch(0).tokens(1..);
        hooks.edit(dropped, move |values| values.full_like(stored));
        hooks.edit(layer.attention_output(), |output| output.zeros_like());
        let prompt = input(ints([[3, 17, 8], [12, 5, 30]]), None, None);
        model
            .prefill_with_hooks(prompt, &mut state, &options, &mut hooks)
            .unwrap();
        state.truncate(&[1, 3]).unwrap();
        let step = DecodeInput::new(ints([[11], [4]]));
        host(model.decode(step, &mut state, &options).unwrap().logits)
    };
    let expected = step_after(1.0);
    assert!(expected.iter().all(|logit| logit.is_finite()));
    assert_eq!(step_after(f32::INFINITY), expected);
}

/// A rolled back state serves hooks like one that never held the dropped tokens.
#[test]
fn hooks_follow_a_rolled_back_cache() {
    let options = ForwardOptions::default();
    let texts = [[3, 17, 8, 25, 11], [12, 5, 30, 9, 21]];
    for schedule in Schedule::ALL {
        let model = schedule.model(64);
        let points = model.activation_points();
        let points = points
            .iter()
            .filter(|point| !point.name.ends_with(".scores"));
        let points = points.collect::<Vec<_>>();
        let start = |kept: usize| {
            let mut state = state_for(&model, 2, 8);
            let prompt = ints(texts).narrow(1, 0, kept);
            let prompt = input(prompt, None, None);
            model.prefill(prompt, &mut state, &options).unwrap();
            state
        };
        let step = |state: &mut GptOssDecodeState<B>| {
            let mut hooks = Hooks::new();
            hooks.edit(Layer::decoder(0).attention_output(), |added| added * 1.5);
            let shown = points
                .iter()
                .map(|&point| hooks.capture_dynamic(point.clone()));
            let shown = shown.collect::<Vec<_>>();
            let step = DecodeInput::new(ints([[7, 26], [14, 6]]));
            let logits = model.decode_with_hooks(step, state, &options, &mut hooks);
            let logits = logits.unwrap().logits;
            let shown = shown.iter().map(|shown| hooks.get_dynamic(shown).unwrap());
            (logits, shown.collect::<Vec<_>>())
        };
        // Three tokens fit the ring, so nothing was forgotten when two of them go.
        let mut rolled_back = start(WINDOW);
        rolled_back.truncate(&[1, 1]).unwrap();
        assert!(!rolled_back.clean_tail);
        let (logits, shown) = step(&mut rolled_back);
        let (expected, complete) = step(&mut start(1));
        assert_close(logits, expected, 2e-5, "logits");
        assert_eq!(rolled_back.lengths(), [3, 3]);
        for (point, (shown, complete)) in points.iter().zip(shown.into_iter().zip(complete)) {
            assert_eq!(shown.shape, complete.shape, "{}", point.name);
            let gap = max_gap(&host(shown.values), &host(complete.values));
            assert!(gap < 2e-5, "{schedule:?}, {}: {gap:e}", point.name);
        }
    }
}

/// A published step keeps the state's tails clean, and one that an action stops does not.
///
/// The bytes that it leaves behind may be infinite, and no later step may read them.
#[test]
fn failed_steps_leave_no_trace_in_later_ones() {
    let options = ForwardOptions::default();
    for schedule in Schedule::ALL {
        let model = schedule.model(43);
        let filled = || {
            let mut state = state_for(&model, 2, 8);
            let valid = mask([[false, true, true], [true, true, true]]);
            let prompt = input(ints([[0, 3, 17], [12, 5, 30]]), Some(valid), None);
            let mut hooks = Hooks::new();
            let _shown = hooks.capture(Layer::decoder(0).residual_post());
            model
                .prefill_with_hooks(prompt, &mut state, &options, &mut hooks)
                .unwrap();
            assert!(state.clean_tail, "a published step");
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
        // Row 1 ends early: its second slot is padding, which no action reaches.
        let valid = mask([[true, true], [true, false]]);
        let longer = DecodeInput::new(ints([[1, 2], [3, 0]])).with_mask(valid);
        let error = model
            .decode_with_hooks(longer, &mut state, &options, &mut hooks)
            .unwrap_err();
        assert!(matches!(error, Error::Intervention { .. }), "{error}");
        assert_eq!(state.lengths(), [2, 3]);
        assert!(!state.clean_tail, "a step that wrote ahead and failed");
        assert_close(step(&mut state), expected, 2e-5, "after a failed step");
    }
}

/// An action that is refused before anything is written leaves the tails clean.
#[test]
fn unknown_points_leave_the_tails_clean() {
    let model = Schedule::Full.model(65);
    let mut state = state_for(&model, 1, 4);
    let mut hooks = Hooks::new();
    let _missing = hooks.capture(Layer::decoder(9).residual_post());
    let prompt = input(ints([[1, 2]]), None, None);
    let options = ForwardOptions::default();
    model
        .prefill_with_hooks(prompt, &mut state, &options, &mut hooks)
        .unwrap_err();
    assert!(state.clean_tail);
    assert_eq!(state.lengths(), [0]);
}

// Added layers.

/// Layers can wrap and replace every block, attention, and set of experts.
#[test]
fn every_component_conforms() {
    let rows = [
        [None, Some(12), Some(5), Some(30), Some(9), Some(21)].to_vec(),
        [Some(17), Some(8), Some(25), Some(11), Some(4), None].to_vec(),
    ];
    for schedule in Schedule::ALL {
        let model = schedule.model(60);
        let expected = (0..3).map(Layer::decoder);
        let expected = expected.flat_map(|layer| [layer.block(), layer.attention(), layer.mlp()]);
        let components = HookedModel::components(&model).unwrap();
        assert_eq!(components, expected.collect::<Vec<_>>());
        assert_components_conform(&model, &rows, 4);
    }
}

/// Copies of the attentions, their sinks included, compute what the originals do.
#[test]
fn copied_attentions_conform() {
    let rows = [
        [None, Some(12), Some(5), Some(30), Some(9), Some(21)].to_vec(),
        [Some(17), Some(8), None, Some(11), Some(4), None].to_vec(),
    ];
    for schedule in Schedule::ALL {
        let model = schedule.model(66);
        let copies = model.model.layers.iter().map(|block| {
            let copy = AttentionLayer::new(block.self_attn.clone());
            let copy = copy.with_rope(model.model.architecture.rope).unwrap();
            match block.connectivity {
                AttentionConnectivity::SlidingWindow { window } => {
                    copy.with_window(window).unwrap()
                }
                _ => copy,
            }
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
        assert_layers_with_memory_conform(&schedule.model(61), &rows, 4, [6, 1, 0]);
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
        let model = schedule.model(54);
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
        assert_eq!(actual.len(), 3);
        for (router, actual) in actual.iter().enumerate() {
            assert_eq!(actual[..padding], [0.0; 4]);
            let gap = |other: &[f32]| max_gap(&actual[padding..], &other[padding..]);
            assert!(gap(&expected[router]) < 2e-5, "{schedule:?}: {router}");
            // Everything behind the edited router changes; block 0 is in front of it.
            let changed = gap(&plain[router]) > 1e-3;
            assert_eq!(changed, router >= 1, "{schedule:?}: {router}");
        }
        let shown = host(hooks.get(&shown).unwrap());
        assert_eq!(shown, actual[1], "a capture and the diagnostics");
        let [actual, expected] =
            [cached, complete].map(|output| output.load_balancing_loss.unwrap());
        assert_close(actual, expected, 2e-5, "loss");
    }
}

/// A configuration that asks for router scores gets them from every kind of pass.
#[test]
fn configured_router_scores_reach_every_pass() {
    let config = GptOssConfig {
        output_router_logits: true,
        ..Schedule::Alternating.config()
    };
    let model = model_from(config, 57);
    let options = ForwardOptions::default();
    let mut state = state_for(&model, 2, 8);
    let nothing = DecodeInput::new(ints([[0], [0]])).with_mask(mask([[false], [false]]));
    let outputs = [
        model.forward_with_hooks(padded_text(), &options, &mut Hooks::new()),
        model.prefill_with_hooks(padded_text(), &mut state, &options, &mut Hooks::new()),
        model.decode(nothing, &mut state, &options),
    ];
    for output in outputs {
        let output = output.unwrap();
        assert_eq!(output.routers.len(), 3);
        assert!(output.load_balancing_loss.is_none());
    }
}

/// A block whose experts a layer replaced reports no scores, and the loss leaves it out.
#[test]
fn a_replaced_router_reports_no_scores() {
    let model = Schedule::Alternating.model(55);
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
        for output in [complete, cached] {
            let routers = output.routers.into_iter().map(|router| router.logits);
            let routers = routers.collect::<Vec<_>>();
            assert_eq!(routers.len(), 3);
            assert!(routers[replaced.index()].is_none(), "{component}");
            let ran = kept.map(|index| routers[index].clone().expect("this router ran"));
            let mask = padded_text().token_mask;
            let expected = gpt_oss_load_balancing_loss(&ran, 2, mask.as_ref()).unwrap();
            assert_close(output.load_balancing_loss.unwrap(), expected, 0.0, "loss");
        }
    }
}

/// Without any router there is no loss, and the failed call leaves the state as it was.
#[test]
fn a_loss_without_routers_is_an_error() {
    let mut model = ExtendedModel::new(Schedule::Alternating.model(56));
    for layer in (0..3).map(Layer::decoder) {
        model.replace(layer.mlp(), Detour::INSTEAD).unwrap();
    }
    let mut state = state_for(&model, 2, 4);
    for result in [
        model.forward(padded_text(), &with_routers()),
        model.prefill(padded_text(), &mut state, &with_routers()),
    ] {
        let Err(Error::Configuration { reason, .. }) = result else {
            panic!("expected a configuration error, found {result:?}");
        };
        assert!(
            reason.contains("at least one block's router logits"),
            "{reason}"
        );
    }
    assert_eq!(state.lengths(), [0, 0]);
}

// Calls of a caller's own loop.

/// A call in which no row has a token has nothing to hook, except inside a sequence.
#[test]
fn inactive_calls_reject_actions_of_their_own() {
    let model = Schedule::Alternating.model(35);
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

/// Inside a sequence, a call without any token still counts its columns.
#[test]
fn calls_without_a_token_keep_the_address_of_later_ones() {
    let model = Schedule::Alternating.model(41);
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
    type State = GptOssDecodeState<B>;
    /// Something that happens to the cache between two hooked passes.
    type Change<'a> = &'a dyn Fn(&Model, &mut State) -> Result<()>;
    let model = Schedule::Alternating.model(42);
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

/// Attention probabilities come from the options of a plain call or from hooks, not from both.
#[test]
fn hooked_calls_reject_the_attention_option() {
    let model = Schedule::Alternating.model(45);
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
