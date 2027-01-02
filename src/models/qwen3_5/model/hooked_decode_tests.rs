//! Hooks and added layers in cached Qwen3.5 passes, for every kind of block.
//!
//! Most checks are `models::shared::hook_conformance`; this file chooses the texts. The tiny
//! models cover both mixers in one stack and each of them alone. Their recurrences evaluate a
//! prompt in chunks of three tokens, which every longer text crosses. The other tests are
//! about what only this family has: a recurrent state that later passes continue from,
//! proposals that a transaction may take back, and a block whose mixer never ran.

use burn::tensor::Tolerance;
use proptest::{prelude::*, sample::Index};

use super::*;
use crate::{
    LogitsSelection,
    adapter::test_support::packed_matrices,
    architecture::HookedModel,
    checkpoint::LoadOptions,
    intervention::{Layer, SequencePlan, random_actions::random_actions},
    models::{
        config::parse_text_config,
        llama::model::test_support::{B, assert_close, host, input, ints, mask, max_gap},
        qwen3_5::{Qwen3_5CheckpointOptions, Qwen3_5CheckpointSource},
        shared::{
            extension_conformance::assert_components_conform,
            hook_conformance::{
                HookCase, assert_abandoned_passes_leave_the_cache,
                assert_cached_attentions_conform, assert_cached_hooks_conform,
                assert_calls_without_a_token_conform, assert_every_split_conforms,
                assert_explicit_positions_conform, assert_generation_hooks_conform,
                assert_half_precision_hooks_conform, assert_mixing_edits_conform,
                assert_padding_captures_conform, assert_padding_links_conform,
                assert_proposals_conform, assert_random_actions_conform,
                assert_refused_calls_conform, assert_unrequested_matrices_stay_fused,
                official::OfficialRuns,
                random_cases,
                sessions::{SessionStates, assert_session_conforms, random_sessions},
            },
            test_support::deterministic_parameters,
            tiny_checkpoints::stored_tensors,
        },
    },
};

/// The tested model.
type Model = Qwen3_5ForCausalLm<B>;

/// Vocabulary of the tiny models.
const VOCABULARY: usize = 32;

/// The layer types of a tiny model.
#[derive(Clone, Copy, Debug)]
enum Schedule {
    /// A recurrence in front of and behind full attention.
    Hybrid,
    /// Full attention alone.
    Attention,
    /// Recurrences alone.
    Recurrence,
}

impl Schedule {
    /// Every schedule.
    const ALL: [Self; 3] = [Self::Hybrid, Self::Attention, Self::Recurrence];

    /// The schedules in which some block attends.
    const ATTENDING: [Self; 2] = [Self::Hybrid, Self::Attention];

    /// Returns the type of each layer.
    fn layers(self) -> Vec<Qwen3_5LayerType> {
        use Qwen3_5LayerType::{FullAttention, LinearAttention};
        match self {
            Self::Hybrid => vec![LinearAttention, FullAttention, LinearAttention],
            Self::Attention => vec![FullAttention; 2],
            Self::Recurrence => vec![LinearAttention; 2],
        }
    }
}

/// Builds a tiny model of one of the schedules.
fn tiny_model(schedule: Schedule, seed: u64) -> Model {
    tiny_stack(schedule.layers(), seed)
}

/// Builds a tiny model with an MTP head, whose weights depend on `seed` alone.
fn tiny_stack(layer_types: Vec<Qwen3_5LayerType>, seed: u64) -> Model {
    let config = Qwen3_5TextConfig {
        vocab_size: VOCABULARY,
        hidden_size: 16,
        intermediate_size: 24,
        num_hidden_layers: layer_types.len(),
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 4,
        max_position_embeddings: 64,
        layer_types,
        linear_key_head_dim: 4,
        linear_value_head_dim: 6,
        linear_num_key_heads: 2,
        linear_num_value_heads: 4,
        linear_conv_kernel_dim: 3,
        partial_rotary_factor: Some(1.0),
        rope_theta: Some(10_000.0),
        mtp_num_hidden_layers: 1,
        ..Default::default()
    };
    let model = Model::init(config, &Default::default()).unwrap();
    let mut model = deterministic_parameters(model, seed);
    // Large states: the norms do not divide by small numbers then, which would magnify what
    // the two kernels of a recurrence round differently.
    let embedding = model.model.embed_tokens.weight;
    model.model.embed_tokens.weight = embedding.map(|weight| weight * 32.0);
    for layer in &mut model.model.layers {
        if let Some(recurrence) = &mut layer.linear_attn {
            recurrence.rule_config.chunk_size = 3;
        }
    }
    model
}

/// Allocates a state for `batch` rows of up to `capacity` tokens.
fn state_for(model: &Model, batch: usize, capacity: usize) -> Qwen3_5DecodeState<B> {
    let config = CacheConfig::new(batch, capacity).unwrap();
    model
        .new_decode_state_for(config, &Default::default())
        .unwrap()
}

/// How random sessions drive the decode states.
const STATES: SessionStates<Model> = SessionStates {
    allocate: |model, config, proposals| {
        let rows = config.sequence_count();
        Qwen3_5DecodeState::new_with_staging(model, config, rows, proposals, &Default::default())
    },
    tensors: |state| &mut state.tensors,
    proposes: true,
    proposals_extend: false,
};

/// Two rows of seven tokens.
const DENSE: [[i64; 7]; 2] = [[3, 17, 8, 25, 11, 4, 29], [12, 5, 30, 9, 21, 14, 7]];

/// Left padding, chunks without any token of a row, and a row that ends early.
const PADDED: [[Option<i64>; 8]; 3] = [
    [
        None,
        None,
        None,
        Some(12),
        Some(5),
        Some(30),
        Some(9),
        Some(21),
    ],
    [
        None,
        Some(17),
        Some(8),
        Some(25),
        Some(11),
        Some(4),
        None,
        None,
    ],
    [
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

// The shared contract.

/// Points show what the official code computes under their names, and edits do what they do there.
#[test]
fn official_activations_and_edits_are_reproduced() {
    let official = OfficialRuns::read("qwen3-5");
    let config: Qwen3_5TextConfig = parse_text_config(&official.config()).unwrap();
    let options = Qwen3_5CheckpointOptions {
        source: Qwen3_5CheckpointSource::TextOnly,
        ..Default::default()
    };
    let contract = config.checkpoint_contract(options).unwrap();
    let tensors = stored_tensors(contract.expected_tensors(), contract.mappings());
    let checkpoint = official.checkpoint(&tensors);
    let mut model = Model::init(config, &Default::default()).unwrap();
    model
        .load_checkpoint(&checkpoint, &LoadOptions::default())
        .unwrap();
    official.assert_reproduced_by(&model);
    // The passes above fit into one chunk of a recurrence. Now they cross its borders.
    for layer in &mut model.model.layers {
        if let Some(recurrence) = &mut layer.linear_attn {
            recurrence.rule_config.chunk_size = 3;
        }
    }
    official.assert_reproduced_by(&model);
}

/// A dense batch: slots are columns and keys are chronological.
#[test]
fn dense_batches_conform_in_every_schedule() {
    let case = HookCase::new(&[&DENSE[0].map(Some), &DENSE[1].map(Some)], 4);
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 31);
        let untracked = assert_cached_hooks_conform(&model, &case);
        assert!(untracked.is_empty(), "{schedule:?}: {untracked:?}");
    }
}

/// Rows of a pass may hold different numbers of tokens, or none.
#[test]
fn padded_chunks_and_finished_rows_conform() {
    let rows = PADDED.each_ref().map(|row| row.as_slice());
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 32);
        for case in [
            HookCase::new(&rows, 5).chunked(2),
            // A second turn: several columns at once after the prompt, over rows of unequal length.
            HookCase::new(&rows, 3).stepped(2),
        ] {
            let untracked = assert_cached_hooks_conform(&model, &case);
            assert!(untracked.is_empty(), "{schedule:?}: {untracked:?}");
        }
    }
}

/// Interior padding is compacted into a gathered block, yet hooks address the caller's columns.
#[test]
fn interior_padding_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[Some(3), None, Some(8), Some(25), Some(11), Some(4)],
        &[Some(12), Some(5), None, Some(9), Some(21), Some(14)],
    ];
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 33);
        let untracked = assert_cached_hooks_conform(&model, &HookCase::new(&rows, 4));
        assert!(untracked.is_empty(), "{schedule:?}: {untracked:?}");
    }
}

/// An edit in any pass reaches all later ones, for every way to split a padded text.
#[test]
fn every_split_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4)],
        &[Some(12), Some(5), Some(30), Some(9), None],
    ];
    assert_every_split_conforms(&tiny_model(Schedule::Hybrid, 35), &rows);
}

/// Packed matrices have the same points and states.
#[test]
fn packed_models_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4)],
        &[12, 5, 30, 9, 21].map(Some),
    ];
    let model = packed_matrices(&tiny_model(Schedule::Hybrid, 37));
    let untracked = assert_cached_hooks_conform(&model, &HookCase::new(&rows, 3));
    assert!(untracked.is_empty(), "{untracked:?}");
    assert_every_split_conforms(&model, &rows.map(|row| &row[..4]));
}

/// Attention probabilities hold one tensor for each block that attends.
#[test]
fn cached_attentions_conform() {
    let padded = PADDED.each_ref().map(|row| row.as_slice());
    let without_token: [&[Option<i64>]; 2] = [
        &[None, None, Some(8), Some(25), None, Some(4), None],
        &[None, None, None, Some(9), None, None, None],
    ];
    for schedule in Schedule::ATTENDING {
        let model = tiny_model(schedule, 38);
        for case in [
            HookCase::new(&[&DENSE[0].map(Some), &DENSE[1].map(Some)], 4),
            HookCase::new(&padded, 5).chunked(2),
            HookCase::new(&padded, 3).stepped(2),
            HookCase::new(&without_token, 4).chunked(2),
        ] {
            assert_cached_attentions_conform(&model, &case);
        }
    }
}

/// Calls in which no row has a token return zeros of the usual shapes and dtypes.
///
/// The calls ask for attention probabilities, so every model here has an attention layer.
#[test]
fn outputs_of_calls_without_a_token_conform() {
    for schedule in Schedule::ATTENDING {
        assert_calls_without_a_token_conform(&tiny_model(schedule, 59));
    }
}

/// Attention captures of nothing but padding are zeros of the usual shape.
#[test]
fn attention_to_padding_conforms() {
    for schedule in Schedule::ATTENDING {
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
#[test]
fn half_precision_hooks_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[Some(12), Some(5), Some(30), Some(9), Some(21), None],
    ];
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 39);
        let case = HookCase::new(&rows, 4).chunked(3);
        assert_half_precision_hooks_conform(&model, &case);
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

    /// Edits may combine rows, heads, and channels.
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

    /// Every mixer continues each row from its own tokens and their edits, however the rows
    /// moved, ended, and proposed before.
    #[test]
    fn sessions_conform(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        session in random_sessions(VOCABULARY),
    ) {
        assert_session_conforms(&tiny_model(schedule, 65), &session, &STATES);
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
    for schedule in Schedule::ATTENDING {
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
    for schedule in Schedule::ATTENDING {
        assert_explicit_positions_conform(&tiny_model(schedule, 44));
    }
}

/// Gradients flow from a generated token through both kinds of history to earlier passes.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_through_the_cache_conform() {
    use burn::{backend::Autodiff, module::AutodiffModule};

    use crate::models::shared::hook_conformance::{
        assert_cached_gradients_conform, assert_cached_recurrence_gradients_conform,
    };
    let rows: [&[Option<i64>]; 2] = [
        &[None, None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &DENSE[1].map(Some),
    ];
    let case = HookCase::new(&rows, 5).chunked(2);
    let model = |schedule| Qwen3_5ForCausalLm::<Autodiff<B>>::from_inner(tiny_model(schedule, 37));
    for schedule in Schedule::ATTENDING {
        assert_cached_gradients_conform(&model(schedule), &case);
    }
    for schedule in [Schedule::Hybrid, Schedule::Recurrence] {
        assert_cached_recurrence_gradients_conform(&model(schedule), &case);
    }
}

// Added layers.

/// Layers can wrap and replace every block, mixer, and feed-forward network.
#[test]
fn every_component_conforms() {
    let rows = [
        [None, Some(12), Some(5), Some(30), Some(9), Some(21)].to_vec(),
        [Some(17), Some(8), Some(25), Some(11), Some(4), None].to_vec(),
    ];
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 60);
        let expected = (0..schedule.layers().len()).map(Layer::decoder);
        let expected = expected.flat_map(|layer| [layer.block(), layer.attention(), layer.mlp()]);
        let components = HookedModel::components(&model).unwrap();
        assert_eq!(components, expected.collect::<Vec<_>>());
        assert_components_conform(&model, &rows, 4);
    }
}

/// A pass whose mixers never ran adds tokens to the cache that change no recurrent state.
///
/// Inside a transaction the state after every proposal is recorded, so that any number of
/// them can be kept.
#[test]
fn passes_without_mixers_leave_recurrent_states_alone() {
    let model = tiny_model(Schedule::Hybrid, 61);
    let device = Default::default();
    let states = |state: &Qwen3_5DecodeState<B>| {
        let group = state.tensors.main().recurrent(RECURRENT_GROUP).unwrap();
        let layers = (0..2).map(|layer| {
            let read = group.read_working_batch(layer).unwrap();
            [
                host(read.matrix().clone()),
                host(read.convolution().clone()),
            ]
        });
        layers.collect::<Vec<_>>()
    };
    let prompt = || input(ints([[3, 17, 8], [12, 5, 30]]), None, None);
    let options = ForwardOptions::default();
    for staged in [false, true] {
        let config = CacheConfig::new(2, 8).unwrap();
        let mut state =
            Qwen3_5DecodeState::new_with_staging(&model, config, 2, 2, &device).unwrap();
        model.prefill(prompt(), &mut state, &options).unwrap();
        let before = states(&state);
        let mark = staged.then(|| state.mark().unwrap());
        let layout = CompactBatch::new(&[vec![0, 1], vec![0]], 2, &[3, 3], &device).unwrap();
        let schedule = state.layout.schedule.clone();
        let phase = StatefulPhase::Prefill;
        let mixers = CachedMixers::new(&mut state.tensors, &schedule, &layout, phase).unwrap();
        let writes = mixers.finish().unwrap();
        state.tensors.publish_step(writes).unwrap();
        assert_eq!(states(&state), before, "staged: {staged}");
        assert_eq!(state.tensors.working_lengths(), [5, 4]);
        if let Some(mark) = mark {
            state.tensors.commit_prefixes(mark, &[1, 1], None).unwrap();
            assert_eq!(states(&state), before, "after the commit");
            assert_eq!(state.lengths(), [4, 4]);
        }
        // Both kinds of cache hold as many tokens as the lengths say, and take the next one.
        let step = DecodeInput::new(ints([[8], [9]]));
        let logits = model.decode(step, &mut state, &options).unwrap().logits;
        assert!(host(logits).iter().all(|logit| logit.is_finite()));
    }
}

// The recurrent state.

/// What a cut state held before the edited token is gone from every later pass.
///
/// Two texts differ only in tokens that the convolution of the later ones does not reach.
#[test]
fn a_cut_state_forgets_in_every_later_pass() {
    // In a deeper stack the next convolution would still carry what the cut state held.
    let model = tiny_stack(vec![Qwen3_5LayerType::LinearAttention], 62);
    let logits = |text: [i64; 8], cut: bool| {
        let mut state = state_for(&model, 1, 8);
        let mut hooks = Hooks::new();
        if cut {
            let decay = Layer::decoder(0).recurrence().decay();
            hooks.edit(decay.token(5), |decay| decay.zeros_like());
        }
        let points = model.cached_activation_points().unwrap();
        let options = ForwardOptions::default();
        let passes = hooks.run_passes(points, SequencePlan::new(8), |hooks| {
            let prompt = input(ints([text]).narrow(1, 0, 4), None, None);
            model.prefill_with_hooks(prompt, &mut state, &options, hooks)?;
            let mut last = Vec::new();
            for column in 4..8 {
                let step = DecodeInput::new(ints([text]).narrow(1, column, 1));
                let output = model.decode_with_hooks(step, &mut state, &options, hooks)?;
                last.push(host(output.logits));
            }
            Ok(last)
        });
        passes.unwrap()
    };
    let texts = [[3, 17, 8, 25, 11, 4, 29, 7], [12, 5, 30, 25, 11, 4, 29, 7]];
    let gaps = |cut| {
        let [first, second] = texts.map(|text| logits(text, cut));
        let gaps = first.iter().zip(&second);
        gaps.map(|(first, second)| max_gap(first, second))
            .collect::<Vec<_>>()
    };
    let (kept, cut) = (gaps(false), gaps(true));
    assert!(kept.iter().all(|&gap| gap > 1e-3), "{kept:?}");
    assert!(cut[0] > 1e-3, "before the cut: {cut:?}");
    assert_eq!(cut[1..], [0.0; 3], "from the cut on");
}

// Proposals.

/// A commit keeps the edits of the proposals it accepts, in both kinds of cache.
#[test]
fn proposals_conform() {
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 63);
        assert_proposals_conform(
            &model,
            DENSE.each_ref().map(|row| row.as_slice()),
            || {
                let config = CacheConfig::new(2, 8).unwrap();
                let device = Default::default();
                Qwen3_5DecodeState::new_with_staging(&model, config, 2, 3, &device).unwrap()
            },
            |state| &mut state.tensors,
        );
    }
}

/// The MTP cache takes no hooks, and hooked passes of the target leave it alone.
#[test]
fn hooked_passes_leave_the_prediction_head_alone() {
    let model = tiny_model(Schedule::Hybrid, 64);
    let device = Default::default();
    let config = CacheConfig::new(1, 8).unwrap();
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        hidden_states: true,
        ..ForwardOptions::default()
    };
    let predicted = |edited: bool| {
        let mut state = model
            .new_speculative_decode_state(config, 1, 2, &device)
            .unwrap();
        let mut hooks = Hooks::new();
        if edited {
            hooks.edit(Layer::decoder(2).residual_post(), |hidden| hidden * -0.5);
        }
        let prompt = || ints([[3, 17, 8, 25]]);
        let output = model.prefill_with_hooks(
            input(prompt(), None, None),
            &mut state,
            &options,
            &mut hooks,
        );
        let hidden = output.unwrap().final_hidden_state.unwrap();
        model
            .prefill_mtp_cache(prompt(), hidden.clone(), &mut state)
            .unwrap();
        let last = hidden.clone().narrow(1, 3, 1);
        let cached = model.forward_mtp_cached(ints([[11]]), last, None, 0, &mut state);
        let next = ints([[17, 8, 25, 11]]);
        let positions = ints([[0, 1, 2, 3]]);
        let complete = model.forward_mtp(next, hidden, positions, 0).unwrap();
        assert_close(
            cached.unwrap().logits,
            complete.logits.clone().narrow(1, 3, 1),
            2e-5,
            "the head reads the hidden states that it is given",
        );
        host(complete.logits)
    };
    // Block 0 of the head has the address of no point, and the target's edits reach the head
    // through the hidden states alone.
    assert!(max_gap(&predicted(false), &predicted(true)) > 1e-3);
}

// Calls of a caller's own loop.

/// A call in which no row has a token has nothing to hook, except inside a sequence.
#[test]
fn inactive_calls_reject_actions_of_their_own() {
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 35);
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
}

/// Inside a sequence, a call without any token still counts its columns.
#[test]
fn calls_without_a_token_keep_the_address_of_later_ones() {
    let valid = || mask([[true, true, false, true]]);
    let options = ForwardOptions::default();
    let residual = Layer::decoder(1).residual_post();
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 41);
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
        let text = input(ints([[3, 17, 0, 8]]), Some(valid()), None);
        model
            .forward_with_hooks(text, &options, &mut hooks)
            .unwrap();
        let expected = hooks.get(&expected).unwrap();
        assert_close(actual, expected, 2e-5, "with a call without a token");
    }
}

/// A single pass addresses its own columns, and keys by cache position.
#[test]
fn a_single_decode_step_names_keys_by_cache_position() {
    let model = tiny_model(Schedule::Hybrid, 36);
    let options = ForwardOptions::default();
    let valid = mask([[false, true, true], [true, true, true]]);
    let prompt = input(ints([[0, 3, 17], [12, 5, 30]]), Some(valid), None);
    let mut state = state_for(&model, 2, 6);
    model.prefill(prompt, &mut state, &options).unwrap();
    let mut hooks = Hooks::new();
    let links = hooks.capture(Layer::decoder(1).self_attention().pattern());
    let decays = hooks.capture(Layer::decoder(2).recurrence().decay());
    let step = DecodeInput::new(ints([[8], [9]]));
    model
        .decode_with_hooks(step, &mut state, &options, &mut hooks)
        .unwrap();
    let links = hooks.get(&links).unwrap();
    assert_eq!(
        links.dims(),
        [2, 4, 1, 4],
        "one query, four cache positions"
    );
    let sums = links.clone().sum_dim(3).into_data();
    sums.assert_approx_eq::<f32>(
        &Tensor::<B, 4>::ones([2, 4, 1, 1], &Default::default()).into_data(),
        Tolerance::absolute(1e-5),
    );
    // Position 3 of the first row, which holds three tokens, is empty.
    let unread = links.narrow(0, 0, 1).narrow(3, 3, 1);
    assert_eq!(host(unread), [0.0; 4]);
    assert_eq!(hooks.get(&decays).unwrap().dims(), [2, 4, 1]);
}

/// Whatever changes the cache behind a sequence's back is refused instead of misread.
#[test]
fn sequences_refuse_a_cache_they_cannot_account_for() {
    /// Something that happens to the cache between two hooked passes.
    type Change<'a> = &'a dyn Fn(&Model, &mut Qwen3_5DecodeState<B>) -> crate::Result<()>;
    let options = ForwardOptions::default();
    let step = || DecodeInput::new(ints([[8], [9]]));
    let decode = |model: &Model, state: &mut Qwen3_5DecodeState<B>| {
        let output = model.decode(step(), state, &ForwardOptions::default());
        output.map(|_| ())
    };
    let changes: [(&str, Change<'_>); 3] = [
        ("a plain call", &decode),
        ("reordering", &|_, state| state.reorder(&[1, 1])),
        ("reset", &|_, state| state.reset()),
    ];
    let prompt = || {
        let valid = mask([[false, true, true], [true, true, true]]);
        input(ints([[0, 3, 17], [12, 5, 30]]), Some(valid), None)
    };
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 42);
        let final_states = Stack::Decoder.final_norm();
        for (name, change) in changes {
            let mut state = state_for(&model, 2, 8);
            let mut hooks = Hooks::new();
            let capture = hooks.capture(&final_states);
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
                "{schedule:?}, {name}: {error}"
            );
            assert!(hooks.get(&capture).is_err(), "{schedule:?}, {name}");
        }
    }
}

/// Attention probabilities come from the options of a plain call or from hooks, not from both.
#[test]
fn hooked_calls_reject_the_attention_option() {
    let options = ForwardOptions {
        attentions: true,
        ..ForwardOptions::default()
    };
    for schedule in Schedule::ALL {
        let model = tiny_model(schedule, 45);
        let mut state = state_for(&model, 1, 4);
        let mut hooks = Hooks::new();
        let prompt = || input(ints([[3, 17]]), None, None);
        let step = || DecodeInput::new(ints([[8]]));
        let refused = [
            model.prefill_with_hooks(prompt(), &mut state, &options, &mut hooks),
            model.decode_with_hooks(step(), &mut state, &options, &mut hooks),
        ];
        for refused in refused {
            let error = refused.unwrap_err();
            assert!(matches!(error, Error::BackendCapability(_)), "{error}");
            assert!(error.to_string().contains("attention.pattern"), "{error}");
        }
        assert_eq!(state.lengths(), [0]);
    }
}

/// A model without attention has no probabilities to return, and says so in every call.
#[test]
fn a_recurrent_model_refuses_the_attention_option() {
    let model = tiny_model(Schedule::Recurrence, 46);
    let options = ForwardOptions {
        attentions: true,
        ..ForwardOptions::default()
    };
    let mut state = state_for(&model, 1, 4);
    let prompt = || input(ints([[3, 17]]), None, None);
    let nothing = DecodeInput::new(ints([[0]])).with_mask(mask([[false]]));
    let refused = [
        model.forward(prompt(), &options),
        model.prefill(prompt(), &mut state, &options),
        model.decode(DecodeInput::new(ints([[8]])), &mut state, &options),
        model.decode(nothing, &mut state, &options),
    ];
    for refused in refused {
        let error = refused.unwrap_err();
        assert!(matches!(error, Error::BackendCapability(_)), "{error}");
        assert!(error.to_string().contains("no attention layer"), "{error}");
    }
    assert_eq!(state.lengths(), [0]);
}
