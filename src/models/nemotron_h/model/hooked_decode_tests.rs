//! Hooks and added layers in cached Nemotron-H passes, for every kind of block.
//!
//! Most checks are `models::shared::hook_conformance`; this file chooses the texts. The tiny
//! models cover both mixers in one stack, attention with a window, and a recurrence without
//! attention, beside dense and routed networks. Their recurrences evaluate a prompt in chunks
//! of three tokens, which every longer text crosses. The other tests are about what only this
//! family has: a recurrent state that later passes continue from, routers that see packed
//! tokens, proposals that a transaction may take back, and a block whose mixer never ran.
//!
//! Two properties of the reference shape the models and the texts:
//!
//! - The convolution of Mamba-2 reads physical columns in a complete pass. Padding between two
//!   tokens keeps them apart there, but not in a cache, which holds tokens only. The tokens of
//!   every row therefore follow each other.
//! - The chunk scan raises a learned step to `time_step_min` at least, and the update of a
//!   single token does not. The models have a minimum that no step reaches; only one test is
//!   about the difference.

use burn::tensor::Tolerance;
use proptest::{prelude::*, sample::Index};

use super::*;
use crate::{
    adapter::test_support::packed_matrices,
    architecture::HookedModel,
    checkpoint::LoadOptions,
    extension::ExtendedModel,
    intervention::{SequencePlan, random_actions::random_actions},
    models::{
        config::parse_text_config,
        llama::model::test_support::{B, assert_close, host, input, ints, mask, max_gap},
        nemotron_h::{
            NemotronHBlockType, NemotronHCheckpointOptions, NemotronHConfig,
            model::tests::{tiny_config, with_dt_bias},
        },
        shared::{
            extension_conformance::{Detour, assert_components_conform},
            hook_conformance::{
                HookCase, assert_abandoned_passes_leave_the_cache,
                assert_cached_attentions_conform, assert_cached_hooks_conform,
                assert_calls_without_a_token_conform, assert_every_split_conforms,
                assert_generation_hooks_conform, assert_half_precision_hooks_conform,
                assert_mixing_edits_conform, assert_padding_captures_conform,
                assert_padding_links_conform, assert_proposals_conform,
                assert_random_actions_conform, assert_refused_calls_conform,
                assert_unread_positions_conform, assert_unrequested_matrices_stay_fused,
                official::OfficialRuns,
                random_runs,
                sessions::{SessionStates, assert_session_conforms, random_sessions},
            },
            test_support::deterministic_parameters,
            tiny_checkpoints::stored_tensors,
        },
    },
};

/// The tested model.
type Model = NemotronHForCausalLm<B>;

/// Vocabulary of the tiny models.
const VOCABULARY: usize = 32;

/// The blocks of a tiny model.
#[derive(Clone, Copy, Debug)]
enum Schedule {
    /// Recurrences in front of and behind attention, and experts with a latent space between.
    Hybrid,
    /// Attention that sees three tokens, and a dense network.
    Window,
    /// Recurrences, and experts in the residual width.
    Recurrence,
}

impl Schedule {
    /// Every schedule.
    const ALL: [Self; 3] = [Self::Hybrid, Self::Window, Self::Recurrence];

    /// The schedules in which some block attends.
    const ATTENDING: [Self; 2] = [Self::Hybrid, Self::Window];

    /// The schedules in which some block routes.
    const ROUTING: [Self; 2] = [Self::Hybrid, Self::Recurrence];

    /// Returns the kind of each block.
    fn blocks(self) -> Vec<NemotronHBlockType> {
        use NemotronHBlockType::{FullAttention, LinearAttention, Mlp, Moe};
        match self {
            Self::Hybrid => vec![LinearAttention, Moe, FullAttention, Moe, LinearAttention],
            Self::Window => vec![FullAttention, Mlp, FullAttention],
            Self::Recurrence => vec![LinearAttention, Moe, LinearAttention],
        }
    }

    /// Returns the configuration of a model without a prediction head.
    fn config(self) -> NemotronHConfig {
        let blocks = self.blocks();
        NemotronHConfig {
            hidden_size: 16,
            num_hidden_layers: Some(blocks.len()),
            layers_block_type: blocks,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            attention_window: matches!(self, Self::Window).then_some(3),
            mamba_head_dim: 4,
            chunk_size: 3,
            moe_latent_size: matches!(self, Self::Hybrid).then_some(6),
            // An edit in front of a recurrence can make it learn steps below the usual 1e-3.
            // Complete and cached passes would differ then, see the module documentation.
            time_step_min: 1e-30,
            time_step_floor: 1e-30,
            ..tiny_config(false)
        }
    }

    /// Builds a model whose weights depend on `seed` alone.
    fn model(self, seed: u64) -> Model {
        model_from(self.config(), seed)
    }
}

/// Builds the model of a configuration with weights that depend on `seed` alone.
///
/// The states are large: the norms do not divide by small numbers then, which would magnify
/// what the two kernels of a recurrence round differently.
fn model_from(config: NemotronHConfig, seed: u64) -> Model {
    let model = Model::init(config, &Default::default()).unwrap();
    // Without a bias the steps are `softplus` of small numbers, about 0.7.
    let model = with_dt_bias(deterministic_parameters(model, seed), 0.0);
    with_states(model, 32.0)
}

/// Multiplies the embeddings, and so the states that enter the first block, by `factor`.
///
/// Small states leave more of the logits to what the blocks add to them.
fn with_states(mut model: Model, factor: f32) -> Model {
    let embedding = model.model.embed_tokens.weight;
    model.model.embed_tokens.weight = embedding.map(|weight| weight * factor);
    model
}

/// Allocates a state for `batch` rows of up to `capacity` tokens.
fn state_for<M: CausalLanguageModel<B>>(model: &M, batch: usize, capacity: usize) -> M::State {
    let config = CacheConfig::new(batch, capacity).unwrap();
    model
        .new_decode_state_for(config, &Default::default())
        .unwrap()
}

/// How random sessions drive the decode states.
const STATES: SessionStates<Model> = SessionStates {
    allocate: |model, config, proposals| {
        let rows = config.sequence_count();
        NemotronHDecodeState::new_with_staging(model, config, rows, proposals, &Default::default())
    },
    tensors: |state| &mut state.tensors,
    proposes: true,
    proposals_extend: true,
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
    let official = OfficialRuns::read("nemotron-h");
    let config: NemotronHConfig = parse_text_config(&official.config()).unwrap();
    let options = NemotronHCheckpointOptions::default();
    let contract = config.checkpoint_contract(options).unwrap();
    let tensors = stored_tensors(contract.expected_tensors(), contract.mappings());
    let checkpoint = official.checkpoint(&tensors);
    let mut model = Model::init(config, &Default::default()).unwrap();
    model
        .load_checkpoint(&checkpoint, &LoadOptions::default())
        .unwrap();
    // The prompt has six columns, and a chunk of the official scan four.
    official.assert_reproduced_by(&model);
}

/// A dense batch: slots are columns and keys are chronological.
#[test]
fn dense_batches_conform_in_every_schedule() {
    let case = HookCase::new(&[&DENSE[0].map(Some), &DENSE[1].map(Some)], 4);
    for schedule in Schedule::ALL {
        let untracked = assert_cached_hooks_conform(&schedule.model(31), &case);
        assert!(untracked.is_empty(), "{schedule:?}: {untracked:?}");
    }
}

/// Rows of a pass may hold different numbers of tokens, or none.
#[test]
fn padded_chunks_and_finished_rows_conform() {
    let rows = PADDED.each_ref().map(|row| row.as_slice());
    for schedule in Schedule::ALL {
        let model = schedule.model(32);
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

/// An edit in any pass reaches all later ones, for every way to split a padded text.
#[test]
fn every_split_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4)],
        &[Some(12), Some(5), Some(30), Some(9), None],
    ];
    for schedule in [Schedule::Hybrid, Schedule::Window] {
        assert_every_split_conforms(&schedule.model(35), &rows);
    }
}

/// Packed matrices have the same points and states.
#[test]
fn packed_models_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4)],
        &[12, 5, 30, 9, 21].map(Some),
    ];
    let model = packed_matrices(&Schedule::Hybrid.model(37));
    let untracked = assert_cached_hooks_conform(&model, &HookCase::new(&rows, 3));
    assert!(untracked.is_empty(), "{untracked:?}");
    assert_every_split_conforms(&model, &rows.map(|row| &row[..4]));
}

/// Attention probabilities hold one tensor for each block that attends.
#[test]
fn cached_attentions_conform() {
    let padded = PADDED.each_ref().map(|row| row.as_slice());
    let without_token: [&[Option<i64>]; 2] = [
        &[None, None, Some(8), Some(25), Some(4), None, None],
        &[None, None, None, Some(9), None, None, None],
    ];
    for schedule in Schedule::ATTENDING {
        let model = schedule.model(38);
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
        assert_calls_without_a_token_conform(&schedule.model(59));
    }
}

/// Attention captures of nothing but padding are zeros of the usual shape.
#[test]
fn attention_to_padding_conforms() {
    for schedule in Schedule::ATTENDING {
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
#[test]
fn half_precision_hooks_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[Some(12), Some(5), Some(30), Some(9), Some(21), None],
    ];
    for schedule in Schedule::ALL {
        let case = HookCase::new(&rows, 4).chunked(3);
        assert_half_precision_hooks_conform(&schedule.model(39), &case);
    }
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(96))]

    /// Any actions on any text, however it is padded and split, act as in one stateless pass.
    #[test]
    fn random_actions_conform(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        case in random_runs(VOCABULARY),
        actions in random_actions(),
    ) {
        assert_random_actions_conform(&schedule.model(40), &case, &actions);
    }

    /// Edits may combine rows, heads, and channels.
    #[test]
    fn mixing_edits_conform(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        case in random_runs(VOCABULARY),
        point in any::<Index>(),
        axis in any::<Index>(),
    ) {
        assert_mixing_edits_conform(&schedule.model(50), &case, point, axis);
    }

    /// Nothing that a failed pass wrote reaches a later one.
    #[test]
    fn abandoned_passes_leave_the_cache(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        case in random_runs(VOCABULARY),
        failing in any::<Index>(),
    ) {
        assert_abandoned_passes_leave_the_cache(&schedule.model(51), &case, failing);
    }

    /// Every mixer continues each row from its own tokens and their edits, however the rows
    /// moved, ended, and proposed before.
    #[test]
    fn sessions_conform(
        schedule in prop::sample::select(Schedule::ALL.to_vec()),
        session in random_sessions(VOCABULARY),
    ) {
        assert_session_conforms(&schedule.model(65), &session, &STATES);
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
    for schedule in Schedule::ATTENDING {
        let case = HookCase::new(&rows, 3);
        assert_unrequested_matrices_stay_fused(&schedule.model(53), &case);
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
        let prompt = HookCase::new(&rows, 5).chunked(2);
        let model = schedule.model(34);
        let lengths = assert_generation_hooks_conform(&model, &prompt, 5, VOCABULARY);
        uneven |= lengths[0] != lengths[1];
    }
    assert!(uneven, "no model ends its rows at different steps");
}

/// No block reads a position, so another one changes nothing.
#[test]
fn cached_calls_ignore_explicit_positions() {
    for schedule in Schedule::ALL {
        assert_unread_positions_conform(&schedule.model(44));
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
    let model =
        |schedule: Schedule| NemotronHForCausalLm::<Autodiff<B>>::from_inner(schedule.model(37));
    for schedule in Schedule::ATTENDING {
        assert_cached_gradients_conform(&model(schedule), &case);
    }
    for schedule in [Schedule::Hybrid, Schedule::Recurrence] {
        assert_cached_recurrence_gradients_conform(&model(schedule), &case);
    }
}

// Routers.

/// Requests the scores of every router and the loss over them.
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

/// Router scores, their edits, and the losses over them are those of the complete pass.
///
/// A cached pass routes the packed tokens of all rows, and returns zeros at padding.
#[test]
fn routers_of_cached_passes_conform() {
    // Row 0 has no token in column 0.
    let padding = 4;
    let scores = |output: &CausalLmOutput<B>| {
        let routers = output.routers.iter();
        let routers = routers.map(|router| host(router.logits.clone().unwrap()));
        routers.collect::<Vec<_>>()
    };
    let losses = |output: &CausalLmOutput<B>| {
        let routers = output.routers.iter();
        let losses = routers.map(|router| host(router.load_balancing_loss.clone().unwrap()));
        losses.flatten().collect::<Vec<_>>()
    };
    let options = with_routers();
    for schedule in Schedule::ROUTING {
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
        let routing = schedule.blocks();
        let routing = routing
            .iter()
            .filter(|kind| **kind == NemotronHBlockType::Moe);
        assert_eq!(actual.len(), routing.count());
        for (router, actual) in actual.iter().enumerate() {
            assert_eq!(actual[..padding], [0.0; 4]);
            let gap = |other: &[f32]| max_gap(&actual[padding..], &other[padding..]);
            assert!(gap(&expected[router]) < 2e-5, "{schedule:?}: {router}");
            assert!(gap(&plain[router]) > 1e-3, "{schedule:?}: {router}");
        }
        let shown = host(hooks.get(&shown).unwrap());
        assert_eq!(shown, actual[0], "a capture and the diagnostics");
        let gap = max_gap(&losses(&cached), &losses(&complete));
        assert!(gap < 2e-5, "{schedule:?}: loss {gap:e}");
    }
}

/// A block whose experts a layer replaced reports neither scores nor a loss.
#[test]
fn a_replaced_router_reports_nothing() {
    let model = Schedule::Hybrid.model(55);
    let (options, replaced) = (with_routers(), Layer::decoder(1));
    for component in [replaced.mlp(), replaced.block()] {
        let mut extended = ExtendedModel::new(model.clone());
        extended.replace(component, Detour::INSTEAD).unwrap();
        let complete = extended.forward(padded_text(), &options).unwrap();
        let mut state = state_for(&extended, 2, 8);
        let cached = extended.prefill(padded_text(), &mut state, &options);
        for output in [complete, cached.unwrap()] {
            let [silent, kept] = output.routers.as_slice() else {
                panic!("two blocks route, found {}", output.routers.len());
            };
            assert!(silent.logits.is_none(), "{component}");
            assert!(silent.load_balancing_loss.is_none(), "{component}");
            assert!(kept.logits.is_some(), "{component}");
            assert!(kept.load_balancing_loss.is_some(), "{component}");
        }
    }
}

// Added layers.

/// Layers can wrap and replace every block, mixer, and network.
#[test]
fn every_component_conforms() {
    let rows = [
        [None, Some(12), Some(5), Some(30), Some(9), Some(21)].to_vec(),
        [Some(17), Some(8), Some(25), Some(11), Some(4), None].to_vec(),
    ];
    for schedule in Schedule::ALL {
        // The replacements of the check square the states, block after block.
        let model = with_states(schedule.model(60), 1.0 / 32.0);
        let expected = schedule.blocks().into_iter().enumerate();
        let expected = expected.flat_map(|(index, kind)| {
            let layer = Layer::decoder(index);
            let branch = match kind {
                NemotronHBlockType::LinearAttention | NemotronHBlockType::FullAttention => {
                    layer.attention()
                }
                NemotronHBlockType::Mlp | NemotronHBlockType::Moe => layer.mlp(),
            };
            [layer.block(), branch]
        });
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
    let model = Schedule::Hybrid.model(61);
    let device = Default::default();
    let states = |state: &NemotronHDecodeState<B>| {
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
            NemotronHDecodeState::new_with_staging(&model, config, 2, 2, &device).unwrap();
        model.prefill(prompt(), &mut state, &options).unwrap();
        let before = states(&state);
        let mark = staged.then(|| state.mark().unwrap());
        let batch = CompactBatch::new(&[vec![0, 1], vec![0]], 2, &device).unwrap();
        let mixers =
            CachedMixers::new(&model.model, &mut state.tensors, &batch, &with_routers()).unwrap();
        let (writes, routers) = mixers.finish().unwrap();
        assert_eq!(routers.len(), 2, "an entry for every router");
        assert!(routers.iter().all(|router| router.logits.is_none()));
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
    let config = NemotronHConfig {
        layers_block_type: vec![NemotronHBlockType::LinearAttention],
        num_hidden_layers: Some(1),
        ..Schedule::Recurrence.config()
    };
    let model = with_states(model_from(config, 62), 1.0 / 32.0);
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

/// Points show the time steps that each row takes: raised to a floor in a row of several tokens
/// or without earlier ones, and as learned in a row that continues with a single token or whose
/// tokens are proposals.
#[test]
fn time_steps_are_those_that_each_row_takes() {
    /// Lies between the learned steps, `softplus` of small numbers.
    const FLOOR: f32 = 0.7;
    /// The pass whose tokens are proposals.
    const PROPOSED: usize = 4;
    /// Two rows, which of their columns hold a token, and whether each row takes raised steps.
    type Pass = ([[i64; 3]; 2], [[bool; 3]; 2], [bool; 2]);
    let passes: [Pass; 5] = [
        (
            [[3, 17, 8], [0, 0, 12]],
            [[true; 3], [false, false, true]],
            [true, true],
        ),
        (
            [[25, 0, 0], [0, 5, 0]],
            [[true, false, false], [false, true, false]],
            [false, false],
        ),
        (
            [[11, 0, 0], [30, 9, 0]],
            [[true, false, false], [true, true, false]],
            [false, true],
        ),
        (
            [[4, 29, 7], [0, 0, 0]],
            [[true; 3], [false; 3]],
            [true, true],
        ),
        (
            [[6, 14, 0], [13, 2, 28]],
            [[true, true, false], [true; 3]],
            [false, false],
        ),
    ];
    let shown = |floor: f32| {
        let config = NemotronHConfig {
            time_step_min: floor.into(),
            time_step_max: 1.0,
            ..Schedule::Hybrid.config()
        };
        let model = model_from(config, 66);
        let room = CacheConfig::new(2, 10).unwrap();
        let mut state =
            NemotronHDecodeState::new_with_staging(&model, room, 2, 3, &Default::default())
                .unwrap();
        let mut shown = Vec::new();
        for (index, (tokens, valid, _)) in passes.iter().enumerate() {
            let _open = (index == PROPOSED).then(|| state.mark().unwrap());
            let mut hooks = Hooks::new();
            // Its input is the embedding, so the first block learns the same steps in both models.
            let steps = hooks.capture(Layer::decoder(0).recurrence().time_step());
            let step = DecodeInput::new(ints(*tokens)).with_mask(mask(*valid));
            let options = ForwardOptions::default();
            model
                .decode_with_hooks(step, &mut state, &options, &mut hooks)
                .unwrap();
            shown.extend(host(hooks.get(&steps).unwrap()));
        }
        shown
    };
    // The first floor is far below every learned step.
    let (learned, taken) = (shown(1e-3), shown(FLOOR));
    let heads = learned.len() / (passes.len() * 2 * 3);
    let mut below = [0, 0];
    for (index, (&learned, &taken)) in learned.iter().zip(&taken).enumerate() {
        let (pass, row, column) = (index / (6 * heads), index / (3 * heads) % 2, index % 3);
        let (_, valid, raised) = &passes[pass];
        let expected = match (valid[row][column], raised[row]) {
            (false, _) => 0.0,
            (true, true) => learned.max(FLOOR),
            (true, false) => learned,
        };
        assert_eq!(taken, expected, "pass {pass}, row {row}, column {column}");
        if valid[row][column] && learned < FLOOR {
            below[usize::from(raised[row])] += 1;
        }
    }
    assert!(
        below[0] > 0 && below[1] > 0,
        "steps below the floor: {below:?}"
    );
}

// Proposals.

/// A commit keeps the edits of the proposals it accepts, in both kinds of cache.
#[test]
fn proposals_conform() {
    for schedule in Schedule::ALL {
        let model = schedule.model(63);
        assert_proposals_conform(
            &model,
            DENSE.each_ref().map(|row| row.as_slice()),
            || {
                let config = CacheConfig::new(2, 8).unwrap();
                let device = Default::default();
                NemotronHDecodeState::new_with_staging(&model, config, 2, 3, &device).unwrap()
            },
            |state| &mut state.tensors,
        );
    }
}

/// The MTP cache takes no hooks, and hooked passes of the target leave it alone.
#[test]
fn hooked_passes_leave_the_prediction_head_alone() {
    let config = NemotronHConfig {
        num_nextn_predict_layers: 1,
        ..Schedule::Hybrid.config()
    };
    let model = model_from(config, 64);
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
        let cached = model.forward_mtp_cached(ints([[11]]), last, None, &mut state);
        let next = ints([[17, 8, 25, 11]]);
        let complete = model.predict_next_token_logits(next, hidden).unwrap();
        assert_close(
            cached.unwrap().logits,
            complete.clone().narrow(1, 3, 1),
            2e-5,
            "the head reads the hidden states that it is given",
        );
        host(complete)
    };
    // The head has the address of no point, and the target's edits reach it through the
    // hidden states alone.
    assert!(max_gap(&predicted(false), &predicted(true)) > 1e-3);
}

// Calls of a caller's own loop.

/// A call in which no row has a token has nothing to hook, except inside a sequence.
#[test]
fn inactive_calls_reject_actions_of_their_own() {
    for schedule in Schedule::ALL {
        let model = schedule.model(35);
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
///
/// The complete pass reads the text without the empty column: its convolution would see it.
#[test]
fn calls_without_a_token_keep_the_address_of_later_ones() {
    let options = ForwardOptions::default();
    let residual = Layer::decoder(1).residual_post();
    for schedule in Schedule::ALL {
        let model = schedule.model(41);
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
        let columns = |start, count| actual.clone().narrow(1, start, count);
        assert_eq!(host(columns(2, 1)), [0.0; 16], "{schedule:?}");

        let mut hooks = Hooks::new();
        let expected = hooks.capture(&residual);
        let text = input(ints([[3, 17, 8]]), None, None);
        model
            .forward_with_hooks(text, &options, &mut hooks)
            .unwrap();
        let actual = Tensor::cat(vec![columns(0, 2), columns(3, 1)], 1);
        let expected = hooks.get(&expected).unwrap();
        assert_close(actual, expected, 2e-5, "with a call without a token");
    }
}

/// A single pass addresses its own columns, and keys by cache position.
#[test]
fn a_single_decode_step_names_keys_by_cache_position() {
    let model = Schedule::Hybrid.model(36);
    let options = ForwardOptions::default();
    let valid = mask([[false, true, true], [true, true, true]]);
    let prompt = input(ints([[0, 3, 17], [12, 5, 30]]), Some(valid), None);
    let mut state = state_for(&model, 2, 6);
    model.prefill(prompt, &mut state, &options).unwrap();
    let mut hooks = Hooks::new();
    let links = hooks.capture(Layer::decoder(2).self_attention().pattern());
    let decays = hooks.capture(Layer::decoder(4).recurrence().decay());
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
    type Change<'a> = &'a dyn Fn(&Model, &mut NemotronHDecodeState<B>) -> crate::Result<()>;
    let options = ForwardOptions::default();
    let step = || DecodeInput::new(ints([[8], [9]]));
    let decode = |model: &Model, state: &mut NemotronHDecodeState<B>| {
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
        let model = schedule.model(42);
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
        let model = schedule.model(45);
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
    let model = Schedule::Recurrence.model(46);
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

/// A policy of a staged run takes the place of causality and of the window in its block.
#[test]
fn policies_conform() {
    use crate::models::shared::hook_conformance::assert_policies_conform;
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(12), Some(5), Some(30), Some(9), Some(21)],
        &[Some(17), Some(8), None, Some(11), Some(4), None],
    ];
    for schedule in Schedule::ATTENDING {
        assert_policies_conform(&schedule.model(59), &HookCase::new(&rows, 4));
    }
}
