//! Hooks and added layers in cached DeepSeek passes, for every kind of block.
//!
//! Most checks are `models::shared::hook_conformance`; this file chooses the texts. The
//! tiny models are the released designs ([`Design`]), each with a dense and a routed block:
//! direct and low-rank queries, greedy and group-limited routing, softmax and sigmoid
//! scores. The other tests are about the kernels, about what only a routed decoder returns,
//! and about calls that a caller's own loop can make. The `expanded` module tests what
//! edited keys and values leave in the cache.

use proptest::{prelude::*, sample::Index};

use super::super::{moe::auxiliary_loss, tests_support::Design};
use super::*;
use crate::{
    adapter::test_support::packed_matrices,
    architecture::HookedModel,
    extension::ExtendedModel,
    intervention::{Layer, SequencePlan, Stack, random_actions::random_actions},
    models::{
        llama::model::test_support::{B, VOCABULARY, assert_close, host, input, ints, mask},
        shared::{
            extension_conformance::{
                Detour, assert_components_conform, assert_layers_with_memory_conform,
            },
            hook_conformance::{
                HookCase, assert_abandoned_passes_leave_the_cache,
                assert_cached_attentions_conform, assert_cached_hooks_conform,
                assert_calls_without_a_token_conform, assert_every_split_conforms,
                assert_explicit_positions_conform, assert_generation_hooks_conform,
                assert_half_precision_hooks_conform, assert_mixing_edits_conform,
                assert_padding_captures_conform, assert_padding_links_conform,
                assert_random_actions_conform, assert_rearranged_caches_conform,
                assert_refused_calls_conform, assert_unrequested_matrices_stay_fused, random_cases,
                sessions::{SessionStates, assert_session_conforms, random_sessions},
            },
        },
    },
};

/// The tested model.
type Model = DeepseekV2ForCausalLm<B>;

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

/// How random sessions drive the decode states.
///
/// A session proposes tokens in the shared tensors alone, which would leave out the keys and
/// values of expanded layers. The `expanded` module tests proposals.
const STATES: SessionStates<Model> = SessionStates {
    allocate: |model, config, _| model.new_decode_state_for(config, &Default::default()),
    tensors: |state| &mut state.tensors,
    proposes: false,
    proposals_extend: false,
};

// The shared contract.

/// A dense batch: slots are columns.
#[test]
fn dense_batches_conform_in_every_design() {
    let case = HookCase::new(
        &[
            &[3, 17, 8, 25, 11, 4, 29].map(Some),
            &[12, 5, 30, 9, 21, 14, 7].map(Some),
        ],
        4,
    );
    for design in Design::ALL {
        let model = design.model(31);
        assert!(
            assert_cached_hooks_conform(&model, &case).is_empty(),
            "{design:?}"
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
    // Calls of several tokens attend one query at a time, as those of a long prompt do in chunks.
    let one_query = AttentionExecutionPolicy::query_chunked(1, 1 << 20);
    for design in Design::ALL {
        let model = design.model(32);
        let model = model.with_attention_execution_policy(one_query).unwrap();
        for case in [
            HookCase::new(&rows, 5).chunked(2),
            // A second turn: several columns at once after the prompt, over rows of unequal length.
            HookCase::new(&rows, 3).stepped(2),
        ] {
            assert!(
                assert_cached_hooks_conform(&model, &case).is_empty(),
                "{design:?}"
            );
            assert_cached_attentions_conform(&model, &case);
        }
    }
}

/// An edit inside attention acts on all later passes, however the text is split.
#[test]
fn every_split_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4)],
        &[12, 5, 30, 9, 21].map(Some),
    ];
    for design in Design::ALL {
        assert_every_split_conforms(&design.model(36), &rows);
    }
}

/// Packed matrices go through the same points, kernels, and expansions.
#[test]
fn packed_models_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4)],
        &[12, 5, 30, 9, 21].map(Some),
    ];
    for design in Design::ALL {
        let model = packed_matrices(&design.model(37));
        let uncompared = assert_cached_hooks_conform(&model, &HookCase::new(&rows, 3));
        assert!(uncompared.is_empty(), "{design:?}");
        assert_every_split_conforms(&model, &rows.map(|row| &row[..4]));
    }
}

/// Interior padding is packed away, yet hooks address the caller's columns.
#[test]
fn interior_padding_conforms() {
    let rows: [&[Option<i64>]; 2] = [
        &[Some(3), None, Some(8), Some(25), Some(11), Some(4)],
        &[Some(12), Some(5), None, Some(9), Some(21), Some(14)],
    ];
    for design in Design::ALL {
        let model = design.model(33);
        let case = HookCase::new(&rows, 4);
        assert!(
            assert_cached_hooks_conform(&model, &case).is_empty(),
            "{design:?}"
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
    for design in Design::ALL {
        let case = HookCase::new(&rows, 4).chunked(2);
        assert_cached_attentions_conform(&design.model(38), &case);
    }
}

/// The other outputs of such calls have the usual shapes and dtypes too.
#[test]
fn outputs_of_calls_without_a_token_conform() {
    for design in Design::ALL {
        assert_calls_without_a_token_conform(&design.model(59));
    }
}

/// Hooks see the text that is left after rows moved or lost tokens, and nothing of the rest.
#[test]
fn rearranged_caches_conform() {
    for design in Design::ALL {
        assert_rearranged_caches_conform(&design.model(57), [4, 1, 0]);
    }
}

/// Layers may keep a cache of their own, whose rows follow those of the model's.
#[test]
fn layers_with_memory_conform() {
    let rows = [
        [None, Some(12), Some(5), Some(30), Some(9), Some(21)].to_vec(),
        [Some(17), None, Some(25), Some(11), Some(4), None].to_vec(),
    ];
    for design in Design::ALL {
        assert_layers_with_memory_conform(&design.model(61), &rows, 4, [4, 1, 0]);
    }
}

/// Attention captures of nothing but padding are zeros of the usual shape.
#[test]
fn attention_to_padding_conforms() {
    for design in Design::ALL {
        assert_padding_links_conform(&design.model(39));
    }
}

/// Captures of padding have their usual shape, whatever else the same passes compute.
#[test]
fn captures_of_padding_conform_beside_every_point() {
    for design in Design::ALL {
        assert_padding_captures_conform(&design.model(39));
    }
}

/// F16 and BF16 models keep their dtype and give the stateless results up to rounding.
///
/// The last passes hold one token, whose latents are multiplied in another order.
#[test]
fn half_precision_hooks_conform() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[Some(12), Some(5), Some(30), Some(9), Some(21), None],
    ];
    let case = HookCase::new(&rows, 4).chunked(3);
    for design in Design::ALL {
        for seed in [39, 7, 101] {
            assert_half_precision_hooks_conform(&design.model(seed), &case);
        }
    }
}

proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(96))]

    /// Any actions on any text, however it is padded and split, act as in one stateless pass.
    #[test]
    fn random_actions_conform(
        design in prop::sample::select(Design::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        actions in random_actions(),
    ) {
        assert_random_actions_conform(&design.model(40), &case, &actions);
    }

    /// Edits may combine rows, heads, experts, and channels.
    #[test]
    fn mixing_edits_conform(
        design in prop::sample::select(Design::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        point in any::<Index>(),
        axis in any::<Index>(),
    ) {
        assert_mixing_edits_conform(&design.model(50), &case, point, axis);
    }

    /// Nothing that a failed pass wrote reaches a later one.
    #[test]
    fn abandoned_passes_leave_the_cache(
        design in prop::sample::select(Design::ALL.to_vec()),
        case in random_cases(VOCABULARY),
        failing in any::<Index>(),
    ) {
        assert_abandoned_passes_leave_the_cache(&design.model(51), &case, failing);
    }

    /// Every row goes on from its own tokens and their edits, however the rows moved and
    /// ended before, in expanded layers too.
    #[test]
    fn sessions_conform(
        design in prop::sample::select(Design::ALL.to_vec()),
        session in random_sessions(VOCABULARY),
    ) {
        assert_session_conforms(&design.model(65), &session, &STATES);
    }
}

/// Refused calls leave no captures of an earlier one, and fail as they do without hooks.
#[test]
fn refused_calls_conform() {
    for design in Design::ALL {
        assert_refused_calls_conform(&design.model(52));
    }
}

/// Explicit positions of a cached call reach the rotary tables, with and without hooks.
#[test]
fn cached_calls_use_explicit_positions() {
    for design in Design::ALL {
        assert_explicit_positions_conform(&design.model(44));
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
    for design in Design::ALL {
        for seed in [34, 35] {
            let prompt = HookCase::new(&rows, 5).chunked(2);
            let model = design.model(seed);
            let lengths = assert_generation_hooks_conform(&model, &prompt, 5, VOCABULARY);
            uneven |= lengths[0] != lengths[1];
        }
    }
    assert!(uneven, "no model ends its rows at different steps");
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
    for design in Design::ALL {
        let model = DeepseekV2ForCausalLm::<Autodiff<B>>::from_inner(design.model(37));
        assert_cached_gradients_conform(&model, &HookCase::new(&rows, 5).chunked(2));
    }
}

/// Every block, its attention, and its network can be wrapped and replaced in every pass.
#[test]
fn added_layers_conform() {
    let rows = vec![
        vec![None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        vec![Some(12), Some(5), Some(30), Some(9), Some(21), Some(14)],
    ];
    for design in Design::ALL {
        assert_components_conform(&design.model(54), &rows, 4);
    }
}

// The kernels.

/// Only an action that needs an attention matrix makes a pass compute more than the kernel does.
///
/// Both kernels of latent attention compute the matrix in any case, so reading it changes
/// no bit either.
#[test]
fn reading_an_attention_matrix_changes_no_bit() {
    let rows: [&[Option<i64>]; 2] = [
        &[None, Some(8), Some(25), Some(11), Some(4), Some(29)],
        &[12, 5, 30, 9, 21, 7].map(Some),
    ];
    for design in Design::ALL {
        let case = HookCase::new(&rows, 3).with_computed_matrices();
        assert_unrequested_matrices_stay_fused(&design.model(53), &case);
    }
}

/// Captures of every point, and edits of the latent, leave one-token steps to the absorbed equations.
#[test]
fn captures_and_edited_latents_keep_the_absorbed_equations() {
    for design in Design::ALL {
        let model = design.model(55);
        let options = ForwardOptions::default();
        let mut state = state_for(&model, 1, 8);
        let prompt = input(ints([[3, 17, 8, 25]]), None, None);
        let mut hooks = Hooks::new();
        for point in model.cached_activation_points().unwrap() {
            let _ = hooks.capture_dynamic(point);
        }
        for layer in [0, 1].map(Layer::decoder) {
            hooks.edit(layer.self_attention().kv_latent(), |latent| latent * 0.5);
        }
        model
            .prefill_with_hooks(prompt, &mut state, &options, &mut hooks)
            .unwrap();
        let path = state.last_execution_path();
        assert_eq!(path, Some(MlaExecutionPath::ReferenceUnabsorbed));
        let step = DecodeInput::new(ints([[11]]));
        model
            .decode_with_hooks(step, &mut state, &options, &mut hooks)
            .unwrap();
        let path = state.last_execution_path();
        assert_eq!(path, Some(MlaExecutionPath::AbsorbedDecode), "{design:?}");
        assert_eq!(state.expanded_layers().count(), 0, "{design:?}");
    }
}

// Replaced computations.

/// A replaced attention stores zeros, so that all layers hold the same tokens.
#[test]
fn a_replaced_attention_stores_zeros() {
    let mut model = ExtendedModel::new(Design::Lite.model(57));
    let attention = Layer::decoder(1).attention();
    model.replace(attention, Detour::INSTEAD).unwrap();
    let mut state = state_for(&model, 1, 4);
    let prompt = input(ints([[3, 17, 8]]), None, None);
    let options = ForwardOptions::default();
    model.prefill(prompt, &mut state, &options).unwrap();
    assert_eq!(state.lengths(), [3]);
    let stored = |layer| {
        let storage = state.model().layer_storage(layer).unwrap();
        host(storage.narrow(1, 0, 3))
    };
    assert!(stored(0).iter().all(|&number| number != 0.0));
    assert!(stored(1).iter().all(|&number| number == 0.0));
}

/// Requests the scores of every router and the loss over them.
fn with_routers() -> ForwardOptions {
    ForwardOptions {
        router_logits: true,
        auxiliary_losses: true,
        ..ForwardOptions::default()
    }
}

/// A call returns the edited scores of its routers, and the loss over them and their choices.
///
/// `moe` compares the loss itself with the official equations.
#[test]
fn routers_of_hooked_passes_conform() {
    let tokens = [[0, 3, 17, 8], [12, 5, 30, 9]];
    let valid = || mask([[false, true, true, true], [true; 4]]);
    for design in Design::ALL {
        let model = design.model(58);
        let points = Layer::decoder(1);
        let mut state = state_for(&model, 2, 4);
        for is_cached in [false, true] {
            let mut hooks = Hooks::new();
            hooks.edit(points.router_logits().token(2), |scores| scores * -1.0);
            let scores = hooks.capture(points.router_logits());
            let experts = hooks.capture(points.expert_ids());
            let (text, options) = (input(ints(tokens), Some(valid()), None), with_routers());
            let output = if is_cached {
                model.prefill_with_hooks(text, &mut state, &options, &mut hooks)
            } else {
                model.forward_with_hooks(text, &options, &mut hooks)
            };
            let [router] = <[_; 1]>::try_from(output.unwrap().routers).unwrap();
            let context = format!("{design:?}, cached: {is_cached}");
            let [scores, experts] = [&scores, &experts].map(|capture| hooks.get(capture).unwrap());
            // Row 0 has no token in column 0.
            let padding = scores.dims()[2];
            assert_eq!(
                host(router.logits.unwrap())[padding..],
                host(scores.clone())[padding..],
                "{context}"
            );
            let (config, valid) = (design.config(), valid());
            let expected = auxiliary_loss(
                scores,
                experts.int(),
                Some(&valid),
                design.scoring(),
                config.seq_aux,
            );
            let loss = router.load_balancing_loss.unwrap() / config.aux_loss_alpha;
            assert_close(loss, expected.unwrap(), 1e-6, &context);
        }
    }
}

/// A replaced network reports no router scores, but keeps its place among the others.
#[test]
fn replaced_experts_keep_their_place_in_the_diagnostics() {
    let model = Design::V3.model(56);
    let options = with_routers();
    let text = || input(ints([[3, 17, 8]]), None, None);
    let routers = model.forward(text(), &options).unwrap().routers;
    assert_eq!(routers.len(), 1);
    assert!(routers[0].logits.is_some() && routers[0].load_balancing_loss.is_some());

    let sparse = Layer::decoder(1);
    for component in [sparse.mlp(), sparse.block()] {
        let mut extended = ExtendedModel::new(model.clone());
        extended.replace(component, Detour::INSTEAD).unwrap();
        let complete = extended.forward(text(), &options).unwrap().routers;
        let mut state = state_for(&extended, 1, 4);
        let cached = extended.prefill(text(), &mut state, &options).unwrap();
        for routers in [complete, cached.routers] {
            assert_eq!(routers.len(), 1, "{component}");
            assert!(routers[0].logits.is_none() && routers[0].load_balancing_loss.is_none());
        }
    }
}

// Calls of a caller's own loop.

/// A call in which no row has a token has nothing to hook, except inside a sequence.
#[test]
fn inactive_calls_reject_actions_of_their_own() {
    let model = Design::Lite.model(35);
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
    let model = Design::V3.model(61);
    let mut reference = Hooks::new();
    let complete = reference.capture(pattern.query_token(3));
    let valid = mask([[false, true, true, true], [true; 4]]);
    let text = input(ints(tokens), Some(valid), None);
    HookedModel::forward_with_hooks(&model, text, &options, &mut reference).unwrap();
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
    assert_eq!(links.dims(), [2, 2, 1, 4]);
    for (index, link) in host(links).into_iter().enumerate() {
        // The first row starts at column 1: its position p is column p + 1, and p = 3 is empty.
        let expected = match (index / 8, index % 4) {
            (0, 3) => 0.0,
            (0, _) => expected[index + 1],
            _ => expected[index],
        };
        assert!((link - expected).abs() < 2e-5, "link {index}");
    }
}

/// Whatever changes the cache behind a sequence's back is refused instead of misread.
#[test]
fn sequences_refuse_a_cache_they_cannot_account_for() {
    /// Something that happens to the cache between two hooked passes.
    type Change<'a> = &'a dyn Fn(&mut DeepseekV2DecodeState<B>) -> Result<()>;
    let model: Model = Design::Lite.model(42);
    let options = ForwardOptions::default();
    let prompt = || {
        let valid = mask([[false, true, true], [true, true, true]]);
        input(ints([[0, 3, 17], [12, 5, 30]]), Some(valid), None)
    };
    let step = || DecodeInput::new(ints([[8], [9]]));
    let changes: [(&str, Change<'_>); 4] = [
        ("a plain call", &|state| {
            model.decode(step(), state, &options).map(|_| ())
        }),
        ("truncation", &|state| state.truncate(&[1, 3])),
        ("reordering", &|state| state.reorder(&[1, 1])),
        ("reset", &|state| state.reset()),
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
                change(&mut state)?;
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

/// A pass is stored only after the hook engine has accepted it.
///
/// The catalog of this caller names a block that the model does not have, which the engine
/// notices when the whole pass is computed.
#[test]
fn a_pass_that_is_refused_at_its_end_stores_nothing() {
    let model = Design::V3.model(46);
    let options = ForwardOptions::default();
    let mut state = state_for(&model, 2, 4);
    let absent = Layer::decoder(9).residual_post();
    let mut hooks = Hooks::new();
    let _captured = hooks.capture(&absent);
    let prompt = input(ints([[3, 17], [12, 5]]), None, None);
    let error = hooks
        .run_passes(vec![absent.info()], SequencePlan::new(2), |hooks| {
            model.prefill_with_hooks(prompt, &mut state, &options, hooks)
        })
        .unwrap_err();
    assert!(error.to_string().contains("was not visited"), "{error}");
    assert_eq!(state.lengths(), [0, 0]);
    assert_eq!(state.last_execution_path(), None);
}

/// Latents that a failed step wrote ahead of the committed ones never reach a later step.
#[test]
fn abandoned_latents_leave_no_trace_in_later_steps() {
    let options = ForwardOptions::default();
    for design in Design::ALL {
        let model = design.model(43);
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
        for layer in [0, 1].map(Layer::decoder) {
            hooks.edit(layer.self_attention().kv_latent(), |latent| {
                latent * f32::INFINITY
            });
            hooks.edit(layer.attention_output(), |output| output.zeros_like());
        }
        hooks.try_edit(Stack::Decoder.final_norm(), |_| {
            Err(Error::Generation("deliberate".into()))
        });
        let longer = DecodeInput::new(ints([[1, 2], [3, 4]]));
        let error = model
            .decode_with_hooks(longer, &mut state, &options, &mut hooks)
            .unwrap_err();
        assert!(matches!(error, Error::Intervention { .. }), "{error}");
        assert_eq!(state.lengths(), [2, 3]);
        let stale = state.layer_storage(1).unwrap().slice([1..2, 3..5]);
        let stale = host(stale);
        assert!(
            stale.iter().any(|number| !number.is_finite()),
            "the failed step wrote nothing"
        );
        assert_close(step(&mut state), expected, 2e-5, "after a failed step");
    }
}

/// Attention probabilities come from the options of a plain call or from hooks, not from both.
#[test]
fn hooked_calls_reject_the_attention_option() {
    let model = Design::Lite.model(45);
    let options = ForwardOptions {
        attentions: true,
        ..ForwardOptions::default()
    };
    let mut state = state_for(&model, 1, 4);
    let prompt = input(ints([[3, 17]]), None, None);
    let error = model
        .prefill_with_hooks(prompt, &mut state, &options, &mut Hooks::new())
        .unwrap_err();
    assert!(matches!(error, Error::BackendCapability(_)), "{error}");
    assert_eq!(state.lengths(), [0]);
}
