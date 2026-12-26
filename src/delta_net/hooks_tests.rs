//! Checks of the points of Gated DeltaNet against its equations, and of what edits do to it.

use burn::{
    backend::Flex,
    module::Module,
    tensor::{DType, Tensor, TensorData, backend::Backend},
};
use proptest::prelude::*;

use super::*;
use crate::{
    intervention::Layer,
    models::shared::{
        mixer_host::{Call, Cast, HostDeltaNet, Row, delta_net, states},
        test_support::{floats, halve_token, mask_from_rows, max_gap, register_failing_edit},
    },
    moe::host::Host,
};

/// CPU backend with F32 activations.
type TestBackend = Flex<f32, i32>;

/// Points of the layer that all mixers here stand for.
fn points() -> RecurrencePoints {
    Layer::decoder(0).recurrence()
}

/// Residual width 5, two key heads of width 3, and four value heads of width 2.
fn config() -> GatedDeltaNetConfig {
    GatedDeltaNetConfig {
        convolution_kernel: 3,
        prefill_chunk_size: 4,
        ..GatedDeltaNetConfig::new(5, 2, 4, 3, 2)
    }
}

/// Allocates the empty state of a mixer.
fn empty<B: Backend>(mixer: &GatedDeltaNet<B>, batch: usize) -> GatedDeltaNetState<B> {
    GatedDeltaNetState::zeros(&mixer.config(), batch, &Default::default()).unwrap()
}

/// Runs `body` in a pass that emits the points of the mixer.
fn scope<B: Backend, T>(
    mixer: &GatedDeltaNet<B>,
    hooks: &mut Hooks<'_, B>,
    body: impl FnOnce(&mut Hooks<'_, B>) -> Result<T>,
) -> T {
    hooks.run(mixer.activation_points(points()), body).unwrap()
}

/// Mixes one text from `state` with some hooks.
fn mix(
    mixer: &GatedDeltaNet<TestBackend>,
    text: Tensor<TestBackend, 3>,
    state: &mut GatedDeltaNetState<TestBackend>,
    mode: DeltaNetMode,
    hooks: &mut Hooks<'_, TestBackend>,
) -> Tensor<TestBackend, 3> {
    scope(mixer, hooks, |hooks| {
        mixer.forward_with_state_and_hooks(text, None, state, mode, points(), hooks)
    })
}

/// Checks a padded batch in one mode and returns the call for further checks.
fn with_call(
    mixer: &GatedDeltaNet<TestBackend>,
    valid: &[Vec<bool>],
    mode: DeltaNetMode,
    seed: u64,
    check: impl FnOnce(Call<'_>),
) {
    let input = states::<TestBackend>([valid.len(), valid[0].len(), mixer.hidden_size], seed);
    let mask = mask_from_rows(valid);
    let state = empty(mixer, valid.len());
    let host = HostDeltaNet::read(mixer);
    let plain = mixer.forward_with_state(input.clone(), Some(&mask), &mut state.clone(), mode);
    check(Call {
        points: mixer.activation_points(points()),
        rows: Row::of(&host, &Host::read(input.clone()), valid),
        plain: plain.unwrap().into_data(),
        run: &|hooks| {
            scope(mixer, hooks, |hooks| {
                let (input, mut state) = (input.clone(), state.clone());
                let mask = Some(&mask);
                mixer.forward_with_state_and_hooks(input, mask, &mut state, mode, points(), hooks)
            })
        },
    });
}

/// Every point follows its equation in both algorithms, whatever the padding.
#[test]
fn points_follow_the_equations() {
    let elements = 4 * 3 * 2;
    // The recurrence is faster for six tokens of such a small state, chunks for eighteen.
    assert!(prefers_recurrence(6, elements) && !prefers_recurrence(18, elements));
    // Eighteen chunks of one token take two blocks.
    assert!((CHUNKS_PER_BLOCK + 1..=2 * CHUNKS_PER_BLOCK).contains(&18));
    for (tokens, prefill_chunk_size) in [(6, 4), (18, 4), (18, 1)] {
        let config = GatedDeltaNetConfig {
            prefill_chunk_size,
            ..config()
        };
        let mixer = delta_net(config, 3);
        let row = |valid: &dyn Fn(usize) -> bool| (0..tokens).map(valid).collect::<Vec<_>>();
        let valid = [
            row(&|_| true),
            row(&|column| column >= 2),
            row(&|column| column < tokens - 1),
            row(&|column| column % 3 != 1),
            row(&|_| false),
        ];
        for mode in [DeltaNetMode::Recurrent, DeltaNetMode::ChunkedPrefill] {
            with_call(&mixer, &valid, mode, 5, |call| {
                call.assert_conforms(1e-5);
                call.assert_changes_matter(1e-3);
            });
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// The points of any mixer follow the equations for any padding and any chunk size.
    #[test]
    fn points_of_random_mixers_follow_the_equations(
        (key_heads, ratio) in (1_usize..4, 1_usize..4),
        (key_width, value_width) in (1_usize..5, 1_usize..4),
        (kernel, chunk) in (1_usize..5, 1_usize..8),
        valid in (1_usize..4, 1_usize..24).prop_flat_map(|(rows, tokens)| {
            prop::collection::vec(prop::collection::vec(prop::bool::weighted(0.8), tokens), rows)
        }),
        chunked in any::<bool>(),
        seed in 0_u64..1000,
    ) {
        // Dividing by `sqrt(|q|^2 + e)` magnifies the rounding of a short `q` by up to
        // `1 / sqrt(e)`: a thousand for the published `e = 1e-6`, and ten here.
        let config = GatedDeltaNetConfig {
            convolution_kernel: kernel,
            prefill_chunk_size: chunk,
            qk_l2_epsilon: 1e-2,
            normalization_epsilon: 1e-2,
            ..GatedDeltaNetConfig::new(4, key_heads, key_heads * ratio, key_width, value_width)
        };
        let mode = if chunked { DeltaNetMode::ChunkedPrefill } else { DeltaNetMode::Recurrent };
        with_call(&delta_net(config, seed), &valid, mode, seed, |call| call.assert_conforms(3e-5));
    }
}

/// A call that continues from a state shows its own tokens and what the state holds.
#[test]
fn points_continue_from_a_state() {
    let mixer = delta_net(config(), 8);
    let host = HostDeltaNet::read(&mixer);
    let text = states::<TestBackend>([1, 20, 5], 21);
    let rows = Host::read(text.clone());
    let token = |token: usize| rows.at(&[0, token]).iter().map(|&x| f64::from(x)).collect();
    for (start, mode) in [
        (1, DeltaNetMode::ChunkedPrefill),
        (7, DeltaNetMode::Recurrent),
        (19, DeltaNetMode::ChunkedPrefill),
    ] {
        let mut state = empty(&mixer, 1);
        let first = text.clone().narrow(1, 0, start);
        mixer
            .forward_with_state(first, None, &mut state, mode)
            .unwrap();
        let rest = text.clone().narrow(1, start, 20 - start);
        let run = |hooks: &mut Hooks<'_, TestBackend>| {
            mix(&mixer, rest.clone(), &mut state.clone(), mode, hooks)
        };
        let plain = mixer.forward_with_state(rest.clone(), None, &mut state.clone(), mode);
        Call {
            points: mixer.activation_points(points()),
            rows: vec![Row {
                mixer: &host,
                before: (0..start).map(token).collect(),
                columns: (start..20).map(|t| Some(token(t))).collect(),
            }],
            plain: plain.unwrap().into_data(),
            run: &run,
        }
        .assert_conforms(1e-5);
    }
}

/// An edit stays in the state, so later calls see it as one call over the whole text does.
#[test]
fn an_edit_reaches_later_calls() {
    let mixer = delta_net(config(), 9);
    let text = states::<TestBackend>([1, 17, 5], 4);
    for point in mixer.activation_points(points()) {
        let edited = |tokens: core::ops::Range<usize>, state: &mut GatedDeltaNetState<_>| {
            let mut hooks = Hooks::new();
            if tokens.contains(&3) {
                halve_token(&mut hooks, &point, 3);
            }
            let text = text.clone().slice([0..1, tokens]);
            mix(
                &mixer,
                text,
                state,
                DeltaNetMode::ChunkedPrefill,
                &mut hooks,
            )
        };
        let mut whole = empty(&mixer, 1);
        let expected = edited(0..17, &mut whole);
        let mut state = empty(&mixer, 1);
        let parts = [0..9, 9..10, 10..17].map(|tokens| edited(tokens, &mut state));
        let actual = Tensor::cat(parts.to_vec(), 1);
        assert!(max_gap(&floats(actual), &floats(expected)) < 2e-6);
        assert!(max_gap(&floats(state.recurrent), &floats(whole.recurrent)) < 1e-6);
        assert!(max_gap(&floats(state.convolution), &floats(whole.convolution)) < 1e-6);
    }
}

/// Snapshots hold what an edit leaves behind, and captures change none of their bits.
#[test]
fn snapshots_follow_edits() {
    let mixer = delta_net(config(), 10);
    let text = states::<TestBackend>([2, 6, 5], 14);
    let mask = mask_from_rows(&[vec![true; 6], [vec![false; 2], vec![true; 4]].concat()]);
    let run = |hooks: &mut Hooks<'_, TestBackend>| {
        let mut state = empty(&mixer, 2);
        let (output, snapshots) = scope(&mixer, hooks, |hooks| {
            let state = &mut state;
            let text = text.clone();
            mixer.forward_with_snapshots_and_hooks(text, Some(&mask), state, points(), hooks)
        });
        (output, snapshots, state)
    };
    let mut state = empty(&mixer, 2);
    let (plain, plain_snapshots) = mixer
        .forward_with_snapshots(text.clone(), Some(&mask), &mut state)
        .unwrap();
    let mut hooks = Hooks::new();
    for point in mixer.activation_points(points()) {
        hooks.capture_dynamic(point);
    }
    let (output, snapshots, _) = run(&mut hooks);
    assert_eq!(output.into_data(), plain.into_data());
    assert_eq!(
        snapshots.recurrent.into_data(),
        plain_snapshots.recurrent.into_data()
    );
    assert_eq!(
        snapshots.convolution.into_data(),
        plain_snapshots.convolution.into_data()
    );

    for point in mixer.activation_points(points()) {
        let mut hooks = Hooks::new();
        halve_token(&mut hooks, &point, 3);
        let (output, snapshots, last) = run(&mut hooks);
        let mut hooks = Hooks::new();
        halve_token(&mut hooks, &point, 3);
        let mut state = empty(&mixer, 2);
        let expected = scope(&mixer, &mut hooks, |hooks| {
            let (text, mask, state) = (text.clone(), Some(&mask), &mut state);
            let mode = DeltaNetMode::Recurrent;
            mixer.forward_with_state_and_hooks(text, mask, state, mode, points(), hooks)
        });
        assert_eq!(output.into_data(), expected.into_data(), "{}", point.name);
        assert_eq!(last.recurrent.to_data(), state.recurrent.into_data());
        let end = snapshots.recurrent.narrow(1, 5, 1).squeeze_dim::<4>(1);
        assert_eq!(end.into_data(), last.recurrent.into_data());
    }
}

/// An edit that fails at any point leaves the caller's state as it was.
#[test]
fn a_failing_edit_leaves_the_state() {
    let mixer = delta_net(config(), 11);
    let text = states::<TestBackend>([1, 4, 5], 1);
    let mut state = empty(&mixer, 1);
    mixer
        .forward_with_state(text.clone(), None, &mut state, DeltaNetMode::Recurrent)
        .unwrap();
    let before = [
        state.recurrent.clone().flatten::<1>(0, 3).into_data(),
        state.convolution.clone().flatten::<1>(0, 2).into_data(),
    ];
    for point in mixer.activation_points(points()) {
        let mut hooks = Hooks::new();
        register_failing_edit(&mut hooks, &point);
        let catalog = mixer.activation_points(points());
        let result = hooks.run(catalog, |hooks| {
            let mode = DeltaNetMode::ChunkedPrefill;
            let (text, state) = (text.clone(), &mut state);
            mixer.forward_with_state_and_hooks(text, None, state, mode, points(), hooks)
        });
        assert!(result.unwrap_err().to_string().contains(&point.name));
        let after = [
            state.recurrent.clone().flatten::<1>(0, 3).into_data(),
            state.convolution.clone().flatten::<1>(0, 2).into_data(),
        ];
        assert_eq!(after, before, "{}", point.name);
    }
}

/// Half-precision activations keep their type at every point, and captures keep every bit.
#[test]
fn points_have_the_type_of_the_computation() {
    let mixer = delta_net::<TestBackend>(config(), 12);
    for dtype in [DType::F16, DType::BF16] {
        let mixer = mixer.clone().map(&mut Cast(dtype));
        let text = states::<TestBackend>([1, 9, 5], 2).cast(dtype);
        let plain = mixer.forward(text.clone(), None).unwrap();
        assert_eq!(plain.dtype(), dtype);
        let mut hooks = Hooks::new();
        let captures = mixer
            .activation_points(points())
            .into_iter()
            .map(|point| (point.name.clone(), hooks.capture_dynamic(point)))
            .collect::<Vec<_>>();
        let output = scope(&mixer, &mut hooks, |hooks| {
            mixer.forward_with_hooks(text, None, points(), hooks)
        });
        assert_eq!(output.into_data(), plain.into_data());
        for (name, capture) in captures {
            // The rule itself computes in F32; its read-out returns to the activation type.
            let expected = match name.rsplit('.').next().unwrap() {
                "head_output" => dtype,
                _ => DType::F32,
            };
            let values = hooks.get_dynamic(&capture).unwrap().values;
            assert_eq!(values.dtype(), expected, "{name}");
        }
    }
}

/// Leaves out one token of `[1, token, channel]` states.
fn without(text: &Tensor<TestBackend, 3>, token: usize) -> Tensor<TestBackend, 3> {
    let tokens = text.dims()[1];
    let parts = [0..token, token + 1..tokens].map(|part| text.clone().slice([0..1, part]));
    let parts = parts.into_iter().filter(|part| part.dims()[1] > 0);
    Tensor::cat(parts.collect(), 1)
}

/// `write_strength = 0` keeps a token out of the state, which it still lets decay.
///
/// Without a convolution, tokens meet in the state alone. If the decay of the token is
/// also one, every other token is mixed as in the text without it. Otherwise the text
/// without it lacks one step of forgetting, which the next token can make up for.
#[test]
fn zero_strength_keeps_a_token_out() {
    let alone = GatedDeltaNetConfig {
        convolution_kernel: 1,
        ..config()
    };
    for (kernel, config) in [(1, alone), (3, config())] {
        let mixer = delta_net(config, 13);
        let text = states::<TestBackend>([1, 19, 5], 33);
        for mode in [DeltaNetMode::Recurrent, DeltaNetMode::ChunkedPrefill] {
            let run = |text: Tensor<TestBackend, 3>, hooks: &mut Hooks<'_, TestBackend>| {
                mix(&mixer, text, &mut empty(&mixer, 1), mode, hooks)
            };
            let mut hooks = Hooks::new();
            let decays = hooks.capture(points().decay());
            run(text.clone(), &mut hooks);
            let decays = hooks.get(&decays).unwrap();
            for token in [0, 5, 17] {
                let shorter = without(&text, token);
                let expected = run(shorter.clone(), &mut Hooks::new());

                let mut hooks = Hooks::new();
                hooks.edit(points().write_strength().token(token), |b| b.zeros_like());
                let forgetting = run(text.clone(), &mut hooks);
                hooks.edit(points().decay().token(token), |d| d.ones_like());
                let removed = run(text.clone(), &mut hooks);
                let gap = max_gap(&floats(without(&removed, token)), &floats(expected.clone()));
                if kernel > 1 {
                    // The token still reaches its neighbours through the convolution.
                    assert!(gap > 1e-3, "{gap}");
                    continue;
                }
                assert!(gap < 2e-6, "token {token}, {mode:?}: {gap}");

                let own = decays.clone().narrow(2, token, 1);
                let mut hooks = Hooks::new();
                hooks.edit(points().decay().token(token), move |d| d * own.clone());
                let expected = run(shorter, &mut hooks);
                let gap = max_gap(&floats(without(&forgetting, token)), &floats(expected));
                assert!(gap < 2e-6, "token {token}, {mode:?}: {gap}");
            }
        }
    }
}

/// `decay = 1` stops forgetting: the mixer behaves as one whose decay rate is zero.
#[test]
fn unit_decay_stops_forgetting() {
    let mixer = delta_net::<TestBackend>(config(), 15);
    let mut lasting = mixer.clone();
    lasting.a_log = lasting.a_log.map(|rate| rate.full_like(f32::NEG_INFINITY));
    let text = states::<TestBackend>([1, 19, 5], 34);
    for mode in [DeltaNetMode::Recurrent, DeltaNetMode::ChunkedPrefill] {
        let mut hooks = Hooks::new();
        hooks.edit(points().decay(), |decay| decay.ones_like());
        let edited = mix(
            &mixer,
            text.clone(),
            &mut empty(&mixer, 1),
            mode,
            &mut hooks,
        );
        let expected = lasting.forward_with_state(text.clone(), None, &mut empty(&mixer, 1), mode);
        let expected = expected.unwrap();
        assert!(max_gap(&floats(edited), &floats(expected.clone())) < 2e-6);
        let plain = mixer.forward(text.clone(), None).unwrap();
        assert!(max_gap(&floats(plain), &floats(expected)) > 1e-3);
    }
}

/// `decay = 0` cuts everything before the token: the rest starts from an empty matrix.
///
/// Only the convolution still reads the tokens before, so its history stays.
#[test]
fn zero_decay_cuts_what_came_before() {
    let mixer = delta_net::<TestBackend>(config(), 16);
    let text = states::<TestBackend>([1, 19, 5], 35);
    for mode in [DeltaNetMode::Recurrent, DeltaNetMode::ChunkedPrefill] {
        let plain = mixer.forward(text.clone(), None).unwrap();
        for cut in [1, 4, 6, 18] {
            let mut hooks = Hooks::new();
            hooks.edit(points().decay().token(cut), |decay| decay.zeros_like());
            let edited = mix(
                &mixer,
                text.clone(),
                &mut empty(&mixer, 1),
                mode,
                &mut hooks,
            );

            let mut state = empty(&mixer, 1);
            let before = text.clone().narrow(1, 0, cut);
            let before = mixer.forward_with_state(before, None, &mut state, mode);
            state.recurrent = state.recurrent.zeros_like();
            let rest = text.clone().narrow(1, cut, 19 - cut);
            let rest = mixer.forward_with_state(rest, None, &mut state, mode);
            let expected = Tensor::cat(vec![before.unwrap(), rest.unwrap()], 1);
            let gap = max_gap(&floats(edited), &floats(expected.clone()));
            assert!(gap < 2e-6, "cut {cut}, {mode:?}: {gap}");
            assert!(max_gap(&floats(plain.clone()), &floats(expected)) > 1e-3);
        }
    }
}

/// Gradients at every point are the slopes of the equations, also where a decay is zero.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_follow_the_equations() {
    use crate::models::shared::mixer_host::{Ad, assert_gradients_conform};
    let mixer = delta_net::<Ad>(config(), 17);
    let host = HostDeltaNet::read(&mixer);
    let valid = [vec![true; 15], [vec![false; 2], vec![true; 13]].concat()];
    let text = states::<Ad>([2, 15, 5], 36);
    let mask = TokenMask::new(crate::architecture::bool_tensor_from_values(
        valid.concat(),
        [2, 15],
        &text.device(),
    ));
    let rows = Row::of(&host, &Host::read(text.clone()), &valid);
    for (cut, mode) in [
        (None, DeltaNetMode::Recurrent),
        (None, DeltaNetMode::ChunkedPrefill),
        (Some(6), DeltaNetMode::Recurrent),
        (Some(6), DeltaNetMode::ChunkedPrefill),
    ] {
        let run = |hooks: &mut Hooks<'_, Ad>| {
            let mut state = empty(&mixer, 2);
            scope(&mixer, hooks, |hooks| {
                let (text, mask, state) = (text.clone(), Some(&mask), &mut state);
                mixer.forward_with_state_and_hooks(text, mask, state, mode, points(), hooks)
            })
        };
        assert_gradients_conform(&mixer.activation_points(points()), &rows, cut, &run, 1e-4);
    }
}

/// Points have the documented extents, and a zero gate silences a token.
#[test]
fn a_closed_gate_silences_the_mixer() {
    let mixer = delta_net::<TestBackend>(config(), 18);
    let text = states::<TestBackend>([2, 3, 5], 37);
    let mut hooks = Hooks::new();
    let query = hooks.capture(points().query());
    let value = hooks.capture(points().value());
    let decay = hooks.capture(points().decay());
    hooks.edit(points().output_gate().token(1), |gate| gate.zeros_like());
    let output = scope(&mixer, &mut hooks, |hooks| {
        mixer.forward_with_hooks(text, None, points(), hooks)
    });
    assert_eq!(hooks.get(&query).unwrap().dims(), [2, 4, 3, 3]);
    assert_eq!(hooks.get(&value).unwrap().dims(), [2, 4, 3, 2]);
    assert_eq!(hooks.get(&decay).unwrap().dims(), [2, 4, 3]);
    let silent = output.narrow(1, 1, 1);
    assert_eq!(silent.into_data(), TensorData::zeros::<f32, _>([2, 1, 5]));
}
