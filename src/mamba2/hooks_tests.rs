//! Checks of the points of Mamba-2 against its equations, and of what edits do to it.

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
        mixer_host::{Call, Cast, HostMamba2, Row, mamba2, states},
        test_support::{
            assert_edit_failures_propagate, floats, halve_token, mask_from_rows, max_gap,
        },
    },
    moe::host::Host,
};

/// CPU backend with F32 activations.
type TestBackend = Flex<f32, i32>;

/// Both execution modes.
const MODES: [Mamba2Mode; 2] = [Mamba2Mode::Recurrent, Mamba2Mode::ChunkedPrefill];

/// Points of the layer that all mixers here stand for.
fn points() -> RecurrencePoints {
    Layer::decoder(0).recurrence()
}

/// Residual width 5 and four heads of width 3 with two state coordinates each, in two groups.
///
/// Steps are clamped in chunks alone, so the two modes compute different numbers.
fn config() -> Mamba2Config {
    let limits = TimeStepLimits {
        lower: 0.4,
        upper: Some(1.2),
    };
    Mamba2Config {
        hidden_size: 5,
        num_heads: 4,
        head_dim: 3,
        state_size: 2,
        groups: 2,
        convolution_kernel: 3,
        chunk_size: 4,
        time_step_clamp: TimeStepClamp::chunked_only(limits),
        normalization_epsilon: 1e-5,
        projection_bias: false,
        convolution_bias: true,
    }
}

/// Allocates the empty state of a mixer.
fn empty<B: Backend>(mixer: &Mamba2<B>, batch: usize) -> Mamba2State<B> {
    Mamba2State::zeros(&mixer.config(), batch, DType::F32, &Default::default()).unwrap()
}

/// Runs `body` in a pass that emits the points of the mixer.
fn scope<B: Backend, T>(
    mixer: &Mamba2<B>,
    hooks: &mut Hooks<'_, B>,
    body: impl FnOnce(&mut Hooks<'_, B>) -> Result<T>,
) -> T {
    hooks.run(mixer.activation_points(points()), body).unwrap()
}

/// Mixes one text from `state` with some hooks.
fn mix(
    mixer: &Mamba2<TestBackend>,
    text: Tensor<TestBackend, 3>,
    state: &Mamba2State<TestBackend>,
    mode: Mamba2Mode,
    hooks: &mut Hooks<'_, TestBackend>,
) -> (Tensor<TestBackend, 3>, Mamba2State<TestBackend>) {
    scope(mixer, hooks, |hooks| {
        mixer.forward_with_state_and_hooks(text, None, state, mode, points(), hooks)
    })
}

/// Checks a batch padded on the left or right in one mode.
fn with_call(
    mixer: &Mamba2<TestBackend>,
    valid: &[Vec<bool>],
    mode: Mamba2Mode,
    seed: u64,
    check: impl FnOnce(Call<'_>),
) {
    let input = states::<TestBackend>([valid.len(), valid[0].len(), mixer.hidden_size], seed);
    let mask = mask_from_rows(valid);
    let host = HostMamba2::read(mixer, mode);
    let plain = mixer.forward(input.clone(), Some(&mask), mode).unwrap();
    check(Call {
        points: mixer.activation_points(points()),
        rows: Row::of(&host, &Host::read(input.clone()), valid),
        plain: plain.into_data(),
        run: &|hooks| {
            scope(mixer, hooks, |hooks| {
                mixer.forward_with_hooks(input.clone(), Some(&mask), mode, points(), hooks)
            })
        },
    });
}

/// Every point follows its equation in both modes, for texts padded on either side.
#[test]
fn points_follow_the_equations() {
    let mixer = mamba2(&config(), 3);
    for tokens in [3, 4, 11] {
        let row = |valid: &dyn Fn(usize) -> bool| (0..tokens).map(valid).collect::<Vec<_>>();
        let valid = [
            row(&|_| true),
            row(&|column| column >= 1),
            row(&|column| column < tokens - 1),
            row(&|_| false),
        ];
        for mode in MODES {
            with_call(&mixer, &valid, mode, 5, |call| {
                call.assert_conforms(1e-5);
                call.assert_changes_matter(1e-3);
            });
        }
    }
}

/// Numbers that select a random mixer: heads per group, groups, widths, and the state's.
fn sizes() -> impl Strategy<Value = Mamba2Config> {
    let clamp = prop_oneof![
        Just(TimeStepClamp::unclamped()),
        Just(TimeStepClamp::chunked_only(TimeStepLimits::at_least(0.6))),
        Just(TimeStepClamp::both(TimeStepLimits {
            lower: 0.5,
            upper: Some(0.9),
        })),
    ];
    (
        (1_usize..4, 1_usize..4),
        (1_usize..4, 1_usize..4),
        (2_usize..5, 1_usize..8),
        clamp,
        any::<bool>(),
    )
        .prop_map(
            |((ratio, groups), (head, state), (kernel, chunk), clamp, bias)| Mamba2Config {
                hidden_size: 4,
                num_heads: ratio * groups,
                head_dim: head,
                state_size: state,
                groups,
                convolution_kernel: kernel,
                chunk_size: chunk,
                time_step_clamp: clamp,
                // The norm magnifies the rounding of a short group by up to `1 / sqrt(e)`:
                // 316 for the published `e = 1e-5`, and ten here.
                normalization_epsilon: 1e-2,
                convolution_bias: bias,
                ..config()
            },
        )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// The points of any mixer follow the equations for any chunk size and texts of any length.
    #[test]
    fn points_of_random_mixers_follow_the_equations(
        config in sizes(),
        (lengths, columns) in (1_usize..20).prop_flat_map(|columns| {
            (prop::collection::vec((0..columns + 1, any::<bool>()), 1..4), Just(columns))
        }),
        chunked in any::<bool>(),
        seed in 0_u64..1000,
    ) {
        let row = |&(length, left): &(usize, bool)| {
            let padding = vec![false; columns - length];
            let text = vec![true; length];
            if left { [padding, text].concat() } else { [text, padding].concat() }
        };
        let valid = lengths.iter().map(row).collect::<Vec<_>>();
        let mode = MODES[usize::from(chunked)];
        with_call(&mamba2(&config, seed), &valid, mode, seed, |call| call.assert_conforms(3e-5));
    }
}

/// Projections with a bias change nothing about the points of texts padded on the right.
#[test]
fn points_follow_the_equations_with_biases() {
    let config = Mamba2Config {
        projection_bias: true,
        ..config()
    };
    let valid = [vec![true; 7], [vec![true; 5], vec![false; 2]].concat()];
    for mode in MODES {
        with_call(&mamba2(&config, 4), &valid, mode, 6, |call| {
            call.assert_conforms(1e-5)
        });
    }
}

/// Reads the first tokens of a row as F64 vectors.
fn tokens(text: &Tensor<TestBackend, 3>, row: usize, count: usize) -> Vec<Vec<f64>> {
    let text = Host::read(text.clone());
    let token = |token| {
        text.at(&[row, token])
            .iter()
            .map(|&x| f64::from(x))
            .collect()
    };
    (0..count).map(token).collect()
}

/// Rows of one batch may differ in mode and length and continue from states of their own.
///
/// Every point is emitted once for the whole batch.
#[test]
fn rows_in_different_modes_share_the_points() {
    let mixer = mamba2::<TestBackend>(&config(), 6);
    let text = states::<TestBackend>([5, 6, 5], 8);
    let row = |mode, tokens| Mamba2Row { mode, tokens };
    let [recurrent, chunked] = MODES;
    let all = [
        row(chunked, 6),
        row(recurrent, 1),
        row(chunked, 0),
        row(recurrent, 6),
        row(chunked, 5),
    ];
    let hosts = MODES.map(|mode| HostMamba2::read(&mixer, mode));
    let before = states::<TestBackend>([5, 2, 5], 7);
    let prompts = all.map(|row| Mamba2Row { tokens: 2, ..row });
    let (_, state) = mixer
        .forward_rows(before.clone(), &prompts, &empty(&mixer, 5))
        .unwrap();
    for part in [0..5, 1..2, 3..5] {
        let rows = &all[part.clone()];
        let part = [part];
        let state = Mamba2State {
            recurrent: state.recurrent.clone().slice(part.clone()),
            convolution: state.convolution.clone().slice(part.clone()),
        };
        let input = text.clone().slice(part.clone());
        let before = before.clone().slice(part);
        let content = rows.iter().enumerate().map(|(index, row)| {
            let own = tokens(&input, index, row.tokens).into_iter().map(Some);
            Row {
                mixer: &hosts[usize::from(row.mode == chunked)],
                before: tokens(&before, index, 2),
                columns: own.chain(vec![None; 6 - row.tokens]).collect(),
            }
        });
        let (plain, plain_state) = mixer.forward_rows(input.clone(), rows, &state).unwrap();
        let run = |hooks: &mut Hooks<'_, TestBackend>| {
            let (output, next) = scope(&mixer, hooks, |hooks| {
                mixer.forward_rows_with_hooks(input.clone(), rows, &state, points(), hooks)
            });
            assert_eq!(
                next.convolution.into_data(),
                plain_state.convolution.to_data()
            );
            output
        };
        Call {
            points: mixer.activation_points(points()),
            rows: content.collect(),
            plain: plain.into_data(),
            run: &run,
        }
        .assert_conforms(1e-5);
    }
}

/// An edit stays in the state, so later calls see it as one call over the whole text does.
#[test]
fn an_edit_reaches_later_calls() {
    let mixer = mamba2::<TestBackend>(&config(), 9);
    let text = states::<TestBackend>([1, 17, 5], 4);
    let mode = Mamba2Mode::ChunkedPrefill;
    for point in mixer.activation_points(points()) {
        let edited = |tokens: core::ops::Range<usize>, state: &Mamba2State<TestBackend>| {
            let mut hooks = Hooks::new();
            if tokens.contains(&3) {
                halve_token(&mut hooks, &point, 3);
            }
            let text = text.clone().slice([0..1, tokens]);
            mix(&mixer, text, state, mode, &mut hooks)
        };
        let (expected, whole) = edited(0..17, &empty(&mixer, 1));
        let mut state = empty(&mixer, 1);
        let parts = [0..9, 9..10, 10..17].map(|tokens| {
            let (output, next) = edited(tokens, &state);
            state = next;
            output
        });
        let actual = Tensor::cat(parts.to_vec(), 1);
        assert!(max_gap(&floats(actual), &floats(expected)) < 2e-6);
        assert!(max_gap(&floats(state.recurrent), &floats(whole.recurrent)) < 1e-6);
        assert!(max_gap(&floats(state.convolution), &floats(whole.convolution)) < 1e-6);
    }
}

/// Snapshots hold what an edit leaves behind, and captures change none of their bits.
#[test]
fn snapshots_follow_edits() {
    let mixer = mamba2::<TestBackend>(&config(), 10);
    let text = states::<TestBackend>([2, 6, 5], 14);
    let counts = [6, 4];
    let rows = counts.map(|tokens| Mamba2Row {
        mode: Mamba2Mode::Recurrent,
        tokens,
    });
    let state = empty(&mixer, 2);
    let run = |hooks: &mut Hooks<'_, TestBackend>| {
        scope(&mixer, hooks, |hooks| {
            let text = text.clone();
            mixer.forward_rows_with_snapshots_and_hooks(text, &counts, &state, points(), hooks)
        })
    };
    let (plain, plain_snapshots) = mixer
        .forward_rows_with_snapshots(text.clone(), &counts, &state)
        .unwrap();
    let mut hooks = Hooks::new();
    for point in mixer.activation_points(points()) {
        hooks.capture_dynamic(point);
    }
    let (output, snapshots) = run(&mut hooks);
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
        let (output, snapshots) = run(&mut hooks);
        let mut hooks = Hooks::new();
        halve_token(&mut hooks, &point, 3);
        let (expected, last) = scope(&mixer, &mut hooks, |hooks| {
            mixer.forward_rows_with_hooks(text.clone(), &rows, &state, points(), hooks)
        });
        assert_eq!(output.into_data(), expected.into_data(), "{}", point.name);
        for (row, tokens) in counts.into_iter().enumerate() {
            let end = [row..row + 1, tokens - 1..tokens];
            let end = snapshots.recurrent.clone().slice(end).squeeze_dim::<4>(1);
            let last = last.recurrent.clone().narrow(0, row, 1);
            assert_eq!(end.into_data(), last.into_data(), "{}", point.name);
        }
    }
}

/// An edit that fails at any point fails the call with its error.
#[test]
fn a_failing_edit_fails_the_call() {
    let mixer = mamba2::<TestBackend>(&config(), 11);
    let text = states::<TestBackend>([1, 4, 5], 1);
    let catalog = mixer.activation_points(points());
    for mode in MODES {
        assert_edit_failures_propagate(&catalog, |hooks| {
            hooks.run(catalog.clone(), |hooks| {
                mixer.forward_with_hooks(text.clone(), None, mode, points(), hooks)
            })
        });
    }
}

/// Half-precision activations keep their type at every point, and captures keep every bit.
#[test]
fn points_have_the_type_of_the_computation() {
    let mixer = mamba2::<TestBackend>(&config(), 12);
    for dtype in [DType::F16, DType::BF16] {
        let mixer = mixer.clone().map(&mut Cast(dtype));
        let text = states::<TestBackend>([1, 9, 5], 2).cast(dtype);
        for mode in MODES {
            let plain = mixer.forward(text.clone(), None, mode).unwrap();
            assert_eq!(plain.dtype(), dtype);
            let mut hooks = Hooks::new();
            let catalog = mixer.activation_points(points()).into_iter();
            let captures = catalog.map(|point| (point.name.clone(), hooks.capture_dynamic(point)));
            let captures = captures.collect::<Vec<_>>();
            let output = scope(&mixer, &mut hooks, |hooks| {
                mixer.forward_with_hooks(text.clone(), None, mode, points(), hooks)
            });
            assert_eq!(output.into_data(), plain.into_data());
            for (name, capture) in captures {
                // The scan computes in F32 what it takes in the activation type.
                let expected = match name.rsplit('.').next().unwrap() {
                    "decay" | "head_output" | "output_gate" => DType::F32,
                    _ => dtype,
                };
                let values = hooks.get_dynamic(&capture).unwrap().values;
                assert_eq!(values.dtype(), expected, "{name}, {mode:?}");
            }
        }
    }
}

/// A mixer whose convolution reads the current token alone, so tokens meet only in the state.
fn without_convolution(seed: u64) -> Mamba2<TestBackend> {
    let mut mixer = mamba2::<TestBackend>(&config(), seed);
    mixer.conv1d.weight = mixer.conv1d.weight.map(|taps| {
        let [channels, one, width] = taps.dims();
        let last = taps.clone().slice([0..channels, 0..one, width - 1..width]);
        taps.zeros_like()
            .slice_assign([0..channels, 0..one, width - 1..width], last)
    });
    mixer
}

/// Leaves out one token of `[1, token, channel]` states.
fn without(text: &Tensor<TestBackend, 3>, token: usize) -> Tensor<TestBackend, 3> {
    let tokens = text.dims()[1];
    let parts = [0..token, token + 1..tokens].map(|part| text.clone().slice([0..1, part]));
    let parts = parts.into_iter().filter(|part| part.dims()[1] > 0);
    Tensor::cat(parts.collect(), 1)
}

/// `time_step = 0` keeps a token out of the state and lets nothing decay.
///
/// Without a convolution every other token is then mixed as in the text without it. A zero
/// `value` or `write` alone keeps the token out as well, but the state still decays: the text
/// without the token lacks one step of forgetting, which the next token can make up for.
#[test]
fn a_zero_step_keeps_a_token_out() {
    let text = states::<TestBackend>([1, 19, 5], 33);
    let mixer = without_convolution(13);
    let usual = mamba2::<TestBackend>(&config(), 13);
    for mode in MODES {
        let run = |mixer, text: Tensor<TestBackend, 3>, hooks: &mut Hooks<'_, TestBackend>| {
            mix(mixer, text, &empty(mixer, 1), mode, hooks).0
        };
        let mut hooks = Hooks::new();
        let decays = hooks.capture(points().decay());
        run(&mixer, text.clone(), &mut hooks);
        let decays = hooks.get(&decays).unwrap();
        for token in [0, 5, 17] {
            let shorter = without(&text, token);
            let expected = run(&mixer, shorter.clone(), &mut Hooks::new());
            let mut hooks = Hooks::new();
            hooks.edit(points().time_step().token(token), |step| step.zeros_like());
            let removed = run(&mixer, text.clone(), &mut hooks);
            let gap = max_gap(&floats(without(&removed, token)), &floats(expected.clone()));
            assert!(gap < 2e-6, "token {token}, {mode:?}: {gap}");

            // The write and the decay taken apart: the same as a zero step.
            let mut hooks = Hooks::new();
            hooks.edit(points().write().token(token), |write| write.zeros_like());
            let forgetting = run(&mixer, text.clone(), &mut hooks);
            hooks.edit(points().decay().token(token), |decay| decay.ones_like());
            let removed = run(&mixer, text.clone(), &mut hooks);
            let gap = max_gap(&floats(without(&removed, token)), &floats(expected));
            assert!(gap < 2e-6, "token {token}, {mode:?}: {gap}");

            let own = decays.clone().narrow(2, token, 1);
            let mut hooks = Hooks::new();
            hooks.edit(points().decay().token(token), move |d| d * own.clone());
            let expected = run(&mixer, shorter.clone(), &mut hooks);
            let gap = max_gap(&floats(without(&forgetting, token)), &floats(expected));
            assert!(gap < 2e-6, "token {token}, {mode:?}: {gap}");

            // With its convolution the token still reaches its neighbours.
            let mut hooks = Hooks::new();
            hooks.edit(points().time_step().token(token), |step| step.zeros_like());
            let removed = without(&run(&usual, text.clone(), &mut hooks), token);
            let expected = run(&usual, shorter, &mut Hooks::new());
            assert!(max_gap(&floats(removed), &floats(expected)) > 1e-3);
        }
    }
}

/// `decay = 1` stops forgetting: the mixer behaves as one whose rates `A` are zero.
#[test]
fn unit_decay_stops_forgetting() {
    let mixer = mamba2::<TestBackend>(&config(), 15);
    let mut lasting = mixer.clone();
    lasting.a_log = lasting.a_log.map(|rate| rate.full_like(f32::NEG_INFINITY));
    let text = states::<TestBackend>([1, 19, 5], 34);
    for mode in MODES {
        let mut hooks = Hooks::new();
        hooks.edit(points().decay(), |decay| decay.ones_like());
        let (edited, _) = mix(&mixer, text.clone(), &empty(&mixer, 1), mode, &mut hooks);
        let expected = lasting.forward(text.clone(), None, mode).unwrap();
        assert!(max_gap(&floats(edited), &floats(expected.clone())) < 2e-6);
        let plain = mixer.forward(text.clone(), None, mode).unwrap();
        assert!(max_gap(&floats(plain), &floats(expected)) > 1e-3);
    }
}

/// `decay = 0` cuts everything before the token: the rest starts from an empty matrix.
///
/// Only the convolution still reads the tokens before, so its history stays.
#[test]
fn zero_decay_cuts_what_came_before() {
    let mixer = mamba2::<TestBackend>(&config(), 16);
    let text = states::<TestBackend>([1, 19, 5], 35);
    for mode in MODES {
        let plain = mixer.forward(text.clone(), None, mode).unwrap();
        for cut in [1, 4, 6, 18] {
            let mut hooks = Hooks::new();
            hooks.edit(points().decay().token(cut), |decay| decay.zeros_like());
            let (edited, _) = mix(&mixer, text.clone(), &empty(&mixer, 1), mode, &mut hooks);

            let before = text.clone().narrow(1, 0, cut);
            let (before, mut state) = mixer
                .forward_with_state(before, None, &empty(&mixer, 1), mode)
                .unwrap();
            state.recurrent = state.recurrent.zeros_like();
            let rest = text.clone().narrow(1, cut, 19 - cut);
            let (rest, _) = mixer.forward_with_state(rest, None, &state, mode).unwrap();
            let expected = Tensor::cat(vec![before, rest], 1);
            let gap = max_gap(&floats(edited), &floats(expected.clone()));
            assert!(gap < 2e-6, "cut {cut}, {mode:?}: {gap}");
            assert!(max_gap(&floats(plain.clone()), &floats(expected)) > 1e-3);
        }
    }
}

/// Gradients at every point are the slopes of the equations, also where a decay is zero or where
/// every chunk has one token.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_follow_the_equations() {
    use crate::models::shared::mixer_host::{Ad, assert_gradients_conform};
    let valid = [vec![true; 10], [vec![false; 2], vec![true; 8]].concat()];
    let text = states::<Ad>([2, 10, 5], 36);
    let mask = TokenMask::new(crate::architecture::bool_tensor_from_values(
        valid.concat(),
        [2, 10],
        &text.device(),
    ));
    let one_token = Mamba2Config {
        chunk_size: 1,
        ..config()
    };
    for (config, mode) in [
        (config(), Mamba2Mode::Recurrent),
        (config(), Mamba2Mode::ChunkedPrefill),
        (one_token, Mamba2Mode::ChunkedPrefill),
    ] {
        let mixer = mamba2::<Ad>(&config, 17);
        let host = HostMamba2::read(&mixer, mode);
        let rows = Row::of(&host, &Host::read(text.clone()), &valid);
        for cut in [None, Some(6)] {
            let run = |hooks: &mut Hooks<'_, Ad>| {
                scope(&mixer, hooks, |hooks| {
                    let (text, mask) = (text.clone(), Some(&mask));
                    mixer.forward_with_hooks(text, mask, mode, points(), hooks)
                })
            };
            assert_gradients_conform(&mixer.activation_points(points()), &rows, cut, &run, 1e-4);
        }
    }
}

/// Points have the documented extents, and a zero gate silences a token.
#[test]
fn a_closed_gate_silences_the_mixer() {
    let mixer = mamba2::<TestBackend>(&config(), 18);
    let text = states::<TestBackend>([2, 3, 5], 37);
    let mut hooks = Hooks::new();
    let value = hooks.capture(points().value());
    let write = hooks.capture(points().write());
    let step = hooks.capture(points().time_step());
    hooks.edit(points().output_gate().token(1), |gate| gate.zeros_like());
    let output = scope(&mixer, &mut hooks, |hooks| {
        mixer.forward_with_hooks(text, None, Mamba2Mode::ChunkedPrefill, points(), hooks)
    });
    assert_eq!(hooks.get(&value).unwrap().dims(), [2, 4, 3, 3]);
    // One vector per group of heads.
    assert_eq!(hooks.get(&write).unwrap().dims(), [2, 2, 3, 2]);
    assert_eq!(hooks.get(&step).unwrap().dims(), [2, 4, 3]);
    let silent = output.narrow(1, 1, 1);
    assert_eq!(silent.into_data(), TensorData::zeros::<f32, _>([2, 1, 5]));
}
