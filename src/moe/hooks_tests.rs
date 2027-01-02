//! Checks of the points of routing and experts on single sparse layers.
//!
//! Expected values come from the host oracle of [`super::super::host`]. Whole models are
//! checked by `crate::models::shared::expert_conformance`.

use std::cell::{Cell, RefCell};

use burn::{
    backend::Flex,
    module::Param,
    tensor::{Bool, DType, IndexingUpdateOp, Int, Tensor, TensorData, backend::Backend},
};
use proptest::prelude::*;

use super::*;
use crate::{
    architecture::Activation,
    feed_forward::{ClampedSwiGlu, DenseFeedForwardConfig},
    intervention::{Axis, Padding},
    models::shared::test_support::{
        deterministic_parameters, floats, halve_token, mask_from_rows, max_gap,
    },
    moe::{
        RoutedExpertPrecision, RoutedWeightingPrecision, SparseMoe, SparseMoeConfig,
        dispatch_routed_experts_in_blocks,
        experts::{DenseExperts, GatedExperts},
        host::{
            Host, HostExpert, HostGroups, HostRouter, HostScoring, LayerValues, SparseLayer,
            assert_close,
        },
        router::{
            ExpertSelection, GroupLimitedSelection, GroupScore, PrunedExpertScore, RouterScoring,
            ScoringOrder,
        },
    },
    projection::{Projection, rows::RowMap},
};

/// CPU backend with F32 activations.
type TestBackend = Flex<f32, i32>;

/// The layer that names all points.
const LAYER: Layer = Layer::decoder(4);

/// Largest accepted difference from the F64 oracle, relative above one.
const TOLERANCE: f64 = 2e-6;

/// Runs a sparse network between its input and its output point.
fn run<B: Backend>(
    moe: &SparseMoe<B>,
    unit: Option<&ClampedSwiGlu>,
    input: &Tensor<B, 3>,
    mask: Option<&TokenMask<B>>,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, 3>> {
    let mut points = vec![LAYER.mlp_input().info()];
    points.extend(moe.activation_points(LAYER));
    points.push(LAYER.mlp_output().info());
    hooks.run(points, |hooks| {
        let input = hooks.apply(LAYER.mlp_input(), input.clone())?;
        let [batch, tokens, _] = input.dims();
        let mut sparse = MoeHooks::new(hooks, LAYER, [batch, tokens], mask)?;
        let output = moe.forward_with_unit(input, unit, Some(&mut sparse))?;
        hooks.apply(LAYER.mlp_output(), output.hidden_state)
    })
}

/// Returns `[batch, tokens, width]` states between -2 and 2.
fn states<B: Backend>(shape: [usize; 3]) -> Tensor<B, 3> {
    let values = (0..shape.iter().product()).map(|index: usize| 2.0 * (1.7 * index as f32).sin());
    let data = TensorData::new(values.collect::<Vec<_>>(), shape);
    Tensor::from_data(data, &Default::default())
}

/// Draws the parameters of a sparse layer.
fn sparse<B: Backend>(config: &SparseMoeConfig, seed: u64) -> SparseMoe<B> {
    deterministic_parameters(config.init::<B>(&Default::default()).unwrap(), seed)
}

/// Runs a layer once with nothing registered and once with all captures.
///
/// Every bit of the output must agree. Returns what the captures saw.
fn capture<B: Backend>(
    moe: &SparseMoe<B>,
    unit: Option<&ClampedSwiGlu>,
    input: &Tensor<B, 3>,
    mask: Option<&TokenMask<B>>,
    oracle: &SparseLayer,
) -> LayerValues {
    let plain = moe.forward_with_unit(input.clone(), unit, None).unwrap();
    let mut hooks = Hooks::new();
    let captures = oracle.capture(&mut hooks);
    let output = run(moe, unit, input, mask, &mut hooks).unwrap();
    assert_eq!(output.into_data(), plain.hidden_state.into_data());
    captures.read(&hooks)
}

/// The clamped unit of gpt-oss with a bound that the test states reach.
fn unit() -> ClampedSwiGlu {
    ClampedSwiGlu::new(1.0)
        .with_alpha(1.702)
        .with_up_offset(1.0)
}

/// Every routing rule and kind of expert shows what its equations say, and zero at padding.
#[test]
fn every_point_follows_its_equation() {
    let valid = [
        vec![false, false, true, true, true],
        vec![true, true, true, true, false],
    ];
    let mask = mask_from_rows(&valid);
    let input = states::<TestBackend>([2, 5, 6]);

    // Qwen3-MoE's rule, with shared experts behind a gate.
    let mut config = SparseMoeConfig::new(6, 7, 5, 3);
    config.shared_experts = 2;
    config.shared_expert_gate = true;
    let moe = sparse(&config, 21);
    let oracle = SparseLayer::of(LAYER, &moe, None, HostRouter::softmax(3, true));
    let values = capture(&moe, None, &input, Some(&mask), &oracle);
    oracle.assert_matches(&values, &valid, TOLERANCE);

    // The scores of gpt-oss, over the chosen experts only, and its clamped unit.
    let mut config = SparseMoeConfig::new(6, 7, 5, 2);
    config.expert_bias = true;
    config.renormalize_selected = false;
    config.routing.order = ScoringOrder::TopKThenScore;
    config.routing.router_bias = true;
    let moe = sparse(&config, 22);
    let rule = HostRouter {
        scoring: HostScoring::SoftmaxOfChosen,
        ..HostRouter::softmax(2, false)
    };
    let oracle = SparseLayer::of(LAYER, &moe, Some(&unit()), rule);
    let values = capture(&moe, Some(&unit()), &input, Some(&mask), &oracle);
    oracle.assert_matches(&values, &valid, TOLERANCE);

    // DeepSeek-V3's rule: sigmoid scores, the best groups, a bias for the choice only.
    let mut config = SparseMoeConfig::new(6, 7, 6, 2);
    config.activation = Activation::GeluTanh;
    config.routed_scale = 2.5;
    config.weighting_precision = RoutedWeightingPrecision::Fp32ThenResidual;
    config.routing.scoring = RouterScoring::Sigmoid;
    config.routing.correction_bias = true;
    config.routing.selection = ExpertSelection::GroupLimited(GroupLimitedSelection {
        groups: 3,
        top_groups: 2,
        group_score: GroupScore::TopTwoSum,
        pruned_score: PrunedExpertScore::NegativeInfinity,
    });
    let mut moe = sparse::<TestBackend>(&config, 23);
    let bias = Tensor::from_floats([0.3, -0.2, 0.0, 0.1, -0.4, 0.5], &Default::default());
    moe.correction_bias = Some(Param::from_tensor(bias.clone()));
    let rule = HostRouter {
        scoring: HostScoring::Sigmoid,
        groups: Some(HostGroups {
            groups: 3,
            kept: 2,
            best: 2,
        }),
        normalize: Some(0.0),
        scale: 2.5,
        ..HostRouter::softmax(2, true).with_bias(bias)
    };
    let oracle = SparseLayer::of(LAYER, &moe, None, rule);
    let values = capture(&moe, None, &input, Some(&mask), &oracle);
    oracle.assert_matches(&values, &valid, TOLERANCE);
}

/// The catalog lists the points in emission order, the branches only beside shared experts.
#[test]
fn the_catalog_follows_the_emission_order() {
    for shared in [0, 1] {
        let mut config = SparseMoeConfig::new(6, 7, 4, 2);
        config.shared_experts = shared;
        let moe = sparse::<TestBackend>(&config, 3);
        let points = moe.activation_points(LAYER);
        let names = points
            .iter()
            .map(|point| point.name.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            SparseLayer::of(LAYER, &moe, None, HostRouter::softmax(2, true)).names()
        );

        let seen = RefCell::new(Vec::new());
        let mut hooks = Hooks::new();
        for point in &points {
            let seen = &seen;
            let name = point.name.clone();
            match point.rank() {
                3 => hooks.observe(Point::<3>::try_from(point.clone()).unwrap(), move |_| {
                    seen.borrow_mut().push(name.clone());
                }),
                _ => hooks.observe(Point::<4>::try_from(point.clone()).unwrap(), move |_| {
                    seen.borrow_mut().push(name.clone());
                }),
            }
        }
        run(&moe, None, &states([1, 3, 6]), None, &mut hooks).unwrap();
        drop(hooks);
        assert_eq!(seen.into_inner(), names);
    }
}

/// Returns the shape of the activation at `point` in a pass over three tokens.
fn shape_at(moe: &SparseMoe<TestBackend>, point: &PointInfo) -> Vec<usize> {
    let seen = RefCell::new(Vec::new());
    let mut hooks = Hooks::new();
    match point.rank() {
        3 => hooks.observe(Point::<3>::try_from(point.clone()).unwrap(), |x| {
            seen.borrow_mut().extend(x.dims());
        }),
        _ => hooks.observe(Point::<4>::try_from(point.clone()).unwrap(), |x| {
            seen.borrow_mut().extend(x.dims());
        }),
    }
    run(moe, None, &states([1, 3, 6]), None, &mut hooks).unwrap();
    drop(hooks);
    seen.into_inner()
}

/// The catalog states every extent of an activation except its rows and tokens.
#[test]
fn the_catalog_states_what_the_layer_fixes() {
    let mut config = SparseMoeConfig::new(6, 7, 4, 2);
    config.shared_experts = 1;
    let mut moe = sparse::<TestBackend>(&config, 4);
    let stated = |moe: &SparseMoe<TestBackend>, point: Point<4>| {
        let points = moe.activation_points(LAYER);
        let point = points.iter().find(|entry| **entry == point.info()).unwrap();
        [Axis::EXPERT_SLOT, Axis::Channel].map(|axis| point.size(axis))
    };
    let points = moe.activation_points(LAYER);
    assert_eq!(points.len(), 7);
    for point in &points {
        let fixed = point.axes.iter().zip(shape_at(&moe, point));
        for (axis, extent) in fixed {
            let input = matches!(axis, Axis::Batch | Axis::Token);
            assert_eq!(
                point.size(*axis),
                (!input).then_some(extent),
                "{}",
                point.name
            );
        }
    }

    // Unequal experts still write vectors of one width, but their neurons have none in common.
    moe.routed[1] = sparse(&SparseMoeConfig::new(6, 9, 4, 2), 5).routed[1].clone();
    assert_eq!(stated(&moe, LAYER.expert_neurons()), [Some(2), None]);
    assert_eq!(stated(&moe, LAYER.expert_outputs()), [Some(2), Some(6)]);

    // Nothing is known about a layer without experts, which no pass can run.
    moe.routed.clear();
    assert_eq!(stated(&moe, LAYER.expert_outputs()), [None, None]);
}

/// Listing the points of a layer whose weights were not loaded yet draws no parameter.
#[test]
fn the_catalog_leaves_parameters_uninitialized() {
    let config = SparseMoeConfig::new(6, 7, 4, 2);
    let moe = config.init::<TestBackend>(&Default::default()).unwrap();
    let points = moe.activation_points(LAYER);
    assert_eq!(points[3], LAYER.expert_neurons().info());
    assert_eq!(points[3].size(Axis::Channel), Some(7));
    assert_eq!(points[4].size(Axis::Channel), Some(6));
    for expert in &moe.routed {
        for projection in [&expert.gate_proj, &expert.up_proj, &expert.down_proj] {
            assert!(!projection.weight.is_initialized());
        }
    }
}

/// Which half of an expert ran, on how many rows.
type Call = (usize, &'static str, usize);

/// Experts that note every call.
struct Recorder<'m> {
    /// The experts that compute.
    bank: GatedExperts<'m, TestBackend>,
    /// All calls so far.
    calls: RefCell<Vec<Call>>,
}

impl ExpertBank<TestBackend> for Recorder<'_> {
    /// Counts the experts.
    fn count(&self) -> usize {
        self.bank.count()
    }

    /// Asks the recorded bank.
    fn has_row_weights(&self, expert: usize) -> bool {
        self.bank.has_row_weights(expert)
    }

    /// Notes and evaluates a whole expert.
    fn run(
        &self,
        expert: usize,
        input: Tensor<TestBackend, 2>,
        rows: Option<&RowMap<TestBackend>>,
    ) -> Result<Tensor<TestBackend, 2>> {
        self.calls
            .borrow_mut()
            .push((expert, "run", input.dims()[0]));
        self.bank.run(expert, input, rows)
    }

    /// Notes and evaluates a first half.
    fn neurons(
        &self,
        expert: usize,
        input: Tensor<TestBackend, 2>,
        rows: Option<&RowMap<TestBackend>>,
    ) -> Result<Tensor<TestBackend, 2>> {
        self.calls
            .borrow_mut()
            .push((expert, "neurons", input.dims()[0]));
        self.bank.neurons(expert, input, rows)
    }

    /// Returns the second half.
    fn output_projection(&self, expert: usize) -> &Projection<TestBackend> {
        self.bank.output_projection(expert)
    }
}

/// Dispatches fixed routes of four tokens to six experts in blocks of at most four rows.
///
/// Returns the output and the calls that the experts received.
fn dispatch(
    moe: &SparseMoe<TestBackend>,
    hooks: Option<&mut Hooks<'_, TestBackend>>,
) -> (TensorData, Vec<Call>) {
    let recorder = Recorder {
        bank: GatedExperts {
            experts: &moe.routed,
            unit: None,
        },
        calls: RefCell::default(),
    };
    let device = Default::default();
    // Expert 4 has no row, and expert 2 has one of every token.
    let ids = Tensor::<TestBackend, 2, Int>::from_ints([[2, 0], [5, 2], [2, 3], [1, 2]], &device);
    let weights = [[0.7, 0.3], [0.6, 0.4], [0.9, 0.1], [0.5, 0.5]];
    let dispatch = |hooks: Option<&mut MoeHooks<'_, '_, TestBackend>>| {
        dispatch_routed_experts_in_blocks(
            states::<TestBackend>([1, 4, 6]).squeeze_dim::<2>(0),
            None,
            Tensor::from_floats(weights, &device),
            ids.clone(),
            None,
            &recorder,
            RoutedExpertPrecision::uniform(DType::F32),
            hooks,
            4,
        )
    };
    let output = match hooks {
        None => dispatch(None),
        Some(hooks) => hooks.run(moe.activation_points(LAYER), |hooks| {
            dispatch(Some(&mut MoeHooks::new(hooks, LAYER, [2, 2], None)?))
        }),
    };
    let output = output.unwrap();
    assert_eq!(output.expert_token_counts, [1, 1, 4, 1, 0, 1]);
    assert_eq!(output.evaluated_experts, 5);
    (output.hidden_state.into_data(), recorder.calls.into_inner())
}

/// A pass runs the experts in halves only if something reads or changes their neurons.
#[test]
fn a_pass_does_only_the_work_that_was_asked_for() {
    let moe = sparse(&SparseMoeConfig::new(6, 7, 6, 2), 5);
    let (expected, calls) = dispatch(&moe, None);
    let whole = [0, 1, 2, 3, 5].map(|expert| (expert, "run", if expert == 2 { 4 } else { 1 }));
    assert_eq!(calls, whole);

    // Nothing, or only another point, was requested: the same calls in the same order.
    let mut hooks = Hooks::new();
    assert_eq!(
        dispatch(&moe, Some(&mut hooks)),
        (expected.clone(), calls.clone())
    );
    // Outputs need whole experts, but no neurons.
    let mut hooks = Hooks::new();
    let outputs = hooks.capture(LAYER.expert_outputs());
    assert_eq!(dispatch(&moe, Some(&mut hooks)), (expected.clone(), calls));
    assert_eq!(hooks.get(&outputs).unwrap().dims(), [2, 2, 2, 6]);
    // Neurons need the first halves of the same rows, and still give every bit.
    let mut hooks = Hooks::new();
    let neurons = hooks.capture(LAYER.expert_neurons());
    let halves = whole.map(|(expert, _, rows)| (expert, "neurons", rows));
    assert_eq!(
        dispatch(&moe, Some(&mut hooks)),
        (expected, halves.to_vec())
    );
    assert_eq!(hooks.get(&neurons).unwrap().dims(), [2, 2, 2, 7]);
}

/// Half-precision layers keep every bit too, whichever way they round, and count experts in F32.
#[test]
fn captures_keep_every_bit_in_half_precision() {
    for precision in [
        RoutedWeightingPrecision::Residual,
        RoutedWeightingPrecision::Fp32ThenResidual,
    ] {
        for dtype in [DType::F16, DType::BF16] {
            let mut config = SparseMoeConfig::new(6, 7, 5, 3);
            config.weighting_precision = precision;
            config.shared_experts = 1;
            let mut moe = sparse::<TestBackend>(&config, 31);
            let cast = |projection: &mut Projection<TestBackend>| {
                projection.weight = projection.weight.clone().map(|weight| weight.cast(dtype));
            };
            cast(&mut moe.router);
            for expert in moe.routed.iter_mut().chain(&mut moe.shared) {
                cast(&mut expert.gate_proj);
                cast(&mut expert.up_proj);
                cast(&mut expert.down_proj);
            }
            let input = states::<TestBackend>([2, 4, 6]).cast(dtype);
            let oracle = SparseLayer::of(LAYER, &moe, None, HostRouter::softmax(3, true));
            // `capture` compares every bit of the output with a pass without hooks.
            let values = capture(&moe, None, &input, None, &oracle);
            assert_eq!(values.outputs.extent(2), 3);

            // F16 has no number for expert 2049, and BF16 none for expert 257.
            let mut hooks = Hooks::new();
            let ids = hooks.capture(LAYER.expert_ids());
            run(&moe, None, &input, None, &mut hooks).unwrap();
            assert_eq!(hooks.get(&ids).unwrap().dtype(), DType::F32);
        }
    }
}

/// Changing one slot moves the output by the change of this slot and nothing else.
#[test]
fn one_slot_moves_the_output_by_its_difference() {
    let moe = sparse(&SparseMoeConfig::new(6, 7, 5, 3), 41);
    let input = states::<TestBackend>([2, 4, 6]);
    let oracle = SparseLayer::of(LAYER, &moe, None, HostRouter::softmax(3, true));
    let mut values = capture(&moe, None, &input, None, &oracle);
    for slot in 0..3 {
        // The slot of one token becomes a constant; the others keep their values.
        let mut hooks = Hooks::new();
        let place = LAYER.expert_outputs().batch(1).token(2);
        let place = place.slice(Axis::EXPERT_SLOT, slot..slot + 1);
        hooks.edit(place, |x| x.full_like(0.25));
        let output = floats(run(&moe, None, &input, None, &mut hooks).unwrap());

        let original = values.outputs.clone();
        let start = ((4 + 2) * 3 + slot) * 6;
        values.outputs.values[start..start + 6].fill(0.25);
        for row in 0..2 {
            for token in 0..4 {
                let start = (row * 4 + token) * 6;
                let expected = values.sum_of_slots([row, token]);
                assert_eq!(
                    output[start..start + 6],
                    expected,
                    "slot {slot}, {row}, {token}"
                );
            }
        }
        values.outputs = original;
    }
}

/// A changed neuron reaches the output through the expert's own projection and weight.
#[test]
fn one_neuron_moves_the_output_along_its_direction() {
    let moe = sparse(&SparseMoeConfig::new(6, 7, 5, 2), 42);
    let input = states::<TestBackend>([1, 4, 6]);
    let oracle = SparseLayer::of(LAYER, &moe, None, HostRouter::softmax(2, true));
    let values = capture(&moe, None, &input, None, &oracle);
    let (token, slot, neuron, shift) = (2, 1, 5, 3.0);

    let mut hooks = Hooks::new();
    let place = LAYER
        .expert_neurons()
        .token(token)
        .channels(neuron..neuron + 1);
    let place = place.slice(Axis::EXPERT_SLOT, slot..slot + 1);
    hooks.edit(place, |x| x + shift);
    let changed = hooks.capture(LAYER.expert_outputs());
    let output = Host::read(run(&moe, None, &input, None, &mut hooks).unwrap());
    let changed = Host::read(hooks.get(&changed).unwrap());

    let expert = &oracle.experts[values.ids.at(&[0, token])[slot] as usize];
    let weight = f64::from(values.weights.at(&[0, token])[slot]);
    let neurons = values
        .neurons
        .at(&[0, token, slot])
        .iter()
        .map(|&n| f64::from(n));
    let mut neurons = neurons.collect::<Vec<_>>();
    neurons[neuron] += shift;
    let expected = expert
        .output(&neurons)
        .iter()
        .map(|y| weight * y)
        .collect::<Vec<_>>();
    let actual = changed.at(&[0, token, slot]);
    assert_close("edited slot", actual, &expected, TOLERANCE);
    // The layer adds the slots that the outputs' point shows after the edit.
    let mut after = values.clone();
    after.outputs = changed;
    for token in 0..4 {
        assert_eq!(output.at(&[0, token]), after.sum_of_slots([0, token]));
    }
    assert_ne!(after.outputs, values.outputs);
}

/// An edit cannot reach padding, whose own computation stays as it was.
#[test]
fn padding_takes_no_edit() {
    let moe = sparse(&SparseMoeConfig::new(6, 7, 5, 2), 43);
    let input = states::<TestBackend>([2, 4, 6]);
    let valid = [
        vec![false, true, true, true],
        vec![true, true, false, false],
    ];
    let mask = mask_from_rows(&valid);
    let plain = floats(moe.forward(input.clone()).unwrap().hidden_state);
    let mut hooks = Hooks::new();
    hooks.edit(LAYER.expert_neurons(), |x| x + 1.0);
    hooks.edit(LAYER.expert_outputs(), |x| x + 1.0);
    let seen = hooks.capture(LAYER.expert_outputs());
    let output = floats(run(&moe, None, &input, Some(&mask), &mut hooks).unwrap());
    let seen = Host::read(hooks.get(&seen).unwrap());
    for (row, columns) in valid.iter().enumerate() {
        for (token, &valid) in columns.iter().enumerate() {
            let start = (row * 4 + token) * 6;
            let kept = output[start..start + 6] == plain[start..start + 6];
            assert_eq!(kept, !valid, "row {row}, token {token}");
            let hidden = seen.at(&[row, token]).iter().all(|&x| x == 0.0);
            assert_eq!(hidden, !valid, "row {row}, token {token}");
        }
    }
}

/// A mask alone hides the experts of padding from captures, and changes no bit of any result.
#[test]
fn a_mask_hides_padding_only_from_captures_of_experts() {
    let mut config = SparseMoeConfig::new(6, 7, 5, 2);
    config.shared_experts = 1;
    let moe = sparse(&config, 47);
    let input = states::<TestBackend>([2, 4, 6]);
    let valid = [
        vec![false, true, true, true],
        vec![true, true, false, false],
    ];
    let mask = mask_from_rows(&valid);
    let plain = moe.forward(input.clone()).unwrap();
    let points = moe.activation_points(LAYER);
    let mut hooks = Hooks::new();
    let captures = points
        .iter()
        .map(|point| hooks.capture_dynamic(point.clone()))
        .collect::<Vec<_>>();
    let output = hooks.run(points, |hooks| {
        moe.forward_with_hooks(input, Some(&mask), LAYER, hooks)
    });
    let output = output.unwrap();
    for (seen, plain) in [
        (output.hidden_state, plain.hidden_state),
        (output.router_logits, plain.router_logits),
        (output.selected_weights, plain.selected_weights),
    ] {
        assert_eq!(seen.into_data(), plain.into_data());
    }
    let experts = [output.selected_experts, plain.selected_experts];
    let [seen, plain_experts] = experts.map(Tensor::into_data);
    assert_eq!(seen, plain_experts);
    assert_eq!(output.expert_token_counts, plain.expert_token_counts);

    let hidden = [
        LAYER.expert_ids().info(),
        LAYER.expert_neurons().info(),
        LAYER.expert_outputs().info(),
    ];
    for capture in captures {
        let seen = hooks.get_dynamic(&capture).unwrap();
        let values = if capture.point().rank() == 3 {
            Host::read(seen.into_tensor::<3>().unwrap())
        } else {
            Host::read(seen.into_tensor::<4>().unwrap())
        };
        for (row, column) in [(0, 0), (1, 2), (1, 3)] {
            let zero = values.at(&[row, column]).iter().all(|&x| x == 0.0);
            let point = capture.point();
            assert_eq!(zero, hidden.contains(point), "{}, row {row}", point.name);
        }
    }
}

/// A complete pass routes the scores that a capture shows, with zeros at padding.
///
/// The computed scores of padding differ in the last bit or in the sign of a zero between
/// passes. Different experts would then get a padded token, and with it other numbers of
/// rows, which changes how some backends round the rows of real tokens.
#[test]
fn padding_is_routed_by_the_scores_that_a_capture_shows() {
    let moe = sparse(&SparseMoeConfig::new(6, 7, 5, 2), 46);
    let input = states::<TestBackend>([2, 3, 6]);
    let mask = mask_from_rows(&[vec![false, true, true], vec![true, true, false]]);
    let point = LAYER.router_logits();
    let padding = Padding::new(mask.as_tensor().clone());
    let validity = vec![padding.validity(point.info()).unwrap()];
    let mut hooks = Hooks::new();
    let scores = hooks.capture(&point);
    let output = hooks.run_with_validity(moe.activation_points(LAYER), validity, |hooks| {
        let mut hooks = MoeHooks::new(hooks, LAYER, [2, 3], Some(&mask))?;
        moe.forward_with_unit(input, None, Some(&mut hooks))
    });
    let output = output.unwrap();
    let scores = hooks.get(&scores).unwrap();
    assert_eq!(output.router_logits.into_data(), scores.clone().into_data());
    let [first, second] = [[0, 0], [1, 2]].map(|[row, token]| {
        let at = [row..row + 1, token..token + 1];
        assert_eq!(floats(scores.clone().slice(at.clone())), [0.0; 5]);
        output.selected_experts.clone().slice(at).into_data()
    });
    assert_eq!(first, second, "equal scores choose equal experts");
}

/// Edited scores choose other experts, and every later point shows these.
#[test]
fn edited_scores_choose_the_experts_that_all_points_show() {
    let moe = sparse(&SparseMoeConfig::new(6, 7, 5, 2), 44);
    let input = states::<TestBackend>([1, 4, 6]);
    let oracle = SparseLayer::of(LAYER, &moe, None, HostRouter::softmax(2, true));
    let mut hooks = Hooks::new();
    // Expert 3 may not run, and expert 1 always comes first.
    let expert = |index: usize| {
        let axis = Axis::EXPERT;
        LAYER.router_logits().slice(axis, index..index + 1)
    };
    hooks.edit(expert(3), |z| z.full_like(-1e3));
    hooks.edit(expert(1), |z| z.full_like(50.0));
    let captures = oracle.capture(&mut hooks);
    run(&moe, None, &input, None, &mut hooks).unwrap();
    let values = captures.read(&hooks);
    oracle.assert_matches(&values, &[vec![true; 4]], TOLERANCE);
    for ids in values.ids.values.chunks(2) {
        assert_eq!(ids[0], 1.0);
        assert_ne!(ids[1], 3.0);
    }
}

/// The IDs can be read but not changed, and a mask must fit the pass.
#[test]
fn misuse_is_a_contextual_error() {
    let moe = sparse(&SparseMoeConfig::new(6, 7, 5, 2), 45);
    let input = states::<TestBackend>([1, 4, 6]);
    let mut hooks = Hooks::new();
    hooks.edit(LAYER.expert_ids(), |ids| ids + 1.0);
    let error = run(&moe, None, &input, None, &mut hooks)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("mlp.expert_ids") && error.contains("router_logits"),
        "{error}"
    );

    let mask = TokenMask::new(Tensor::<TestBackend, 2, Bool>::from_data(
        [[true, false]],
        &Default::default(),
    ));
    let error = moe.forward_with_hooks(input, Some(&mask), LAYER, &mut Hooks::new());
    let error = error.unwrap_err().to_string();
    assert!(
        error.contains("moe.token_mask") && error.contains("[1, 4]"),
        "{error}"
    );
}

/// A consumer may give one expert more neurons. It runs, but one tensor cannot hold them all.
#[test]
fn neurons_need_experts_of_one_width() {
    // Both experts run for every token.
    let mut moe = sparse(&SparseMoeConfig::new(6, 7, 2, 2), 46);
    moe.routed[1] = sparse(&SparseMoeConfig::new(6, 9, 2, 2), 47).routed[1].clone();
    let input = states::<TestBackend>([1, 4, 6]);
    let plain = moe.forward(input.clone()).unwrap();

    let mut hooks = Hooks::new();
    let outputs = hooks.capture(LAYER.expert_outputs());
    let output = run(&moe, None, &input, None, &mut hooks).unwrap();
    assert_eq!(output.into_data(), plain.hidden_state.into_data());
    assert_eq!(hooks.get(&outputs).unwrap().dims(), [1, 4, 2, 6]);

    let mut hooks = Hooks::new();
    hooks.capture(LAYER.expert_neurons());
    let error = run(&moe, None, &input, None, &mut hooks).unwrap_err();
    let error = error.to_string();
    assert!(
        error.contains("moe.expert_neurons") && error.contains("7 in expert 0, 9 in expert 1"),
        "{error}"
    );
}

/// The tokens of a pass, named by their columns.
struct Packed {
    /// Rows and columns of the pass.
    shape: [usize; 2],
    /// Number of every column that holds a token, counted text by text.
    tokens: Tensor<TestBackend, 1, Int>,
    /// How often rows moved to their columns, and back.
    moves: [Cell<usize>; 2],
}

impl Packed {
    /// Names the columns that `valid` marks.
    fn new(valid: &[Vec<bool>]) -> Self {
        let columns = valid.concat().into_iter().enumerate();
        let tokens = columns.filter_map(|(column, valid)| valid.then_some(column as i32));
        let tokens = tokens.collect::<Vec<_>>();
        let data = TensorData::new(tokens.clone(), [tokens.len()]);
        Self {
            shape: [valid.len(), valid[0].len()],
            tokens: Tensor::from_data(data, &Default::default()),
            moves: Default::default(),
        }
    }

    /// Takes the numbers of moves since the last call, to the columns and back.
    fn moves(&self) -> [usize; 2] {
        self.moves.each_ref().map(Cell::take)
    }
}

impl PackedTokens<TestBackend> for Packed {
    /// Returns the shape of the pass.
    fn columns(&self) -> [usize; 2] {
        self.shape
    }

    /// Adds the rows to zeros at their columns, and counts the move.
    fn to_columns(&self, rows: Tensor<TestBackend, 2>) -> Result<Tensor<TestBackend, 3>> {
        self.moves[0].set(self.moves[0].get() + 1);
        let ([batch, tokens], [_, channels]) = (self.shape, rows.dims());
        let place = (&rows.device(), rows.dtype());
        let columns = Tensor::<TestBackend, 2>::zeros([batch * tokens, channels], place);
        let columns = columns.select_assign(0, self.tokens.clone(), rows, IndexingUpdateOp::Add);
        Ok(columns.reshape([batch, tokens, channels]))
    }

    /// Reads the columns that hold tokens, and counts the move.
    fn to_rows(&self, columns: Tensor<TestBackend, 3>) -> Result<Tensor<TestBackend, 2>> {
        self.moves[1].set(self.moves[1].get() + 1);
        let [batch, tokens, channels] = columns.dims();
        let columns = columns.reshape([batch * tokens, channels]);
        Ok(columns.select(0, self.tokens.clone()))
    }
}

/// Runs a sparse network like [`run`], but gives it no padding.
///
/// The network itself moves its input once and its output once.
fn run_packed(
    moe: &SparseMoe<TestBackend>,
    input: &Tensor<TestBackend, 3>,
    tokens: &Packed,
    hooks: &mut Hooks<'_, TestBackend>,
) -> Result<Tensor<TestBackend, 3>> {
    let mut points = vec![LAYER.mlp_input().info()];
    points.extend(moe.activation_points(LAYER));
    points.push(LAYER.mlp_output().info());
    hooks.run(points, |hooks| {
        let input = hooks.apply(LAYER.mlp_input(), input.clone())?;
        let rows = tokens.to_rows(input)?.unsqueeze::<3>();
        let mut sparse = MoeHooks::packed(hooks, LAYER, tokens);
        let output = moe.forward_with_unit(rows, None, Some(&mut sparse))?;
        let output = tokens.to_columns(output.hidden_state.squeeze_dim(0))?;
        hooks.apply(LAYER.mlp_output(), output)
    })
}

/// Packed tokens move only for a point that something needs, and back only after an edit.
#[test]
fn packed_tokens_stay_where_nobody_looks() {
    let moe = sparse(&SparseMoeConfig::new(6, 7, 5, 2), 48);
    let input = states::<TestBackend>([2, 3, 6]);
    let packed = Packed::new(&[vec![true, true, false], vec![true, false, false]]);
    let moves = |register: &dyn Fn(&mut Hooks<'_, TestBackend>)| {
        let mut hooks = Hooks::new();
        register(&mut hooks);
        run_packed(&moe, &input, &packed, &mut hooks).unwrap();
        packed.moves()
    };
    let captured = |point: PointInfo| {
        moves(&|hooks| {
            let _values = hooks.capture_dynamic(point.clone());
        })
    };
    let (scores, outputs) = (LAYER.router_logits(), LAYER.expert_outputs());
    assert_eq!(moves(&|_| {}), [1, 1]);
    assert_eq!(captured(LAYER.mlp_input().info()), [1, 1]);
    assert_eq!(captured(scores.info()), [2, 1]);
    assert_eq!(moves(&|hooks| hooks.edit(&scores, |x| x)), [2, 2]);
    assert_eq!(captured(outputs.info()), [2, 1]);
    assert_eq!(moves(&|hooks| hooks.edit(&outputs, |x| x)), [2, 2]);
}

/// Gradients at neurons and outputs are what edits along them do, zero at padding.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_are_the_effect_of_edits() {
    /// The differentiable backend.
    type Ad = burn::backend::Autodiff<TestBackend>;
    let mut config = SparseMoeConfig::new(6, 7, 5, 3);
    config.shared_experts = 1;
    let moe = sparse::<Ad>(&config, 46);
    let input = states::<Ad>([2, 4, 6]);
    let valid = [vec![false, true, true, true], vec![true, true, true, false]];
    let mask = TokenMask::new(Tensor::from_inner(
        mask_from_rows::<TestBackend>(&valid).as_tensor().clone(),
    ));
    let loss = |output: Tensor<Ad, 3>| output.powi_scalar(2).sum();

    let mut hooks = Hooks::new();
    let captures = [LAYER.expert_neurons(), LAYER.expert_outputs()]
        .map(|point| (point.clone(), hooks.capture_with_grad(point)));
    let output = run(&moe, None, &input, Some(&mask), &mut hooks).unwrap();
    let gradients = loss(output).backward();
    for (point, capture) in captures {
        let gradient = hooks.gradient(&capture, &gradients).unwrap();
        let host = Host::read(gradient.clone());
        for (row, columns) in valid.iter().enumerate() {
            for (token, &valid) in columns.iter().enumerate() {
                let zero = host.at(&[row, token]).iter().all(|&g| g == 0.0);
                assert_eq!(zero, !valid, "{}, {row}, {token}", point.info().name);
            }
        }
        // The slope of the loss along its gradient g is |g|^2.
        let step = 1e-2 / gradient.clone().abs().max().into_scalar();
        let shifted = |sign: f32| {
            let shift = Tensor::<Ad, 4>::from_inner(gradient.clone() * (sign * step));
            let mut hooks = Hooks::new();
            hooks.edit(&point, move |x| x + shift.clone());
            let output = run(&moe, None, &input, Some(&mask), &mut hooks).unwrap();
            f64::from(loss(output).into_scalar())
        };
        let slope = (shifted(1.0) - shifted(-1.0)) / (2.0 * f64::from(step));
        let norm = f64::from(gradient.powi_scalar(2).sum().into_scalar());
        assert!(
            (slope / norm - 1.0).abs() < 0.01,
            "{}: slope {slope}, squared norm {norm}",
            point.info().name
        );
    }
}

/// Values of random sparse layers and of random texts that they read.
#[derive(Clone, Debug)]
struct RandomLayer {
    /// Experts, slots, and seed of the parameters.
    layer: (usize, usize, u64),
    /// Whether each column of each row holds a token.
    valid: Vec<Vec<bool>>,
    /// Small whole numbers, so that router scores tie.
    states: Vec<i8>,
}

/// Draws layers of up to nine experts and texts of up to five tokens, padded anywhere.
fn random_layers() -> impl Strategy<Value = RandomLayer> {
    let experts = (1_usize..10).prop_flat_map(|experts| (Just(experts), 1..=experts, 0_u64..50));
    let text = (1_usize..4, 1_usize..6).prop_flat_map(|(batch, tokens)| {
        let row = prop::collection::vec(prop::bool::weighted(0.8), tokens);
        let states = prop::collection::vec(-1_i8..=1, batch * tokens * 4);
        (prop::collection::vec(row, batch), states)
    });
    (experts, text).prop_map(|(layer, (valid, states))| RandomLayer {
        layer,
        valid,
        states,
    })
}

/// A dispatch of routed rows `[token, channel]` that hooks may watch.
type WatchedDispatch<'a> =
    dyn Fn(Option<&mut MoeHooks<'_, '_, TestBackend>>) -> Result<Tensor<TestBackend, 2>> + 'a;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    /// Ties, one token, one slot, and experts that nobody chose all follow the equations.
    #[test]
    fn random_routing_follows_the_equations(case in random_layers()) {
        let (experts, slots, seed) = case.layer;
        let mut moe = sparse::<TestBackend>(&SparseMoeConfig::new(4, 3, experts, slots), seed);
        // Halves as router weights make equal scores common.
        moe.router.weight = moe.router.weight.map(|weight| (weight * 2.0).round() / 2.0);
        let shape = [case.valid.len(), case.valid[0].len(), 4];
        let states = case.states.iter().map(|&x| f32::from(x)).collect::<Vec<_>>();
        let input = Tensor::from_data(TensorData::new(states, shape), &Default::default());
        let mask = mask_from_rows(&case.valid);
        let oracle = SparseLayer::of(LAYER, &moe, None, HostRouter::softmax(slots, true));
        let values = capture(&moe, None, &input, Some(&mask), &oracle);
        oracle.assert_matches(&values, &case.valid, TOLERANCE);
    }

    /// A layer that is given only tokens shows them as one that is given every column does,
    /// and zero at padding. An edit has the same effect on both.
    #[test]
    fn packed_tokens_equal_padded_ones(case in random_layers(), token in 0_usize..5) {
        prop_assume!(case.valid.concat().contains(&true));
        let (experts, slots, seed) = case.layer;
        let mut config = SparseMoeConfig::new(4, 3, experts, slots);
        config.shared_experts = 1;
        let moe = sparse::<TestBackend>(&config, seed);
        let shape = [case.valid.len(), case.valid[0].len(), 4];
        let states = case.states.iter().map(|&x| f32::from(x)).collect::<Vec<_>>();
        let input = Tensor::from_data(TensorData::new(states, shape), &Default::default());
        let packed = Packed::new(&case.valid);
        let oracle = SparseLayer::of(LAYER, &moe, None, HostRouter::softmax(slots, true));

        let plain = run_packed(&moe, &input, &packed, &mut Hooks::new()).unwrap();
        let mut hooks = Hooks::new();
        let captures = oracle.capture(&mut hooks);
        let output = run_packed(&moe, &input, &packed, &mut hooks).unwrap();
        assert_eq!(output.into_data(), plain.into_data());
        let values = captures.read(&hooks);
        oracle.assert_matches(&values, &case.valid, TOLERANCE);
        let routing = [&values.scores, &values.ids, &values.weights];
        let experts = [&values.neurons, &values.outputs, &values.routed];
        for (index, valid) in case.valid.concat().into_iter().enumerate() {
            let place = [index / shape[1], index % shape[1]];
            let mut hosts = routing.iter().chain(&experts);
            let zero = hosts.all(|host| host.at(&place).iter().all(|&x| x == 0.0));
            assert!(valid || zero, "padding at {place:?}");
        }

        let mask = mask_from_rows(&case.valid);
        let token = token % shape[1];
        let points = moe.activation_points(LAYER);
        for point in points.iter().filter(|point| !point.is_read_only()) {
            let [mut alone, mut all] = [Hooks::new(), Hooks::new()];
            halve_token(&mut alone, point, token);
            halve_token(&mut all, point, token);
            let alone = run_packed(&moe, &input, &packed, &mut alone).unwrap();
            let all = run(&moe, None, &input, Some(&mask), &mut all).unwrap();
            let [alone, all] = [alone, all].map(|output| floats(packed.to_rows(output).unwrap()));
            let gap = max_gap(&alone, &all);
            assert!(gap < 1e-5, "{}: {gap:e}", point.name);
        }
    }

    /// Any routes, also an expert twice for one token, survive any split into blocks.
    #[test]
    fn random_routes_keep_every_bit_in_any_blocks(
        (ids, slots) in (1_usize..5, 1_usize..6).prop_flat_map(|(slots, tokens)| {
            (prop::collection::vec(0_i32..6, slots * tokens), Just(slots))
        }),
        budget in 0_usize..12,
        dense in any::<bool>(),
    ) {
        let device = Default::default();
        let tokens = ids.len() / slots;
        let routes = Tensor::<TestBackend, 2, Int>::from_data(
            TensorData::new(ids.clone(), [tokens, slots]),
            &device,
        );
        let input = states::<TestBackend>([1, tokens, 4]).squeeze_dim::<2>(0);
        let weights = states::<TestBackend>([1, tokens, slots]).squeeze_dim::<2>(0);
        let run = |bank: &WatchedDispatch| {
            let plain = bank(None).unwrap();
            let mut hooks = Hooks::new();
            let neurons = hooks.capture(LAYER.expert_neurons());
            let outputs = hooks.capture(LAYER.expert_outputs());
            let shown = hooks.run(sparse_points(LAYER, false), |hooks| {
                bank(Some(&mut MoeHooks::new(hooks, LAYER, [1, tokens], None)?))
            });
            assert_eq!(shown.unwrap().into_data(), plain.into_data());
            [neurons, outputs].map(|capture| Host::read(hooks.get(&capture).unwrap()))
        };
        let precision = RoutedExpertPrecision::uniform(DType::F32);
        let (expected, [neurons, outputs]) = if dense {
            let config = DenseFeedForwardConfig::new(4, 3);
            let experts = (0..6).map(|_| config.init::<TestBackend>(&device).unwrap());
            let experts = deterministic_parameters(experts.collect::<Vec<_>>(), 8);
            let shown = run(&|hooks| {
                let (input, weights) = (input.clone(), weights.clone());
                let bank = DenseExperts(&experts);
                dispatch_routed_experts_in_blocks(
                    input, None, weights, routes.clone(), None, &bank, precision, hooks, budget,
                ).map(|dispatch| dispatch.hidden_state)
            });
            (experts.iter().map(HostExpert::dense).collect::<Vec<_>>(), shown)
        } else {
            let moe = sparse::<TestBackend>(&SparseMoeConfig::new(4, 3, 6, 1), 9);
            let experts = &moe.routed;
            let shown = run(&|hooks| {
                let (input, weights) = (input.clone(), weights.clone());
                let bank = GatedExperts { experts, unit: None };
                dispatch_routed_experts_in_blocks(
                    input, None, weights, routes.clone(), None, &bank, precision, hooks, budget,
                ).map(|dispatch| dispatch.hidden_state)
            });
            (SparseLayer::of(LAYER, &moe, None, HostRouter::softmax(1, true)).experts, shown)
        };
        let [input, weights] = [input, weights].map(Host::read);
        for (assignment, &expert) in ids.iter().enumerate() {
            let (token, slot) = (assignment / slots, assignment % slots);
            let state = input.at(&[token]).iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
            let expert = &expected[expert as usize];
            let expected = expert.neurons(&state);
            let place = [0, token, slot];
            assert_close("neurons", neurons.at(&place), &expected, TOLERANCE);
            let weight = f64::from(weights.at(&[token])[slot]);
            let expected = expert.output(&expected).iter().map(|y| weight * y).collect::<Vec<_>>();
            assert_close("outputs", outputs.at(&place), &expected, TOLERANCE);
        }
    }
}

#[cfg(feature = "cpu")]
mod cubecl_cpu {
    //! The points on Burn's CubeCL CPU backend, which shares its kernels and its handling of
    //! strided views with the GPU backends.

    use burn::backend::Cpu;

    use super::*;
    use crate::{models::shared::test_support::halve_token, moe::host::wide};

    /// Every point follows its equation, and an edit of any moves the output as on Flex.
    #[test]
    #[ignore = "slow: the CubeCL CPU backend compiles every kernel at run time; run with --include-ignored"]
    fn cubecl_cpu_experts_follow_their_equations() {
        /// The layer of the test on one backend, with its input.
        fn layer<B: Backend>() -> (SparseMoe<B>, Tensor<B, 3>) {
            let mut config = SparseMoeConfig::new(6, 7, 5, 3);
            config.shared_experts = 2;
            config.shared_expert_gate = true;
            (sparse(&config, 21), states([2, 5, 6]))
        }
        /// The output after an edit that halves what a point shows at one token.
        fn halved<B: Backend>(point: &PointInfo) -> Host {
            let (moe, input) = layer::<B>();
            let mut hooks = Hooks::new();
            halve_token(&mut hooks, point, 2);
            Host::read(run(&moe, None, &input, None, &mut hooks).unwrap())
        }

        let valid = [
            vec![false, false, true, true, true],
            vec![true, true, true, true, false],
        ];
        let (moe, input) = layer::<Cpu>();
        let oracle = SparseLayer::of(LAYER, &moe, None, HostRouter::softmax(3, true));
        let mask = mask_from_rows(&valid);
        let values = capture(&moe, None, &input, Some(&mask), &oracle);
        oracle.assert_matches(&values, &valid, TOLERANCE);
        for point in moe.activation_points(LAYER) {
            if !point.is_read_only() {
                let expected = wide(&halved::<TestBackend>(&point).values);
                let actual = halved::<Cpu>(&point);
                assert_close(&point.name, &actual.values, &expected, TOLERANCE);
            }
        }
    }
}
