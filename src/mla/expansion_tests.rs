//! Keys and values of single heads, compared with layers whose whole input was changed.

use burn::{
    backend::Flex,
    module::{Module, Param},
    tensor::{Int, TensorData},
};

use super::*;
use crate::{
    checkpoint::quantization::SymmetricQuantization,
    intervention::{Layer, Point},
    mla::MultiLatentAttentionConfig,
    models::shared::test_support::max_gap,
    position::{RopeConfig, RopeScaling, rotary_angles},
    projection::test_support::{Cast, adapter, matrix, packed},
};

/// Deterministic F32 CPU backend of these tests.
type Cpu = Flex<f32, i32>;

/// Width of the hidden states.
const HIDDEN: usize = 8;
/// Heads, and content, rotary, and value channels per head.
const SHAPE: [usize; 4] = [3, 4, 2, 5];
/// Width of the key/value latent.
const RANK: usize = 6;
/// The edited head's place: row, head, and token.
const PLACE: [usize; 3] = [1, 2, 1];

/// Latent attention with distinct reproducible weights, biases, and norm scales.
pub(in crate::mla) fn layer<B: Backend>(query_rank: Option<usize>) -> MultiLatentAttention<B> {
    let [heads, content, rotary, value] = SHAPE;
    let mut config =
        MultiLatentAttentionConfig::new(HIDDEN, heads, content, rotary, value, RANK, query_rank);
    config.bias = true;
    let mut layer = config.init::<B>(&Default::default()).unwrap();
    let projections = [
        layer.q_proj.as_mut(),
        layer.q_a_proj.as_mut(),
        layer.q_b_proj.as_mut(),
        Some(&mut layer.kv_a_proj_with_mqa),
        Some(&mut layer.kv_b_proj),
        Some(&mut layer.o_proj),
    ];
    for (projection, salt) in projections.into_iter().zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) {
        let Some(projection) = projection else {
            continue;
        };
        let [input, output] = projection.weight.val().dims();
        projection.weight = Param::from_tensor(matrix(input, output, salt));
        if projection.bias.is_some() {
            let bias = matrix(1, output, salt + 40.0).reshape([output]);
            projection.bias = Some(Param::from_tensor(bias));
        }
    }
    for (norm, salt) in [
        (layer.q_a_layernorm.as_mut(), 7.0),
        (Some(&mut layer.kv_a_layernorm), 8.0),
    ] {
        let Some(norm) = norm else { continue };
        let width = norm.weight.val().dims()[0];
        let scale = matrix(1, width, salt).reshape([width]) * 0.4 + 1.0;
        norm.weight = Param::from_tensor(scale);
    }
    layer
}

/// Two rows of three hidden states.
pub(in crate::mla) fn states<B: Backend>() -> Tensor<B, 3> {
    matrix(6, HIDDEN, 0.7).reshape([2, 3, HIDDEN])
}

/// Rotary tables of the states, at positions that differ between the rows.
pub(in crate::mla) fn angles<B: Backend>() -> RotaryAngles<B> {
    let positions = TensorData::from([[2, 3, 4], [5, 7, 9]]);
    let positions = Tensor::<B, 2, Int>::from_data(positions, &Default::default());
    let rope = RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap();
    rotary_angles(rope, positions, 10).unwrap()
}

/// Addresses of the layer under test.
pub(in crate::mla) fn points() -> AttentionPoints {
    Layer::decoder(0).self_attention()
}

/// Reads a tensor's numbers as F32.
fn values<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().to_vec::<f32>().unwrap()
}

/// Requires two tensors to have one shape and to agree within `tolerance`.
///
/// The bound counts relative to the largest expected number, as rounding does, and
/// absolutely below one.
#[track_caller]
pub(in crate::mla) fn assert_near<B: Backend, const D: usize>(
    actual: Tensor<B, D>,
    expected: Tensor<B, D>,
    tolerance: f32,
) {
    assert_eq!(actual.dims(), expected.dims());
    let expected = values(expected);
    let largest = expected
        .iter()
        .fold(1.0_f32, |largest, value| largest.max(value.abs()));
    let gap = max_gap(&values(actual), &expected);
    assert!(
        gap <= tolerance * largest,
        "{gap} exceeds {tolerance} of {largest}"
    );
}

/// The three points at which one head reads a state of its own.
fn inputs() -> [Point<4>; 3] {
    [
        points().query_input(),
        points().key_input(),
        points().value_input(),
    ]
}

/// What the edit of these tests adds to the state that one head reads, `[1, 1, 1, hidden]`.
fn direction<B: Backend>(dtype: DType) -> Tensor<B, 4> {
    matrix::<B>(1, HIDDEN, 9.0)
        .cast(dtype)
        .reshape([1, 1, 1, HIDDEN])
}

/// Registers the edit of [`PLACE`] at `point`.
fn move_one_head<B: Backend>(hooks: &mut Hooks<'_, B>, point: Point<4>) {
    let [row, head, token] = PLACE;
    hooks.edit(point, move |copies| {
        let place = [row..row + 1, head..head + 1, token..token + 1, 0..HIDDEN];
        let edited = copies.clone().slice(place.clone()) + direction(copies.dtype());
        copies.slice_assign(place, edited)
    });
}

/// The states with the same change at the token of [`PLACE`], for every head and input.
fn moved_states(states: Tensor<Cpu, 3>) -> Tensor<Cpu, 3> {
    let [row, _, token] = PLACE;
    let place = [row..row + 1, token..token + 1, 0..HIDDEN];
    let edited = states.clone().slice(place.clone()) + direction(states.dtype()).squeeze_dim(0);
    states.slice_assign(place, edited)
}

/// Queries, keys, and values of every head, as the reference equations read them.
fn expanded<B: Backend>(
    layer: &MultiLatentAttention<B>,
    projection: MlaProjection<B>,
) -> [Tensor<B, 4>; 3] {
    let query = projection.query();
    let keys = layer
        .expand_keys(
            projection.normalized_latent,
            projection.rotated_key,
            &projection.head_changes,
        )
        .unwrap();
    [query, keys.keys, keys.values]
}

/// Projects the states inside one scope of the layer's own catalog and rotates them.
fn project<B: Backend>(
    layer: &MultiLatentAttention<B>,
    hidden: Tensor<B, 3>,
    hooks: &mut Hooks<'_, B>,
) -> MlaProjection<B> {
    hooks
        .run(layer.activation_points(points()), |hooks| {
            layer.project_with_angles_and_hooks(hidden, &angles(), points(), hooks)
        })
        .unwrap()
}

/// Requires that an edit of one head's input gives exactly that head what a changed state gives it.
///
/// The oracle changes the hidden state of the token for the complete layer. The edited
/// head must agree with it within `tolerance`; every other number keeps its bits.
#[track_caller]
fn assert_one_head_moves(
    layer: &MultiLatentAttention<Cpu>,
    hidden: Tensor<Cpu, 3>,
    tolerance: f32,
) {
    let plain = layer
        .project_with_angles(hidden.clone(), &angles())
        .unwrap();
    let latent = plain.normalized_latent.to_data();
    let rotary = plain.rotated_key.to_data();
    let plain = expanded(layer, plain);
    let moved = moved_states(hidden.clone());
    let moved = layer.project_with_angles(moved, &angles()).unwrap();
    let moved = expanded(layer, moved);
    let [row, head, token] = PLACE;
    for (input, point) in inputs().into_iter().enumerate() {
        let mut hooks = Hooks::new();
        move_one_head(&mut hooks, point);
        let edited = project(layer, hidden.clone(), &mut hooks);
        // The latents belong to all heads, so a cache never stores the edit of one.
        assert_eq!(edited.normalized_latent.to_data(), latent);
        assert_eq!(edited.rotated_key.to_data(), rotary);
        assert_eq!(edited.head_changes.is_empty(), input == 0);
        for (part, actual) in expanded(layer, edited).into_iter().enumerate() {
            let width = actual.dims()[3];
            let place = [row..row + 1, head..head + 1, token..token + 1, 0..width];
            let before = plain[part].clone().slice(place.clone());
            if part == input {
                let one = actual.clone().slice(place.clone());
                assert_near(
                    one.clone(),
                    moved[part].clone().slice(place.clone()),
                    tolerance,
                );
                assert!(max_gap(&values(one), &values(before.clone())) > 1.0e-2);
            }
            let restored = actual.slice_assign(place, before);
            assert_eq!(restored.into_data(), plain[part].to_data());
        }
    }
}

/// An edited input gives its head what a changed hidden state would give it, and nothing to others.
#[test]
fn an_edited_input_reaches_one_head_of_one_token() {
    for query_rank in [None, Some(4)] {
        assert_one_head_moves(&layer(query_rank), states(), 1.0e-5);
    }
}

/// Adapters of every matrix take part in what an edited input changes, with the scale of the row.
#[test]
fn edited_inputs_include_the_attached_adapters() {
    let rows = [None, Some([0.5, -2.0])];
    for (query_rank, weights) in [None, Some(4)]
        .into_iter()
        .flat_map(|rank| rows.map(|weights| (rank, weights)))
    {
        let mut layer = layer::<Cpu>(query_rank);
        let projections = [
            layer.q_proj.as_mut(),
            layer.q_a_proj.as_mut(),
            layer.q_b_proj.as_mut(),
            Some(&mut layer.kv_a_proj_with_mqa),
            Some(&mut layer.kv_b_proj),
        ];
        for (projection, salt) in projections.into_iter().zip([11.0, 12.0, 13.0, 14.0, 15.0]) {
            let Some(projection) = projection else {
                continue;
            };
            let [input, output] = projection.weight.val().dims();
            let mut factors = adapter("probe", [input, 2, output], 0.5, salt);
            if let Some(weights) = weights {
                factors.set_row_weights(&weights).unwrap();
            }
            projection.adapters.push(factors);
        }
        assert_one_head_moves(&layer, states(), 2.0e-5);
    }
}

/// Packed matrices are unpacked for the products of single heads.
#[test]
fn edited_inputs_work_with_packed_matrices() {
    let hidden = 32;
    let config = MultiLatentAttentionConfig::new(hidden, 2, 14, 2, 16, 32, Some(32));
    for scheme in [SymmetricQuantization::Q4, SymmetricQuantization::Q8] {
        let mut layer = config.init::<Cpu>(&Default::default()).unwrap();
        layer.q_a_proj = Some(packed([32, 32], scheme, 1.0));
        layer.q_b_proj = Some(packed([32, 32], scheme, 2.0));
        layer.kv_a_proj_with_mqa = packed([32, 34], scheme, 3.0);
        layer.kv_b_proj = packed([32, 60], scheme, 4.0);
        let states = matrix::<Cpu>(6, hidden, 0.7).reshape([2, 3, hidden]);
        let mut hooks = Hooks::new();
        for point in inputs() {
            hooks.edit(point, |copies| copies * 0.5);
        }
        let halved = expanded(&layer, project(&layer, states.clone(), &mut hooks));
        let oracle = layer.project_with_angles(states * 0.5, &angles()).unwrap();
        for (actual, expected) in halved.into_iter().zip(expanded(&layer, oracle)) {
            assert_near(actual, expected, 1.0e-4);
        }
    }
}

/// Half-precision layers keep their dtype, and unedited heads and tokens keep every bit.
#[test]
fn half_precision_heads_keep_dtype_and_unedited_bits() {
    for dtype in [DType::F16, DType::BF16] {
        for query_rank in [None, Some(4)] {
            let layer = layer::<Cpu>(query_rank).map(&mut Cast(dtype));
            for part in expanded(
                &layer,
                layer
                    .project_with_angles(states().cast(dtype), &angles().to_dtype(dtype))
                    .unwrap(),
            ) {
                assert_eq!(part.dtype(), dtype);
            }
            assert_one_head_moves(&layer, states().cast(dtype), 2.0e-2);
        }
    }
}

/// Independent query and key positions rotate the changes of the keys with the shared key.
#[test]
fn separately_rotated_keys_rotate_their_changes() {
    let layer = layer::<Cpu>(None);
    let device = Default::default();
    let positions = |values: [[i32; 3]; 2]| Tensor::<Cpu, 2, Int>::from_ints(values, &device);
    let rope = RopeConfig::new(2, 2, 10_000.0, RopeScaling::None).unwrap();
    let rotated = |projection: MlaProjection<Cpu>| {
        let queries = positions([[0, 1, 2], [3, 4, 5]]);
        let keys = positions([[4, 6, 8], [1, 5, 9]]);
        let projection = projection.with_rotary(queries, keys, rope, 10).unwrap();
        expanded(&layer, projection)
    };
    let mut hooks = Hooks::new();
    move_one_head(&mut hooks, points().key_input());
    let edited = hooks
        .run(layer.activation_points(points()), |hooks| {
            layer.project_with_hooks(states(), states(), points(), hooks)
        })
        .unwrap();
    let [_, edited, _] = rotated(edited);
    let [_, moved, _] = rotated(layer.project_self(moved_states(states())).unwrap());
    let [row, head, token] = PLACE;
    let place = [row..row + 1, head..head + 1, token..token + 1, 0..6];
    assert_near(edited.slice(place.clone()), moved.slice(place), 1.0e-5);
}

/// A shared latent or rotary key that an action edits is what every head expands.
#[test]
fn changes_of_single_heads_add_to_an_edited_latent() {
    let layer = layer::<Cpu>(None);
    let mut hooks = Hooks::new();
    move_one_head(&mut hooks, points().value_input());
    let projection = project(&layer, states(), &mut hooks);
    let change = projection.head_changes.value.clone().unwrap();
    let latents = projection.normalized_latent.clone() * -2.0;
    let edited = layer
        .expand_keys(
            latents.clone(),
            projection.rotated_key.clone(),
            &projection.head_changes,
        )
        .unwrap();
    let (_, shared) = layer.expand_latents(latents).unwrap();
    assert_near(edited.values, shared + change, 0.0);
}

/// Emits a projection of the test states in one scope and returns it with `hooks`' results.
fn emit<B: Backend>(
    layer: &MultiLatentAttention<B>,
    hooks: &mut Hooks<'_, B>,
) -> EmittedProjection<B> {
    hooks
        .run(layer.activation_points(points()), |hooks| {
            let projection =
                layer.project_with_angles_and_hooks(states(), &angles(), points(), hooks)?;
            layer.emit_projection(projection, points(), hooks)
        })
        .unwrap()
}

/// Keys and values are expanded only for an action that reads them, and only a change counts as one.
#[test]
fn keys_and_values_are_expanded_on_request() {
    let layer = layer::<Cpu>(None);
    let plain = emit(&layer, &mut Hooks::new());
    assert!(plain.expanded.is_none() && !plain.is_changed);
    assert!(matches!(plain.own_history(), MlaHistory::Latents { .. }));
    for point in [points().kv_latent(), points().query_latent()] {
        let mut hooks = Hooks::new();
        if point == points().kv_latent() {
            hooks.edit(point, |latent| latent * 2.0);
        }
        let emitted = emit(&layer, &mut hooks);
        assert!(emitted.expanded.is_none() && !emitted.is_changed);
    }
    let [_, keys, values] = expanded(&layer, plain.projection);
    for (point, expected) in [(points().key(), keys), (points().value(), values)] {
        let mut hooks = Hooks::new();
        let capture = hooks.capture(point.clone());
        let emitted = emit(&layer, &mut hooks);
        assert!(emitted.expanded.is_some() && !emitted.is_changed);
        assert!(matches!(emitted.own_history(), MlaHistory::Expanded(_)));
        assert_eq!(
            hooks.get(&capture).unwrap().into_data(),
            expected.into_data()
        );
        let mut hooks = Hooks::new();
        hooks.edit(point.clone(), |tensor| tensor * 2.0);
        assert!(emit(&layer, &mut hooks).is_changed);
    }
    for (point, is_changed) in inputs().into_iter().zip([false, true, true]) {
        let mut hooks = Hooks::new();
        hooks.edit(point.clone(), |copies| copies);
        let emitted = emit(&layer, &mut hooks);
        assert_eq!(emitted.is_changed, is_changed, "{}", point.info().name);
        assert_eq!(emitted.expanded.is_some(), is_changed);
        let mut hooks = Hooks::new();
        hooks.observe(point.clone(), |_| ());
        assert!(
            !emit(&layer, &mut hooks).is_changed,
            "a reader changes nothing"
        );
    }
}

/// Edited queries, keys, and values are what the kernels receive.
#[test]
fn edits_replace_the_emitted_tensors() {
    let layer = layer::<Cpu>(Some(4));
    let [query, keys, values] = expanded(
        &layer,
        layer.project_with_angles(states(), &angles()).unwrap(),
    );
    let mut hooks = Hooks::new();
    for (point, factor) in [
        (points().query(), 2.0),
        (points().key(), 3.0),
        (points().value(), 4.0),
    ] {
        hooks.edit(point, move |tensor| tensor * factor);
    }
    let emitted = emit(&layer, &mut hooks);
    assert_eq!(
        emitted.projection.query().into_data(),
        (query * 2.0).into_data()
    );
    let edited = emitted.expanded.unwrap();
    assert_eq!(edited.keys.into_data(), (keys * 3.0).into_data());
    assert_eq!(edited.values.into_data(), (values * 4.0).into_data());
}

/// Changes of a wrong shape, or in another dtype than F32, are refused by name before attention.
#[test]
fn malformed_changes_are_refused() {
    let layer = layer::<Cpu>(None);
    let projection = layer.project_with_angles(states(), &angles()).unwrap();
    let zeros = |shape: [usize; 4]| Some(Tensor::<Cpu, 4>::zeros(shape, &Default::default()));
    let [heads, content, rotary, value] = SHAPE;
    let changes = |change: Option<Tensor<Cpu, 4>>, field: usize| {
        let mut changes = MlaHeadChanges::default();
        match field {
            0 => changes.content_key = change,
            1 => changes.rotary_key = change,
            _ => changes.value = change,
        }
        changes
    };
    for (field, name, width) in [
        (0, "content_key", content),
        (1, "rotary_key", rotary),
        (2, "value", value),
    ] {
        let attend = |change| {
            let mut projection = projection.clone();
            projection.head_changes = changes(change, field);
            layer.attend(projection, None, None, true)
        };
        attend(zeros([2, heads, 3, width])).unwrap();
        for change in [
            zeros([1, heads, 3, width]),
            zeros([2, heads + 1, 3, width]),
            zeros([2, heads, 2, width]),
            zeros([2, heads, 3, width + 1]),
            zeros([2, heads, 3, width]).map(|change| change.cast(DType::F16)),
        ] {
            let error = attend(change).unwrap_err();
            assert!(
                matches!(&error, Error::Shape { tensor, expected, .. }
                    if tensor == "mla.head_changes" && expected.contains(name)),
                "{error}"
            );
        }
    }
}

/// The gradients at the copies of all heads add up to the gradient of the hidden states.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_at_single_heads_add_up_to_the_states_gradient() {
    use burn::backend::Autodiff;
    /// Differentiable backend of this test.
    type Ad = Autodiff<Cpu>;
    let probe = || Tensor::<Ad, 3>::from_inner(matrix(6, HIDDEN, 8.0).reshape([2, 3, HIDDEN]));
    for query_rank in [None, Some(4)] {
        let layer = layer::<Ad>(query_rank);
        let hidden = states::<Ad>().require_grad();
        let projection = layer
            .project_with_angles(hidden.clone(), &angles())
            .unwrap();
        let plain = layer.attend(projection, None, None, true).unwrap();
        let gradients = (plain.clone() * probe()).sum().backward();
        let expected = hidden.grad(&gradients).unwrap();
        let mut hooks = Hooks::new();
        let copies = inputs().map(|point| hooks.capture_with_grad(point));
        let output = hooks
            .run(layer.activation_points(points()), |hooks| {
                let projection = layer.project_with_angles_and_hooks(
                    hidden.clone(),
                    &angles(),
                    points(),
                    hooks,
                )?;
                layer.attend_with_hooks(projection, None, None, true, points(), hooks)
            })
            .unwrap();
        assert_eq!(output.to_data(), plain.into_data());
        let gradients = (output * probe()).sum().backward();
        assert_near(hidden.grad(&gradients).unwrap(), expected.clone(), 1.0e-4);
        let whole = copies
            .iter()
            .map(|copies| {
                let gradient = hooks.gradient(copies, &gradients).unwrap();
                gradient.sum_dim(1).squeeze_dim::<3>(1)
            })
            .reduce(|sum, gradient| sum + gradient)
            .unwrap();
        assert_near(whole, expected, 1.0e-4);
    }
}
