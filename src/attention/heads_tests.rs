//! Per-head inputs, outputs, and matrices, each compared with a direct computation.

use core::cell::RefCell;

use burn::{
    backend::Flex,
    module::Param,
    tensor::{DType, Tensor},
};

use super::*;
use crate::{
    attention::{AttentionPrecisionMode, GroupedQueryAttentionConfig, QueryKeyNormScope},
    checkpoint::quantization::SymmetricQuantization,
    intervention::{KeyAxis, Layer, PassLayout, PointInfo, SequencePlan},
    models::shared::test_support::max_gap,
    projection::test_support::{adapter, matrix, packed},
};

/// Deterministic F32 CPU backend of these tests.
type Cpu = Flex<f32, i32>;

/// Width of the hidden states.
const HIDDEN: usize = 8;
/// Query heads, key/value heads, and channels per head of the test layer.
const SHAPE: [usize; 3] = [4, 2, 3];

/// Projection with distinct reproducible weights and biases per `salt`.
fn projection<B: Backend>(input: usize, output: usize, salt: f32) -> Projection<B> {
    let bias = matrix(1, output, salt + 40.0).reshape([output]);
    Projection::new(
        Param::from_tensor(matrix(input, output, salt)),
        Some(Param::from_tensor(bias)),
    )
}

/// Attention whose four query heads share two key/value heads, with biases everywhere.
fn attention<B: Backend>(
    config: impl FnOnce(&mut GroupedQueryAttentionConfig),
) -> GroupedQueryAttention<B> {
    let [heads, shared, width] = SHAPE;
    let mut settings = GroupedQueryAttentionConfig::new(HIDDEN, heads, shared, width);
    settings.bias = true;
    config(&mut settings);
    let mut attention = settings.init::<B>(&Default::default()).unwrap();
    let gated = 1 + usize::from(settings.output_gate != AttentionOutputGate::None);
    attention.q_proj = projection(HIDDEN, heads * width * gated, 1.0);
    attention.k_proj = projection(HIDDEN, shared * width, 2.0);
    attention.v_proj = projection(HIDDEN, shared * width, 3.0);
    attention.o_proj = projection(heads * width, HIDDEN, 4.0);
    attention
}

/// The layers that split their heads differently: plain, gated, and with normalized queries and keys.
fn layers() -> Vec<GroupedQueryAttention<Cpu>> {
    vec![
        attention(|_| ()),
        attention(|config| config.output_gate = AttentionOutputGate::Sigmoid),
        attention(|config| config.output_gate = AttentionOutputGate::Silu),
        attention(|config| config.query_key_norm_epsilon = Some(1.0e-6)),
        attention(|config| {
            config.query_key_norm_epsilon = Some(1.0e-6);
            config.query_key_norm_scope = QueryKeyNormScope::FullWidth;
        }),
    ]
}

/// Two rows of three hidden states.
fn states<B: Backend>() -> Tensor<B, 3> {
    matrix(6, HIDDEN, 0.7).reshape([2, 3, HIDDEN])
}

/// Addresses of the layer under test.
fn points() -> AttentionPoints {
    Layer::decoder(0).self_attention()
}

/// Reads a tensor's numbers as F32.
fn values<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().to_vec::<f32>().unwrap()
}

/// Requires two tensors to have one shape and to agree within `tolerance`.
#[track_caller]
fn assert_near<B: Backend, const D: usize>(
    actual: Tensor<B, D>,
    expected: Tensor<B, D>,
    tolerance: f32,
) {
    assert_eq!(actual.dims(), expected.dims());
    let gap = max_gap(&values(actual), &values(expected));
    assert!(gap <= tolerance, "{gap} exceeds {tolerance}");
}

/// Projects and attends causally inside one scope of the layer's own catalog.
fn run<B: Backend>(
    attention: &GroupedQueryAttention<B>,
    hidden: Tensor<B, 3>,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, 3>> {
    let points = points();
    hooks.run(attention.activation_points(points), |hooks| {
        let projection = attention.project_self_with_hooks(hidden, points, hooks)?;
        attention.attend_with_hooks(projection, None, None, true, points, hooks)
    })
}

/// The same computation without hooks.
fn run_plain<B: Backend>(
    attention: &GroupedQueryAttention<B>,
    hidden: Tensor<B, 3>,
) -> Tensor<B, 3> {
    let projection = attention.project_self(hidden).unwrap();
    attention.attend(projection, None, None, true).unwrap()
}

/// Returns the entries of a projection that belong to `input`, `[batch, head, token, width]`.
///
/// A gated layer's queries include their gate, because both read the query input.
fn projected(projection: AttentionProjection<Cpu>, input: usize) -> Tensor<Cpu, 4> {
    match input {
        0 => match projection.gate {
            Some(gate) => {
                let [batch, heads, tokens, width] = projection.query.dims();
                let gate = gate.reshape([batch, tokens, heads, width]).swap_dims(1, 2);
                Tensor::cat(vec![projection.query, gate], 3)
            }
            None => projection.query,
        },
        1 => projection.key,
        _ => projection.value,
    }
}

/// Every head reads the hidden state, the heads add up to the output, and reading changes nothing.
#[test]
fn captured_heads_read_the_state_and_sum_to_the_output() {
    for attention in layers() {
        let hidden = states::<Cpu>();
        let mut hooks = Hooks::new();
        let inputs = [
            points().query_input(),
            points().key_input(),
            points().value_input(),
        ]
        .map(|point| hooks.capture(point));
        let outputs = hooks.capture(points().head_output());
        let output = run(&attention, hidden.clone(), &mut hooks).unwrap();
        assert_eq!(
            output.to_data(),
            run_plain(&attention, hidden.clone()).into_data()
        );
        let [heads, shared, _] = SHAPE;
        for (input, heads) in inputs.iter().zip([heads, shared, shared]) {
            let copies = hidden.clone().unsqueeze_dim::<4>(1).repeat_dim(1, heads);
            assert_eq!(hooks.get(input).unwrap().into_data(), copies.into_data());
        }
        let bias = attention.o_proj.bias.as_ref().unwrap().val();
        let sum = hooks.get(&outputs).unwrap().sum_dim(1).squeeze_dim::<3>(1);
        assert_near(sum + bias.unsqueeze(), output, 2.0e-6);
    }
}

/// An edited input gives its head what a changed hidden state would give it, and nothing to others.
///
/// Full-width query/key norms mix the heads of a token, so there the other heads of
/// the edited token change with it; everything else keeps every bit.
#[test]
fn an_edited_input_reaches_one_head_of_one_token() {
    let direction = || matrix::<Cpu>(1, HIDDEN, 9.0).reshape([1, 1, 1, HIDDEN]);
    let (row, head, token) = (1, 1, 2);
    for attention in layers() {
        let hidden = states::<Cpu>();
        let plain = attention.project_self(hidden.clone()).unwrap();
        // The oracle changes the whole hidden state of the token for every head.
        let moved = hidden.clone().slice_assign(
            [row..row + 1, token..token + 1, 0..HIDDEN],
            hidden
                .clone()
                .slice([row..row + 1, token..token + 1, 0..HIDDEN])
                + direction().squeeze_dim(0),
        );
        let moved = attention.project_self(moved).unwrap();
        for (input, point) in [
            points().query_input(),
            points().key_input(),
            points().value_input(),
        ]
        .into_iter()
        .enumerate()
        {
            let mut hooks = Hooks::new();
            hooks.edit(point, |copies| {
                let place = [row..row + 1, head..head + 1, token..token + 1, 0..HIDDEN];
                let edited = copies.clone().slice(place.clone()) + direction();
                copies.slice_assign(place, edited)
            });
            let edited = hooks
                .run(attention.activation_points(points()), |hooks| {
                    attention.project_self_with_hooks(hidden.clone(), points(), hooks)
                })
                .unwrap();
            let mixes_heads = input < 2
                && attention.query_norm.is_some()
                && attention.query_key_norm_scope == QueryKeyNormScope::FullWidth;
            for other in 0..3 {
                let actual = projected(edited.clone(), other);
                let before = projected(plain.clone(), other);
                let [rows, heads, tokens, width] = actual.dims();
                for (r, h, t) in (0..rows)
                    .flat_map(|r| (0..heads).flat_map(move |h| (0..tokens).map(move |t| (r, h, t))))
                {
                    let place = [r..r + 1, h..h + 1, t..t + 1, 0..width];
                    let actual = actual.clone().slice(place.clone());
                    let before = before.clone().slice(place.clone());
                    if other != input || (r, t) != (row, token) || h != head && !mixes_heads {
                        assert_eq!(actual.into_data(), before.into_data());
                    } else if h == head && !mixes_heads {
                        let expected = projected(moved.clone(), other).slice(place);
                        assert_near(actual.clone(), expected, 1.0e-5);
                        assert!(max_gap(&values(actual), &values(before)) > 1.0e-2);
                    }
                }
            }
        }
    }
}

/// Removing one head subtracts exactly its term, and other tokens keep every bit.
#[test]
fn an_edited_output_changes_only_its_own_term() {
    for attention in layers() {
        let hidden = states::<Cpu>();
        let plain = run_plain(&attention, hidden.clone());
        let place = [0..1, 2..3, 1..2, 0..HIDDEN];
        let mut hooks = Hooks::new();
        let terms = hooks.capture(points().head_output());
        hooks.edit(points().head_output(), |terms| {
            let removed = terms.clone().slice(place.clone()).zeros_like();
            terms.slice_assign(place.clone(), removed)
        });
        let edited = run(&attention, hidden, &mut hooks).unwrap();
        let term = hooks.get(&terms).unwrap().slice(place.clone());
        let at = [0..1, 1..2, 0..HIDDEN];
        assert_near(
            edited.clone().slice(at.clone()),
            plain.clone().slice(at) - term.squeeze_dim(1),
            1.0e-6,
        );
        for (row, token) in [(0, 0), (0, 2), (1, 0), (1, 1), (1, 2)] {
            let at = [row..row + 1, token..token + 1, 0..HIDDEN];
            assert_eq!(
                edited.clone().slice(at.clone()).into_data(),
                plain.clone().slice(at).into_data()
            );
        }
    }
}

/// A pass that computes the head contexts tells the shape of the outputs it leaves out.
#[test]
fn outputs_that_a_pass_leaves_out_keep_their_shape() {
    let attention = attention::<Cpu>(|_| ());
    let [heads, _, width] = SHAPE;
    let mut hooks = Hooks::new();
    let context = hooks.capture(points().head_context());
    let padding = hooks.capture(points().head_output().token(3));
    // The pass computes three of the four columns, and nobody reads an output of theirs.
    let passes = hooks.run_passes(
        attention.activation_points(points()),
        SequencePlan::new(4),
        |hooks| {
            let layout = || Ok(PassLayout::dense(3, &[0, 0]));
            hooks.run_pass(Vec::new, layout, |hooks| {
                assert!(!hooks.needs_point(points().head_output().info()));
                let projection = attention.project_self_with_hooks(states(), points(), hooks)?;
                let keys = || Ok(KeyAxis::dense());
                hooks.with_keys(keys, |hooks| {
                    attention.attend_with_hooks(projection, None, None, true, points(), hooks)
                })
            })?;
            hooks.skip_columns(1)
        },
    );
    passes.unwrap();
    assert_eq!(hooks.get(&context).unwrap().dims(), [2, heads, 4, width]);
    let padding = hooks.get(&padding).unwrap();
    assert_eq!(padding.dims(), [2, heads, 1, HIDDEN]);
    assert!(values(padding).iter().all(|value| *value == 0.0));
}

/// The gate point is the factor of the head contexts; a factor of one removes the gate.
#[test]
fn the_gate_point_is_the_factor_of_every_head() {
    for kind in [AttentionOutputGate::Sigmoid, AttentionOutputGate::Silu] {
        let attention = attention::<Cpu>(|config| config.output_gate = kind);
        let hidden = states::<Cpu>();
        let raw = attention
            .project_self(hidden.clone())
            .unwrap()
            .gate
            .unwrap();
        let mut hooks = Hooks::new();
        let factor = hooks.capture(points().output_gate());
        let context = hooks.capture(points().head_context());
        let terms = hooks.capture(points().head_output());
        let gated = run(&attention, hidden.clone(), &mut hooks).unwrap();
        assert_eq!(
            gated.to_data(),
            run_plain(&attention, hidden.clone()).into_data()
        );
        let factor = hooks.get(&factor).unwrap();
        let expected = match kind {
            AttentionOutputGate::Sigmoid => burn::tensor::activation::sigmoid(raw),
            _ => burn::tensor::activation::silu(raw),
        };
        let [heads, _, width] = SHAPE;
        assert_near(
            factor.clone(),
            expected.reshape([2, 3, heads, width]).swap_dims(1, 2),
            1.0e-6,
        );
        let context = hooks.get(&context).unwrap();
        let matrices = attention.weights().unwrap().output;
        assert_near(
            hooks.get(&terms).unwrap(),
            (context.clone() * factor).matmul(matrices.unsqueeze()),
            1.0e-6,
        );
        let mut open = Hooks::new();
        open.edit(points().output_gate(), |factor| factor.ones_like());
        let ungated = run(&attention, hidden, &mut open).unwrap();
        let expected = operations::linear(crate::attention::join_heads(context), &attention.o_proj);
        assert_near(ungated, expected.unwrap(), 1.0e-6);
    }
}

/// The returned matrices and biases compute every projection and every head's term.
#[test]
fn weights_reproduce_the_layer_head_by_head() {
    let [heads, shared, width] = SHAPE;
    for attention in layers() {
        let weights = attention.weights().unwrap();
        assert_eq!(weights.heads(), heads);
        assert_eq!(weights.query.dims(), [heads, HIDDEN, width]);
        assert_eq!(weights.key.dims(), [shared, HIDDEN, width]);
        assert_eq!(weights.output.dims(), [heads, width, HIDDEN]);
        let gated = attention.output_gate != AttentionOutputGate::None;
        assert_eq!(
            [weights.gate.is_some(), weights.gate_bias.is_some()],
            [gated; 2]
        );
        let hidden = states::<Cpu>();
        // Norms come after the projection, so the matrices describe a layer without them.
        let mut bare = attention.clone();
        (bare.query_norm, bare.key_norm) = (None, None);
        let projection = bare.project_self(hidden.clone()).unwrap();
        let project = |matrices: &Tensor<Cpu, 3>, biases: &Option<Tensor<Cpu, 2>>| {
            hidden
                .clone()
                .unsqueeze_dim::<4>(1)
                .matmul(matrices.clone().unsqueeze())
                + biases.clone().unwrap().unsqueeze_dim::<3>(1).unsqueeze()
        };
        let query = project(&weights.query, &weights.query_bias);
        assert_near(query, projection.query, 2.0e-6);
        let key = project(&weights.key, &weights.key_bias);
        assert_near(key, projection.key, 2.0e-6);
        let value = project(&weights.value, &weights.value_bias);
        assert_near(value.clone(), projection.value, 2.0e-6);
        if let (Some(gate), Some(raw)) = (&weights.gate, projection.gate) {
            let raw = raw.reshape([2, 3, heads, width]).swap_dims(1, 2);
            assert_near(project(gate, &weights.gate_bias), raw, 2.0e-6);
        }
        let bias = attention.o_proj.bias.as_ref().unwrap().val();
        assert_eq!(
            weights.output_bias.clone().unwrap().into_data(),
            bias.into_data()
        );
        for (head, partner) in [0, 0, 1, 1].into_iter().enumerate() {
            assert_eq!(weights.key_value_head(head).unwrap(), partner);
            let of = |matrices: &Tensor<Cpu, 3>, head| one_head(matrices, head);
            assert_near(
                weights.ov(head).unwrap(),
                of(&weights.value, partner).matmul(of(&weights.output, head)),
                0.0,
            );
            // `x QK yᵀ` is the product of the query and the key without their biases.
            let (x, y) = (matrix::<Cpu>(1, HIDDEN, 5.0), matrix::<Cpu>(1, HIDDEN, 6.0));
            let score = x
                .clone()
                .matmul(weights.qk(head).unwrap())
                .matmul(y.clone().transpose());
            let query = x.matmul(of(&weights.query, head));
            let key = y.matmul(of(&weights.key, partner));
            assert_near(score, query.matmul(key.transpose()), 1.0e-5);
        }
    }
}

/// A head that does not exist is an error that names both numbers.
#[test]
fn missing_heads_are_refused() {
    let weights = attention::<Cpu>(|_| ()).weights().unwrap();
    for error in [
        weights.key_value_head(4).unwrap_err(),
        weights.ov(4).unwrap_err(),
        weights.qk(usize::MAX).unwrap_err(),
    ] {
        let message = error.to_string();
        assert!(message.contains("does not exist"), "{message}");
        assert!(message.contains("has 4"), "{message}");
    }
}

/// Adapters count: in the matrices, in every head's term, and in what an edited input yields.
#[test]
fn heads_include_the_attached_adapters() {
    let [heads, shared, width] = SHAPE;
    let plain = attention::<Cpu>(|_| ());
    let mut adapted = plain.clone();
    let input = |output, salt| adapter::<Cpu>("probe", [HIDDEN, 2, output], 0.5, salt);
    adapted.q_proj.adapters.push(input(heads * width, 11.0));
    adapted.k_proj.adapters.push(input(shared * width, 12.0));
    adapted.v_proj.adapters.push(input(shared * width, 13.0));
    let output = adapter::<Cpu>("probe", [heads * width, 2, HIDDEN], 0.5, 14.0);
    adapted.o_proj.adapters.push(output);
    let weights = adapted.weights().unwrap();
    let hidden = states::<Cpu>();
    let projection = adapted.project_self(hidden.clone()).unwrap();
    let query = hidden
        .clone()
        .unsqueeze_dim::<4>(1)
        .matmul(weights.query.clone().unsqueeze())
        + weights
            .query_bias
            .clone()
            .unwrap()
            .unsqueeze_dim::<3>(1)
            .unsqueeze();
    assert_near(query, projection.query, 2.0e-6);
    let gap = max_gap(
        &values(weights.query),
        &values(plain.weights().unwrap().query),
    );
    assert!(gap > 1.0e-2, "the adapter changes the query matrix");
    let mut hooks = Hooks::new();
    let terms = hooks.capture(points().head_output());
    let result = run(&adapted, hidden.clone(), &mut hooks).unwrap();
    let sum = hooks.get(&terms).unwrap().sum_dim(1).squeeze_dim::<3>(1);
    let bias = weights.output_bias.unwrap().unsqueeze();
    assert_near(sum + bias, result, 2.0e-6);
    // Editing every head's input alike is editing the hidden state.
    let mut hooks = Hooks::new();
    for point in [
        points().query_input(),
        points().key_input(),
        points().value_input(),
    ] {
        hooks.edit(point, |copies| copies * 0.5);
    }
    let halved = run(&adapted, hidden.clone(), &mut hooks).unwrap();
    assert_near(halved, run_plain(&adapted, hidden * 0.5), 5.0e-6);
}

/// Adapters with a scale per row must fit the matrix and the batch they are used with.
#[test]
fn row_adapters_that_do_not_fit_are_refused() {
    let [heads, _, width] = SHAPE;
    let output = heads * width;
    let products = |shape, scale, dtype| {
        let mut factors = adapter::<Cpu>("probe", shape, scale, 11.0);
        factors.set_row_weights(&[1.0, 0.5]).unwrap();
        let mut projection = projection::<Cpu>(HIDDEN, output, 1.0);
        projection.adapters.push(factors);
        HeadProducts::of_input(&projection, heads, dtype)
            .and_then(|products| {
                let states = |rows| matrix(rows * heads, HIDDEN, 0.3);
                products.multiply(states(2).cast(dtype).reshape([2, heads, 1, HIDDEN]))?;
                products.multiply(states(3).cast(dtype).reshape([3, heads, 1, HIDDEN]))
            })
            .unwrap_err()
            .to_string()
    };
    let fitting = [HIDDEN, 2, output];
    for (message, reason) in [
        (products(fitting, 0.5, DType::F32), "row"),
        (products([HIDDEN + 1, 2, output], 0.5, DType::F32), "down"),
        (products([HIDDEN, 2, output + heads], 0.5, DType::F32), "up"),
        (products(fitting, 1.0e6, DType::F16), "F16"),
    ] {
        assert!(message.contains("probe"), "{message}");
        assert!(message.contains(reason), "{message}");
    }
}

/// Packed layers give the same points and dense matrices, and a head can still be edited.
#[test]
fn packed_layers_are_unpacked_for_single_heads() {
    for scheme in [SymmetricQuantization::Q4, SymmetricQuantization::Q8] {
        let mut attention = GroupedQueryAttentionConfig::new(32, 4, 2, 8)
            .init::<Cpu>(&Default::default())
            .unwrap();
        attention.q_proj = packed([32, 32], scheme, 1.0);
        attention.k_proj = packed([32, 16], scheme, 2.0);
        attention.v_proj = packed([32, 16], scheme, 3.0);
        attention.o_proj = packed([32, 32], scheme, 4.0);
        let weights = attention.weights().unwrap();
        assert_eq!(weights.query.dtype(), DType::F32);
        let unpacked = attention.v_proj.weight.val().dequantize();
        let [shared, channels, width] = weights.value.dims();
        assert_near(
            weights
                .value
                .swap_dims(0, 1)
                .reshape([channels, shared * width]),
            unpacked,
            0.0,
        );
        let hidden = matrix::<Cpu>(6, 32, 0.7).reshape([2, 3, 32]);
        let mut hooks = Hooks::new();
        let terms = hooks.capture(points().head_output());
        let output = run(&attention, hidden.clone(), &mut hooks).unwrap();
        assert_eq!(
            output.to_data(),
            run_plain(&attention, hidden.clone()).into_data()
        );
        let sum = hooks.get(&terms).unwrap().sum_dim(1).squeeze_dim::<3>(1);
        assert_near(sum, output, 1.0e-5);
        let mut hooks = Hooks::new();
        for point in [
            points().query_input(),
            points().key_input(),
            points().value_input(),
        ] {
            hooks.edit(point, |copies| copies * 0.5);
        }
        let halved = run(&attention, hidden.clone(), &mut hooks).unwrap();
        assert_near(halved, run_plain(&attention, hidden * 0.5), 1.0e-5);
    }
}

/// Half-precision layers keep their dtype, and a capture or an edit of one head no other bits.
#[test]
fn half_precision_heads_keep_dtype_and_unedited_bits() {
    for dtype in [DType::F16, DType::BF16] {
        let mut attention = attention::<Cpu>(|_| ());
        for projection in [
            &mut attention.q_proj,
            &mut attention.k_proj,
            &mut attention.v_proj,
            &mut attention.o_proj,
        ] {
            projection.weight = projection.weight.clone().map(|weight| weight.cast(dtype));
            projection.bias = projection
                .bias
                .clone()
                .map(|bias| bias.map(|bias| bias.cast(dtype)));
        }
        assert_eq!(attention.weights().unwrap().query.dtype(), dtype);
        let hidden = states::<Cpu>().cast(dtype);
        let plain = run_plain(&attention, hidden.clone());
        let mut hooks = Hooks::new();
        let input = hooks.capture(points().value_input());
        let terms = hooks.capture(points().head_output());
        hooks.edit(points().head_output(), |terms| {
            let place = [0..1, 0..1, 2..3, 0..HIDDEN];
            let doubled = terms.clone().slice(place.clone()) * 2.0;
            terms.slice_assign(place, doubled)
        });
        let edited = run(&attention, hidden, &mut hooks).unwrap();
        assert_eq!(edited.dtype(), dtype);
        assert_eq!(hooks.get(&input).unwrap().dtype(), dtype);
        assert_eq!(hooks.get(&terms).unwrap().dtype(), dtype);
        let row =
            |output: &Tensor<Cpu, 3>, row: usize| output.clone().narrow(0, row, 1).into_data();
        assert_ne!(row(&edited, 0), row(&plain, 0));
        assert_eq!(row(&edited, 1), row(&plain, 1));
    }
}

/// The catalog names every emission once, in order, with the right sizes, in both precision modes.
#[test]
fn the_catalog_describes_every_emission_in_order() {
    for precision in [
        AttentionPrecisionMode::BackendDefault,
        AttentionPrecisionMode::EagerFp32Softmax,
    ] {
        for (gate, sinks) in [
            (AttentionOutputGate::None, false),
            (AttentionOutputGate::Sigmoid, false),
            (AttentionOutputGate::None, true),
        ] {
            let attention = attention::<Cpu>(|config| {
                config.output_gate = gate;
                config.attention_sinks = sinks;
                config.precision_mode = precision;
            });
            let catalog = attention.activation_points(points());
            assert_eq!(
                catalog.len(),
                10 + usize::from(sinks) + usize::from(gate != AttentionOutputGate::None)
            );
            let seen = RefCell::new(Vec::new());
            let mut hooks = Hooks::new();
            for point in &catalog {
                match point.rank() {
                    3 => observe::<3>(&mut hooks, point, &seen),
                    _ => observe::<4>(&mut hooks, point, &seen),
                }
            }
            run(&attention, states(), &mut hooks).unwrap();
            drop(hooks);
            let listed: Vec<String> = catalog.iter().map(|point| point.name.clone()).collect();
            assert_eq!(seen.into_inner(), listed);
        }
    }
}

/// Records the name of `point` when it is emitted, after checking the stated sizes.
fn observe<'a, const D: usize>(
    hooks: &mut Hooks<'a, Cpu>,
    point: &PointInfo,
    seen: &'a RefCell<Vec<String>>,
) {
    let point = point.clone();
    let address = Point::<D>::try_from(point.clone()).unwrap();
    hooks.observe(address, move |tensor| {
        for (axis, extent) in point.axes.iter().zip(tensor.dims()) {
            if let Some(stated) = point.size(*axis) {
                assert_eq!(stated, extent, "{} {axis:?}", point.name);
            }
        }
        seen.borrow_mut().push(point.name.clone());
    });
}

/// Reads the shape and the row-major numbers of a capture.
type Reader = Box<dyn Fn(&Hooks<'_, Cpu>) -> (Vec<usize>, Vec<f32>)>;

/// Captures one token of a point of any rank.
fn capture_token(hooks: &mut Hooks<'_, Cpu>, point: &PointInfo, token: usize) -> Reader {
    /// Captures it at a point of known rank.
    fn typed<const D: usize>(
        hooks: &mut Hooks<'_, Cpu>,
        point: &PointInfo,
        token: usize,
    ) -> Reader {
        let point = Point::<D>::try_from(point.clone()).unwrap();
        let capture = hooks.capture(point.token(token));
        Box::new(move |hooks| {
            let read = hooks.get(&capture).unwrap();
            (read.dims().to_vec(), values(read))
        })
    }
    match point.rank() {
        3 => typed::<3>(hooks, point, token),
        _ => typed::<4>(hooks, point, token),
    }
}

/// A pass tells the shape of every point that it leaves out, whatever else it computes.
///
/// No row has a second token, so only the first pass can describe what a capture there looks
/// like. That pass computes one other point at a time, and each needs another part of the
/// layer.
#[test]
fn every_point_left_out_tells_its_shape() {
    let mut layers = layers();
    layers.push(attention(|config| config.attention_sinks = true));
    for attention in layers {
        let catalog = attention.activation_points(points());
        let capture_second = |hooks: &mut Hooks<'_, Cpu>| {
            let captures = catalog.iter().map(|point| capture_token(hooks, point, 1));
            captures.collect::<Vec<_>>()
        };
        let mut complete = Hooks::new();
        let computed = capture_second(&mut complete);
        run(&attention, states().narrow(1, 0, 2), &mut complete).unwrap();
        for wanted in &catalog {
            let mut hooks = Hooks::new();
            let first = capture_token(&mut hooks, wanted, 0);
            let second = capture_second(&mut hooks);
            hooks
                .run_passes(catalog.clone(), SequencePlan::new(2), |hooks| {
                    let layout = || Ok(PassLayout::dense(1, &[0; 2]));
                    let _output = hooks.run_pass(Vec::new, layout, |hooks| {
                        let hidden = states().narrow(1, 0, 1);
                        let projection =
                            attention.project_self_with_hooks(hidden, points(), hooks)?;
                        let projection = projection.with_hooks(points(), hooks)?;
                        let keys = || Ok(KeyAxis::dense());
                        hooks.with_keys(keys, |hooks| {
                            let points = points();
                            attention.attend_cached_with_hooks(
                                projection, None, None, true, points, hooks,
                            )
                        })
                    })?;
                    hooks.skip_columns(1)
                })
                .unwrap();
            let (_, numbers) = first(&hooks);
            assert!(numbers.iter().any(|number| *number != 0.0));
            for (point, (second, computed)) in catalog.iter().zip(second.iter().zip(&computed)) {
                let (shape, numbers) = second(&hooks);
                let context = format!("{} beside {}", point.name, wanted.name);
                assert_eq!(shape, computed(&complete).0, "{context}");
                assert!(numbers.iter().all(|number| *number == 0.0), "{context}");
            }
        }
    }
}

/// A state of the wrong width is refused as without hooks, before any action runs.
#[test]
fn malformed_states_are_refused_before_hooks_run() {
    let attention = attention::<Cpu>(|_| ());
    let mut hooks = Hooks::new();
    hooks.observe(points().query_input(), |_| panic!("no head may run"));
    let wide = Tensor::<Cpu, 3>::zeros([1, 2, HIDDEN + 1], &Default::default());
    let error = hooks
        .run(attention.activation_points(points()), |hooks| {
            attention.project_self_with_hooks(wide.clone(), points(), hooks)
        })
        .unwrap_err();
    let plain = attention.project_self(wide).unwrap_err();
    assert!(error.to_string().contains(&plain.to_string()), "{error}");
}

/// Gradients at the copies add up to the gradient of the state, and every head's term sees the output's.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_at_single_heads_match_the_whole_layer() {
    use burn::backend::Autodiff;
    /// Differentiable backend of this test.
    type Ad = Autodiff<Cpu>;
    for gate in [AttentionOutputGate::None, AttentionOutputGate::Sigmoid] {
        let attention = attention::<Ad>(|config| config.output_gate = gate);
        let probe = || Tensor::<Ad, 3>::from_inner(matrix(6, HIDDEN, 8.0).reshape([2, 3, HIDDEN]));
        let hidden = states::<Ad>().require_grad();
        let expected = (run_plain(&attention, hidden.clone()) * probe())
            .sum()
            .backward();
        let expected = hidden.grad(&expected).unwrap();
        let mut hooks = Hooks::new();
        let inputs = [
            points().query_input(),
            points().key_input(),
            points().value_input(),
        ]
        .map(|point| hooks.capture_with_grad(point));
        let terms = hooks.capture_with_grad(points().head_output());
        let output = run(&attention, hidden.clone(), &mut hooks).unwrap();
        assert_eq!(
            output.to_data(),
            run_plain(&attention, hidden.clone()).into_data()
        );
        let gradients = (output * probe()).sum().backward();
        assert_near(hidden.grad(&gradients).unwrap(), expected.clone(), 1.0e-5);
        let whole = inputs
            .iter()
            .map(|input| {
                let copies = hooks.gradient(input, &gradients).unwrap();
                copies.sum_dim(1).squeeze_dim::<3>(1)
            })
            .reduce(|sum, gradient| sum + gradient)
            .unwrap();
        assert_near(whole, expected, 1.0e-5);
        let terms = hooks.gradient(&terms, &gradients).unwrap();
        let every_head = probe()
            .inner()
            .unsqueeze_dim::<4>(1)
            .repeat_dim(1, SHAPE[0]);
        assert_near(terms, every_head, 1.0e-6);
    }
}

/// An autodiff backend cannot unpack a packed matrix, so it says so instead of panicking.
#[cfg(feature = "autodiff")]
#[test]
fn packed_matrices_are_refused_on_an_autodiff_backend() {
    /// Differentiable backend of this test.
    type Ad = burn::backend::Autodiff<Cpu>;
    let mut attention = GroupedQueryAttentionConfig::new(32, 4, 2, 8)
        .init::<Ad>(&Default::default())
        .unwrap();
    attention.q_proj = crate::projection::test_support::packed_on_autodiff([32, 32]);
    let error = attention.weights().unwrap_err();
    assert!(matches!(error, Error::BackendCapability(_)), "{error}");
    assert!(error.to_string().contains("inner backend"), "{error}");
}
