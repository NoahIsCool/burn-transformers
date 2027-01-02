//! The contract of the expert points, checked on whole models of any family.
//!
//! [`crate::moe::host`] evaluates a sparse layer from its equations. A family describes
//! its layers with it, and [`assert_experts_conform`] checks
//!
//! | what | against |
//! | --- | --- |
//! | the catalog around the experts | the order of emission |
//! | logits of the tokens in a pass with all captures | every bit of a pass without hooks |
//! | IDs, weights, neurons, and outputs of every token | the equations |
//! | the sum over the slots | every bit of the layer's routed output |
//! | padding | zero, and no effect of an edit |
//! | rows padded left and right | the same rows alone |
//! | blocks run one at a time | the equations |
//! | one changed slot | the change of the layer's output and of nothing before it |
//!
//! `assert_expert_gradients_conform` compares gradients with edits.
//! [`assert_deep_experts_conform`] suits checkpoints: it runs one block at a time and leaves
//! out the comparisons of whole passes.

use burn::tensor::{Tensor, TensorData, backend::Backend};

use super::test_support::{TestBackend, mask_from_rows};
use crate::{
    CausalLmInput, CausalLmOutput, ForwardOptions, LogitsSelection,
    architecture::{HookedModel, StagedModel, TokenMask, bool_tensor_from_values},
    intervention::{Axis, Hooks, Layer, PointInfo},
    layout::insert_axis,
    moe::host::{LayerValues, SparseLayer, assert_close},
};

/// A causal model whose stateless and staged passes take hooks.
pub(crate) trait Model<B: Backend>:
    HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>> + StagedModel<B>
{
}

impl<B: Backend, M> Model<B> for M where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>> + StagedModel<B>
{
}

/// Rows of one batch; `None` is a column without a token.
pub(crate) type Rows = [Vec<Option<i64>>];

/// Builds the model input of some rows of equal width.
pub(super) fn input<B: Backend>(rows: &Rows) -> CausalLmInput<B> {
    let shape = [rows.len(), rows[0].len()];
    let tokens = rows.iter().flatten().map(|token| token.unwrap_or(0));
    let tokens = TensorData::new(tokens.collect::<Vec<_>>(), shape);
    let device = Default::default();
    let input = CausalLmInput::new(Tensor::from_data(tokens, &device));
    let valid = valid(rows).concat();
    if valid.iter().all(|&valid| valid) {
        return input;
    }
    input.with_mask(TokenMask::new(bool_tensor_from_values(
        valid, shape, &device,
    )))
}

/// Tells which columns of each row hold a token.
pub(super) fn valid(rows: &Rows) -> Vec<Vec<bool>> {
    let row = |row: &Vec<Option<i64>>| row.iter().map(Option::is_some).collect();
    rows.iter().map(row).collect()
}

/// Sets the padding of `[batch, token, channel]` values of some rows to zero.
///
/// What a model computes at padding means nothing, and most families zero a padded
/// activation as soon as an action reads its point.
fn blank_padding<B: Backend>(values: Tensor<B, 3>, rows: &Rows) -> Tensor<B, 3> {
    let tokens = mask_from_rows::<B>(&valid(rows)).as_tensor().clone();
    let padding = insert_axis::<_, 2, 3, _>(tokens.bool_not(), 2).expand(values.dims());
    values.mask_fill(padding, 0.0)
}

/// Runs the model on some rows and returns `[batch, token, vocabulary]` logits, zero at padding.
pub(super) fn logits<B: Backend, M: Model<B>>(
    model: &M,
    rows: &Rows,
    hooks: &mut Hooks<'_, B>,
) -> Tensor<B, 3> {
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    };
    let output = model.forward_with_hooks(input(rows), &options, hooks);
    blank_padding(output.unwrap().logits, rows)
}

/// Pads two texts to one width, the first on the left and the second on the right.
pub(crate) fn padded(first: &[i64], second: &[i64]) -> Vec<Vec<Option<i64>>> {
    let width = first.len().max(second.len()) + 1;
    let tokens = |text: &[i64]| text.iter().copied().map(Some).collect::<Vec<_>>();
    let blank = |text: &[i64]| vec![None; width - text.len()];
    vec![
        [blank(first), tokens(first)].concat(),
        [tokens(second), blank(second)].concat(),
    ]
}

/// Checks the points of every described layer; see the module documentation.
///
/// `rows` is a batch with padding. `tolerance` bounds the difference from the F64
/// equations and between padded and unpadded rows, relative above one.
pub(crate) fn assert_experts_conform<M: Model<TestBackend>>(
    model: &M,
    layers: &[SparseLayer],
    rows: &Rows,
    tolerance: f64,
) {
    assert_catalog(&model.activation_points().unwrap(), layers);
    let plain = logits(model, rows, &mut Hooks::new()).into_data();
    let seen = capture(model, layers, rows, Some(&plain));
    for (layer, values) in layers.iter().zip(&seen) {
        layer.assert_matches(values, &valid(rows), tolerance);
    }
    let describe = |index| {
        let described = layers.iter().find(|l| l.layer == Layer::decoder(index));
        described.cloned()
    };
    let checked = assert_deep_experts_conform(model, &describe, rows, tolerance);
    assert_eq!(checked, layers.len());
    for (row, tokens) in rows.iter().enumerate() {
        let columns = (0..tokens.len()).filter(|&column| tokens[column].is_some());
        let columns = columns.collect::<Vec<_>>();
        let alone = vec![columns.iter().map(|&column| tokens[column]).collect()];
        for (values, alone) in seen.iter().zip(capture(model, layers, &alone, None)) {
            for (position, &column) in columns.iter().enumerate() {
                assert_same_token(values, [row, column], &alone, [0, position], tolerance);
            }
        }
    }
    for (layer, values) in layers.iter().zip(&seen) {
        assert_padding_takes_no_edit(model, layer, rows, &plain);
        assert_one_slot_moves_the_output(layer, values, rows, &|hooks| {
            logits(model, rows, hooks);
        });
    }
}

/// Checks the experts of a deep model, each layer on a run of its block alone.
///
/// The block gets the state that the blocks before it computed, so the cost grows with the
/// depth and not with its square. `describe` returns the equations of a sparse block; they are
/// dropped before those of the next block are read. Returns the number of layers it checked.
pub(crate) fn assert_deep_experts_conform<M: Model<TestBackend>>(
    model: &M,
    describe: &dyn Fn(usize) -> Option<SparseLayer>,
    rows: &Rows,
    tolerance: f64,
) -> usize {
    let mut state = model.embed(input(rows)).unwrap();
    let mut checked = 0;
    for index in 0..model.num_layers() {
        let block = index..index + 1;
        let run = |hooks: &mut Hooks<'_, TestBackend>| {
            model
                .run_layers_with_hooks(state.clone(), block.clone(), hooks)
                .unwrap()
        };
        let plain = run(&mut Hooks::new());
        if let Some(layer) = describe(index) {
            let mut hooks = Hooks::new();
            let capture = layer.capture(&mut hooks);
            let captured = run(&mut hooks).hidden;
            let [captured, expected] =
                [captured, plain.hidden.clone()].map(|states| blank_padding(states, rows));
            assert_eq!(
                captured.into_data(),
                expected.into_data(),
                "captures changed block {index}"
            );
            let values = capture.read(&hooks);
            // A difference of the size of the tolerance must be small for this model.
            let smallest = values.neurons.largest().min(values.outputs.largest());
            assert!(f64::from(smallest) > 1e3 * tolerance, "{smallest}");
            layer.assert_matches(&values, &valid(rows), tolerance);
            assert_one_slot_moves_the_output(&layer, &values, rows, &|hooks| {
                run(hooks);
            });
            checked += 1;
        }
        state = plain;
    }
    checked
}

/// Asserts that every sparse layer lists its points between the network's input and output.
fn assert_catalog(points: &[PointInfo], layers: &[SparseLayer]) {
    let names = points
        .iter()
        .map(|point| point.name.as_str())
        .collect::<Vec<_>>();
    for layer in layers {
        let input = layer.layer.mlp_input().info().name;
        let output = layer.layer.mlp_output().info().name;
        let start = names.iter().position(|name| *name == input).unwrap();
        let count = names[start..]
            .iter()
            .position(|name| *name == output)
            .unwrap();
        assert_eq!(names[start + 1..start + count], layer.names());
    }
    let sparse = names.iter().filter(|name| name.contains("expert")).count();
    assert_eq!(
        sparse,
        3 * layers.len(),
        "a layer with experts is not described"
    );
}

/// Captures the points of all layers in one pass.
///
/// The logits must keep every bit of `plain`, if given.
fn capture<M: Model<TestBackend>>(
    model: &M,
    layers: &[SparseLayer],
    rows: &Rows,
    plain: Option<&TensorData>,
) -> Vec<LayerValues> {
    let mut hooks = Hooks::new();
    let captures = layers.iter().map(|layer| layer.capture(&mut hooks));
    let captures = captures.collect::<Vec<_>>();
    let logits = logits(model, rows, &mut hooks).into_data();
    if let Some(plain) = plain {
        assert_eq!(&logits, plain, "captures changed the logits");
    }
    captures
        .iter()
        .map(|capture| capture.read(&hooks))
        .collect()
}

/// Asserts that a token of a padded batch shows what it shows in its row alone.
fn assert_same_token(
    batch: &LayerValues,
    at: [usize; 2],
    alone: &LayerValues,
    there: [usize; 2],
    tolerance: f64,
) {
    assert_eq!(batch.ids.at(&at), alone.ids.at(&there), "experts of {at:?}");
    let points = |values: &LayerValues| {
        [
            values.weights.clone(),
            values.neurons.clone(),
            values.outputs.clone(),
            values.routed.clone(),
        ]
    };
    for (batch, alone) in points(batch).iter().zip(&points(alone)) {
        let expected = alone
            .at(&there)
            .iter()
            .map(|&x| f64::from(x))
            .collect::<Vec<_>>();
        assert_close(
            &format!("token {at:?}"),
            batch.at(&at),
            &expected,
            tolerance,
        );
    }
}

/// Asserts that an edit of the padded columns leaves every bit of the logits.
fn assert_padding_takes_no_edit<M: Model<TestBackend>>(
    model: &M,
    layer: &SparseLayer,
    rows: &Rows,
    plain: &TensorData,
) {
    let mut hooks = Hooks::new();
    let mut edits = 0;
    for (row, valid) in valid(rows).iter().enumerate() {
        for column in (0..valid.len()).filter(|&column| !valid[column]) {
            for point in [layer.layer.expert_neurons(), layer.layer.expert_outputs()] {
                hooks.edit(point.batch(row).token(column), |x| x + 100.0);
                edits += 1;
            }
        }
    }
    assert!(edits > 0, "the batch has no padding");
    let edited = logits(model, rows, &mut hooks).into_data();
    assert_eq!(&edited, plain, "an edit reached padding");
}

/// Asserts that changing one slot moves the routed output of its token by the change alone.
///
/// `values` are those of an unchanged pass, and `pass` evaluates the layer with some hooks.
fn assert_one_slot_moves_the_output(
    layer: &SparseLayer,
    values: &LayerValues,
    rows: &Rows,
    pass: &dyn Fn(&mut Hooks<'_, TestBackend>),
) {
    // The last token of the first row, which is padded on the left.
    let at = [0, rows[0].len() - 1];
    let slots = values.ids.extent(2);
    for slot in 0..slots {
        let mut hooks = Hooks::new();
        let place = layer.layer.expert_outputs().batch(at[0]).token(at[1]);
        hooks.edit(place.slice(Axis::EXPERT_SLOT, slot..slot + 1), |x| {
            x.full_like(0.5)
        });
        let captures = layer.capture(&mut hooks);
        pass(&mut hooks);
        let edited = captures.read(&hooks);
        // The outputs' point is captured after the edit, everything before it is as it was.
        assert_eq!(edited.neurons, values.neurons);
        for other in 0..slots {
            let place = [at[0], at[1], other];
            let seen = edited.outputs.at(&place);
            if other == slot {
                assert!(seen.iter().all(|&x| x == 0.5));
            } else {
                assert_eq!(seen, values.outputs.at(&place));
            }
        }
        layer.assert_sum(&edited, at, 1e-5);
        assert_ne!(edited.routed.at(&at), values.routed.at(&at));
        for column in 0..at[1] {
            let place = [at[0], column];
            assert_eq!(edited.routed.at(&place), values.routed.at(&place));
        }
    }
}

/// Asserts that gradients at the neurons and outputs of a layer are what edits do.
///
/// The loss `L` is the sum of the squared logits of all tokens. Its slope along its own
/// gradient `g` is `|g|^2`. No later layer may route, because a changed choice of experts
/// is a jump that no gradient shows.
#[cfg(feature = "autodiff")]
pub(crate) fn assert_expert_gradients_conform<M>(
    model: &M,
    layer: crate::intervention::Layer,
    rows: &Rows,
) where
    M: Model<burn::backend::Autodiff<TestBackend>>,
{
    /// The differentiable test backend.
    type Ad = burn::backend::Autodiff<TestBackend>;
    let shape = [rows.len(), rows[0].len(), 1];
    let valid = valid(rows).concat();
    let loss = |hooks: &mut Hooks<'_, Ad>| logits(model, rows, hooks).powi_scalar(2).sum();
    for point in [layer.expert_neurons(), layer.expert_outputs()] {
        let mut hooks = Hooks::new();
        let capture = hooks.capture_with_grad(&point);
        let gradients = loss(&mut hooks).backward();
        let gradient = hooks.gradient(&capture, &gradients).unwrap();
        let host = crate::moe::host::Host::read(gradient.clone());
        for (index, &valid) in valid.iter().enumerate() {
            let at = [index / shape[1], index % shape[1]];
            let zero = host.at(&at).iter().all(|&g| g == 0.0);
            assert!(
                valid || zero,
                "{}: padding at {at:?} has a gradient",
                point.info().name
            );
        }
        let step = 1e-2 / gradient.clone().abs().max().into_scalar();
        let shifted = |sign: f32| {
            let shift = Tensor::<Ad, 4>::from_inner(gradient.clone() * (sign * step));
            let mut hooks = Hooks::new();
            hooks.edit(&point, move |x| x + shift.clone());
            f64::from(loss(&mut hooks).into_scalar())
        };
        let slope = (shifted(1.0) - shifted(-1.0)) / (2.0 * f64::from(step));
        let norm = f64::from(gradient.powi_scalar(2).sum().into_scalar());
        assert!(
            (slope / norm - 1.0).abs() < 0.02,
            "{}: slope {slope}, squared norm {norm}",
            point.info().name
        );
    }
}
