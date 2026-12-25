//! The contract of the points of recurrent mixers, checked on whole models of any family.
//!
//! [`mixer_host`](super::mixer_host) evaluates a mixer from its equations. A family describes
//! its recurrent layers with it, and [`assert_recurrences_conform`] checks for each of them
//!
//! | what | against |
//! | --- | --- |
//! | the catalog between the mixer's input and output | the order of the equations |
//! | logits of a pass with all captures | every bit of a pass without hooks |
//! | every point and the mixer's output at each token | the equations at the captured input |
//! | the same with one changed point, for every point | the equations with the same change |
//! | padding | zero, and no effect of an edit |
//! | rows padded left and right | the same rows alone |
//! | blocks run one at a time | every bit of the whole pass |
//!
//! `assert_recurrence_gradients_conform` compares gradients with differences of the equations.
//! [`assert_deep_recurrences_conform`] suits checkpoints: it runs one block at a time and leaves
//! out the comparisons of whole passes.

use burn::tensor::backend::Backend;

use super::{
    expert_conformance::{Model, Rows, input, logits, valid},
    mixer_host::{Call, HostMixer, Row},
    test_support::TestBackend,
};
use crate::{
    intervention::{DynamicCapture, Hooks, Layer, PointInfo},
    moe::host::{Host, assert_close},
};

/// A recurrent layer of a model, with its equations.
pub(crate) struct RecurrentLayer {
    /// The address of the layer.
    pub(crate) layer: Layer,
    /// The equations of its mixer.
    pub(crate) mixer: Box<dyn HostMixer>,
}

impl RecurrentLayer {
    /// Lists the points that a catalog holds between the input and output of the mixer.
    fn points(&self, catalog: &[PointInfo]) -> Vec<PointInfo> {
        let place = |point: PointInfo| catalog.iter().position(|own| *own == point).unwrap();
        let start = place(self.layer.attention_input().info());
        let end = place(self.layer.attention_output().info());
        catalog[start + 1..end].to_vec()
    }
}

/// Captures some points.
fn capture<B: Backend>(hooks: &mut Hooks<'_, B>, points: &[PointInfo]) -> Vec<DynamicCapture> {
    let points = points.iter().cloned();
    points.map(|point| hooks.capture_dynamic(point)).collect()
}

/// Reads captured points.
fn read<B: Backend>(hooks: &Hooks<'_, B>, captures: &[DynamicCapture]) -> Vec<Host> {
    let read = |capture| {
        let activation = hooks.get_dynamic(capture).unwrap();
        Host::reshaped(activation.values, activation.shape)
    };
    captures.iter().map(read).collect()
}

/// Checks the points of every described layer; see the module documentation.
///
/// `rows` is a batch with padding. `tolerance` bounds the difference from the F64 equations
/// and between padded and unpadded rows, relative above one.
pub(crate) fn assert_recurrences_conform<M: Model<TestBackend>>(
    model: &M,
    layers: &[RecurrentLayer],
    rows: &Rows,
    tolerance: f64,
) {
    let catalog = model.activation_points().unwrap();
    let points = layers.iter().flat_map(|layer| layer.points(&catalog));
    let points = points.collect::<Vec<_>>();
    let named = |point: &&PointInfo| point.name.contains(".recurrence.");
    assert_eq!(catalog.iter().filter(named).count(), points.len());

    let plain = logits(model, rows, &mut Hooks::new()).into_data();
    let mut hooks = Hooks::new();
    let captures = capture(&mut hooks, &points);
    let all = logits(model, rows, &mut hooks).into_data();
    assert_eq!(all, plain, "captures changed the logits");
    let whole = read(&hooks, &captures);

    assert_rows_equal_themselves_alone(model, &points, &whole, rows, tolerance);
    assert_stages_show_the_same(model, layers, rows, &points, &whole);
    let pass = |hooks: &mut Hooks<'_, TestBackend>| {
        logits(model, rows, hooks);
    };
    for layer in layers {
        assert_layer_conforms(layer, &catalog, &valid(rows), &pass, tolerance);
    }
}

/// Checks the recurrent layers of a deep model, each on a run of its block alone.
///
/// The block gets the state that the blocks before it computed, so the cost grows with the
/// depth and not with its square. `describe` returns the equations of a block that has a
/// recurrent mixer; they are dropped before those of the next block are read. Returns the number
/// of layers it checked.
pub(crate) fn assert_deep_recurrences_conform<M: Model<TestBackend>>(
    model: &M,
    describe: &dyn Fn(usize) -> Option<RecurrentLayer>,
    rows: &Rows,
    tolerance: f64,
) -> usize {
    let catalog = model.activation_points().unwrap();
    let mut state = model.embed(input(rows)).unwrap();
    let mut checked = 0;
    for index in 0..model.num_layers() {
        let block = index..index + 1;
        if let Some(layer) = describe(index) {
            let pass = |hooks: &mut Hooks<'_, TestBackend>| {
                model
                    .run_layers_with_hooks(state.clone(), block.clone(), hooks)
                    .unwrap();
            };
            assert_layer_conforms(&layer, &catalog, &valid(rows), &pass, tolerance);
            checked += 1;
        }
        state = model.run_layers(state, block).unwrap();
    }
    checked
}

/// Checks one layer of a model against its equations, unedited and with changes; see [`Call`].
///
/// `catalog` lists the points of the model, `valid` the tokens of every row, and `pass`
/// evaluates the model with some hooks.
pub(crate) fn assert_layer_conforms(
    layer: &RecurrentLayer,
    catalog: &[PointInfo],
    valid: &[Vec<bool>],
    pass: &dyn Fn(&mut Hooks<'_, TestBackend>),
    tolerance: f64,
) {
    let run = |hooks: &mut Hooks<'_, TestBackend>| {
        let output = hooks.capture(layer.layer.attention_output());
        pass(hooks);
        hooks.get(&output).unwrap()
    };
    let mut hooks = Hooks::new();
    let states = hooks.capture(layer.layer.attention_input());
    let plain = run(&mut hooks).into_data();
    let states = Host::read(hooks.get(&states).unwrap());
    let call = Call {
        points: layer.points(catalog),
        rows: Row::of(layer.mixer.as_ref(), &states, valid),
        plain,
        run: &run,
    };
    call.assert_conforms(tolerance);
    // A difference of the size of the tolerance must be small for this model.
    call.assert_changes_matter(100.0 * tolerance);
}

/// Asserts that every token of a padded batch shows what it shows in its row alone.
fn assert_rows_equal_themselves_alone<M: Model<TestBackend>>(
    model: &M,
    points: &[PointInfo],
    whole: &[Host],
    rows: &Rows,
    tolerance: f64,
) {
    for (row, tokens) in rows.iter().enumerate() {
        let columns = (0..tokens.len()).filter(|&column| tokens[column].is_some());
        let columns = columns.collect::<Vec<_>>();
        let alone = vec![columns.iter().map(|&column| tokens[column]).collect()];
        let mut hooks = Hooks::new();
        let captures = capture(&mut hooks, points);
        logits(model, &alone, &mut hooks);
        for (point, (batch, alone)) in points
            .iter()
            .zip(whole.iter().zip(&read(&hooks, &captures)))
        {
            for (position, &column) in columns.iter().enumerate() {
                for head in 0..batch.extent(1) {
                    let expected = alone.at(&[0, head, position]).iter();
                    let expected = expected.map(|&x| f64::from(x)).collect::<Vec<_>>();
                    let context = format!("{} at {:?}", point.name, [row, column]);
                    let actual = batch.at(&[row, head, column]);
                    assert_close(&context, actual, &expected, tolerance);
                }
            }
        }
    }
}

/// Runs one block at a time and compares every bit of the points with the whole pass.
fn assert_stages_show_the_same<M: Model<TestBackend>>(
    model: &M,
    layers: &[RecurrentLayer],
    rows: &Rows,
    points: &[PointInfo],
    whole: &[Host],
) {
    let mut state = model.embed(input(rows)).unwrap();
    let mut seen = Vec::new();
    for index in 0..model.num_layers() {
        let own = |point: &&PointInfo| {
            let mixer = Layer::decoder(index).attention();
            layers.iter().any(|l| l.layer == Layer::decoder(index)) && mixer.contains(point)
        };
        let own = points.iter().filter(own).cloned().collect::<Vec<_>>();
        let mut hooks = Hooks::new();
        let captures = capture(&mut hooks, &own);
        let block = index..index + 1;
        state = model
            .run_layers_with_hooks(state, block, &mut hooks)
            .unwrap();
        seen.extend(read(&hooks, &captures));
    }
    assert_eq!(seen.len(), whole.len());
    for (point, (seen, whole)) in points.iter().zip(seen.iter().zip(whole)) {
        assert_eq!(seen.values, whole.values, "{}", point.name);
    }
}

/// Asserts that gradients at every point of a layer are the slopes of its equations, also when
/// an edit has set the decays of the column `cut` to zero.
#[cfg(feature = "autodiff")]
pub(crate) fn assert_recurrence_gradients_conform<M>(
    model: &M,
    layer: &RecurrentLayer,
    rows: &Rows,
    cut: usize,
    tolerance: f64,
) where
    M: Model<super::mixer_host::Ad>,
{
    let points = layer.points(&model.activation_points().unwrap());
    let mut hooks = Hooks::new();
    let states = hooks.capture(layer.layer.attention_input());
    logits(model, rows, &mut hooks);
    let states = Host::read(hooks.get(&states).unwrap());
    let content = Row::of(layer.mixer.as_ref(), &states, &valid(rows));
    let run = |hooks: &mut Hooks<'_, super::mixer_host::Ad>| {
        let output = hooks.capture_with_grad(layer.layer.attention_output());
        logits(model, rows, hooks);
        hooks.get(&output).unwrap()
    };
    for cut in [None, Some(cut)] {
        super::mixer_host::assert_gradients_conform(&points, &content, cut, &run, tolerance);
    }
}

/// Makes two texts of one batch: the first padded on the left, the second on the right.
pub(crate) fn texts(first: usize, second: usize, vocabulary: usize) -> Vec<Vec<Option<i64>>> {
    let text = |length: usize, factor: usize| {
        let token = move |t: usize| ((factor * t * t + t + 1) % (vocabulary - 1) + 1) as i64;
        (0..length).map(token).collect::<Vec<_>>()
    };
    super::expert_conformance::padded(&text(first, 3), &text(second, 5))
}
