//! Checks of the names, axes, and layout of the points of recurrent mixers.

use burn::{backend::Flex, tensor::TensorData};

use super::*;
use crate::intervention::PointInfo;

/// CPU backend with F32 activations.
type TestBackend = Flex<f32, i32>;

/// The layer that names all points.
const LAYER: Layer = Layer::decoder(5);

/// Every accessor with the name and the number of axes that it documents.
fn points() -> [(PointInfo, &'static str); 10] {
    let state = LAYER.recurrence();
    [
        (state.query().info(), "query"),
        (state.key().info(), "key"),
        (state.value().info(), "value"),
        (state.write().info(), "write"),
        (state.read().info(), "read"),
        (state.time_step().info(), "time_step"),
        (state.decay().info(), "decay"),
        (state.write_strength().info(), "write_strength"),
        (state.head_output().info(), "head_output"),
        (state.output_gate().info(), "output_gate"),
    ]
}

/// Names lie below the mixer's component, so a layer that replaces it replaces its points.
#[test]
fn names_belong_to_the_mixer() {
    for (point, name) in points() {
        assert_eq!(
            point.name,
            format!("decoder.layers.5.attention.recurrence.{name}")
        );
        assert!(LAYER.attention().contains(&point), "{name}");
        assert!(!LAYER.mlp().contains(&point), "{name}");
        assert!(!Layer::decoder(6).attention().contains(&point), "{name}");
        assert!(!point.is_read_only(), "{name}");
    }
}

/// Decays, steps, and strengths are numbers per head and token, everything else vectors.
#[test]
fn axes_are_those_of_attention() {
    for (point, name) in points() {
        let numbers = ["time_step", "decay", "write_strength"].contains(&name);
        let expected = if numbers {
            vec![Axis::Batch, Axis::Head, Axis::Token]
        } else {
            vec![Axis::Batch, Axis::Head, Axis::Token, Axis::Channel]
        };
        assert_eq!(point.axes, expected, "{name}");
    }
}

/// Builds `[batch, token, head]` numbers `1, 2, 3, ...`.
fn numbers(shape: [usize; 3]) -> Tensor<TestBackend, 3> {
    let count = shape.iter().product::<usize>();
    let values = (1..=count).map(|x| x as f32).collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(values, shape), &Default::default())
}

/// Marks token 1 of the second of two rows as padding.
fn valid() -> Tensor<TestBackend, 2, Bool> {
    Tensor::from_data(
        [[true, true, true], [true, false, true]],
        &Default::default(),
    )
}

/// Runs `body` with the hooks of a mixer whose only point is its decay.
fn with_decay<T>(
    hooks: &mut Hooks<'_, TestBackend>,
    body: impl FnOnce(&mut RecurrenceHooks<'_, '_, TestBackend>) -> Result<T>,
) -> T {
    let points = LAYER.recurrence();
    let catalog = vec![points.decay().info()];
    let run = hooks.run(catalog, |hooks| {
        let device = Default::default();
        body(&mut RecurrenceHooks::new(
            points,
            Some(valid()),
            device,
            hooks,
        ))
    });
    run.unwrap()
}

/// Nothing is computed for a point that nobody asked for.
#[test]
fn a_point_without_a_request_derives_nothing() {
    let mut hooks = Hooks::new();
    let edited = with_decay(&mut hooks, |hooks| {
        let point = hooks.points().decay();
        hooks.show_derived(point, [2, 3, 4], DType::F32, || panic!("derived"))
    });
    assert!(edited.is_none());
}

/// A capture shows heads before tokens and zero at padding, and leaves the original in use.
#[test]
fn a_capture_shows_the_layout_of_attention() {
    let mut hooks = Hooks::new();
    let capture = hooks.capture(LAYER.recurrence().decay());
    let edited = with_decay(&mut hooks, |hooks| {
        let point = hooks.points().decay();
        hooks.show_derived(point, [2, 3, 2], DType::F32, || numbers([2, 3, 2]) * 2.0)
    });
    assert!(edited.is_none());
    let expected = Tensor::<TestBackend, 3>::from_floats(
        [
            [[2.0, 6.0, 10.0], [4.0, 8.0, 12.0]],
            [[14.0, 0.0, 22.0], [16.0, 0.0, 24.0]],
        ],
        &Default::default(),
    );
    assert_eq!(
        hooks.get(&capture).unwrap().into_data(),
        expected.into_data()
    );
}

/// An edit comes back in the layout of the mixer, with zeros at padding, whose own meaning the
/// mixer restores.
#[test]
fn an_edit_returns_to_the_layout_of_the_mixer() {
    let mut hooks = Hooks::new();
    hooks.edit(LAYER.recurrence().decay().head(1), |x| x + 100.0);
    let [edited, filled] = with_decay(&mut hooks, |hooks| {
        let point = hooks.points().decay();
        let edited = hooks.show_derived(point, [2, 3, 2], DType::F32, || numbers([2, 3, 2]))?;
        let edited = edited.expect("the point has an edit");
        Ok([edited.clone(), hooks.fill_padding(edited, 1.0)])
    });
    let expected = |padding: f32| {
        Tensor::<TestBackend, 3>::from_floats(
            [
                [[1.0, 102.0], [3.0, 104.0], [5.0, 106.0]],
                [[7.0, 108.0], [padding, padding], [11.0, 112.0]],
            ],
            &Default::default(),
        )
        .into_data()
    };
    assert_eq!(edited.into_data(), expected(0.0));
    assert_eq!(filled.into_data(), expected(1.0));
}

/// Without hooks an activation passes through.
#[test]
fn no_hooks_show_nothing() {
    let stored = numbers([1, 2, 2]);
    let shown = show(&mut None, RecurrencePoints::decay, stored.clone()).unwrap();
    assert_eq!(shown.into_data(), stored.into_data());
}
