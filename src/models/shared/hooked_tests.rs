//! The surroundings of a residual branch, the final norm, and the padding of complete passes.

use burn::tensor::{Tensor, TensorData};

use super::super::{
    padding::padding_validity,
    test_support::{TestBackend, floats, mask_from_rows},
};
use super::*;
use crate::{
    TokenMask,
    intervention::{Axis, Layer, Point},
    normalization::RmsNormConfig,
};

/// Builds a norm of width three with a factor for every channel.
fn norm() -> RmsNorm<TestBackend> {
    let mut norm = RmsNormConfig::new(3).init(&Default::default()).unwrap();
    norm.weight = norm
        .weight
        .map(|_| Tensor::from_floats([0.5, 1.0, 2.0], &Default::default()));
    norm
}

/// Two rows of two tokens with three channels.
fn residual() -> Tensor<TestBackend, 3> {
    let values = (1..=12).map(|x| x as f32 * 0.5 - 2.75).collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(values, [2, 2, 3]), &Default::default())
}

/// Runs a branch whose `F` emits its gate activation `2 u` and returns `2 u + 1`.
fn branch(hooks: &mut Hooks<'_, TestBackend>) -> Tensor<TestBackend, 3> {
    let layer = Layer::decoder(4);
    run_branch(layer.mlp(), &norm(), residual(), hooks, |input, hooks| {
        Ok(hooks.apply(layer.mlp_activation(), input * 2.0)? + 1.0)
    })
    .unwrap()
}

/// The points of the branch above.
fn catalog() -> Vec<PointInfo> {
    let layer = Layer::decoder(4);
    branch_points(layer.mlp(), 3, vec![layer.mlp_activation().info()])
}

/// The catalog names the divisor, both ends, and what lies between, with the sizes of the block.
#[test]
fn a_branch_lists_its_points_with_their_sizes() {
    let points = catalog();
    let names = points.iter().map(|point| point.name.as_str());
    let expected = [
        "mlp_norm.scale",
        "mlp.input",
        "mlp.activation",
        "mlp.output",
    ];
    let expected = expected.map(|name| format!("decoder.layers.4.{name}"));
    assert_eq!(names.collect::<Vec<_>>(), expected);
    let widths = points.iter().map(|point| point.size(Axis::Channel));
    let widths = widths.collect::<Vec<_>>();
    assert_eq!(widths, [Some(1), Some(3), None, Some(3)]);

    let attention = branch_points(Layer::decoder(4).attention(), 3, Vec::new());
    let names = attention.iter().map(|point| point.name.as_str());
    let expected = [
        "attention_norm.scale",
        "attention.input",
        "attention.output",
    ];
    let expected = expected.map(|name| format!("decoder.layers.4.{name}"));
    assert_eq!(names.collect::<Vec<_>>(), expected);
}

/// Every point holds what the equations say, and captures leave the result as it is.
#[test]
fn a_branch_emits_the_quantities_of_its_equation() {
    let layer = Layer::decoder(4);
    let plain = floats(branch(&mut Hooks::new()));
    let mut hooks = Hooks::new();
    let scale = hooks.capture(layer.mlp_norm_scale());
    let input = hooks.capture(layer.mlp_input());
    let output = hooks.capture(layer.mlp_output());
    let result = hooks.run(catalog(), |hooks| Ok(branch(hooks))).unwrap();
    assert_eq!(floats(result), plain);
    assert_eq!(floats(hooks.get(&output).unwrap()), plain);

    let expected = norm().forward(residual());
    assert_eq!(floats(hooks.get(&input).unwrap()), floats(expected));
    let mean = residual().powi_scalar(2).mean_dim(2) + norm().epsilon;
    let gaps = hooks.get(&scale).unwrap() - mean.sqrt();
    assert!(floats(gaps).iter().all(|gap| gap.abs() < 1e-6));
}

/// An edit at each point changes what follows it, and what precedes it stays.
#[test]
fn a_branch_carries_on_with_edited_quantities() {
    let layer = Layer::decoder(4);
    let plain = branch(&mut Hooks::new());
    let run = |point: Point<3>, factor: f64| {
        let mut hooks = Hooks::new();
        hooks.edit(point, move |x| x * factor);
        floats(hooks.run(catalog(), |hooks| Ok(branch(hooks))).unwrap())
    };
    // 2 (u / 2) + 1 after halving the input, or after doubling its divisor.
    let halved = floats((plain.clone() - 1.0) * 0.5 + 1.0);
    for (point, factor) in [
        (layer.mlp_input(), 0.5),
        (layer.mlp_activation(), 0.5),
        (layer.mlp_norm_scale(), 2.0),
    ] {
        let name = point.info().name;
        for (seen, expected) in run(point, factor).iter().zip(&halved) {
            assert!((seen - expected).abs() < 1e-6, "{name}");
        }
    }
    assert_eq!(run(layer.mlp_output(), 0.5), floats(plain * 0.5));
}

/// The last norm emits its divisor and its result under the names of the stack.
#[test]
fn the_final_norm_emits_both_of_its_points() {
    let points = final_points(3);
    assert_eq!(points[0], Stack::Decoder.final_norm_scale().info());
    assert_eq!(points[1], Stack::Decoder.final_norm().info());
    let plain = floats(norm().forward(residual()));
    let mut hooks = Hooks::new();
    let scale = hooks.capture(Stack::Decoder.final_norm_scale());
    let result = hooks.capture(Stack::Decoder.final_norm());
    let output = hooks
        .run(points.to_vec(), |hooks| {
            normalize_final(&norm(), residual(), hooks)
        })
        .unwrap();
    assert_eq!(floats(output), plain);
    assert_eq!(floats(hooks.get(&result).unwrap()), plain);
    assert_eq!(hooks.get(&scale).unwrap().dims(), [2, 2, 1]);
}

/// Padding is declared exactly for the points that an action reads.
#[test]
fn padding_is_declared_for_requested_points_only() {
    let device = Default::default();
    let mask = mask_from_rows::<TestBackend>(&[vec![false, true], vec![true, true]]);
    let declared = |hooks: &Hooks<'_, TestBackend>, mask: Option<&TokenMask<TestBackend>>| {
        padding_validity(catalog, mask, &device, hooks).unwrap()
    };
    let never = || panic!("a plain pass evaluates no catalog");
    assert!(
        padding_validity(never, Some(&mask), &device, &Hooks::new())
            .unwrap()
            .is_empty()
    );

    let mut hooks = Hooks::new();
    let input = hooks.capture(Layer::decoder(4).mlp_input());
    assert!(declared(&hooks, None).is_empty());
    let empty = TokenMask::new(Tensor::empty([2, 0], &device));
    assert!(declared(&hooks, Some(&empty)).is_empty());
    let validity = declared(&hooks, Some(&mask));
    assert_eq!(validity.len(), 1);
    hooks
        .run_with_validity(catalog(), validity, |hooks| Ok(branch(hooks)))
        .unwrap();
    let seen = floats(hooks.get(&input).unwrap());
    assert_eq!(seen[..3], [0.0; 3]);
    assert!(seen[3..].iter().all(|&x| x != 0.0));
}
