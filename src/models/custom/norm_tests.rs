//! Normalization construction, and residual branches with their activation points.
//!
//! Construction accepts any positive width for both conventions and never zero. Every
//! layout of a branch runs with every norm, against the two calls it stands for
//! ([`NormLayout::prepare`] and [`NormLayout::finish`]).

use std::cell::RefCell;

use super::*;
use crate::{
    intervention::Layer,
    models::custom::test_support::{DeterministicParameters, TestBackend, rms},
    projection::test_support::matrix,
};

/// Channels of the states in these tests.
const WIDTH: usize = 4;

/// The layer whose branches the tests run.
const LAYER: Layer = Layer::decoder(1);

/// Layouts of a residual branch; `None` applies no norm.
const LAYOUTS: [Option<NormPlacement>; 4] = [
    None,
    Some(NormPlacement::Pre),
    Some(NormPlacement::Post),
    Some(NormPlacement::Sandwich),
];

/// One norm of each kind: RMS, RMS stored as `1 + w`, and LayerNorm with a bias.
fn norms() -> [NormalizationSpec; 3] {
    [
        rms(),
        NormalizationSpec::Rms {
            epsilon: 1e-6,
            zero_centered: true,
        },
        NormalizationSpec::Layer {
            epsilon: 1e-5,
            bias: true,
        },
    ]
}

/// A branch layout with reproducible, non-trivial norm parameters.
fn layout(spec: NormalizationSpec, placement: Option<NormPlacement>) -> NormLayout<TestBackend> {
    match placement {
        None => NormLayout::identity(),
        Some(placement) => NormLayout::init(spec, placement, WIDTH, &Default::default())
            .unwrap()
            .map(&mut DeterministicParameters::default()),
    }
}

/// A `[2, 3, WIDTH]` residual state.
fn residual() -> Tensor<TestBackend, 3> {
    matrix(6, WIDTH, 0.4).reshape([2, 3, WIDTH])
}

/// The point that [`compute`] emits.
fn inner() -> Point<3> {
    LAYER.mlp_activation()
}

/// A nonlinear sublayer that emits one point of its own.
fn compute(
    input: Tensor<TestBackend, 3>,
    hooks: &mut Hooks<'_, TestBackend>,
) -> Result<Tensor<TestBackend, 3>> {
    Ok(hooks.apply(inner(), input.tanh())? * 3.0)
}

/// Runs the MLP branch of `layout` in a scope of its own points.
fn run(
    layout: &NormLayout<TestBackend>,
    hooks: &mut Hooks<'_, TestBackend>,
) -> Result<Tensor<TestBackend, 3>> {
    let points = layout.branch_points(LAYER.mlp(), WIDTH, vec![inner().with_channels(WIDTH)]);
    hooks.run(points, |hooks| {
        layout.run_branch(residual(), LAYER.mlp(), hooks, compute)
    })
}

/// Asserts that two tensors hold the same bits.
fn assert_same(actual: Tensor<TestBackend, 3>, expected: Tensor<TestBackend, 3>, context: &str) {
    let (actual, expected) = (actual.into_data(), expected.into_data());
    actual.assert_eq(&expected, true);
    assert_eq!(actual.shape, expected.shape, "{context}");
}

/// A zero residual width has no channel axis to normalize and is rejected for both conventions.
#[test]
fn zero_width_norms_are_rejected() {
    let device = Default::default();
    for spec in [
        rms(),
        NormalizationSpec::Layer {
            epsilon: 1e-5,
            bias: true,
        },
    ] {
        let error = ModularNorm::<TestBackend>::init(spec, 0, &device).unwrap_err();
        assert!(
            matches!(&error, Error::Configuration { field, reason }
                if field == "custom.normalization.hidden_size" && reason == "must be non-zero"),
            "{error:?}"
        );
        ModularNorm::<TestBackend>::init(spec, 4, &device).expect("a positive width is valid");
    }
}

/// With and without captures, a branch computes what its two halves compute, in every layout.
#[test]
fn branches_equal_their_two_halves_in_every_layout() {
    for spec in norms() {
        for placement in LAYOUTS {
            let layout = layout(spec, placement);
            let context = format!("{spec:?} {placement:?}");
            let input = layout.prepare(residual()).unwrap();
            let output = compute(input, &mut Hooks::new()).unwrap();
            let expected = layout.finish(residual(), output).unwrap();
            let plain = run(&layout, &mut Hooks::new()).unwrap();
            assert_same(plain, expected.clone(), &context);

            let mut hooks = Hooks::new();
            for point in layout.branch_points(LAYER.mlp(), WIDTH, Vec::new()) {
                hooks.capture(Point::<3>::try_from(point).unwrap());
            }
            assert_same(run(&layout, &mut hooks).unwrap(), expected, &context);
        }
    }
}

/// Every layout emits exactly the points it lists, once each, in that order.
#[test]
fn branches_emit_their_catalog_in_order() {
    let names = |placement: Option<NormPlacement>| match placement {
        None => vec!["mlp.input", "mlp.activation", "mlp.output"],
        Some(NormPlacement::Pre) => vec![
            "mlp_norm.scale",
            "mlp.input",
            "mlp.activation",
            "mlp.output",
        ],
        Some(NormPlacement::Post) => vec![
            "mlp.input",
            "mlp.activation",
            "mlp.output",
            "mlp_norm.scale",
        ],
        Some(NormPlacement::Sandwich) => vec![
            "mlp_norm.scale",
            "mlp.input",
            "mlp.activation",
            "mlp.post_norm_scale",
            "mlp.output",
        ],
    };
    for placement in LAYOUTS {
        let layout = layout(rms(), placement);
        let points = layout.branch_points(LAYER.mlp(), WIDTH, vec![inner().info()]);
        let expected: Vec<String> = names(placement)
            .into_iter()
            .map(|name| format!("decoder.layers.1.{name}"))
            .collect();
        let listed: Vec<String> = points.iter().map(|point| point.name.clone()).collect();
        assert_eq!(listed, expected, "{placement:?}");

        let seen = RefCell::new(Vec::new());
        let mut hooks = Hooks::new();
        for point in points.into_iter().rev() {
            let name = point.name.clone();
            let seen = &seen;
            hooks.observe(Point::<3>::try_from(point).unwrap(), move |_| {
                seen.borrow_mut().push(name.clone());
            });
        }
        run(&layout, &mut hooks).unwrap();
        drop(hooks);
        assert_eq!(seen.into_inner(), expected, "{placement:?}");
    }
}

/// The output point holds what the residual receives, and a post norm divides that sum.
#[test]
fn residual_plus_output_is_the_state_after_the_branch() {
    for spec in norms() {
        for placement in LAYOUTS {
            let layout = layout(spec, placement);
            let mut hooks = Hooks::new();
            let output = hooks.capture(LAYER.mlp_output());
            let result = run(&layout, &mut hooks).unwrap();
            let sum = residual() + hooks.get(&output).unwrap();
            let expected = match (&layout.before, &layout.after) {
                (None, Some(norm)) => norm.forward(sum),
                _ => sum,
            };
            assert_same(result, expected, &format!("{spec:?} {placement:?}"));
        }
    }
}

/// Each divisor point divides the state its norm reads: doubling it halves the normalized state.
#[test]
fn edited_divisors_rescale_the_state_their_norm_reads() {
    for spec in norms() {
        for placement in LAYOUTS.into_iter().flatten() {
            let layout = layout(spec, Some(placement));
            let context = format!("{spec:?} {placement:?}");
            let bias = |norm: &Option<ModularNorm<TestBackend>>| {
                let bias = NormRef::from(norm.as_ref().unwrap()).bias();
                bias.unwrap_or_else(|| Tensor::zeros([WIDTH], &Default::default()))
                    .reshape([1, 1, WIDTH])
            };
            // Doubles the divisor at `scale` and returns the affected state before and after.
            let doubled = |scale: Point<3>, read: Option<Point<3>>| {
                let states = [1.0, 2.0].map(|factor| {
                    let mut hooks = Hooks::new();
                    hooks.edit(scale.clone(), move |divisor| divisor * factor);
                    let state = read.clone().map(|point| hooks.capture(point));
                    let result = run(&layout, &mut hooks).unwrap();
                    state.map_or(result, |state| hooks.get(&state).unwrap())
                });
                let [before, after] = states;
                (before, after)
            };
            let assert_halved = |states: (Tensor<_, 3>, Tensor<_, 3>), bias: Tensor<_, 3>| {
                let expected = (states.0 - bias.clone()) / 2.0 + bias;
                let gap = (states.1 - expected).abs().max().into_scalar();
                assert!(gap < 1e-6, "{context}: {gap}");
            };
            if layout.before.is_some() {
                let states = doubled(LAYER.mlp_norm_scale(), Some(LAYER.mlp_input()));
                assert_halved(states, bias(&layout.before));
            }
            if placement == NormPlacement::Sandwich {
                let states = doubled(LAYER.mlp_post_norm_scale(), Some(LAYER.mlp_output()));
                assert_halved(states, bias(&layout.after));
            }
            if placement == NormPlacement::Post {
                assert_halved(doubled(LAYER.mlp_norm_scale(), None), bias(&layout.after));
            }
        }
    }
}

/// A failing sublayer or action ends the branch with its own error.
#[test]
fn branch_errors_reach_the_caller() {
    let layout = layout(rms(), Some(NormPlacement::Sandwich));
    let error = layout
        .run_branch(residual(), LAYER.mlp(), &mut Hooks::new(), |_, _| {
            Err(Error::configuration("sublayer", "broken"))
        })
        .unwrap_err();
    assert!(error.to_string().contains("broken"), "{error}");
    for point in layout.branch_points(LAYER.mlp(), WIDTH, Vec::new()) {
        let mut hooks = Hooks::new();
        let name = point.name.clone();
        hooks.try_edit(Point::<3>::try_from(point).unwrap(), |_| {
            Err(Error::configuration("edit", "refused"))
        });
        let error = run(&layout, &mut hooks).unwrap_err().to_string();
        assert!(
            error.contains(&name) && error.contains("refused"),
            "{error}"
        );
    }
}
