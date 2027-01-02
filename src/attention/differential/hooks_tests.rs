//! What the single heads of differential attention compute, and what an edit of them moves.
//!
//! The oracle evaluates the equations of the module documentation number by number in F64,
//! from the captured queries, keys, and values on.

use burn::{
    backend::Flex,
    module::Module,
    tensor::{Tensor, TensorData},
};

use super::*;
use crate::{
    attention::{
        fused_audit,
        point_checks::{assert_catalog_describes, assert_omitted_points_keep_their_shape},
    },
    models::shared::test_support::max_gap,
    projection::test_support::{Cast, adapter, matrix},
};

/// Deterministic F32 CPU backend.
type Cpu = Flex<f32, i32>;

/// Width of the residual stream.
const HIDDEN: usize = 8;
/// Query heads, which form three pairs.
const HEADS: usize = 6;
/// Pairs of query heads.
const PAIRS: usize = HEADS / 2;
/// Channels of a head.
const WIDTH: usize = 2;
/// Rows of the input.
const ROWS: usize = 2;
/// Tokens per row, of which the first one of the second row is padding.
const TOKENS: usize = 3;
/// Key/value heads: one for all, paired as they are, repeated to be paired, one per query head.
const LAYOUTS: [usize; 4] = [1, 2, 3, 6];
/// Both numerical graphs.
const GRAPHS: [AttentionPrecisionMode; 2] = [
    AttentionPrecisionMode::BackendDefault,
    AttentionPrecisionMode::EagerFp32Softmax,
];

/// Points of the layer under test.
fn points() -> AttentionPoints {
    Layer::decoder(0).self_attention()
}

/// A layer whose matrices, biases, and lambda vectors all differ.
fn layer(
    key_value_heads: usize,
    precision_mode: AttentionPrecisionMode,
) -> DifferentialAttention<Cpu> {
    let mut config = DifferentialAttentionConfig::new(HIDDEN, HEADS, key_value_heads, WIDTH, 1);
    (config.bias, config.precision_mode) = (true, precision_mode);
    let mut layer = config.init::<Cpu>(&Default::default()).unwrap();
    let vector = |width, salt| Param::from_tensor(matrix(1, width, salt).reshape([width]));
    let projections = [
        &mut layer.q_proj,
        &mut layer.k_proj,
        &mut layer.v_proj,
        &mut layer.o_proj,
    ];
    for (projection, salt) in projections.into_iter().zip([1.0, 2.0, 3.0, 4.0]) {
        let [input, output] = projection.weight.val().dims();
        projection.weight = Param::from_tensor(matrix(input, output, salt));
        projection.bias = Some(vector(output, salt + 40.0));
    }
    layer.lambda_q1 = vector(WIDTH, 5.0);
    layer.lambda_k1 = vector(WIDTH, 6.0);
    layer.lambda_q2 = vector(WIDTH, 7.0);
    layer.lambda_k2 = vector(WIDTH, 8.0);
    layer
}

/// The states that the layer reads.
fn states() -> Tensor<Cpu, 3> {
    matrix(ROWS * TOKENS, HIDDEN, 0.7).reshape([ROWS, TOKENS, HIDDEN])
}

/// Whether a query of a row may attend to a key.
fn is_visible(row: usize, query: usize, key: usize) -> bool {
    key <= query && !(row == 1 && key == 0)
}

/// Excludes the padding, while the layer adds the causal rule itself.
fn padding() -> Tensor<Cpu, 4, Bool> {
    let rows = (0..ROWS).flat_map(|row| {
        (0..HEADS * TOKENS).flat_map(move |_| (0..TOKENS).map(move |key| row == 1 && key == 0))
    });
    let links = TensorData::new(rows.collect::<Vec<_>>(), [ROWS, HEADS, TOKENS, TOKENS]);
    Tensor::from_data(links, &Default::default())
}

/// Attends to the states, in the layer's dtype; the caller owns the scope.
fn attend(
    layer: &DifferentialAttention<Cpu>,
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Tensor<Cpu, 3>> {
    let states = states().cast(layer.lambda_q1.val().dtype());
    let projection = layer.project_with_hooks(states.clone(), states, points(), hooks)?;
    layer.attend_with_hooks(projection, Some(padding()), true, points(), hooks)
}

/// Runs the layer in one scope and returns its output.
fn run(layer: &DifferentialAttention<Cpu>, hooks: &mut Hooks<'_, Cpu>) -> Vec<f32> {
    let catalog = layer.activation_points(points());
    host(hooks.run(catalog, |hooks| attend(layer, hooks)).unwrap())
}

/// Reads a tensor's numbers.
fn host<const D: usize>(tensor: Tensor<Cpu, D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().to_vec().unwrap()
}

/// Numbers of a tensor with four dimensions, for the oracle.
struct Grid {
    /// Row-major numbers.
    values: Vec<f32>,
    /// Extents.
    dims: [usize; 4],
}

impl Grid {
    /// Reads a tensor.
    fn of(tensor: Tensor<Cpu, 4>) -> Self {
        Self {
            dims: tensor.dims(),
            values: host(tensor),
        }
    }

    /// Returns one number.
    fn at(&self, place: [usize; 4]) -> f64 {
        let index = place
            .iter()
            .zip(self.dims)
            .fold(0, |index, (&place, extent)| index * extent + place);
        f64::from(self.values[index])
    }
}

/// Requires one number to be the expected one up to F32 rounding.
#[track_caller]
fn assert_number(name: &str, actual: f64, expected: f64) {
    let tolerance = 2.0e-5 * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance,
        "{name}: {actual} is not {expected}"
    );
}

/// The catalog names every emission once, in order, with all sizes, in both graphs.
#[test]
fn the_catalog_describes_every_emission_in_order() {
    for key_value_heads in LAYOUTS {
        for graph in GRAPHS {
            let layer = layer(key_value_heads, graph);
            let catalog = layer.activation_points(points());
            assert_eq!(catalog.len(), 10);
            assert_catalog_describes(&catalog, |hooks| attend(&layer, hooks));
        }
    }
}

/// Both graphs tell the shape and dtype of what they leave out, whatever else they compute.
#[test]
fn points_that_a_pass_leaves_out_keep_their_shape() {
    for (graph, dtype) in GRAPHS.into_iter().zip([DType::F32, DType::F16]) {
        let layer = layer(2, graph).map(&mut Cast(dtype));
        let catalog = layer.activation_points(points());
        assert_omitted_points_keep_their_shape(&catalog, [ROWS, TOKENS], |hooks| {
            attend(&layer, hooks)
        });
    }
}

/// Every activation is what the module documentation says, for every layout of the values.
///
/// The captures read what an edit of the queries, keys, and values leaves, and the scores,
/// contexts, and outputs have to follow from it.
#[test]
fn activations_follow_the_equations() {
    let cases = LAYOUTS.map(|heads| [(heads, false), (heads, true)]);
    for (key_value_heads, is_edited) in cases.into_iter().flatten() {
        let layer = layer(key_value_heads, AttentionPrecisionMode::EagerFp32Softmax);
        let points = points();
        let mut hooks = Hooks::new();
        if is_edited {
            hooks.edit(points.query(), |query| query * 0.5 + 0.3);
            hooks.edit(points.key(), |key| key * -0.4 + 0.2);
            hooks.edit(points.value(), |value| value * 1.5 - 0.1);
        }
        let captures = [
            points.query(),
            points.key(),
            points.value(),
            points.scores(),
            points.pattern(),
            points.head_context(),
            points.head_output(),
        ]
        .map(|point| hooks.capture(point));
        let output = run(&layer, &mut hooks);
        let [query, key, value, scores, pattern, context, written] =
            captures.map(|capture| Grid::of(hooks.get(&capture).unwrap()));
        let lambda = f64::from(host(layer.lambda(DType::F32))[0]);
        let weights = layer.weights().unwrap();
        let matrices = Grid::of(weights.output.unsqueeze());
        let bias = host(weights.output_bias.unwrap());
        // Every key/value head serves the same number of consecutive query heads.
        let native = |head: usize| head * key_value_heads / HEADS;

        for row in 0..ROWS {
            for token in 0..TOKENS {
                // The two maps of each pair, times the values of both heads.
                let mapped: Vec<Vec<f64>> = (0..HEADS)
                    .map(|head| {
                        let logits: Vec<f64> = (0..TOKENS)
                            .map(|other| {
                                let products = (0..WIDTH).map(|channel| {
                                    query.at([row, head, token, channel])
                                        * key.at([row, native(head), other, channel])
                                });
                                products.sum::<f64>() / (WIDTH as f64).sqrt()
                            })
                            .collect();
                        let mass = |other: usize| match is_visible(row, token, other) {
                            true => logits[other].exp(),
                            false => 0.0,
                        };
                        let total: f64 = (0..TOKENS).map(mass).sum();
                        let halves = [head % PAIRS, head % PAIRS + PAIRS];
                        let mut mapped = vec![0.0; 2 * WIDTH];
                        for (other, &logit) in logits.iter().enumerate() {
                            assert_number("score", scores.at([row, head, token, other]), logit);
                            let probability = if total > 0.0 {
                                mass(other) / total
                            } else {
                                0.0
                            };
                            let captured = pattern.at([row, head, token, other]);
                            assert_number("probability", captured, probability);
                            for (channel, mapped) in mapped.iter_mut().enumerate() {
                                let half = halves[channel / WIDTH];
                                let place = [row, native(half), other, channel % WIDTH];
                                *mapped += probability * value.at(place);
                            }
                        }
                        mapped
                    })
                    .collect();
                let mut sum: Vec<f64> = bias.iter().map(|&bias| f64::from(bias)).collect();
                for pair in 0..PAIRS {
                    let difference: Vec<f64> = mapped[pair]
                        .iter()
                        .zip(&mapped[pair + PAIRS])
                        .map(|(first, second)| first - lambda * second)
                        .collect();
                    let mean = difference.iter().map(|value| value * value).sum::<f64>()
                        / difference.len() as f64;
                    let scale = (1.0 - layer.lambda_init) / (mean + layer.norm_epsilon).sqrt();
                    for (half, head) in [pair, pair + PAIRS].into_iter().enumerate() {
                        let own = &difference[half * WIDTH..(half + 1) * WIDTH];
                        for (channel, value) in own.iter().enumerate() {
                            let captured = context.at([row, head, token, channel]);
                            assert_number("context", captured, value * scale);
                        }
                        for (output, sum) in sum.iter_mut().enumerate() {
                            let terms = own.iter().enumerate().map(|(channel, value)| {
                                value * scale * matrices.at([0, head, channel, output])
                            });
                            let expected = terms.sum::<f64>();
                            let captured = written.at([row, head, token, output]);
                            assert_number("head output", captured, expected);
                            *sum += expected;
                        }
                    }
                }
                for (channel, &expected) in sum.iter().enumerate() {
                    let index = (row * TOKENS + token) * HIDDEN + channel;
                    assert_number("output", f64::from(output[index]), expected);
                }
            }
        }
    }
}

/// Captures leave every bit alone, and only a requested matrix replaces the configured kernel.
#[test]
fn captures_keep_the_kernel_and_every_bit() {
    for key_value_heads in LAYOUTS {
        for graph in GRAPHS {
            let layer = layer(key_value_heads, graph).map(&mut Cast(DType::F16));
            let (plain, fused) = fused_audit::count(|| run(&layer, &mut Hooks::new()));
            let captured = |matrices: bool| {
                let mut hooks = Hooks::new();
                for point in layer.activation_points(points()) {
                    if matrices || !point.axes.contains(&Axis::Key) {
                        hooks.capture_dynamic(point);
                    }
                }
                fused_audit::count(|| run(&layer, &mut hooks))
            };
            let context = format!("{key_value_heads} key/value heads, {graph:?}");
            let is_eager = graph == AttentionPrecisionMode::EagerFp32Softmax;
            assert_eq!(fused == 0, is_eager, "{context}");
            assert_eq!(captured(false), (plain.clone(), fused), "{context}");
            let (output, calls) = captured(true);
            assert_eq!(calls, 0, "{context}");
            assert!(!is_eager || output == plain, "{context}");
        }
    }
}

/// A head that reads another state projects that state, and the others keep every bit.
#[test]
fn an_edited_input_moves_one_head() {
    let layer = layer(3, AttentionPrecisionMode::BackendDefault);
    let points = points();
    let changed = states() * -0.5;
    let moved = layer.project(changed.clone(), changed).unwrap();
    let plain = layer.project_self(states()).unwrap();
    for (input, point, moved, plain) in [
        (
            points.query_input(),
            points.query(),
            moved.query,
            plain.query,
        ),
        (points.key_input(), points.key(), moved.key, plain.key),
        (
            points.value_input(),
            points.value(),
            moved.value,
            plain.value,
        ),
    ] {
        let mut hooks = Hooks::new();
        hooks.edit(input.head(1), |state| state * -0.5);
        let capture = hooks.capture(point);
        run(&layer, &mut hooks);
        let actual = hooks.get(&capture).unwrap();
        for head in 0..actual.dims()[1] {
            let one = |tensor: &Tensor<Cpu, 4>| host(tensor.clone().narrow(1, head, 1));
            if head == 1 {
                assert!(max_gap(&one(&actual), &one(&moved)) < 1.0e-5);
                assert!(max_gap(&one(&actual), &one(&plain)) > 0.1);
            } else {
                assert_eq!(one(&actual), one(&plain), "head {head}");
            }
        }
    }
}

/// An edit moves the output through the matrix of its own head.
#[test]
fn edited_contexts_and_outputs_reach_the_residual_stream() {
    for key_value_heads in LAYOUTS {
        let layer = layer(key_value_heads, AttentionPrecisionMode::BackendDefault);
        let plain = run(&layer, &mut Hooks::new());
        let matrices = layer.weights().unwrap().output;
        for head in 0..HEADS {
            let change = matrix::<Cpu>(1, WIDTH, 9.0).unsqueeze::<4>();
            let written = change
                .clone()
                .matmul(matrices.clone().narrow(0, head, 1).unsqueeze::<4>());
            let written = host(written);
            let expected: Vec<f32> = plain
                .iter()
                .enumerate()
                .map(|(index, value)| value + written[index % HIDDEN])
                .collect();

            let mut hooks = Hooks::new();
            hooks.edit(points().head_context().head(head), move |context| {
                context + change.clone()
            });
            let actual = run(&layer, &mut hooks);
            assert!(max_gap(&actual, &expected) < 2.0e-5, "context {head}");

            let mut hooks = Hooks::new();
            let addend = Tensor::<Cpu, 1>::from_floats(written.as_slice(), &Default::default());
            hooks.edit(points().head_output().head(head), move |output| {
                output + addend.clone().unsqueeze()
            });
            let actual = run(&layer, &mut hooks);
            assert!(max_gap(&actual, &expected) < 2.0e-5, "output {head}");
        }
    }
}

/// Head outputs include the adapters of their row and add up to what the layer returns.
#[test]
fn head_outputs_include_the_adapters_of_each_row() {
    for weights in [None, Some([0.5, -2.0])] {
        let mut layer = layer(2, AttentionPrecisionMode::BackendDefault);
        let plain = run(&layer, &mut Hooks::new());
        let mut factors = adapter("probe", [HEADS * WIDTH, 2, HIDDEN], 0.5, 11.0);
        if let Some(weights) = weights {
            factors.set_row_weights(&weights).unwrap();
        }
        layer.o_proj.adapters.push(factors);
        let mut hooks = Hooks::new();
        let capture = hooks.capture(points().head_output());
        let output = run(&layer, &mut hooks);
        assert!(max_gap(&output, &plain) > 1.0e-2, "the adapter must matter");
        let bias = layer.o_proj.bias.as_ref().unwrap().val().unsqueeze::<3>();
        let sum = hooks.get(&capture).unwrap().sum_dim(1).squeeze_dim::<3>(1);
        assert!(max_gap(&host(sum + bias), &output) < 2.0e-5, "{weights:?}");
    }
}

/// Another map of one head moves its pair alone, and an edit opens no excluded link.
#[test]
fn an_edited_map_moves_both_heads_of_its_pair() {
    let layer = layer(2, AttentionPrecisionMode::EagerFp32Softmax);
    let contexts = |edited: Option<usize>| {
        let mut hooks = Hooks::new();
        if let Some(head) = edited {
            hooks.edit(points().pattern().head(head), |pattern| pattern.ones_like());
        }
        let pattern = hooks.capture(points().pattern());
        let context = hooks.capture(points().head_context());
        run(&layer, &mut hooks);
        (hooks.get(&pattern).unwrap(), hooks.get(&context).unwrap())
    };
    let (_, plain) = contexts(None);
    for edited in 0..HEADS {
        let (pattern, context) = contexts(Some(edited));
        let pattern = Grid::of(pattern);
        for row in 0..ROWS {
            for token in 0..TOKENS {
                for other in 0..TOKENS {
                    let expected = f64::from(u8::from(is_visible(row, token, other)));
                    assert_eq!(pattern.at([row, edited, token, other]), expected);
                }
            }
        }
        for head in 0..HEADS {
            let one = |tensor: &Tensor<Cpu, 4>| host(tensor.clone().narrow(1, head, 1));
            let is_same = one(&context) == one(&plain);
            assert_eq!(
                is_same,
                head % PAIRS != edited % PAIRS,
                "{edited} at {head}"
            );
        }
    }
}
