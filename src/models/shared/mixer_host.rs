//! Recurrent mixers on the host, written from their equations, for tests.
//!
//! The library evaluates many rows at once and a prompt in chunks. This oracle takes the
//! valid tokens of one text and goes through them one by one, with loops over F64 numbers.
//! It reads the parameters of a mixer and the states that enter it, so it shares no code with
//! what it checks.
//!
//! [`HostMixer::mix`] shows the numbers of every point to a visitor, which may change them, as
//! hooks do in the library. [`Call::assert_conforms`] compares the two:
//!
//! | what | against |
//! | --- | --- |
//! | the catalog of the mixer | the order of the equations, with every size the mixer fixes |
//! | output of a call with all captures | every bit of a call without hooks |
//! | every point and the output at every token | the equations |
//! | the same with one point changed at one token, for every point | the equations with the same change |
//! | padding | zero, and no effect of an edit |
//!
//! `assert_gradients_conform` compares every gradient with a difference of the equations.

#[cfg(feature = "autodiff")]
use burn::tensor::backend::AutodiffBackend;
use burn::{
    module::{Module, ModuleMapper, Param},
    tensor::{DType, Int, Tensor, TensorData, backend::Backend},
};

use super::test_support::{TestBackend, deterministic_parameters};
use crate::{
    delta_net::{GatedDeltaNet, GatedDeltaNetConfig},
    intervention::{Axis, Hooks, Point, PointInfo},
    mamba2::{Mamba2, Mamba2Config, Mamba2Mode},
    moe::host::{Host, HostLinear, assert_close, wide},
};

/// Adds a different number to every element of a module, so that no parameter is constant.
struct Ramp;

impl<B: Backend> ModuleMapper<B> for Ramp {
    /// Adds `0.001, 0.002, ...` to one parameter.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|x| {
            let count = x.shape().num_elements() as i64;
            let ramp = Tensor::<B, 1, Int>::arange(1..count + 1, &x.device());
            let ramp = ramp.float().mul_scalar(1e-3).reshape(x.dims());
            x + ramp
        })
    }
}

/// Casts every parameter of a module to one type.
pub(crate) struct Cast(
    /// The type of every parameter afterwards.
    pub(crate) DType,
);

impl<B: Backend> ModuleMapper<B> for Cast {
    /// Casts one parameter.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        param.map(|x| x.cast(self.0))
    }
}

/// Initializes a mixer whose parameters all vary and depend on `seed` alone.
pub(crate) fn delta_net<B: Backend>(config: GatedDeltaNetConfig, seed: u64) -> GatedDeltaNet<B> {
    let mixer = config.init(&Default::default()).unwrap();
    let mut mixer = deterministic_parameters::<B, _>(mixer.map(&mut Ramp), seed);
    // Taps of order one, however many channels the convolution has.
    let scale = (mixer.convolution_channels as f64).sqrt();
    mixer.conv1d.weight = mixer.conv1d.weight.map(|taps| taps * scale);
    mixer
}

/// Initializes a mixer whose parameters all vary and depend on `seed` alone.
pub(crate) fn mamba2<B: Backend>(config: &Mamba2Config, seed: u64) -> Mamba2<B> {
    let mixer = config.init(&Default::default()).unwrap();
    let mut mixer = deterministic_parameters::<B, _>(mixer.map(&mut Ramp), seed);
    let scale = (mixer.convolution_channels as f64).sqrt();
    mixer.conv1d.weight = mixer.conv1d.weight.map(|taps| taps * scale);
    mixer
}

/// Makes `[batch, token, channel]` states in `[-1, 1]` that look random and depend on `seed`.
pub(crate) fn states<B: Backend>(shape: [usize; 3], seed: u64) -> Tensor<B, 3> {
    let count = shape.iter().product::<usize>();
    let state = |index: usize| {
        let phase = (index as f64 + 1.0) * 12.9898 + seed as f64 * 78.233;
        (2.0 * (phase.sin() * 43758.5453).fract()) as f32 / 2.0
    };
    let values = (0..count).map(state).collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(values, shape), &Default::default())
}

/// Returns the gradient of a weighted sum of a mixer's outputs with respect to its text.
///
/// `mix` maps `[batch, token, channel]` states to the outputs, whose weights look random.
#[cfg(all(feature = "autodiff", feature = "cpu"))]
pub(crate) fn text_gradient<B: AutodiffBackend>(
    text: Tensor<B, 3>,
    mix: impl FnOnce(Tensor<B, 3>) -> Tensor<B, 3>,
) -> Vec<f32> {
    let text = text.require_grad();
    let output = mix(text.clone());
    let weights = states(output.dims(), 7);
    let gradients = (output * weights).sum().backward();
    let gradient = text.grad(&gradients).unwrap();
    gradient.into_data().to_vec().unwrap()
}

/// Numbers of one point for one text: `[token][head][channel]`, with a single channel where the
/// point has one number per head.
pub(crate) type Grid = Vec<Vec<Vec<f64>>>;

/// Sees the numbers of a point by name once the mixer has computed them, and may change them.
pub(crate) type Visitor<'a> = dyn FnMut(&'static str, &mut Grid) + 'a;

/// The equations of a mixer.
pub(crate) trait HostMixer {
    /// Names of its points in the order in which they are computed.
    fn names(&self) -> &'static [&'static str];

    /// Mixes the text `[token][channel]`, starting from an empty state.
    fn mix(&self, text: &[Vec<f64>], visit: &mut Visitor<'_>) -> Vec<Vec<f64>>;
}

/// `x sigmoid(x)`.
fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

/// `1 / (1 + exp(-x))`.
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `ln(1 + exp(x))`.
fn softplus(x: f64) -> f64 {
    x.exp().ln_1p()
}

/// Reads a parameter vector.
fn vector<B: Backend>(tensor: Tensor<B, 1>) -> Vec<f64> {
    wide(&Host::read(tensor).values)
}

/// A causal convolution of every channel on its own.
#[derive(Clone, Debug)]
struct HostConvolution {
    /// Weights `[channel][tap]`; the last tap reads the current token.
    taps: Vec<Vec<f64>>,
    /// Number added to every channel.
    bias: Vec<f64>,
}

impl HostConvolution {
    /// Reads weights `[channel, 1, tap]`.
    fn read<B: Backend>(weight: Tensor<B, 3>, bias: Option<Tensor<B, 1>>) -> Self {
        let [channels, _, _] = weight.dims();
        let weight = Host::read(weight);
        Self {
            taps: (0..channels).map(|c| wide(weight.at(&[c]))).collect(),
            bias: bias.map_or(vec![0.0; channels], vector),
        }
    }

    /// Mixes each token `[token][channel]` with the ones before it, then applies SiLU.
    fn apply(&self, text: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let channel = |token: usize, channel: usize| {
            let taps = &self.taps[channel];
            let sum = taps.iter().rev().enumerate().map(|(back, tap)| {
                let earlier = token.checked_sub(back);
                tap * earlier.map_or(0.0, |token| text[token][channel])
            });
            silu(sum.sum::<f64>() + self.bias[channel])
        };
        let channels = 0..self.taps.len();
        (0..text.len())
            .map(|token| channels.clone().map(|c| channel(token, c)).collect())
            .collect()
    }
}

/// Takes `heads` neighbouring vectors of `width` channels, the first at channel `start`.
fn heads(text: &[Vec<f64>], start: usize, heads: usize, width: usize) -> Grid {
    let token = |channels: &Vec<f64>| {
        let own = &channels[start..start + heads * width];
        own.chunks_exact(width).map(<[f64]>::to_vec).collect()
    };
    text.iter().map(token).collect()
}

/// Computes one number per token and head.
fn per_head(tokens: usize, heads: usize, number: impl Fn(usize, usize) -> f64) -> Grid {
    let token = |token| (0..heads).map(|head| vec![number(token, head)]).collect();
    (0..tokens).map(token).collect()
}

/// `sum_i weights[i] rows[i]`.
fn weighted_sum(weights: &[f64], rows: &[Vec<f64>]) -> Vec<f64> {
    let mut sum = vec![0.0; rows[0].len()];
    for (weight, row) in weights.iter().zip(rows) {
        for (sum, entry) in sum.iter_mut().zip(row) {
            *sum += weight * entry;
        }
    }
    sum
}

/// `x / sqrt(mean(x^2) + epsilon)`.
fn root_mean_square_norm(x: &[f64], epsilon: f64) -> Vec<f64> {
    let mean = x.iter().map(|x| x * x).sum::<f64>() / x.len() as f64;
    x.iter().map(|x| x / (mean + epsilon).sqrt()).collect()
}

/// Gated DeltaNet:
///
/// ```text
/// S' = d_t S_{t-1}
/// S_t = S' + k_t (beta_t (v_t - k_t^T S'))^T
/// y_t = q_t^T S_t / sqrt(d_k)
/// o_t = W (norm(y_t) * silu(z_t))
/// ```
#[derive(Clone, Debug)]
pub(crate) struct HostDeltaNet {
    /// Projection to queries, keys, and values.
    operands: HostLinear,
    /// Projection to the gate `z`.
    gate: HostLinear,
    /// Projection to `b`, with `beta = sigmoid(b)`.
    strength: HostLinear,
    /// Projection to `a`, with `d = exp(-rate softplus(a + bias))`.
    decay: HostLinear,
    /// Convolution of the operands.
    convolution: HostConvolution,
    /// The bias of `a`, one per head.
    decay_bias: Vec<f64>,
    /// The rate, one per head.
    rates: Vec<f64>,
    /// Scale of the normalized output, one per channel of a head.
    scale: Vec<f64>,
    /// Stabilizer of the output norm.
    epsilon: f64,
    /// Stabilizer of the unit length of queries and keys.
    unit_epsilon: f64,
    /// Projection of all heads to the residual stream.
    output: HostLinear,
    /// Number and width of the projected query and key heads.
    key_heads: [usize; 2],
    /// Number and width of the value heads, each with a state of its own.
    value_heads: [usize; 2],
}

impl HostDeltaNet {
    /// Reads the parameters.
    pub(crate) fn read<B: Backend>(mixer: &GatedDeltaNet<B>) -> Self {
        let rates = vector(mixer.a_log.val());
        Self {
            operands: HostLinear::read(&mixer.in_proj_qkv),
            gate: HostLinear::read(&mixer.in_proj_z),
            strength: HostLinear::read(&mixer.in_proj_b),
            decay: HostLinear::read(&mixer.in_proj_a),
            convolution: HostConvolution::read(mixer.conv1d.weight.val(), None),
            decay_bias: vector(mixer.dt_bias.val()),
            rates: rates.into_iter().map(f64::exp).collect(),
            scale: vector(mixer.norm.weight.val()),
            epsilon: mixer.norm.epsilon,
            unit_epsilon: mixer.rule_config.qk_l2_epsilon,
            output: HostLinear::read(&mixer.out_proj),
            key_heads: [mixer.key_heads, mixer.key_head_dim],
            value_heads: [mixer.value_heads, mixer.value_head_dim],
        }
    }

    /// Takes one unit vector per value head from the projected heads at channel `start`.
    fn unit_vectors(&self, mixed: &[Vec<f64>], start: usize) -> Grid {
        let [projected, width] = self.key_heads;
        let count = self.value_heads[0];
        let unit = |vector: &Vec<f64>| {
            let square = vector.iter().map(|x| x * x).sum::<f64>();
            let length = (square + self.unit_epsilon).sqrt();
            vector.iter().map(|x| x / length).collect()
        };
        heads(mixed, start, projected, width)
            .iter()
            .map(|own| {
                (0..count)
                    .map(|h| unit(&own[h * projected / count]))
                    .collect()
            })
            .collect()
    }
}

impl HostMixer for HostDeltaNet {
    /// Lists the operands of the rule, what it returns, and the gate.
    fn names(&self) -> &'static [&'static str] {
        &[
            "query",
            "key",
            "value",
            "decay",
            "write_strength",
            "head_output",
            "output_gate",
        ]
    }

    /// Walks through the tokens with one matrix `S` per value head.
    fn mix(&self, text: &[Vec<f64>], visit: &mut Visitor<'_>) -> Vec<Vec<f64>> {
        let project = |projection: &HostLinear| {
            let vectors = text.iter().map(|x| projection.apply(x));
            vectors.collect::<Vec<_>>()
        };
        let mixed = self.convolution.apply(&project(&self.operands));
        let keys = self.key_heads[0] * self.key_heads[1];
        let [count, width] = self.value_heads;

        let mut query = self.unit_vectors(&mixed, 0);
        visit("query", &mut query);
        let mut key = self.unit_vectors(&mixed, keys);
        visit("key", &mut key);
        let mut value = heads(&mixed, 2 * keys, count, width);
        visit("value", &mut value);
        let a = project(&self.decay);
        let mut decay = per_head(text.len(), count, |token, head| {
            (-self.rates[head] * softplus(a[token][head] + self.decay_bias[head])).exp()
        });
        visit("decay", &mut decay);
        let b = project(&self.strength);
        let mut strength = per_head(text.len(), count, |token, head| sigmoid(b[token][head]));
        visit("write_strength", &mut strength);

        let mut states = vec![vec![vec![0.0; width]; self.key_heads[1]]; count];
        let mut read = Grid::new();
        for token in 0..text.len() {
            let own = states.iter_mut().enumerate().map(|(head, state)| {
                let (key, value) = (&key[token][head], &value[token][head]);
                for entry in state.iter_mut().flatten() {
                    *entry *= decay[token][head][0];
                }
                let found = weighted_sum(key, state);
                for (k, row) in key.iter().zip(state.iter_mut()) {
                    for ((entry, v), found) in row.iter_mut().zip(value).zip(&found) {
                        *entry += k * strength[token][head][0] * (v - found);
                    }
                }
                let length = (key.len() as f64).sqrt();
                let sum = weighted_sum(&query[token][head], state);
                sum.iter().map(|y| y / length).collect()
            });
            read.push(own.collect());
        }
        visit("head_output", &mut read);
        let mut gate = heads(&project(&self.gate), 0, count, width);
        gate.iter_mut()
            .flatten()
            .flatten()
            .for_each(|z| *z = silu(*z));
        visit("output_gate", &mut gate);

        let output = |(read, gate): (&Vec<Vec<f64>>, &Vec<Vec<f64>>)| {
            let gated = read.iter().zip(gate).flat_map(|(y, gate)| {
                let normalized = root_mean_square_norm(y, self.epsilon);
                let factors = self.scale.iter().zip(gate).map(|(s, g)| s * g);
                normalized.into_iter().zip(factors).map(|(y, f)| y * f)
            });
            self.output.apply(&gated.collect::<Vec<_>>())
        };
        read.iter().zip(&gate).map(output).collect()
    }
}

/// Mamba-2:
///
/// ```text
/// S_t = exp(dt_t A) S_{t-1} + dt_t x_t B_t^T
/// y_t = S_t C_t + D x_t
/// o_t = W norm(y_t * silu(z_t))
/// ```
#[derive(Clone, Debug)]
pub(crate) struct HostMamba2 {
    /// Projection to `[z, x, B, C, dt]`.
    input: HostLinear,
    /// Convolution of `x`, `B`, and `C`.
    convolution: HostConvolution,
    /// The bias of the steps, one per head.
    step_bias: Vec<f64>,
    /// Bounds of the steps.
    limits: [f64; 2],
    /// The rates `A`, one per head.
    rates: Vec<f64>,
    /// The factors `D`, one per head.
    skip: Vec<f64>,
    /// Scale of the normalized output, one per channel.
    scale: Vec<f64>,
    /// Stabilizer of the output norm.
    epsilon: f64,
    /// Projection of all heads to the residual stream.
    output: HostLinear,
    /// Number and width of the heads.
    heads: [usize; 2],
    /// Number of groups that share `B` and `C`, and the width of these.
    groups: [usize; 2],
}

impl HostMamba2 {
    /// Reads the parameters and the bounds that apply to the steps in `mode`.
    pub(crate) fn read<B: Backend>(mixer: &Mamba2<B>, mode: Mamba2Mode) -> Self {
        let limits = mixer.time_step_clamp.for_mode(mode);
        let upper = limits.and_then(|limits| limits.upper);
        Self {
            input: HostLinear::read(&mixer.in_proj),
            convolution: HostConvolution::read(
                mixer.conv1d.weight.val(),
                mixer.conv1d.bias.as_ref().map(|bias| bias.val()),
            ),
            step_bias: vector(mixer.dt_bias.val()),
            limits: [
                limits.map_or(0.0, |limits| limits.lower),
                upper.unwrap_or(f64::INFINITY),
            ],
            rates: vector(mixer.a_log.val()).iter().map(|a| -a.exp()).collect(),
            skip: vector(mixer.d.val()),
            scale: vector(mixer.norm.weight.val()),
            epsilon: mixer.norm.epsilon,
            output: HostLinear::read(&mixer.out_proj),
            heads: [mixer.num_heads, mixer.head_dim],
            groups: [mixer.groups, mixer.state_size],
        }
    }
}

impl HostMixer for HostMamba2 {
    /// Lists the operands of the recurrence, what it returns, and the gate.
    fn names(&self) -> &'static [&'static str] {
        &[
            "value",
            "write",
            "read",
            "time_step",
            "decay",
            "head_output",
            "output_gate",
        ]
    }

    /// Walks through the tokens with one matrix `S` per head.
    fn mix(&self, text: &[Vec<f64>], visit: &mut Visitor<'_>) -> Vec<Vec<f64>> {
        let [count, width] = self.heads;
        let [groups, coordinates] = self.groups;
        let inner = count * width;
        let steps = inner + inner + 2 * groups * coordinates;
        let projected = text.iter().map(|x| self.input.apply(x)).collect::<Vec<_>>();
        let operands = projected.iter().map(|p| p[inner..steps].to_vec());
        let mixed = self.convolution.apply(&operands.collect::<Vec<_>>());

        let mut value = heads(&mixed, 0, count, width);
        visit("value", &mut value);
        let mut write = heads(&mixed, inner, groups, coordinates);
        visit("write", &mut write);
        let mut read = heads(&mixed, inner + groups * coordinates, groups, coordinates);
        visit("read", &mut read);
        let mut step = per_head(text.len(), count, |token, head| {
            let step = softplus(projected[token][steps + head] + self.step_bias[head]);
            step.max(self.limits[0]).min(self.limits[1])
        });
        visit("time_step", &mut step);
        let mut decay = per_head(text.len(), count, |token, head| {
            (step[token][head][0] * self.rates[head]).exp()
        });
        visit("decay", &mut decay);

        let mut states = vec![vec![vec![0.0; coordinates]; width]; count];
        let mut output = Grid::new();
        for token in 0..text.len() {
            let own = states.iter_mut().enumerate().map(|(head, state)| {
                let (x, group) = (&value[token][head], head * groups / count);
                let (step, decay) = (step[token][head][0], decay[token][head][0]);
                for (x, row) in x.iter().zip(state.iter_mut()) {
                    for (entry, b) in row.iter_mut().zip(&write[token][group]) {
                        *entry = decay * *entry + step * x * b;
                    }
                }
                let stored = state.iter().map(|row| {
                    let products = row.iter().zip(&read[token][group]).map(|(s, c)| s * c);
                    products.sum::<f64>()
                });
                let direct = x.iter().map(|x| self.skip[head] * x);
                stored.zip(direct).map(|(s, d)| s + d).collect()
            });
            output.push(own.collect());
        }
        visit("head_output", &mut output);
        let mut gate = heads(&projected, 0, count, width);
        gate.iter_mut()
            .flatten()
            .flatten()
            .for_each(|z| *z = silu(*z));
        visit("output_gate", &mut gate);

        let mix = |(output, gate): (&Vec<Vec<f64>>, &Vec<Vec<f64>>)| {
            let gated = output.concat().into_iter().zip(gate.concat());
            let gated = gated.map(|(y, gate)| y * gate).collect::<Vec<_>>();
            let normalized = gated.chunks_exact(inner / groups);
            let normalized =
                normalized.flat_map(|group| root_mean_square_norm(group, self.epsilon));
            let scaled = normalized.zip(&self.scale).map(|(y, scale)| y * scale);
            self.output.apply(&scaled.collect::<Vec<_>>())
        };
        output.iter().zip(&gate).map(mix).collect()
    }
}

/// One row of a call.
pub(crate) struct Row<'a> {
    /// The equations of the mixer in the mode of this row.
    pub(crate) mixer: &'a dyn HostMixer,
    /// Tokens that earlier calls have put into the state.
    pub(crate) before: Vec<Vec<f64>>,
    /// States that enter the mixer at every column; `None` where there is no token.
    pub(crate) columns: Vec<Option<Vec<f64>>>,
}

impl<'a> Row<'a> {
    /// Describes every row of `[batch, column, channel]` states whose state is empty before.
    pub(crate) fn of(mixer: &'a dyn HostMixer, input: &Host, valid: &[Vec<bool>]) -> Vec<Self> {
        let state = |row: usize, column: usize| wide(input.at(&[row, column]));
        let row = |(row, valid): (usize, &Vec<bool>)| Self {
            mixer,
            before: Vec::new(),
            columns: (0..valid.len())
                .map(|column| valid[column].then(|| state(row, column)))
                .collect(),
        };
        valid.iter().enumerate().map(row).collect()
    }

    /// Lists the columns that hold a token.
    fn tokens(&self) -> Vec<usize> {
        let columns = 0..self.columns.len();
        columns.filter(|&c| self.columns[c].is_some()).collect()
    }

    /// Returns the column whose token the checks change: one in the middle of the row.
    fn changed(&self) -> Option<usize> {
        let tokens = self.tokens();
        tokens.get(tokens.len() / 2).copied()
    }

    /// Evaluates the whole text. `visit` also receives the position of the first own token.
    ///
    /// Returns the output at the tokens of the row.
    fn mix(&self, visit: &mut dyn FnMut(&'static str, &mut Grid, usize)) -> Vec<Vec<f64>> {
        let tokens = self.tokens();
        let own = tokens.iter().filter_map(|&c| self.columns[c].clone());
        let text = [self.before.clone(), own.collect()].concat();
        let before = self.before.len();
        let output = self
            .mixer
            .mix(&text, &mut |name, grid| visit(name, grid, before));
        output[before..].to_vec()
    }

    /// Evaluates the text with [`change`] at one token of the point `edited`.
    ///
    /// Returns the numbers of every point after the change, and the output.
    fn evaluate(&self, edited: Option<&str>) -> (Vec<Grid>, Vec<Vec<f64>>) {
        let own = self.tokens();
        let changed = own.iter().position(|&c| Some(c) == self.changed());
        let mut points = Vec::new();
        let output = self.mix(&mut |name, grid, before| {
            if let (true, Some(changed)) = (Some(name) == edited, changed) {
                let token = grid[before + changed].iter_mut().flatten();
                token.for_each(|x| *x = change(*x));
            }
            points.push(grid[before..].to_vec());
        });
        (points, output)
    }

    /// Returns the largest difference that [`change`] at a point makes to an output.
    fn effect(&self, edited: &str) -> f64 {
        let [plain, edited] = [None, Some(edited)].map(|edited| self.evaluate(edited).1.concat());
        let gaps = plain.iter().zip(&edited).map(|(x, y)| (x - y).abs());
        gaps.fold(0.0, f64::max)
    }
}

/// The change that the checks make at a token. It keeps steps, decays, and strengths positive.
fn change(x: f64) -> f64 {
    0.5 * x + 0.25
}

/// One call of a mixer, wherever it runs.
pub(crate) struct Call<'a> {
    /// The catalog of the mixer.
    pub(crate) points: Vec<PointInfo>,
    /// What each row of the batch holds.
    pub(crate) rows: Vec<Row<'a>>,
    /// Output of the call without hooks, `[row, column, channel]`.
    pub(crate) plain: TensorData,
    /// Evaluates the call with some hooks and returns the output of the mixer.
    #[allow(clippy::type_complexity)]
    pub(crate) run: &'a dyn Fn(&mut Hooks<'_, TestBackend>) -> Tensor<TestBackend, 3>,
}

impl Call<'_> {
    /// Checks the call as the module documentation says.
    ///
    /// `tolerance` bounds the difference from the F64 equations, relative above one.
    pub(crate) fn assert_conforms(&self, tolerance: f64) {
        for row in &self.rows {
            let names = self.points.iter().map(|point| short(&point.name));
            assert_eq!(names.collect::<Vec<_>>(), row.mixer.names());
        }
        for point in &self.points {
            // The engine compares the stated sizes with every tensor it sees.
            let input = [Axis::Batch, Axis::Token];
            let fixed = point.axes.iter().filter(|axis| !input.contains(axis));
            for &axis in fixed {
                let context = format!("{} states no size along {axis:?}", point.name);
                assert!(point.size(axis).is_some(), "{context}");
            }
        }
        let (seen, output) = self.observe(None);
        assert_eq!(output, self.plain, "captures changed the output");
        self.assert_matches(None, &seen, output, tolerance);
        for point in &self.points {
            let (seen, output) = self.observe(Some(point));
            self.assert_matches(Some(short(&point.name)), &seen, output, tolerance);
        }
        self.assert_padding_takes_no_edit();
    }

    /// Asserts that the changes of [`Self::assert_conforms`] matter: each moves an output of
    /// some row by more than `least`.
    pub(crate) fn assert_changes_matter(&self, least: f64) {
        for point in &self.points {
            let effects = self.rows.iter().map(|row| row.effect(short(&point.name)));
            let effect = effects.fold(0.0, f64::max);
            assert!(effect > least, "{}: {effect}", point.name);
        }
    }

    /// Captures every point, with [`change`] at one token of every row of `edited`.
    fn observe(&self, edited: Option<&PointInfo>) -> (Vec<Host>, TensorData) {
        let mut hooks = Hooks::new();
        for (row, content) in self.rows.iter().enumerate() {
            if let (Some(point), Some(column)) = (edited, content.changed()) {
                edit(&mut hooks, point, row, column, |x| x * 0.5 + 0.25);
            }
        }
        let captures = self.points.iter().cloned();
        let captures = captures.map(|point| hooks.capture_dynamic(point));
        let captures = captures.collect::<Vec<_>>();
        let output = (self.run)(&mut hooks).into_data();
        let read = |capture| {
            let activation = hooks.get_dynamic(capture).unwrap();
            Host::reshaped(activation.values, activation.shape)
        };
        (captures.iter().map(read).collect(), output)
    }

    /// Compares all points and the output with the equations.
    fn assert_matches(
        &self,
        edited: Option<&str>,
        seen: &[Host],
        output: TensorData,
        tolerance: f64,
    ) {
        let output = Host::read(Tensor::<TestBackend, 3>::from_data(
            output,
            &Default::default(),
        ));
        for (row, content) in self.rows.iter().enumerate() {
            let (expected, mixed) = content.evaluate(edited);
            let mut position = 0;
            for (column, token) in content.columns.iter().enumerate() {
                for (point, (seen, expected)) in self.points.iter().zip(seen.iter().zip(&expected))
                {
                    let context =
                        format!("{} at {:?}, edited {edited:?}", point.name, [row, column]);
                    for head in 0..seen.extent(1) {
                        let seen = seen.at(&[row, head, column]);
                        if token.is_some() {
                            let expected = &expected[position][head];
                            assert_close(&context, seen, expected, tolerance);
                        } else {
                            assert!(seen.iter().all(|&x| x == 0.0), "{context}: padding");
                        }
                    }
                }
                if token.is_some() {
                    let context = format!("output at {:?}, edited {edited:?}", [row, column]);
                    let seen = output.at(&[row, column]);
                    assert_close(&context, seen, &mixed[position], tolerance);
                    position += 1;
                }
            }
        }
    }

    /// Asserts that an edit of the columns without a token leaves every bit of the others.
    ///
    /// An edited decay makes the algorithms multiply factors instead of adding logarithms, so
    /// the reference is an edit there that changes nothing.
    fn assert_padding_takes_no_edit(&self) {
        let output = |change: fn(Tensor<TestBackend, 1>) -> Tensor<TestBackend, 1>| {
            let mut hooks = Hooks::new();
            for (row, content) in self.rows.iter().enumerate() {
                let columns = content.columns.iter().enumerate();
                for (column, _) in columns.filter(|(_, token)| token.is_none()) {
                    for point in &self.points {
                        edit(&mut hooks, point, row, column, change);
                    }
                }
            }
            let output = Host::read((self.run)(&mut hooks));
            let mut tokens = Vec::new();
            for (row, content) in self.rows.iter().enumerate() {
                for column in content.tokens() {
                    tokens.push(output.at(&[row, column]).to_vec());
                }
            }
            tokens
        };
        assert_eq!(
            output(|x| x + 100.0),
            output(|x| x),
            "an edit reached padding"
        );
    }
}

/// Returns the last part of a point's name.
fn short(name: &str) -> &str {
    name.rsplit_once('.').map_or(name, |(_, short)| short)
}

/// Registers an edit of everything a point of rank three or four shows at one token.
fn edit(
    hooks: &mut Hooks<'_, TestBackend>,
    point: &PointInfo,
    row: usize,
    column: usize,
    change: fn(Tensor<TestBackend, 1>) -> Tensor<TestBackend, 1>,
) {
    /// Registers it at a point of rank `D`.
    fn typed<const D: usize>(
        hooks: &mut Hooks<'_, TestBackend>,
        point: &PointInfo,
        [row, column]: [usize; 2],
        change: fn(Tensor<TestBackend, 1>) -> Tensor<TestBackend, 1>,
    ) {
        let point = Point::<D>::try_from(point.clone()).unwrap();
        hooks.edit(point.batch(row).token(column), move |x| {
            let shape = x.dims();
            change(x.flatten(0, D - 1)).reshape(shape)
        });
    }
    match point.rank() {
        3 => typed::<3>(hooks, point, [row, column], change),
        4 => typed::<4>(hooks, point, [row, column], change),
        rank => panic!("{} has rank {rank}", point.name),
    }
}

/// The differentiable test backend.
#[cfg(feature = "autodiff")]
pub(crate) type Ad = burn::backend::Autodiff<TestBackend>;

/// A capture with its gradient at a point whose rank is known at run time.
#[cfg(feature = "autodiff")]
enum Probe {
    /// One number per head and token.
    Numbers(
        /// The capture, `[batch, head, token]`.
        crate::intervention::Capture<3>,
    ),
    /// One vector per head and token.
    Vectors(
        /// The capture, `[batch, head, token, channel]`.
        crate::intervention::Capture<4>,
    ),
}

#[cfg(feature = "autodiff")]
impl Probe {
    /// Registers the capture.
    fn new(hooks: &mut Hooks<'_, Ad>, point: &PointInfo) -> Self {
        match point.rank() {
            3 => {
                Self::Numbers(hooks.capture_with_grad(Point::<3>::try_from(point.clone()).unwrap()))
            }
            _ => {
                Self::Vectors(hooks.capture_with_grad(Point::<4>::try_from(point.clone()).unwrap()))
            }
        }
    }

    /// Reads the gradient.
    fn read(&self, hooks: &Hooks<'_, Ad>, gradients: &<Ad as AutodiffBackend>::Gradients) -> Host {
        match self {
            Self::Numbers(capture) => Host::read(hooks.gradient(capture, gradients).unwrap()),
            Self::Vectors(capture) => Host::read(hooks.gradient(capture, gradients).unwrap()),
        }
    }
}

/// Asserts that the gradient at every number of every point is the slope of the equations.
///
/// The loss is a weighted sum of the outputs at all tokens. `cut` is a column whose decays an
/// earlier edit sets to zero. The slope is a central difference of the F64 equations, so its
/// own error lies far below F32 rounding.
#[cfg(feature = "autodiff")]
pub(crate) fn assert_gradients_conform(
    points: &[PointInfo],
    rows: &[Row<'_>],
    cut: Option<usize>,
    run: &dyn Fn(&mut Hooks<'_, Ad>) -> Tensor<Ad, 3>,
    tolerance: f64,
) {
    /// Half the distance of the two evaluations.
    const STEP: f64 = 1e-5;
    let weight = |row: usize, column: usize, channel: usize| {
        ((5 * row + 3 * column + channel) as f64 * 0.7 + 0.4).sin()
    };
    let mut hooks = Hooks::new();
    if let Some(column) = cut {
        let decay = points.iter().find(|point| short(&point.name) == "decay");
        let decay = Point::<3>::try_from(decay.unwrap().clone()).unwrap();
        hooks.edit(decay.token(column), |decay| decay.zeros_like());
    }
    let probes = points.iter().map(|point| Probe::new(&mut hooks, point));
    let probes = probes.collect::<Vec<_>>();
    let output = run(&mut hooks);
    let shape = output.dims();
    let mut weights = Vec::new();
    for (row, content) in rows.iter().enumerate() {
        for (column, token) in content.columns.iter().enumerate() {
            let own = |channel| match token {
                Some(_) => weight(row, column, channel) as f32,
                None => 0.0,
            };
            weights.extend((0..shape[2]).map(own));
        }
    }
    let weights = Tensor::from_data(TensorData::new(weights, shape), &output.device());
    let gradients = (output * weights).sum().backward();

    for (point, probe) in points.iter().zip(&probes) {
        let seen = probe.read(&hooks, &gradients);
        for (row, content) in rows.iter().enumerate() {
            let own = content.tokens();
            // The loss with `shift` added to one number of the point.
            let loss = |[position, head, channel]: [usize; 3], shift: f64| {
                let output = content.mix(&mut |name, grid, before| {
                    let cut = own.iter().position(|&column| Some(column) == cut);
                    if let ("decay", Some(cut)) = (name, cut) {
                        grid[before + cut]
                            .iter_mut()
                            .flatten()
                            .for_each(|d| *d = 0.0);
                    }
                    if name == short(&point.name) {
                        grid[before + position][head][channel] += shift;
                    }
                });
                let tokens = output.iter().zip(&own);
                let terms = tokens.flat_map(|(token, &column)| {
                    let channels = token.iter().enumerate();
                    channels.map(move |(channel, y)| weight(row, column, channel) * y)
                });
                terms.sum::<f64>()
            };
            for column in 0..content.columns.len() {
                for head in 0..seen.extent(1) {
                    let seen = seen.at(&[row, head, column]);
                    let context =
                        format!("{} at {:?}, cut {cut:?}", point.name, [row, head, column]);
                    let Some(position) = own.iter().position(|&own| own == column) else {
                        assert!(seen.iter().all(|&g| g == 0.0), "{context}: padding");
                        continue;
                    };
                    let slope = |channel| {
                        let place = [position, head, channel];
                        (loss(place, STEP) - loss(place, -STEP)) / (2.0 * STEP)
                    };
                    let expected = (0..seen.len()).map(slope).collect::<Vec<_>>();
                    assert_close(&context, seen, &expected, tolerance);
                }
            }
        }
    }
}
