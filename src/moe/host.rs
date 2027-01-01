//! A sparse layer on the host, written from its equations, for tests.
//!
//! The library ranks all tokens at once, gathers their states by expert, and puts the
//! results back into place. This oracle goes token by token and slot by slot with loops
//! over F64 numbers. It reads the parameters, the input of the layer, and a routing rule
//! that each test states in its own words, so it shares no code with what it checks.

use burn::tensor::{Tensor, backend::Backend};

use super::SparseMoe;
use crate::{
    architecture::Activation,
    feed_forward::{ClampedSwiGlu, DenseFeedForward, GatedFeedForward},
    intervention::{Capture, Hooks, Layer},
    projection::Projection,
};

/// A tensor on the host, row-major, in F32.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Host {
    /// Extent of every axis.
    shape: Vec<usize>,
    /// All elements.
    pub(crate) values: Vec<f32>,
}

impl Host {
    /// Reads a tensor of any floating dtype.
    pub(crate) fn read<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Self {
        let shape = tensor.dims().to_vec();
        let values = tensor.into_data().convert::<f32>().to_vec().unwrap();
        Self { shape, values }
    }

    /// Reads row-major elements of a shape known at run time.
    pub(crate) fn reshaped<B: Backend>(values: Tensor<B, 1>, shape: Vec<usize>) -> Self {
        let values = Self::read(values).values;
        assert_eq!(values.len(), shape.iter().product::<usize>());
        Self { shape, values }
    }

    /// Returns the elements below one index of the leading axes.
    pub(crate) fn at(&self, leading: &[usize]) -> &[f32] {
        let mut start = 0;
        for (&index, &extent) in leading.iter().zip(&self.shape) {
            assert!(index < extent, "{leading:?} is outside {:?}", self.shape);
            start = start * extent + index;
        }
        let size = self.shape[leading.len()..].iter().product::<usize>();
        &self.values[start * size..(start + 1) * size]
    }

    /// Returns the extent of an axis.
    pub(crate) fn extent(&self, axis: usize) -> usize {
        self.shape[axis]
    }

    /// Returns the largest magnitude.
    pub(crate) fn largest(&self) -> f32 {
        self.values.iter().fold(0.0, |most, x| most.max(x.abs()))
    }
}

/// Widens host numbers.
pub(crate) fn wide(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| f64::from(value)).collect()
}

/// Asserts that every number is within `tolerance`, relative to the largest expected one.
pub(crate) fn assert_close(context: &str, actual: &[f32], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len(), "{context}: size");
    let scale = expected
        .iter()
        .fold(1.0, |scale: f64, x| scale.max(x.abs()));
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(actual) - expected).abs() <= tolerance * scale,
            "{context}: element {index} is {actual}, expected {expected}"
        );
    }
}

/// The map `y = x W + b` of a projection without adapters.
#[derive(Clone, Debug)]
pub(crate) struct HostLinear {
    /// Rows of `W: [input, output]`, one after the other, in F32 because the experts of one
    /// published layer hold half a billion of them.
    weight: Vec<f32>,
    /// Number of outputs.
    output: usize,
    /// `b`, or zeros.
    bias: Vec<f64>,
}

impl HostLinear {
    /// Reads the parameters.
    pub(crate) fn read<B: Backend>(projection: &Projection<B>) -> Self {
        assert!(!projection.is_adapted(), "the oracle knows no adapters");
        let weight = projection.weight.val();
        let output = weight.dims()[1];
        let bias = projection.bias.as_ref();
        Self {
            weight: Host::read(weight).values,
            output,
            bias: bias.map_or(vec![0.0; output], |bias| {
                wide(&Host::read(bias.val()).values)
            }),
        }
    }

    /// Maps one vector.
    pub(crate) fn apply(&self, input: &[f64]) -> Vec<f64> {
        assert_eq!(input.len() * self.output, self.weight.len());
        let mut output = self.bias.clone();
        for (x, row) in input.iter().zip(self.weight.chunks_exact(self.output)) {
            for (y, &w) in output.iter_mut().zip(row) {
                *y += x * f64::from(w);
            }
        }
        output
    }
}

/// Evaluates the scalar functions that experts of the supported families use.
fn activate(activation: Activation, x: f64) -> f64 {
    match activation {
        Activation::Silu => x / (1.0 + (-x).exp()),
        Activation::Relu => x.max(0.0),
        Activation::ReluSquared => x.max(0.0).powi(2),
        Activation::GeluTanh => {
            let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x.powi(3));
            0.5 * x * (1.0 + inner.tanh())
        }
        Activation::Gelu => panic!("the oracle does not evaluate the error function"),
    }
}

/// How an expert turns its projected input into neurons.
#[derive(Clone, Copy, Debug)]
enum Neuron {
    /// `act(u)`, or `act(g) u` with a gate `g`.
    Activated(
        /// The function `act`.
        Activation,
    ),
    /// `(clamp(u, -L, L) + c) h sigmoid(a h)` with `h = min(g, L)`.
    Clamped {
        /// The bound `L`.
        limit: f64,
        /// The sharpness `a`.
        alpha: f64,
        /// The offset `c`.
        offset: f64,
    },
}

/// The parameters of one expert.
#[derive(Clone, Debug)]
pub(crate) struct HostExpert {
    /// Projection to the gate `g`, which experts without a gate lack.
    gate: Option<HostLinear>,
    /// Projection to the content `u`.
    up: HostLinear,
    /// Projection of the neurons.
    down: HostLinear,
    /// The function between them.
    neuron: Neuron,
}

impl HostExpert {
    /// Reads a gated expert, with its own activation or with a clamped unit in its place.
    pub(crate) fn gated<B: Backend>(
        expert: &GatedFeedForward<B>,
        unit: Option<&ClampedSwiGlu>,
    ) -> Self {
        Self {
            gate: Some(HostLinear::read(&expert.gate_proj)),
            up: HostLinear::read(&expert.up_proj),
            down: HostLinear::read(&expert.down_proj),
            neuron: match unit {
                None => Neuron::Activated(expert.activation),
                Some(unit) => Neuron::Clamped {
                    limit: unit.limit,
                    alpha: unit.alpha,
                    offset: unit.up_offset,
                },
            },
        }
    }

    /// Reads an expert without a gate.
    pub(crate) fn dense<B: Backend>(expert: &DenseFeedForward<B>) -> Self {
        Self {
            gate: None,
            up: HostLinear::read(&expert.up_proj),
            down: HostLinear::read(&expert.down_proj),
            neuron: Neuron::Activated(expert.activation),
        }
    }

    /// Computes what the output projection reads.
    pub(crate) fn neurons(&self, input: &[f64]) -> Vec<f64> {
        let content = self.up.apply(input).into_iter();
        let Some(gate) = &self.gate else {
            let Neuron::Activated(activation) = self.neuron else {
                panic!("a clamped unit needs a gate");
            };
            return content.map(|u| activate(activation, u)).collect();
        };
        let combine = |(g, u): (f64, f64)| match self.neuron {
            Neuron::Activated(activation) => activate(activation, g) * u,
            Neuron::Clamped {
                limit,
                alpha,
                offset,
            } => {
                let h = g.min(limit);
                (u.max(-limit).min(limit) + offset) * h / (1.0 + (-alpha * h).exp())
            }
        };
        gate.apply(input)
            .into_iter()
            .zip(content)
            .map(combine)
            .collect()
    }

    /// Projects neurons to the expert's output.
    pub(crate) fn output(&self, neurons: &[f64]) -> Vec<f64> {
        self.down.apply(neurons)
    }
}

/// Scores that a router forms from its logits `z`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum HostScoring {
    /// `softmax(z)` over all experts.
    Softmax,
    /// `softmax(z)` over the chosen experts.
    SoftmaxOfChosen,
    /// `sigmoid(z)`.
    Sigmoid,
}

/// Groups of experts of which only the best stay eligible.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HostGroups {
    /// Number of groups of equal size.
    pub(crate) groups: usize,
    /// Number of groups that stay.
    pub(crate) kept: usize,
    /// How many of a group's best scores add up to the group's score.
    pub(crate) best: usize,
}

/// The routing rule of a family as its test states it.
#[derive(Clone, Debug)]
pub(crate) struct HostRouter {
    /// Experts per token.
    pub(crate) slots: usize,
    /// Scores of the experts.
    pub(crate) scoring: HostScoring,
    /// Numbers added to the scores for the choice, not for the weights.
    pub(crate) bias: Option<Vec<f64>>,
    /// Restriction of the choice to some groups.
    pub(crate) groups: Option<HostGroups>,
    /// Divides the weights by their sum plus this number.
    pub(crate) normalize: Option<f64>,
    /// Factor of all weights.
    pub(crate) scale: f64,
}

impl HostRouter {
    /// States the rule of Qwen3-MoE: `softmax(z)`, the best `slots`, normalized on request.
    pub(crate) fn softmax(slots: usize, normalize: bool) -> Self {
        Self {
            slots,
            scoring: HostScoring::Softmax,
            bias: None,
            groups: None,
            normalize: normalize.then_some(0.0),
            scale: 1.0,
        }
    }

    /// Adds a frozen bias to the scores, for the choice only.
    pub(crate) fn with_bias<B: Backend>(mut self, bias: Tensor<B, 1>) -> Self {
        self.bias = Some(wide(&Host::read(bias).values));
        self
    }

    /// Chooses experts for one token: number and mixture weight per slot, best first.
    ///
    /// Of two equal scores, the lower expert number wins.
    pub(crate) fn route(&self, logits: &[f64]) -> Vec<(usize, f64)> {
        let largest = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exponentials = logits.iter().map(|z| (z - largest).exp());
        let total = exponentials.clone().sum::<f64>();
        let scores = match self.scoring {
            HostScoring::Sigmoid => logits.iter().map(|z| 1.0 / (1.0 + (-z).exp())).collect(),
            _ => exponentials.map(|x| x / total).collect::<Vec<_>>(),
        };
        let ranks = match &self.bias {
            Some(bias) => scores.iter().zip(bias).map(|(s, b)| s + b).collect(),
            None => scores.clone(),
        };
        let mut experts = match self.groups {
            Some(groups) => groups.eligible(&ranks),
            None => (0..scores.len()).collect(),
        };
        experts.sort_by(|&a, &b| ranks[b].total_cmp(&ranks[a]).then(a.cmp(&b)));
        experts.truncate(self.slots);
        let sum = experts.iter().map(|&expert| scores[expert]).sum::<f64>();
        let divisor = match (self.scoring, self.normalize) {
            (HostScoring::SoftmaxOfChosen, _) => sum,
            (_, Some(epsilon)) => sum + epsilon,
            (_, None) => 1.0,
        };
        let weight = |expert: usize| scores[expert] / divisor * self.scale;
        experts.into_iter().map(|e| (e, weight(e))).collect()
    }
}

impl HostGroups {
    /// Lists the experts of the groups that stay.
    fn eligible(self, ranks: &[f64]) -> Vec<usize> {
        let size = ranks.len() / self.groups;
        let score = |group: usize| {
            let mut members = ranks[group * size..(group + 1) * size].to_vec();
            members.sort_by(|a, b| b.total_cmp(a));
            members.iter().take(self.best).sum::<f64>()
        };
        let mut groups = (0..self.groups).collect::<Vec<_>>();
        groups.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
        groups.truncate(self.kept);
        let members = |group: usize| group * size..(group + 1) * size;
        groups.into_iter().flat_map(members).collect()
    }
}

/// A sparse layer as the oracle knows it.
#[derive(Clone, Debug)]
pub(crate) struct SparseLayer {
    /// The layer whose points are checked.
    pub(crate) layer: Layer,
    /// Its routing rule.
    pub(crate) router: HostRouter,
    /// Its routed experts.
    pub(crate) experts: Vec<HostExpert>,
    /// Projections into and out of the space of the experts, if it is not the residual one.
    pub(crate) latent: Option<[HostLinear; 2]>,
    /// Whether other experts run for every token.
    pub(crate) shared: bool,
}

/// Registered captures of everything that [`SparseLayer::assert_matches`] compares.
pub(crate) struct LayerCapture {
    /// Input of the network.
    input: Capture<3>,
    /// Scores of the router.
    scores: Capture<3>,
    /// Chosen experts.
    ids: Capture<3>,
    /// Their mixture weights.
    weights: Capture<3>,
    /// Their neurons.
    neurons: Capture<4>,
    /// Their weighted outputs.
    outputs: Capture<4>,
    /// The sum of these.
    routed: Capture<3>,
}

/// What a pass showed at the points of a sparse layer.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LayerValues {
    /// Input of the network, `[batch, token, channel]`.
    pub(crate) input: Host,
    /// Scores of the router, `[batch, token, expert]`.
    pub(crate) scores: Host,
    /// Chosen experts, `[batch, token, slot]`.
    pub(crate) ids: Host,
    /// Their mixture weights, `[batch, token, slot]`.
    pub(crate) weights: Host,
    /// Their neurons, `[batch, token, slot, neuron]`.
    pub(crate) neurons: Host,
    /// Their weighted outputs, `[batch, token, slot, channel]`.
    pub(crate) outputs: Host,
    /// The sum of these, `[batch, token, channel]`.
    pub(crate) routed: Host,
}

impl LayerCapture {
    /// Reads the captures of a finished pass.
    pub(crate) fn read<B: Backend>(&self, hooks: &Hooks<'_, B>) -> LayerValues {
        LayerValues {
            input: Host::read(hooks.get(&self.input).unwrap()),
            scores: Host::read(hooks.get(&self.scores).unwrap()),
            ids: Host::read(hooks.get(&self.ids).unwrap()),
            weights: Host::read(hooks.get(&self.weights).unwrap()),
            neurons: Host::read(hooks.get(&self.neurons).unwrap()),
            outputs: Host::read(hooks.get(&self.outputs).unwrap()),
            routed: Host::read(hooks.get(&self.routed).unwrap()),
        }
    }
}

impl SparseLayer {
    /// Describes a [`SparseMoe`] whose experts all run `unit`, if given, instead of their
    /// own activation. The caller states the routing rule.
    pub(crate) fn of<B: Backend>(
        layer: Layer,
        moe: &SparseMoe<B>,
        unit: Option<&ClampedSwiGlu>,
        router: HostRouter,
    ) -> Self {
        let experts = moe.routed.iter();
        Self {
            layer,
            router,
            experts: experts.map(|e| HostExpert::gated(e, unit)).collect(),
            latent: None,
            shared: !moe.shared.is_empty(),
        }
    }

    /// Lists the expert points in the order in which the layer emits them.
    pub(crate) fn names(&self) -> Vec<String> {
        let own = [
            "router_logits",
            "expert_ids",
            "router_weights",
            "expert_neurons",
            "expert_outputs",
        ];
        let branches = ["routed_output", "shared_output"];
        let branches = branches.into_iter().filter(|_| self.shared);
        let prefix = self.layer.mlp_input().info().name.replace("input", "");
        own.into_iter()
            .chain(branches)
            .map(|name| format!("{prefix}{name}"))
            .collect()
    }

    /// Registers the captures for one pass.
    pub(crate) fn capture<B: Backend>(&self, hooks: &mut Hooks<'_, B>) -> LayerCapture {
        LayerCapture {
            input: hooks.capture(self.layer.mlp_input()),
            scores: hooks.capture(self.layer.router_logits()),
            ids: hooks.capture(self.layer.expert_ids()),
            weights: hooks.capture(self.layer.router_weights()),
            neurons: hooks.capture(self.layer.expert_neurons()),
            outputs: hooks.capture(self.layer.expert_outputs()),
            routed: hooks.capture(if self.shared {
                self.layer.routed_output()
            } else {
                self.layer.mlp_output()
            }),
        }
    }

    /// Compares every column of a pass with the equations.
    ///
    /// `valid` says for each row and column whether it holds a token. Padding must read
    /// zero at the points of the experts.
    pub(crate) fn assert_matches(&self, values: &LayerValues, valid: &[Vec<bool>], tolerance: f64) {
        for (row, columns) in valid.iter().enumerate() {
            for (column, &valid) in columns.iter().enumerate() {
                let at = [row, column];
                if valid {
                    self.assert_token_matches(values, at, tolerance);
                    continue;
                }
                let name = &self.layer;
                for point in [&values.ids, &values.neurons, &values.outputs] {
                    let zero = point.at(&at).iter().all(|&x| x == 0.0);
                    assert!(zero, "{name:?}: padding at {at:?} is visible");
                }
            }
        }
    }

    /// Compares one token with the equations.
    fn assert_token_matches(&self, values: &LayerValues, at: [usize; 2], tolerance: f64) {
        let context = |what: &str| format!("{:?}, token {at:?}: {what}", self.layer);
        let mut input = wide(values.input.at(&at));
        if let Some([narrow, _]) = &self.latent {
            input = narrow.apply(&input);
        }
        let route = self.router.route(&wide(values.scores.at(&at)));
        let (experts, weights): (Vec<_>, Vec<_>) = route.iter().copied().unzip();
        let ids = values.ids.at(&at).iter().map(|&id| id as usize);
        assert_eq!(ids.collect::<Vec<_>>(), experts, "{}", context("experts"));
        assert_close(
            &context("weights"),
            values.weights.at(&at),
            &weights,
            tolerance,
        );
        for (slot, &(expert, weight)) in route.iter().enumerate() {
            let at = [at[0], at[1], slot];
            let expert = &self.experts[expert];
            let neurons = expert.neurons(&input);
            let output = expert.output(&neurons);
            let output = output.iter().map(|y| weight * y).collect::<Vec<_>>();
            let context = |what: &str| context(&format!("{what} of slot {slot}"));
            assert_close(
                &context("neurons"),
                values.neurons.at(&at),
                &neurons,
                tolerance,
            );
            assert_close(
                &context("output"),
                values.outputs.at(&at),
                &output,
                tolerance,
            );
        }
        self.assert_sum(values, at, tolerance);
    }

    /// Asserts that the slots of a token add up to the routed output of the layer.
    ///
    /// Every bit has to agree. Only a projection of the sum needs the tolerance.
    pub(crate) fn assert_sum(&self, values: &LayerValues, at: [usize; 2], tolerance: f64) {
        let context = format!("{:?}, token {at:?}: sum of the slots", self.layer);
        let sum = values.sum_of_slots(at);
        let routed = values.routed.at(&at);
        match &self.latent {
            Some([_, widen]) => {
                assert_close(&context, routed, &widen.apply(&wide(&sum)), tolerance);
            }
            None => assert_eq!(routed, sum, "{context}"),
        }
    }
}

impl LayerValues {
    /// Adds the outputs of a token's slots in F32, as the layer does: by expert, upwards.
    pub(crate) fn sum_of_slots(&self, [row, column]: [usize; 2]) -> Vec<f32> {
        let ids = self.ids.at(&[row, column]);
        let mut slots = (0..ids.len()).collect::<Vec<_>>();
        slots.sort_by(|&a, &b| ids[a].total_cmp(&ids[b]));
        let mut sum = vec![0.0; self.outputs.extent(3)];
        for slot in slots {
            for (sum, x) in sum.iter_mut().zip(self.outputs.at(&[row, column, slot])) {
                *sum += x;
            }
        }
        sum
    }
}
