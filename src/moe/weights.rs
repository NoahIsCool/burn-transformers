//! The experts of a sparse layer as separate MLPs, and the directions that select them.
//!
//! For a token with the hidden state `x`, a sparse layer adds
//!
//! ```text
//! y = Σ_{e ∈ top-K(x)} w_e(x) · expert_e(x) + shared(x) + b
//! ```
//!
//! The router scores expert `e` with `x · router[:, e]`, and every expert is an MLP whose
//! neurons read and write hidden states ([`MlpWeights`]). The mixture weight `w_e`, which
//! includes a family's constant factor for routed experts, multiplies an expert's output
//! and is no part of its matrices. Neither is the sigmoid gate that some models put in
//! front of their shared experts. The constant `b` ([`ExpertsRef::output_bias`]) is zero
//! except in the case below.
//!
//! # Experts in a latent space
//!
//! Some models project hidden states down before the routed experts and up again after
//! their sum. Both projections are linear, so an expert still reads and writes hidden
//! states:
//!
//! ```text
//! (x D + d) W + b = x (D W) + (d W + b)          a · O · U = a · (O U)
//! ```
//!
//! [`ExpertsRef::expert`] returns these products. The bias of the projection back up is
//! added once for the whole layer, whatever the mixture weights are. It therefore belongs
//! to no expert and is the constant `b` of the first formula.

use burn::tensor::{Tensor, backend::Backend};

use super::SparseMoe;
use crate::{
    Error, Result,
    feed_forward::{GatedFeedForward, MlpRef, MlpWeights},
    projection::ProjectionRef,
};

/// The router and the experts of one sparse layer, borrowed from the model that owns them.
#[derive(Clone, Debug)]
pub struct ExpertsRef<'a, B: Backend> {
    /// Hidden states to one score per routed expert.
    router: ProjectionRef<'a, B>,
    /// Experts of which every token uses a few.
    routed: Vec<MlpRef<'a, B>>,
    /// Experts that every token uses.
    shared: Vec<MlpRef<'a, B>>,
    /// Projections into the routed experts' latent space and back.
    latent: Option<[ProjectionRef<'a, B>; 2]>,
}

impl<'a, B: Backend> From<&'a SparseMoe<B>> for ExpertsRef<'a, B> {
    /// Borrows the router and every expert.
    fn from(layer: &'a SparseMoe<B>) -> Self {
        Self::new(&layer.router, mlps(&layer.routed)).with_shared(mlps(&layer.shared))
    }
}

/// Borrows the projections of every expert.
fn mlps<B: Backend>(experts: &[GatedFeedForward<B>]) -> impl Iterator<Item = MlpRef<'_, B>> {
    experts.iter().map(MlpRef::from)
}

impl<'a, B: Backend> ExpertsRef<'a, B> {
    /// Describes a layer by its router and its routed experts, in the order of the router's scores.
    pub fn new(
        router: impl Into<ProjectionRef<'a, B>>,
        routed: impl IntoIterator<Item = MlpRef<'a, B>>,
    ) -> Self {
        Self {
            router: router.into(),
            routed: routed.into_iter().collect(),
            shared: Vec::new(),
            latent: None,
        }
    }

    /// Adds the experts that every token uses.
    #[must_use]
    pub fn with_shared(mut self, shared: impl IntoIterator<Item = MlpRef<'a, B>>) -> Self {
        self.shared = shared.into_iter().collect();
        self
    }

    /// Puts the routed experts between a projection of the hidden states down and one back up.
    #[must_use]
    pub fn with_latent(
        mut self,
        down: impl Into<ProjectionRef<'a, B>>,
        up: impl Into<ProjectionRef<'a, B>>,
    ) -> Self {
        self.latent = Some([down.into(), up.into()]);
        self
    }

    /// Returns the number of routed experts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.routed.len()
    }

    /// Returns whether the layer has no routed experts.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.routed.is_empty()
    }

    /// Returns the number of experts that every token uses.
    #[must_use]
    pub fn shared_len(&self) -> usize {
        self.shared.len()
    }

    /// Returns the direction of hidden states that each expert is selected by, `[channel, expert]`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ProjectionRef::dense_weight`].
    pub fn router_matrix(&self) -> Result<Tensor<B, 2>> {
        let dtype = self.router.activation_dtype();
        self.router
            .dense_weight(dtype.unwrap_or(burn::tensor::DType::F32))
    }

    /// Returns the bias of the router's scores, `[expert]`.
    #[must_use]
    pub fn router_bias(&self) -> Option<Tensor<B, 1>> {
        self.router.bias()
    }

    /// Returns what the layer adds to every token beside the outputs of its experts, `[channel]`.
    ///
    /// It is the bias of the projection from the experts' latent space back to hidden
    /// states, so `None` for a layer without that space or without that bias.
    #[must_use]
    pub fn output_bias(&self) -> Option<Tensor<B, 1>> {
        self.latent.and_then(|[_, up]| up.bias())
    }

    /// Returns what every neuron of one routed expert reads and writes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for an expert that does not exist, and the
    /// errors of [`MlpRef::weights`].
    pub fn expert(&self, index: usize) -> Result<MlpWeights<B>> {
        let expert = one_of(&self.routed, index, "routed")?;
        match self.latent {
            Some(projections) => in_hidden_states(expert.weights()?, projections),
            None => expert.weights(),
        }
    }

    /// Returns what every neuron of one shared expert reads and writes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for an expert that does not exist, and the
    /// errors of [`MlpRef::weights`].
    pub fn shared(&self, index: usize) -> Result<MlpWeights<B>> {
        one_of(&self.shared, index, "shared")?.weights()
    }
}

/// Returns one expert of a bank.
fn one_of<'e, 'a, B: Backend>(
    experts: &'e [MlpRef<'a, B>],
    index: usize,
    bank: &str,
) -> Result<&'e MlpRef<'a, B>> {
    experts.get(index).ok_or_else(|| {
        Error::configuration(
            "moe.weights.expert",
            format!(
                "{bank} expert {index} does not exist; the layer has {}",
                experts.len()
            ),
        )
    })
}

/// Expresses an expert that works in a latent space as one that reads and writes hidden states.
///
/// See the [module documentation](self) for the products.
fn in_hidden_states<B: Backend>(
    expert: MlpWeights<B>,
    [down, up]: [ProjectionRef<'_, B>; 2],
) -> Result<MlpWeights<B>> {
    let dtype = expert.output.dtype();
    let matrix = down.dense_weight(dtype)?;
    let up = up.dense_weight(dtype)?;
    let shift = down.bias();
    let read = |weight: Tensor<B, 2>, bias: Option<Tensor<B, 1>>| {
        let shift = shift.clone().map(|shift| product(shift, weight.clone()));
        let bias = match (bias, shift) {
            (Some(bias), Some(shift)) => Some(bias + shift),
            (bias, shift) => bias.or(shift),
        };
        (matrix.clone().matmul(weight), bias)
    };
    let (input, input_bias) = read(expert.input, expert.input_bias);
    let (gate, gate_bias) = match expert.gate {
        Some(gate) => {
            let (gate, bias) = read(gate, expert.gate_bias);
            (Some(gate), bias)
        }
        None => (None, None),
    };
    Ok(MlpWeights {
        input,
        gate,
        output: expert.output.matmul(up.clone()),
        input_bias,
        gate_bias,
        output_bias: expert.output_bias.map(|bias| product(bias, up)),
    })
}

/// Multiplies a row vector by a matrix.
fn product<B: Backend>(row: Tensor<B, 1>, matrix: Tensor<B, 2>) -> Tensor<B, 1> {
    row.unsqueeze::<2>().matmul(matrix).squeeze_dim(0)
}

#[cfg(test)]
#[path = "weights_tests.rs"]
mod tests;
