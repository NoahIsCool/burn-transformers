//! Single neurons of an MLP: the vector each one reads and the vector it writes.
//!
//! An MLP is a sum over its neurons that never appears in the computation:
//!
//! ```text
//! y = Σ_n a_n · output[n] + b
//!
//! a_n = φ(x · input[:, n] + b_in[n])                                    without a gate
//! a_n = φ(x · gate[:, n] + b_gate[n]) · (x · input[:, n] + b_in[n])     with a gate
//! ```
//!
//! (The units of gpt-oss also clamp both factors and add one to the second; see
//! [`ClampedSwiGlu`](super::ClampedSwiGlu).)
//!
//! The coefficients `a_n` are the activation
//! [`Layer::mlp_neurons`](crate::intervention::Layer::mlp_neurons), so a captured
//! neuron times its row of `output` is what that neuron added to the residual stream.

use burn::tensor::{DType, Tensor, backend::Backend};

use super::{DenseFeedForward, GatedFeedForward};
use crate::{Result, projection::ProjectionRef};

/// The projections of one MLP, borrowed from the model that owns them.
#[derive(Debug)]
pub struct MlpRef<'a, B: Backend> {
    /// Maps hidden states to what the neurons carry: the content of a gated MLP, and
    /// what the activation function reads in an MLP without a gate.
    pub input: ProjectionRef<'a, B>,
    /// Maps hidden states to what the activation function reads in a gated MLP.
    pub gate: Option<ProjectionRef<'a, B>>,
    /// Maps the neurons back to hidden states.
    pub output: ProjectionRef<'a, B>,
}

impl<B: Backend> Clone for MlpRef<'_, B> {
    /// Borrows the same projections again.
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for MlpRef<'_, B> {}

impl<'a, B: Backend> From<&'a DenseFeedForward<B>> for MlpRef<'a, B> {
    /// Borrows both projections.
    fn from(mlp: &'a DenseFeedForward<B>) -> Self {
        Self {
            input: (&mlp.up_proj).into(),
            gate: None,
            output: (&mlp.down_proj).into(),
        }
    }
}

impl<'a, B: Backend> From<&'a GatedFeedForward<B>> for MlpRef<'a, B> {
    /// Borrows all three projections.
    fn from(mlp: &'a GatedFeedForward<B>) -> Self {
        Self {
            input: (&mlp.up_proj).into(),
            gate: Some((&mlp.gate_proj).into()),
            output: (&mlp.down_proj).into(),
        }
    }
}

impl<B: Backend> MlpRef<'_, B> {
    /// Returns the MLP's matrices and biases.
    ///
    /// Matrices of a packed checkpoint are unpacked to the dtype of the MLP's dense
    /// parameters, or to F32 if it has none, so the result takes as much memory as the
    /// MLP in that dtype. Dense matrices keep their dtype, and without adapters they
    /// share the model's memory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendCapability`](crate::Error::BackendCapability) for packed
    /// weights on an autodiff backend, which cannot unpack them, and the errors of
    /// attached adapters that do not fit.
    pub fn weights(&self) -> Result<MlpWeights<B>> {
        let dtype = [Some(self.input), self.gate, Some(self.output)]
            .into_iter()
            .flatten()
            .find_map(|projection| projection.activation_dtype())
            .unwrap_or(DType::F32);
        let gate = self.gate.map(|gate| gate.dense_weight(dtype));
        Ok(MlpWeights {
            input: self.input.dense_weight(dtype)?,
            gate: gate.transpose()?,
            output: self.output.dense_weight(dtype)?,
            input_bias: self.input.bias(),
            gate_bias: self.gate.and_then(|gate| gate.bias()),
            output_bias: self.output.bias(),
        })
    }
}

/// The matrices of one MLP, neuron by neuron.
///
/// Hidden states are rows, `[.., channel]`, as in the rest of the crate: neuron `n`
/// reads `x · input[:, n]` and adds its value times `output[n]` to the residual stream.
/// All matrices are dense and include the attached adapters; those of a packed
/// checkpoint are unpacked.
///
/// ```
/// use burn::backend::Flex;
/// use transformers::feed_forward::GatedFeedForwardConfig;
///
/// # fn main() -> transformers::Result<()> {
/// let mlp = GatedFeedForwardConfig::new(16, 40).init::<Flex>(&Default::default())?;
/// let weights = mlp.weights()?;
/// assert_eq!(weights.neurons(), 40);
/// assert_eq!(weights.input.dims(), [16, 40]);
/// // What neuron 7 writes into the residual stream when its value is one.
/// assert_eq!(weights.output.slice([7..8]).dims(), [1, 16]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct MlpWeights<B: Backend> {
    /// Input matrix, `[channel, neuron]`.
    pub input: Tensor<B, 2>,
    /// Matrix of the gate, `[channel, neuron]`, if the MLP has one.
    pub gate: Option<Tensor<B, 2>>,
    /// Output matrix, `[neuron, channel]`.
    pub output: Tensor<B, 2>,
    /// Bias of every neuron's input, `[neuron]`.
    pub input_bias: Option<Tensor<B, 1>>,
    /// Bias of every neuron's gate, `[neuron]`.
    pub gate_bias: Option<Tensor<B, 1>>,
    /// Bias that is added once for all neurons, `[channel]`.
    pub output_bias: Option<Tensor<B, 1>>,
}

impl<B: Backend> MlpWeights<B> {
    /// Returns the number of neurons.
    #[must_use]
    pub fn neurons(&self) -> usize {
        self.output.dims()[0]
    }
}

impl<B: Backend> DenseFeedForward<B> {
    /// Returns what every neuron reads and writes.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`MlpRef::weights`].
    pub fn weights(&self) -> Result<MlpWeights<B>> {
        MlpRef::from(self).weights()
    }
}

impl<B: Backend> GatedFeedForward<B> {
    /// Returns what every neuron reads and writes.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`MlpRef::weights`].
    pub fn weights(&self) -> Result<MlpWeights<B>> {
        MlpRef::from(self).weights()
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
mod tests;
