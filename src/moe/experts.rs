//! The experts of a sparse layer, as dispatch runs them.
//!
//! Dispatch hands expert `e` the states of all tokens routed to it, `[rows, width]`.
//! Whatever network the expert is, it ends in a linear projection, which splits it
//! into two halves:
//!
//! ```text
//! n = neurons(x)           [rows, neurons]   what the projection reads
//! y = n W_out + b          [rows, output]
//! ```
//!
//! A pass that nobody looks into runs whole experts. When something reads or changes
//! the neurons, dispatch runs the halves instead, with the same operations in between.
//!
//! The states of one expert come from any row of the batch. An adapter that weighs the
//! rows differently therefore needs to know them, and only then does dispatch list them.
//!
//! | bank | `neurons(x)` | experts of |
//! | --- | --- | --- |
//! | [`GatedExperts`] | `act(x W_gate) * x W_up` | Qwen3-MoE, DeepSeek, composed models |
//! | [`GatedExperts`] with a unit | the clamped unit of `x W_gate` and `x W_up` | gpt-oss, composed models |
//! | [`DenseExperts`] | `act(x W_up)` | Nemotron-H |

use burn::tensor::{Tensor, backend::Backend};

use crate::{
    Result,
    feed_forward::{ClampedSwiGlu, DenseFeedForward, GatedFeedForward, apply_activation},
    operations,
    projection::{
        Projection,
        rows::{RowMap, RowScaled, row_view},
    },
};

/// Numbered experts that dispatch evaluates on gathered rows.
///
/// The number of an expert is its router column, and dispatch asks only for numbers
/// below [`Self::count`].
pub(crate) trait ExpertBank<B: Backend> {
    /// Number of experts `E`.
    fn count(&self) -> usize;

    /// Returns whether some adapter of the expert weighs batch rows differently.
    fn has_row_weights(&self, expert: usize) -> bool;

    /// Evaluates one expert on `[rows, width]` states, returning `[rows, output]`.
    ///
    /// `rows` names the batch row of every state; it is needed only if
    /// [`Self::has_row_weights`].
    ///
    /// # Errors
    ///
    /// Returns the shape and numeric errors of the expert's projections.
    fn run(
        &self,
        expert: usize,
        input: Tensor<B, 2>,
        rows: Option<&RowMap<B>>,
    ) -> Result<Tensor<B, 2>>;

    /// Computes the first half: what the expert's output projection reads, `[rows, neurons]`.
    ///
    /// # Errors
    ///
    /// As [`Self::run`].
    fn neurons(
        &self,
        expert: usize,
        input: Tensor<B, 2>,
        rows: Option<&RowMap<B>>,
    ) -> Result<Tensor<B, 2>>;

    /// The second half, a `[neurons, output]` projection with an optional bias.
    ///
    /// Evaluate a [`row_view`] of it if [`Self::has_row_weights`].
    fn output_projection(&self, expert: usize) -> &Projection<B>;
}

/// Gated experts, all with their ordinary activation or all with one clamped unit.
pub(crate) struct GatedExperts<'m, B: Backend> {
    /// The experts in router order.
    pub(crate) experts: &'m [GatedFeedForward<B>],
    /// Clamped unit that replaces the experts' own activation.
    pub(crate) unit: Option<&'m ClampedSwiGlu>,
}

impl<B: Backend> ExpertBank<B> for GatedExperts<'_, B> {
    /// Counts the experts of the slice.
    fn count(&self) -> usize {
        self.experts.len()
    }

    /// Looks at the adapters of all three projections.
    fn has_row_weights(&self, expert: usize) -> bool {
        self.experts[expert].has_row_weights()
    }

    /// Evaluates `down(act(gate x) * up x)`, or the clamped unit in its place.
    fn run(
        &self,
        expert: usize,
        input: Tensor<B, 2>,
        rows: Option<&RowMap<B>>,
    ) -> Result<Tensor<B, 2>> {
        let expert = row_view(&self.experts[expert], rows)?;
        match self.unit {
            Some(unit) => expert.forward_clamped(input, unit),
            None => expert.forward(input),
        }
    }

    /// Multiplies the activated gate by the content branch, as [`Self::run`] does.
    fn neurons(
        &self,
        expert: usize,
        input: Tensor<B, 2>,
        rows: Option<&RowMap<B>>,
    ) -> Result<Tensor<B, 2>> {
        let expert = row_view(&self.experts[expert], rows)?;
        let gate = operations::linear(input.clone(), &expert.gate_proj)?;
        let content = operations::linear(input, &expert.up_proj)?;
        Ok(match self.unit {
            Some(unit) => {
                unit.validate()?;
                unit.combine(gate, content)
            }
            None => apply_activation(gate, expert.activation) * content,
        })
    }

    /// Returns the expert's `down_proj`.
    fn output_projection(&self, expert: usize) -> &Projection<B> {
        &self.experts[expert].down_proj
    }
}

/// Experts without a gate, `down(act(up x))`.
pub(crate) struct DenseExperts<'m, B: Backend>(
    /// The experts in router order.
    pub(crate) &'m [DenseFeedForward<B>],
);

impl<B: Backend> ExpertBank<B> for DenseExperts<'_, B> {
    /// Counts the experts of the slice.
    fn count(&self) -> usize {
        self.0.len()
    }

    /// Looks at the adapters of both projections.
    fn has_row_weights(&self, expert: usize) -> bool {
        self.0[expert].has_row_weights()
    }

    /// Evaluates `down(act(up x))`.
    fn run(
        &self,
        expert: usize,
        input: Tensor<B, 2>,
        rows: Option<&RowMap<B>>,
    ) -> Result<Tensor<B, 2>> {
        row_view(&self.0[expert], rows)?.forward(input)
    }

    /// Activates the only input branch, `act(up x)`.
    fn neurons(
        &self,
        expert: usize,
        input: Tensor<B, 2>,
        rows: Option<&RowMap<B>>,
    ) -> Result<Tensor<B, 2>> {
        let expert = row_view(&self.0[expert], rows)?;
        let hidden = operations::linear(input, &expert.up_proj)?;
        Ok(apply_activation(hidden, expert.activation))
    }

    /// Returns the expert's `down_proj`.
    fn output_projection(&self, expert: usize) -> &Projection<B> {
        &self.0[expert].down_proj
    }
}

#[cfg(test)]
#[path = "experts_tests.rs"]
mod tests;
