//! What a recurrent state keeps from one token to a later one.
//!
//! Gated DeltaNet and Mamba-2 multiply their state by a factor `d_u` at every token `u`. What
//! is in the state after token `s` therefore reaches token `t` multiplied by
//!
//! ```text
//! P[t, s] = d_{s+1} d_{s+2} ... d_t        for t >= s, so P[t, t] = 1
//! ```
//!
//! The mixers compute the logarithm `g_u = ln d_u`, and their chunked algorithms get all these
//! products from sums, `P[t, s] = exp(g_{s+1} + ... + g_t)`.
//!
//! An experiment edits the factor itself, [`RecurrencePoints::decay`], and may set it to zero
//! to cut the state. Zero has no logarithm: the difference of two sums that both contain `-inf`
//! is not a number. The factors that come back from an edit therefore stay factors
//! ([`Decay::Factor`]), and [`ChunkProducts`] multiplies them.
//!
//! [`RecurrencePoints::decay`]: crate::intervention::RecurrencePoints::decay

use burn::tensor::{Bool, Tensor, backend::Backend};

use crate::{Result, intervention::RecurrenceHooks};

/// The factor by which the state is multiplied, one entry per token and head.
#[derive(Clone, Debug)]
pub(crate) enum Decay<B: Backend, const D: usize> {
    /// The logarithm `g`, as the mixer computed it.
    Logarithm(
        /// Finite and at most zero.
        Tensor<B, D>,
    ),
    /// The factor `d` itself, as an experiment left it.
    Factor(
        /// Any numbers, zero included.
        Tensor<B, D>,
    ),
}

impl<B: Backend, const D: usize> Decay<B, D> {
    /// Rearranges the entries.
    ///
    /// `arrange` also gets the entry that leaves a state as it is, for the padding it adds.
    pub(crate) fn map<const E: usize>(
        self,
        arrange: impl FnOnce(Tensor<B, D>, f64) -> Tensor<B, E>,
    ) -> Decay<B, E> {
        match self {
            Self::Logarithm(logarithm) => Decay::Logarithm(arrange(logarithm, 0.0)),
            Self::Factor(factor) => Decay::Factor(arrange(factor, 1.0)),
        }
    }

    /// Returns the factors `d`.
    pub(crate) fn factor(self) -> Tensor<B, D> {
        match self {
            Self::Logarithm(logarithm) => logarithm.exp(),
            Self::Factor(factor) => factor,
        }
    }
}

impl<B: Backend> Decay<B, 3> {
    /// Shows the factors `[batch, token, head]` to the hooks, if there are any.
    ///
    /// The mixer carries on with its logarithms unless something may have changed the factors.
    /// Padding shows zero like every point, and still leaves the state as it is.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Hooks::apply`](crate::intervention::Hooks::apply).
    pub(super) fn show(self, hooks: &mut Option<RecurrenceHooks<'_, '_, B>>) -> Result<Self> {
        let (Some(hooks), Self::Logarithm(logarithm)) = (hooks, &self) else {
            return Ok(self);
        };
        let point = hooks.points().decay();
        let (shape, dtype) = (logarithm.dims(), logarithm.dtype());
        let edited = hooks.show_derived(point, shape, dtype, || logarithm.clone().exp())?;
        Ok(match edited {
            Some(factor) => Self::Factor(hooks.fill_padding(factor, 1.0)),
            None => self,
        })
    }
}

/// The products `P` of the factors in a chunk of `w` tokens, in the forms that the chunked
/// algorithms read.
#[derive(Clone, Debug)]
pub(crate) struct ChunkProducts<B: Backend> {
    /// From token `s` to token `t`: `P[t, s]` at `[.., t, s]`, zero for `t < s`, `[.., w, w]`.
    pub(crate) between: Tensor<B, 5>,
    /// From before the chunk to token `t`: `d_0 ... d_t`, `[.., w]`.
    pub(crate) from_start: Tensor<B, 4>,
    /// From token `s` to the end of the chunk: `d_{s+1} ... d_{w-1}`, `[.., w]`.
    pub(crate) to_end: Tensor<B, 4>,
}

impl<B: Backend> ChunkProducts<B> {
    /// Multiplies `[.., w]` factors.
    pub(crate) fn new(factors: Tensor<B, 4>) -> Self {
        let shape = factors.dims();
        let width = shape[3];
        let between = segment_products(factors.clone());
        // Column 0 starts after token 0, whose own factor is missing from it.
        let after_first = between.clone().narrow(4, 0, 1).reshape(shape);
        Self {
            from_start: after_first * factors.narrow(3, 0, 1),
            to_end: between.clone().narrow(3, width - 1, 1).reshape(shape),
            between,
        }
    }
}

/// Returns `P[t, s] = d_{s+1} ... d_t` at `[.., t, s]` for `[.., w]` factors, zero for `t < s`.
///
/// Column `s` is a running product over the rows `t` in which the tokens up to `s` count as
/// one. It doubles its reach instead of walking down the rows: when every entry holds the
/// product of the `r` rows that end at it, multiplying it by the entry `r` rows above makes that
/// `2r`, so `ceil(log2 w)` products of `[.., w, w]` planes are enough (Hillis and Steele, 1986).
///
/// Burn 0.21's `cumprod` returns the same numbers, but its gradient divides by the factors
/// and is not a number where one of them is zero, the most useful edit of all. Here every
/// step is a product, and so is its gradient.
pub(crate) fn segment_products<B: Backend>(factors: Tensor<B, 4>) -> Tensor<B, 5> {
    let [outer, middle, inner, width] = factors.dims();
    let shape = [outer, middle, inner, width, width];
    let place = (factors.device(), factors.dtype());
    // Rows `t <= s` of column `s`, which lie before its first factor.
    let before = Tensor::<B, 2, Bool>::tril_mask([width, width], -1, &place.0)
        .reshape([1, 1, 1, width, width])
        .expand(shape);
    // The unit axis is prepended and moved to the end; see `super::trailing_unit_axis`.
    let rows = factors
        .unsqueeze_dim::<5>(0)
        .permute([1, 2, 3, 4, 0])
        .expand(shape);
    let mut products = rows.mask_fill(before, 1.0);
    let mut reach = 1;
    while reach < width {
        let ones = Tensor::ones([outer, middle, inner, reach, width], (&place.0, place.1));
        let above = products.clone().narrow(3, 0, width - reach);
        products = products * Tensor::cat(vec![ones, above], 3);
        reach *= 2;
    }
    products.tril(0)
}

#[cfg(test)]
#[path = "decay_tests.rs"]
mod tests;
