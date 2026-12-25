//! Training losses and measures of how faithful a dictionary is.
//!
//! # Losses
//!
//! All losses sum over channels or features and average over the `n` tokens in
//! scope, so they do not depend on padding or batch size:
//!
//! ```text
//! reconstruction   R = 1/n Σ_t ‖y_t − ŷ_t‖²
//! ReLU             R + λ · 1/n Σ_t Σ_j f_tj ‖d_j‖
//! JumpReLU         R + λ · 1/n Σ_t Σ_j [h_tj > θ_j]           straight-through in θ
//! gated            R + λ · 1/n Σ_t Σ_j max(π_tj, 0) ‖d_j‖ + 1/n Σ_t ‖y_t − ŷ°_t‖²
//! TopK, GroupMax, BatchTopK    R                              sparsity is fixed by k
//! ```
//!
//! Weighting activations by the decoder norm `‖d_j‖` makes the L1 term
//! invariant under the rescaling `f_j → c f_j, d_j → d_j / c`, so no norm
//! constraint is needed (Conerly et al., *Update on how we train SAEs*, 2024).
//! For a gated encoder `π` is the gate path and `ŷ°` decodes `max(π, 0)` with
//! the decoder held constant; without this term the gate, whose indicator has
//! no gradient, would never learn (Rajamanoharan et al., arXiv:2404.16014).
//! This follows the paper; SAELens computes the same value but lets the term
//! train the decoder too. The JumpReLU term is that of arXiv:2407.14435.
//!
//! Resampling of dead features, the auxiliary TopK loss of arXiv:2406.04093,
//! and coefficient schedules are not included; they compose with these terms
//! in the caller's training loop.
//!
//! # Fidelity
//!
//! [`ReconstructionStatistics`] measures the activation itself and
//! [`SplicedLoss`] what matters to the model: how much of the damage done by
//! deleting an activation is undone by its reconstruction.

use burn::tensor::{Tensor, backend::Backend};

use crate::{Error, Result, TokenMask};

use super::{
    activation::{jump_relu_count, rectify},
    autoencoder::SparseAutoencoder,
    config::FeatureActivation,
    core::DictionaryCore,
    features::host_values,
    input::{TokenGrid, read_included, wide_dtype, zero_excluded_rows},
    transcoder::Transcoder,
};

/// Loss terms of one training batch, each a one-element tensor connected to the graph.
#[derive(Clone, Debug)]
pub struct DictionaryLoss<B: Backend> {
    /// Sum to minimize: `reconstruction + sparsity_weight · sparsity + auxiliary`.
    pub total: Tensor<B, 1>,
    /// Mean squared error `R`, summed over channels.
    pub reconstruction: Tensor<B, 1>,
    /// Unweighted sparsity term, or `None` for rules with a fixed number of features.
    pub sparsity: Option<Tensor<B, 1>>,
    /// Auxiliary reconstruction of a gated encoder's gate path.
    pub auxiliary: Option<Tensor<B, 1>>,
    /// Smallest activation a BatchTopK batch kept, detached; see
    /// [`SparseAutoencoder::update_batch_threshold`].
    pub smallest_kept: Option<Tensor<B, 1>>,
}

impl<B: Backend> SparseAutoencoder<B> {
    /// Training loss for the encoder's own activation rule.
    ///
    /// `sparsity_weight` is `λ` of the module documentation. Tokens excluded
    /// by `mask` do not contribute.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a negative or non-finite weight, a
    /// nonzero weight with a rule that fixes the number of features, or a mask
    /// without tokens, and the errors of [`Self::forward_masked`].
    pub fn loss(
        &self,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
        sparsity_weight: f64,
    ) -> Result<DictionaryLoss<B>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        let rows = zero_excluded_rows(rows, mask, grid)?;
        dictionary_loss(&core, rows.clone(), rows, grid, mask, sparsity_weight)
    }
}

impl<B: Backend> Transcoder<B> {
    /// Training loss for predicting `target` from `input`.
    ///
    /// # Errors
    ///
    /// As [`SparseAutoencoder::loss`], and a shape error for a target of other
    /// extents.
    pub fn loss(
        &self,
        input: Tensor<B, 3>,
        target: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
        sparsity_weight: f64,
    ) -> Result<DictionaryLoss<B>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        let target = core.target_rows(target, grid)?;
        let rows = zero_excluded_rows(rows, mask, grid)?;
        let target = zero_excluded_rows(target, mask, grid)?;
        dictionary_loss(&core, rows, target, grid, mask, sparsity_weight)
    }
}

/// Evaluates the module's loss table for prepared rows and targets `[n, channel]`.
fn dictionary_loss<B: Backend>(
    core: &DictionaryCore<'_, B>,
    rows: Tensor<B, 2>,
    target: Tensor<B, 2>,
    grid: TokenGrid,
    mask: Option<&TokenMask<B>>,
    sparsity_weight: f64,
) -> Result<DictionaryLoss<B>> {
    let field = "dictionary.sparsity_weight";
    if !sparsity_weight.is_finite() || sparsity_weight < 0.0 {
        return Err(Error::configuration(
            field,
            format!("must be finite and non-negative, found {sparsity_weight}"),
        ));
    }
    let tokens = read_included(mask, grid)?
        .into_iter()
        .filter(|included| *included)
        .count();
    if tokens == 0 {
        return Err(Error::configuration(
            "dictionary.token_mask",
            "a loss needs at least one token in scope",
        ));
    }
    // A product with the reciprocal, because Burn 0.21 differentiates a
    // division by a scalar in F32 whatever the tensor's dtype.
    let per_token_weight = (tokens as f64).recip();
    let mean = |per_token: Tensor<B, 2>| -> Result<Tensor<B, 1>> {
        let sums = zero_excluded_rows(per_token.sum_dim(1), mask, grid)?;
        Ok((sums.sum() * per_token_weight).reshape([1]))
    };
    let activation = core.encoder.activation();
    let (features, smallest_kept) = match activation {
        FeatureActivation::BatchTopK { k } => core.encode_batch(rows.clone(), k, mask, grid)?,
        _ => (core.encode(rows.clone())?, None),
    };
    let scale = core.scale(rows.clone());
    let decoded = core.decode(features.clone(), Some(&scale), Some(rows.clone()));
    let reconstruction = mean((target.clone() - decoded).square())?;

    let weighted = |values: Tensor<B, 2>| mean(values * core.decoder.norms().unsqueeze::<2>());
    let mut auxiliary = None;
    let sparsity = match activation {
        FeatureActivation::Relu => Some(weighted(features)?),
        FeatureActivation::Gated => {
            let gate = rectify(core.pre_activations(rows.clone()));
            let decoded = core.decode_frozen(gate.clone(), &scale, rows);
            auxiliary = Some(mean((target - decoded).square())?);
            Some(weighted(gate)?)
        }
        FeatureActivation::JumpRelu { bandwidth } => {
            let count = jump_relu_count(
                core.pre_activations(rows),
                core.encoder.require_threshold()?,
                bandwidth,
            );
            Some(mean(count.reshape([grid.rows(), 1]))?)
        }
        _ if sparsity_weight != 0.0 => {
            return Err(Error::configuration(
                field,
                format!("{activation:?} fixes the number of features; use a weight of zero"),
            ));
        }
        _ => None,
    };
    let mut total = reconstruction.clone();
    if let Some(sparsity) = &sparsity {
        total = total + sparsity.clone() * sparsity_weight;
    }
    if let Some(auxiliary) = &auxiliary {
        total = total + auxiliary.clone();
    }
    Ok(DictionaryLoss {
        total,
        reconstruction,
        sparsity,
        auxiliary,
        smallest_kept,
    })
}

// Fidelity.

/// Running reconstruction error and variance over any number of batches.
///
/// With tokens `y_t`, errors `e_t = y_t − ŷ_t`, and the mean `ȳ` of all
/// recorded tokens,
///
/// ```text
/// mean squared error  = Σ_t ‖e_t‖² / n
/// explained variance  = 1 − Σ_t ‖e_t‖² / Σ_t ‖y_t − ȳ‖²
/// ```
///
/// # Precision
///
/// Only `n`, `ȳ`, and the two sums are kept, so memory does not grow with the
/// number of tokens. The textbook form `Σ ‖y_t‖² − ‖Σ y_t‖² / n` of the
/// variance would lose its digits in F32 when the mean is large compared with
/// the spread. Each batch is therefore centered on the device before it is
/// squared. Two sets of `n` and `m` tokens with means `a` and `b` and
/// deviations `D_a` and `D_b` then combine in F64 (Chan, Golub, and LeVeque,
/// *Algorithms for computing the sample variance*, 1983):
///
/// ```text
/// ȳ = a + (b − a) · m / (n + m)
/// D = D_a + D_b + ‖b − a‖² · n m / (n + m)
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReconstructionStatistics {
    /// Tokens recorded, `n`.
    tokens: usize,
    /// `Σ_t ‖e_t‖²`.
    squared_error: f64,
    /// `Σ_t ‖y_t − ȳ‖²`.
    deviation: f64,
    /// `ȳ`, one value per channel.
    mean: Vec<f64>,
}

impl ReconstructionStatistics {
    /// Starts without any tokens.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds the tokens in scope of one `[batch, token, channel]` activation and its error.
    ///
    /// # Errors
    ///
    /// Returns a shape error when the two tensors differ in extents or their
    /// channel count differs from earlier batches, an error for an unsuitable
    /// mask, and a capability error for a failed device read.
    pub fn record<B: Backend>(
        &mut self,
        target: Tensor<B, 3>,
        error: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<()> {
        let [_, _, channels] = target.dims();
        if target.dims() != error.dims() || (self.tokens > 0 && channels != self.mean.len()) {
            return Err(Error::shape(
                "dictionary.statistics",
                format!("{:?} for both tensors in every batch", target.dims()),
                format!("{:?}", error.dims()),
            ));
        }
        let wide = wide_dtype(target.dtype());
        let (grid, target) = TokenGrid::flatten("dictionary.target", target, channels, wide)?;
        let (_, error) = TokenGrid::flatten("dictionary.error", error, channels, wide)?;
        let included = read_included(mask, grid)?;
        let Some(first) = included.iter().position(|included| *included) else {
            return Ok(());
        };
        let count = included.iter().filter(|included| **included).count();

        // Any point near the mean serves as the center, because what it is
        // off by is known afterwards. This one is exact for equal tokens.
        let reference = target.clone().slice([first..first + 1, 0..channels]);
        let offsets = zero_excluded_rows(target.clone() - reference.clone(), mask, grid)?;
        let center = reference + offsets.sum_dim(0) / count as f64;
        let centered = zero_excluded_rows(target - center.clone(), mask, grid)?;
        let error = zero_excluded_rows(error, mask, grid)?;
        let sums = host_values(Tensor::cat(
            vec![
                center,
                centered.clone().sum_dim(0),
                centered.square().sum_dim(0),
                error.square().sum_dim(0),
            ],
            0,
        ))?;

        // Nothing can fail from here on, so an error above changes no field.
        let (recorded, added) = (self.tokens as f64, count as f64);
        let total = recorded + added;
        self.mean.resize(channels, 0.0);
        for (channel, mean) in self.mean.iter_mut().enumerate() {
            let [center, rest, squares, error] =
                [0, 1, 2, 3].map(|row| sums[row * channels + channel]);
            let distance = center + rest / added - *mean;
            // Rounding can make the difference of two equal numbers negative.
            let within = squares - rest * rest / added;
            self.deviation += if within < 0.0 { 0.0 } else { within };
            self.deviation += distance * distance * (recorded * added / total);
            self.squared_error += error;
            *mean += distance * (added / total);
        }
        self.tokens += count;
        Ok(())
    }

    /// Number of recorded tokens in scope.
    #[must_use]
    pub const fn tokens(&self) -> usize {
        self.tokens
    }

    /// Mean over tokens of the squared error summed over channels, or `None` without tokens.
    #[must_use]
    pub fn mean_squared_error(&self) -> Option<f64> {
        (self.tokens > 0).then_some(self.squared_error / self.tokens as f64)
    }

    /// Fraction of the variance across tokens that the reconstruction explains.
    ///
    /// One for a perfect reconstruction, zero for one no better than the mean
    /// token, negative for a worse one. `None` when the tokens do not vary, and
    /// NaN if a recorded activation was not finite.
    #[must_use]
    pub fn explained_variance(&self) -> Option<f64> {
        (self.deviation != 0.0).then_some(1.0 - self.squared_error / self.deviation)
    }
}

/// Model losses with an activation intact, replaced by its reconstruction, and deleted.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SplicedLoss {
    /// Loss of the unmodified model.
    pub clean: f64,
    /// Loss with the reconstruction in place of the activation.
    pub spliced: f64,
    /// Loss with the activation set to zero.
    pub ablated: f64,
}

impl SplicedLoss {
    /// `(ablated − spliced) / (ablated − clean)`: one if the reconstruction is
    /// as good as the activation, zero if it is as bad as deleting it.
    ///
    /// The value can leave `0..=1`: above one when the reconstruction happens
    /// to help, below zero when it hurts more than deletion. `None` when a
    /// loss is not finite or deleting the activation changes nothing, because
    /// the fraction then has no meaning.
    #[must_use]
    pub fn recovered(&self) -> Option<f64> {
        let damage = self.ablated - self.clean;
        let recovered = (self.ablated - self.spliced) / damage;
        (damage != 0.0 && recovered.is_finite()).then_some(recovered)
    }
}

#[cfg(test)]
#[path = "objective_tests.rs"]
mod tests;
