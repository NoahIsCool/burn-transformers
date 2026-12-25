//! Sparse autoencoders: dictionaries that reconstruct the activation they read.
//!
//! For one token `x ∈ R^d`, with the default input policy,
//!
//! ```text
//! h = (x − b_dec) W_enc + b_enc          W_enc: [d, F],  b_enc: [F]
//! f = rule(h) ≥ 0                         sparse features
//! x̂ = f W_dec + b_dec = b_dec + Σ_j f_j d_j       W_dec: [F, d], rows d_j
//! e = x − x̂                               error term
//! ```
//!
//! With an input normalization, `x` is replaced by its normalized form before
//! the first line and `x̂` is mapped back after the third
//! (see [`super::InputNormalization`]).
//!
//! # Dtype rule
//!
//! Activations are cast to the dtype of the parameters, everything is
//! computed there, and results are returned in it. The exceptions are
//! [`SparseAutoencoder::edit`], [`SparseAutoencoder::steer`], and
//! [`SparseAutoencoder::ablate`]: they replace an activation, so they add the
//! change to the original in the activation's own dtype. An F16 activation
//! with an F32 dictionary is therefore only rounded once, and an activation
//! that no edit changes stays exactly equal.

use burn::{
    module::{Module, Param},
    tensor::{Tensor, backend::Backend},
};

use crate::{Error, Result, TokenMask};

use super::{
    config::{FeatureActivation, InputPolicy, SparseAutoencoderConfig},
    core::DictionaryCore,
    decoder::FeatureDecoder,
    encoder::FeatureEncoder,
    features::{FeatureEdit, ResolvedEdits, SparseFeatures, check_features},
    input::{RowScale, TokenGrid, TokenScale, zero_excluded_rows},
};

/// Everything a dictionary computes for one activation, in the parameter dtype.
#[derive(Clone, Debug)]
pub struct DictionaryOutput<B: Backend> {
    /// Approximation of the target activation, `[batch, token, channel]`.
    pub reconstruction: Tensor<B, 3>,
    /// Sparse nonnegative features in dense storage, `[batch, token, feature]`.
    pub features: Tensor<B, 3>,
    /// Target minus reconstruction, `[batch, token, channel]`.
    ///
    /// Adding it to an edited reconstruction keeps everything the dictionary
    /// does not explain, so only the edit changes the model.
    pub error: Tensor<B, 3>,
}

/// Features and threshold statistic of one BatchTopK training batch.
#[derive(Clone, Debug)]
pub struct BatchFeatures<B: Backend> {
    /// Dense features, `[batch, token, feature]`.
    pub features: Tensor<B, 3>,
    /// Smallest activation that was kept, `[1]`, detached; `None` when
    /// nothing was active. Pass it to
    /// [`SparseAutoencoder::update_batch_threshold`].
    pub smallest_kept: Option<Tensor<B, 1>>,
}

/// A sparse autoencoder over `[batch, token, channel]` activations.
///
/// Create one with [`SparseAutoencoderConfig::init`] or a [loader](super::load).
/// It is an ordinary Burn module: optimizers, records, and device moves work as
/// for any other.
#[derive(Module, Debug)]
pub struct SparseAutoencoder<B: Backend> {
    /// Encoder directions, biases, and activation-rule parameters.
    pub encoder: FeatureEncoder<B>,
    /// Decoder directions and bias.
    pub decoder: FeatureDecoder<B>,
    /// Input processing, excluded from records.
    #[module(skip)]
    pub(super) input: InputPolicy,
}

impl<B: Backend> SparseAutoencoder<B> {
    /// Borrowed computation core.
    pub(super) const fn core(&self) -> DictionaryCore<'_, B> {
        DictionaryCore {
            encoder: &self.encoder,
            decoder: &self.decoder,
            skip: None,
            policy: self.input,
            reconstructs_input: true,
        }
    }

    // Description.

    /// Widths and rules from which this module can be rebuilt.
    #[must_use]
    pub fn config(&self) -> SparseAutoencoderConfig {
        let [width, features] = self.encoder.widths();
        SparseAutoencoderConfig {
            width,
            features,
            activation: self.encoder.activation(),
            input: self.input,
        }
    }

    /// Activation channels `d`.
    #[must_use]
    pub fn width(&self) -> usize {
        self.encoder.widths()[0]
    }

    /// Dictionary size `F`.
    #[must_use]
    pub fn features(&self) -> usize {
        self.encoder.widths()[1]
    }

    // Encoding and decoding.

    /// Pre-activations `h`, `[batch, token, feature]`; the gate path of a gated encoder.
    ///
    /// Sparsity penalties that act before the activation rule (the gated L1
    /// term, the JumpReLU L0 term) start from these values.
    ///
    /// # Errors
    ///
    /// Returns a shape error for an empty activation or another channel
    /// count, and a capability error for quantized tensors.
    pub fn pre_activations(&self, input: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        Ok(grid.restore(core.pre_activations(rows)))
    }

    /// Features `f` under the inference rule, `[batch, token, feature]`.
    ///
    /// The dense result needs `4·F` bytes per token in F32. Use
    /// [`Self::encode_sparse`] or [`Self::read_features`] for large
    /// dictionaries when gradients or the whole tensor are not needed.
    ///
    /// # Errors
    ///
    /// As [`Self::pre_activations`]; ranking rules also report a NaN
    /// pre-activation, whose rank is undefined.
    pub fn encode(&self, input: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        Ok(grid.restore(core.encode(rows)?))
    }

    /// Reconstruction `f W_dec + b_dec` of dense features `[batch, token, feature]`.
    ///
    /// # Errors
    ///
    /// Returns a shape error for another feature count. A dictionary that
    /// normalizes its input cannot decode features alone, because the scale
    /// of a token is not part of its features: that is a configuration error
    /// pointing to [`Self::decode_with_scale`].
    pub fn decode(&self, features: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        if self.input.uses_token_statistics() {
            return Err(Error::configuration(
                "dictionary.decode",
                "this dictionary normalizes each token; pass its statistics from `token_scale(input)` to `decode_with_scale`",
            ));
        }
        self.decode_rows(features, None)
    }

    /// Reconstruction of dense features with the statistics of the activation they came from.
    ///
    /// `x̂ = s (f W_dec + b_dec) + o`, with `(s, o)` from [`Self::token_scale`].
    ///
    /// # Errors
    ///
    /// Returns a shape error when the features or the scale do not match.
    pub fn decode_with_scale(
        &self,
        features: Tensor<B, 3>,
        scale: &TokenScale<B>,
    ) -> Result<Tensor<B, 3>> {
        self.decode_rows(features, Some(scale))
    }

    /// Decodes checked features with optional token statistics.
    fn decode_rows(
        &self,
        features: Tensor<B, 3>,
        scale: Option<&TokenScale<B>>,
    ) -> Result<Tensor<B, 3>> {
        let dtype = self.core().dtype()?;
        let (grid, rows) =
            TokenGrid::flatten("dictionary.features", features, self.features(), dtype)?;
        let scale = scale
            .map(|scale| RowScale::from_tokens(scale, grid, dtype))
            .transpose()?;
        Ok(grid.restore(self.core().decode(rows, scale.as_ref(), None)))
    }

    /// Per-token statistics that undo the input normalization for `input`.
    ///
    /// # Errors
    ///
    /// As [`Self::pre_activations`].
    pub fn token_scale(&self, input: Tensor<B, 3>) -> Result<TokenScale<B>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        Ok(core.scale(rows).into_tokens(grid))
    }

    /// Features, reconstruction, and error of an activation from one encoder pass.
    ///
    /// Differentiable with respect to the input and every parameter, except
    /// that the choice of a ranking rule and the jump of a threshold rule are
    /// constant (see [`FeatureActivation`]).
    ///
    /// # Errors
    ///
    /// As [`Self::encode`].
    pub fn forward(&self, input: Tensor<B, 3>) -> Result<DictionaryOutput<B>> {
        self.forward_masked(input, None)
    }

    /// [`Self::forward`] with excluded tokens.
    ///
    /// Tokens whose mask value is `false` (padding, or tokens the dictionary
    /// was not trained on) are zeroed before encoding, so their contents,
    /// even NaN, cannot matter, and their features, reconstruction, and error
    /// are zero.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`], and for a mask of other extents or another device.
    pub fn forward_masked(
        &self,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<DictionaryOutput<B>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        let rows = zero_excluded_rows(rows, mask, grid)?;
        let (features, reconstruction) = core.encode_and_predict(rows.clone())?;
        let error = rows - reconstruction.clone();
        Ok(DictionaryOutput {
            reconstruction: grid.restore_included(reconstruction, mask)?,
            features: grid.restore_included(features, mask)?,
            error: grid.restore_included(error, mask)?,
        })
    }

    /// Reconstruction without materializing the features, `[batch, token, channel]`.
    ///
    /// Equal to [`Self::forward`]'s reconstruction, in bounded memory.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`].
    pub fn reconstruct(&self, input: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        self.reconstruct_edited(input, &[])
    }

    /// Reconstruction with edited features: `x̂' = decode(f')`, without the error term.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`], and for an edit of an unknown feature or with a
    /// non-finite value.
    pub fn reconstruct_edited(
        &self,
        input: Tensor<B, 3>,
        edits: &[FeatureEdit],
    ) -> Result<Tensor<B, 3>> {
        let edits = ResolvedEdits::new(edits, self.features())?;
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        Ok(grid.restore(core.predict(rows, &edits)?))
    }

    // Sparse features on the host.

    /// Active features of every token, read to the host in bounded memory.
    ///
    /// Excluded tokens have no entries and do not count in averages. No
    /// gradient is recorded.
    ///
    /// # Errors
    ///
    /// As [`Self::forward_masked`], and for failed device reads.
    pub fn encode_sparse(
        &self,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<SparseFeatures> {
        self.core().encode_sparse(input, mask)
    }

    /// Reconstruction from host features: `x̂ = b_dec + Σ_active f_j d_j`.
    ///
    /// Costs `O(active · d)`. `scale` is required exactly when the dictionary
    /// normalizes its input, as for [`Self::decode`]. Tokens without active
    /// features decode to the (rescaled) bias.
    ///
    /// # Errors
    ///
    /// Returns a shape error for another feature count or mismatched scale, a
    /// configuration error for a missing scale, and a capability error when
    /// token indices exceed 32 bits.
    pub fn decode_sparse(
        &self,
        features: &SparseFeatures,
        scale: Option<&TokenScale<B>>,
    ) -> Result<Tensor<B, 3>> {
        if scale.is_none() && self.input.uses_token_statistics() {
            return Err(Error::configuration(
                "dictionary.decode_sparse",
                "this dictionary normalizes each token; pass the statistics from `token_scale(input)`",
            ));
        }
        let [batch, tokens, count] = features.shape();
        if count != self.features() {
            return Err(Error::shape(
                "dictionary.features",
                format!("[batch, token, {}]", self.features()),
                format!("{:?}", features.shape()),
            ));
        }
        let grid = TokenGrid { batch, tokens };
        let dtype = self.core().dtype()?;
        let scale = scale
            .map(|scale| RowScale::from_tokens(scale, grid, dtype))
            .transpose()?;
        let combined = self.decoder.combine_sparse(features)?;
        Ok(grid.restore(self.core().finish(combined, scale.as_ref(), None)))
    }

    // Individual features.

    /// Activations of selected features, `[batch, token, selected]`, in the given order.
    ///
    /// For rules that do not rank features this evaluates only the selected
    /// encoder columns, `O(tokens · d · selected)` whatever `F` is.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`], and for an empty selection or unknown feature.
    pub fn read_features(&self, input: Tensor<B, 3>, wanted: &[usize]) -> Result<Tensor<B, 3>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        Ok(grid.restore(core.read(rows, wanted)?))
    }

    /// Change `Σ_j (f'_j − f_j) d_j` that edits make to the activation, `[batch, token, channel]`.
    ///
    /// In activation space (rescaled by the token statistics) and in the
    /// parameter dtype. Zero for no edits.
    ///
    /// # Errors
    ///
    /// As [`Self::read_features`], and for non-finite edit values.
    pub fn edit_effect(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        Ok(grid.restore(core.edit_effect(rows, edits)?))
    }

    /// The activation with edited features and its error term kept, in its own dtype.
    ///
    /// `x' = decode(f') + e = x + Σ_j (f'_j − f_j) d_j`: everything the
    /// dictionary does not explain stays, and `x' = x` exactly when no edit
    /// changes a feature.
    ///
    /// # Errors
    ///
    /// As [`Self::edit_effect`].
    pub fn edit(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
        let dtype = input.dtype();
        let effect = self.edit_effect(input.clone(), edits)?;
        Ok(input + effect.cast(dtype))
    }

    /// Adds `strength` units of a feature to every token: `x' = x + strength · d_j`.
    ///
    /// For a normalizing dictionary the direction is scaled by each token's
    /// statistics, so `strength` is always in units of the feature's activation.
    ///
    /// # Errors
    ///
    /// As [`Self::edit`].
    pub fn steer(
        &self,
        input: Tensor<B, 3>,
        feature: usize,
        strength: f64,
    ) -> Result<Tensor<B, 3>> {
        self.edit(input, &[FeatureEdit::add(feature, strength)])
    }

    /// Removes a feature's contribution: `x' = x − f_j(x) · d_j`.
    ///
    /// The direction is scaled as in [`Self::steer`].
    ///
    /// # Errors
    ///
    /// As [`Self::edit`].
    pub fn ablate(&self, input: Tensor<B, 3>, feature: usize) -> Result<Tensor<B, 3>> {
        self.edit(input, &[FeatureEdit::ablate(feature)])
    }

    /// Decoder rows `d_j` of selected features, `[selected, channel]`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an empty selection or unknown feature.
    pub fn decoder_directions(&self, wanted: &[usize]) -> Result<Tensor<B, 2>> {
        check_features(wanted, self.features())?;
        self.decoder.directions(wanted)
    }

    /// Encoder columns of selected features as rows, `[selected, channel]`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an empty selection or unknown feature.
    pub fn encoder_directions(&self, wanted: &[usize]) -> Result<Tensor<B, 2>> {
        check_features(wanted, self.features())?;
        self.encoder.directions(wanted)
    }

    /// Euclidean norms `‖d_j‖₂` of all decoder rows, `[feature]`.
    #[must_use]
    pub fn decoder_norms(&self) -> Tensor<B, 1> {
        self.decoder.norms()
    }

    // Training.

    /// Features of a BatchTopK training batch: the `k · tokens` largest over the whole batch.
    ///
    /// `tokens` counts the tokens in scope, so padding neither competes nor
    /// raises the budget. Ties at the cut go to the smallest flattened
    /// position. Rows of excluded tokens are zero.
    ///
    /// # Errors
    ///
    /// Returns a configuration error unless the rule is
    /// [`FeatureActivation::BatchTopK`], and the errors of [`Self::forward_masked`].
    pub fn encode_batch(
        &self,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<BatchFeatures<B>> {
        let FeatureActivation::BatchTopK { k } = self.encoder.activation() else {
            return Err(Error::configuration(
                "dictionary.encode_batch",
                "only a BatchTopK dictionary selects features across a batch",
            ));
        };
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        let rows = zero_excluded_rows(rows, mask, grid)?;
        let (features, smallest_kept) = core.encode_batch(rows, k, mask, grid)?;
        Ok(BatchFeatures {
            features: grid.restore(features),
            smallest_kept,
        })
    }

    /// Moves the BatchTopK inference threshold toward a batch's smallest kept activation.
    ///
    /// `θ ← (1 − rate) θ + rate · smallest`, the running mean of Bussmann et
    /// al. (arXiv:2412.06410); SAELens uses `rate = 0.01`. A batch without
    /// active features leaves the threshold unchanged.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a rate outside `0..=1` or a
    /// dictionary without a scalar threshold.
    pub fn update_batch_threshold(
        mut self,
        smallest_kept: Option<Tensor<B, 1>>,
        rate: f64,
    ) -> Result<Self> {
        if !(0.0..=1.0).contains(&rate) {
            return Err(Error::configuration(
                "dictionary.threshold_rate",
                format!("must be in 0..=1, found {rate}"),
            ));
        }
        if !matches!(
            self.encoder.activation(),
            FeatureActivation::BatchTopK { .. }
        ) {
            return Err(Error::configuration(
                "dictionary.threshold_rate",
                "only a BatchTopK dictionary keeps a running threshold",
            ));
        }
        let Some(smallest) = smallest_kept else {
            return Ok(self);
        };
        self.encoder.threshold = self.encoder.threshold.map(|threshold| {
            threshold.map(|value| {
                let smallest = smallest.detach().cast(value.dtype());
                (value.detach() * (1.0 - rate) + smallest * rate).set_require_grad(false)
            })
        });
        Ok(self)
    }

    /// Rescales every feature so that its decoder row has unit length, without changing the output.
    ///
    /// `d_j ← d_j / n_j` and `f_j ← n_j f_j` with `n_j = ‖d_j‖₂` (one for a
    /// zero row), by scaling the encoder column, bias, and threshold of each
    /// feature. Afterwards feature activations measure how far each feature
    /// moves the activation.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for TopK, GroupMax, and BatchTopK: their
    /// features compete by activation, so rescaling would change which win.
    /// Returns one too for parameters of different dtypes.
    pub fn normalize_decoder(mut self) -> Result<Self> {
        let activation = self.encoder.activation();
        if activation.ranks_features() || matches!(activation, FeatureActivation::BatchTopK { .. })
        {
            return Err(Error::configuration(
                "dictionary.normalize_decoder",
                "features that compete by activation cannot be rescaled without changing which are active",
            ));
        }
        self.core().dtype()?;
        let norms = self.decoder.norms();
        let zero = norms.clone().equal_elem(0.0);
        let norms = norms.mask_fill(zero, 1.0);
        self.encoder = self.encoder.scale_features(&norms);
        self.decoder.weight = divide_rows(self.decoder.weight, norms);
        Ok(self)
    }
}

/// Divides row `j` of a matrix parameter by `divisors[j]`.
pub(super) fn divide_rows<B: Backend>(
    matrix: Param<Tensor<B, 2>>,
    divisors: Tensor<B, 1>,
) -> Param<Tensor<B, 2>> {
    let [rows] = divisors.dims();
    replace_value(matrix, |matrix| matrix / divisors.reshape([rows, 1]))
}

/// Replaces a parameter's value outside the gradient graph, keeping its identity and policy.
///
/// The result is a new leaf: rescaling a parameter between training steps must
/// not connect it to the previous step's graph.
pub(super) fn replace_value<B: Backend, const D: usize>(
    parameter: Param<Tensor<B, D>>,
    change: impl FnOnce(Tensor<B, D>) -> Tensor<B, D>,
) -> Param<Tensor<B, D>> {
    parameter.map(|value| {
        let requires_grad = value.is_require_grad();
        change(value.detach())
            .detach()
            .set_require_grad(requires_grad)
    })
}

#[cfg(test)]
#[path = "autoencoder_tests.rs"]
mod tests;
