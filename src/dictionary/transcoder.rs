//! Transcoders: dictionaries that read one activation and predict another.
//!
//! A transcoder replaces a computation, most often one MLP sublayer. With
//! input `x: [d_in]` and target `y: [d_out]`,
//!
//! ```text
//! f = rule(x̃ W_enc + b_enc)                W_enc: [d_in, F]
//! ŷ = f W_dec + b_dec (+ x W_skip)          W_dec: [F, d_out],  W_skip: [d_in, d_out]
//! e = y − ŷ
//! ```
//!
//! `x̃` is `x` after the input policy; the skip term always uses the raw `x`.
//! The prediction lives at another point of the model, so it is never mapped
//! back through the input's normalization.
//!
//! `W_skip` is stored so that rows multiply it from the right. Gemma Scope 2
//! and circuit-tracer's cross-layer files have the same layout, while SAELens,
//! `sparsify`, and circuit-tracer's single-layer files hold the transpose; the
//! [loaders](super::load) account for that.
//!
//! The dtype rule is the one of [`SparseAutoencoder`](super::SparseAutoencoder):
//! results are in the parameter dtype, except [`Transcoder::edit`], which
//! returns the edited output activation in its own dtype.

use burn::{
    module::{Module, Param},
    tensor::{Tensor, backend::Backend},
};

use crate::{Error, Result, TokenMask};

use super::{
    autoencoder::DictionaryOutput,
    config::{InputPolicy, TranscoderConfig},
    core::DictionaryCore,
    decoder::FeatureDecoder,
    encoder::FeatureEncoder,
    features::{FeatureEdit, ResolvedEdits, SparseFeatures, check_features},
    input::{TokenGrid, require_float, zero_excluded_rows},
};

/// A transcoder between two `[batch, token, channel]` activations.
///
/// Create one with [`TranscoderConfig::init`] or a [loader](super::load).
#[derive(Module, Debug)]
pub struct Transcoder<B: Backend> {
    /// Encoder of the input activation.
    pub encoder: FeatureEncoder<B>,
    /// Decoder into the predicted activation.
    pub decoder: FeatureDecoder<B>,
    /// Optional linear map of the raw input, `[input, output]`.
    pub skip: Option<Param<Tensor<B, 2>>>,
    /// Input processing, excluded from records.
    #[module(skip)]
    pub(super) input: InputPolicy,
}

impl<B: Backend> Transcoder<B> {
    /// Borrowed computation core.
    pub(super) const fn core(&self) -> DictionaryCore<'_, B> {
        DictionaryCore {
            encoder: &self.encoder,
            decoder: &self.decoder,
            skip: self.skip.as_ref(),
            policy: self.input,
            reconstructs_input: false,
        }
    }

    /// Widths and rules from which this module can be rebuilt.
    #[must_use]
    pub fn config(&self) -> TranscoderConfig {
        let [input_width, features] = self.encoder.widths();
        TranscoderConfig {
            input_width,
            output_width: self.output_width(),
            features,
            activation: self.encoder.activation(),
            input: self.input,
            skip: self.skip.is_some(),
        }
    }

    /// Channels of the activation that is read.
    #[must_use]
    pub fn input_width(&self) -> usize {
        self.encoder.widths()[0]
    }

    /// Channels of the activation that is predicted.
    #[must_use]
    pub fn output_width(&self) -> usize {
        let [_, output] = self.decoder.weight.lazy_shape().dims();
        output
    }

    /// Dictionary size `F`.
    #[must_use]
    pub fn features(&self) -> usize {
        self.encoder.widths()[1]
    }

    /// Pre-activations `h` of an input, `[batch, token, feature]`.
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

    /// Features `f` of an input under the inference rule, `[batch, token, feature]`.
    ///
    /// # Errors
    ///
    /// As [`Self::pre_activations`]; ranking rules also report a NaN
    /// pre-activation.
    pub fn encode(&self, input: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        Ok(grid.restore(core.encode(rows)?))
    }

    /// `f W_dec + b_dec` for dense features, `[batch, token, output]`, *without* the skip term.
    ///
    /// Features do not determine the skip term; add
    /// [`Self::skip_contribution`] of the input for the complete prediction.
    ///
    /// # Errors
    ///
    /// Returns a shape error for another feature count.
    pub fn decode(&self, features: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let (grid, rows) = TokenGrid::flatten(
            "dictionary.features",
            features,
            self.features(),
            self.core().dtype()?,
        )?;
        Ok(grid.restore(self.core().decode(rows, None, None)))
    }

    /// The linear term `x W_skip`, `[batch, token, output]`, or `None` without a skip connection.
    ///
    /// # Errors
    ///
    /// As [`Self::pre_activations`].
    pub fn skip_contribution(&self, input: Tensor<B, 3>) -> Result<Option<Tensor<B, 3>>> {
        let (grid, rows) = self.core().rows(input)?;
        Ok(self
            .skip
            .as_ref()
            .map(|skip| grid.restore(rows.matmul(skip.val()))))
    }

    /// Predicted activation `ŷ`, `[batch, token, output]`, without materializing the features.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`].
    pub fn predict(&self, input: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        self.predict_edited(input, &[])
    }

    /// Prediction with edited features, without an error term.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`], and for an edit of an unknown feature or with a
    /// non-finite value.
    pub fn predict_edited(
        &self,
        input: Tensor<B, 3>,
        edits: &[FeatureEdit],
    ) -> Result<Tensor<B, 3>> {
        let edits = ResolvedEdits::new(edits, self.features())?;
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        Ok(grid.restore(core.predict(rows, &edits)?))
    }

    /// Features, prediction, and error `target − prediction` from one encoder pass.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`], and a shape error for a target of other extents.
    pub fn forward(
        &self,
        input: Tensor<B, 3>,
        target: Tensor<B, 3>,
    ) -> Result<DictionaryOutput<B>> {
        self.forward_masked(input, target, None)
    }

    /// [`Self::forward`] with excluded tokens, whose features, prediction, and error are zero.
    ///
    /// The contents of excluded tokens cannot matter, in either activation.
    ///
    /// # Errors
    ///
    /// As [`Self::forward`], and for a mask of other extents or another device.
    pub fn forward_masked(
        &self,
        input: Tensor<B, 3>,
        target: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<DictionaryOutput<B>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        let rows = zero_excluded_rows(rows, mask, grid)?;
        let target = core.target_rows(target, grid)?;
        let (features, prediction) = core.encode_and_predict(rows)?;
        Ok(DictionaryOutput {
            error: grid.restore_included(target - prediction.clone(), mask)?,
            reconstruction: grid.restore_included(prediction, mask)?,
            features: grid.restore_included(features, mask)?,
        })
    }

    /// Active features of every token, read to the host in bounded memory.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`], for an unsuitable mask, and for failed device reads.
    pub fn encode_sparse(
        &self,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<SparseFeatures> {
        self.core().encode_sparse(input, mask)
    }

    /// Activations of selected features, `[batch, token, selected]`, in the given order.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`], and for an empty selection or unknown feature.
    pub fn read_features(&self, input: Tensor<B, 3>, wanted: &[usize]) -> Result<Tensor<B, 3>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        Ok(grid.restore(core.read(rows, wanted)?))
    }

    /// Change `Σ_j (f'_j − f_j) d_j` that edits make to the *output*, `[batch, token, output]`.
    ///
    /// Feature activations come from the *input* activation.
    ///
    /// # Errors
    ///
    /// As [`Self::read_features`], and for non-finite edit values.
    pub fn edit_effect(&self, input: Tensor<B, 3>, edits: &[FeatureEdit]) -> Result<Tensor<B, 3>> {
        let core = self.core();
        let (grid, rows) = core.rows(input)?;
        Ok(grid.restore(core.edit_effect(rows, edits)?))
    }

    /// The model's own output with edited features and its error term kept, in the output's dtype.
    ///
    /// `y' = y + Σ_j (f'_j(x) − f_j(x)) d_j`; exactly `y` when no edit changes a feature.
    ///
    /// # Errors
    ///
    /// As [`Self::edit_effect`], also for the output, whose extents must fit too.
    pub fn edit(
        &self,
        input: Tensor<B, 3>,
        output: Tensor<B, 3>,
        edits: &[FeatureEdit],
    ) -> Result<Tensor<B, 3>> {
        let dtype = output.dtype();
        require_float("dictionary.output", dtype)?;
        let effect = self.edit_effect(input, edits)?;
        if effect.dims() != output.dims() {
            return Err(Error::shape(
                "dictionary.output",
                format!("{:?}", effect.dims()),
                format!("{:?}", output.dims()),
            ));
        }
        Ok(output + effect.cast(dtype))
    }

    /// Decoder rows `d_j` of selected features, `[selected, output]`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an empty selection or unknown feature.
    pub fn decoder_directions(&self, wanted: &[usize]) -> Result<Tensor<B, 2>> {
        check_features(wanted, self.features())?;
        self.decoder.directions(wanted)
    }

    /// Encoder columns of selected features as rows, `[selected, input]`.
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
}

#[cfg(test)]
#[path = "transcoder_tests.rs"]
mod tests;
