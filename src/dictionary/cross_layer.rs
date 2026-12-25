//! Cross-layer transcoders: features read at one layer that write to all later ones.
//!
//! For a model with `L` layers, layer `ℓ` reads the MLP input `x_ℓ` and every
//! output `m ≥ ℓ` receives a contribution (Ameisen et al. 2025, *Circuit
//! Tracing*):
//!
//! ```text
//! f_ℓ = rule(x_ℓ W_enc^ℓ + b_enc^ℓ)                                [n, F]
//! ŷ_m = Σ_{ℓ ≤ m} f_ℓ D_ℓ[:, m − ℓ, :] + b_dec^m (+ x_m W_skip^m)      [n, d]
//! ```
//!
//! `D_ℓ` has shape `[F, L − ℓ, d]`: feature `j` of layer `ℓ` has one decoder
//! vector per layer it can write to, and index `t` writes to layer `ℓ + t`.
//! This is the layout of circuit-tracer files, the published format this
//! module follows.
//!
//! # Evaluation order and memory
//!
//! A running model produces `x_0, y_0, x_1, y_1, …`, and with predictions
//! spliced in, `x_1` depends on `ŷ_0`. [`CrossLayerPass`] therefore encodes one
//! layer at a time and keeps only the partial sums of later outputs,
//! `(L − ℓ − 1)·n·d` elements after layer `ℓ`, never the features.

use burn::{
    module::{Module, Param},
    tensor::{DType, Tensor, backend::Backend},
};

use crate::{Error, Result, TokenMask};

use super::{
    config::{CrossLayerTranscoderConfig, FeatureActivation, InputPolicy},
    core::DictionaryCore,
    decoder::{FeatureDecoder, combine, concatenate},
    encoder::{FeatureEncoder, require_dtype},
    features::{FeatureEdit, ResolvedEdits, SparseFeatures, check_feature},
    initialization::{InitialDirections, zeros},
    input::{TokenGrid, zero_excluded_rows},
    select::{CHUNK_ELEMENTS, chunk_ranges, rows_per_chunk},
};

/// Parameters that belong to one model layer of a [`CrossLayerTranscoder`].
#[derive(Module, Debug)]
pub struct CrossLayerSource<B: Backend> {
    /// Encoder of this layer's input activation.
    pub encoder: FeatureEncoder<B>,
    /// Decoder vectors `D_ℓ`, `[features, layers − ℓ, channel]`.
    pub decoder: Param<Tensor<B, 3>>,
    /// Bias `b_dec^ℓ` of this layer's *output*, `[channel]`.
    pub bias: Param<Tensor<B, 1>>,
    /// Optional linear map from this layer's raw input to its output, `[channel, channel]`.
    pub skip: Option<Param<Tensor<B, 2>>>,
}

/// One change to one feature of one layer.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerFeatureEdit {
    /// Layer whose input the feature reads.
    pub layer: usize,
    /// Feature index within that layer, and the change.
    pub edit: FeatureEdit,
}

/// Features, predictions, and errors of every layer, in layer order.
#[derive(Clone, Debug)]
pub struct CrossLayerOutput<B: Backend> {
    /// Predicted activations, each `[batch, token, channel]`.
    pub predictions: Vec<Tensor<B, 3>>,
    /// Dense features read at each layer, each `[batch, token, feature]`.
    pub features: Vec<Tensor<B, 3>>,
    /// Target minus prediction, each `[batch, token, channel]`.
    pub errors: Vec<Tensor<B, 3>>,
}

/// A transcoder whose features write to their own and every later layer.
///
/// Results are in the parameter dtype, as for
/// [`Transcoder`](super::Transcoder). Create one with
/// [`CrossLayerTranscoderConfig::init`] or a [loader](super::load).
#[derive(Module, Debug)]
pub struct CrossLayerTranscoder<B: Backend> {
    /// One entry per model layer, in order.
    pub layers: Vec<CrossLayerSource<B>>,
}

impl<B: Backend> CrossLayerTranscoder<B> {
    /// Builds lazily initialized parameters for a validated configuration.
    pub(super) fn from_config(config: &CrossLayerTranscoderConfig, device: &B::Device) -> Self {
        let (width, features) = (config.width, config.features_per_layer);
        let layers = (0..config.layers)
            .map(|layer| CrossLayerSource {
                encoder: FeatureEncoder::from_directions(
                    &InitialDirections::new(features, width),
                    features,
                    config.activation,
                    device,
                ),
                decoder: zeros([features, config.layers - layer, width], device),
                bias: zeros([width], device),
                skip: config.skip.then(|| zeros([width, width], device)),
            })
            .collect();
        Self { layers }
    }

    /// Widths and rules from which this module can be rebuilt.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a module without layers.
    pub fn config(&self) -> Result<CrossLayerTranscoderConfig> {
        let source = self.source(0)?;
        let [width, features_per_layer] = source.encoder.widths();
        Ok(CrossLayerTranscoderConfig {
            width,
            layers: self.layers.len(),
            features_per_layer,
            activation: source.encoder.activation(),
            skip: source.skip.is_some(),
        })
    }

    /// Parameters of one layer.
    fn source(&self, layer: usize) -> Result<&CrossLayerSource<B>> {
        self.layers.get(layer).ok_or_else(|| {
            Error::configuration(
                "dictionary.layer",
                format!(
                    "layer {layer} does not exist; the transcoder has {}",
                    self.layers.len()
                ),
            )
        })
    }

    /// Checks that the layers fit together.
    ///
    /// Layers add to each other's outputs, so all their parameters need one
    /// floating dtype, and their decoders one channel count and a vector for
    /// every output they write to.
    fn check_layers(&self) -> Result<()> {
        let first = self.source(0)?.dtype()?;
        for (layer, source) in self.layers.iter().enumerate() {
            let found = source.dtype()?;
            if found != first {
                return Err(Error::configuration(
                    format!("dictionary.layers.{layer}"),
                    format!(
                        "has dtype {found:?}, but layer 0 has {first:?}; all layers of a transcoder need the same dtype"
                    ),
                ));
            }
            self.check_decoder(layer, source)?;
        }
        Ok(())
    }

    /// Checks that the decoder of `layer` has the shape `[features, L − ℓ, channel]`.
    ///
    /// `layers` is public, and shortening it does not shorten the decoders of
    /// the layers that remain.
    fn check_decoder(&self, layer: usize, source: &CrossLayerSource<B>) -> Result<()> {
        let [width, _] = self.source(0)?.encoder.widths();
        let [_, features] = source.encoder.widths();
        let expected = [features, self.layers.len() - layer, width];
        let found = source.decoder.lazy_shape().dims::<3>();
        if found == expected {
            return Ok(());
        }
        Err(Error::shape(
            format!("dictionary.layers.{layer}.decoder"),
            format!("[features, later layers, channel] = {expected:?}"),
            format!("{found:?}"),
        ))
    }

    /// Features read at `layer`, `[batch, token, feature]`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an unknown layer, a shape error for
    /// an unsuitable activation, and the errors of the activation rule.
    pub fn encode(&self, layer: usize, input: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        self.source(layer)?.with_core(|core| {
            let (grid, rows) = core.rows(input)?;
            Ok(grid.restore(core.encode(rows)?))
        })
    }

    /// Active features read at `layer`, on the host.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`], for an unsuitable mask, and for failed device reads.
    pub fn encode_sparse(
        &self,
        layer: usize,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<SparseFeatures> {
        self.source(layer)?
            .with_core(|core| core.encode_sparse(input, mask))
    }

    /// Decoder vector with which a feature of `layer` writes to `target`, `[channel]`.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an unknown layer or feature, or a
    /// target before `layer`: features only write forward. Returns a shape
    /// error for a decoder that does not fit the number of layers.
    pub fn decoder_direction(
        &self,
        layer: usize,
        feature: usize,
        target: usize,
    ) -> Result<Tensor<B, 1>> {
        let source = self.source(layer)?;
        self.source(target)?;
        self.check_decoder(layer, source)?;
        let [width, features] = source.encoder.widths();
        check_feature(feature, features)?;
        let Some(offset) = target.checked_sub(layer) else {
            return Err(Error::configuration(
                "dictionary.layer",
                format!("a feature of layer {layer} does not write to the earlier layer {target}"),
            ));
        };
        Ok(source
            .decoder
            .val()
            .slice([feature..feature + 1, offset..offset + 1, 0..width])
            .reshape([width]))
    }

    /// Predictions of all layers from all inputs, both in layer order.
    ///
    /// # Errors
    ///
    /// Returns a shape error unless there is one `[batch, token, channel]`
    /// input per layer with equal batch and token counts, and the errors of
    /// the activation rule.
    pub fn predict(&self, inputs: &[Tensor<B, 3>]) -> Result<Vec<Tensor<B, 3>>> {
        self.require_all_layers("dictionary.inputs", inputs)?;
        let mut pass = CrossLayerPass::new(self, &[], None)?;
        inputs
            .iter()
            .enumerate()
            .map(|(layer, input)| {
                pass.read(layer, input.clone())?;
                pass.prediction(layer)
            })
            .collect()
    }

    /// Features, predictions, and errors of all layers.
    ///
    /// Tokens excluded by `mask` are zeroed before encoding and are zero in
    /// every result. All dense features are kept, `L·n·F` elements.
    ///
    /// # Errors
    ///
    /// As [`Self::predict`], also for the targets, and for an unsuitable mask.
    pub fn forward(
        &self,
        inputs: &[Tensor<B, 3>],
        targets: &[Tensor<B, 3>],
        mask: Option<&TokenMask<B>>,
    ) -> Result<CrossLayerOutput<B>> {
        self.require_all_layers("dictionary.inputs", inputs)?;
        self.require_all_layers("dictionary.targets", targets)?;
        let mut pass = CrossLayerPass::new(self, &[], mask)?;
        pass.keep_features = true;
        let mut output = CrossLayerOutput {
            predictions: Vec::with_capacity(self.layers.len()),
            features: Vec::with_capacity(self.layers.len()),
            errors: Vec::with_capacity(self.layers.len()),
        };
        for (layer, (input, target)) in inputs.iter().zip(targets).enumerate() {
            pass.read(layer, input.clone())?;
            let prediction = pass.prediction(layer)?;
            let (grid, rows) = TokenGrid::flatten(
                "dictionary.targets",
                target.clone(),
                prediction.dims()[2],
                prediction.dtype(),
            )?;
            if prediction.dims()[..2] != [grid.batch, grid.tokens] {
                return Err(Error::shape(
                    "dictionary.targets",
                    format!("{:?} at layer {layer}", prediction.dims()),
                    format!("{:?}", target.dims()),
                ));
            }
            let target = grid.restore_included(rows, mask)?;
            output.errors.push(target - prediction.clone());
            output.predictions.push(prediction);
        }
        output.features = pass.features;
        Ok(output)
    }

    /// Checks that a slice holds one activation per layer.
    fn require_all_layers(&self, tensor: &str, activations: &[Tensor<B, 3>]) -> Result<()> {
        if activations.is_empty() || activations.len() != self.layers.len() {
            return Err(Error::shape(
                tensor,
                format!("one activation for each of {} layers", self.layers.len()),
                format!("{} activations", activations.len()),
            ));
        }
        Ok(())
    }
}

impl<B: Backend> CrossLayerSource<B> {
    /// Floating dtype of all parameters of this layer.
    ///
    /// # Errors
    ///
    /// As [`FeatureEncoder::dtype`], also for the decoder, bias, and skip connection.
    fn dtype(&self) -> Result<DType> {
        let dtype = self.encoder.dtype()?;
        require_dtype("decoder", &self.decoder, dtype)?;
        require_dtype("bias", &self.bias, dtype)?;
        if let Some(skip) = &self.skip {
            require_dtype("skip", skip, dtype)?;
        }
        Ok(dtype)
    }

    /// Runs shared row computations on this layer's encoder.
    ///
    /// The core also borrows a single-output decoder, which the encoder-only
    /// operations used here never read; a one-element placeholder stands in.
    fn with_core<T>(&self, run: impl FnOnce(&DictionaryCore<'_, B>) -> Result<T>) -> Result<T> {
        let options = (&self.bias.lazy_device(), self.dtype()?);
        let unused = FeatureDecoder {
            weight: Param::from_tensor(Tensor::zeros([1, 1], options)),
            bias: Param::from_tensor(Tensor::zeros([1], options)),
        };
        run(&DictionaryCore {
            encoder: &self.encoder,
            decoder: &unused,
            skip: None,
            policy: InputPolicy::default(),
            reconstructs_input: false,
        })
    }

    /// Contributions `f_ℓ D_ℓ` of rows to this and all later outputs, `[n, targets · channel]`.
    ///
    /// Also returns the dense features when `keep` is set.
    fn write(
        &self,
        rows: Tensor<B, 2>,
        edits: &ResolvedEdits,
        keep: bool,
    ) -> Result<(Tensor<B, 2>, Option<Tensor<B, 2>>)> {
        let [count, width] = rows.dims();
        let [features, targets, channels] = self.decoder.lazy_shape().dims();
        // One matrix whose rows hold a feature's vectors for all targets.
        let weight = self.decoder.val().reshape([features, targets * channels]);
        let mut contributions = Vec::new();
        let mut kept = Vec::new();
        for range in chunk_ranges(count, rows_per_chunk(features, CHUNK_ELEMENTS)) {
            let first = range.start;
            let encoded = self
                .encoder
                .encode(rows.clone().slice([range, 0..width]), first)?;
            let mut combined = combine(&encoded, weight.clone());
            if !edits.is_empty() {
                let changes = edits.changes(encoded.columns(&edits.features)?);
                combined = combined + changes.matmul(edits.select_rows(weight.clone())?);
            }
            contributions.push(combined);
            if keep {
                kept.push(encoded.into_dense(features));
            }
        }
        Ok((concatenate(contributions), keep.then(|| concatenate(kept))))
    }

    /// Change that edits alone make to this and all later outputs, `[n, targets · channel]`.
    fn write_edits(&self, rows: Tensor<B, 2>, edits: &ResolvedEdits) -> Result<Tensor<B, 2>> {
        let [features, targets, channels] = self.decoder.lazy_shape().dims();
        let weight = self.decoder.val().reshape([features, targets * channels]);
        let activations = self.with_core(|core| core.read(rows, &edits.features))?;
        Ok(edits
            .changes(activations)
            .matmul(edits.select_rows(weight)?))
    }
}

/// What a pass accumulates for later layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Accumulation {
    /// Complete predictions from (edited) features.
    Predictions,
    /// Only the changes that edits cause, for outputs that keep their error term.
    EditEffects,
}

/// Evaluation of a [`CrossLayerTranscoder`] alongside a running model.
///
/// Feed the input activation of each layer with [`Self::read`], in order, and
/// take that layer's result before the next one. Reading layer zero starts a
/// new pass, so one value can serve repeated runs.
#[derive(Debug)]
pub struct CrossLayerPass<'a, B: Backend> {
    /// Parameters.
    transcoder: &'a CrossLayerTranscoder<B>,
    /// Edits of every layer.
    edits: Vec<ResolvedEdits>,
    /// Tokens in scope; others contribute and receive nothing.
    mask: Option<TokenMask<B>>,
    /// Quantity accumulated.
    accumulation: Accumulation,
    /// Partial sums for each output layer, `[n, channel]`.
    pending: Vec<Option<Tensor<B, 2>>>,
    /// Extents of the running pass and the number of layers read.
    progress: Option<(TokenGrid, usize)>,
    /// Raw input of the layer read last, for its skip connection.
    latest_input: Option<Tensor<B, 2>>,
    /// Whether to retain dense features.
    keep_features: bool,
    /// Retained dense features of the layers read so far.
    features: Vec<Tensor<B, 3>>,
}

impl<'a, B: Backend> CrossLayerPass<'a, B> {
    /// Prepares a pass that predicts complete outputs from edited features.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for an edit of an unknown layer or
    /// feature, or with a non-finite value, and for a transcoder without
    /// layers or with parameters of different dtypes. Returns a shape error
    /// for a decoder that does not fit the number of layers.
    pub fn new(
        transcoder: &'a CrossLayerTranscoder<B>,
        edits: &[LayerFeatureEdit],
        mask: Option<&TokenMask<B>>,
    ) -> Result<Self> {
        Self::with_accumulation(transcoder, edits, mask, Accumulation::Predictions)
    }

    /// Prepares a pass that computes only what edits change, for outputs that keep their error.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn edit_effects(
        transcoder: &'a CrossLayerTranscoder<B>,
        edits: &[LayerFeatureEdit],
        mask: Option<&TokenMask<B>>,
    ) -> Result<Self> {
        Self::with_accumulation(transcoder, edits, mask, Accumulation::EditEffects)
    }

    /// Checks and groups the edits by layer.
    fn with_accumulation(
        transcoder: &'a CrossLayerTranscoder<B>,
        edits: &[LayerFeatureEdit],
        mask: Option<&TokenMask<B>>,
        accumulation: Accumulation,
    ) -> Result<Self> {
        transcoder.check_layers()?;
        for edit in edits {
            transcoder.source(edit.layer)?;
        }
        let resolved = transcoder
            .layers
            .iter()
            .enumerate()
            .map(|(layer, source)| {
                let own = edits
                    .iter()
                    .filter(|edit| edit.layer == layer)
                    .map(|edit| edit.edit)
                    .collect::<Vec<_>>();
                ResolvedEdits::new(&own, source.encoder.widths()[1])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            transcoder,
            edits: resolved,
            mask: mask.cloned(),
            accumulation,
            pending: vec![None; transcoder.layers.len()],
            progress: None,
            latest_input: None,
            keep_features: false,
            features: Vec::new(),
        })
    }

    /// Changes the tokens in scope, for the next pass that begins at layer zero.
    pub(super) fn set_mask(&mut self, mask: Option<TokenMask<B>>) {
        self.mask = mask;
    }

    /// Encodes the input activation of `layer` and adds its contributions to later sums.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when layers are not read in order from
    /// zero, a shape error for an unsuitable activation or mask, and the
    /// errors of the activation rule.
    pub fn read(&mut self, layer: usize, input: Tensor<B, 3>) -> Result<()> {
        let source = self.transcoder.source(layer)?;
        let expected = if layer == 0 {
            0
        } else {
            self.progress.map_or(0, |(_, read)| read)
        };
        if layer != expected {
            return Err(Error::configuration(
                "dictionary.layer",
                format!("layer {layer} was read when layer {expected} was due"),
            ));
        }
        if layer == 0 {
            self.pending = vec![None; self.transcoder.layers.len()];
            self.progress = None;
            self.features.clear();
        }
        let (grid, rows) = source.with_core(|core| core.rows(input))?;
        if let Some((first, _)) = self.progress
            && first != grid
        {
            return Err(Error::shape(
                "dictionary.inputs",
                format!("[{}, {}, channel]", first.batch, first.tokens),
                format!(
                    "[{}, {}, channel] at layer {layer}",
                    grid.batch, grid.tokens
                ),
            ));
        }
        let rows = zero_excluded_rows(rows, self.mask.as_ref(), grid)?;
        self.accumulate(layer, source, &rows, grid)?;
        self.latest_input = Some(rows);
        self.progress = Some((grid, layer + 1));
        Ok(())
    }

    /// Adds one layer's contributions to the pending sums of its targets.
    fn accumulate(
        &mut self,
        layer: usize,
        source: &CrossLayerSource<B>,
        rows: &Tensor<B, 2>,
        grid: TokenGrid,
    ) -> Result<()> {
        let edits = &self.edits[layer];
        let contributions = match self.accumulation {
            Accumulation::Predictions => {
                let (contributions, features) =
                    source.write(rows.clone(), edits, self.keep_features)?;
                if let Some(features) = features {
                    let features = grid.restore_included(features, self.mask.as_ref())?;
                    self.features.push(features);
                }
                contributions
            }
            Accumulation::EditEffects if edits.is_empty() => return Ok(()),
            Accumulation::EditEffects => source.write_edits(rows.clone(), edits)?,
        };
        let [_, targets, channels] = source.decoder.lazy_shape().dims();
        let count = grid.rows();
        for offset in 0..targets {
            let start = offset * channels;
            let part = contributions
                .clone()
                .slice([0..count, start..start + channels]);
            let sum = &mut self.pending[layer + offset];
            *sum = Some(match sum.take() {
                Some(previous) => previous + part,
                None => part,
            });
        }
        Ok(())
    }

    /// The prediction of the layer read last, `[batch, token, channel]`, zero for excluded tokens.
    ///
    /// # Errors
    ///
    /// Returns a configuration error unless `layer` was just read, or for a
    /// pass created with [`Self::edit_effects`].
    pub fn prediction(&mut self, layer: usize) -> Result<Tensor<B, 3>> {
        if self.accumulation != Accumulation::Predictions {
            return Err(Error::configuration(
                "dictionary.pass",
                "this pass computes edit effects only; use `effect`",
            ));
        }
        let grid = self.require_latest(layer)?;
        let source = self.transcoder.source(layer)?;
        let bias = source.bias.val().unsqueeze::<2>();
        let mut rows = match self.pending[layer].take() {
            Some(sum) => sum + bias,
            None => {
                return Err(Error::configuration(
                    "dictionary.pass",
                    format!("the output of layer {layer} was already taken"),
                ));
            }
        };
        if let (Some(skip), Some(input)) = (&source.skip, self.latest_input.take()) {
            rows = rows + input.matmul(skip.val());
        }
        grid.restore_included(rows, self.mask.as_ref())
    }

    /// The change that edits make to the output of the layer read last, or `None` for no change.
    ///
    /// # Errors
    ///
    /// Returns a configuration error unless `layer` was just read, or for a
    /// pass created with [`Self::new`].
    pub fn effect(&mut self, layer: usize) -> Result<Option<Tensor<B, 3>>> {
        if self.accumulation != Accumulation::EditEffects {
            return Err(Error::configuration(
                "dictionary.pass",
                "this pass computes complete predictions; use `prediction`",
            ));
        }
        let grid = self.require_latest(layer)?;
        self.pending[layer]
            .take()
            .map(|rows| grid.restore_included(rows, self.mask.as_ref()))
            .transpose()
    }

    /// Checks that `layer` is the one read last and returns the pass extents.
    fn require_latest(&self, layer: usize) -> Result<TokenGrid> {
        match self.progress {
            Some((grid, read)) if read == layer + 1 => Ok(grid),
            _ => Err(Error::configuration(
                "dictionary.layer",
                format!("read the input of layer {layer} before taking its output"),
            )),
        }
    }
}

/// Whether a rule is available in cross-layer files.
///
/// Exposed to loaders so that they refuse a rule before reading weights.
pub(super) const fn supports_activation(activation: FeatureActivation) -> bool {
    !matches!(
        activation,
        FeatureActivation::Gated | FeatureActivation::BatchTopK { .. }
    )
}

#[cfg(test)]
#[path = "cross_layer_tests.rs"]
mod tests;
