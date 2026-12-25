//! Row-level computation shared by autoencoders and transcoders.
//!
//! Both modules compute, for rows `x: [n, d_in]`,
//!
//! ```text
//! (x̃, s, o) = normalize(x)                      per-token statistics, optional
//! f = rule((x̃ − c·b_dec) W_enc + b_enc)          c ∈ {0, 1}
//! ŷ = f W_dec + b_dec
//! autoencoder:  x̂ = s ŷ + o
//! transcoder:   ŷ + x W_skip                      raw x; never rescaled
//! ```
//!
//! [`DictionaryCore`] borrows the parameters and holds the two differences as
//! data, so each public module only states its own meaning of the output.
//!
//! # Memory
//!
//! Dense features need `n·F` elements. Results that do not contain them are
//! computed in chunks of tokens whose features fit in
//! [`CHUNK_ELEMENTS`](super::select::CHUNK_ELEMENTS) elements. Chunking does
//! not change any value: no operation here mixes tokens. Parameters are shared
//! handles; none is copied.

use burn::{
    module::Param,
    tensor::{DType, Tensor, backend::Backend},
};

use crate::{Error, Result, TokenMask};

use super::{
    activation::{batch_top_k, read},
    config::InputPolicy,
    decoder::{FeatureDecoder, combine, concatenate},
    encoder::{FeatureEncoder, RowFeatures, require_dtype},
    features::{FeatureEdit, ResolvedEdits, SparseFeatures, check_features},
    input::{RowScale, TokenGrid, normalize_rows, read_included, zero_excluded_rows},
    select::{CHUNK_ELEMENTS, chunk_ranges, rows_per_chunk},
};

/// Borrowed parameters and policies of one dictionary.
pub(super) struct DictionaryCore<'a, B: Backend> {
    /// Encoder half.
    pub(super) encoder: &'a FeatureEncoder<B>,
    /// Decoder half.
    pub(super) decoder: &'a FeatureDecoder<B>,
    /// Linear map of the raw input added to the output, `[input, output]`.
    pub(super) skip: Option<&'a Param<Tensor<B, 2>>>,
    /// Processing of the input.
    pub(super) policy: InputPolicy,
    /// Whether outputs live at the input's point and are rescaled by its statistics.
    pub(super) reconstructs_input: bool,
}

impl<B: Backend> DictionaryCore<'_, B> {
    /// Input channel count.
    fn input_width(&self) -> usize {
        self.encoder.widths()[0]
    }

    /// Dictionary size.
    fn features(&self) -> usize {
        self.encoder.widths()[1]
    }

    /// Floating dtype of all parameters, in which rows are processed.
    ///
    /// # Errors
    ///
    /// As [`FeatureEncoder::dtype`], also for the decoder and the skip connection.
    pub(super) fn dtype(&self) -> Result<DType> {
        let dtype = self.encoder.dtype()?;
        require_dtype("decoder.weight", &self.decoder.weight, dtype)?;
        require_dtype("decoder.bias", &self.decoder.bias, dtype)?;
        if let Some(skip) = self.skip {
            require_dtype("skip", skip, dtype)?;
        }
        Ok(dtype)
    }

    /// Checks and flattens an input activation, casting it to the parameter dtype.
    pub(super) fn rows(&self, input: Tensor<B, 3>) -> Result<(TokenGrid, Tensor<B, 2>)> {
        TokenGrid::flatten("dictionary.input", input, self.input_width(), self.dtype()?)
    }

    /// Normalizes rows and subtracts the decoder bias where the policy asks for it.
    fn prepare(&self, rows: Tensor<B, 2>) -> (Tensor<B, 2>, RowScale<B>) {
        let (rows, scale) = normalize_rows(rows, self.policy);
        let rows = if self.policy.subtract_decoder_bias {
            rows - self.decoder.bias.val().unsqueeze::<2>()
        } else {
            rows
        };
        (rows, scale)
    }

    /// Statistics that map this input's reconstructions back to activation space.
    pub(super) fn scale(&self, rows: Tensor<B, 2>) -> RowScale<B> {
        normalize_rows(rows, self.policy).1
    }

    /// Pre-activations of rows, `[n, F]`.
    pub(super) fn pre_activations(&self, rows: Tensor<B, 2>) -> Tensor<B, 2> {
        self.encoder.pre_activations(self.prepare(rows).0)
    }

    /// Applies `evaluate` to bounded chunks of rows and joins the results.
    ///
    /// `evaluate` receives the position of the chunk's first row and the chunk.
    fn chunked(
        &self,
        rows: Tensor<B, 2>,
        mut evaluate: impl FnMut(usize, Tensor<B, 2>) -> Result<Tensor<B, 2>>,
    ) -> Result<Tensor<B, 2>> {
        let [count, width] = rows.dims();
        let chunks = chunk_ranges(count, rows_per_chunk(self.features(), CHUNK_ELEMENTS));
        if chunks.len() == 1 {
            return evaluate(0, rows);
        }
        chunks
            .into_iter()
            .map(|range| evaluate(range.start, rows.clone().slice([range, 0..width])))
            .collect::<Result<Vec<_>>>()
            .map(concatenate)
    }

    /// Dense features of rows, `[n, F]`.
    pub(super) fn encode(&self, rows: Tensor<B, 2>) -> Result<Tensor<B, 2>> {
        self.chunked(rows, |first, rows| {
            Ok(self
                .encoder
                .encode(self.prepare(rows).0, first)?
                .into_dense(self.features()))
        })
    }

    /// Output of rows with edited features, `[n, output]`, without keeping the features.
    pub(super) fn predict(
        &self,
        rows: Tensor<B, 2>,
        edits: &ResolvedEdits,
    ) -> Result<Tensor<B, 2>> {
        self.chunked(rows, |first, rows| {
            let (_, output) = self.evaluate(first, rows, edits)?;
            Ok(output)
        })
    }

    /// Dense features and output of rows, computed from one encoder pass.
    pub(super) fn encode_and_predict(
        &self,
        rows: Tensor<B, 2>,
    ) -> Result<(Tensor<B, 2>, Tensor<B, 2>)> {
        let mut features = Vec::new();
        let output = self.chunked(rows, |first, rows| {
            let (selected, output) = self.evaluate(first, rows, &ResolvedEdits::default())?;
            features.push(selected.into_dense(self.features()));
            Ok(output)
        })?;
        Ok((concatenate(features), output))
    }

    /// Features and output of one chunk of rows, of which `first` is the position of the first.
    fn evaluate(
        &self,
        first: usize,
        rows: Tensor<B, 2>,
        edits: &ResolvedEdits,
    ) -> Result<(RowFeatures<B>, Tensor<B, 2>)> {
        let raw = self.skip.map(|_| rows.clone());
        let (prepared, scale) = self.prepare(rows);
        let features = self.encoder.encode(prepared, first)?;
        let mut combined = combine(&features, self.decoder.weight.val());
        if !edits.is_empty() {
            combined =
                combined + self.edit_directions(features.columns(&edits.features)?, edits)?;
        }
        Ok((features, self.finish(combined, Some(&scale), raw)))
    }

    /// Decodes given dense features `[n, F]`; `rows` supplies the raw input of a skip connection.
    pub(super) fn decode(
        &self,
        features: Tensor<B, 2>,
        scale: Option<&RowScale<B>>,
        rows: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 2> {
        let combined = features.matmul(self.decoder.weight.val());
        self.finish(combined, scale, rows)
    }

    /// [`Self::decode`] with the decoder's parameters held constant.
    ///
    /// Gradients reach the features and the raw input, not `W_dec`, `b_dec`,
    /// or `W_skip`.
    pub(super) fn decode_frozen(
        &self,
        features: Tensor<B, 2>,
        scale: &RowScale<B>,
        rows: Tensor<B, 2>,
    ) -> Tensor<B, 2> {
        let output = features.matmul(self.decoder.weight.val().detach())
            + self.decoder.bias.val().detach().unsqueeze::<2>();
        let output = if self.reconstructs_input {
            scale.denormalize(output)
        } else {
            output
        };
        match self.skip {
            Some(skip) => output + rows.matmul(skip.val().detach()),
            None => output,
        }
    }

    /// Checks a target activation against the input's extents and flattens it.
    pub(super) fn target_rows(
        &self,
        target: Tensor<B, 3>,
        grid: TokenGrid,
    ) -> Result<Tensor<B, 2>> {
        let [_, output] = self.decoder.weight.lazy_shape().dims();
        let (target_grid, rows) =
            TokenGrid::flatten("dictionary.target", target, output, self.dtype()?)?;
        if target_grid != grid {
            return Err(Error::shape(
                "dictionary.target",
                format!("[{}, {}, {output}]", grid.batch, grid.tokens),
                format!("[{}, {}, {output}]", target_grid.batch, target_grid.tokens),
            ));
        }
        Ok(rows)
    }

    /// Adds the bias, rescales a reconstruction, and adds the skip term.
    ///
    /// A transcoder ignores `scale`: its output is at another point.
    pub(super) fn finish(
        &self,
        combined: Tensor<B, 2>,
        scale: Option<&RowScale<B>>,
        rows: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 2> {
        let output = self.decoder.add_bias(combined);
        let output = match scale {
            Some(scale) if self.reconstructs_input => scale.denormalize(output),
            _ => output,
        };
        match (rows, self.skip) {
            (Some(rows), Some(skip)) => output + rows.matmul(skip.val()),
            _ => output,
        }
    }

    /// `((s − 1) f + o) · d` summed over the edited features, in normalized output space.
    fn edit_directions(
        &self,
        activations: Tensor<B, 2>,
        edits: &ResolvedEdits,
    ) -> Result<Tensor<B, 2>> {
        let directions = edits.select_rows(self.decoder.weight.val())?;
        Ok(edits.changes(activations).matmul(directions))
    }

    /// Features `wanted` of rows, `[n, wanted]`.
    pub(super) fn read(&self, rows: Tensor<B, 2>, wanted: &[usize]) -> Result<Tensor<B, 2>> {
        check_features(wanted, self.features())?;
        let evaluate = |first, rows| {
            self.encoder
                .encode_columns(self.prepare(rows).0, wanted, first)
        };
        if self.encoder.activation().ranks_features() {
            self.chunked(rows, evaluate)
        } else {
            evaluate(0, rows)
        }
    }

    /// Change of the output caused by edits, `[n, output]`, in activation space.
    ///
    /// Costs `O(n · edited · (d_in + d_out))` for rules that do not rank features.
    pub(super) fn edit_effect(
        &self,
        rows: Tensor<B, 2>,
        edits: &[FeatureEdit],
    ) -> Result<Tensor<B, 2>> {
        let edits = ResolvedEdits::new(edits, self.features())?;
        let [count, _] = rows.dims();
        if edits.is_empty() {
            let [_, output] = self.decoder.weight.lazy_shape().dims();
            let options = (&rows.device(), rows.dtype());
            return Ok(Tensor::zeros([count, output], options));
        }
        let scale = self.reconstructs_input.then(|| self.scale(rows.clone()));
        let activations = self.read(rows, &edits.features)?;
        let change = self.edit_directions(activations, &edits)?;
        Ok(match scale {
            Some(scale) => scale.rescale(change),
            None => change,
        })
    }

    /// Active features of every token, on the host.
    ///
    /// Tokens excluded by `mask` are zeroed before encoding and have no entries.
    pub(super) fn encode_sparse(
        &self,
        input: Tensor<B, 3>,
        mask: Option<&TokenMask<B>>,
    ) -> Result<SparseFeatures> {
        let (grid, rows) = self.rows(input)?;
        let included = read_included(mask, grid)?;
        let rows = zero_excluded_rows(rows, mask, grid)?;
        let [count, width] = rows.dims();
        let features = self.features();
        let mut sparse =
            SparseFeatures::with_capacity([grid.batch, grid.tokens, features], included);
        for range in chunk_ranges(count, rows_per_chunk(features, CHUNK_ELEMENTS)) {
            let first = range.start;
            let chunk = rows.clone().slice([range, 0..width]).detach();
            match self.encoder.encode(self.prepare(chunk).0, first)? {
                RowFeatures::Dense(values) => {
                    let data = read(values)?;
                    let mut values = data.iter::<f64>();
                    for _ in 0..data.shape.dims::<2>()[0] {
                        sparse.push_dense_row(values.by_ref().take(features));
                    }
                }
                RowFeatures::Selected(selection) => {
                    let [tokens, kept] = selection.values.dims();
                    let indices = read_indices(selection.indices)?;
                    let values = read(selection.values)?;
                    let mut pairs = indices.into_iter().zip(values.iter::<f64>());
                    for _ in 0..tokens {
                        sparse.push_selected_row(pairs.by_ref().take(kept));
                    }
                }
            }
        }
        Ok(sparse)
    }

    /// Selects and keeps the batch-wide largest features for BatchTopK training.
    ///
    /// Returns dense features `[n, F]` and the smallest kept value.
    pub(super) fn encode_batch(
        &self,
        rows: Tensor<B, 2>,
        k: usize,
        mask: Option<&TokenMask<B>>,
        grid: TokenGrid,
    ) -> Result<(Tensor<B, 2>, Option<Tensor<B, 1>>)> {
        let included = read_included(mask, grid)?
            .into_iter()
            .filter(|included| *included)
            .count();
        let pre_activations = zero_excluded_rows(self.pre_activations(rows), mask, grid)?;
        batch_top_k(pre_activations, k.saturating_mul(included))
    }
}

/// Reads feature indices, which the encoder itself produced.
fn read_indices<B: Backend>(indices: Tensor<B, 2, burn::tensor::Int>) -> Result<Vec<usize>> {
    let data = indices.try_into_data().map_err(|error| {
        Error::BackendCapability(format!("failed to read feature indices: {error}"))
    })?;
    data.iter::<i64>()
        .map(|index| {
            usize::try_from(index).map_err(|_| {
                Error::BackendCapability(format!(
                    "the backend returned the negative feature index {index}"
                ))
            })
        })
        .collect()
}
