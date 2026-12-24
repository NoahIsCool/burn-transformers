//! Decoder half of a dictionary: directions, bias, and memory-bounded products.
//!
//! `ŷ = f W_dec + b_dec` with `f: [n, F]`, `W_dec: [F, d_out]`, `b_dec: [d_out]`.
//! Row `j` of `W_dec` is the vector that feature `j` adds per unit of activation.
//!
//! When at most `k` features of a token are active and their positions are
//! known, the product needs only `n·k·d_out` instead of `n·F·d_out`
//! multiplications: [`combine_selected`] gathers the `k` rows of each token.
//! The gathered rows are a temporary of `n·k·d_out` elements, so tokens are
//! processed in chunks of bounded size. Both forms give the same sums up to
//! floating-point order.

use burn::{
    module::{Module, Param},
    tensor::{IndexingUpdateOp, Tensor, backend::Backend},
};

use crate::Result;

use super::{
    activation::{Selection, indices_tensor},
    encoder::RowFeatures,
    features::SparseFeatures,
    input::{root_mean, wide_dtype},
    select::{CHUNK_ELEMENTS, chunk_ranges, rows_per_chunk},
};

/// Largest temporary of gathered decoder rows, in elements (64 MiB in F32).
const GATHERED_ELEMENTS: usize = CHUNK_ELEMENTS / 4;

/// Decoder directions and bias.
#[derive(Module, Debug)]
pub struct FeatureDecoder<B: Backend> {
    /// `W_dec`, `[features, output]`.
    pub weight: Param<Tensor<B, 2>>,
    /// `b_dec`, `[output]`.
    pub bias: Param<Tensor<B, 1>>,
}

impl<B: Backend> FeatureDecoder<B> {
    /// `Σ_active f_j d_j` per token from host features, `[batch · token, d_out]`.
    ///
    /// Each chunk gathers the decoder row of every active entry and adds it to
    /// its token, a temporary of `active · d_out` elements.
    pub(super) fn combine_sparse(&self, features: &SparseFeatures) -> Result<Tensor<B, 2>> {
        let weight = self.weight.val();
        let device = weight.device();
        let [_, output] = weight.dims();
        let [batch, tokens, _] = features.shape();
        let mut combined = Tensor::zeros([batch * tokens, output], (&device, weight.dtype()));
        let per_chunk = rows_per_chunk(output, GATHERED_ELEMENTS);
        for range in chunk_ranges(features.active(), per_chunk) {
            let entries = features.upload::<B>(range, &device, weight.dtype())?;
            let [count] = entries.values.dims();
            let contributions =
                weight.clone().select(0, entries.features) * entries.values.reshape([count, 1]);
            combined =
                combined.select_assign(0, entries.rows, contributions, IndexingUpdateOp::Add);
        }
        Ok(combined)
    }

    /// Decoder rows of selected features, `[selected, d_out]`.
    pub(super) fn directions(&self, wanted: &[usize]) -> Result<Tensor<B, 2>> {
        let weight = self.weight.val();
        let indices = indices_tensor(wanted.to_vec(), [wanted.len()], &weight.device())?;
        Ok(weight.select(0, indices))
    }

    /// Euclidean norm of every decoder row, `[features]`, computed in F32 for narrower dtypes.
    ///
    /// A zero row has norm zero and, unlike a plain square root, a zero
    /// gradient: transcoder decoders start at zero, and a norm-weighted
    /// penalty must not turn their first update into NaN.
    pub(super) fn norms(&self) -> Tensor<B, 1> {
        let weight = self.weight.val();
        let [features, _] = weight.dims();
        let dtype = weight.dtype();
        root_mean(weight.cast(wide_dtype(dtype)), 1.0, 0.0)
            .cast(dtype)
            .reshape([features])
    }

    /// Adds `b_dec` to rows `[n, d_out]`.
    pub(super) fn add_bias(&self, rows: Tensor<B, 2>) -> Tensor<B, 2> {
        rows + self.bias.val().unsqueeze::<2>()
    }
}

/// `f W` for features in either form and decoder rows `W: [F, output]`, `[n, output]`.
pub(super) fn combine<B: Backend>(features: &RowFeatures<B>, weight: Tensor<B, 2>) -> Tensor<B, 2> {
    match features {
        RowFeatures::Dense(values) => values.clone().matmul(weight),
        RowFeatures::Selected(selection) => combine_selected(selection, &weight),
    }
}

/// `Σ_i v_i W[idx_i]` per token from selected features, in chunks of tokens.
fn combine_selected<B: Backend>(selection: &Selection<B>, weight: &Tensor<B, 2>) -> Tensor<B, 2> {
    let [_, output] = weight.dims();
    let [tokens, kept] = selection.values.dims();
    let per_chunk = rows_per_chunk(kept * output, GATHERED_ELEMENTS);
    let chunks = chunk_ranges(tokens, per_chunk)
        .into_iter()
        .map(|range| {
            let rows = range.len();
            let indices = selection
                .indices
                .clone()
                .slice([range.clone(), 0..kept])
                .reshape([rows * kept]);
            let values = selection
                .values
                .clone()
                .slice([range, 0..kept])
                .reshape([rows, 1, kept]);
            let directions = weight
                .clone()
                .select(0, indices)
                .reshape([rows, kept, output]);
            values.matmul(directions).reshape([rows, output])
        })
        .collect::<Vec<_>>();
    concatenate(chunks)
}

/// Joins nonempty row chunks, avoiding a copy when there is only one.
pub(super) fn concatenate<B: Backend>(mut chunks: Vec<Tensor<B, 2>>) -> Tensor<B, 2> {
    match chunks.len() {
        1 => chunks.remove(0),
        _ => Tensor::cat(chunks, 0),
    }
}
