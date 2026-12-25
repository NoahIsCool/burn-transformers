//! Adapter scales that differ between the rows of one batch.
//!
//! One forward pass can serve requests that use different adapters. Adapter `a`
//! then has a weight `w_{a,b}` for every batch row `b`, and the projection computes
//!
//! `y_b = x_b W + b + Σ_a s_a g_a w_{a,b} (x_b D_a) U_a`.
//!
//! [`RowWeights`] stores the products `s_a g_a w_{a,b}` of one adapter, so a call
//! multiplies the narrow `[.., r]` intermediate once, exactly as a scale shared by
//! all rows would. A row of weight one therefore gets the same numbers as in a
//! batch of its own, and an adapter whose weight is zero in every row costs
//! nothing.
//!
//! # Precision
//!
//! No weight is rounded to half precision, just as a scale shared by all rows is
//! not. The products `s_a g_a w_{a,b}` are kept in the activation dtype if it holds
//! all of them exactly. They are also kept in F32, where half-precision activations
//! are multiplied otherwise, and for expert routers, which run in F32 whatever the
//! model's dtype. Both are uploaded once per change, not per call, and not at all for
//! an adapter that no row uses.
//!
//! # Rows do not affect each other
//!
//! The down-projection `x D` runs for every row, also for rows of weight zero. In
//! F16 it can overflow for a row that has very large activations, and infinity times
//! zero is not a number, which would spoil a request that does not even use the
//! adapter. Entries of unused rows are therefore set to zero after the product in
//! F16. The other dtypes reach 3.4e38 and need no such step.
//!
//! # Which row is which
//!
//! A projection usually sees `[batch, .., width]` activations, whose leading axis
//! is the batch. Expert dispatch and packed batches evaluate `[tokens, width]`
//! matrices that mix tokens of several rows, and a mixer may evaluate only some
//! rows. The extents of those axes can coincide by accident, so nothing is
//! guessed: weights per batch row refuse a two-dimensional input, and code that
//! regroups its input passes a [`RowMap`], which names the batch row of every
//! entry. [`row_view`] turns a module into a view for those entries. Views clone
//! parameter handles, not parameters, and are made only when some adapter really
//! has weights per row.

use std::{borrow::Cow, sync::Arc};

use burn::{
    module::{Module, ModuleVisitor, Param},
    tensor::{
        Bool, DType, Int, Tensor, TensorData,
        backend::{AutodiffBackend, Backend},
    },
};

use super::{
    Projection,
    low_rank::{stays_exact, stays_finite},
};
use crate::{
    Error, Result,
    feed_forward::{DenseFeedForward, GatedFeedForward},
    layout,
    mamba2::Mamba2,
};

/// What one entry along the leading axis of a projection's input stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowUnit {
    /// A whole sequence of the batch: activations are `[batch, .., width]`.
    Sequence,
    /// One token of a flattened or gathered list: activations are `[tokens, width]`.
    Token,
}

/// Extent and meaning of the leading axis of a projection's input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InputRows {
    /// Number of entries.
    pub(crate) count: usize,
    /// What each entry stands for.
    pub(crate) unit: RowUnit,
}

impl InputRows {
    /// Reads the leading axis of activations whose last axis is the width.
    ///
    /// Three or more axes start with the batch. A matrix is a list of tokens, and
    /// a single vector is one token.
    pub(crate) fn of(shape: &[usize]) -> Self {
        match shape {
            [batch, _, _, ..] => Self {
                count: *batch,
                unit: RowUnit::Sequence,
            },
            [tokens, _] => Self {
                count: *tokens,
                unit: RowUnit::Token,
            },
            _ => Self {
                count: 1,
                unit: RowUnit::Token,
            },
        }
    }
}

/// Batch row of every entry of a regrouped input.
#[derive(Clone, Debug)]
pub(crate) struct RowMap<B: Backend> {
    /// Batch row of each entry, `[entries]`, every value below `batch`.
    rows: Tensor<B, 1, Int>,
    /// Number of rows of the batch that the entries come from.
    batch: usize,
    /// What each entry of the regrouped input stands for.
    unit: RowUnit,
}

impl<B: Backend> RowMap<B> {
    /// Describes a sub-batch made of the sequences `rows` of a `batch`-row batch.
    pub(crate) const fn sequences(rows: Tensor<B, 1, Int>, batch: usize) -> Self {
        Self {
            rows,
            batch,
            unit: RowUnit::Sequence,
        }
    }

    /// Describes the `[batch · sequence]` tokens of a batch flattened row by row.
    pub(crate) fn flattened([batch, sequence]: [usize; 2], device: &B::Device) -> Self {
        let rows = Tensor::<B, 1, Int>::arange(0..batch as i64, device);
        let rows = layout::insert_axis::<_, 1, 2, _>(rows, 1)
            .expand([batch, sequence])
            .reshape([batch * sequence]);
        Self {
            rows,
            batch,
            unit: RowUnit::Token,
        }
    }

    /// Describes tokens packed row after row, `counts[b]` of them from row `b`.
    pub(crate) fn packed(counts: &[usize], device: &B::Device) -> Self {
        let rows: Vec<i64> = counts
            .iter()
            .enumerate()
            .flat_map(|(row, &count)| core::iter::repeat_n(row as i64, count))
            .collect();
        let entries = rows.len();
        Self {
            rows: Tensor::from_data(TensorData::new(rows, [entries]), device),
            batch: counts.len(),
            unit: RowUnit::Token,
        }
    }

    /// Describes the sub-list made of `entries`, given as positions in this one.
    pub(crate) fn select(&self, entries: Tensor<B, 1, Int>) -> Self {
        Self {
            rows: self.rows.clone().select(0, entries),
            ..*self
        }
    }
}

/// Weights of one adapter for the rows of a batch, multiplied by its own scale.
///
/// Cloning shares the uploaded values, so projections whose adapters have the same
/// multiplier need one upload together.
#[derive(Clone, Debug)]
pub(crate) struct RowWeights<B: Backend> {
    /// The weights `w_b` as they were given, one per batch row.
    weights: Arc<[f64]>,
    /// The product `s · g` that the uploaded values include.
    multiplier: f64,
    /// Uploaded products with the weights; `None` if every weight is zero.
    products: Option<Products<B>>,
    /// Batch row of every entry of a regrouped input; `None` for the batch itself.
    map: Option<RowMap<B>>,
}

/// Device copies of `s · g · w_b` for every batch row `b`.
#[derive(Clone, Debug)]
struct Products<B: Backend> {
    /// The products in the activation dtype, `[batch]`, if none is rounded by it.
    exact: Option<Tensor<B, 1>>,
    /// The products in F32, `[batch]`.
    single: Tensor<B, 1>,
    /// Marks rows of weight zero, `[batch]`; only for F16 batches that have some.
    unused: Option<Tensor<B, 1, Bool>>,
}

impl<B: Backend> Products<B> {
    /// Uploads `multiplier · weights`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a product beyond the range of a dtype.
    fn new(weights: &[f64], multiplier: f64, dtype: DType, device: &B::Device) -> Result<Self> {
        let rows = weights.len();
        let products: Vec<f64> = weights.iter().map(|weight| weight * multiplier).collect();
        let overflow = products.iter().position(|&product| {
            !stays_finite(product, dtype) || !stays_finite(product, DType::F32)
        });
        if let Some(row) = overflow {
            return Err(Error::configuration(
                "adapter.rows",
                format!(
                    "the weight {} of row {row} times the scale {multiplier} overflows {dtype:?}",
                    weights[row]
                ),
            ));
        }
        let upload = |dtype| {
            Tensor::from_data(
                TensorData::new(products.clone(), [rows]).convert_dtype(dtype),
                (device, dtype),
            )
        };
        let single = upload(DType::F32);
        let exact = products.iter().all(|&product| stays_exact(product, dtype));
        let unused: Vec<bool> = weights.iter().map(|&weight| weight == 0.0).collect();
        Ok(Self {
            exact: match dtype {
                DType::F32 => Some(single.clone()),
                _ => exact.then(|| upload(dtype)),
            },
            single,
            unused: (dtype == DType::F16 && unused.contains(&true))
                .then(|| Tensor::from_data(TensorData::new(unused, [rows]), device)),
        })
    }

    /// Returns the products for activations of `dtype`: in that dtype if it is the one
    /// they were uploaded for and holds them, and otherwise in F32.
    fn for_activations(&self, dtype: DType) -> Tensor<B, 1> {
        self.exact
            .as_ref()
            .filter(|exact| exact.dtype() == dtype)
            .unwrap_or(&self.single)
            .clone()
    }

    /// Copies the products to `device`.
    fn to_device(&self, device: &B::Device) -> Self {
        Self {
            exact: self
                .exact
                .as_ref()
                .map(|exact| exact.clone().to_device(device)),
            single: self.single.clone().to_device(device),
            unused: self
                .unused
                .as_ref()
                .map(|unused| unused.clone().to_device(device)),
        }
    }
}

impl<B: Backend> RowWeights<B> {
    /// Uploads `multiplier · weights`, one weight per batch row.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for an empty list and for a weight that is
    /// not finite, by itself or after its product with `multiplier` is rounded.
    pub(crate) fn new(
        weights: impl Into<Arc<[f64]>>,
        multiplier: f64,
        dtype: DType,
        device: &B::Device,
    ) -> Result<Self> {
        let weights = weights.into();
        if weights.is_empty() {
            return Err(Error::configuration(
                "adapter.rows",
                "a batch needs at least one row",
            ));
        }
        if let Some(row) = weights.iter().position(|weight| !weight.is_finite()) {
            return Err(Error::configuration(
                "adapter.rows",
                format!(
                    "the weight of row {row} must be finite, found {}",
                    weights[row]
                ),
            ));
        }
        let active = weights.iter().any(|&weight| weight != 0.0);
        Ok(Self {
            products: active
                .then(|| Products::new(&weights, multiplier, dtype, device))
                .transpose()?,
            map: None,
            weights,
            multiplier,
        })
    }

    /// Returns the weight of every batch row as it was given.
    pub(crate) fn weights(&self) -> &Arc<[f64]> {
        &self.weights
    }

    /// Returns whether some row uses the adapter.
    pub(crate) const fn is_active(&self) -> bool {
        self.products.is_some()
    }

    /// Requires the weights to describe exactly the entries of a projection's input.
    ///
    /// `multiplier` is the adapter's present `s · g`.
    ///
    /// # Errors
    ///
    /// Returns an error naming `adapter` when the input has another number of
    /// rows, when it is a list of tokens whose rows are unknown, or when the
    /// adapter's scale changed after the weights were set.
    pub(crate) fn check(&self, adapter: &str, multiplier: f64, input: InputRows) -> Result<()> {
        let field = || format!("adapter.{adapter}.rows");
        if multiplier != self.multiplier {
            return Err(Error::configuration(
                field(),
                format!(
                    "the scales per row were set for the multiplier {}, which is now {multiplier}; set them again",
                    self.multiplier
                ),
            ));
        }
        let (unit, count) = match &self.map {
            None => (RowUnit::Sequence, self.weights.len()),
            Some(map) => (map.unit, map.rows.dims()[0]),
        };
        match (unit, input.unit) {
            (RowUnit::Sequence, RowUnit::Token) => Err(Error::configuration(
                field(),
                "scales per batch row need `[batch, .., width]` activations; this projection got a `[tokens, width]` matrix, which does not say which row a token belongs to",
            )),
            (RowUnit::Token, RowUnit::Sequence) => Err(Error::configuration(
                field(),
                "scales per token need a `[tokens, width]` matrix, found activations with a batch axis",
            )),
            _ if count != input.count => Err(Error::shape(
                field(),
                format!("scales for the {} rows of this call", input.count),
                format!("{count} rows"),
            )),
            _ => Ok(()),
        }
    }

    /// Multiplies every entry of `inner`'s leading axis by its row's weight and rounds
    /// the product once to the dtype of `inner`.
    ///
    /// The leading extent of `inner` is the number of entries accepted by
    /// [`Self::check`], or a multiple of it when each entry spans several
    /// consecutive rows of `inner`.
    pub(crate) fn scale<const D: usize>(&self, inner: Tensor<B, D>) -> Tensor<B, D> {
        let (shape, dtype) = (inner.dims(), inner.dtype());
        // Burn 0.21 cannot run an operation over no elements on CUDA.
        if shape.contains(&0) {
            return inner;
        }
        let Some(products) = &self.products else {
            return inner.zeros_like();
        };
        let mut values = products.for_activations(dtype);
        let mut unused = products.unused.clone().filter(|_| dtype == DType::F16);
        if let Some(map) = &self.map {
            values = values.select(0, map.rows.clone());
            unused = unused.map(|unused| unused.select(0, map.rows.clone()));
        }
        let entries = values.dims()[0];
        let width = shape.iter().product::<usize>() / entries;
        let inner = layout::reshape(inner, [entries, width]).cast(values.dtype());
        let mut scaled = (inner * layout::insert_axis::<_, 1, 2, _>(values, 1)).cast(dtype);
        if let Some(unused) = unused {
            let unused = layout::insert_axis::<_, 1, 2, _>(unused, 1).expand([entries, width]);
            scaled = scaled.mask_fill(unused, 0.0);
        }
        // One number per entry is a column, whose rows CUDA pads.
        layout::reshape(scaled, shape)
    }

    /// Returns the weights for an input regrouped according to `map`.
    ///
    /// # Errors
    ///
    /// Returns an error naming `adapter` when `map` describes a batch of another
    /// size.
    pub(crate) fn for_rows(&self, adapter: &str, map: &RowMap<B>) -> Result<Self> {
        if map.batch != self.weights.len() {
            return Err(Error::shape(
                format!("adapter.{adapter}.rows"),
                format!("scales for the {} rows of this call", map.batch),
                format!("{} rows", self.weights.len()),
            ));
        }
        Ok(Self {
            map: Some(map.clone()),
            ..self.clone()
        })
    }

    /// Copies the uploaded values to `device`.
    pub(crate) fn to_device(&self, device: &B::Device) -> Self {
        Self {
            weights: Arc::clone(&self.weights),
            multiplier: self.multiplier,
            products: self
                .products
                .as_ref()
                .map(|products| products.to_device(device)),
            map: self.map.as_ref().map(|map| RowMap {
                rows: map.rows.clone().to_device(device),
                ..*map
            }),
        }
    }
}

impl<B: AutodiffBackend> RowWeights<B> {
    /// Returns the weights on the backend without gradient tracking.
    pub(crate) fn valid(&self) -> RowWeights<B::InnerBackend> {
        RowWeights {
            weights: Arc::clone(&self.weights),
            multiplier: self.multiplier,
            products: self.products.as_ref().map(|products| Products {
                exact: products.exact.clone().map(Tensor::inner),
                single: products.single.clone().inner(),
                unused: products.unused.clone().map(Tensor::inner),
            }),
            map: self.map.as_ref().map(|map| RowMap {
                rows: map.rows.clone().inner(),
                batch: map.batch,
                unit: map.unit,
            }),
        }
    }

    /// Lifts weights from the backend without gradient tracking; they stay constants.
    pub(crate) fn from_inner(weights: RowWeights<B::InnerBackend>) -> Self {
        Self {
            weights: weights.weights,
            multiplier: weights.multiplier,
            products: weights.products.map(|products| Products {
                exact: products.exact.map(Tensor::from_inner),
                single: Tensor::from_inner(products.single),
                unused: products.unused.map(Tensor::from_inner),
            }),
            map: weights.map.map(|map| RowMap {
                rows: Tensor::from_inner(map.rows),
                batch: map.batch,
                unit: map.unit,
            }),
        }
    }
}

/// Modules whose adapters may weigh the rows of a batch differently.
///
/// Implemented by everything that evaluates regrouped inputs: experts, shared
/// experts, and the projections beside them.
pub(crate) trait RowScaled<B: Backend>: Clone {
    /// Returns whether some active adapter has weights per row.
    fn has_row_weights(&self) -> bool;

    /// Returns a view of this module for an input regrouped according to `rows`.
    ///
    /// # Errors
    ///
    /// Returns an error naming the adapter whose weights describe a batch of
    /// another size.
    fn for_rows(&self, rows: &RowMap<B>) -> Result<Self>;
}

/// Returns `module` for an input regrouped according to `rows`.
///
/// The module is borrowed unchanged unless some adapter weighs rows differently.
/// Without a map the input is taken to be the batch itself.
///
/// # Errors
///
/// Returns the errors of [`RowScaled::for_rows`].
pub(crate) fn row_view<'a, B: Backend, M: RowScaled<B>>(
    module: &'a M,
    rows: Option<&RowMap<B>>,
) -> Result<Cow<'a, M>> {
    match rows.filter(|_| module.has_row_weights()) {
        Some(rows) => Ok(Cow::Owned(module.for_rows(rows)?)),
        None => Ok(Cow::Borrowed(module)),
    }
}

/// Returns the batch row of every token of a flattened `[batch, sequence]` input.
///
/// `None`, without any tensor operation, unless some of `modules` needs it.
pub(crate) fn flattened_rows<'a, B: Backend, M: RowScaled<B> + 'a>(
    modules: impl IntoIterator<Item = &'a M>,
    shape: [usize; 2],
    device: &B::Device,
) -> Option<RowMap<B>> {
    modules
        .into_iter()
        .any(M::has_row_weights)
        .then(|| RowMap::flattened(shape, device))
}

/// Draws the values of lazy parameters, so that clones share them.
///
/// Cloning a parameter that was never read keeps it lazy, and the clone would draw
/// other random values than the original.
struct Materialize;

impl<B: Backend> ModuleVisitor<B> for Materialize {
    /// Reads the parameter once.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        let _ = param.val();
    }
}

/// Clones the parameter handles of `module` after drawing the values of lazy ones.
fn sharing_clone<B: Backend, M: Module<B>>(module: &M) -> M {
    module.visit(&mut Materialize);
    module.clone()
}

impl<B: Backend> RowScaled<B> for Projection<B> {
    /// Looks at the attached adapters only.
    fn has_row_weights(&self) -> bool {
        self.adapters
            .iter()
            .any(|adapter| adapter.is_active() && adapter.rows.is_some())
    }

    /// Clones the parameter handles and maps the weights of every adapter.
    fn for_rows(&self, rows: &RowMap<B>) -> Result<Self> {
        let mut view = sharing_clone(self);
        for adapter in &mut view.adapters {
            if let Some(weights) = &adapter.rows {
                adapter.rows = Some(weights.for_rows(&adapter.name, rows)?);
            }
        }
        Ok(view)
    }
}

impl<B: Backend, M: RowScaled<B>> RowScaled<B> for Option<M> {
    /// An absent module has no adapters.
    fn has_row_weights(&self) -> bool {
        self.as_ref().is_some_and(M::has_row_weights)
    }

    /// Maps the module if there is one.
    fn for_rows(&self, rows: &RowMap<B>) -> Result<Self> {
        self.as_ref()
            .map(|module| module.for_rows(rows))
            .transpose()
    }
}

impl<B: Backend> RowScaled<B> for GatedFeedForward<B> {
    /// Looks at the three projections.
    fn has_row_weights(&self) -> bool {
        [&self.gate_proj, &self.up_proj, &self.down_proj]
            .into_iter()
            .any(RowScaled::has_row_weights)
    }

    /// Maps the three projections.
    fn for_rows(&self, rows: &RowMap<B>) -> Result<Self> {
        Ok(Self {
            gate_proj: self.gate_proj.for_rows(rows)?,
            up_proj: self.up_proj.for_rows(rows)?,
            down_proj: self.down_proj.for_rows(rows)?,
            activation: self.activation,
        })
    }
}

impl<B: Backend> RowScaled<B> for DenseFeedForward<B> {
    /// Looks at the two projections.
    fn has_row_weights(&self) -> bool {
        self.up_proj.has_row_weights() || self.down_proj.has_row_weights()
    }

    /// Maps the two projections.
    fn for_rows(&self, rows: &RowMap<B>) -> Result<Self> {
        Ok(Self {
            up_proj: self.up_proj.for_rows(rows)?,
            down_proj: self.down_proj.for_rows(rows)?,
            activation: self.activation,
        })
    }
}

impl<B: Backend> RowScaled<B> for Mamba2<B> {
    /// Looks at the input and output projections.
    fn has_row_weights(&self) -> bool {
        self.in_proj.has_row_weights() || self.out_proj.has_row_weights()
    }

    /// Maps the input and output projections; everything else is shared.
    fn for_rows(&self, rows: &RowMap<B>) -> Result<Self> {
        let mut view = sharing_clone(self);
        view.in_proj = self.in_proj.for_rows(rows)?;
        view.out_proj = self.out_proj.for_rows(rows)?;
        Ok(view)
    }
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
