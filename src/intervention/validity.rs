//! Per-execution activation validity, independent of hook registrations.
//!
//! A point's Boolean indicator is broadcast over its declared tensor axes.
//! Applying it computes `where(valid, activation, 0)` while preserving shape,
//! dtype, and device. A hidden-state mask `[batch, token, 1]` can therefore suppress
//! all channels of a padded token before observation and after each edit. This
//! execution invariant is independent of whether any user callback is registered.

use std::cell::OnceCell;

use burn::tensor::{Bool, Tensor, backend::Backend};

use super::{Axis, Point, PointInfo, SourceAxes};
use crate::{Error, Result, layout};

/// A broadcastable validity mask for one exact activation point.
///
/// `true` denotes a real activation. Invalid elements are forced to zero before
/// captures or callbacks, and after every edit. This describes an execution
/// invariant such as padding; it does not register an action or request a tensor
/// that an optimized kernel would otherwise leave unmaterialized.
#[derive(Clone, Debug)]
pub struct PointValidity<B: Backend> {
    /// Exact point name and semantic axes to which the indicator applies.
    pub(super) point: PointInfo,
    /// Flattened Boolean indicator with `true` denoting a valid activation.
    valid: Tensor<B, 1, Bool>,
    /// Original broadcast dimensions restored when the activation is emitted.
    shape: Vec<usize>,
}

impl<B: Backend> PointValidity<B> {
    /// Associate a typed point with a positive, broadcastable boolean mask.
    ///
    /// Rank is checked here; broadcast extents and device are checked against the
    /// actual tensor when the model emits the point. For `[batch, token, channel]`
    /// activations, a `[batch, token, 1]` mask applies to every channel.
    pub fn new<const D: usize>(point: Point<D>, valid: Tensor<B, D, Bool>) -> Result<Self> {
        if D == 0 || valid.dims().contains(&0) {
            return Err(Error::configuration(
                &point.info().name,
                "activation validity must have positive rank and extents",
            ));
        }
        Ok(Self {
            point: point.info(),
            shape: valid.dims().to_vec(),
            valid: valid.flatten(0, D - 1),
        })
    }

    /// Zeros invalid elements after checking rank, broadcast extents, and device.
    ///
    /// The mask uses `true == valid`; inversion is confined to Burn's `mask_fill`
    /// boundary. Shape, floating dtype, and gradients of valid elements are preserved.
    pub(super) fn apply<const D: usize>(&self, tensor: Tensor<B, D>) -> Result<Tensor<B, D>> {
        let shape: [usize; D] = self.shape.clone().try_into().map_err(|_| {
            Error::configuration(
                &self.point.name,
                "activation validity rank differs from the emitted tensor",
            )
        })?;
        let actual = tensor.dims();
        if !crate::experiment::bounds::broadcasts_to(&shape, &actual) {
            return Err(Error::shape(
                &self.point.name,
                format!("validity broadcastable to {actual:?}"),
                format!("{shape:?}"),
            ));
        }
        if self.valid.device() != tensor.device() {
            return Err(Error::configuration(
                &self.point.name,
                "activation validity and emitted tensor must share a device",
            ));
        }
        let valid = layout::reshape(self.valid.clone(), shape);
        Ok(tensor.mask_fill(valid.expand(actual).bool_not(), 0.0))
    }
}

/// The real tokens of a padded batch, from which the validity of any point follows.
///
/// The axes of a point say everything: its token, query, and key positions are valid
/// where the token is real, and a score between two tokens where both are. All points
/// of one kind share one mask.
pub(crate) struct Padding<B: Backend> {
    /// Real tokens, `[batch, token]`.
    tokens: Tensor<B, 2, Bool>,
    /// Pairs of real tokens, `[batch * query * key]`, once a score or a pattern needs them.
    pairs: OnceCell<Tensor<B, 1, Bool>>,
}

impl<B: Backend> Padding<B> {
    /// Describes a batch by its real tokens, `true` in a nonempty `[batch, token]` mask.
    pub(crate) const fn new(tokens: Tensor<B, 2, Bool>) -> Self {
        Self {
            tokens,
            pairs: OnceCell::new(),
        }
    }

    /// Declares `point` valid where its tokens are real.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a point without token positions of this
    /// batch, such as one over the text that cross attention reads.
    pub(crate) fn validity(&self, point: PointInfo) -> Result<PointValidity<B>> {
        let position = |wanted: fn(&Axis) -> bool| point.axes.iter().position(wanted);
        let token = position(|axis| matches!(axis, Axis::Token | Axis::Query));
        let key = position(|axis| *axis == Axis::Key);
        if point.axes.first() != Some(&Axis::Batch)
            || token.or(key).is_none()
            || point.source != SourceAxes::None
        {
            return Err(Error::configuration(
                &point.name,
                "padding describes only points over the tokens of the batch",
            ));
        }
        let [batch, tokens] = self.tokens.dims();
        let mut shape = vec![1; point.rank()];
        shape[0] = batch;
        for dimension in token.into_iter().chain(key) {
            shape[dimension] = tokens;
        }
        let valid = if token.is_some() && key.is_some() {
            let pairs = self.pairs.get_or_init(|| {
                let queries: Tensor<B, 3, Bool> = layout::insert_axis(self.tokens.clone(), 2);
                let keys = layout::insert_axis(self.tokens.clone(), 1);
                queries.bool_and(keys).flatten(0, 2)
            });
            pairs.clone()
        } else {
            self.tokens.clone().flatten(0, 1)
        };
        Ok(PointValidity {
            point,
            valid,
            shape,
        })
    }
}
