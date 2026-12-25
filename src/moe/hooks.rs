//! What a sparse layer shows to hooks, and what it takes back from them.
//!
//! Routing works on flattened tokens and dispatch on rows grouped by expert.
//! [`MoeHooks`] puts every activation back into the layout of the pass, one entry per
//! token and slot, before an action sees it:
//!
//! | point | axes | value |
//! | --- | --- | --- |
//! | [`Layer::router_logits`] | `[batch, token, expert]` | the router's scores `z`, before softmax or sigmoid |
//! | [`Layer::expert_ids`] | `[batch, token, slot]` | the experts `e_j` it chose, best first |
//! | [`Layer::router_weights`] | `[batch, token, slot]` | their mixture weights `w_j` |
//! | [`Layer::expert_neurons`] | `[batch, token, slot, channel]` | `n_j`, which the output projection of `e_j` reads |
//! | [`Layer::expert_outputs`] | `[batch, token, slot, channel]` | `w_j (n_j W_out + b)` of expert `e_j` |
//!
//! The layer's routed output is the sum of the last one over the slots.
//!
//! # Cost
//!
//! The last two points hold one vector per token *and slot*. They are computed only in
//! a pass in which something needs them; otherwise dispatch keeps its bounded blocks.
//! Neither point needs another read from the device: the plan of the dispatch, which
//! is on the host anyway, tells where each row belongs.
//!
//! # Exactness and padding
//!
//! Rows move to their slots and back by gathers. A pass that only looks therefore
//! accumulates the very rows it would have accumulated anyway, in the same order, and
//! every bit of its output stays.
//!
//! A column of padding holds no token, so its IDs, neurons, and outputs read zero and take
//! no edit. The layer still runs experts for it, as it does without hooks; no token reads
//! what they add.

use burn::tensor::{Bool, DType, FloatDType, Int, Tensor, TensorData, backend::Backend};

use super::{
    RoutedRows, assignment,
    experts::ExpertBank,
    router::{RouteDecision, RouterConfig},
    slots::rows_of_assignments,
    weighted_expert_contribution,
};
use crate::{
    Error, Result,
    architecture::TokenMask,
    intervention::{Axis, Hooks, Layer, Point, PointInfo},
    operations,
    projection::rows::row_view,
};

/// Lists the points that a sparse layer emits, in emission order.
///
/// `shared` says whether other experts run for every token beside the routed ones. Only
/// such a layer has [`Layer::routed_output`] and [`Layer::shared_output`]; otherwise the
/// routed output is the output of the whole network.
pub(crate) fn sparse_points(layer: Layer, shared: bool) -> Vec<PointInfo> {
    let mut points = vec![
        layer.router_logits().info(),
        layer.expert_ids().info(),
        layer.router_weights().info(),
        layer.expert_neurons().info(),
        layer.expert_outputs().info(),
    ];
    if shared {
        points.extend([layer.routed_output().info(), layer.shared_output().info()]);
    }
    points
}

/// Lists [`sparse_points`] with the extents that the layer fixes.
///
/// `slots` of the `experts` run for each token and write vectors of `width` channels. The
/// router scores every expert. Their neurons have one number if no consumer changed some
/// of the experts. A layer without experts states nothing.
pub(crate) fn sized_sparse_points<B: Backend>(
    layer: Layer,
    shared: bool,
    experts: &impl ExpertBank<B>,
    slots: usize,
    width: usize,
) -> Vec<PointInfo> {
    let points = sparse_points(layer, shared);
    if experts.count() == 0 {
        return points;
    }
    let neurons = common_neurons(experts, width);
    let sized = |point: PointInfo| {
        let channels = if point == layer.expert_neurons().info() {
            neurons
        } else {
            Some(width)
        };
        let point = point
            .with_size(Axis::EXPERT, experts.count())
            .with_size(Axis::EXPERT_SLOT, slots);
        match channels {
            Some(channels) => point.with_size(Axis::Channel, channels),
            None => point,
        }
    };
    points.into_iter().map(sized).collect()
}

/// Returns how many neurons every expert has, or `None` if their numbers differ.
///
/// The experts write vectors of `width` channels, so their output matrices have `width`
/// elements per neuron. Counting elements draws no parameter. A weight that was not
/// loaded yet does not say which of its axes holds the neurons, because a checkpoint may
/// store it transposed.
fn common_neurons<B: Backend>(experts: &impl ExpertBank<B>, width: usize) -> Option<usize> {
    let neurons = |expert| {
        let weight = &experts.output_projection(expert).weight;
        weight.lazy_shape().num_elements().checked_div(width)
    };
    let first = neurons(0)?;
    (1..experts.count())
        .all(|expert| neurons(expert) == Some(first))
        .then_some(first)
}

/// Routes `[token, expert]` scores, showing them and the decision to the hooks, if any.
///
/// Returns the scores that were routed, after any edit, and the decision with the weights
/// after any edit. The points are [`Layer::router_logits`], [`Layer::expert_ids`], and
/// [`Layer::router_weights`].
///
/// # Errors
///
/// Returns the errors of [`RouterConfig::route`] and of [`Hooks::apply`].
pub(crate) fn route<B: Backend>(
    hooks: Option<&mut MoeHooks<'_, '_, B>>,
    router: &RouterConfig,
    logits: Tensor<B, 2>,
    bias: Option<Tensor<B, 1>>,
) -> Result<(Tensor<B, 2>, RouteDecision<B>)> {
    let Some(hooks) = hooks else {
        return Ok((logits.clone(), router.route(logits, bias)?));
    };
    let logits = hooks.emit(hooks.layer.router_logits(), logits)?;
    let mut decision = router.route(logits.clone(), bias)?;
    hooks.emit_ids(&decision.experts)?;
    decision.weights = hooks.emit(hooks.layer.router_weights(), decision.weights)?;
    Ok((logits, decision))
}

/// Shows the outputs of the routed and of the shared experts to the hooks, if any.
///
/// Both hold one vector per token of the pass along their last axis. Returns them after
/// any edit, for the caller to add. The points are [`Layer::routed_output`] and
/// [`Layer::shared_output`].
///
/// # Errors
///
/// Returns the errors of [`Hooks::apply`].
pub(crate) fn branches<B: Backend, const D: usize>(
    hooks: Option<&mut MoeHooks<'_, '_, B>>,
    routed: Tensor<B, D>,
    shared: Tensor<B, D>,
) -> Result<[Tensor<B, D>; 2]> {
    let Some(hooks) = hooks else {
        return Ok([routed, shared]);
    };
    Ok([
        hooks.emit(hooks.layer.routed_output(), routed)?,
        hooks.emit(hooks.layer.shared_output(), shared)?,
    ])
}

/// The hooks of one sparse layer, with the layout of the pass that runs it.
pub(crate) struct MoeHooks<'h, 'a, B: Backend> {
    /// Actions and added layers of the executing pass.
    hooks: &'h mut Hooks<'a, B>,
    /// Layer that names the points.
    layer: Layer,
    /// Rows and columns of the pass, `[batch, token]`.
    shape: [usize; 2],
    /// Columns that hold a token, `[batch, token]`; all of them without a mask.
    mask: Option<&'h TokenMask<B>>,
}

impl<'h, 'a, B: Backend> MoeHooks<'h, 'a, B> {
    /// Addresses the points of `layer` in a pass of `[batch, token]` columns.
    ///
    /// # Errors
    ///
    /// Returns a shape error for a mask of another shape.
    pub(crate) fn new(
        hooks: &'h mut Hooks<'a, B>,
        layer: Layer,
        shape: [usize; 2],
        mask: Option<&'h TokenMask<B>>,
    ) -> Result<Self> {
        if let Some(found) = mask.map(|mask| mask.as_tensor().dims())
            && found != shape
        {
            return Err(Error::shape(
                "moe.token_mask",
                format!("{shape:?}"),
                format!("{found:?}"),
            ));
        }
        Ok(Self {
            hooks,
            layer,
            shape,
            mask,
        })
    }

    /// Emits one vector per token and returns it in the shape that it came in.
    ///
    /// The channels are the last axis. The axes before it, together, run over the tokens
    /// of the pass.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Hooks::apply`].
    fn emit<const D: usize>(
        &mut self,
        point: Point<3>,
        vectors: Tensor<B, D>,
    ) -> Result<Tensor<B, D>> {
        let [batch, tokens] = self.shape;
        let shape = vectors.dims();
        let shown = vectors.reshape([batch, tokens, shape[D - 1]]);
        Ok(self.hooks.apply(point, shown)?.reshape(shape))
    }

    /// Emits the chosen experts, `[batch * token, slot]`, as F32 numbers.
    ///
    /// F32 represents every ID below `2^24` exactly.
    fn emit_ids(&mut self, experts: &Tensor<B, 2, Int>) -> Result<()> {
        let point = self.layer.expert_ids();
        let [batch, tokens] = self.shape;
        let shape = [batch, tokens, experts.dims()[1]];
        if !self.hooks.needs_point(point.info()) {
            return self
                .hooks
                .skip_point(point, shape, DType::F32, &experts.device());
        }
        let ids = experts.clone().reshape(shape).cast(FloatDType::F32);
        self.hooks.apply_read_only(
            point,
            hide(ids, self.padding(shape).as_ref()),
            "the router's scores decide which experts run; edit mlp.router_logits instead",
        )
    }

    /// Computes what every routed row adds to the output, if something looks into the experts.
    ///
    /// Returns the `[assignments, output]` contributions in dispatch order, after any
    /// edit. Returns `None` in a pass that needs neither neurons nor outputs, which
    /// dispatch then evaluates in its own bounded blocks.
    ///
    /// # Errors
    ///
    /// Returns the errors of the experts and of [`Hooks::apply_constrained`], and a shape
    /// error for a request of neurons that no common tensor can hold.
    pub(super) fn contributions(
        &mut self,
        experts: &impl ExpertBank<B>,
        rows: &RoutedRows<B>,
    ) -> Result<Option<Tensor<B, 2>>> {
        let points = [self.layer.expert_neurons(), self.layer.expert_outputs()];
        let dtypes = [rows.input.dtype(), rows.precision.accumulation_dtype];
        let [batch, tokens] = self.shape;
        let slots = rows.slots();
        let mut needed = [false; 2];
        for (index, width) in experts
            .output_projection(0)
            .weight
            .dims()
            .into_iter()
            .enumerate()
        {
            let point = points[index].clone();
            needed[index] = self.hooks.needs_point(point.info());
            if !needed[index] {
                let shape = [batch, tokens, slots, width];
                self.hooks
                    .skip_point(point, shape, dtypes[index], &rows.input.device())?;
            }
        }
        if needed == [false; 2] {
            return Ok(None);
        }
        let layout = SlotLayout::new([batch, tokens, slots], rows)?;
        let [neurons_point, outputs_point] = points;
        let outputs = if needed[0] {
            check_equal_neurons(experts)?;
            let neurons = rows.evaluate(experts, |expert, input, batch_rows| {
                experts.neurons(expert, input, batch_rows)
            })?;
            let neurons = self.emit_rows(neurons_point, neurons, &layout)?;
            rows.map_experts(experts, |expert, range, batch_rows| {
                let neurons = neurons.clone().slice([range]);
                let projection = row_view(experts.output_projection(expert), batch_rows)?;
                operations::linear(neurons, projection.as_ref())
            })?
        } else {
            rows.evaluate(experts, |expert, input, batch_rows| {
                experts.run(expert, input, batch_rows)
            })?
        };
        let weights = rows.weights.clone().select(0, rows.order.clone());
        let contributions =
            weighted_expert_contribution(outputs, weights.unsqueeze_dim(1), rows.precision);
        if needed[1] {
            return self
                .emit_rows(outputs_point, contributions, &layout)
                .map(Some);
        }
        Ok(Some(contributions))
    }

    /// Emits `[assignments, channel]` rows as `[batch, token, slot, channel]` and returns
    /// the rows to continue with.
    ///
    /// These are the given ones unless something may have changed them.
    fn emit_rows(
        &mut self,
        point: Point<4>,
        rows: Tensor<B, 2>,
        layout: &SlotLayout<B>,
    ) -> Result<Tensor<B, 2>> {
        let edited = self.hooks.is_edited(point.info());
        let computed = layout.slots(rows.clone());
        let padding = self.padding(computed.dims());
        let shown = self.hooks.apply_constrained(
            point,
            hide(computed.clone(), padding.as_ref()),
            |slots| Ok(hide(slots, padding.as_ref())),
        )?;
        if !edited {
            return Ok(rows);
        }
        Ok(layout.rows(match padding {
            Some(padding) => shown.mask_where(padding, computed),
            None => shown,
        }))
    }

    /// Marks the elements of a `[batch, token, ..]` activation that belong to padding.
    fn padding<const D: usize>(&self, shape: [usize; D]) -> Option<Tensor<B, D, Bool>> {
        let mask = self.mask?.as_tensor().clone();
        let mut columns = [1; D];
        columns[..2].copy_from_slice(&self.shape);
        Some(mask.bool_not().reshape(columns).expand(shape))
    }
}

/// Checks that the neurons of all experts fit into the slots of one tensor.
///
/// Dispatch itself does not care: a consumer may have made one expert wider or narrower,
/// for example by removing some of its neurons.
///
/// # Errors
///
/// Returns a shape error that names the first expert with another number of neurons.
fn check_equal_neurons<B: Backend>(experts: &impl ExpertBank<B>) -> Result<()> {
    let neurons = |expert| experts.output_projection(expert).weight.dims()[0];
    let expected = neurons(0);
    match (1..experts.count()).find(|&expert| neurons(expert) != expected) {
        None => Ok(()),
        Some(other) => Err(Error::shape(
            "moe.expert_neurons",
            "the same number of neurons in every expert",
            format!(
                "{expected} in expert 0, {} in expert {other}",
                neurons(other)
            ),
        )),
    }
}

/// Zeroes the marked elements.
fn hide<B: Backend, const D: usize>(
    tensor: Tensor<B, D>,
    padding: Option<&Tensor<B, D, Bool>>,
) -> Tensor<B, D> {
    match padding {
        Some(padding) => tensor.mask_fill(padding.clone(), 0.0),
        None => tensor,
    }
}

/// The way between rows grouped by expert and slots grouped by token.
struct SlotLayout<B: Backend> {
    /// `[batch, token, slot]`.
    shape: [usize; 3],
    /// Flattened `(token, slot)` assignment of every row.
    order: Tensor<B, 1, Int>,
    /// Row of every flattened assignment.
    inverse: Tensor<B, 1, Int>,
}

impl<B: Backend> SlotLayout<B> {
    /// Uploads the inverse of the dispatch order.
    ///
    /// # Errors
    ///
    /// Returns a shape error for an assignment count beyond the index type, which the
    /// plan of the dispatch has already excluded.
    fn new(shape: [usize; 3], rows: &RoutedRows<B>) -> Result<Self> {
        let inverse = rows_of_assignments(&rows.plan.order);
        let count = inverse.len();
        let inverse = assignment::signed_order(&inverse).ok_or_else(|| {
            Error::shape(
                "moe.selected_experts",
                "assignments representable by the i64 index type",
                format!("{count} assignments"),
            )
        })?;
        let data = TensorData::new(inverse, [count]);
        Ok(Self {
            shape,
            order: rows.order.clone(),
            inverse: Tensor::from_data(data, &rows.input.device()),
        })
    }

    /// Gathers `[assignments, channel]` rows into `[batch, token, slot, channel]`.
    fn slots(&self, rows: Tensor<B, 2>) -> Tensor<B, 4> {
        let [batch, tokens, slots] = self.shape;
        let channels = rows.dims()[1];
        rows.select(0, self.inverse.clone())
            .reshape([batch, tokens, slots, channels])
    }

    /// Undoes [`Self::slots`].
    fn rows(&self, slots: Tensor<B, 4>) -> Tensor<B, 2> {
        let [batch, tokens, slots_per_token, channels] = slots.dims();
        slots
            .reshape([batch * tokens * slots_per_token, channels])
            .select(0, self.order.clone())
    }
}

#[cfg(test)]
#[path = "hooks_tests.rs"]
mod tests;
