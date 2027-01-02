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
//! no edit. A layer that is given every column still runs experts for padding, as it does
//! without hooks; no token reads what they add. The other points read zero at padding if the
//! caller declares that ([`Hooks::run_with_validity`]), and the layer goes on with these
//! zeros. Models declare the points that an action reads, so a capture of the scores can send
//! padding to other experts. That changes how some backends round the rows of tokens. A cached
//! pass may give a layer its tokens alone ([`PackedTokens`]). Padding then reads zero at every
//! point.

use burn::{
    module::{Module, ModuleVisitor, Param},
    tensor::{Bool, DType, FloatDType, Int, Tensor, TensorData, backend::Backend},
};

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
    layout, operations,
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

/// The tokens of a pass whose padding never reaches a sparse layer.
///
/// The layer evaluates one row per token, text by text. The hooks still see the columns of
/// the pass, so rows move there and back whenever an action wants them.
pub(crate) trait PackedTokens<B: Backend> {
    /// Returns the rows and columns of the pass, `[batch, token]`.
    fn columns(&self) -> [usize; 2];

    /// Moves `[row, channel]` to the columns `[batch, token, channel]`, with zero at padding.
    ///
    /// # Errors
    ///
    /// Returns a shape error for another number of rows than the pass has tokens.
    fn to_columns(&self, rows: Tensor<B, 2>) -> Result<Tensor<B, 3>>;

    /// Undoes [`Self::to_columns`]. What the padding holds is lost.
    ///
    /// # Errors
    ///
    /// Returns a shape error for other columns than those of the pass.
    fn to_rows(&self, columns: Tensor<B, 3>) -> Result<Tensor<B, 2>>;
}

/// The columns of a pass that the rows of a sparse layer stand for.
enum LayerRows<'h, B: Backend> {
    /// Every column, text by text.
    Columns {
        /// Columns that hold a token, `[batch, token]`; all of them without a mask.
        mask: Option<&'h TokenMask<B>>,
    },
    /// Every token, text by text.
    Tokens(
        /// The block's own rule for the column of each token.
        &'h dyn PackedTokens<B>,
    ),
}

/// The hooks of one sparse layer, with the layout of the pass that runs it.
pub(crate) struct MoeHooks<'h, 'a, B: Backend> {
    /// Actions and added layers of the executing pass.
    hooks: &'h mut Hooks<'a, B>,
    /// Layer that names the points.
    layer: Layer,
    /// Rows and columns of the pass, `[batch, token]`.
    shape: [usize; 2],
    /// Which of these columns the layer evaluates.
    rows: LayerRows<'h, B>,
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
            rows: LayerRows::Columns { mask },
        })
    }

    /// Addresses the points of `layer` in a cached pass that gives the layer only `tokens`.
    pub(crate) fn packed(
        hooks: &'h mut Hooks<'a, B>,
        layer: Layer,
        tokens: &'h dyn PackedTokens<B>,
    ) -> Self {
        Self {
            hooks,
            layer,
            shape: tokens.columns(),
            rows: LayerRows::Tokens(tokens),
        }
    }

    /// Moves the layer's `[row, channel]` to the columns `[batch, token, channel]` of the pass.
    fn to_columns(&self, rows: Tensor<B, 2>) -> Result<Tensor<B, 3>> {
        let ([batch, tokens], [_, channels]) = (self.shape, rows.dims());
        match self.rows {
            LayerRows::Columns { .. } => Ok(layout::reshape(rows, [batch, tokens, channels])),
            LayerRows::Tokens(packed) => packed.to_columns(rows),
        }
    }

    /// Undoes [`Self::to_columns`].
    fn to_rows(&self, columns: Tensor<B, 3>) -> Result<Tensor<B, 2>> {
        let [batch, tokens, channels] = columns.dims();
        match self.rows {
            LayerRows::Columns { .. } => Ok(columns.reshape([batch * tokens, channels])),
            LayerRows::Tokens(packed) => packed.to_rows(columns),
        }
    }

    /// Emits one vector per row of the layer and returns it in the shape that it came in.
    ///
    /// The channels are the last axis. The axes before it, together, run over the rows.
    /// They move only if something needs the point. A layer that is given every column goes
    /// on with what the point showed, so padding that reads zero is zero from there on. Packed
    /// tokens have no such rows and return only to take an edit.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Hooks::apply`].
    fn emit<const D: usize>(
        &mut self,
        point: Point<3>,
        vectors: Tensor<B, D>,
    ) -> Result<Tensor<B, D>> {
        let ([batch, tokens], shape) = (self.shape, vectors.dims());
        let channels = shape[D - 1];
        if !self.hooks.needs_point(point.info()) {
            let (dtype, device) = (vectors.dtype(), vectors.device());
            let shape = [batch, tokens, channels];
            self.hooks.skip_point(point, shape, dtype, &device)?;
            return Ok(vectors);
        }
        let packed = matches!(self.rows, LayerRows::Tokens(_));
        let unchanged = packed && !self.hooks.is_edited(point.info());
        let rows = shape[..D - 1].iter().product();
        let columns = self.to_columns(vectors.clone().reshape([rows, channels]))?;
        let shown = self.hooks.apply(point, columns)?;
        if unchanged {
            return Ok(vectors);
        }
        Ok(layout::reshape(self.to_rows(shown)?, shape))
    }

    /// Emits the chosen experts, `[row, slot]`, as F32 numbers.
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
        let ids = self.to_columns(experts.clone().cast(FloatDType::F32))?;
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
    /// dispatch then evaluates in its own bounded blocks. Either way, the experts of a fresh
    /// model draw their parameters in the same order, so that a seed gives the same weights.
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
        if !self.hooks.has_work() {
            return Ok(None);
        }
        let points = [self.layer.expert_neurons(), self.layer.expert_outputs()];
        let dtypes = [rows.input.dtype(), rows.precision.accumulation_dtype];
        let [batch, tokens] = self.shape;
        let slots = rows.slots();
        let mut needed = [false; 2];
        let widths = experts.output_projection(0).widths();
        for (index, width) in widths.into_iter().enumerate() {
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
        let places = SlotLayout::new(rows)?;
        let [neurons_point, outputs_point] = points;
        let outputs = if needed[0] {
            check_equal_neurons(experts)?;
            let neurons = rows.evaluate(experts, |expert, input, batch_rows| {
                let neurons = experts.neurons(expert, input, batch_rows)?;
                // Otherwise the next expert would draw its parameters first.
                experts.output_projection(expert).visit(&mut Draw);
                Ok(neurons)
            })?;
            let neurons = self.emit_rows(neurons_point, neurons, &places)?;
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
            weighted_expert_contribution(outputs, layout::insert_axis(weights, 1), rows.precision);
        if needed[1] {
            return self
                .emit_rows(outputs_point, contributions, &places)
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
        places: &SlotLayout<B>,
    ) -> Result<Tensor<B, 2>> {
        let edited = self.hooks.is_edited(point.info());
        let ([batch, tokens], [_, channels]) = (self.shape, rows.dims());
        let columns = self.to_columns(places.join(rows.clone()))?;
        let computed = layout::reshape(columns, [batch, tokens, places.slots, channels]);
        let padding = self.padding(computed.dims());
        let shown = self.hooks.apply_constrained(
            point,
            hide(computed.clone(), padding.as_ref()),
            |slots| Ok(hide(slots, padding.as_ref())),
        )?;
        if !edited {
            return Ok(rows);
        }
        let shown = match padding {
            Some(padding) => shown.mask_where(padding, computed),
            None => shown,
        };
        let columns = shown.reshape([batch, tokens, places.slots * channels]);
        Ok(places.split(self.to_rows(columns)?))
    }

    /// Marks the elements of a `[batch, token, ..]` activation that belong to padding.
    ///
    /// Returns `None` for packed tokens: padding is zero in their columns, and an edit there
    /// has no row to go to.
    fn padding<const D: usize>(&self, shape: [usize; D]) -> Option<Tensor<B, D, Bool>> {
        let LayerRows::Columns { mask: Some(mask) } = self.rows else {
            return None;
        };
        let mut columns = [1; D];
        columns[..2].copy_from_slice(&self.shape);
        let padding = layout::reshape(mask.as_tensor().clone().bool_not(), columns);
        Some(padding.expand(shape))
    }
}

/// Draws the parameters that are still lazy.
struct Draw;

impl<B: Backend> ModuleVisitor<B> for Draw {
    /// Reads the parameter, which draws it.
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<B, D>>) {
        let _value = parameter.val();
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
    let neurons = |expert| experts.output_projection(expert).widths()[0];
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

/// The way between rows grouped by expert and slots grouped by the row of their token.
struct SlotLayout<B: Backend> {
    /// Slots of every token.
    slots: usize,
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
    fn new(rows: &RoutedRows<B>) -> Result<Self> {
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
            slots: rows.slots(),
            order: rows.order.clone(),
            inverse: Tensor::from_data(data, &rows.input.device()),
        })
    }

    /// Gathers `[assignments, channel]` rows into one `[token, slot * channel]` row per token.
    fn join(&self, rows: Tensor<B, 2>) -> Tensor<B, 2> {
        let [assignments, channels] = rows.dims();
        rows.select(0, self.inverse.clone())
            .reshape([assignments / self.slots, self.slots * channels])
    }

    /// Undoes [`Self::join`].
    fn split(&self, slots: Tensor<B, 2>) -> Tensor<B, 2> {
        let [tokens, width] = slots.dims();
        slots
            .reshape([tokens * self.slots, width / self.slots])
            .select(0, self.order.clone())
    }
}

#[cfg(test)]
#[path = "hooks_tests.rs"]
mod tests;
