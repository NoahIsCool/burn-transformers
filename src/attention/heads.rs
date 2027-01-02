//! Single attention heads: what each one reads, what each one adds, and their matrices.
//!
//! An attention layer projects a hidden state `x ∈ R^d` for all heads at once and
//! joins their contexts again in one product:
//!
//! ```text
//! q = x W_Q + b_Q        W_Q ∈ R^{d × H·w}
//! y = [c_1 … c_H] W_O + b_O      W_O ∈ R^{H·w × d}
//! ```
//!
//! Head `h` owns columns `h·w .. (h+1)·w` of `W_Q` and the same rows of `W_O`, so
//! the layer is a sum over heads that never appears in the computation:
//!
//! ```text
//! q[h] = x W_Q[h] + b_Q[h]        y = Σ_h c_h W_O[h] + b_O
//! ```
//!
//! [`GroupedQueryAttention::project_with_hooks`] emits the inputs `x_h` of every
//! head (`query_input`, `key_input`, `value_input`), and attention with hooks emits
//! the terms `c_h W_O[h]` (`head_output`). [`GroupedQueryAttention::weights`]
//! returns the matrices of every head.
//!
//! # Edits
//!
//! The layer keeps its own products and adds only what an edit changes:
//!
//! ```text
//! q'[h] = q[h] + (x'_h − x) W_Q[h]        y' = y + Σ_h (o'_h − o_h)
//! ```
//!
//! A head, a token, or a row that nobody edited has a difference of exactly zero, so
//! its numbers do not change by a single bit, and a capture alone never costs more
//! than the captured tensor. The change is evaluated in F32 and rounded once to the
//! layer's dtype, so an edited head agrees with a projection of the edited state up to
//! that rounding.
//!
//! # Adapters
//!
//! `W_Q[h]` and `W_O[h]` include the attached adapters. One that has a scale `g_b` for
//! every batch row `b` is another matrix in each row, `g_b D U`. Its factors are split
//! instead: head `h` owns columns of `U` in `W_Q` and rows of `D` in `W_O`, and
//! `g_b (c_h D[h]) U` never forms a matrix of the projection's size.
//!
//! # Other layers
//!
//! [`emit_head_inputs`] and [`emit_head_outputs`] do this for any layer whose heads lie
//! side by side in its matrices. Latent attention ([`crate::mla`]) uses them, although a
//! norm and a second matrix stand between the state and its heads.

use burn::tensor::{DType, Tensor, backend::Backend};

use super::{AttentionOutputGate, AttentionProjection, GroupedQueryAttention};
use crate::{
    Error, Result,
    intervention::{AttentionPoints, Hooks, Point},
    layout, operations,
    projection::{LowRank, Projection, ProjectionRef, rows::InputRows},
};

/// The matrices of one attention layer, head by head.
///
/// Hidden states are rows, `[.., channel]`, as in the rest of the crate: head `h`
/// computes its queries as `x · query[h] + query_bias[h]` and adds
/// `context · output[h]` to the layer's output. All matrices are dense and include
/// the attached adapters; those of a packed checkpoint are unpacked.
///
/// ```
/// use burn::{backend::Flex, tensor::Tensor};
/// use transformers::attention::GroupedQueryAttentionConfig;
///
/// # fn main() -> transformers::Result<()> {
/// let device = Default::default();
/// // Four query heads share two key/value heads, each four channels wide.
/// let attention = GroupedQueryAttentionConfig::new(16, 4, 2, 4).init::<Flex>(&device)?;
/// let weights = attention.weights()?;
/// assert_eq!(weights.query.dims(), [4, 16, 4]);
/// assert_eq!(weights.value.dims(), [2, 16, 4]);
/// assert_eq!(weights.output.dims(), [4, 4, 16]);
/// // What head 3 writes when it attends to a token whose hidden state is `x`: `x · OV`.
/// let ov: Tensor<Flex, 2> = weights.ov(3)?;
/// assert_eq!(ov.dims(), [16, 16]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct AttentionWeights<B: Backend> {
    /// Query matrices, `[head, channel, width]`.
    pub query: Tensor<B, 3>,
    /// Key matrices of the native key/value heads, `[key_value_head, channel, width]`.
    pub key: Tensor<B, 3>,
    /// Value matrices of the native key/value heads, `[key_value_head, channel, width]`.
    pub value: Tensor<B, 3>,
    /// Output matrices, `[head, width, channel]`.
    pub output: Tensor<B, 3>,
    /// Matrices of the output gate, `[head, channel, width]`, if the layer has one.
    pub gate: Option<Tensor<B, 3>>,
    /// Query biases, `[head, width]`.
    pub query_bias: Option<Tensor<B, 2>>,
    /// Key biases, `[key_value_head, width]`.
    pub key_bias: Option<Tensor<B, 2>>,
    /// Value biases, `[key_value_head, width]`.
    pub value_bias: Option<Tensor<B, 2>>,
    /// Biases of the output gate, `[head, width]`.
    pub gate_bias: Option<Tensor<B, 2>>,
    /// Bias that the output projection adds once for all heads, `[channel]`.
    pub output_bias: Option<Tensor<B, 1>>,
}

impl<B: Backend> AttentionWeights<B> {
    /// Returns the number of query heads.
    #[must_use]
    pub fn heads(&self) -> usize {
        self.query.dims()[0]
    }

    /// Returns the key/value head that query head `head` attends with.
    ///
    /// Consecutive query heads share one: head `h` of `H` uses `⌊h · K / H⌋` of `K`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a head that does not exist.
    pub fn key_value_head(&self, head: usize) -> Result<usize> {
        let (heads, shared) = (self.heads(), self.key.dims()[0]);
        if head >= heads {
            return Err(Error::configuration(
                "attention.weights.head",
                format!("head {head} does not exist; the layer has {heads}"),
            ));
        }
        Ok(head / (heads / shared).max(1))
    }

    /// Returns `W_V · W_O` of one query head, `[channel, channel]`.
    ///
    /// Head `h` that attends to a token with the hidden state `x` with probability
    /// `p` adds `p · x · OV` to the output, apart from the value bias, an output gate,
    /// and an output norm.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a head that does not exist.
    pub fn ov(&self, head: usize) -> Result<Tensor<B, 2>> {
        let shared = self.key_value_head(head)?;
        Ok(one_head(&self.value, shared).matmul(one_head(&self.output, head)))
    }

    /// Returns `W_Q · W_Kᵀ` of one query head, `[query channel, key channel]`.
    ///
    /// The score of a query state `x` for a key state `y` is `x · QK · yᵀ` times the
    /// layer's score scale, if positions, biases, and normalizations of queries and
    /// keys are left out.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a head that does not exist.
    pub fn qk(&self, head: usize) -> Result<Tensor<B, 2>> {
        let shared = self.key_value_head(head)?;
        Ok(one_head(&self.query, head).matmul(one_head(&self.key, shared).transpose()))
    }
}

/// Returns the matrix of one head.
fn one_head<B: Backend>(matrices: &Tensor<B, 3>, head: usize) -> Tensor<B, 2> {
    matrices.clone().narrow(0, head, 1).squeeze_dim(0)
}

/// The projections of an attention layer whose heads lie side by side in each matrix.
pub(crate) struct HeadProjections<'a, B: Backend> {
    /// Hidden states to queries, for all heads.
    pub(crate) query: ProjectionRef<'a, B>,
    /// Hidden states to keys, for the native key/value heads.
    pub(crate) key: ProjectionRef<'a, B>,
    /// Hidden states to values, for the native key/value heads.
    pub(crate) value: ProjectionRef<'a, B>,
    /// Hidden states to the output gate, if it has a projection of its own.
    pub(crate) gate: Option<ProjectionRef<'a, B>>,
    /// The contexts of all heads to hidden states.
    pub(crate) output: ProjectionRef<'a, B>,
    /// Number of query heads.
    pub(crate) heads: usize,
    /// Number of native key/value heads.
    pub(crate) key_value_heads: usize,
}

impl<B: Backend> HeadProjections<'_, B> {
    /// Splits every matrix and bias by head.
    ///
    /// Packed matrices are unpacked to the dtype of the first dense one, or to `packed`
    /// if there is none.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ProjectionRef::dense_weight`].
    pub(crate) fn weights(&self, packed: DType) -> Result<AttentionWeights<B>> {
        let dtype = [self.query, self.key, self.value, self.output]
            .into_iter()
            .find_map(|projection| projection.activation_dtype())
            .unwrap_or(packed);
        let input = |projection: ProjectionRef<'_, B>, heads| {
            projection
                .dense_weight(dtype)
                .map(|weight| split_columns(weight, heads))
        };
        let bias = |projection: ProjectionRef<'_, B>, heads: usize| {
            projection.bias().map(|bias| {
                let width = bias.dims()[0] / heads;
                bias.reshape([heads, width])
            })
        };
        let gate = self.gate;
        Ok(AttentionWeights {
            query: input(self.query, self.heads)?,
            key: input(self.key, self.key_value_heads)?,
            value: input(self.value, self.key_value_heads)?,
            output: split_rows(self.output.dense_weight(dtype)?, self.heads),
            gate: gate.map(|gate| input(gate, self.heads)).transpose()?,
            query_bias: bias(self.query, self.heads),
            key_bias: bias(self.key, self.key_value_heads),
            value_bias: bias(self.value, self.key_value_heads),
            gate_bias: gate.and_then(|gate| bias(gate, self.heads)),
            output_bias: self.output.bias(),
        })
    }
}

impl<B: Backend> GroupedQueryAttention<B> {
    /// Projects self-attention states and emits what every head reads.
    ///
    /// [`Self::project_with_hooks`] with the same states for queries, keys, and values.
    ///
    /// # Errors
    ///
    /// See [`Self::project_with_hooks`].
    pub fn project_self_with_hooks(
        &self,
        hidden: Tensor<B, 3>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<AttentionProjection<B>> {
        self.project_with_hooks(hidden.clone(), hidden, points, hooks)
    }

    /// Projects query states and key/value source states and emits what every head reads.
    ///
    /// Emits [`AttentionPoints::query_input`], [`AttentionPoints::key_input`], and
    /// [`AttentionPoints::value_input`], in this order, and returns what
    /// [`Self::project`] returns for the edited inputs. Unedited heads and tokens keep
    /// their numbers bit for bit.
    ///
    /// Call it inside the model's hook scope, then transform the projection (rotate
    /// it, for example) and continue with [`Self::attend_with_hooks`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::project`] and those of the registered actions.
    pub fn project_with_hooks(
        &self,
        query_hidden: Tensor<B, 3>,
        key_value_hidden: Tensor<B, 3>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<AttentionProjection<B>> {
        if !hooks.has_work() {
            return self.project(query_hidden, key_value_hidden);
        }
        self.validate_projection_inputs(&query_hidden, &key_value_hidden)?;
        let query = project_each_head(
            query_hidden,
            &self.q_proj,
            self.query_heads,
            points.query_input(),
            hooks,
        )?;
        let key = project_each_head(
            key_value_hidden.clone(),
            &self.k_proj,
            self.key_value_heads,
            points.key_input(),
            hooks,
        )?;
        let value = project_each_head(
            key_value_hidden,
            &self.v_proj,
            self.key_value_heads,
            points.value_input(),
            hooks,
        )?;
        Ok(self.split_projected(query, key, value))
    }

    /// Returns the layer's matrices and biases, split by head.
    ///
    /// Matrices of a packed checkpoint are unpacked to the dtype of the layer's dense
    /// parameters, or to F32 if it has none, so the result takes as much memory as the
    /// layer in that dtype. Dense matrices keep their dtype, and without adapters they
    /// mostly share the layer's memory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BackendCapability`] for packed weights on an autodiff backend,
    /// which cannot unpack them, and the errors of attached adapters that do not fit.
    pub fn weights(&self) -> Result<AttentionWeights<B>> {
        let mut weights = HeadProjections {
            query: (&self.q_proj).into(),
            key: (&self.k_proj).into(),
            value: (&self.v_proj).into(),
            gate: None,
            output: (&self.o_proj).into(),
            heads: self.query_heads,
            key_value_heads: self.key_value_heads,
        }
        .weights(match &self.query_norm {
            Some(norm) => norm.weight.val().dtype(),
            None => DType::F32,
        })?;
        if self.output_gate != AttentionOutputGate::None {
            // A gated layer projects each head's queries and gate side by side.
            let width = self.head_dim;
            weights.gate = Some(weights.query.clone().narrow(2, width, width));
            weights.query = weights.query.narrow(2, 0, width);
            let biases = weights.query_bias.take();
            weights.gate_bias = biases.clone().map(|bias| bias.narrow(1, width, width));
            weights.query_bias = biases.map(|bias| bias.narrow(1, 0, width));
        }
        Ok(weights)
    }
}

/// What the heads of a layer read, if an action may have changed it for some of them.
pub(crate) struct HeadInputs<B: Backend> {
    /// The states that every head reads now, `[batch, head, token, channel]`.
    pub(crate) read: Tensor<B, 4>,
    /// The states that the model computed, which are the same for every head.
    pub(crate) computed: Tensor<B, 4>,
}

impl<B: Backend> HeadInputs<B> {
    /// Returns `x'_h − x` in F32, exactly zero where nobody edited anything.
    pub(crate) fn difference(self) -> Tensor<B, 4> {
        self.read.cast(DType::F32) - self.computed.cast(DType::F32)
    }
}

/// Emits the state `[batch, token, channel]` that each of `heads` heads reads.
///
/// The emitted copies are one broadcast view of `hidden`. Returns them only when an action
/// may have changed one; a point that nobody reads costs nothing.
///
/// # Errors
///
/// Returns the errors of the registered actions.
pub(crate) fn emit_head_inputs<B: Backend>(
    hidden: Tensor<B, 3>,
    heads: usize,
    point: Point<4>,
    hooks: &mut Hooks<'_, B>,
) -> Result<Option<HeadInputs<B>>> {
    let [batch, tokens, channels] = hidden.dims();
    let shape = [batch, heads, tokens, channels];
    if !hooks.needs_point(point.info()) {
        hooks.skip_point(point, shape, hidden.dtype(), &hidden.device())?;
        return Ok(None);
    }
    let changes = hooks.is_edited(point.info());
    let copies = layout::insert_axis::<B, 3, 4, _>(hidden, 1).expand(shape);
    let read = hooks.apply(point, copies.clone())?;
    Ok(changes.then_some(HeadInputs {
        read,
        computed: copies,
    }))
}

/// Projects the F32 changes `[batch, head, token, channel]` of what single heads read.
///
/// The heads lie side by side in the matrix of `projection`. Its bias cancels in a change
/// and is left out.
///
/// # Errors
///
/// Returns the errors of [`HeadProducts::of_input`] and [`HeadProducts::multiply`].
pub(crate) fn project_head_change<B: Backend>(
    change: Tensor<B, 4>,
    projection: ProjectionRef<'_, B>,
) -> Result<Tensor<B, 4>> {
    let heads = change.dims()[1];
    HeadProducts::of_input(projection, heads, DType::F32)?.multiply(change)
}

/// Adds the F32 changes `[batch, head, token, width]` to a product for all heads.
///
/// `projected` is `[batch, token, head · width]` and keeps its dtype, to which the sum is
/// rounded once.
pub(crate) fn add_head_change<B: Backend>(
    projected: Tensor<B, 3>,
    change: Tensor<B, 4>,
) -> Tensor<B, 3> {
    let dtype = projected.dtype();
    (projected.cast(DType::F32) + layout::join_heads(change)).cast(dtype)
}

/// Emits what every head adds to the output and applies what edits make of it.
///
/// `context` is `[batch, head, token, width]` as `projection` reads it, after an output
/// gate, and `output` its product for all heads, `[batch, token, channel]`.
///
/// # Errors
///
/// Returns the errors of the registered actions and of attached adapters that do not fit.
pub(crate) fn emit_head_outputs<B: Backend>(
    projection: &Projection<B>,
    context: Tensor<B, 4>,
    output: Tensor<B, 3>,
    point: Point<4>,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, 3>> {
    let (heads, dtype) = (context.dims()[1], context.dtype());
    let products = || HeadProducts::of_output(projection, heads, dtype);
    emit_head_products(products, context, output, point, hooks)
}

/// [`emit_head_outputs`] for a layer that knows the matrix of each head itself.
///
/// `products` returns them in the order of the heads in `context` and in its dtype. It runs
/// only if an action needs the products.
///
/// # Errors
///
/// Returns the errors of `products`, of [`HeadProducts::multiply`], and of the registered
/// actions.
pub(super) fn emit_head_products<'a, B: Backend>(
    products: impl FnOnce() -> Result<HeadProducts<'a, B>>,
    context: Tensor<B, 4>,
    output: Tensor<B, 3>,
    point: Point<4>,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, 3>> {
    let ([batch, heads, tokens, _], dtype) = (context.dims(), context.dtype());
    if !hooks.needs_point(point.info()) {
        let shape = [batch, heads, tokens, output.dims()[2]];
        hooks.skip_point(point, shape, dtype, &output.device())?;
        return Ok(output);
    }
    let changes = hooks.is_edited(point.info());
    let outputs = products()?.multiply(context)?;
    let read = hooks.apply(point, outputs.clone())?;
    if !changes {
        return Ok(output);
    }
    let change = read.cast(DType::F32) - outputs.cast(DType::F32);
    Ok((output.cast(DType::F32) + change.sum_dim(1).squeeze_dim(1)).cast(dtype))
}

/// Projects `[batch, token, channel]` states for all heads, with what edits change for single ones.
///
/// Returns `[batch, token, heads · width]`. `point` is the head input that the
/// projection reads.
pub(super) fn project_each_head<B: Backend>(
    hidden: Tensor<B, 3>,
    projection: &Projection<B>,
    heads: usize,
    point: Point<4>,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, 3>> {
    let projected = operations::linear(hidden.clone(), projection)?;
    let Some(inputs) = emit_head_inputs(hidden, heads, point, hooks)? else {
        return Ok(projected);
    };
    let change = project_head_change(inputs.difference(), projection.into())?;
    Ok(add_head_change(projected, change))
}

/// A projection taken apart by head, for products with another state in every head.
pub(crate) struct HeadProducts<'a, B: Backend> {
    /// Matrices of the heads, `[head, input, output]`, with all adapters but the following.
    matrices: Tensor<B, 3>,
    /// Adapters with a scale per batch row, each with its factors `[head, input, rank]` and
    /// `[head, rank, output]`. The factor that all heads share is there once.
    by_row: Vec<(&'a LowRank<B>, [Tensor<B, 3>; 2])>,
}

impl<'a, B: Backend> HeadProducts<'a, B> {
    /// Splits a projection `[channel, heads · width]` of hidden states, evaluated in `dtype`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ProjectionRef::matrix_and_row_adapters`].
    pub(crate) fn of_input(
        projection: impl Into<ProjectionRef<'a, B>>,
        heads: usize,
        dtype: DType,
    ) -> Result<Self> {
        let (matrix, adapters) = projection.into().matrix_and_row_adapters(dtype)?;
        let factors = |adapter: &LowRank<B>| {
            let up = split_columns(adapter.up.val().cast(dtype), heads);
            [split_rows(adapter.down.val().cast(dtype), 1), up]
        };
        Ok(Self {
            matrices: split_columns(matrix, heads),
            by_row: adapters.into_iter().map(|a| (a, factors(a))).collect(),
        })
    }

    /// Splits a projection `[heads · width, channel]` of contexts, evaluated in `dtype`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`ProjectionRef::matrix_and_row_adapters`].
    pub(super) fn of_output(
        projection: impl Into<ProjectionRef<'a, B>>,
        heads: usize,
        dtype: DType,
    ) -> Result<Self> {
        let (matrix, adapters) = projection.into().matrix_and_row_adapters(dtype)?;
        let factors = |adapter: &LowRank<B>| {
            let down = split_rows(adapter.down.val().cast(dtype), heads);
            [down, split_rows(adapter.up.val().cast(dtype), 1)]
        };
        Ok(Self {
            matrices: split_rows(matrix, heads),
            by_row: adapters.into_iter().map(|a| (a, factors(a))).collect(),
        })
    }

    /// Puts the heads of an output projection in another order.
    ///
    /// `order` maps any `[head, width, column]` from the order of the matrix to the new one.
    pub(super) fn reordered(self, order: impl Fn(Tensor<B, 3>) -> Tensor<B, 3>) -> Self {
        let by_row = self.by_row.into_iter();
        Self {
            matrices: order(self.matrices),
            by_row: by_row
                .map(|(adapter, [down, up])| (adapter, [order(down), up]))
                .collect(),
        }
    }

    /// Multiplies `[batch, head, token, input]` states by the matrix of their head.
    ///
    /// One matrix, for `heads = 1`, serves every head of `states`.
    ///
    /// # Errors
    ///
    /// Returns an error naming an adapter whose scales do not describe this batch.
    pub(crate) fn multiply(&self, states: Tensor<B, 4>) -> Result<Tensor<B, 4>> {
        let rows = InputRows::of(&states.dims());
        let mut product = states.clone().matmul(self.matrices.clone().unsqueeze());
        for (adapter, [down, up]) in &self.by_row {
            adapter.validate_rows(rows)?;
            let narrow = states.clone().matmul(down.clone().unsqueeze());
            product = product + adapter.scaled(narrow).matmul(up.clone().unsqueeze());
        }
        Ok(product)
    }
}

/// Gives every head its columns of a matrix: `[rows, heads · columns]` to `[head, rows, columns]`.
fn split_columns<B: Backend>(matrix: Tensor<B, 2>, heads: usize) -> Tensor<B, 3> {
    let [rows, columns] = matrix.dims();
    layout::reshape::<B, 2, 3, _>(matrix, [rows, heads, columns / heads]).swap_dims(0, 1)
}

/// Gives every head its rows of a matrix: `[heads · rows, columns]` to `[head, rows, columns]`.
fn split_rows<B: Backend>(matrix: Tensor<B, 2>, heads: usize) -> Tensor<B, 3> {
    let [rows, columns] = matrix.dims();
    layout::reshape(matrix, [heads, rows / heads, columns])
}

#[cfg(test)]
#[path = "heads_tests.rs"]
mod tests;
