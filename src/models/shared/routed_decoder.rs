//! Decoders whose feed-forward networks may route tokens to experts: Qwen3-MoE and gpt-oss.
//!
//! Both families stack the same pre-normalized block. With RMS norms `N₁` and `N₂`, rotary
//! grouped-query attention, and an MLP that is dense or routed, block `l` maps the residual
//! stream `x` to
//!
//! ```text
//! x' = x + Attention(N₁(x))
//! y  = x' + MLP(N₂(x'))
//! ```
//!
//! [`RoutedLayer::run`] is the only implementation of these two lines, of the activation
//! points along them, and of the parts that an added layer can replace.
//! [`RoutedStack::run`] adds the embedding and the final norm. A family's layer type names
//! its modules and evaluates its MLP. Complete, staged, and cached passes differ only in
//! where attention finds its keys, which [`LayerKeys`] abstracts.
//!
//! The scores of the routers are an output of the model beside its activations: the
//! auxiliary losses read them. They leave each block next to the residual stream, and are
//! missing where an added layer ran in place of the router.

use burn::{
    nn::Embedding,
    tensor::{Int, Tensor, backend::Backend},
};

use crate::{
    CausalLmOutput, ForwardOptions, LogitsSelection, Result, TokenMask,
    architecture::RouterDiagnostics,
    attention::{AttentionProjection, GroupedQueryAttention},
    intervention::{AttentionPoints, Hooks, Layer, Point, PointInfo, Stack},
    models::qwen3_5::model::batch::CompactBatch,
    normalization::RmsNorm,
    operations,
    position::{RotaryAngles, apply_rotary},
};

use super::rows::StatefulRows;

// Keys.

/// Where one attention call finds its keys and values.
///
/// Implementations own the masks and rotary tables of one call; the block projects and
/// rotates, then hands the projection over.
pub(crate) trait LayerKeys<B: Backend> {
    /// Returns the rotary tables of this call, in the activation dtype.
    fn angles(&self) -> &RotaryAngles<B>;

    /// Returns which `[batch, token]` columns of a complete pass hold a token.
    ///
    /// `None` says that all of them do. A cached pass returns it too: it tells the hook
    /// engine about its padding once, for all points.
    fn token_mask(&self) -> Option<&TokenMask<B>>;

    /// Attends the rotated `projection` for block `layer`.
    ///
    /// Emits the attention's points from the queries on and returns its projected
    /// `[batch, token, d]` output.
    ///
    /// # Errors
    ///
    /// Returns mask, cache, and attention errors, and those of the registered actions.
    fn attend(
        &mut self,
        layer: usize,
        attention: &GroupedQueryAttention<B>,
        projection: AttentionProjection<B>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>>;
}

// One block.

/// A feed-forward network's `[batch, token, d]` output, and its router's scores if it has one.
///
/// The scores are `[batch, token, expert]`, before softmax and after any edit.
pub(crate) type MlpOutput<B> = (Tensor<B, 3>, Option<Tensor<B, 3>>);

/// One block of a [`RoutedStack`].
pub(crate) trait RoutedLayer<B: Backend> {
    /// Returns the norm of what attention reads, `N₁`.
    fn attention_norm(&self) -> &RmsNorm<B>;

    /// Returns the rotary self-attention.
    fn attention(&self) -> &GroupedQueryAttention<B>;

    /// Returns the norm of what the feed-forward network reads, `N₂`.
    fn mlp_norm(&self) -> &RmsNorm<B>;

    /// Returns how many experts the router scores, or `None` for a dense network.
    fn experts(&self) -> Option<usize>;

    /// Runs the feed-forward network on normalized states and emits the points of `layer`.
    ///
    /// `tokens` is [`LayerKeys::token_mask`]: at padding the experts' points read zero.
    ///
    /// # Errors
    ///
    /// Returns routing and projection errors, and those of the registered actions.
    fn mlp(
        &self,
        input: Tensor<B, 3>,
        tokens: Option<&TokenMask<B>>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<MlpOutput<B>>;

    /// Lists the points that [`Self::mlp`] emits, in emission order.
    fn mlp_points(&self, layer: Layer) -> Vec<PointInfo>;

    /// Runs block `index` on `[batch, token, d]` states over `keys`.
    ///
    /// Emits [`Self::points`] in order and returns the new residual stream with the
    /// router's scores, which are missing for a dense network and where an added layer
    /// replaced the router. With empty hooks every emission is a no-op. The block and its
    /// two branches run through [`Hooks::around`].
    ///
    /// # Errors
    ///
    /// Returns the errors of the modules, of `keys`, and of the registered actions.
    fn run(
        &self,
        hidden: Tensor<B, 3>,
        index: usize,
        keys: &mut impl LayerKeys<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<MlpOutput<B>> {
        let layer = Layer::decoder(index);
        let mut router_logits = None;
        let residual = hooks.apply(layer.residual_pre(), hidden)?;
        let hidden = hooks.around(layer.block(), residual, |residual, hooks| {
            let attention = self.attention_branch(residual.clone(), index, keys, hooks)?;
            let hidden = hooks.apply(layer.residual_mid(), residual + attention)?;
            let input = self.mlp_norm().forward_with_hooks(
                hidden.clone(),
                layer.mlp_norm_scale(),
                hooks,
            )?;
            let input = hooks.apply(layer.mlp_input(), input)?;
            let output = hooks.around(layer.mlp(), input, |input, hooks| {
                let (output, logits) = self.mlp(input, keys.token_mask(), layer, hooks)?;
                router_logits = logits;
                Ok(output)
            })?;
            Ok(hidden + hooks.apply(layer.mlp_output(), output)?)
        })?;
        Ok((hooks.apply(layer.residual_post(), hidden)?, router_logits))
    }

    /// Computes what the attention of block `index` adds to the residual stream.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::run`].
    fn attention_branch(
        &self,
        residual: Tensor<B, 3>,
        index: usize,
        keys: &mut impl LayerKeys<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let layer = Layer::decoder(index);
        let input = self.attention_norm().forward_with_hooks(
            residual,
            layer.attention_norm_scale(),
            hooks,
        )?;
        let input = hooks.apply(layer.attention_input(), input)?;
        let output = hooks.around(layer.attention(), input, |input, hooks| {
            let (attention, points) = (self.attention(), layer.self_attention());
            let mut projection = attention.project_self_with_hooks(input, points, hooks)?;
            (projection.query, projection.key) =
                apply_rotary(projection.query, projection.key, keys.angles())?;
            keys.attend(index, attention, projection, points, hooks)
        })?;
        hooks.apply(layer.attention_output(), output)
    }

    /// Lists the points that [`Self::run`] emits as block `index`, in emission order.
    ///
    /// ```text
    /// residual.pre, attention_norm.scale, attention.input,
    ///   the attention's points (GroupedQueryAttention::activation_points),
    ///   attention.output, residual.mid, mlp_norm.scale, mlp.input,
    ///   the feed-forward network's points, mlp.output, residual.post
    /// ```
    ///
    /// Every entry states the extents that the block fixes.
    fn points(&self, index: usize) -> Vec<PointInfo> {
        let layer = Layer::decoder(index);
        let width = self.attention().hidden_size;
        let hidden = |point: Point<3>| point.with_channels(width);
        let mut points = vec![
            hidden(layer.residual_pre()),
            layer.attention_norm_scale().with_channels(1),
            hidden(layer.attention_input()),
        ];
        points.extend(self.attention().activation_points(layer.self_attention()));
        points.extend([
            hidden(layer.attention_output()),
            hidden(layer.residual_mid()),
            layer.mlp_norm_scale().with_channels(1),
            hidden(layer.mlp_input()),
        ]);
        points.extend(self.mlp_points(layer));
        points.extend([hidden(layer.mlp_output()), hidden(layer.residual_post())]);
        points
    }
}

// The stack.

/// What a call returns beside its logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Requested {
    /// The embedding, every block's output, and the final states.
    pub(crate) hidden_states: bool,
    /// The scores of every router.
    pub(crate) router_logits: bool,
    /// The load-balancing loss over all routers.
    pub(crate) auxiliary_loss: bool,
}

impl Requested {
    /// Reads the options of a call to a model that may report its routers in every call.
    pub(crate) const fn new(options: &ForwardOptions, always_routers: bool) -> Self {
        Self {
            hidden_states: options.hidden_states,
            router_logits: options.router_logits || always_routers,
            auxiliary_loss: options.auxiliary_losses,
        }
    }

    /// Returns whether a pass must keep the scores of its routers.
    const fn needs_routers(self) -> bool {
        self.router_logits || self.auxiliary_loss
    }
}

/// The parts of a decoder, borrowed from its model.
pub(crate) struct RoutedStack<'m, B: Backend, L> {
    /// Token embedding table `[V, d]`.
    pub(crate) embedding: &'m Embedding<B>,
    /// Blocks in order.
    pub(crate) layers: &'m [L],
    /// Norm after the last block.
    pub(crate) norm: &'m RmsNorm<B>,
}

impl<B: Backend, L: RoutedLayer<B>> RoutedStack<'_, B, L> {
    /// Embeds `[batch, token]` IDs as the `[batch, token, d]` residual stream.
    ///
    /// # Errors
    ///
    /// Returns the errors of the registered actions.
    pub(crate) fn embed(
        &self,
        tokens: Tensor<B, 2, Int>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        hooks.apply(Stack::Decoder.embedding(), self.embedding.forward(tokens))
    }

    /// Applies the final norm to the residual stream after the last block.
    ///
    /// # Errors
    ///
    /// Returns the errors of the registered actions.
    pub(crate) fn normalize(
        &self,
        hidden: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let scale = Stack::Decoder.final_norm_scale();
        let hidden = self.norm.forward_with_hooks(hidden, scale, hooks)?;
        hooks.apply(Stack::Decoder.final_norm(), hidden)
    }

    /// Runs the whole decoder on `[batch, token]` IDs over `keys`.
    ///
    /// Returns the final states `[batch, token, d]` and what `requested` needs.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`RoutedLayer::run`].
    pub(crate) fn run(
        &self,
        tokens: Tensor<B, 2, Int>,
        keys: &mut impl LayerKeys<B>,
        requested: Requested,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Diagnostics<B>)> {
        let mut hidden = self.embed(tokens, hooks)?;
        let mut hidden_states = Vec::new();
        let mut router_logits = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            if requested.hidden_states {
                hidden_states.push(hidden.clone());
            }
            let (output, logits) = layer.run(hidden, index, keys, hooks)?;
            hidden = output;
            if requested.needs_routers() && layer.experts().is_some() {
                router_logits.push(logits);
            }
        }
        if requested.hidden_states {
            hidden_states.push(hidden.clone());
        }
        let hidden = self.normalize(hidden, hooks)?;
        if requested.hidden_states {
            hidden_states.push(hidden.clone());
        }
        let diagnostics = Diagnostics {
            hidden_states,
            router_logits,
        };
        Ok((hidden, diagnostics))
    }

    /// Describes the point of [`Self::embed`].
    pub(crate) fn embedding_point(&self) -> PointInfo {
        Stack::Decoder.embedding().with_channels(self.width())
    }

    /// Lists the points of [`Self::normalize`] in emission order.
    pub(crate) fn final_points(&self) -> [PointInfo; 2] {
        [
            Stack::Decoder.final_norm_scale().with_channels(1),
            Stack::Decoder.final_norm().with_channels(self.width()),
        ]
    }

    /// Lists every point of a complete pass in emission order.
    pub(crate) fn activation_points(&self) -> Vec<PointInfo> {
        let mut points = vec![self.embedding_point()];
        for (index, layer) in self.layers.iter().enumerate() {
            points.extend(layer.points(index));
        }
        points.extend(self.final_points());
        points
    }

    /// Returns the channels `d` of the residual stream.
    fn width(&self) -> usize {
        self.embedding.weight.lazy_shape()[1]
    }

    /// Returns the output of a cached call in which no row has a token: exact zeros.
    ///
    /// Every tensor has its usual shape. `positions` is the number of tokens that the
    /// longest row has in the cache, over which attention patterns run. `loss` is that of
    /// [`Diagnostics::into_output`].
    ///
    /// # Errors
    ///
    /// Returns the errors of `loss`.
    pub(crate) fn inactive_output(
        &self,
        rows: &StatefulRows,
        positions: usize,
        options: &ForwardOptions,
        requested: Requested,
        loss: impl FnOnce(&[Tensor<B, 3>]) -> Result<Tensor<B, 1>>,
    ) -> Result<CausalLmOutput<B>> {
        let [vocabulary, width] = self.embedding.weight.lazy_shape().dims();
        let kind = self.embedding.weight.val();
        let kind = (&kind.device(), kind.dtype());
        let zeros = |tokens, width| operations::zeros([rows.batch, tokens, width], kind);
        let selected = match &options.logits {
            LogitsSelection::All => rows.sequence,
            LogitsSelection::Last => 1,
            LogitsSelection::Positions(positions) => positions.len(),
        };
        let mut kept = Diagnostics {
            hidden_states: Vec::new(),
            router_logits: Vec::new(),
        };
        if requested.hidden_states {
            kept.hidden_states = vec![zeros(rows.sequence, width); self.layers.len() + 2];
        }
        if requested.needs_routers() {
            let experts = self.layers.iter().filter_map(RoutedLayer::experts);
            kept.router_logits = experts
                .map(|experts| Some(zeros(rows.sequence, experts)))
                .collect();
        }
        let mut output = kept.into_output(zeros(selected, vocabulary), requested, loss)?;
        if options.attentions {
            let heads = self
                .layers
                .iter()
                .map(|layer| layer.attention().query_heads);
            output.attentions = heads
                .map(|heads| operations::zeros([rows.batch, heads, rows.sequence, positions], kind))
                .collect();
        }
        Ok(output)
    }
}

// Diagnostics.

/// What a pass kept beside its final states, in the layout that ran.
pub(crate) struct Diagnostics<B: Backend> {
    /// Embedding, every block's output, and the final states `[batch, token, d]`, or nothing.
    pub(crate) hidden_states: Vec<Tensor<B, 3>>,
    /// Scores `[batch, token, expert]` of every router, or nothing.
    ///
    /// An entry is `None` where an added layer ran in place of the router.
    pub(crate) router_logits: Vec<Option<Tensor<B, 3>>>,
}

impl<B: Backend> Diagnostics<B> {
    /// Moves the tensors of a cached pass from its compact `batch` to the caller's columns.
    ///
    /// Padding, and every column of a row without a token, reads zero.
    pub(crate) fn restore(self, batch: &CompactBatch<B>) -> Self {
        let restore = |compact| batch.restore(compact);
        Self {
            hidden_states: self.hidden_states.into_iter().map(restore).collect(),
            router_logits: self
                .router_logits
                .into_iter()
                .map(|logits| logits.map(restore))
                .collect(),
        }
    }

    /// Builds a model's output from its `logits` and what the pass kept.
    ///
    /// `loss` computes the auxiliary loss, which spans all layers, from the scores of the
    /// routers that ran.
    ///
    /// # Errors
    ///
    /// Returns the errors of `loss`.
    pub(crate) fn into_output(
        self,
        logits: Tensor<B, 3>,
        requested: Requested,
        loss: impl FnOnce(&[Tensor<B, 3>]) -> Result<Tensor<B, 1>>,
    ) -> Result<CausalLmOutput<B>> {
        let mut output = CausalLmOutput::from_logits(logits);
        if requested.auxiliary_loss {
            let routers = self.router_logits.iter().flatten().cloned();
            output.load_balancing_loss = Some(loss(&routers.collect::<Vec<_>>())?);
        }
        if requested.router_logits {
            let routers = self.router_logits.into_iter();
            output.routers = routers.map(router_diagnostics).collect();
        }
        output.final_hidden_state = self.hidden_states.last().cloned();
        output.hidden_states = self.hidden_states;
        Ok(output)
    }
}

/// Reports the scores of one layer's router, which are missing if it did not run.
fn router_diagnostics<B: Backend>(logits: Option<Tensor<B, 3>>) -> RouterDiagnostics<B> {
    RouterDiagnostics {
        logits,
        // The families' objectives span all layers, so the output states them once.
        load_balancing_loss: None,
        z_loss: None,
    }
}
