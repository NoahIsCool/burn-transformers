//! The Nemotron-H block, written once for every kind of pass.
//!
//! ```text
//! h' = h + Mixer(N(h))
//! ```
//!
//! The schedule says which `Mixer` a block has: a Mamba-2 recurrence, grouped-query
//! attention, a dense MLP, or a sparse MoE. The first two read earlier tokens. A complete
//! pass has them in its input ([`CompletePass`]), a cached one in a decode state. The two
//! passes also differ in what they route: a complete pass has padding between its tokens,
//! and a cached one packs them. The block asks [`Mixers`] and does not know which pass it is
//! in, so complete, staged, and cached passes evaluate one block and emit the same points in
//! the same order:
//!
//! ```text
//! residual.pre
//!     attention_norm.scale, attention.input, <recurrence or attention>, attention.output
//!     or mlp_norm.scale, mlp.input, <dense or sparse network>, mlp.output
//! residual.post
//! ```
//!
//! The mixer of a block is its only branch. Nothing lies between two branches, so there is
//! no `residual.mid`, and a block has either the points of `attention` or those of `mlp`.
//! The block and its mixer run through [`Hooks::around`], so a consumer's own layer can take
//! their place. With an empty [`Hooks`] nothing is emitted, and the block costs what its
//! equation costs.

use burn::tensor::{Tensor, backend::Backend};

use crate::{
    Error, ForwardOptions, Result,
    architecture::{RouterDiagnostics, TokenMask},
    attention::GroupedQueryAttention,
    experiment::{ExecutionContext, latest_override},
    intervention::{Component, Hooks, Layer, PointInfo},
    models::shared::hooked::{branch_points, run_branch},
};

use super::{
    NemotronHBlock, NemotronHBlockType, NemotronHDense, NemotronHMoe, NemotronMamba2,
    NemotronMamba2Mode, stateless_attention_mask,
};

/// Borrowed view of a block's single mixer, checked against its declared type.
///
/// [`NemotronHBlock`] stores its mixer in four optional fields so that
/// checkpoint record paths (`layers.{i}.mamba`, `.attention`, `.mlp`, `.moe`)
/// stay stable. Every execution path matches on this view instead, so the
/// topology is validated in exactly one place.
#[derive(Debug, Clone, Copy)]
pub(super) enum BlockMixer<'a, B: Backend> {
    /// Mamba-2 selective state-space mixer.
    Mamba2(
        /// The block's `mamba` field, mixing `[batch, sequence, hidden]` through
        /// its convolution and selective scan.
        &'a NemotronMamba2<B>,
    ),
    /// Causal grouped-query attention.
    Attention(
        /// The block's `attention` field; its native key/value heads are what
        /// the attention cache stores.
        &'a GroupedQueryAttention<B>,
    ),
    /// Dense two-projection MLP.
    Mlp(
        /// The block's `mlp` field, the ungated `down(phi(up(x)))` map.
        &'a NemotronHDense<B>,
    ),
    /// Sparse routed-plus-shared MoE.
    Moe(
        /// The block's `moe` field: router, routed experts, and shared expert.
        &'a NemotronHMoe<B>,
    ),
}

/// Evaluates those mixers of one pass that depend on the kind of the pass.
///
/// Inputs and outputs are `[batch, token, d]`. `index` is the block's place in the pass.
pub(super) trait Mixers<B: Backend> {
    /// Runs the recurrence of block `index` over the tokens of the pass.
    fn recur(
        &mut self,
        index: usize,
        mamba: &NemotronMamba2<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>>;

    /// Lets the tokens of the pass attend to themselves and to earlier ones in block `index`.
    fn attend(
        &mut self,
        index: usize,
        attention: &GroupedQueryAttention<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>>;

    /// Routes the tokens of the pass to the experts of block `index`.
    fn route(
        &mut self,
        index: usize,
        moe: &NemotronHMoe<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>>;
}

impl<B: Backend> NemotronHBlock<B> {
    /// Returns the block's mixer after checking that exactly the declared one is present.
    ///
    /// # Errors
    ///
    /// Returns a checkpoint error when the optional fields disagree with
    /// `block_type` (for example after manual module surgery).
    pub(super) fn mixer(&self) -> Result<BlockMixer<'_, B>> {
        match (
            self.block_type,
            &self.mamba,
            &self.attention,
            &self.mlp,
            &self.moe,
        ) {
            (NemotronHBlockType::LinearAttention, Some(mamba), None, None, None) => {
                Ok(BlockMixer::Mamba2(mamba))
            }
            (NemotronHBlockType::FullAttention, None, Some(attention), None, None) => {
                Ok(BlockMixer::Attention(attention))
            }
            (NemotronHBlockType::Mlp, None, None, Some(mlp), None) => Ok(BlockMixer::Mlp(mlp)),
            (NemotronHBlockType::Moe, None, None, None, Some(moe)) => Ok(BlockMixer::Moe(moe)),
            _ => Err(Error::Checkpoint(
                "Nemotron-H block contains an invalid mixer topology".into(),
            )),
        }
    }

    /// Returns the address of the block's mixer: the attention of `layer` if it mixes tokens,
    /// and its MLP otherwise.
    pub(super) fn component(&self, layer: Layer) -> Component {
        match self.block_type {
            NemotronHBlockType::LinearAttention | NemotronHBlockType::FullAttention => {
                layer.attention()
            }
            NemotronHBlockType::Mlp | NemotronHBlockType::Moe => layer.mlp(),
        }
    }

    /// Lists the points of the block as decoder layer `index`, in emission order.
    ///
    /// Every entry states the extents that the block fixes; see the module documentation.
    pub(super) fn activation_points(&self, index: usize) -> Vec<PointInfo> {
        let layer = Layer::decoder(index);
        let width = self.norm.weight.lazy_shape()[0];
        let mut points = vec![layer.residual_pre().with_channels(width)];
        // A block with other modules than its type names fails before it could emit theirs.
        if let Ok(mixer) = self.mixer() {
            let inner = match mixer {
                BlockMixer::Mamba2(mamba) => mamba.activation_points(layer.recurrence()),
                BlockMixer::Attention(attention) => {
                    attention.activation_points(layer.self_attention())
                }
                BlockMixer::Mlp(mlp) => mlp.activation_points(layer),
                BlockMixer::Moe(moe) => moe.activation_points(layer),
            };
            points.extend(branch_points(self.component(layer), width, inner));
        }
        points.push(layer.residual_post().with_channels(width));
        points
    }

    /// Evaluates the block on `[batch, token, d]` states as decoder layer `index`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::mixer`] and of the mixer, of registered actions, and of
    /// added layers.
    pub(super) fn run<'a>(
        &self,
        hidden: Tensor<B, 3>,
        index: usize,
        mixers: &mut impl Mixers<B>,
        hooks: &mut Hooks<'a, B>,
    ) -> Result<Tensor<B, 3>> {
        let layer = Layer::decoder(index);
        let residual = hooks.apply(layer.residual_pre(), hidden)?;
        let hidden = hooks.around(layer.block(), residual, |residual, hooks| {
            let mixer = self.mixer()?;
            let mix = |input, hooks: &mut Hooks<'a, B>| match mixer {
                BlockMixer::Mamba2(mamba) => mixers.recur(index, mamba, input, hooks),
                BlockMixer::Attention(attention) => mixers.attend(index, attention, input, hooks),
                BlockMixer::Mlp(mlp) => mlp.forward_with_hooks(input, layer, hooks),
                BlockMixer::Moe(moe) => mixers.route(index, moe, input, hooks),
            };
            let component = self.component(layer);
            let mixed = run_branch(component, &self.norm, residual.clone(), hooks, mix)?;
            Ok(residual + mixed)
        })?;
        hooks.apply(layer.residual_post(), hidden)
    }
}

/// The mixers of a complete pass, whose input holds the whole text.
///
/// A recurrence starts from an empty state, attention sees the tokens of the input that
/// causality, padding, and the caller's policy allow, and every column is routed.
pub(super) struct CompletePass<'a, B: Backend> {
    /// Semantic token validity `[batch, sequence]` (`true` = token).
    pub(super) token_mask: Option<&'a TokenMask<B>>,
    /// Experiment-only causal window of attention, see
    /// [`NemotronHConfig::attention_window`](super::NemotronHConfig::attention_window).
    pub(super) attention_window: Option<usize>,
    /// Connectivity that the caller of a staged pass chose; `None` for causal attention.
    pub(super) context: Option<&'a ExecutionContext<B>>,
    /// What the caller wants to know about the routers.
    pub(super) routers: RouterLog<B>,
}

impl<B: Backend> Mixers<B> for CompletePass<'_, B> {
    /// Scans the input from an empty state.
    fn recur(
        &mut self,
        index: usize,
        mamba: &NemotronMamba2<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let (mask, mode) = (self.token_mask, NemotronMamba2Mode::ChunkedPrefill);
        let points = Layer::decoder(index).recurrence();
        mamba.forward_with_hooks(input, mask, mode, points, hooks)
    }

    /// Attends within the input.
    fn attend(
        &mut self,
        index: usize,
        attention: &GroupedQueryAttention<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let layer = Layer::decoder(index);
        let points = layer.self_attention();
        let projection = attention.project_self_with_hooks(input, points, hooks)?;
        let [batch, heads, sequence, _] = projection.query.dims();
        let device = projection.query.device();
        let policy = self.context.and_then(|context| {
            latest_override(&context.layer_attention, layer).or_else(|| context.attention.clone())
        });
        // A policy takes the place of the window. Padding stays hidden.
        let window = self.attention_window.filter(|_| policy.is_none());
        let mut mask =
            stateless_attention_mask(self.token_mask, batch, heads, sequence, window, &device)?;
        let (mut bias, mut causal) = (None, true);
        if let Some(policy) = policy {
            let shape = [batch, heads, sequence, sequence];
            mask = policy.exclusion_mask(mask, shape, &device)?;
            bias = policy.expanded_bias(shape, &device)?;
            causal = policy.causal;
        }
        attention.attend_with_hooks(projection, mask, bias, causal, points, hooks)
    }

    /// Routes every column of the input.
    fn route(
        &mut self,
        index: usize,
        moe: &NemotronHMoe<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let mask = self.token_mask;
        let output = moe.forward_with_hooks(input, mask, Layer::decoder(index), hooks)?;
        self.routers.record(
            index,
            || Ok(output.router_logits.clone()),
            || output.load_balancing_loss(mask),
        )?;
        Ok(output.hidden_state)
    }
}

/// What a call returns about the routers of its pass, one entry per MoE block.
///
/// The entry of a block that never routed, because an added layer took the place of its
/// network, holds nothing.
pub(super) struct RouterLog<B: Backend> {
    /// Whether the caller asked for the routers' scores.
    logits: bool,
    /// Whether the caller asked for their load-balancing losses.
    losses: bool,
    /// Every MoE block with its entry; no block if the caller asked for neither.
    entries: Vec<(usize, RouterDiagnostics<B>)>,
}

impl<B: Backend> RouterLog<B> {
    /// Starts the log of a pass through `blocks` that returns what `options` name.
    pub(super) fn new(options: &ForwardOptions, blocks: &[NemotronHBlock<B>]) -> Self {
        let (logits, losses) = (options.router_logits, options.auxiliary_losses);
        let sparse = |(index, block): (usize, &NemotronHBlock<B>)| {
            let empty = RouterDiagnostics {
                logits: None,
                load_balancing_loss: None,
                z_loss: None,
            };
            (block.block_type == NemotronHBlockType::Moe).then_some((index, empty))
        };
        let entries = if logits || losses {
            blocks.iter().enumerate().filter_map(sparse).collect()
        } else {
            Vec::new()
        };
        Self {
            logits,
            losses,
            entries,
        }
    }

    /// Records the scores `[batch, sequence, experts]` and the loss of block `index`.
    ///
    /// Neither is computed unless the caller asked for it.
    ///
    /// # Errors
    ///
    /// Returns the errors of `logits` and `loss`.
    pub(super) fn record(
        &mut self,
        index: usize,
        logits: impl FnOnce() -> Result<Tensor<B, 3>>,
        loss: impl FnOnce() -> Result<Tensor<B, 1>>,
    ) -> Result<()> {
        let entry = self.entries.iter_mut().find(|(block, _)| *block == index);
        if let Some((_, entry)) = entry {
            entry.logits = self.logits.then(logits).transpose()?;
            entry.load_balancing_loss = self.losses.then(loss).transpose()?;
        }
        Ok(())
    }

    /// Returns the entries in the order of the blocks.
    pub(super) fn into_diagnostics(self) -> Vec<RouterDiagnostics<B>> {
        self.entries.into_iter().map(|(_, entry)| entry).collect()
    }
}
