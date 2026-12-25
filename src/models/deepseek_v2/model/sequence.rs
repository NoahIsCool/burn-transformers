//! What a block asks of the pass that runs it, and the keys of a pass over complete rows.
//!
//! A block evaluates the same equations in every pass. Complete, staged, and cached passes
//! differ only in where attention finds its keys, which [`LayerKeys`] abstracts.
//! [`SequenceKeys`] serves complete and staged passes, in which every token attends to the
//! tokens of the pass itself. The [`decode`](super::decode) module serves passes that also
//! attend to a cache.

use burn::tensor::{Bool, Int, Tensor, backend::Backend};

use super::{DeepseekV2Model, MlaProjection, MultiLatentAttention, PositionalVisibility};
use crate::{
    Result,
    architecture::TokenMask,
    attention::AttentionExecutionPolicy,
    intervention::{AttentionPoints, Hooks},
    position::RotaryAngles,
};

/// Where the attention of one pass finds its positions and its keys.
pub(super) trait LayerKeys<B: Backend> {
    /// Returns the rotary tables of the tokens of the pass, in the activation dtype.
    fn angles(&self) -> &RotaryAngles<B>;

    /// Returns which `[batch, token]` columns of a complete pass hold a token.
    ///
    /// `None` says that all of them do. A cached pass returns it too, because it tells the
    /// hook engine about its padding once, for all points.
    fn token_mask(&self) -> Option<&TokenMask<B>>;

    /// Attends with the rotated queries of block `layer`.
    ///
    /// Emits the points of attention that follow the projections, from the latent of the
    /// keys on, and returns the projected `[batch, token, hidden]` output.
    ///
    /// # Errors
    ///
    /// Returns mask, cache, and attention errors, and those of the registered actions.
    fn attend(
        &mut self,
        layer: usize,
        attention: &MultiLatentAttention<B>,
        projection: MlaProjection<B>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>>;
}

/// The connectivity that an experiment gives a layer in place of causal attention.
///
/// Such a layer always evaluates one full `[batch, head, query, key]` plane.
pub(super) struct Connectivity<B: Backend> {
    /// Whether bottom-right causality applies in addition to `exclusion`.
    pub(super) causal: bool,
    /// Padding and disallowed links, `[batch, head, query, key]`, `true` = excluded.
    pub(super) exclusion: Option<Tensor<B, 4, Bool>>,
    /// Additive score bias broadcastable to `[batch, head, query, key]`.
    pub(super) bias: Option<Tensor<B, 4>>,
}

/// Keys of a pass over complete rows: the tokens of the pass.
pub(super) struct SequenceKeys<'a, B: Backend> {
    /// Tokens of the pass, unless every column holds one.
    token_mask: Option<&'a TokenMask<B>>,
    /// Cosine and sine tables `[batch, 1, token, rotary]`, shared by every layer.
    angles: RotaryAngles<B>,
    /// Causal order and padding, for every layer without a connectivity of its own.
    visibility: PositionalVisibility<B>,
    /// Bound on the score planes of the reference equations.
    policy: AttentionExecutionPolicy,
    /// Connectivity of single layers, by their index.
    connectivity: Vec<(usize, Connectivity<B>)>,
}

impl<'a, B: Backend> SequenceKeys<'a, B> {
    /// Prepares causal attention among tokens at `[batch, token]` `positions`.
    ///
    /// The tables are evaluated for `context` positions, which matters to
    /// context-dependent rotary scalings only.
    ///
    /// # Errors
    ///
    /// Returns the errors of the rotary tables and of the mask.
    pub(super) fn causal(
        model: &DeepseekV2Model<B>,
        positions: Tensor<B, 2, Int>,
        context: usize,
        token_mask: Option<&'a TokenMask<B>>,
    ) -> Result<Self> {
        let visibility = PositionalVisibility::causal_columns(
            positions.dims()[1],
            token_mask.map(|mask| mask.as_tensor().clone()),
            &positions.device(),
        )?;
        Ok(Self {
            token_mask,
            angles: model.rotary_tables(positions, context)?,
            visibility,
            policy: model.execution_policy,
            connectivity: Vec::new(),
        })
    }

    /// Gives single layers, named by their index, a connectivity of their own.
    pub(super) fn with_connectivity(mut self, connectivity: Vec<(usize, Connectivity<B>)>) -> Self {
        self.connectivity = connectivity;
        self
    }
}

impl<B: Backend> LayerKeys<B> for SequenceKeys<'_, B> {
    /// Returns the tables that every layer shares.
    fn angles(&self) -> &RotaryAngles<B> {
        &self.angles
    }

    /// Returns the mask of the caller's input.
    fn token_mask(&self) -> Option<&TokenMask<B>> {
        self.token_mask
    }

    /// Attends to the projected tokens themselves.
    ///
    /// Causal attention runs in bounded query chunks unless an action needs the scores or
    /// the pattern. A layer with its own connectivity evaluates one full plane.
    fn attend(
        &mut self,
        layer: usize,
        attention: &MultiLatentAttention<B>,
        projection: MlaProjection<B>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let own = self.connectivity.iter().find(|(index, _)| *index == layer);
        if let Some((_, own)) = own {
            let (exclusion, bias) = (own.exclusion.clone(), own.bias.clone());
            return attention
                .attend_with_hooks(projection, exclusion, bias, own.causal, points, hooks);
        }
        let emitted = attention.emit_projection(projection, points, hooks)?;
        attention.mix_unabsorbed(
            &emitted.projection,
            emitted.own_history(),
            &self.visibility,
            self.policy,
            points,
            hooks,
        )
    }
}
