//! Keys of a complete Qwen3-MoE pass: the tokens of its own input.
//!
//! A query sees the tokens of its row up to itself, and with a sliding window `W` only the
//! `W` newest of them. Distances count tokens, not columns, so padding between two tokens
//! does not move them apart:
//!
//! ```text
//! visible(q, k) = valid(q) ∧ valid(k) ∧ k <= q ∧ (ordinal(q) - ordinal(k) < W)
//! ```
//!
//! The decode cache stores no padding and applies the same rule, so both passes agree on
//! every token. All blocks share the rotary tables and one `[batch, 1, token, token]`
//! plane of exclusions, which each expands to its heads without a copy. The attention
//! kernel adds causality itself.
//!
//! In a staged run, an explicit [`AttentionPolicy`] takes the place of causality and of the
//! window in its block. Padding stays hidden, and the policy's bias is added.

use burn::tensor::{Bool, Tensor, backend::Backend};

use crate::{
    Result, TokenMask,
    attention::{AttentionConnectivity, AttentionProjection, GroupedQueryAttention, MaskGeometry},
    experiment::AttentionPolicy,
    intervention::{AttentionPoints, Hooks},
    models::shared::routed_decoder::LayerKeys,
    position::RotaryAngles,
};

/// Rotary tables, exclusions, and attention policies of one complete pass.
pub(super) struct SequenceKeys<B: Backend> {
    /// Rotary tables `[batch, 1, token, rotary]`.
    angles: RotaryAngles<B>,
    /// What padding and the window exclude (`true` = excluded), `[batch, 1, token, token]`.
    exclusions: Option<Tensor<B, 4, Bool>>,
    /// What padding alone excludes, for the blocks with a policy.
    padding: Option<Tensor<B, 4, Bool>>,
    /// Tokens of the pass, unless the caller gave no mask.
    tokens: Option<TokenMask<B>>,
    /// Per decoder layer: the policy that takes the place of its rule in a staged run.
    policies: Vec<Option<AttentionPolicy<B>>>,
}

impl<B: Backend> SequenceKeys<B> {
    /// Prepares a pass over `[batch, sequence]` columns, of which `tokens` marks the tokens.
    ///
    /// `window` is the sliding window of every block. `policies` holds an entry per
    /// decoder layer, or nothing in a pass of the whole model.
    ///
    /// # Errors
    ///
    /// Returns shape and device errors of the mask, and a configuration error for a
    /// window of zero.
    pub(super) fn new(
        angles: RotaryAngles<B>,
        window: Option<usize>,
        tokens: Option<&TokenMask<B>>,
        [batch, sequence]: [usize; 2],
        policies: Vec<Option<AttentionPolicy<B>>>,
    ) -> Result<Self> {
        let device = angles.cosine.device();
        let plane = MaskGeometry::new(batch, 1, sequence, sequence);
        let excluded_by = |rule: AttentionConnectivity| {
            rule.exclusion_mask(false, plane, tokens, tokens, &device)
        };
        let exclusions = excluded_by(match window {
            Some(window) => AttentionConnectivity::SlidingWindow { window },
            None => AttentionConnectivity::Global,
        })?;
        // Without a window both planes are one, and only policies read the second.
        let padding = if window.is_some() && policies.iter().any(Option::is_some) {
            excluded_by(AttentionConnectivity::Global)?
        } else {
            exclusions.clone()
        };
        Ok(Self {
            angles,
            exclusions,
            padding,
            tokens: tokens.cloned(),
            policies,
        })
    }
}

impl<B: Backend> LayerKeys<B> for SequenceKeys<B> {
    /// Returns the pass's rotary tables.
    fn angles(&self) -> &RotaryAngles<B> {
        &self.angles
    }

    /// Returns the caller's mask, with which the experts' points read zero at padding.
    fn token_mask(&self) -> Option<&TokenMask<B>> {
        self.tokens.as_ref()
    }

    /// Attends over the pass's own keys under the block's rule, or under its policy.
    fn attend(
        &mut self,
        layer: usize,
        attention: &GroupedQueryAttention<B>,
        projection: AttentionProjection<B>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let [batch, heads, sequence, _] = projection.query.dims();
        let shape = [batch, heads, sequence, sequence];
        let policy = self.policies.get(layer).and_then(Option::as_ref);
        let excluded = match policy {
            Some(_) => &self.padding,
            None => &self.exclusions,
        };
        let mut mask = excluded.clone().map(|plane| plane.expand(shape));
        let (mut bias, mut causal) = (None, true);
        if let Some(policy) = policy {
            let device = projection.query.device();
            mask = policy.exclusion_mask(mask, shape, &device)?;
            bias = policy.expanded_bias(shape, &device)?;
            causal = policy.causal;
        }
        attention.attend_with_hooks(projection, mask, bias, causal, points, hooks)
    }
}
