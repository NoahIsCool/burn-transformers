//! Keys and values of single heads, and which of them a cached latent expresses.
//!
//! Latent attention keeps one vector `c_t ∈ R^r` and one rotary key per token. Every head
//! derives its key and value from them (`x_t` is the hidden state, a row):
//!
//! ```text
//! c_t = norm(x_t A + a)
//! k_{t,h} = [c_t W^K_h | R_t(x_t A^R + a^R)]        v_{t,h} = c_t W^V_h
//! ```
//!
//! An edit of the latent changes the keys and values of all heads, and a cache stores it
//! as it is. An edit of one head is no latent: `H (d_k + d_v)` numbers have in general no
//! preimage of `r` numbers, and a head whose *input* was edited reads a latent of its own.
//! Attention then uses the keys and values themselves ([`MlaHistory::Expanded`]) in the
//! reference equations.
//!
//! # Edited head inputs
//!
//! A head that reads `x'_{t,h}` instead of `x_t` has the latent
//! `c'_{t,h} = norm(x'_{t,h} A + a)`, so
//!
//! ```text
//! k'_{t,h} − k_{t,h} = [(c'_{t,h} − c_t) W^K_h | R_t((x'_{t,h} − x_t) A^R)]
//! v'_{t,h} − v_{t,h} = (c'_{t,h} − c_t) W^V_h
//! ```
//!
//! and in the same way for the queries of a layer with a query bottleneck. The layer keeps
//! its own products and adds only these changes ([`MlaHeadChanges`]). They are evaluated in
//! F32, for the edited and the computed state in one product, so they are exactly zero for
//! every head and token that nobody edited; the sum is rounded once to the layer's dtype.

use burn::tensor::{DType, Tensor, backend::Backend};

use super::{MlaProjection, MultiLatentAttention};
use crate::{
    Error, Result,
    attention::heads::{HeadInputs, HeadProducts, add_head_change, project_head_change},
    intervention::{AttentionPoints, Hooks, Point},
    operations,
    position::{RotaryAngles, apply_rotary_to, interleaved_to_split_half},
    projection::{Projection, ProjectionRef},
};

/// What edited head inputs change in the keys and values of single heads.
///
/// All heads share the latent and the rotary key of a token, so a head that reads another
/// state cannot be described by them. [`MultiLatentAttention::project_with_hooks`] fills
/// this in for the actions at
/// [`AttentionPoints::key_input`] and [`AttentionPoints::value_input`], and attention adds
/// it to the expanded keys and values. A missing field changes nothing, and
/// [`Self::default`] has none. Every tensor is F32, whatever dtype the layer has.
#[derive(Clone, Debug)]
pub struct MlaHeadChanges<B: Backend> {
    /// Change of the content channels of the keys, `[batch, head, key, content]`.
    pub content_key: Option<Tensor<B, 4>>,
    /// Change of the positional channels of the keys, `[batch, head, key, rotary]`, in
    /// split-half layout; [`MlaProjection::with_rotary`] rotates it with the shared key.
    pub rotary_key: Option<Tensor<B, 4>>,
    /// Change of the values, `[batch, head, key, value]`.
    pub value: Option<Tensor<B, 4>>,
}

impl<B: Backend> Default for MlaHeadChanges<B> {
    /// Changes nothing: every head reads the shared latent and rotary key.
    fn default() -> Self {
        Self {
            content_key: None,
            rotary_key: None,
            value: None,
        }
    }
}

impl<B: Backend> MlaHeadChanges<B> {
    /// Whether every head reads the shared latent and rotary key.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.content_key.is_none() && self.rotary_key.is_none() && self.value.is_none()
    }

    /// Rotates the positional channels, whose keys sit at the positions of `angles`.
    ///
    /// # Errors
    ///
    /// Returns a shape error for tables of other keys.
    pub(super) fn rotated(mut self, angles: &RotaryAngles<B>) -> Result<Self> {
        self.rotary_key = self
            .rotary_key
            .map(|change| apply_rotary_to(change, angles))
            .transpose()?;
        Ok(self)
    }
}

/// Keys and values of every head, as the reference equations read them.
#[derive(Clone, Debug)]
pub(crate) struct ExpandedKeys<B: Backend> {
    /// Content channels and rotated positional channels, `[batch, head, key, content + rotary]`.
    pub(crate) keys: Tensor<B, 4>,
    /// Values, `[batch, head, key, value]`.
    pub(crate) values: Tensor<B, 4>,
}

/// What the queries of one call attend to.
#[derive(Clone, Debug)]
pub(crate) enum MlaHistory<B: Backend> {
    /// Compressed keys, from which every head derives its own.
    Latents {
        /// Normalized latents, `[batch, key, rank]`.
        latents: Tensor<B, 3>,
        /// Rotated keys that all heads share, `[batch, 1, key, rotary]`.
        rotary: Tensor<B, 4>,
    },
    /// Keys and values that may differ from those of any latent.
    Expanded(
        /// The keys and values of every head.
        ExpandedKeys<B>,
    ),
}

/// A projection after its points were emitted, ready for a kernel.
pub(crate) struct EmittedProjection<B: Backend> {
    /// The queries, the latent, and the shared rotary key, with all edits.
    pub(crate) projection: MlaProjection<B>,
    /// Keys and values of the projected tokens, if an action reads or changes them.
    pub(crate) expanded: Option<ExpandedKeys<B>>,
    /// Whether an action may have changed `expanded` to something no latent expresses.
    pub(crate) is_changed: bool,
}

impl<B: Backend> EmittedProjection<B> {
    /// Returns the projected tokens as the history of queries that attend to nothing else.
    ///
    /// Keys and values that were expanded for an action are used again.
    pub(crate) fn own_history(&self) -> MlaHistory<B> {
        match &self.expanded {
            Some(expanded) => MlaHistory::Expanded(expanded.clone()),
            None => MlaHistory::Latents {
                latents: self.projection.normalized_latent.clone(),
                rotary: self.projection.rotated_key.clone(),
            },
        }
    }
}

impl<B: Backend> MultiLatentAttention<B> {
    /// Projects query states for all heads, with what edits change for single ones.
    ///
    /// Returns `[batch, query, head · (content + rotary)]`. `inputs` are the states that the
    /// heads read, if an action changed them. The bottleneck of a low-rank query is emitted
    /// before the changes of single heads are added, because all heads share it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Checkpoint`] for projections that fit neither a direct nor a
    /// low-rank query, and the errors of the products and of the registered actions.
    pub(super) fn project_queries(
        &self,
        hidden: Tensor<B, 3>,
        inputs: Option<HeadInputs<B>>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let (projected, change) = match (
            &self.q_proj,
            &self.q_a_proj,
            &self.q_a_layernorm,
            &self.q_b_proj,
        ) {
            (Some(direct), None, None, None) => {
                let change = inputs.map(|inputs| {
                    project_head_change(inputs.difference(), ProjectionRef::from(direct))
                });
                (operations::linear(hidden, direct)?, change)
            }
            (None, Some(down), Some(norm), Some(up)) => {
                let latent = norm.forward(operations::linear(hidden, down)?);
                let latent = hooks.apply(points.query_latent(), latent)?;
                let change = inputs.map(|inputs| {
                    let change = change_of(inputs, |hidden| {
                        Ok(norm.forward(product_in_f32(hidden, down)?))
                    })?;
                    project_head_change(change, up.into())
                });
                (operations::linear(latent, up)?, change)
            }
            _ => {
                return Err(Error::Checkpoint(
                    "MLA query projection topology disagrees with q_lora_rank".into(),
                ));
            }
        };
        Ok(match change.transpose()? {
            Some(change) => add_head_change(projected, change),
            None => projected,
        })
    }

    /// Returns what edited key and value inputs change; see the [module documentation](self).
    ///
    /// The rotary change is in split-half layout and not rotated yet.
    ///
    /// # Errors
    ///
    /// Returns the errors of the products, for example of an adapter that does not fit.
    pub(super) fn head_changes(
        &self,
        key: Option<HeadInputs<B>>,
        value: Option<HeadInputs<B>>,
    ) -> Result<MlaHeadChanges<B>> {
        let (content, value_width) = (self.config.qk_nope_head_dim, self.config.value_head_dim);
        let mut changes = MlaHeadChanges::default();
        if let Some(inputs) = key {
            let (latent, rotary) = self.compressed_change(inputs)?;
            let expanded = project_head_change(latent, (&self.kv_b_proj).into())?;
            changes.content_key = Some(expanded.narrow(3, 0, content));
            changes.rotary_key = Some(interleaved_to_split_half(rotary)?);
        }
        if let Some(inputs) = value {
            let (latent, _) = self.compressed_change(inputs)?;
            let expanded = project_head_change(latent, (&self.kv_b_proj).into())?;
            changes.value = Some(expanded.narrow(3, content, value_width));
        }
        Ok(changes)
    }

    /// Returns the changes `[batch, head, key, rank]` and `[batch, head, key, rotary]` of the compressed keys.
    ///
    /// The latent's is taken after the norm. The rotary key keeps the checkpoint's
    /// interleaved layout.
    fn compressed_change(&self, inputs: HeadInputs<B>) -> Result<(Tensor<B, 4>, Tensor<B, 4>)> {
        let (rank, rotary) = (self.config.kv_lora_rank, self.config.qk_rope_head_dim);
        let change = change_of(inputs, |hidden| {
            let compressed = product_in_f32(hidden, &self.kv_a_proj_with_mqa)?;
            let latent = compressed.clone().narrow(3, 0, rank);
            let latent = self.kv_a_layernorm.forward(latent);
            let rotary = compressed.narrow(3, rank, rotary);
            Ok(Tensor::cat(vec![latent, rotary], 3))
        })?;
        Ok((
            change.clone().narrow(3, 0, rank),
            change.narrow(3, rank, rotary),
        ))
    }

    /// Expands compressed keys into the keys and values of every head and adds `changes`.
    ///
    /// `latents` is `[batch, key, rank]` and `rotary` `[batch, 1, key, rotary]`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::expand_latents`].
    pub(crate) fn expand_keys(
        &self,
        latents: Tensor<B, 3>,
        rotary: Tensor<B, 4>,
        changes: &MlaHeadChanges<B>,
    ) -> Result<ExpandedKeys<B>> {
        let [batch, keys, _] = latents.dims();
        let width = self.config.qk_rope_head_dim;
        let (content, values) = self.expand_latents(latents)?;
        let rotary = rotary.expand([batch, self.config.num_heads, keys, width]);
        let content = add_change(content, changes.content_key.as_ref());
        let rotary = add_change(rotary, changes.rotary_key.as_ref());
        Ok(ExpandedKeys {
            keys: Tensor::cat(vec![content, rotary], 3),
            values: add_change(values, changes.value.as_ref()),
        })
    }

    /// Emits the latent, the queries, and the keys and values of a rotated projection.
    ///
    /// The kernels read what this returns. Keys and values are expanded only for an action
    /// that reads or changes them; otherwise hooks learn their shapes, and a kernel can work
    /// on the latents alone. A capture does not count as a change, and the kernels read the
    /// same tensors with it as without it.
    ///
    /// # Errors
    ///
    /// Returns the errors of the registered actions.
    pub(crate) fn emit_projection(
        &self,
        mut projection: MlaProjection<B>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<EmittedProjection<B>> {
        let [batch, heads, queries, content] = projection.query_content.dims();
        let rotary = self.config.qk_rope_head_dim;
        let dtype = projection.query_content.dtype();
        let device = projection.query_content.device();
        projection.normalized_latent =
            emit(points.kv_latent(), projection.normalized_latent, hooks)?;
        if hooks.needs_point(points.query().info()) {
            let query = hooks.apply(points.query(), projection.query())?;
            if hooks.is_edited(points.query().info()) {
                projection.query_content = query.clone().narrow(3, 0, content);
                projection.query_rotary = query.narrow(3, content, rotary);
            }
        } else {
            let shape = [batch, heads, queries, content + rotary];
            hooks.skip_point(points.query(), shape, dtype, &device)?;
        }
        let (key, value) = (points.key(), points.value());
        let is_changed = !projection.head_changes.is_empty()
            || hooks.is_edited(key.info())
            || hooks.is_edited(value.info());
        let keys = projection.normalized_latent.dims()[1];
        if !is_changed && !hooks.needs_point(key.info()) && !hooks.needs_point(value.info()) {
            let shape = [batch, heads, keys, content + rotary];
            hooks.skip_point(key, shape, dtype, &device)?;
            let shape = [batch, heads, keys, self.config.value_head_dim];
            hooks.skip_point(value, shape, dtype, &device)?;
            return Ok(EmittedProjection {
                projection,
                expanded: None,
                is_changed: false,
            });
        }
        let expanded = self.expand_keys(
            projection.normalized_latent.clone(),
            projection.rotated_key.clone(),
            &projection.head_changes,
        )?;
        let expanded = ExpandedKeys {
            keys: emit(key, expanded.keys, hooks)?,
            values: emit(value, expanded.values, hooks)?,
        };
        Ok(EmittedProjection {
            projection,
            expanded: Some(expanded),
            is_changed,
        })
    }
}

/// Emits an activation and returns the tensor itself unless an action may have changed it.
///
/// A capture reads a copy whose padding is zero, and that copy can lie in memory in another
/// order. The order decides in which sequence some CPU kernels add products, so continuing
/// with the copy could change the last bit of a result.
fn emit<B: Backend, const D: usize>(
    point: Point<D>,
    activation: Tensor<B, D>,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, D>> {
    let is_edited = hooks.is_edited(point.info());
    let emitted = hooks.apply(point, activation.clone())?;
    Ok(if is_edited { emitted } else { activation })
}

/// Returns `f(x'_h) − f(x)` in F32, `[batch, head, token, width]`.
///
/// `f` maps every token by itself. It receives both states as heads of one batch: a head and
/// a token that nobody edited then go through the same kernel in the same layout twice, and
/// their difference is exactly zero on every backend. Batch rows keep their places, so an
/// adapter with a scale per row finds the scale of each.
///
/// # Errors
///
/// Returns the errors of `f`.
fn change_of<B: Backend>(
    inputs: HeadInputs<B>,
    f: impl FnOnce(Tensor<B, 4>) -> Result<Tensor<B, 4>>,
) -> Result<Tensor<B, 4>> {
    let heads = inputs.read.dims()[1];
    let both = [inputs.read, inputs.computed].map(|states| states.cast(DType::F32));
    let mapped = f(Tensor::cat(both.to_vec(), 1))?;
    Ok(mapped.clone().narrow(1, 0, heads) - mapped.narrow(1, heads, heads))
}

/// Returns `x W + b` of a projection for F32 states `x = [batch, head, token, channel]`.
///
/// Adapters are part of `W`, and a packed weight is unpacked.
///
/// # Errors
///
/// Returns the errors of [`HeadProducts::of_input`] and [`HeadProducts::multiply`].
fn product_in_f32<B: Backend>(
    states: Tensor<B, 4>,
    projection: &Projection<B>,
) -> Result<Tensor<B, 4>> {
    let product = HeadProducts::of_input(projection, 1, DType::F32)?.multiply(states)?;
    Ok(match ProjectionRef::from(projection).bias() {
        Some(bias) => product + bias.cast(DType::F32).unsqueeze(),
        None => product,
    })
}

/// Adds an F32 change to a tensor of any dtype and rounds the sum once.
fn add_change<B: Backend>(tensor: Tensor<B, 4>, change: Option<&Tensor<B, 4>>) -> Tensor<B, 4> {
    match change {
        Some(change) => {
            let dtype = tensor.dtype();
            (tensor.cast(DType::F32) + change.clone()).cast(dtype)
        }
        None => tensor,
    }
}

#[cfg(test)]
#[path = "expansion_tests.rs"]
pub(super) mod tests;
