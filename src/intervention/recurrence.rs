//! Points inside a recurrent mixer: what each token writes, what the state forgets, and
//! what the token reads back.
//!
//! Attention keeps the keys and values of all earlier tokens. A recurrent mixer keeps one
//! matrix `S` per head instead, and each token changes it in one step:
//!
//! | step | [Gated DeltaNet](crate::delta_net) | [Mamba-2](crate::mamba2) |
//! | --- | --- | --- |
//! | forget | `S' = d_t S_{t-1}` | `S' = d_t S_{t-1}` |
//! | write | `S_t = S' + k_t (β_t (v_t - k_tᵀ S'))ᵀ` | `S_t = S' + Δ_t v_t B_tᵀ` |
//! | read | `y_t = q_tᵀ S_t / sqrt(d_k)` | `y_t = S_t C_t + D v_t` |
//! | gate | `o_t = norm(y_t) * γ_t` | `o_t = norm(y_t * γ_t)` |
//!
//! `*` multiplies channel by channel. The value `v_t` is `x_t` in the documentation of Mamba-2.
//!
//! [`RecurrencePoints`] names these quantities. What means the same in both mixers has one
//! name; the rest exists in one of them only:
//!
//! | point | symbol | Gated DeltaNet | Mamba-2 |
//! | --- | --- | --- | --- |
//! | [`query`](RecurrencePoints::query) | `q_t` | yes | |
//! | [`key`](RecurrencePoints::key) | `k_t` | yes | |
//! | [`value`](RecurrencePoints::value) | `v_t` | yes | yes |
//! | [`write`](RecurrencePoints::write) | `B_t` | | yes |
//! | [`read`](RecurrencePoints::read) | `C_t` | | yes |
//! | [`time_step`](RecurrencePoints::time_step) | `Δ_t` | | yes |
//! | [`decay`](RecurrencePoints::decay) | `d_t` | yes | yes |
//! | [`write_strength`](RecurrencePoints::write_strength) | `β_t` | yes | |
//! | [`head_output`](RecurrencePoints::head_output) | `y_t` | yes | yes |
//! | [`output_gate`](RecurrencePoints::output_gate) | `γ_t` | yes | yes |
//!
//! # How far a token reaches
//!
//! What token `s` wrote is still in the state at token `t`, multiplied by
//! `d_{s+1} ... d_t`. In Mamba-2 nothing else happens to it, so the mixer is attention with the
//! pattern `(C_t · B_s) d_{s+1} ... d_t Δ_s`, plus `D v_t` for the token itself. In Gated
//! DeltaNet later tokens also correct what they find under their key.
//!
//! The state is not the only way from one token to the next. A causal convolution before the
//! recurrence mixes each token with the last few ones. The queries, keys, values, writes, and
//! reads lie behind it, while the decay, the write strength, the time step, and the output gate
//! depend on their own token alone. An edit that cuts the state at a token leaves the
//! convolution in place.
//!
//! # Edits
//!
//! | edit of token `t` | effect |
//! | --- | --- |
//! | `write_strength = 0`, or `write = 0` in Mamba-2 | the token writes nothing; the state still decays |
//! | `decay = 1` | nothing in the state fades at this token |
//! | `decay = 0` | everything before the token is gone from the state |
//! | `write_strength = 0` and `decay = 1`, or `time_step = 0` in Mamba-2 | the state passes the token as if it was not there |
//!
//! `value = 0` is something else in Gated DeltaNet: the token then replaces what the state
//! holds under its key by zero.
//!
//! In a cached pass these edits act on the state that the cache keeps, and through it on
//! every later token.
//!
//! # Layout and exactness
//!
//! Mixers compute token by token, `[batch, token, head, ..]`. The points have the layout of
//! attention, `[batch, head, token, ..]`, whichever algorithm runs: a mixer that evaluates a
//! prompt in chunks emits them once for all of its tokens. A pass that only looks carries on
//! with the tensors it computed, bit for bit. Padding reads zero at every point and takes no
//! edit; no recurrent time passes there.

use burn::tensor::{Bool, DType, Tensor, backend::Backend};

use super::{Axis, Hooks, Layer, PER_HEAD, Point};
use crate::{Result, layout};

/// Axes of one number per head and token.
const PER_STEP: [Axis; 3] = [Axis::Batch, Axis::Head, Axis::Token];

/// Typed points of a recurrent mixer; get them from [`Layer::recurrence`].
///
/// ```
/// use burn::backend::Flex;
/// use transformers::intervention::{Hooks, Layer};
///
/// let state = Layer::decoder(3).recurrence();
/// let mut hooks = Hooks::<Flex>::new();
/// // Record how fast each head forgets, then cut its memory before token 7.
/// let decays = hooks.capture(state.decay());
/// hooks.edit(state.decay().token(7), |decay| decay.zeros_like());
/// ```
///
/// [`GatedDeltaNet::activation_points`](crate::delta_net::GatedDeltaNet::activation_points)
/// and [`Mamba2::activation_points`](crate::mamba2::Mamba2::activation_points) list what each
/// mixer emits. The module documentation of [`crate::delta_net`] and [`crate::mamba2`]
/// defines the symbols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrencePoints {
    /// Layer whose mixer emits the points.
    layer: Layer,
}

impl RecurrencePoints {
    /// Addresses the recurrent mixer of `layer`.
    pub(super) const fn new(layer: Layer) -> Self {
        Self { layer }
    }

    /// Builds a point of this mixer.
    ///
    /// The names lie below `attention.`, because the mixer is the layer's
    /// [`attention`](Layer::attention) component: a layer that replaces it replaces them.
    fn point<const D: usize>(self, name: &str, axes: [Axis; D]) -> Point<D> {
        self.layer
            .point(&format!("attention.recurrence.{name}"), axes)
    }

    /// Queries `q_t` of Gated DeltaNet, `[batch, head, token, channel]` in F32.
    ///
    /// They come after the causal convolution, SiLU, and the normalization
    /// `x / sqrt(sum(x²) + ε)`, so their length is one, or a little less for a tiny `x`. The
    /// token reads `y_t = q_tᵀ S_t / sqrt(d_k)`: a query matters only for its own token.
    /// Mamba-2 reads with [`read`](Self::read).
    ///
    /// The mixer projects fewer key heads than value heads if it is configured so. This point
    /// has one query for every value head, equal within a group.
    pub fn query(self) -> Point<4> {
        self.point("query", PER_HEAD)
    }

    /// Keys `k_t` of Gated DeltaNet, `[batch, head, token, channel]` in F32.
    ///
    /// Normalized like those of [`Self::query`]. A token first looks up what the state holds
    /// under its key, `k_tᵀ S'`, and then writes the difference to its value there. A key of
    /// length one and a strength of one leave exactly `v_t` under `k_t`. Mamba-2 adds to the
    /// state without looking, along [`write`](Self::write).
    pub fn key(self) -> Point<4> {
        self.point("key", PER_HEAD)
    }

    /// Values `v_t` that the tokens have to store, `[batch, head, token, channel]`.
    ///
    /// They come after the causal convolution and SiLU, in F32 in Gated DeltaNet and in the
    /// dtype of the activations in Mamba-2. There the value also reaches the output of its own
    /// token directly, as `D v_t`.
    pub fn value(self) -> Point<4> {
        self.point("value", PER_HEAD)
    }

    /// Write vectors `B_t` of Mamba-2, `[batch, group, token, state]` in the dtype of the
    /// activations.
    ///
    /// The token adds `Δ_t v_t B_tᵀ` to the state. All heads of a group share one vector, so
    /// the head axis of this point counts the groups. If one reads Mamba-2 as attention, `B_t`
    /// is the key and [`read`](Self::read) the query.
    pub fn write(self) -> Point<4> {
        self.point("write", PER_HEAD)
    }

    /// Read vectors `C_t` of Mamba-2, `[batch, group, token, state]` in the dtype of the
    /// activations.
    ///
    /// The token reads `S_t C_t`. A group shares one vector, as in [`Self::write`].
    pub fn read(self) -> Point<4> {
        self.point("read", PER_HEAD)
    }

    /// Time step `Δ_t` of Mamba-2, `[batch, head, token]` in the dtype of the activations.
    ///
    /// How much time passes at the token, after softplus and the clamp of the model. It sets
    /// both how much the state forgets, `d_t = exp(Δ_t A)`, and how strongly the token writes,
    /// `Δ_t v_t B_tᵀ`, so an edit changes both. [`Self::decay`] follows from it and can be
    /// changed alone. With `Δ_t = 0` the state passes the token unchanged.
    pub fn time_step(self) -> Point<3> {
        self.point("time_step", PER_STEP)
    }

    /// The factor `d_t` that the state keeps at a token, `[batch, head, token]` in F32.
    ///
    /// The state becomes `d_t S_{t-1}` before token `t` writes. Gated DeltaNet computes
    /// `d_t = exp(g_t)` with `g_t = -exp(A_log) softplus(a_t + b)`, and Mamba-2
    /// `d_t = exp(Δ_t A)` with `A = -exp(A_log)`; both lie between zero and one. An edit may
    /// set any finite number. One stops forgetting. Zero removes everything before the token
    /// from the state, exactly.
    ///
    /// The mixers compute the logarithm and add logarithms where they need the product over
    /// several tokens. After an edit, and with
    /// [`capture_with_grad`](Hooks::capture_with_grad), they multiply the factors themselves,
    /// so the other tokens may differ in the last bits.
    pub fn decay(self) -> Point<3> {
        self.point("decay", PER_STEP)
    }

    /// Write strength `β_t` of Gated DeltaNet, `[batch, head, token]` in F32.
    ///
    /// The part of the difference between `v_t` and what is under `k_t` that the token writes:
    /// `β_t = sigmoid(b_t)`, between zero and one. Zero keeps the token out of the state, while
    /// [`Self::decay`] still applies.
    pub fn write_strength(self) -> Point<3> {
        self.point("write_strength", PER_STEP)
    }

    /// What each head reads from the state, `[batch, head, token, channel]`.
    ///
    /// `y_t = q_tᵀ S_t / sqrt(d_k)` in Gated DeltaNet, in the dtype of the activations, and
    /// `y_t = S_t C_t + D v_t` in Mamba-2, in F32; both before the gated norm. It takes the
    /// place of attention's [`head_context`](super::AttentionPoints::head_context). The state
    /// does not depend on it, so an edit changes only the output of its own token.
    pub fn head_output(self) -> Point<4> {
        self.point("head_output", PER_HEAD)
    }

    /// Factor `γ_t = SiLU(z_t)` of the output gate, `[batch, head, token, channel]` in F32.
    ///
    /// It multiplies [`Self::head_output`]: after the norm in Gated DeltaNet and before it in
    /// Mamba-2.
    pub fn output_gate(self) -> Point<4> {
        self.point("output_gate", PER_HEAD)
    }
}

/// The hooks of one recurrent mixer during one pass.
///
/// It converts between the token-major layout of the mixers and the head-major one of the
/// points, and hands back an activation only if something may have changed it.
pub(crate) struct RecurrenceHooks<'h, 'a, B: Backend> {
    /// Actions and added layers of the executing pass.
    hooks: &'h mut Hooks<'a, B>,
    /// Addresses of the mixer's points.
    points: RecurrencePoints,
    /// Which `[batch, token]` columns hold a token; `None` when all do.
    valid: Option<Tensor<B, 2, Bool>>,
    /// Where the mixer computes.
    device: B::Device,
}

impl<'h, 'a, B: Backend> RecurrenceHooks<'h, 'a, B> {
    /// Joins the hooks of a pass with the addresses, the tokens, and the device of one mixer.
    pub(crate) const fn new(
        points: RecurrencePoints,
        valid: Option<Tensor<B, 2, Bool>>,
        device: B::Device,
        hooks: &'h mut Hooks<'a, B>,
    ) -> Self {
        Self {
            hooks,
            points,
            valid,
            device,
        }
    }

    /// Returns the addresses of the mixer's points.
    pub(crate) const fn points(&self) -> RecurrencePoints {
        self.points
    }

    /// Shows an activation that the mixer itself does not compute, and returns it if something
    /// may have changed it.
    ///
    /// `derive` runs only when something needs the point. It returns the activation in the
    /// layout of the mixer, `[batch, token, head, ..]`, which `shape` and `dtype` describe.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Hooks::apply`].
    pub(crate) fn show_derived<const D: usize>(
        &mut self,
        point: Point<D>,
        mut shape: [usize; D],
        dtype: DType,
        derive: impl FnOnce() -> Tensor<B, D>,
    ) -> Result<Option<Tensor<B, D>>> {
        if !self.hooks.needs_point(point.info()) {
            shape.swap(1, 2);
            self.hooks.skip_point(point, shape, dtype, &self.device)?;
            return Ok(None);
        }
        let edited = self.hooks.is_edited(point.info());
        let shown = derive().swap_dims(1, 2);
        let shown = emit_masked(self.hooks, point, shown, self.valid.as_ref())?;
        Ok(edited.then(|| shown.swap_dims(1, 2)))
    }

    /// Sets every head of the padded tokens of a `[batch, token, head]` activation to `value`.
    ///
    /// Points read zero there, which is not what every quantity means at a token that does
    /// not exist.
    pub(crate) fn fill_padding(&self, stored: Tensor<B, 3>, value: f64) -> Tensor<B, 3> {
        let Some(valid) = &self.valid else {
            return stored;
        };
        let shape = stored.dims();
        let padding = layout::insert_axis::<_, 2, 3, _>(valid.clone().bool_not(), 2);
        stored.mask_fill(padding.expand(shape), value)
    }
}

/// Emits a `[batch, head, token, ..]` activation, whose padding is zero and stays zero after
/// every edit.
///
/// `valid` tells which `[batch, token]` columns hold a token.
fn emit_masked<B: Backend, const D: usize>(
    hooks: &mut Hooks<'_, B>,
    point: Point<D>,
    tensor: Tensor<B, D>,
    valid: Option<&Tensor<B, 2, Bool>>,
) -> Result<Tensor<B, D>> {
    let Some(valid) = valid else {
        return hooks.apply(point, tensor);
    };
    let mut shape = [1; D];
    [shape[0], shape[2]] = valid.dims();
    let padding = layout::reshape(valid.clone().bool_not(), shape).expand(tensor.dims());
    let zeroed = tensor.mask_fill(padding.clone(), 0.0);
    hooks.apply_constrained(point, zeroed, |edited| {
        Ok(edited.mask_fill(padding.clone(), 0.0))
    })
}

/// Shows a `[batch, token, head, ..]` activation to the hooks, if there are any, and returns
/// the one to carry on with.
///
/// That is `stored` itself unless something may have changed it.
///
/// # Errors
///
/// Returns the errors of [`Hooks::apply`].
pub(crate) fn show<B: Backend, const D: usize>(
    hooks: &mut Option<RecurrenceHooks<'_, '_, B>>,
    point: fn(RecurrencePoints) -> Point<D>,
    stored: Tensor<B, D>,
) -> Result<Tensor<B, D>> {
    let Some(hooks) = hooks else {
        return Ok(stored);
    };
    let point = point(hooks.points());
    let (shape, dtype) = (stored.dims(), stored.dtype());
    let edited = hooks.show_derived(point, shape, dtype, || stored.clone())?;
    Ok(edited.unwrap_or(stored))
}

#[cfg(test)]
#[path = "recurrence_tests.rs"]
mod tests;
