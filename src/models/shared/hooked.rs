//! What the hooked passes of pre-normalized decoders have in common.
//!
//! A block of such a decoder consists of residual branches
//!
//! ```text
//! x' = x + F(N(x)),      N(x) = g x / s(x)
//! ```
//!
//! whose `F` is a sequence mixer or a feed-forward network. [`run_branch`] evaluates
//! `F(N(x))` and emits what surrounds `F`: the divisor `s` of the norm, the input `N(x)`,
//! and the output, which is what the residual stream receives. [`branch_points`] lists the
//! same points around those of `F`. Both derive them from the [`Component`] that names the
//! branch, so a block says which branches it has and nothing else about them.
//! [`normalize_final`] and [`final_points`] do the same for the norm after the last block.

use burn::tensor::{Tensor, backend::Backend};

use crate::{
    Result,
    intervention::{Component, Hooks, PointInfo, Stack},
    normalization::RmsNorm,
};

/// Evaluates `F(N(x))` of one residual branch, where `component` names `F`.
///
/// `residual` is `x`, `[batch, token, d]`, and `norm` is `N`. Layers that a consumer added
/// may replace or wrap `compute`, which is `F` and emits its own points. The caller adds
/// the result to `x`.
///
/// # Errors
///
/// Returns the errors of `compute`, of the registered actions, and of added layers.
pub(crate) fn run_branch<'a, B: Backend>(
    component: Component,
    norm: &RmsNorm<B>,
    residual: Tensor<B, 3>,
    hooks: &mut Hooks<'a, B>,
    compute: impl FnOnce(Tensor<B, 3>, &mut Hooks<'a, B>) -> Result<Tensor<B, 3>>,
) -> Result<Tensor<B, 3>> {
    let input = match component.norm_scale() {
        Some(scale) => norm.forward_with_hooks(residual, scale, hooks)?,
        // Only a whole block has no norm of its own.
        None => norm.forward(residual),
    };
    let input = hooks.apply(component.input(), input)?;
    let output = hooks.around(component, input, compute)?;
    hooks.apply(component.output(), output)
}

/// Lists the points of [`run_branch`] in emission order, with `inner` as those of `F`.
///
/// `width` is the number `d` of residual channels.
pub(crate) fn branch_points(
    component: Component,
    width: usize,
    inner: Vec<PointInfo>,
) -> Vec<PointInfo> {
    let scale = component.norm_scale();
    let mut points = Vec::with_capacity(inner.len() + 3);
    points.extend(scale.map(|scale| scale.with_channels(1)));
    points.push(component.input().with_channels(width));
    points.extend(inner);
    points.push(component.output().with_channels(width));
    points
}

/// Applies the norm after the last decoder block and emits its divisor and its result.
///
/// # Errors
///
/// Returns the errors of the registered actions.
pub(crate) fn normalize_final<B: Backend>(
    norm: &RmsNorm<B>,
    hidden: Tensor<B, 3>,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, 3>> {
    let scale = Stack::Decoder.final_norm_scale();
    let hidden = norm.forward_with_hooks(hidden, scale, hooks)?;
    hooks.apply(Stack::Decoder.final_norm(), hidden)
}

/// Lists the points of [`normalize_final`] in emission order, for `width` channels.
pub(crate) fn final_points(width: usize) -> [PointInfo; 2] {
    [
        Stack::Decoder.final_norm_scale().with_channels(1),
        Stack::Decoder.final_norm().with_channels(width),
    ]
}

#[cfg(test)]
#[path = "hooked_tests.rs"]
mod tests;
