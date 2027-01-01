//! Normalization operators and their placement around one residual branch.
//!
//! A residual branch with sublayer `F` and normalization `N` is evaluated in
//! one of four topologies:
//!
//! | layout | output | parameters |
//! | --- | --- | --- |
//! | identity | `x + F(x)` | none |
//! | pre | `x + F(N(x))` | `before` |
//! | post | `N(x + F(x))` | `after` |
//! | sandwich | `x + N_after(F(N_before(x)))` | `before`, `after` |
//!
//! The layout is encoded entirely by which of the two optional norms exist, so
//! no flag can disagree with the allocated parameters and every combination
//! has exactly one meaning. Normalization acts on the channel axis of
//! `[batch, token, hidden]` states and preserves shape, dtype, and device.
//!
//! [`NormLayout::run_branch`] evaluates such a branch with its activation points. In
//! every layout the branch's output point holds exactly what the residual stream
//! receives, so that residual stream and branches add up: a sandwich's `N_after` has
//! already been applied there. A post norm acts on the sum instead, after that point.

use burn::{
    module::Module,
    tensor::{Tensor, backend::Backend},
};

use crate::{
    Error, Result,
    architecture::{ComponentNorms, NormPlacement, NormalizationSpec},
    intervention::{Component, Hooks, Point, PointInfo, Stack},
    normalization::{LayerNorm, LayerNormConfig, NormRef, RmsNorm, RmsNormConfig},
};

/// Runtime normalization supporting both scale-only RMS and mean-subtracting LayerNorm.
#[derive(Module, Debug)]
pub enum ModularNorm<B: Backend> {
    /// Crate-native RMS normalization, including zero-centered checkpoint weights.
    Rms(
        /// RMS normalization parameters and epsilon for the residual width.
        RmsNorm<B>,
    ),
    /// LayerNorm with an optional learned additive bias.
    Layer(
        /// Mean-centering layer normalization parameters and epsilon.
        LayerNorm<B>,
    ),
}

impl<B: Backend> ModularNorm<B> {
    /// Initializes the exact normalization convention requested by a specification.
    pub fn init(spec: NormalizationSpec, hidden_size: usize, device: &B::Device) -> Result<Self> {
        spec.validate("custom.normalization")?;
        if hidden_size == 0 {
            return Err(Error::configuration(
                "custom.normalization.hidden_size",
                "must be non-zero",
            ));
        }
        match spec {
            NormalizationSpec::Rms {
                epsilon,
                zero_centered,
            } => RmsNormConfig::new(hidden_size)
                .with_epsilon(epsilon)
                .with_zero_centered(zero_centered)
                .init(device)
                .map(Self::Rms),
            NormalizationSpec::Layer { epsilon, bias } => LayerNormConfig::new(hidden_size)
                .with_epsilon(epsilon)
                .with_bias(bias)
                .init(device)
                .map(Self::Layer),
        }
    }

    /// Normalizes the final channel of a `[batch, sequence, hidden]` tensor.
    pub fn forward(&self, hidden: Tensor<B, 3>) -> Tensor<B, 3> {
        NormRef::from(self).forward(hidden)
    }

    /// Normalizes and emits every token's divisor at `point`; without a point, only normalizes.
    ///
    /// # Errors
    ///
    /// Returns the errors of the registered actions.
    pub fn forward_with_hooks(
        &self,
        hidden: Tensor<B, 3>,
        point: Option<Point<3>>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        match point {
            Some(point) => NormRef::from(self).forward_with_hooks(hidden, point, hooks),
            None => Ok(self.forward(hidden)),
        }
    }
}

impl<'a, B: Backend> From<&'a ModularNorm<B>> for NormRef<'a, B> {
    /// Borrows the norm that the module holds.
    fn from(norm: &'a ModularNorm<B>) -> Self {
        match norm {
            ModularNorm::Rms(norm) => Self::Rms(norm),
            ModularNorm::Layer(norm) => Self::Layer(norm),
        }
    }
}

/// Applies the final norm of a stack and emits both of its points.
///
/// # Errors
///
/// Returns the errors of the registered actions.
pub(super) fn normalize_final<B: Backend>(
    norm: &ModularNorm<B>,
    hidden: Tensor<B, 3>,
    stack: Stack,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, 3>> {
    let hidden = norm.forward_with_hooks(hidden, Some(stack.final_norm_scale()), hooks)?;
    hooks.apply(stack.final_norm(), hidden)
}

/// Lists the points of [`normalize_final`] for a stack with `width` channels, in emission order.
pub(super) fn final_points(stack: Stack, width: usize) -> Vec<PointInfo> {
    vec![
        stack.final_norm_scale().with_channels(1),
        stack.final_norm().with_channels(width),
    ]
}

/// Before/after normalization parameters for one residual sublayer.
///
/// See the module documentation for the four layouts; which norms are present
/// fully determines the computation.
#[derive(Module, Debug)]
pub struct NormLayout<B: Backend> {
    /// Normalization applied to the sublayer input (pre and sandwich layouts).
    before: Option<ModularNorm<B>>,
    /// Normalization applied after the sublayer (post and sandwich layouts).
    after: Option<ModularNorm<B>>,
}

impl<B: Backend> NormLayout<B> {
    /// Allocates exactly the normalization parameters implied by one placement.
    pub fn init(
        spec: NormalizationSpec,
        placement: NormPlacement,
        hidden_size: usize,
        device: &B::Device,
    ) -> Result<Self> {
        let before = matches!(placement, NormPlacement::Pre | NormPlacement::Sandwich)
            .then(|| ModularNorm::init(spec, hidden_size, device))
            .transpose()?;
        let after = matches!(placement, NormPlacement::Post | NormPlacement::Sandwich)
            .then(|| ModularNorm::init(spec, hidden_size, device))
            .transpose()?;
        Ok(Self { before, after })
    }

    /// Creates an explicit unnormalized residual branch, `x + F(x)`.
    pub fn identity() -> Self {
        Self {
            before: None,
            after: None,
        }
    }

    /// Applies the optional normalization immediately before a sublayer.
    ///
    /// This never fails; the `Result` keeps the signature stable for
    /// composition code that propagates errors uniformly.
    pub fn prepare(&self, hidden: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        Ok(match &self.before {
            Some(norm) => norm.forward(hidden),
            None => hidden,
        })
    }

    /// Combines a sublayer value with its residual according to the layout.
    ///
    /// `Pre` and identity compute `x + F`; `Post` computes `N(x + F)`;
    /// sandwich normalization computes `x + N_after(F)`, the form used by
    /// sandwich-normalized decoders such as Muse Glimmer. This never fails.
    pub fn finish(&self, residual: Tensor<B, 3>, mixed: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        Ok(match (&self.before, &self.after) {
            (_, None) => residual + mixed,
            (None, Some(post)) => post.forward(residual + mixed),
            (Some(_), Some(sandwich)) => residual + sandwich.forward(mixed),
        })
    }

    /// Evaluates one residual branch with its points and returns the new residual.
    ///
    /// `compute` is the sublayer `F`. In this order the branch
    ///
    /// 1. applies the norm of a pre or sandwich layout, whose divisor it emits at
    ///    [`Component::norm_scale`];
    /// 2. emits [`Component::input`] and runs `compute`, which emits its own points;
    /// 3. applies the output norm of a sandwich, whose divisor it emits at
    ///    [`Component::post_norm_scale`];
    /// 4. emits [`Component::output`] and adds it to `residual`;
    /// 5. normalizes the sum in a post layout, whose divisor it emits at
    ///    [`Component::norm_scale`].
    ///
    /// An added layer can replace or wrap `compute` together with the norm of step 3; see
    /// [`Hooks::around`]. [`Self::branch_points`] lists the points.
    ///
    /// # Errors
    ///
    /// Returns the errors of `compute` and of the registered actions.
    pub fn run_branch(
        &self,
        residual: Tensor<B, 3>,
        branch: Component,
        hooks: &mut Hooks<'_, B>,
        compute: impl FnOnce(Tensor<B, 3>, &mut Hooks<'_, B>) -> Result<Tensor<B, 3>>,
    ) -> Result<Tensor<B, 3>> {
        let input = match &self.before {
            Some(norm) => norm.forward_with_hooks(residual.clone(), branch.norm_scale(), hooks)?,
            None => residual.clone(),
        };
        let input = hooks.apply(branch.input(), input)?;
        let output = hooks.around(branch, input, |input, hooks| {
            let output = compute(input, hooks)?;
            match self.output_norm() {
                Some(norm) => norm.forward_with_hooks(output, branch.post_norm_scale(), hooks),
                None => Ok(output),
            }
        })?;
        let sum = residual + hooks.apply(branch.output(), output)?;
        match self.sum_norm() {
            Some(norm) => norm.forward_with_hooks(sum, branch.norm_scale(), hooks),
            None => Ok(sum),
        }
    }

    /// Lists the points of [`Self::run_branch`] in emission order.
    ///
    /// `inner` are the points of the branch's computation, and `width` is the number of
    /// channels of the residual stream.
    pub fn branch_points(
        &self,
        branch: Component,
        width: usize,
        inner: Vec<PointInfo>,
    ) -> Vec<PointInfo> {
        let divisor = |norm: Option<&ModularNorm<B>>, point: Option<Point<3>>| {
            norm.and(point).map(|point| point.with_channels(1))
        };
        let mut points = Vec::with_capacity(inner.len() + 4);
        points.extend(divisor(self.before.as_ref(), branch.norm_scale()));
        points.push(branch.input().with_channels(width));
        points.extend(inner);
        points.extend(divisor(self.output_norm(), branch.post_norm_scale()));
        points.push(branch.output().with_channels(width));
        points.extend(divisor(self.sum_norm(), branch.norm_scale()));
        points
    }

    /// Returns the norms by the place at which [`Self::run_branch`] applies them.
    pub(super) fn norms(&self) -> ComponentNorms<'_, B> {
        ComponentNorms {
            input: self.before.as_ref().map(Into::into),
            output: self.output_norm().map(Into::into),
            sum: self.sum_norm().map(Into::into),
        }
    }

    /// Returns the norm of the branch's output, which only a sandwich has.
    fn output_norm(&self) -> Option<&ModularNorm<B>> {
        self.before.as_ref().and(self.after.as_ref())
    }

    /// Returns the norm of residual plus output, which only a post layout has.
    fn sum_norm(&self) -> Option<&ModularNorm<B>> {
        match self.before {
            Some(_) => None,
            None => self.after.as_ref(),
        }
    }
}

#[cfg(test)]
#[path = "norm_tests.rs"]
/// Normalization construction contracts.
mod tests;
