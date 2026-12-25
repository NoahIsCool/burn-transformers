//! One heterogeneous residual block and its single execution path.
//!
//! A block factors into a sequence mixer `M`, an optional cross-attention
//! branch `X`, and an optional feed-forward branch `F`, each wrapped by its own
//! normalization layout ([`NormLayout`]):
//!
//! ```text
//! h1 = R_m(x,  M(N_m(x)))          mixer branch
//! h2 = R_x(h1, X(N_x(h1), source)) cross-attention (seq2seq decoders only)
//! y  = R_f(h2, F(N_f(h2)))         feed-forward branch (absent for attention-only blocks)
//! ```
//!
//! where `R` is the residual combination of the layout (pre, post, sandwich,
//! or identity). [`ModularLayer::forward`] is the only implementation of this
//! computation: full-sequence model passes, staged range runners, and the
//! public single-block [`HiddenTransform`] entry point all call it with a
//! [`StackPass`] carrying positions, padding, overrides, and shared tables.
//! The wrappers differ only in how much validation they perform first.
//!
//! # Activation points
//!
//! A block emits, in order: `residual_pre`, the mixer branch, `residual_mid`; for
//! seq2seq decoders the cross-attention branch and `residual_mid_cross`; then the
//! feed-forward branch and `residual_post`. A branch emits its input, the points of its
//! computation (an attention, a recurrence, a dense MLP, or the router and its experts),
//! its output, and the divisors of its norms ([`NormLayout::branch_points`]). A residual
//! that no further branch reads is only `residual_post`: attention-only blocks have no
//! `residual_mid` and no MLP point.

use burn::{
    module::Module,
    tensor::{DType, Tensor, backend::Backend},
};

use crate::{
    Error, Result,
    architecture::{CrossAttentionSpec, DecoderLayerSpec, MixerSpec, ResidualTopology},
    attention::{AttentionConnectivity, AttentionPrecisionMode},
    experiment::{ExecutionContext, HiddenTransform},
    intervention::{Component, Hooks, Layer, PointInfo, Stack},
    moe::SparseMoeOutput,
};

use super::{
    feed_forward::ModularFeedForward,
    mixer::{ModularAttention, ModularMixer, mamba2_config},
    norm::{NormLayout, final_points},
    pass::{StackPass, explicit_cross_policy, explicit_self_policy},
};

/// Parameters of a block by their role.
mod weights;

/// Error text for a trailing window evaluated without a causal direction.
pub(super) const ENCODER_SLIDING_WINDOW: &str = "defines a trailing (past-only) window and cannot represent symmetric bidirectional encoder attention; use chunked-local connectivity or an explicit attention policy";

/// One heterogeneous residual block and optional seq2seq cross-attention branch.
#[derive(Module, Debug)]
pub struct ModularLayer<B: Backend> {
    /// Sequence mixer.
    pub(super) mixer: ModularMixer<B>,
    /// Dense or sparse feed-forward operation, or its absence in attention-only blocks.
    pub(super) feed_forward: ModularFeedForward<B>,
    /// Mixer-side normalization parameters.
    mixer_norm: NormLayout<B>,
    /// Feed-forward-side normalization parameters.
    feed_forward_norm: NormLayout<B>,
    /// Decoder-to-encoder attention, absent from causal-only and encoder layers.
    pub(super) cross_attention: Option<ModularAttention<B>>,
    /// Independent cross-attention normalization using the mixer convention.
    cross_attention_norm: Option<NormLayout<B>>,
    /// Residual width consumed and returned by this block.
    #[module(skip)]
    hidden_size: usize,
}

impl<B: Backend> ModularLayer<B> {
    /// Validates one standalone block and allocates its parameters.
    ///
    /// `cross_attention` adds a decoder-to-encoder branch (seq2seq decoder
    /// blocks). Specification errors name fields below `layer` (and
    /// `cross_attention`); a well-formed block whose mechanism has no
    /// executable kernel (gated residuals) fails with a capability error, and
    /// a Mamba-2 geometry the shared kernel cannot run (a convolution kernel
    /// below two) with a configuration error, before any parameter is
    /// allocated.
    pub fn init(
        spec: &DecoderLayerSpec,
        hidden_size: usize,
        cross_attention: Option<&CrossAttentionSpec>,
        device: &B::Device,
    ) -> Result<Self> {
        if hidden_size == 0 {
            return Err(Error::configuration(
                "layer.hidden_size",
                "must be non-zero",
            ));
        }
        spec.validate_at("layer", hidden_size)?;
        if let Some(cross) = cross_attention {
            cross.validate("cross_attention", hidden_size)?;
        }
        ensure_executable(spec, hidden_size, "layer")?;
        Self::build(spec, hidden_size, cross_attention, device)
    }

    /// Allocates a block whose specification the caller has already validated.
    pub(super) fn build(
        spec: &DecoderLayerSpec,
        hidden_size: usize,
        cross_attention: Option<&CrossAttentionSpec>,
        device: &B::Device,
    ) -> Result<Self> {
        let (cross_attention, cross_attention_norm) = match cross_attention {
            Some(cross) => (
                Some(ModularAttention::init(
                    &cross.attention(),
                    &cross.options,
                    hidden_size,
                    spec.mixer_norm,
                    device,
                )?),
                Some(NormLayout::init(
                    spec.mixer_norm,
                    spec.norm_placement,
                    hidden_size,
                    device,
                )?),
            ),
            None => (None, None),
        };
        let feed_forward = ModularFeedForward::init(&spec.feed_forward, hidden_size, device)?;
        let feed_forward_norm = if feed_forward.is_absent() {
            NormLayout::identity()
        } else {
            NormLayout::init(
                spec.feed_forward_norm,
                spec.norm_placement,
                hidden_size,
                device,
            )?
        };
        Ok(Self {
            mixer: ModularMixer::init(&spec.mixer, hidden_size, spec.mixer_norm, device)?,
            feed_forward,
            mixer_norm: NormLayout::init(
                spec.mixer_norm,
                spec.norm_placement,
                hidden_size,
                device,
            )?,
            feed_forward_norm,
            cross_attention,
            cross_attention_norm,
            hidden_size,
        })
    }

    /// Returns this block's residual width, independent of other blocks in an experiment.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Executes one independently constructed block using explicit positions and policy.
    pub fn run(
        &self,
        hidden: Tensor<B, 3>,
        context: &ExecutionContext<B>,
        layer: Layer,
    ) -> Result<Tensor<B, 3>> {
        self.run_with_hooks(hidden, context, layer, &mut Hooks::new())
    }

    /// Executes one block with a scope containing exactly its supported activation points.
    ///
    /// An explicit attention policy replaces the stack's causal/bidirectional
    /// default and the block's structural connectivity, keeps padding
    /// excluded, and adds its bias to any learned position bias. DeltaNet
    /// accepts only its ordinary causal policy, and a sliding window needs a
    /// causal direction. Cross-attention reads `context.encoder` with source
    /// padding. Validation runs inside the hook scope, so a rejected call
    /// clears earlier captures.
    pub fn run_with_hooks(
        &self,
        hidden: Tensor<B, 3>,
        context: &ExecutionContext<B>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        hooks.run(self.activation_points(layer), |hooks| {
            <Self as HiddenTransform<B>>::forward(self, hidden, context, layer, hooks)
        })
    }

    /// Returns the sequence mixer.
    #[cfg(test)]
    pub(super) const fn mixer(&self) -> &ModularMixer<B> {
        &self.mixer
    }

    /// Returns the feed-forward branch.
    #[cfg(test)]
    pub(super) fn feed_forward(&self) -> &ModularFeedForward<B> {
        &self.feed_forward
    }

    /// Returns only the intervention points implemented by this block's actual operators.
    pub fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        let width = self.hidden_size;
        let mut points = vec![layer.residual_pre().with_channels(width)];
        let mixer = self.mixer.activation_points(layer);
        points.extend(
            self.mixer_norm
                .branch_points(layer.attention(), width, mixer),
        );
        if self.cross_attention.is_some() || !self.feed_forward.is_absent() {
            points.push(layer.residual_mid().with_channels(width));
        }
        if let (Some(attention), Some(norm)) = (&self.cross_attention, &self.cross_attention_norm) {
            let attention = attention.activation_points(layer.cross_attention());
            points.extend(norm.branch_points(layer.cross(), width, attention));
            if !self.feed_forward.is_absent() {
                points.push(layer.residual_mid_cross().with_channels(width));
            }
        }
        if !self.feed_forward.is_absent() {
            let feed_forward = self.feed_forward.activation_points(layer);
            points.extend(
                self.feed_forward_norm
                    .branch_points(layer.mlp(), width, feed_forward),
            );
        }
        points.push(layer.residual_post().with_channels(width));
        points
    }

    /// Lists the computations of this block that an added layer can replace or wrap.
    ///
    /// The block runs itself and each of its branches through [`Hooks::around`].
    pub(super) fn components(&self, layer: Layer) -> Vec<Component> {
        let cross = self.cross_attention.as_ref().map(|_| layer.cross());
        let mlp = (!self.feed_forward.is_absent()).then(|| layer.mlp());
        [layer.block(), layer.attention()]
            .into_iter()
            .chain(cross)
            .chain(mlp)
            .collect()
    }

    /// Evaluates every residual branch of this block over one stack pass.
    ///
    /// This is the single execution path of the block. Interventions apply
    /// before dependent computation; MoE layers also return their raw routing
    /// state for diagnostics. Callers validate inputs first.
    pub(super) fn forward(
        &self,
        hidden: Tensor<B, 3>,
        pass: &StackPass<'_, B>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(Tensor<B, 3>, Option<SparseMoeOutput<B>>)> {
        let hidden = hooks.apply(layer.residual_pre(), hidden)?;
        // Stays empty when an added layer replaces the experts or the whole block.
        let mut router = None;
        let hidden = hooks.around(layer.block(), hidden, |hidden, hooks| {
            self.run_branches(hidden, pass, layer, hooks, &mut router)
        })?;
        Ok((hooks.apply(layer.residual_post(), hidden)?, router))
    }

    /// Adds the output of every branch to the residual, from `residual_pre` to `residual_post`.
    ///
    /// Stores the routing state of an MoE feed-forward branch in `router`.
    fn run_branches(
        &self,
        hidden: Tensor<B, 3>,
        pass: &StackPass<'_, B>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
        router: &mut Option<SparseMoeOutput<B>>,
    ) -> Result<Tensor<B, 3>> {
        let mixer = |input: Tensor<B, 3>, hooks: &mut Hooks<'_, B>| {
            self.mixer.forward(input, pass, layer, hooks)
        };
        let mut hidden = self
            .mixer_norm
            .run_branch(hidden, layer.attention(), hooks, mixer)?;
        if self.cross_attention.is_some() || !self.feed_forward.is_absent() {
            hidden = hooks.apply(layer.residual_mid(), hidden)?;
        }

        if let (Some(attention), Some(norm)) = (&self.cross_attention, &self.cross_attention_norm) {
            let attention = |input: Tensor<B, 3>, hooks: &mut Hooks<'_, B>| {
                attention.forward_cross(input, pass, layer, hooks)
            };
            hidden = norm.run_branch(hidden, layer.cross(), hooks, attention)?;
            if !self.feed_forward.is_absent() {
                hidden = hooks.apply(layer.residual_mid_cross(), hidden)?;
            }
        }

        if !self.feed_forward.is_absent() {
            let feed_forward = |input: Tensor<B, 3>, hooks: &mut Hooks<'_, B>| {
                let (output, routing) =
                    self.feed_forward
                        .forward(input, pass.token_mask(), layer, hooks)?;
                *router = routing;
                Ok(output)
            };
            hidden = self
                .feed_forward_norm
                .run_branch(hidden, layer.mlp(), hooks, feed_forward)?;
        }
        Ok(hidden)
    }

    /// Validates a block inside a range whose context values were checked once.
    ///
    /// Range runners validate the context's position values once per range,
    /// because the context is borrowed immutably and cannot change between
    /// blocks. Hooks may still replace hidden states, so this re-checks the
    /// width, dtype, device, layout, and policies without any device read.
    pub(super) fn validate_prevalidated(
        &self,
        hidden: &Tensor<B, 3>,
        context: &ExecutionContext<B>,
        layer: Layer,
    ) -> Result<()> {
        let [batch, tokens, _] = hidden.dims();
        self.validate_hidden(hidden)?;
        context.validate_layout([batch, tokens], &hidden.device())?;
        self.validate_policies(hidden, context, layer)
    }

    /// Checks the residual width and the activation dtype/device against this block.
    fn validate_hidden(&self, hidden: &Tensor<B, 3>) -> Result<()> {
        let width = hidden.dims()[2];
        if width != self.hidden_size {
            return Err(Error::shape(
                "custom.layer.hidden",
                format!("[batch, token, {}]", self.hidden_size),
                format!("{:?}", hidden.dims()),
            ));
        }
        let projection = match &self.mixer {
            ModularMixer::Attention(attention) => attention.attention.q_proj.weight.val(),
            ModularMixer::Mla(mla) => mla.attention.kv_a_proj_with_mqa.weight.val(),
            ModularMixer::Differential(differential) => differential.attention.q_proj.weight.val(),
            ModularMixer::DeltaNet(delta) => delta.in_proj_qkv.weight.val(),
            ModularMixer::Mamba2(mamba) => mamba.in_proj.weight.val(),
        };
        let packed_weight = matches!(projection.dtype(), DType::QFloat(_));
        if projection.device() != hidden.device()
            || matches!(hidden.dtype(), DType::QFloat(_))
            || (!packed_weight && projection.dtype() != hidden.dtype())
        {
            return Err(Error::configuration(
                "custom.layer.hidden",
                "hidden states must share this block's device and floating projection dtype; packed weights accept floating activations",
            ));
        }
        Ok(())
    }

    /// Checks mixer, self-attention, and cross-attention policies against `hidden`.
    ///
    /// Without an explicit self-attention policy, an encoder-stack block uses
    /// bidirectional attention, which a recurrent mixer cannot run and a
    /// past-only sliding window cannot express; both are rejected.
    fn validate_policies(
        &self,
        hidden: &Tensor<B, 3>,
        context: &ExecutionContext<B>,
        layer: Layer,
    ) -> Result<()> {
        let [batch, tokens, _] = hidden.dims();
        let explicit = explicit_self_policy(context, layer);
        let encoder_default = explicit.is_none() && layer.stack() == Stack::Encoder;
        if let Some(name) = self.mixer.recurrent_name() {
            let unsupported = encoder_default
                || explicit.as_ref().is_some_and(|policy| {
                    !policy.causal || policy.allowed.is_some() || policy.bias.is_some()
                });
            if unsupported {
                return Err(Error::BackendCapability(format!(
                    "{name} requires ordinary causal execution; choose another mixer for bidirectional or custom connectivity"
                )));
            }
        }
        if encoder_default
            && matches!(
                self.mixer.connectivity(),
                Some(AttentionConnectivity::SlidingWindow { .. })
            )
        {
            return Err(Error::BackendCapability(format!(
                "custom.layer.mixer {ENCODER_SLIDING_WINDOW}"
            )));
        }
        if let (Some(policy), Some(heads)) = (&explicit, self.mixer.attention_heads()) {
            policy.validate([batch, heads, tokens, tokens], &hidden.device())?;
            if policy.bias.is_some() && matches!(&self.mixer, ModularMixer::Differential(_)) {
                return Err(Error::BackendCapability(
                    "differential attention has no additive score-bias input".into(),
                ));
            }
            if policy
                .bias
                .as_ref()
                .is_some_and(|bias| bias.dtype() != hidden.dtype())
            {
                return Err(Error::configuration(
                    "custom.attention.bias",
                    "score bias must use the hidden-state dtype",
                ));
            }
        }
        if let Some(attention) = &self.cross_attention {
            let source = context.encoder.as_ref().ok_or_else(|| {
                Error::configuration(
                    "custom.cross_attention",
                    "this block requires context.encoder",
                )
            })?;
            if let Some(policy) = explicit_cross_policy(context, layer) {
                policy.validate(
                    [
                        batch,
                        attention.attention.query_heads,
                        tokens,
                        source.hidden.dims()[1],
                    ],
                    &hidden.device(),
                )?;
                if policy
                    .bias
                    .as_ref()
                    .is_some_and(|bias| bias.dtype() != hidden.dtype())
                {
                    return Err(Error::configuration(
                        "custom.cross_attention.bias",
                        "score bias must use the hidden-state dtype",
                    ));
                }
            }
            if source.hidden.dims()[2] != self.hidden_size
                || source.hidden.dtype() != hidden.dtype()
            {
                return Err(Error::configuration(
                    "custom.cross_attention",
                    "source width and dtype must match this block; insert an explicit source adapter otherwise",
                ));
            }
        }
        Ok(())
    }

    /// Selects numerical execution for attention branches; recurrent mixers are unchanged.
    pub(super) fn set_attention_precision(&mut self, mode: AttentionPrecisionMode) {
        match &mut self.mixer {
            ModularMixer::Attention(attention) => attention.attention.precision_mode = mode,
            ModularMixer::Differential(differential) => {
                differential.attention.precision_mode = mode;
            }
            ModularMixer::Mla(_) | ModularMixer::DeltaNet(_) | ModularMixer::Mamba2(_) => {}
        }
        if let Some(attention) = &mut self.cross_attention {
            attention.attention.precision_mode = mode;
        }
    }
}

impl<B: Backend> HiddenTransform<B> for ModularLayer<B> {
    /// Lists the actual mixer, optional cross-attention, and MLP points for this block.
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        ModularLayer::activation_points(self, layer)
    }

    /// Validates the context (one device read of its positions), then applies this block.
    ///
    /// Encoder blocks default to bidirectional attention and decoder blocks to
    /// causal attention. Cross-attention consumes the supplied encoder context;
    /// the returned tensor preserves the residual axes and autodiff graph.
    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        context: &ExecutionContext<B>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let [batch, tokens, _] = hidden.dims();
        self.validate_hidden(&hidden)?;
        context.validate([batch, tokens], &hidden.device())?;
        self.validate_policies(&hidden, context, layer)?;
        let pass = StackPass::from_context(context, layer.stack(), hidden.dtype());
        Ok(ModularLayer::forward(self, hidden, &pass, layer, hooks)?.0)
    }
}

/// Rejects well-formed blocks that the shared kernels cannot execute.
///
/// A gated residual has no defined gate and fails with a capability error. A
/// Mamba-2 mixer is translated to the shared kernel's configuration (with the
/// block width `hidden_size` and the mixer-norm epsilon) and validated, so a
/// geometry the kernel rejects, such as a convolution kernel below two, fails
/// here with a configuration error. Errors name fields below `field`, such as
/// `custom.causal.layers[2]`.
pub(super) fn ensure_executable(
    spec: &DecoderLayerSpec,
    hidden_size: usize,
    field: &str,
) -> Result<()> {
    if spec.residual == ResidualTopology::Gated {
        return Err(Error::BackendCapability(format!(
            "{field}.residual requests a learned gate but the specification does not define its activation, shape, or initialization"
        )));
    }
    if let MixerSpec::Mamba2(mamba) = &spec.mixer {
        mamba2_config(mamba, hidden_size, spec.mixer_norm.epsilon())
            .validate()
            .map_err(|error| match error {
                Error::Configuration {
                    field: inner,
                    reason,
                } => Error::configuration(format!("{field}.mixer.{inner}"), reason),
                other => other,
            })?;
    }
    Ok(())
}

/// Lists one stack's embedding, block, and final-norm points in emission order.
pub(super) fn stack_points<B: Backend>(
    layers: &[ModularLayer<B>],
    width: usize,
    stack: Stack,
) -> Vec<PointInfo> {
    let mut points = vec![stack.embedding().with_channels(width)];
    for (index, layer) in layers.iter().enumerate() {
        points.extend(layer.activation_points(stack.layer(index)));
    }
    points.extend(final_points(stack, width));
    points
}

/// Lists every computation of a stack that an added layer can replace, in execution order.
pub(super) fn stack_components<B: Backend>(
    layers: &[ModularLayer<B>],
    stack: Stack,
) -> impl Iterator<Item = Component> {
    layers
        .iter()
        .enumerate()
        .flat_map(move |(index, layer)| layer.components(stack.layer(index)))
}

#[cfg(test)]
#[path = "layer_tests.rs"]
/// Standalone block construction, options, connectivity, and direction contracts.
mod tests;
