//! Parameters of one composed block by their role.
//!
//! Both kinds of composed models find a block in their stack and ask it here.

use burn::tensor::backend::Backend;

use super::ModularLayer;
use crate::{
    Result,
    architecture::ComponentNorms,
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Part},
    models::{
        custom::{feed_forward::ModularFeedForward, mixer::ModularMixer},
        shared::weights::{
            latent_attention, missing, no_attention, no_cross_attention, no_experts, no_mlp,
        },
    },
    moe::ExpertsRef,
};

impl<B: Backend> ModularLayer<B> {
    /// Returns the norms on the branch of `component`, which is a part of this block.
    pub(in crate::models::custom) fn norms(
        &self,
        component: Component,
    ) -> Result<ComponentNorms<'_, B>> {
        let layer = component.layer();
        let layout = match component.part() {
            Part::Attention => &self.mixer_norm,
            Part::CrossAttention => match &self.cross_attention_norm {
                Some(layout) => layout,
                None => return Err(no_cross_attention(layer)),
            },
            Part::Mlp if matches!(self.feed_forward, ModularFeedForward::Absent(_)) => {
                return Err(missing(layer, "has no MLP"));
            }
            Part::Mlp => &self.feed_forward_norm,
            Part::Block => return Ok(ComponentNorms::default()),
        };
        Ok(layout.norms())
    }

    /// Returns the matrices of this block's mixer or of its cross attention.
    pub(in crate::models::custom) fn attention_weights(
        &self,
        attention: AttentionPoints,
    ) -> Result<AttentionWeights<B>> {
        let layer = attention.layer();
        if attention.is_cross() {
            return match &self.cross_attention {
                Some(cross) => cross.attention.weights(),
                None => Err(no_cross_attention(layer)),
            };
        }
        match &self.mixer {
            ModularMixer::Attention(mixer) => mixer.attention.weights(),
            ModularMixer::Differential(mixer) => mixer.attention.weights(),
            ModularMixer::Mla(_) => Err(latent_attention(layer)),
            ModularMixer::DeltaNet(_) => Err(no_attention(layer, "Gated DeltaNet")),
            ModularMixer::Mamba2(_) => Err(no_attention(layer, "Mamba-2")),
        }
    }

    /// Returns the matrices of this block's MLP; `layer` is its address.
    pub(in crate::models::custom) fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<B>> {
        match &self.feed_forward {
            ModularFeedForward::Dense(mlp) => mlp.weights(),
            ModularFeedForward::Ungated(mlp) => mlp.weights(),
            ModularFeedForward::ClampedSwiGlu(mlp) => mlp.projections.weights(),
            ModularFeedForward::MixtureOfExperts(_)
            | ModularFeedForward::ClampedMixtureOfExperts(_) => Err(no_mlp(layer)),
            ModularFeedForward::Absent(_) => Err(missing(layer, "has no MLP")),
        }
    }

    /// Returns the router and the experts of this block; `layer` is its address.
    pub(in crate::models::custom) fn experts(&self, layer: Layer) -> Result<ExpertsRef<'_, B>> {
        match &self.feed_forward {
            ModularFeedForward::MixtureOfExperts(experts) => Ok(experts.into()),
            ModularFeedForward::ClampedMixtureOfExperts(clamped) => Ok((&clamped.experts).into()),
            ModularFeedForward::Dense(_)
            | ModularFeedForward::Ungated(_)
            | ModularFeedForward::ClampedSwiGlu(_) => Err(no_experts(layer)),
            ModularFeedForward::Absent(_) => Err(missing(layer, "has no MLP")),
        }
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
/// Comparison of the parameters with the activations of a run.
mod tests;
