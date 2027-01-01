//! Parameters of DeepSeek-V2 by their role.

use burn::tensor::{Tensor, backend::Backend};

use super::DeepseekV2ForCausalLm;
use crate::{
    Result,
    architecture::{ComponentNorms, ModelWeights},
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Stack},
    models::shared::weights::{
        decoder_block, decoder_only, latent_attention, no_experts, no_mlp, pre_norms,
        self_attention,
    },
    moe::ExpertsRef,
    readout::{Readout, VocabularyHead},
};

impl<B: Backend> ModelWeights<B> for DeepseekV2ForCausalLm<B> {
    /// The embedding table, which enters the first block as it is.
    fn embedding_matrix(&self, stack: Stack) -> Result<Tensor<B, 2>> {
        decoder_only(stack)?;
        Ok(self.model.embed_tokens.weight.val())
    }

    /// The final RMSNorm and the independent or tied vocabulary projection, with F32 logits.
    fn readout(&self) -> Result<Readout<'_, B>> {
        let head = VocabularyHead::new(self.lm_head.as_ref(), &self.model.embed_tokens);
        Ok(Readout::new(Some((&self.model.norm).into()), head).with_f32_logits())
    }

    /// The norm before the attention and the one before the MLP or the experts.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        let block = decoder_block(&self.model.layers, component.layer())?;
        pre_norms(
            component,
            &block.input_layernorm,
            &block.post_attention_layernorm,
        )
    }

    /// Always an error: latent attention has no key and value matrices.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>> {
        let layer = self_attention(attention)?;
        decoder_block(&self.model.layers, layer)?;
        Err(latent_attention(layer))
    }

    /// The matrices of a dense block's gated MLP.
    fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<B>> {
        match &decoder_block(&self.model.layers, layer)?.dense_mlp {
            Some(mlp) => mlp.weights(),
            None => Err(no_mlp(layer)),
        }
    }

    /// The router, the routed experts, and the shared network of a sparse block.
    ///
    /// The checkpoint stores the shared experts side by side in one network, so they
    /// count as one here.
    fn experts(&self, layer: Layer) -> Result<ExpertsRef<'_, B>> {
        match &decoder_block(&self.model.layers, layer)?.sparse_mlp {
            Some(mlp) => {
                Ok(ExpertsRef::from(&mlp.routed).with_shared([(&mlp.shared_experts).into()]))
            }
            None => Err(no_experts(layer)),
        }
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
/// Comparison of the parameters with the activations of a run.
mod tests;
