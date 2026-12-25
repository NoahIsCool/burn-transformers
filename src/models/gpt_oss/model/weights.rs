//! Parameters of gpt-oss by their role.

use burn::tensor::{Tensor, backend::Backend};

use super::GptOssForCausalLm;
use crate::{
    Result,
    architecture::{ComponentNorms, ModelWeights},
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Stack},
    models::shared::weights::{decoder_block, decoder_only, no_mlp, pre_norms, self_attention},
    moe::ExpertsRef,
    readout::{Readout, VocabularyHead},
};

impl<B: Backend> ModelWeights<B> for GptOssForCausalLm<B> {
    /// The embedding table, which enters the first block as it is.
    fn embedding_matrix(&self, stack: Stack) -> Result<Tensor<B, 2>> {
        decoder_only(stack)?;
        Ok(self.model.embed_tokens.weight.val())
    }

    /// The final RMSNorm and the independent or tied vocabulary projection.
    fn readout(&self) -> Result<Readout<'_, B>> {
        let head = VocabularyHead::new(self.lm_head.as_ref(), &self.model.embed_tokens);
        Ok(Readout::new(Some((&self.model.norm).into()), head))
    }

    /// The norm before the attention and the one before the experts.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        let block = decoder_block(&self.model.layers, component.layer())?;
        pre_norms(
            component,
            &block.input_layernorm,
            &block.post_attention_layernorm,
        )
    }

    /// The matrices and biases of the block's grouped-query attention.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>> {
        let layer = self_attention(attention)?;
        decoder_block(&self.model.layers, layer)?
            .self_attn
            .weights()
    }

    /// Always an error: every block has experts.
    fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<B>> {
        decoder_block(&self.model.layers, layer)?;
        Err(no_mlp(layer))
    }

    /// The router and the experts of a block.
    ///
    /// A neuron's value is the clamped unit
    /// [`ClampedSwiGlu`](crate::feed_forward::ClampedSwiGlu) of its gate and its content.
    fn experts(&self, layer: Layer) -> Result<ExpertsRef<'_, B>> {
        let mlp = &decoder_block(&self.model.layers, layer)?.mlp;
        Ok(ExpertsRef::new(
            &mlp.router,
            mlp.experts.iter().map(Into::into),
        ))
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
/// Comparison of the parameters with the activations of a run.
mod tests;
