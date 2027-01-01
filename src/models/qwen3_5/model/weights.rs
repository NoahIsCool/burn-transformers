//! Parameters of the Qwen3.5 family by their role.

use burn::tensor::{Tensor, backend::Backend};

use super::Qwen3_5ForCausalLm;
use crate::{
    Result,
    architecture::{ComponentNorms, ModelWeights},
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Stack},
    models::shared::weights::{
        decoder_block, decoder_only, no_attention, pre_norms, self_attention,
    },
    readout::{Readout, VocabularyHead},
};

impl<B: Backend> ModelWeights<B> for Qwen3_5ForCausalLm<B> {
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

    /// The norm before the sequence mixer and the one before the MLP.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        let block = decoder_block(&self.model.layers, component.layer())?;
        pre_norms(
            component,
            &block.input_layernorm,
            &block.post_attention_layernorm,
        )
    }

    /// The matrices of a full-attention block, including its output gate.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>> {
        let layer = self_attention(attention)?;
        let block = decoder_block(&self.model.layers, layer)?;
        match &block.self_attn {
            Some(attention) => attention.weights(),
            None => Err(no_attention(layer, "Gated DeltaNet")),
        }
    }

    /// The matrices of the block's gated MLP.
    fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<B>> {
        decoder_block(&self.model.layers, layer)?.mlp.weights()
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
/// Comparison of the parameters with the activations of a run.
mod tests;
