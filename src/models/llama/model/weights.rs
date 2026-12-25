//! Parameters of the Llama family by their role.

use burn::tensor::{Tensor, backend::Backend};

use super::LlamaForCausalLm;
use crate::{
    Result,
    architecture::{ComponentNorms, ModelWeights},
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Stack},
    models::{
        llama::architecture::SublayerNorm,
        shared::weights::{branch, decoder_block, decoder_only, self_attention},
    },
    readout::{Readout, VocabularyHead},
};

impl<B: Backend> ModelWeights<B> for LlamaForCausalLm<B> {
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

    /// One norm per branch, before it or (OLMo 2) after it.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        let block = decoder_block(&self.model.layers, component.layer())?;
        let norm = branch(component, &block.attention_norm, &block.mlp_norm)?.map(Into::into);
        let none = ComponentNorms::default();
        Ok(match block.sublayer_norm {
            SublayerNorm::Input => ComponentNorms {
                input: norm,
                ..none
            },
            SublayerNorm::Output => ComponentNorms {
                output: norm,
                ..none
            },
        })
    }

    /// The matrices of the block's grouped-query attention.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>> {
        let layer = self_attention(attention)?;
        decoder_block(&self.model.layers, layer)?
            .self_attn
            .weights()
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
