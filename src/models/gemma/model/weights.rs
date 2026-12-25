//! Parameters of the Gemma family by their role.

use burn::tensor::{Tensor, backend::Backend};

use super::GemmaForCausalLm;
use crate::{
    Result,
    architecture::{ComponentNorms, ModelWeights},
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Stack},
    models::shared::weights::{decoder_block, decoder_only, sandwich_norms, self_attention},
    readout::{Readout, VocabularyHead},
};

impl<B: Backend> ModelWeights<B> for GemmaForCausalLm<B> {
    /// The embedding table times `sqrt(d)`, rounded to its dtype like the model's factor.
    fn embedding_matrix(&self, stack: Stack) -> Result<Tensor<B, 2>> {
        decoder_only(stack)?;
        let table = self.model.embed_tokens.weight.val();
        let scale = self.architecture().embedding_scale(table.dtype());
        Ok(table.mul_scalar(scale))
    }

    /// The final RMSNorm, the tied or independent head, and Gemma 2's soft cap.
    ///
    /// A tied head uses the embedding table without the factor of the embedding.
    fn readout(&self) -> Result<Readout<'_, B>> {
        let head = VocabularyHead::new(self.lm_head.as_ref(), &self.model.embed_tokens);
        Ok(Readout::new(Some((&self.model.norm).into()), head)
            .with_soft_cap(self.architecture().final_logit_softcap))
    }

    /// The norms before and after each branch.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        let block = decoder_block(&self.model.layers, component.layer())?;
        sandwich_norms(
            component,
            [&block.input_layernorm, &block.post_attention_layernorm],
            [
                &block.pre_feedforward_layernorm,
                &block.post_feedforward_layernorm,
            ],
        )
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
