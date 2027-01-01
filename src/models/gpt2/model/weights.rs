//! Parameters of GPT-2 by their role.

use burn::tensor::{Tensor, backend::Backend};

use super::Gpt2ForCausalLm;
use crate::{
    Result,
    architecture::{ComponentNorms, ModelWeights},
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Stack},
    models::shared::weights::{decoder_block, decoder_only, pre_norms, self_attention},
    readout::{Readout, VocabularyHead},
};

impl<B: Backend> ModelWeights<B> for Gpt2ForCausalLm<B> {
    /// The token embedding table; [`Self::position_matrix`] is added to it.
    fn embedding_matrix(&self, stack: Stack) -> Result<Tensor<B, 2>> {
        decoder_only(stack)?;
        Ok(self.model.token_embedding.weight.val())
    }

    /// The learned embedding of every absolute position.
    fn position_matrix(&self, stack: Stack) -> Result<Option<Tensor<B, 2>>> {
        decoder_only(stack)?;
        Ok(Some(self.model.position_embedding.weight.val()))
    }

    /// The final LayerNorm and the token embedding as vocabulary projection.
    fn readout(&self) -> Result<Readout<'_, B>> {
        Ok(Readout::new(
            Some((&self.model.final_norm).into()),
            VocabularyHead::Tied(&self.model.token_embedding),
        ))
    }

    /// The LayerNorm before each branch.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        let block = decoder_block(&self.model.layers, component.layer())?;
        pre_norms(component, &block.attention_norm, &block.mlp_norm)
    }

    /// The matrices and biases of the block's attention.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>> {
        let layer = self_attention(attention)?;
        decoder_block(&self.model.layers, layer)?
            .attention
            .weights()
    }

    /// The matrices and biases of the block's MLP.
    fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<B>> {
        decoder_block(&self.model.layers, layer)?.mlp.weights()
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
/// Comparison of the parameters with the activations of a run.
mod tests;
