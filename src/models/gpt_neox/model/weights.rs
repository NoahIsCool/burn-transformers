//! Parameters of GPT-NeoX (Pythia) by their role.

use burn::tensor::{Tensor, backend::Backend};

use super::GptNeoXForCausalLm;
use crate::{
    Result,
    architecture::{ComponentNorms, ModelWeights},
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Stack},
    models::shared::weights::{decoder_block, decoder_only, pre_norms, self_attention},
    readout::{Readout, VocabularyHead},
};

impl<B: Backend> ModelWeights<B> for GptNeoXForCausalLm<B> {
    /// The embedding table, which enters the first block as it is.
    fn embedding_matrix(&self, stack: Stack) -> Result<Tensor<B, 2>> {
        decoder_only(stack)?;
        Ok(self.embed_in.weight.val())
    }

    /// The final LayerNorm and the vocabulary projection.
    fn readout(&self) -> Result<Readout<'_, B>> {
        Ok(Readout::new(
            Some((&self.final_layer_norm).into()),
            VocabularyHead::Separate((&self.embed_out).into()),
        ))
    }

    /// The LayerNorm before each branch, also if both branches read the same state.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        let block = decoder_block(&self.layers, component.layer())?;
        pre_norms(
            component,
            &block.input_layernorm,
            &block.post_attention_layernorm,
        )
    }

    /// The matrices and biases of the block's attention.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>> {
        let layer = self_attention(attention)?;
        decoder_block(&self.layers, layer)?.attention.weights()
    }

    /// The matrices and biases of the block's MLP.
    fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<B>> {
        decoder_block(&self.layers, layer)?.mlp.weights()
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
/// Comparison of the parameters with the activations of a run.
mod tests;
