//! Parameters of Muse Glimmer by their role.

use burn::tensor::{DType, Tensor, backend::Backend};

use super::{MuseGlimmerAttention, MuseGlimmerForCausalLm};
use crate::{
    Result,
    architecture::{ComponentNorms, ModelWeights},
    attention::{AttentionWeights, HeadProjections},
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Stack},
    models::shared::weights::{decoder_block, decoder_only, sandwich_norms, self_attention},
    readout::{Readout, VocabularyHead},
};

impl<B: Backend> MuseGlimmerAttention<B> {
    /// Returns the layer's matrices and biases, split by head.
    ///
    /// The gate has a projection of its own, whose matrix is
    /// [`AttentionWeights::gate`].
    ///
    /// # Errors
    ///
    /// Returns the errors of
    /// [`GroupedQueryAttention::weights`](crate::attention::GroupedQueryAttention::weights).
    pub fn weights(&self) -> Result<AttentionWeights<B>> {
        HeadProjections {
            query: (&self.q_proj).into(),
            key: (&self.k_proj).into(),
            value: (&self.v_proj).into(),
            gate: Some((&self.gate_proj).into()),
            output: (&self.o_proj).into(),
            heads: self.query_heads,
            key_value_heads: self.key_value_heads,
        }
        .weights(DType::F32)
    }
}

impl<B: Backend> ModelWeights<B> for MuseGlimmerForCausalLm<B> {
    /// The embedding table after the scale-free norm of every row.
    fn embedding_matrix(&self, stack: Stack) -> Result<Tensor<B, 2>> {
        decoder_only(stack)?;
        self.model
            .normalize_embedding(self.model.embed_tokens.weight.val())
    }

    /// The final RMSNorm, the vocabulary projection, the output multiplier, and the soft cap.
    ///
    /// A tied head uses the embedding table without the norm of the embedding.
    fn readout(&self) -> Result<Readout<'_, B>> {
        let head = VocabularyHead::new(self.lm_head.as_ref(), &self.model.embed_tokens);
        Ok(Readout::new(Some((&self.model.norm).into()), head)
            .with_output_scale(self.config().output_multiplier)
            .with_soft_cap(Some(self.config().final_logit_softcapping)))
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

    /// The matrices of the block's gated attention.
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
