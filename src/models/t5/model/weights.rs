//! Parameters of T5 models by their role.
//!
//! A complete model answers for both stacks, an encoder without a decoder only for its
//! own. Both stacks look their tokens up in one table.

use burn::tensor::{Tensor, backend::Backend};

use super::{T5Block, T5Encoder, T5ForConditionalGeneration};
use crate::{
    Error, Result,
    architecture::{ComponentNorms, ModelWeights},
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Part, Stack},
    models::shared::weights::{block, no_cross_attention},
    normalization::NormRef,
    readout::{Readout, VocabularyHead},
};

impl<B: Backend> T5Block<B> {
    /// Returns the norm before the branch of `component`.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        let norm = match component.part() {
            Part::Attention => Some(&self.self_attention.layer_norm),
            Part::CrossAttention => match &self.cross_attention {
                Some(attention) => Some(&attention.layer_norm),
                None => return Err(no_cross_attention(component.layer())),
            },
            Part::Mlp => Some(&self.feed_forward.layer_norm),
            Part::Block => None,
        };
        Ok(ComponentNorms {
            input: norm.map(Into::into),
            ..ComponentNorms::default()
        })
    }

    /// Returns the matrices of the self-attention or the cross attention.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>> {
        let module = if attention.is_cross() {
            let cross = self.cross_attention.as_ref();
            &cross
                .ok_or_else(|| no_cross_attention(attention.layer()))?
                .enc_dec_attention
        } else {
            &self.self_attention.self_attention
        };
        module.attention.weights()
    }

    /// Returns the matrices of the dense or gated MLP.
    fn mlp_weights(&self) -> Result<MlpWeights<B>> {
        match (&self.feed_forward.dense, &self.feed_forward.gated) {
            (Some(mlp), None) => mlp.weights(),
            (None, Some(mlp)) => mlp.weights(),
            _ => Err(Error::configuration(
                "t5.feed_forward",
                "a block needs either a dense or a gated MLP",
            )),
        }
    }
}

impl<B: Backend> T5ForConditionalGeneration<B> {
    /// Returns the block at an address of either stack.
    fn block(&self, layer: Layer) -> Result<&T5Block<B>> {
        match layer.stack() {
            Stack::Encoder => block(&self.encoder.block, layer),
            Stack::Decoder => block(&self.decoder.block, layer),
        }
    }
}

impl<B: Backend> ModelWeights<B> for T5ForConditionalGeneration<B> {
    /// The table that both stacks share.
    fn embedding_matrix(&self, _stack: Stack) -> Result<Tensor<B, 2>> {
        Ok(self.shared.weight.val())
    }

    /// The decoder's final norm and the vocabulary projection.
    ///
    /// A head that is tied to the embedding divides its input by `sqrt(d_model)`.
    fn readout(&self) -> Result<Readout<'_, B>> {
        let norm = Some((&self.decoder.final_layer_norm).into());
        match (&self.lm_head, self.config.tie_word_embeddings) {
            (None, true) => Ok(Readout::new(norm, VocabularyHead::Tied(&self.shared))
                .with_input_scale(1.0 / (self.config.d_model as f64).sqrt())),
            (Some(head), false) => Ok(Readout::new(norm, VocabularyHead::Separate(head.into()))),
            (Some(_), true) => Err(Error::configuration(
                "t5.lm_head",
                "tied checkpoints must not own a separate vocabulary projection",
            )),
            (None, false) => Err(Error::configuration(
                "t5.lm_head",
                "untied checkpoints require a separate vocabulary projection",
            )),
        }
    }

    /// The final norm of either stack.
    fn final_norm(&self, stack: Stack) -> Result<Option<NormRef<'_, B>>> {
        let stack = match stack {
            Stack::Encoder => &self.encoder,
            Stack::Decoder => &self.decoder,
        };
        Ok(Some((&stack.final_layer_norm).into()))
    }

    /// The norm before each branch.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        self.block(component.layer())?.norms(component)
    }

    /// The matrices of a self-attention or a cross attention.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>> {
        self.block(attention.layer())?.attention_weights(attention)
    }

    /// The matrices of a block's dense or gated MLP.
    fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<B>> {
        self.block(layer)?.mlp_weights()
    }
}

/// Fails for the decoder, which an encoder on its own does not have.
fn encoder_only(stack: Stack) -> Result<()> {
    match stack {
        Stack::Encoder => Ok(()),
        Stack::Decoder => Err(Error::configuration(
            "model_weights.address",
            "the model has no decoder; use Stack::Encoder",
        )),
    }
}

impl<B: Backend> T5Encoder<B> {
    /// Returns the block at an address of the encoder.
    fn block(&self, layer: Layer) -> Result<&T5Block<B>> {
        encoder_only(layer.stack())?;
        block(&self.encoder.block, layer)
    }
}

impl<B: Backend> ModelWeights<B> for T5Encoder<B> {
    /// The embedding table.
    fn embedding_matrix(&self, stack: Stack) -> Result<Tensor<B, 2>> {
        encoder_only(stack)?;
        Ok(self.shared.weight.val())
    }

    /// Always an error: the vocabulary projection belongs to the decoder.
    fn readout(&self) -> Result<Readout<'_, B>> {
        Err(Error::configuration(
            "t5.lm_head",
            "an encoder on its own has no vocabulary projection",
        ))
    }

    /// The norm after the last block.
    fn final_norm(&self, stack: Stack) -> Result<Option<NormRef<'_, B>>> {
        encoder_only(stack)?;
        Ok(Some((&self.encoder.final_layer_norm).into()))
    }

    /// The norm before each branch.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        self.block(component.layer())?.norms(component)
    }

    /// The matrices of a self-attention.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>> {
        self.block(attention.layer())?.attention_weights(attention)
    }

    /// The matrices of a block's dense or gated MLP.
    fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<B>> {
        self.block(layer)?.mlp_weights()
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
/// Comparison of the parameters with the activations of a run.
mod tests;
