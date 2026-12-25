//! Parameters of Nemotron-H by their role.
//!
//! A block has a single branch: a sequence mixer or a feed-forward network. Its one norm
//! belongs to whichever of the two it is.

use burn::tensor::{Tensor, backend::Backend};

use super::{BlockMixer, NemotronHBlock, NemotronHForCausalLm};
use crate::{
    Result,
    architecture::{ComponentNorms, ModelWeights},
    attention::AttentionWeights,
    feed_forward::MlpWeights,
    intervention::{AttentionPoints, Component, Layer, Part, Stack},
    models::shared::weights::{
        decoder_block, decoder_only, missing, no_attention, no_cross_attention, no_experts, no_mlp,
        self_attention,
    },
    moe::ExpertsRef,
    readout::{Readout, VocabularyHead},
};

impl<B: Backend> NemotronHForCausalLm<B> {
    /// Returns the block at an address.
    fn block(&self, layer: Layer) -> Result<&NemotronHBlock<B>> {
        decoder_block(&self.model.layers, layer)
    }
}

impl<B: Backend> ModelWeights<B> for NemotronHForCausalLm<B> {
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

    /// The norm before the block's only branch.
    fn norms(&self, component: Component) -> Result<ComponentNorms<'_, B>> {
        let layer = component.layer();
        let block = self.block(layer)?;
        let mixes_tokens = matches!(
            block.mixer()?,
            BlockMixer::Mamba2(_) | BlockMixer::Attention(_)
        );
        let input = match component.part() {
            Part::Attention if mixes_tokens => Some((&block.norm).into()),
            Part::Mlp if !mixes_tokens => Some((&block.norm).into()),
            Part::Block => None,
            Part::Attention => return Err(missing(layer, "has no sequence mixer, only an MLP")),
            Part::Mlp => return Err(missing(layer, "has no MLP, only a sequence mixer")),
            Part::CrossAttention => return Err(no_cross_attention(layer)),
        };
        Ok(ComponentNorms {
            input,
            ..ComponentNorms::default()
        })
    }

    /// The matrices of an attention block.
    fn attention_weights(&self, attention: AttentionPoints) -> Result<AttentionWeights<B>> {
        let layer = self_attention(attention)?;
        match self.block(layer)?.mixer()? {
            BlockMixer::Attention(attention) => attention.weights(),
            BlockMixer::Mamba2(_) => Err(no_attention(layer, "Mamba-2")),
            BlockMixer::Mlp(_) | BlockMixer::Moe(_) => {
                Err(missing(layer, "has no sequence mixer, only an MLP"))
            }
        }
    }

    /// The matrices of an MLP block.
    fn mlp_weights(&self, layer: Layer) -> Result<MlpWeights<B>> {
        match self.block(layer)?.mixer()? {
            BlockMixer::Mlp(mlp) => mlp.weights(),
            BlockMixer::Moe(_) => Err(no_mlp(layer)),
            BlockMixer::Mamba2(_) | BlockMixer::Attention(_) => {
                Err(missing(layer, "has no MLP, only a sequence mixer"))
            }
        }
    }

    /// The router, the routed experts, and the shared expert of a sparse block.
    ///
    /// The matrices of routed experts in a latent space include the projections into it
    /// and back. The bias of the projection back is the layer's
    /// [output bias](ExpertsRef::output_bias).
    fn experts(&self, layer: Layer) -> Result<ExpertsRef<'_, B>> {
        let BlockMixer::Moe(moe) = self.block(layer)?.mixer()? else {
            return Err(no_experts(layer));
        };
        let experts = ExpertsRef::new(&moe.router, moe.routed.iter().map(Into::into))
            .with_shared([(&moe.shared).into()]);
        Ok(match (&moe.fc1_latent_proj, &moe.fc2_latent_proj) {
            (Some(down), Some(up)) => experts.with_latent(down, up),
            _ => experts,
        })
    }
}

#[cfg(test)]
#[path = "weights_tests.rs"]
/// Comparison of the parameters with the activations of a run.
mod tests;
