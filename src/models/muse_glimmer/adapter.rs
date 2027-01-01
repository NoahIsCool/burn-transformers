//! Adapter targets of Muse Glimmer, named as in its checkpoints.
//!
//! Released checkpoints keep the decoder below `model.language_model`, converted text
//! checkpoints below `model`; both are recognized. Files are written with the first
//! form.

use burn::tensor::{DType, backend::Backend};

use super::{
    MuseGlimmerAttention, MuseGlimmerCheckpointOptions, MuseGlimmerCheckpointSource,
    MuseGlimmerDecoderLayer, MuseGlimmerForCausalLm, MuseGlimmerModel,
};
use crate::{
    Result,
    adapter::{AdapterLayout, AdapterTargets},
    projection_tree,
};

projection_tree!(MuseGlimmerAttention {
    q_proj,
    k_proj,
    v_proj,
    gate_proj,
    o_proj
});
projection_tree!(MuseGlimmerDecoderLayer { self_attn, mlp });
projection_tree!(MuseGlimmerModel { layers });
projection_tree!(MuseGlimmerForCausalLm { model, lm_head });

impl<B: Backend> AdapterTargets<B> for MuseGlimmerForCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.model.embed_tokens.weight.val().dtype()
    }

    /// Returns the names of released checkpoints, then those of text checkpoints.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        let names = |source| -> Result<AdapterLayout> {
            let contract = self
                .model
                .config
                .checkpoint_contract(MuseGlimmerCheckpointOptions { source })?;
            AdapterLayout::from_plan(self, contract.mappings(), |_| Ok(None))
        };
        Ok(names(MuseGlimmerCheckpointSource::Multimodal)?
            .or(names(MuseGlimmerCheckpointSource::TextOnly)?))
    }
}
