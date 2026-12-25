//! Adapter targets of Qwen3.5, named as in its checkpoints.
//!
//! The causal language model names modules `model.layers.0.mlp.up_proj`. In the
//! multimodal class, which released checkpoints describe, the same modules are below
//! `model.language_model`; both are recognized. Files are written with the first form.

use burn::tensor::{DType, backend::Backend};

use super::{
    Qwen3_5CheckpointOptions, Qwen3_5CheckpointSource, Qwen3_5DecoderLayer, Qwen3_5ForCausalLm,
    Qwen3_5Mtp, Qwen3_5TextModel,
};
use crate::{
    Result,
    adapter::{AdapterLayout, AdapterTargets},
    projection_tree,
};

projection_tree!(Qwen3_5DecoderLayer {
    linear_attn,
    self_attn,
    mlp
});
projection_tree!(Qwen3_5TextModel { layers });
projection_tree!(Qwen3_5Mtp { fc, layers });
projection_tree!(Qwen3_5ForCausalLm {
    model,
    lm_head,
    mtp
});

impl<B: Backend> AdapterTargets<B> for Qwen3_5ForCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.model.embed_tokens.weight.val().dtype()
    }

    /// Returns the names of the text model, then those of the multimodal one.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        let names = |source| -> Result<AdapterLayout> {
            let contract = self
                .model
                .config
                .checkpoint_contract(Qwen3_5CheckpointOptions {
                    source,
                    include_mtp: self.mtp.is_some(),
                })?;
            AdapterLayout::from_plan(self, contract.mappings(), |_| Ok(None))
        };
        Ok(names(Qwen3_5CheckpointSource::TextOnly)?
            .or(names(Qwen3_5CheckpointSource::Multimodal)?))
    }
}
