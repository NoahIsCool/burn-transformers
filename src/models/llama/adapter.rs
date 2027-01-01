//! Adapter targets of the Llama family, named as in its checkpoints.
//!
//! Field paths and checkpoint names are the same here, for example
//! `model.layers.0.self_attn.q_proj`.

use burn::tensor::{DType, backend::Backend};

use super::{LlamaCheckpointOptions, LlamaDecoderLayer, LlamaForCausalLm, LlamaModel};
use crate::{
    Result,
    adapter::{AdapterLayout, AdapterTargets},
    projection_tree,
};

projection_tree!(LlamaDecoderLayer { self_attn, mlp });
projection_tree!(LlamaModel { layers });
projection_tree!(LlamaForCausalLm { model, lm_head });

impl<B: Backend> AdapterTargets<B> for LlamaForCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.model.embed_tokens.weight.val().dtype()
    }

    /// Returns the module names of the family's checkpoint contract.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        let contract = self
            .model
            .config
            .checkpoint_contract(LlamaCheckpointOptions::default())?;
        AdapterLayout::from_plan(self, contract.mappings(), |_| Ok(None))
    }
}
