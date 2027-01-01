//! Adapter targets of DeepSeek-V2, named as in its checkpoints.
//!
//! Checkpoints name every expert, `model.layers.1.mlp.experts.0.gate_proj`.
//! Transformers 5 stacks the experts of a layer when it loads them, and adapters
//! trained there name the stacked parameters; both are recognized.

use burn::tensor::{DType, backend::Backend};

use super::{
    DeepseekV2CheckpointOptions, DeepseekV2DecoderLayer, DeepseekV2ForCausalLm, DeepseekV2Model,
    model::DeepseekV2Moe,
};
use crate::{
    Result,
    adapter::{AdapterLayout, AdapterTargets, GATED_EXPERTS},
    projection_tree,
};

projection_tree!(DeepseekV2Moe {
    routed,
    shared_experts
});
projection_tree!(DeepseekV2DecoderLayer {
    self_attn,
    sparse_mlp,
    dense_mlp
});
projection_tree!(DeepseekV2Model { layers });
projection_tree!(DeepseekV2ForCausalLm { model, lm_head });

impl<B: Backend> AdapterTargets<B> for DeepseekV2ForCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.model.embed_tokens.weight.val().dtype()
    }

    /// Returns the names of the checkpoint contract, then those with stacked experts.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        let contract = self
            .model
            .config
            .checkpoint_contract(DeepseekV2CheckpointOptions::default())?;
        AdapterLayout::from_plan(self, contract.mappings(), |_| Ok(None))?
            .or_stacked_experts(GATED_EXPERTS)
    }
}
