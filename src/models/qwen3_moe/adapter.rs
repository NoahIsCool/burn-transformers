//! Adapter targets of Qwen3-MoE, named as in its checkpoints.
//!
//! Checkpoints name every expert, `model.layers.0.mlp.experts.0.gate_proj`.
//! Transformers 5 stacks the experts of a layer when it loads them, and adapters
//! trained there name the stacked parameters; both are recognized. Its router is a
//! parameter without a linear layer.

use burn::tensor::{DType, backend::Backend};

use super::{Qwen3MoeCheckpointOptions, Qwen3MoeDecoderLayer, Qwen3MoeForCausalLm, Qwen3MoeModel};
use crate::{
    Result,
    adapter::{AdapterLayout, AdapterTargets, GATED_EXPERTS},
    projection_tree,
};

projection_tree!(Qwen3MoeDecoderLayer {
    self_attn,
    sparse_mlp,
    dense_mlp
});
projection_tree!(Qwen3MoeModel { layers });
projection_tree!(Qwen3MoeForCausalLm { model, lm_head });

impl<B: Backend> AdapterTargets<B> for Qwen3MoeForCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.model.embed_tokens.weight.val().dtype()
    }

    /// Returns the names of the checkpoint contract, then those with stacked experts.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        let contract = self
            .model
            .config
            .checkpoint_contract(Qwen3MoeCheckpointOptions::default())?;
        let layout = AdapterLayout::from_plan(self, contract.mappings(), |_| Ok(None))?;
        layout
            .with_parameters(|module| module.ends_with(".mlp.gate"))
            .or_stacked_experts(GATED_EXPERTS)
    }
}
