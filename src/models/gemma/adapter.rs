//! Adapter targets of the Gemma family, named as in its checkpoints.
//!
//! Text checkpoints name modules `model.layers.0.self_attn.q_proj`. The language
//! model inside a multimodal Gemma 3 has one of two longer prefixes, which adapters
//! trained on the multimodal class use; both are recognized.

use burn::tensor::{DType, backend::Backend};

use super::{
    GemmaCheckpointOptions, GemmaCheckpointSource, GemmaDecoderLayer, GemmaForCausalLm, GemmaModel,
};
use crate::{
    Result,
    adapter::{AdapterLayout, AdapterTargets},
    projection_tree,
};

projection_tree!(GemmaDecoderLayer { self_attn, mlp });
projection_tree!(GemmaModel { layers });
projection_tree!(GemmaForCausalLm { model, lm_head });

impl<B: Backend> AdapterTargets<B> for GemmaForCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.model.embed_tokens.weight.val().dtype()
    }

    /// Returns the names of text checkpoints, then those of multimodal ones.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        let names = |source| -> Result<AdapterLayout> {
            let contract = self
                .model
                .config
                .checkpoint_contract(GemmaCheckpointOptions { source })?;
            AdapterLayout::from_plan(self, contract.mappings(), |_| Ok(None))
        };
        let text = names(GemmaCheckpointSource::TextOnly)?;
        // The text contract has validated the configuration. The others can only fail
        // for a final soft-cap, with which no multimodal checkpoint exists.
        Ok([
            GemmaCheckpointSource::Multimodal,
            GemmaCheckpointSource::LegacyMultimodal,
        ]
        .into_iter()
        .filter_map(|source| names(source).ok())
        .fold(text, AdapterLayout::or))
    }
}
