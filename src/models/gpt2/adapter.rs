//! Adapter targets of GPT-2, named as in its checkpoints.
//!
//! The checkpoint's `attn.c_attn` holds query, key and value side by side in one
//! matrix. The loader splits it, and an adapter on it is split in the same places.
//! Its other names differ from the fields of the model as well, for example `mlp.c_fc`
//! for `mlp.up_proj`.

use burn::tensor::{DType, backend::Backend};

use super::{
    Gpt2Block, Gpt2CheckpointContract, Gpt2CheckpointLayout, Gpt2CheckpointLoadError,
    Gpt2ForCausalLm, Gpt2Model,
};
use crate::{
    Error, Result,
    adapter::{AdapterLayout, AdapterTargets},
    projection_tree,
};

projection_tree!(Gpt2Block { attention, mlp });
projection_tree!(Gpt2Model { layers });
projection_tree!(Gpt2ForCausalLm { model });

/// Returns the module names of one checkpoint namespace.
fn names<B: Backend>(model: &Gpt2Model<B>, layout: Gpt2CheckpointLayout) -> Result<AdapterLayout> {
    let contract =
        Gpt2CheckpointContract::new(&model.config, layout).map_err(|error| match error {
            Gpt2CheckpointLoadError::Configuration(error) => error,
            other => Error::configuration("gpt2.checkpoint", other.to_string()),
        })?;
    AdapterLayout::from_plan(model, contract.mappings(), |_| Ok(None))
}

impl<B: Backend> AdapterTargets<B> for Gpt2Model<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.token_embedding.weight.val().dtype()
    }

    /// Returns names such as `h.0.attn.c_attn`, then the same below `transformer`.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        Ok(names(self, Gpt2CheckpointLayout::Backbone)?
            .or(names(self, Gpt2CheckpointLayout::LanguageModel)?))
    }
}

impl<B: Backend> AdapterTargets<B> for Gpt2ForCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.model.activation_dtype()
    }

    /// Returns names such as `transformer.h.0.attn.c_attn`, then the same without prefix.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        Ok(names(&self.model, Gpt2CheckpointLayout::LanguageModel)?
            .or(names(&self.model, Gpt2CheckpointLayout::Backbone)?)
            .below("model")
            .with_tied_head("lm_head"))
    }
}
