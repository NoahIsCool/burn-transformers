//! Adapter targets of Nemotron-H, named as in its checkpoints.
//!
//! Every block of a checkpoint has one `mixer`, whatever it computes, for example
//! `backbone.layers.0.mixer.in_proj`. The model has a field per kind of block, so
//! that module is `model.layers.0.mamba.in_proj` here.
//!
//! Transformers calls the backbone `model`, stacks the experts of a layer, and has a
//! router without a linear layer (`modeling_nemotron_h.py` and `conversion_mapping.py`
//! at commit `cfa309cfa34b5497a32fd50af49aa97aac94c054`). Its names are recognized too.

use burn::tensor::{DType, backend::Backend};

use super::{
    NemotronHBlock, NemotronHCheckpointOptions, NemotronHForCausalLm, NemotronHModel,
    NemotronHNextTokenHead, model::NemotronHMoe,
};
use crate::{
    Result,
    adapter::{AdapterLayout, AdapterTargets, UNGATED_EXPERTS},
    projection_tree,
};

projection_tree!(NemotronHMoe {
    router,
    routed,
    shared,
    fc1_latent_proj,
    fc2_latent_proj
});
projection_tree!(NemotronHBlock {
    mamba,
    attention,
    mlp,
    moe
});
projection_tree!(NemotronHModel { layers });
projection_tree!(NemotronHNextTokenHead {
    eh_proj,
    attention,
    moe
});
projection_tree!(NemotronHForCausalLm {
    model,
    lm_head,
    next_token_head
});

impl<B: Backend> AdapterTargets<B> for NemotronHForCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.model.embed_tokens.weight.val().dtype()
    }

    /// Returns the module names of the family's checkpoint contract.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        let contract = self
            .model
            .config
            .checkpoint_contract(NemotronHCheckpointOptions::default())?;
        let layout = AdapterLayout::from_plan(self, contract.mappings(), |_| Ok(None))?;
        let layout = layout
            .with_parameters(|module| module.ends_with(".mixer.gate"))
            .or_stacked_experts(UNGATED_EXPERTS)?;
        Ok(
            layout.or_renamed(|module| match module.strip_prefix("backbone.") {
                Some(module) => format!("model.{module}"),
                None => module.to_owned(),
            }),
        )
    }
}
