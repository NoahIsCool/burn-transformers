//! Adapter targets of GPT-NeoX, named as in its checkpoints.
//!
//! The checkpoint's `attention.query_key_value` holds query, key and value of every
//! head next to each other, `[q_0 | k_0 | v_0 | q_1 | …]` in blocks of the head width
//! `d`. The loader sorts the blocks into three projections, so component `c` of an
//! adapter owns the output blocks that begin at `c d` and repeat every `3 d` columns.

use burn::tensor::{DType, backend::Backend};

use super::{
    GptNeoXCheckpointLoadError, GptNeoXConfig, GptNeoXForCausalLm, GptNeoXLayer,
    load::component_targets,
};
use crate::{
    Error, Result,
    adapter::{
        AdapterLayout, AdapterTargets, ModulePart, ModuleTarget, OutputColumns, module_name,
    },
    projection_tree,
};

projection_tree!(GptNeoXLayer { attention, mlp });
projection_tree!(GptNeoXForCausalLm { layers, embed_out });

impl<B: Backend> AdapterTargets<B> for GptNeoXForCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.embed_in.weight.val().dtype()
    }

    /// Returns the module names of the family's checkpoint contract.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        let contract = self
            .config
            .checkpoint_contract()
            .map_err(|error| match error {
                GptNeoXCheckpointLoadError::Configuration(error) => error,
                other => Error::configuration("gpt_neox.checkpoint", other.to_string()),
            })?;
        AdapterLayout::from_plan(self, contract.mappings(), |staging| {
            packed_attention(&self.config, staging)
        })
    }
}

/// Describes the packed query, key and value matrix that the loader splits itself.
///
/// Returns `None` for every other staging name, the packed bias included. The
/// configuration has been validated, so it has at least one head.
fn packed_attention(config: &GptNeoXConfig, staging: &str) -> Result<Option<ModuleTarget>> {
    if !staging.ends_with(".weight") {
        return Ok(None);
    }
    let Some(targets) = component_targets(staging) else {
        return Ok(None);
    };
    let hidden = config.hidden_size;
    let head = hidden / config.num_attention_heads;
    let parts = targets
        .iter()
        .enumerate()
        .map(|(component, target)| ModulePart {
            projection: module_name(target).to_owned(),
            expert: 0,
            outputs: OutputColumns::blocks(component * head, head, 3 * head, hidden),
        })
        .collect();
    ModuleTarget::fused(hidden, 3 * hidden, parts).map(Some)
}
