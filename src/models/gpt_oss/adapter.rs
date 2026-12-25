//! Adapter targets of gpt-oss, named as in its checkpoints.
//!
//! One parameter per layer holds a matrix of every expert:
//!
//! * `mlp.experts.gate_up_proj`, `[experts, hidden, 2 f]`, with the gate in the even
//!   and the content in the odd output columns;
//! * `mlp.experts.down_proj`, `[experts, f, hidden]`.
//!
//! Both are stored `[input, output]`. The model has separate projections, so an
//! adapter on such a parameter is split by expert and by column. The router is also a
//! parameter without a linear layer in Transformers.

use burn::tensor::{DType, backend::Backend};

use super::{
    GptOssArchitecture, GptOssCheckpointOptions, GptOssDecoderLayer, GptOssForCausalLm,
    GptOssModel, GptOssSparseMlp,
};
use crate::{
    Result,
    adapter::{
        AdapterLayout, AdapterTargets, ExpertStack, ModulePart, ModuleTarget, OutputColumns,
        StackAxes,
    },
    projection_tree,
};

projection_tree!(GptOssSparseMlp { router, experts });
projection_tree!(GptOssDecoderLayer { self_attn, mlp });
projection_tree!(GptOssModel { layers });
projection_tree!(GptOssForCausalLm { model, lm_head });

impl<B: Backend> AdapterTargets<B> for GptOssForCausalLm<B> {
    /// Returns the dtype of the token embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.model.embed_tokens.weight.val().dtype()
    }

    /// Returns the module names of the family's checkpoint contract.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        let contract = self
            .model
            .config
            .checkpoint_contract(GptOssCheckpointOptions::default())?;
        let layout = AdapterLayout::from_plan(self, contract.mappings(), |staging| {
            stacked_experts(&self.model.architecture, staging)
        })?;
        Ok(layout.with_parameters(|module| module.ends_with(".mlp.router")))
    }
}

/// Describes the stacked expert matrices that the loader splits itself.
///
/// Returns `None` for every other staging name, the stacked biases included.
fn stacked_experts(
    architecture: &GptOssArchitecture,
    staging: &str,
) -> Result<Option<ModuleTarget>> {
    let (hidden, width) = (architecture.hidden_size, architecture.intermediate_size);
    let Some((mlp, parameter)) = staging.rsplit_once(".experts.") else {
        return Ok(None);
    };
    let (input, output, matrices) = match parameter {
        "gate_up_proj" => (
            hidden,
            2 * width,
            vec![
                ("gate_proj", OutputColumns::blocks(0, 1, 2, width)),
                ("up_proj", OutputColumns::blocks(1, 1, 2, width)),
            ],
        ),
        "down_proj" => (
            width,
            hidden,
            vec![("down_proj", OutputColumns::contiguous(0, hidden))],
        ),
        _ => return Ok(None),
    };
    let parts = (0..architecture.experts)
        .flat_map(|expert| {
            matrices.iter().map(move |(matrix, outputs)| ModulePart {
                projection: format!("{mlp}.experts.{expert}.{matrix}"),
                expert,
                outputs: *outputs,
            })
        })
        .collect();
    let stack = ExpertStack {
        experts: architecture.experts,
        axes: StackAxes::InputOutput,
    };
    ModuleTarget::stacked(stack, input, output, parts).map(Some)
}
