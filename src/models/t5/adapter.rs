//! Adapter targets of T5 and of its encoder alone, named as in T5 checkpoints.
//!
//! Checkpoints number the sublayers of a block and abbreviate its matrices, for
//! example `decoder.block.0.layer.2.DenseReluDense.wi_0`. The model has a named field
//! for each, here `decoder.block.0.feed_forward.gated.gate_proj`.

use burn::tensor::{DType, backend::Backend};

use super::{
    T5Attention, T5Block, T5Config, T5Encoder, T5ForConditionalGeneration, T5LayerCrossAttention,
    T5LayerFeedForward, T5LayerSelfAttention, T5Stack,
};
use crate::{
    Result,
    adapter::{
        AdapterLayout, AdapterTargets, ModuleTarget, ProjectionTree, module_name, projection_shapes,
    },
    projection_tree,
};

projection_tree!(T5Attention { attention });
projection_tree!(T5LayerSelfAttention { self_attention });
projection_tree!(T5LayerCrossAttention { enc_dec_attention });
projection_tree!(T5LayerFeedForward { dense, gated });
projection_tree!(T5Block {
    self_attention,
    cross_attention,
    feed_forward
});
projection_tree!(T5Stack { block });
projection_tree!(T5ForConditionalGeneration {
    encoder,
    decoder,
    lm_head
});
projection_tree!(T5Encoder { encoder });

/// Returns the path of the projection that checkpoints call `module`.
///
/// `gated` tells the two kinds of feed-forward layers apart, whose output matrices
/// have one name. Returns `None` for modules outside the blocks and for tables.
fn field_path(module: &str, gated: bool) -> Option<String> {
    let names: Vec<&str> = module.split('.').collect();
    let [stack, "block", index, "layer", _, sublayer, matrix] = names[..] else {
        return None;
    };
    let feed_forward = if gated { "gated" } else { "dense" };
    let field = match (sublayer, matrix) {
        ("SelfAttention", "q" | "k" | "v" | "o") => {
            format!("self_attention.self_attention.attention.{matrix}_proj")
        }
        ("EncDecAttention", "q" | "k" | "v" | "o") => {
            format!("cross_attention.enc_dec_attention.attention.{matrix}_proj")
        }
        ("DenseReluDense", "wi_0") => format!("feed_forward.{feed_forward}.gate_proj"),
        ("DenseReluDense", "wi" | "wi_1") => format!("feed_forward.{feed_forward}.up_proj"),
        ("DenseReluDense", "wo") => format!("feed_forward.{feed_forward}.down_proj"),
        _ => return None,
    };
    Some(format!("{stack}.block.{index}.{field}"))
}

/// Returns the module names of the checkpoint contract of `config`.
fn names<B: Backend>(
    model: &(impl ProjectionTree<B> + ?Sized),
    config: &T5Config,
) -> Result<AdapterLayout> {
    let contract = config.checkpoint_contract()?;
    let shapes = projection_shapes(model)?;
    let gated = config.feed_forward_proj.is_gated();
    AdapterLayout::from_plan(model, contract.mappings(), |target| {
        Ok(field_path(module_name(target), gated).and_then(|path| {
            let shape = *shapes.get(&path)?;
            Some(ModuleTarget::whole(path, shape))
        }))
    })
}

impl<B: Backend> AdapterTargets<B> for T5ForConditionalGeneration<B> {
    /// Returns the dtype of the shared embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.shared.weight.val().dtype()
    }

    /// Returns the module names of the family's checkpoint contract.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        names(self, &self.config)
    }
}

impl<B: Backend> AdapterTargets<B> for T5Encoder<B> {
    /// Returns the dtype of the shared embedding, where the hidden states begin.
    fn activation_dtype(&self) -> DType {
        self.shared.weight.val().dtype()
    }

    /// Returns the module names that the encoder has in checkpoints of the full model.
    fn adapter_layout(&self) -> Result<AdapterLayout> {
        names(self, &self.recipe.config)
    }
}
