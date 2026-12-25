//! How the blocks of every causal family are wired, for published dictionaries.
//!
//! Sparse autoencoders and transcoders name their activation in the terms of
//! the software they were trained with. Which of this library's activation
//! points equals such a name depends on a few structural facts about the
//! block, collected in [`BlockLayout`]. This module states those facts once
//! per family, read from the constructed modules where they carry them:
//!
//! | family | sublayers | output norm | MLP input norm | MLP | heads | embedding |
//! | --- | --- | --- | --- | --- | --- | --- |
//! | Llama, Mistral, Qwen2, Qwen3, SmolLM3 | sequential | none | RMS | gated | direct | tokens |
//! | OLMo 2 | sequential | before the point | none | gated | direct | tokens |
//! | Gemma 2, Gemma 3 | sequential | before the point | RMS | gated | direct | scaled |
//! | gpt-oss | sequential | none | RMS | experts | direct | tokens |
//! | Qwen3-MoE, DeepSeek-V2 and V3 | sequential | none | RMS | gated or experts | direct | tokens |
//! | Qwen3.5 | sequential | none | RMS | gated | gated or absent | tokens |
//! | Muse Glimmer | sequential | after the point | RMS | gated | gated | scaled |
//! | Nemotron-H | single | none | RMS | plain, experts, or absent | direct or absent | tokens |
//! | GPT-2 | sequential | none | Layer | plain | direct | tokens and positions |
//! | GPT-NeoX, Pythia | parallel or sequential | none | Layer | plain | direct | tokens |
//!
//! Models composed from a [`DecoderSpec`](crate::architecture::DecoderSpec)
//! are described by that specification.
//!
//! "Before the point" means that `attention_output` and `mlp_output` hold the
//! normalized output that is added to the residual stream; "after the point",
//! that they hold the module's own output.
//!
//! # Checks
//!
//! A wrong entry would attach a dictionary to a similar but different
//! activation, which nothing else would notice. The integration test
//! `sparse_dictionary_models` therefore verifies every entry on a small model
//! of the family: the resolved activations must satisfy the equations that
//! define the published names, evaluated with the model's own modules.
//!
//! # Adding a family
//!
//! A new [`AutoCausalLm`] variant does not compile until it implements
//! [`BlockLayouts`] here. Add a small model of it to that test as well.

use burn::tensor::backend::Backend;

use crate::{
    LoadedModel, Result,
    architecture::NormalizationSpec,
    dictionary::{
        BlockLayout, BlockLayouts, EmbeddingForm, HeadForm, MlpForm, OutputNorm, ResidualOrder,
        block_at,
    },
    normalization::RmsNorm,
};

use super::{
    AutoCausalLm,
    deepseek_v2::DeepseekV2ForCausalLm,
    gemma::GemmaForCausalLm,
    gpt_neox::GptNeoXForCausalLm,
    gpt_oss::GptOssForCausalLm,
    gpt2::Gpt2ForCausalLm,
    llama::{LlamaForCausalLm, SublayerNorm},
    muse_glimmer::MuseGlimmerForCausalLm,
    nemotron_h::{NemotronHBlockType, NemotronHForCausalLm},
    qwen3_5::{Qwen3_5ForCausalLm, Qwen3_5LayerType},
    qwen3_moe::Qwen3MoeForCausalLm,
};

/// Sequential block with a gated MLP and one input normalization per sublayer.
///
/// `norm` precedes the MLP.
fn pre_norm<B: Backend>(norm: &RmsNorm<B>) -> BlockLayout {
    BlockLayout::pre_norm(NormalizationSpec::Rms {
        epsilon: norm.epsilon,
        zero_centered: norm.zero_centered,
    })
}

/// Sequential block with LayerNorm before each sublayer and an MLP with one branch.
fn layer_norm(epsilon: f64) -> BlockLayout {
    BlockLayout {
        mlp: MlpForm::Plain,
        ..BlockLayout::pre_norm(NormalizationSpec::Layer {
            epsilon,
            bias: true,
        })
    }
}

/// Feed-forward structure of a block that is either sparse or dense.
const fn dense_or_experts(dense: bool) -> MlpForm {
    if dense {
        MlpForm::Gated
    } else {
        MlpForm::Experts
    }
}

impl<B: Backend> BlockLayouts for LlamaForCausalLm<B> {
    /// Input normalization, or output normalization alone (OLMo 2).
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        let block = block_at(&self.model.layers, layer)?;
        let layout = pre_norm(&block.mlp_norm);
        Ok(match block.sublayer_norm {
            SublayerNorm::Input => layout,
            SublayerNorm::Output => BlockLayout {
                output_norm: OutputNorm::BeforePoint,
                mlp_norm: None,
                ..layout
            },
        })
    }
}

impl<B: Backend> BlockLayouts for GemmaForCausalLm<B> {
    /// Input and output normalization, with outputs emitted after it.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        let block = block_at(&self.model.layers, layer)?;
        Ok(BlockLayout {
            output_norm: OutputNorm::BeforePoint,
            embedding: EmbeddingForm::ScaledTokens,
            ..pre_norm(&block.pre_feedforward_layernorm)
        })
    }
}

impl<B: Backend> BlockLayouts for GptOssForCausalLm<B> {
    /// Input normalization and experts in every layer.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        let block = block_at(&self.model.layers, layer)?;
        Ok(BlockLayout {
            mlp: MlpForm::Experts,
            ..pre_norm(&block.post_attention_layernorm)
        })
    }
}

impl<B: Backend> BlockLayouts for Qwen3MoeForCausalLm<B> {
    /// Input normalization, with a dense MLP or experts by layer.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        let block = block_at(&self.model.layers, layer)?;
        Ok(BlockLayout {
            mlp: dense_or_experts(block.dense_mlp.is_some()),
            ..pre_norm(&block.post_attention_layernorm)
        })
    }
}

impl<B: Backend> BlockLayouts for DeepseekV2ForCausalLm<B> {
    /// Input normalization, with a dense MLP or experts by layer.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        let block = block_at(&self.model.layers, layer)?;
        Ok(BlockLayout {
            mlp: dense_or_experts(block.dense_mlp.is_some()),
            ..pre_norm(&block.post_attention_layernorm)
        })
    }
}

impl<B: Backend> BlockLayouts for Qwen3_5ForCausalLm<B> {
    /// Input normalization; attention gates its heads, and DeltaNet has none.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        let block = block_at(&self.model.layers, layer)?;
        Ok(BlockLayout {
            heads: match block.layer_type {
                Qwen3_5LayerType::FullAttention => HeadForm::Gated,
                Qwen3_5LayerType::LinearAttention => HeadForm::Absent,
            },
            ..pre_norm(&block.post_attention_layernorm)
        })
    }
}

impl<B: Backend> BlockLayouts for MuseGlimmerForCausalLm<B> {
    /// Input and output normalization, with outputs emitted before the latter.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        let block = block_at(&self.model.layers, layer)?;
        Ok(BlockLayout {
            output_norm: OutputNorm::AfterPoint,
            heads: HeadForm::Gated,
            embedding: EmbeddingForm::ScaledTokens,
            ..pre_norm(&block.pre_feedforward_layernorm)
        })
    }
}

impl<B: Backend> BlockLayouts for NemotronHForCausalLm<B> {
    /// One sublayer per block: a mixer, a dense MLP, or experts.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        let block = block_at(&self.model.layers, layer)?;
        let (heads, mlp) = match block.block_type {
            NemotronHBlockType::LinearAttention => (HeadForm::Absent, MlpForm::Absent),
            NemotronHBlockType::FullAttention => (HeadForm::Direct, MlpForm::Absent),
            NemotronHBlockType::Mlp => (HeadForm::Absent, MlpForm::Plain),
            NemotronHBlockType::Moe => (HeadForm::Absent, MlpForm::Experts),
        };
        Ok(BlockLayout {
            residual: ResidualOrder::Single,
            heads,
            mlp,
            ..pre_norm(&block.norm)
        })
    }
}

impl<B: Backend> BlockLayouts for Gpt2ForCausalLm<B> {
    /// LayerNorm before each sublayer; the embedding point includes positions.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        block_at(&self.model.layers, layer)?;
        Ok(BlockLayout {
            embedding: EmbeddingForm::TokensAndPositions,
            ..layer_norm(self.model.config.layer_norm_epsilon)
        })
    }
}

impl<B: Backend> BlockLayouts for GptNeoXForCausalLm<B> {
    /// LayerNorm before sublayers that run in parallel unless configured otherwise.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        block_at(&self.layers, layer)?;
        let config = self.config();
        Ok(BlockLayout {
            residual: if config.use_parallel_residual {
                ResidualOrder::Parallel
            } else {
                ResidualOrder::Sequential
            },
            ..layer_norm(config.layer_norm_eps)
        })
    }
}

impl<B: Backend> BlockLayouts for AutoCausalLm<B> {
    /// The layout stated by the selected family.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        match self {
            Self::DeepseekV2(model) => model.block_layout(layer),
            Self::MuseGlimmer(model) => model.block_layout(layer),
            Self::NemotronH(model) => model.block_layout(layer),
            Self::Qwen3_5(model) => model.block_layout(layer),
            Self::Qwen3Moe(model) => model.block_layout(layer),
            Self::GptOss(model) => model.block_layout(layer),
            Self::Llama(model) => model.block_layout(layer),
            Self::Gemma(model) => model.block_layout(layer),
        }
    }
}

impl<M: BlockLayouts> BlockLayouts for LoadedModel<M> {
    /// The layout stated by the loaded model.
    fn block_layout(&self, layer: usize) -> Result<BlockLayout> {
        self.model().block_layout(layer)
    }
}
