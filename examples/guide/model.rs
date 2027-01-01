//! The two-block attention-only transformer that the guide trains and dissects.
//!
//! Each block adds the output of its attention heads to the residual stream,
//! `h <- h + attention(rms_norm(h))`, and has no feed-forward branch, so attention
//! heads do all the work between the embedding and the output matrix. An induction
//! circuit needs two blocks, because its second head reads what the first one wrote.

use std::{fs, path::Path};

use burn::{
    module::Module,
    record::{BinFileRecorder, FullPrecisionSettings},
    tensor::backend::Backend,
};
use transformers::{
    architecture::{
        AttentionSpec, DecoderLayerSpec, DecoderSpec, FeedForwardSpec, MixerSpec, NormPlacement,
        NormalizationSpec, PositionEncodingSpec, ResidualTopology, RopeScaling,
    },
    attention::AttentionPrecisionMode,
    models::custom::ModularCausalLm,
};

use crate::{
    Result,
    data::{TOKENS, VOCABULARY},
};

/// Attention heads per block.
pub const HEADS: usize = 2;
/// Channels per head.
const HEAD_DIM: usize = 32;

// ANCHOR: architecture
/// Describes the model as data: two blocks of rotary attention and nothing else.
pub fn architecture() -> DecoderSpec {
    let norm = NormalizationSpec::Rms {
        epsilon: 1e-6,
        zero_centered: false,
    };
    let block = DecoderLayerSpec {
        mixer: MixerSpec::Attention(AttentionSpec {
            query_heads: HEADS,
            key_value_heads: HEADS,
            head_dim: HEAD_DIM,
            query_key_norm: false,
            output_gate: false,
            position: PositionEncodingSpec::Rope {
                theta: 10_000.0,
                rotary_dim: HEAD_DIM,
                scaling: RopeScaling::None,
            },
        }),
        feed_forward: FeedForwardSpec::None,
        mixer_norm: norm,
        feed_forward_norm: norm, // unused without a feed-forward branch
        norm_placement: NormPlacement::Pre,
        residual: ResidualTopology::Add,
    };
    DecoderSpec {
        vocabulary_size: VOCABULARY,
        hidden_size: HEADS * HEAD_DIM,
        layers: vec![block; 2],
        final_norm: norm,
        tie_word_embeddings: false,
        max_position_embeddings: 2 * TOKENS,
        embedding_scale: None,
        final_logit_softcap: None,
    }
}
// ANCHOR_END: architecture

// ANCHOR: init
/// Builds the described model with small, depth-scaled random weights.
pub fn init<B: Backend>(spec: DecoderSpec, device: &B::Device) -> Result<ModularCausalLm<B>> {
    let policy = spec.scaled_init_policy(0.02);
    let model = ModularCausalLm::init_with(spec, &policy, device)?;
    // One attention kernel for every run, whether hooks read the patterns or not.
    Ok(model.with_attention_precision(AttentionPrecisionMode::EagerFp32Softmax))
}
// ANCHOR_END: init

// ANCHOR: records
/// Saves a model's own architecture as JSON and its parameters as a native Burn record.
pub fn save<B: Backend>(model: &ModularCausalLm<B>, root: &Path) -> Result<()> {
    let spec = serde_json::to_string_pretty(model.spec())?;
    fs::write(root.join("architecture.json"), spec)?;
    let recorder = BinFileRecorder::<FullPrecisionSettings>::new();
    // Burn draws weights when they are first read, and a copy made before that draws
    // its own. Counting the weights reads them all, so that the copy equals the model.
    model.num_params();
    model.clone().save_file(root.join("model"), &recorder)?;
    Ok(())
}

/// Rebuilds the saved architecture, then loads its parameters.
pub fn load<B: Backend>(root: &Path, device: &B::Device) -> Result<ModularCausalLm<B>> {
    let spec = fs::read_to_string(root.join("architecture.json"))
        .map_err(|error| format!("{}: {error}; run `train` first", root.display()))?;
    let model = init(serde_json::from_str(&spec)?, device)?;
    let recorder = BinFileRecorder::<FullPrecisionSettings>::new();
    Ok(model.load_file(root.join("model"), &recorder, device)?)
}
// ANCHOR_END: records
