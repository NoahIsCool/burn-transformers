//! Tiny seeded Qwen3-MoE models that cover every kind of decoder.
//!
//! All of them have three blocks of width 16 with four query heads and two key/value heads,
//! and four experts of which two run for each token. No parameter is trivial (see
//! [`varied_parameters`]), so unit norms and zero biases cannot hide a mistake.

use crate::models::{
    llama::model::test_support::B,
    qwen3_moe::{Qwen3MoeConfig, Qwen3MoeForCausalLm},
    shared::weight_conformance::varied_parameters,
};

/// Vocabulary of every tiny model.
pub(super) const VOCABULARY: usize = 32;

/// Decoders that a configuration can describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Schedule {
    /// Experts in every block, as in the released checkpoints.
    Sparse,
    /// Experts between two dense blocks, whose weights need not add up to one; biased attention.
    Mixed,
    /// A dense block and two with experts, in all of which a query sees three tokens.
    Windowed,
}

impl Schedule {
    /// Every schedule.
    pub(super) const ALL: [Self; 3] = [Self::Sparse, Self::Mixed, Self::Windowed];

    /// Returns which blocks route their tokens to experts.
    pub(super) const fn sparse_blocks(self) -> [bool; 3] {
        match self {
            Self::Sparse => [true; 3],
            Self::Mixed => [false, true, false],
            Self::Windowed => [false, true, true],
        }
    }

    /// Returns the tiny configuration.
    pub(super) fn config(self) -> Qwen3MoeConfig {
        let sparse = Qwen3MoeConfig {
            vocab_size: VOCABULARY,
            hidden_size: 16,
            intermediate_size: 24,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 4,
            max_position_embeddings: 64,
            rope_theta: Some(10_000.0),
            decoder_sparse_step: 1,
            moe_intermediate_size: 12,
            num_experts: 4,
            num_experts_per_tok: 2,
            norm_topk_prob: true,
            ..Qwen3MoeConfig::default()
        };
        match self {
            Self::Sparse => sparse,
            Self::Mixed => Qwen3MoeConfig {
                attention_bias: true,
                decoder_sparse_step: 2,
                norm_topk_prob: false,
                ..sparse
            },
            Self::Windowed => Qwen3MoeConfig {
                mlp_only_layers: vec![0],
                use_sliding_window: true,
                sliding_window: Some(3),
                ..sparse
            },
        }
    }
}

/// Builds the seeded tiny model of `schedule`.
pub(super) fn tiny_model(schedule: Schedule, seed: u64) -> Qwen3MoeForCausalLm<B> {
    let model = Qwen3MoeForCausalLm::init(schedule.config(), &Default::default());
    varied_parameters(model.expect("a valid tiny configuration"), seed)
}
