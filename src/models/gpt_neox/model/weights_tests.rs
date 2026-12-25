//! GPT-NeoX parameters against the activations and the logits of a run.

use burn::backend::Flex;

use super::*;
use crate::models::{
    gpt_neox::GptNeoXConfig,
    shared::weight_conformance::{Anatomy, assert_causal_weights_explain, varied_parameters},
};

/// Deterministic CPU backend.
type TestBackend = Flex<f32, i32>;

/// Fused query, key, and value projections, and blocks with parallel or sequential branches.
#[test]
fn parameters_explain_every_activation() {
    for parallel in [true, false] {
        let config = GptNeoXConfig {
            vocab_size: 13,
            hidden_size: 8,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            intermediate_size: 12,
            rotary_pct: Some(0.5),
            max_position_embeddings: 16,
            use_parallel_residual: parallel,
            ..Default::default()
        };
        let model = GptNeoXForCausalLm::<TestBackend>::init(config, &Default::default()).unwrap();
        let mut anatomy = Anatomy::dense(2);
        anatomy.parallel = parallel;
        assert_causal_weights_explain(&varied_parameters(model, 14), &anatomy);
    }
}
