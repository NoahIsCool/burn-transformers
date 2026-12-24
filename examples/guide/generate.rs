//! Cached generation: the trained model continues sequences it has never seen.
//!
//! `generate_causal` prefills an external decode state with the prompt, then
//! feeds back one token at a time. It drives this custom model and every
//! checkpoint that `AutoCausalLm` loads, but not the GPT-2 and GPT-NeoX study
//! models, which have no decode state.

use burn::tensor::{Tensor, TensorData, backend::Backend};
use transformers::{
    CausalGenerationRequest, CausalLmInput, GenerationConfig, SplitMix64, cache::CacheConfig,
    generate_causal, models::custom::ModularCausalLm,
};

use crate::{
    Result,
    data::{MAX_PERIOD, RepeatedBatch, VOCABULARY},
};

// ANCHOR: generate
/// Tokens given to the model: at least one full copy and part of the next.
const PROMPT: usize = MAX_PERIOD + 4;
/// Tokens generated after the prompt.
const NEW_TOKENS: usize = 16;

/// Greedily continues each sequence and returns `(expected, generated)` pairs.
pub fn continuations<B: Backend>(
    model: &ModularCausalLm<B>,
    batch: &RepeatedBatch,
    device: &B::Device,
) -> Result<Vec<(Vec<u32>, Vec<u32>)>> {
    let rows = batch.rows.len();
    let prompt = batch.rows.iter().flat_map(|row| &row[..PROMPT]).copied();
    let prompt = TensorData::new(prompt.collect::<Vec<_>>(), [rows, PROMPT]);
    let output = generate_causal(
        model,
        CausalGenerationRequest {
            prompt: CausalLmInput {
                token_ids: Tensor::from_data(prompt, device),
                token_mask: None,
                position_ids: None,
            },
            cache: CacheConfig::new(rows, PROMPT + NEW_TOKENS)?,
            generation: GenerationConfig {
                max_new_tokens: NEW_TOKENS,
                ..GenerationConfig::default() // greedy
            },
            prefill_chunk_size: None,
            vocabulary_size: VOCABULARY,
        },
    )?;
    let expected = batch.rows.iter().map(|row| {
        row[PROMPT..PROMPT + NEW_TOKENS]
            .iter()
            .map(|&id| id as u32)
            .collect()
    });
    let generated = output
        .sequences
        .into_iter()
        .map(|sequence| sequence.token_ids);
    Ok(expected.zip(generated).collect())
}
// ANCHOR_END: generate

/// Continues four new sequences and prints them next to the expected tokens.
pub fn run<B: Backend>(model: &ModularCausalLm<B>, device: &B::Device) -> Result<()> {
    let batch = RepeatedBatch::sample(4, &mut SplitMix64::new(2024));
    let line = |ids: &[u32]| ids.iter().map(|id| format!("{id:>3}")).collect::<String>();
    for (index, (expected, generated)) in continuations(model, &batch, device)?.iter().enumerate() {
        let correct = expected
            .iter()
            .zip(generated)
            .filter(|(a, b)| a == b)
            .count();
        println!("sequence {index}, period {}", batch.periods[index]);
        println!("  expected {}", line(expected));
        println!(
            "  model    {}   {correct}/{NEW_TOKENS} correct",
            line(generated)
        );
    }
    Ok(())
}
