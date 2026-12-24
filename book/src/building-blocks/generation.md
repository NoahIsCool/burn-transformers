# Generation and caches

## Generate

`generate_causal` runs any causal model, custom or loaded:

```rust
# use burn::tensor::backend::Backend;
use transformers::{
    CausalGenerationRequest, CausalLanguageModel, CausalLmInput, GenerationConfig, Result,
    SamplingStrategy, cache::CacheConfig, generate_causal,
};

/// Samples up to 50 new tokens for every row of `prompt`.
fn sample<B: Backend, M: CausalLanguageModel<B>>(
    model: &M,
    prompt: CausalLmInput<B>,
    vocabulary_size: usize,
) -> Result<Vec<Vec<u32>>> {
    let [batch, prompt_tokens] = prompt.token_ids.dims();
    let output = generate_causal(
        model,
        CausalGenerationRequest {
            prompt,
            cache: CacheConfig::new(batch, prompt_tokens + 50)?,
            generation: GenerationConfig {
                max_new_tokens: 50,
                strategy: SamplingStrategy::Sample,
                temperature: 0.8,
                top_p: Some(0.95),
                seed: 1,
                ..GenerationConfig::default()
            },
            prefill_chunk_size: None,
            vocabulary_size,
        },
    )?;
    Ok(output.sequences.into_iter().map(|row| row.token_ids).collect())
}
```

- **The default strategy is greedy**, which ignores `temperature` and `top_p`. Set
  `SamplingStrategy::Sample` to sample.
- **A loaded checkpoint has its own defaults.** Start from
  `loaded.generation_defaults().clone()` to respect them, including the tokens that
  end a reply.
- **`generate_causal_streaming`** calls your closure for every token as it appears.
- **`prefill_chunk_size: Some(256)`** processes a long prompt in pieces and needs
  less memory.

`GenerationConfig` also has top-k, min-p, repetition penalties, stop sequences, and
logit biases. For T5, `models::t5::generate_t5_beam_search` adds beam search.

## Your own loop

Three calls are enough: create a state, `prefill` the prompt, and `decode` each new
token.

```rust
# use burn::tensor::{Int, Tensor, backend::Backend};
# use transformers::{
#     CausalLanguageModel, CausalLmInput, DecodeInput, ForwardOptions, Result, cache::CacheConfig,
# };
/// Greedily appends `steps` tokens to an unpadded batch.
fn greedy<B: Backend, M: CausalLanguageModel<B>>(
    model: &M,
    prompt: CausalLmInput<B>,
    steps: usize,
) -> Result<Tensor<B, 2, Int>> {
    let device = prompt.token_ids.device();
    let [batch, prompt_tokens] = prompt.token_ids.dims();
    let options = ForwardOptions::default();

    let mut tokens = prompt.token_ids.clone();
    let mut state = model.new_decode_state_for(CacheConfig::new(batch, prompt_tokens + steps)?, &device)?;
    let mut logits = model.prefill(prompt, &mut state, &options)?.logits;
    for _ in 0..steps {
        let next = logits.argmax(2).squeeze_dim::<2>(2); // [batch, 1]
        tokens = Tensor::cat(vec![tokens, next.clone()], 1);
        let input = DecodeInput { token_ids: next, position_ids: None, token_mask: None };
        logits = model.decode(input, &mut state, &options)?.logits;
    }
    Ok(tokens)
}
```

## The decode state

The state holds the cached keys and values. It is separate from the model, so one
model can serve several states, and you can manipulate a state directly:

| Method | Effect |
| --- | --- |
| `lengths()` | Tokens stored for each row |
| `truncate(...)` | Rolls rows back to an earlier length, to try another continuation |
| `reorder(...)` | Rearranges or duplicates rows, as beam search needs |
| `reset()` | Empties the state for reuse |

These come from the `DecodeState` trait. A call that fails leaves the state as it
was.

> Hooks do not act on cached decoding. To generate with an intervention, rerun the
> full sequence for every token, as in [Steering](../checkpoints/steering.md).

Custom models built from a spec favor correctness over speed when decoding: they
store the token history and recompute from it. The checkpoint families use
optimized caches.
