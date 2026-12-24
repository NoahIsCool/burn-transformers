# Generation and caches

## Generate

`generate_causal` runs any decoder built from a spec and any checkpoint that
`AutoCausalLm` loads. The GPT-2 and GPT-NeoX study models do not support it.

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

- **`vocabulary_size`** is `model.spec().vocabulary_size` for a model you built and
  `loaded.model().config().vocabulary_size()` for a checkpoint.
- **The default strategy is greedy**, which does not use `temperature` and `top_p`. Set
  `SamplingStrategy::Sample` to sample. The same `seed` gives the same text. A
  `temperature` of zero is an error, even for greedy.
- **A loaded checkpoint has its own defaults.** Start from
  `loaded.generation_defaults().clone()` to respect them, including the tokens that
  end a reply. [Working with checkpoints](../checkpoints/index.md#generating) has a
  complete program.
- **`generate_causal_streaming`** calls your closure for every token as it appears.
- **`prefill_chunk_size: Some(256)`** processes a long prompt in pieces. This saves
  memory when a loaded checkpoint stores full attention scores, as on Metal and CUDA,
  or with `EagerFp32Softmax`. Leave it at `None` for a model built from a spec: each
  piece recomputes the prompt so far, which takes more time and saves no memory.

`GenerationConfig` also has top-k, min-p, repetition penalties, stop sequences, and
logit biases. For T5, `models::t5::generate_t5_beam_search` adds beam search.

## Generate with hooks

`generate_causal_with_hooks` takes the same request and a [`Hooks`](./hooks.md) value,
and still uses the cache at every step. Tokens are numbered over the whole text: first
the prompt with its padding, then the new tokens.

```rust
# use burn::tensor::{Tensor, backend::Backend};
use transformers::{
    CausalGenerationRequest, Result,
    architecture::HookedCausalLanguageModel,
    generate_causal_with_hooks,
    intervention::{Hooks, Layer},
};

/// Adds `direction`, `[1, 1, channel]`, to every new token after block 1.
/// Returns the new tokens of the first row, and the changed states of all rows.
fn steer<B: Backend, M: HookedCausalLanguageModel<B>>(
    model: &M,
    request: CausalGenerationRequest<B>,
    direction: Tensor<B, 3>,
) -> Result<(Vec<u32>, Tensor<B, 3>)> {
    let prompt_tokens = request.prompt.token_ids.dims()[1];
    let new_tokens = Layer::decoder(1).residual_post().tokens(prompt_tokens..);

    let mut hooks = Hooks::new();
    hooks.edit(&new_tokens, move |x| x + direction.clone());
    let states = hooks.capture(&new_tokens);
    let output = generate_causal_with_hooks(model, request, &mut hooks)?;
    Ok((output.sequences[0].token_ids.clone(), hooks.get(&states)?))
}
```

- **Nothing is approximated.** Captures and edits give what one run over the complete
  text would give, as long as an edit treats each token on its own. A mean over tokens,
  for example, would be a different mean at every step: compute it beforehand. An edited
  key or value stays in the cache, so later tokens see it.
- **The model never reads the last new token.** A capture ends one token before it, so
  this function needs a `max_new_tokens` of two or more.
- **Text can end before it reaches your selection.** Generation still succeeds, and
  `hooks.unreached()` lists the actions that missed tokens. Reading such a capture is
  an error. An open range such as `prompt_tokens..` misses nothing once the model has
  read one of its tokens.
- **`edit_at` and `observe_at`** also tell your closure which tokens it is looking at.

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
    let cache = CacheConfig::new(batch, prompt_tokens + steps)?;
    let mut state = model.new_decode_state_for(cache, &device)?;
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

To use hooks in such a loop, call `prefill_with_hooks` and `decode_with_hooks` inside
[`hooks.run_passes`](https://noahiscool.github.io/burn-transformers/api/transformers/intervention/struct.Hooks.html#method.run_passes),
which numbers the tokens over the whole text.

## The decode state

The state holds the cached keys and values. It is separate from the model, so one
model can serve several states, and you can manipulate a state directly:

| Method | Effect |
| --- | --- |
| `lengths()` | Real tokens processed for each row, including any that a sliding window has dropped |
| `truncate(...)` | Rolls rows back to an earlier length, to try another continuation. Qwen3.5, Nemotron-H, and sliding windows that have already dropped tokens can only go back to 0 |
| `reorder(...)` | Rearranges or duplicates rows, as beam search needs |
| `reset()` | Empties the state for reuse |

These come from the `DecodeState` trait. A call that fails leaves the state as it
was.

Custom models built from a spec favor correctness over speed when decoding: they
store the token history and recompute from it. The checkpoint families use
optimized caches.
