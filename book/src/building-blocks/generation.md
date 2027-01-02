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
- **Attached LoRA adapters act in every row.** To
  [give each row its own](../fine-tuning.md#one-adapter-per-row), call
  `model.set_row_scales(...)` before you generate, with one entry for each row of `prompt`.
  From then on, a batch with another number of rows is an error.

The rows of such a batch start together and end together. To let requests come and go, use the
[serving engine](../serving.md).

`GenerationConfig` also has top-k, min-p, repetition penalties, stop sequences, and
logit biases. For T5, `models::t5::generate_t5_beam_search` adds beam search.
With row scales it takes a single beam only, because more beams give the decoder more rows
than the encoder.

## Generate with hooks

`generate_causal_with_hooks` takes the same request and a [`Hooks`](./hooks.md) value,
and still uses the cache at every step. This works for every checkpoint that `AutoCausalLm`
loads except Muse Glimmer; other models can [rerun the whole text](#rerun-the-whole-text)
instead.
Tokens are numbered over the whole text: first the prompt with its padding, then the new
tokens.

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
- **Attention scores are an exception.** They agree only where the query may attend. The
  score of a later new token, for example, is zero here. To keep only the strongest keys
  of a query, edit the pattern, not the scores.
- **The model never reads the last new token.** A capture ends one token before it, so
  this function needs a `max_new_tokens` of two or more. In a batch, a row that ends
  early holds zeros from its own last token on. Leave them out of averages.
- **Text can end before it reaches your selection.** Generation still succeeds, and
  `hooks.unreached()` lists the actions that missed tokens. Reading such a capture is
  an error. An open range such as `prompt_tokens..` misses nothing once the model has
  read one of its tokens.
- **`edit_at` and `observe_at`** also tell your closure which tokens it is looking at.

### Generate with added layers

A checkpoint with [layers of your own](./added-layers.md) is a model like any other: pass the
`ExtendedModel` to `generate_causal` or `generate_causal_with_hooks`. This too works for every
checkpoint that `AutoCausalLm` loads except Muse Glimmer, where generation ends with an error
once a layer is added. With a model built from a spec, GPT-2, Pythia, or T5, the call does not
compile. For decoders, use the next section instead.

### Rerun the whole text

Without a cache, every new token costs a pass over the complete text. That is slower, but
it works for every causal model, also for Muse Glimmer, GPT-2, Pythia, and models you build.

```rust
# use burn::tensor::{Int, Tensor, backend::Backend};
# use transformers::{
#     CausalLmInput, CausalLmOutput, ForwardOptions, Result, architecture::HookedModel,
#     intervention::Hooks,
# };
/// Greedily appends `steps` tokens to an unpadded batch, with `hooks` in every pass.
fn rerun<B: Backend, M>(
    model: &M,
    prompt: Tensor<B, 2, Int>,
    steps: usize,
    hooks: &mut Hooks<'_, B>,
) -> Result<Tensor<B, 2, Int>>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    let mut tokens = prompt;
    for _ in 0..steps {
        let input = CausalLmInput::new(tokens.clone());
        let output = model.forward_with_hooks(input, &ForwardOptions::default(), hooks)?;
        let next = output.logits.argmax(2).squeeze_dim::<2>(2); // [batch, 1]
        tokens = Tensor::cat(vec![tokens, next], 1);
    }
    Ok(tokens)
}
```

Each pass overwrites the captures of the one before. A selection of new tokens only is an
error in the first pass, which has none yet.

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
        logits = model.decode(DecodeInput::new(next), &mut state, &options)?.logits;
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
| `truncate(...)` | Rolls rows back to an earlier length, to try another continuation. Qwen3.5, Nemotron-H, and sliding windows that have already dropped tokens can only go back to 0. An added layer that looks at earlier tokens has a state of its own, which must support this too ([below](#added-layers-in-the-state)) |
| `reorder(...)` | Rearranges or duplicates rows, as beam search needs |
| `reset()` | Empties the state for reuse |
| `copy_rows(...)` | Takes over rows of another state, whole or up to a token. Read a long text once, then continue it in many ways |
| `fork()` | Makes an independent copy, which shares its memory until one of the two changes |
| `clear_rows(...)` | Empties single rows |
| `save(...)`, `load(...)` | Keeps the state in a SafeTensors file, which is as confidential as the text itself |

These come from the `DecodeState` trait. A call that fails leaves the state as it
was.

Custom models built from a spec favor correctness over speed when decoding: they
store the token history and recompute from it. The checkpoint families use
optimized caches.

### Change an adapter between texts

The cached keys and values were computed with the [adapters](../fine-tuning.md#lora-adapters)
that were active at that time. Attaching, weakening, swapping, or removing one does not
recompute them. Reset the state after such a change, or you continue a text that the old
model has read:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::{
#     CausalLanguageModel, CausalLmInput, ForwardOptions, Result, adapter::AdapterTargets,
# };
use transformers::DecodeState; // for `reset`

/// Logits after `prompt` with the adapter `name` switched off.
fn without_adapter<B: Backend, M: CausalLanguageModel<B> + AdapterTargets<B>>(
    model: &mut M,
    state: &mut M::State,
    prompt: CausalLmInput<B>,
    name: &str,
) -> Result<Tensor<B, 3>> {
    model.set_scale(name, 0.0)?;
    state.reset()?;
    Ok(model.prefill(prompt, state, &ForwardOptions::default())?.logits)
}
```

The same holds for `set_row_scales`: do not give a row another adapter before its text is
finished and its state is reset.
`generate_causal` makes a new state for every call, so this concerns only loops of your own.
Models built from a spec recompute the whole text at every step, so their next token already
comes from the changed model.

### Added layers in the state

Create the state *after* you add [layers](./added-layers.md). `prefill` and `decode` refuse one
that was made before.

`truncate` needs nothing from a layer that treats every token on its own. A layer that looks
at earlier tokens keeps something about them, and its state must be able to go back.
The library's `AttentionLayer` can; with a window, it goes back only as far as the keys that it
still holds allow, or to 0. A state that you write refuses every shorter length, even 0, until
you implement `LayerState::truncate`. `reset()` works without it.
