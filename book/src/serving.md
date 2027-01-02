# Serving many requests

Answer many prompts at the same time with one model. They may arrive at any moment, differ in
length, and have settings of their own. An answer that ends makes room for the next one while
the others go on, which is called *continuous batching*.

There are two ways to use it: an `Engine` inside your own program, and an HTTP server that
understands clients of the OpenAI API. Both are experimental.

Every answer has the tokens that [`generate_causal`](./building-blocks/generation.md) gives to
its prompt alone, sampled ones included if the seed is the same. There is one limit. Prompts
that are computed together are rounded differently in the last digits, so where two tokens
score almost the same, the other one can win.

## In your own program

`submit` hands a request to the engine, and each call of `step` computes the next token of
every running answer:

```rust
# use std::{collections::HashMap, error::Error};
# use burn::tensor::backend::Backend;
# use transformers::{CausalLanguageModel, GenerationConfig};
use transformers::serving::{Engine, EngineConfig, Event, Request};

/// Greedily answers every prompt with up to 50 tokens, eight prompts at a time.
fn answer_all<B: Backend, M: CausalLanguageModel<B>>(
    model: &M,
    prompts: Vec<Vec<u32>>,
    vocabulary_size: usize,
    device: &B::Device,
) -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
    // A prompt and its answer together have room for 1024 tokens.
    let mut config = EngineConfig::new(vocabulary_size, 1024);
    config.slots = 8;
    config.queue = prompts.len();
    let mut engine = Engine::new(model, config, device)?;

    let mut answers = vec![Vec::new(); prompts.len()];
    let mut places = HashMap::new();
    for (place, prompt) in prompts.into_iter().enumerate() {
        let settings = GenerationConfig { max_new_tokens: 50, ..GenerationConfig::default() };
        places.insert(engine.submit(Request::new(prompt, settings))?, place);
    }
    while !engine.is_idle() {
        for event in engine.step() {
            match event {
                Event::Token { request, token_id, .. } => {
                    answers[places[&request]].push(token_id);
                }
                Event::Failed { error, .. } => return Err(error.into()),
                _ => {}
            }
        }
    }
    Ok(answers)
}
```

- **You can submit between any two steps.** A request takes a free slot or waits in the queue.
  When the queue is full, `submit` returns an error, and you can try again later.
- **Memory is reserved at the start**, `slots` times the context, and does not grow.
- **Every request has its own `GenerationConfig`**: length, sampling, seed, stop sequences,
  penalties. [Generation and caches](./building-blocks/generation.md) explains the fields.
- **`cancel`** ends a request early.
- **Prompts that begin alike share the work.** The engine copies what it computed for the
  common beginning, such as a system prompt, from 16 tokens on. `Event::Started` says how many
  tokens were copied. Qwen3.5, Nemotron-H, and sliding windows cannot go back to an earlier
  token, so there the engine has to keep a copy at the right place, which
  [needs free rows](https://github.com/NoahIsCool/burn-transformers/blob/main/SERVING.md#prompt-reuse).

The example
[continuous_batching](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/continuous_batching.rs)
answers eight prompts one by one and then together, and compares tokens and times.

### With hooks, adapters, or layers of your own

An experiment over many prompts can use the engine, too:

- **Hooks.** Wrap the model in a type whose calls run with [hooks](./building-blocks/hooks.md),
  and pass the wrapper to `Engine::new`. The guide has
  [such a wrapper for steering](https://github.com/NoahIsCool/burn-transformers/blob/main/SERVING.md#serve-a-steered-model).
  The hooks must treat every token alike, because the engine decides which tokens are computed
  together. Like all hooks with a cache, they work only for
  [some families](./building-blocks/generation.md#generate-with-hooks).
- **LoRA adapters.** Attach the [adapter](./fine-tuning.md#lora-adapters) before you create the
  engine. Every request then uses it.
- **[Added layers](./building-blocks/added-layers.md)** work if they treat every token on its
  own. The engine refuses a model with a layer that remembers earlier tokens.

One engine gives all requests the same hooks and adapters. Do not change them while it lives,
because it reuses what it computed for earlier requests.

### Which models

The engine takes every decoder that `generate_causal` takes: the checkpoints that
`AutoCausalLm` loads, and models built from a spec. The latter are slow here as well, because
they compute the whole text again for every token. GPT-2, Pythia, and T5 cannot be served.

## Over HTTP

The server is a package of its own in the repository. It serves one checkpoint that is already
on this machine: a folder, a GGUF file, or the name of a model in the Hugging Face cache.

```sh
cargo run --release --locked --manifest-path server/Cargo.toml -- MODEL
```

This computes on the processor. For a GPU, write `--features metal` or `--features cuda` in
front of `--`. Then ask it something:

```sh
curl http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}'
```

`/v1/chat/completions` answers conversations if the model has a chat template, and with
`"stream": true` an answer arrives piece by piece. `--help` lists the options.

- **Only this machine can reach it**, unless you change `--address`. It speaks plain HTTP. To
  serve others, set an API key and put a proxy with TLS in front.
- **It does not log prompts, answers, or keys.**
- **It refuses what it cannot do.** Tools, images, and JSON schemas are an error with the name
  of the field, and so are adapters and interventions for a single request.

[SERVING.md](https://github.com/NoahIsCool/burn-transformers/blob/main/SERVING.md) has the
rest: all options and request fields, how many slots to use, security, metrics, and serving a
model of your own.
