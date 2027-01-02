# Serving

This guide covers three things that build on each other:

- the [HTTP server](#start-the-server): one local checkpoint behind an
  OpenAI-compatible API,
- the [engine](#the-engine-in-your-own-program) that the server runs, for
  programs that need many generations at the same time without HTTP,
- [decode states](#decode-states-that-can-be-copied-and-saved) that can be
  copied, shared between requests, and saved to disk.

<!-- Maintainers: `python3 scripts/check_release.py --gate guides` compiles
every Rust block in this guide, see EXPERIMENTS.md. -->

## Start the server

The server is a package of its own in [`server/`](server), so the library does
not depend on an HTTP stack. It serves one model that is already on this
machine:

```sh
cargo build --release --locked --manifest-path server/Cargo.toml
# A folder with config.json, SafeTensors weights, and tokenizer.json
server/target/release/transformers-server models/SmolLM-135M --model-name smollm
# A GGUF file
server/target/release/transformers-server models/SmolLM3-Q4_K_M.gguf
# A model in the Hugging Face cache; org/name@revision selects a version
server/target/release/transformers-server HuggingFaceTB/SmolLM-135M
```

A GGUF file brings its settings, tokenizer, and chat template along. Its
quantized weights are decoded, so in the default F32 they need about seven times
the size of a 4-bit file. At the start, the log lists the settings that the file
leaves out and the values that the server assumes; compare them with the
original model's `config.json`.
[Load a GGUF file](EXPERIMENTS.md#load-a-gguf-file) has the details.

The build above computes on the processor. For a GPU, choose the backend when
building; `--backend` selects one if a build has several:

```sh
# Apple GPUs
cargo build --release --locked --manifest-path server/Cargo.toml --features metal
# NVIDIA GPUs
cargo build --release --locked --manifest-path server/Cargo.toml --features cuda
```

Then ask it something. Every request can name the model or leave it out:

```sh
curl http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 8, "temperature": 0}'

curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello!"}], "stream": true}'
```

Clients of the OpenAI API work once they are pointed at the server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
stream = client.chat.completions.create(
    model="smollm",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=64,
    stream=True,
)
for part in stream:
    print(part.choices[0].delta.content or "", end="", flush=True)
```

Chat needs a chat template. Instruction-tuned checkpoints bring one; for
others, `--chat-template FILE` supplies a Jinja file, and `/v1/completions`
works without. A model that was not trained to end its turns may also need a
`stop` string.

### Options

`--help` explains every option. The ones that matter most:

| Option | Default | Meaning |
| --- | --- | --- |
| `--address IP:PORT` | `127.0.0.1:8080` | Reachable from this machine only, unless changed. |
| `--context TOKENS` | 4096, or the model's limit if less | Tokens one answer can use together with its prompt; more than the model's limit is refused. |
| `--slots COUNT` | 4 | Answers computed at the same time. |
| `--queue COUNT` | 64 | Answers that may wait before more are refused. |
| `--spare-rows COUNT` | 0 | Extra rows that only keep prompts for [reuse](#prompt-reuse). |
| `--prompt-step TOKENS` | 512 | Most prompt tokens computed between two tokens of a running answer; at least 3. |
| `--dtype` | `f32` | `f32`, `f16`, `bf16` (not on Metal, nor on NVIDIA GPUs before Ampere), or `auto` for the checkpoint's own, which is `bf16` for one in FP8. |
| `--max-new-tokens TOKENS` | what fits | Most new tokens that a request may ask for. |
| `--api-key-file FILE` | none | Key that clients must send; see [Security](#security). |

Memory for `slots + spare-rows` rows of `context` tokens is reserved at the
start and does not grow. One row of a standard decoder takes
`2 × layers × key-value heads × head size × context` numbers of the chosen
precision. If the rows do not fit, the server ends with an error. The
computation needs some memory as well: if a GPU runs out of it later, the
answers in progress fail with status 500, and the server goes on.

### How many slots?

- On a GPU, a model call costs little more for many rows than for one. A
  GeForce RTX 3090 took 1.5 to 3 times as long for 32 answers at once as for
  one, each with 128 tokens from SmolLM-135M. So use many slots, but leave some
  memory for the computation.
- On a CPU, the work grows with the rows, and small models gain only from
  larger batches. With eight rows in a call, a token took half as long as alone
  for SmolLM-135M and a third for Qwen3.5-0.8B. With two or four rows, the
  smaller model gained nothing.
- Idle slots and spare rows cost memory, not time: the engine moves the answers
  in progress to neighbouring rows, and a model call computes only these.
- While long prompts are read, a smaller `--prompt-step` keeps the answers in
  progress steadier, which matters most on a CPU.

The numbers for the GPU are from 2026-12-25, in F32 and F16; those for the CPU
from 2026-12-24, in F32 on an Apple M3 Max with six threads.

### The first requests on an NVIDIA GPU

CubeCL, the library that runs the model on the GPU, compiles each GPU program
when it is needed for the first time. The first request after a start therefore
takes long, and so do the first ones with a longer prompt or more answers at
once. For 16 new tokens, SmolLM-135M on the RTX 3090 took about 10 seconds at
the first request and 1 to 4 seconds at each of seven larger ones, but at most
0.5 seconds when they were repeated.

To keep the compiled programs, write a file `cubecl.toml` into the folder in
which you start the server, and name a folder that only you can write to:

```toml
[compilation]
cache = { file = "/path/to/programs" }
```

From the second start on, each of the same first requests took at most 0.6
seconds. CubeCL finds a stored program by its name and settings, not by its
code. Use an empty folder after every update of the server, and one folder for
each model of GPU. Otherwise the server can run outdated programs and give
wrong answers.

### Requests

| Route | |
| --- | --- |
| `POST /v1/completions` | Continues a text, a list of texts, a list of token IDs, or several such lists. |
| `POST /v1/chat/completions` | Answers a conversation, rendered with the chat template. |
| `GET /v1/models` | Lists the model with its context as `max_model_len`. |
| `GET /health` | 200 while the engine runs, 503 after it has stopped. |
| `GET /metrics` | Counters in the format of Prometheus. |

Both generating routes answer as a whole or, with `stream: true`, as
server-sent events that end with `[DONE]`. They understand:

- **Length:** `max_tokens` (also `max_completion_tokens` for chat). Plain
  completions default to 16 tokens as in the API, chat answers to what fits.
- **Choice of tokens:** `temperature`, `top_p`, `presence_penalty`,
  `frequency_penalty`, `logit_bias`, `seed`, and beyond the API `top_k`,
  `min_p`, and `repetition_penalty`. `temperature: 0` is greedy search. A
  setting that a request leaves out comes from the checkpoint's
  `generation_config.json`. If that file does not ask for sampling, a request
  without `temperature` is sampled with temperature 1, as in the API.
- **End:** `stop` (up to 16 strings), `ignore_eos`.
- **Several answers:** `n`. The seeds of the answers count up from the
  request's, so answer `i` can be repeated alone with `seed + i`.
- **Probabilities:** `logprobs` (`0` for completions, `true` for chat)
  reports the chosen tokens only, after penalties and truncation, that is,
  the distribution each token was drawn from. Tokens of a stop string are
  reported although their text is not.
- **Chat:** `continue_final_message` leaves the last message open for the
  model to continue, and `chat_template_kwargs` passes variables such as
  `enable_thinking` to the template.

Anything else that would change the answer is refused with status 400 and the
name of the field, never ignored: tools, images, JSON schemas, `echo`,
`suffix`, `best_of`, alternatives to the chosen tokens. Fields without an
effect on the answer (`user`, `metadata`, and a few more) are accepted.
`adapter` and `intervention` are reserved for per-request LoRA adapters and
activation steering, which do not exist yet.

### Reproducible answers

A request with `temperature: 0` or a `seed` gives the tokens that
[`generate_causal`](src/generation/causal.rs) gives for the same prompt and
settings, whatever else the server is computing. There is one limit:
computing several requests in one batch rounds the last bits of the scores
differently, so where two candidates are that close, the choice can differ.
A [test for real models](RELEASE_GATES.md#experimental-real-checkpoint-gates)
checks this with a model and a GPU of your choice.

### Load and overload

- When all slots are busy, requests wait in the order of their arrival. When
  the queue is full too, the server answers 429 with `Retry-After`.
- Requests that share the beginning of their prompt share its computation,
  also one after another; see [Prompt reuse](#prompt-reuse).
- If a client disconnects, its answer is not computed any further.
- A prompt longer than `--prompt-step` is read in parts, so running answers
  go on in between.
- `SIGINT` or `SIGTERM` stops the server: no new connections, and running and
  waiting answers get `--grace` seconds to finish. A second signal ends it at
  once.

### Security

- The default address accepts connections from this machine only. The server
  speaks plain HTTP. To serve other machines, set a key and put a proxy with
  TLS in front of it.
- The key comes from `--api-key-file` or the variable
  `TRANSFORMERS_SERVER_API_KEY`, never from the command line, where others
  could read it in the process list. Clients send it as
  `Authorization: Bearer KEY`; `/health` answers without.
- Without a key, a server on a loopback address accepts requests to
  `localhost` and loopback addresses only, so that web pages in a browser on
  the same machine cannot reach it under a name of their own. It sends no
  CORS headers.
- Prompts, answers, and keys are never logged. The log has token counts,
  times, and outcomes; `--log debug` adds methods, paths, and status codes.
- If a request fails inside the server, the client learns only that. The
  reason is in the log.
- Bodies are limited to `--max-body` bytes (4 MiB) and 30 seconds. The server
  does not limit how slowly a client sends its request *headers* or reads a
  streamed answer, and a stream that nobody reads keeps one of the
  `slots + queue` places. A proxy should limit both.
- A chat template is a program. It runs with limits on its size, time, and
  output, but use templates from sources you trust.

### Metrics

`transformers_generated_tokens_total`, `transformers_prompt_tokens_total`, and
`transformers_reused_prompt_tokens_total` count tokens.
`transformers_answers_running` and `transformers_answers_waiting` show the
load. `transformers_requests_total` counts requests by `outcome`: `finished`,
`canceled` (the client left), `failed`, `invalid`, and `busy`.
`transformers_time_to_first_token_seconds` and `transformers_request_seconds`
have a sum and a count each. `transformers_engine_busy_seconds_total` divided
by the time that passed is the load of the engine.

## The engine in your own program

`transformers::serving::Engine` is the server without HTTP. It works with
every decoder-only model of the crate, modular ones included, and with your
own implementations of `CausalLanguageModel`. Requests can join at any time;
each call of `step` computes one token for every running request and part of
the waiting prompts:

<!-- doctest-context engine
use burn::tensor::backend::Backend;
use transformers::CausalLanguageModel;

fn fragment<B: Backend, M: CausalLanguageModel<B>>(
    model: &M,
    vocabulary_size: usize,
    device: &B::Device,
    first_prompt: Vec<u32>,
    second_prompt: Vec<u32>,
) -> Result<(), Box<dyn std::error::Error>> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest engine -->
```rust
use transformers::{
    GenerationConfig, SamplingStrategy,
    serving::{Engine, EngineConfig, Event, Request},
};

let context = 2048;
let mut engine = Engine::new(model, EngineConfig::new(vocabulary_size, context), device)?;
let greedy = GenerationConfig {
    max_new_tokens: 100,
    ..Default::default()
};
let sampled = GenerationConfig {
    strategy: SamplingStrategy::Sample,
    temperature: 0.8,
    seed: 7,
    ..greedy.clone()
};
let first = engine.submit(Request::new(first_prompt, greedy))?;
engine.submit(Request::new(second_prompt, sampled))?;
while !engine.is_idle() {
    for event in engine.step() {
        match event {
            Event::Token { request, token_id, finish_reason, .. } => {
                println!("{}: {token_id} {finish_reason:?}", request == first);
            }
            Event::Failed { request, error } => eprintln!("{request:?}: {error}"),
            _ => {}
        }
    }
}
```

`submit` refuses requests that do not fit, and all requests once the queue is
full. `cancel` ends one early. A model call that rejects its input ends the
requests that took part in it and nothing else. A failure of the device, such
as too little memory, ends all running requests, because a GPU reports it late
and does not say whose it was; waiting requests are then served from an empty
state. The engine is synchronous and holds no thread;
[`server/src/worker.rs`](server/src/worker.rs) shows how to give it one.

On a GPU, the engine installs a panic hook through its `DeviceWatch`, because
Burn 0.21 does not report an allocation that failed
([SUPPORT.md](SUPPORT.md#memory-of-a-gpu)). The hook calls the one before it. If
your program sets another hook later, call the previous one from it.

### Prompt reuse

Requests that begin with the same tokens share the computed state of that
beginning: a system prompt, the earlier turns of a conversation, or several
answers to one question. The engine copies the state of the shared tokens from
the row of a running or finished request and computes only the rest;
`Event::Started` reports how many tokens were copied.

- Reuse starts at `minimum_reuse` tokens (16). `usize::MAX` turns it off.
- Finished rows keep their contents until a new request needs the row.
- Models with recurrent layers (Qwen3.5, Nemotron-H) or sliding windows forget:
  their state cannot go back to an earlier token, so a beginning can be reused
  only if its state was kept at the time. The engine keeps the state at the end
  of every prompt, and where a prompt parts from an earlier one. A system
  prompt is therefore computed twice before it is reused, or once if the
  requests arrive together. A conversation whose template renders earlier turns
  differently, as Qwen3.5's does, computes its last two turns again.
- Such states need free rows. If all slots are usually busy, add spare rows
  (`--spare-rows`): one for each system prompt or conversation to remember.
- Nemotron-H's reference code computes prompts and single tokens with
  slightly different formulas, so the engine reuses its prompts but not its
  generated tokens.

### Serve a steered model

The engine takes your own implementations of `CausalLanguageModel`, too. A
wrapper whose calls run with
[hooks](EXPERIMENTS.md#steer-and-read-generated-text) serves a steered model to
many requests at once:

```rust
use burn::{module::Module, tensor::{Tensor, backend::Backend}};
use transformers::{
    AutoCausalLm, CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput,
    ForwardOptions, HookedCausalLanguageModel, Result,
    cache::CacheConfig,
    intervention::{Hooks, Layer},
};

/// Adds a vector to the residual stream after one layer, for every token.
#[derive(Module, Debug)]
struct Steered<B: Backend> {
    model: AutoCausalLm<B>,
    layer: usize,
    direction: Tensor<B, 3>, // [1, 1, hidden]
}

impl<B: Backend> Steered<B> {
    fn hooks(&self) -> Hooks<'_, B> {
        let mut hooks = Hooks::new();
        let point = Layer::decoder(self.layer).residual_post();
        hooks.edit(point, |hidden| hidden + self.direction.clone());
        hooks
    }
}

impl<B: Backend> CausalLanguageModel<B> for Steered<B> {
    type Config = <AutoCausalLm<B> as CausalLanguageModel<B>>::Config;
    type State = <AutoCausalLm<B> as CausalLanguageModel<B>>::State;

    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.model.forward_with_hooks(input, options, &mut self.hooks())
    }

    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        self.model.new_decode_state(config, batch, device)
    }

    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.model.prefill_with_hooks(input, state, options, &mut self.hooks())
    }

    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.model.decode_with_hooks(input, state, options, &mut self.hooks())
    }
}
```

`Engine::new(&steered, ..)` takes it like any other model, and every answer is
the one that `generate_causal_with_hooks` gives to its request alone
([`tests/serving_hooks.rs`](tests/serving_hooks.rs)). This holds under two
conditions:

- The hooks treat every token alike and on its own. The engine decides which
  tokens share a call, so the row and the column of a token in a call say
  neither to which request it belongs nor where in its text it stands.
  Attention keys do say where: key `k` is token `k` of the same request, so
  `pattern().keys(..1)` is the link to the first token of each request.
- The hooks stay the same while the engine lives, because it reuses what
  earlier requests computed.

All requests get the same change. A change per request will be another
`ModelVariant` of `Request`; none exists yet.

### Serve a model with an adapter

An attached [LoRA adapter](TRAINING.md#freeze-parameters-without-cutting-the-graph)
is part of the model, so every request gets it
([`tests/serving_hooks.rs`](tests/serving_hooks.rs)). Attach it before
`Engine::new`: the engine reuses what earlier requests computed, so the model
must not change while it lives. Do not set `RowScales`. They tell the rows of
one batch which adapters to use, and the engine changes which request is in
which row.

For several adapters, run one engine for each. Copies of a model share its
weights and differ only in their adapters. An adapter per request will be
another `ModelVariant`, like a steering vector per request.

### Serve a model with layers of your own

`Engine::new(&extended, ..)` serves an `ExtendedModel` with
[added layers](EXPERIMENTS.md#add-layers-to-a-loaded-model) if each of them
treats every token on its own, as a `TokenLayer` does. A `SequenceLayer` whose
state depends on no token says so with `LayerState::remembers_nothing`. A layer
that remembers earlier tokens, such as an `AttentionLayer`, keeps them in a
state whose rows cannot be moved yet, so `Engine::new` refuses the model.

### Serve a model of your own

The engine asks for no more than `CausalLanguageModel`. If your model keeps its
[cache](EXPERIMENTS.md#cached-decoding-for-your-own-modules) in a
`cache::TensorDecodeState`, make that type its `State`: it has all the row
operations of the next section. A state of your own needs four of them:
`focus_rows`, `clear_rows`, `copy_rows_within`, and `reusable_prefix`.
`Engine::new` refuses a model whose state lacks one, and the error names it.

In a call of the engine, `prefill` and `decode` must

- read rows of different lengths. The tokens of a row come first and its padding
  last, and `token_mask` tells them apart. In `decode`, a row can hold padding only;
- continue each row after its `state.lengths()[row]` tokens and add exactly the
  new ones. The engine shows them a part of the state's rows, as many as the
  input has;
- return the scores after each row's last token, `[rows, 1, vocabulary]`. What
  stands there for a row without tokens does not matter;
- give a token the same result, up to rounding, whatever the other rows hold and
  however the text before it was cut into calls.

[`tests/serving_own_model.rs`](tests/serving_own_model.rs) is a complete model of
this kind. The engine reuses its prompts, but not its answers, because a
`TensorDecodeState` cannot know whether the model computes single tokens as it
computes longer inputs. A state that wraps it can say so with
`decode_matches_prefill`.

## Decode states that can be copied and saved

Every decode state implements `DecodeState`, whose rows are independent
sessions:

| Method | Effect |
| --- | --- |
| `fork` | An independent copy. No tensor is copied until one of the two is written. |
| `copy_rows` | Rows, or prefixes of rows, of another state of the same model replace rows of this one. Batch size and capacity may differ. |
| `copy_rows_within` | The same within one state, all copies at once. |
| `clear_rows` | Empties rows without touching the others. |
| `reusable_prefix` | How many leading tokens of a row can be copied. |
| `keeps_every_prefix` | Whether that is all of them at any length: no recurrent layer, no sliding window. |
| `decode_matches_prefill` | Whether generated tokens leave the state that a prompt with these tokens leaves, so that a later prompt can continue on them. A `TensorDecodeState` says no, and so does your own state unless you change that. |
| `focus_rows` | Lets model calls see a range of rows only. |
| `save`, `load` | A SafeTensors file with the used part of every row. |

For example, one long document can be read once and then asked several
questions, now and after a restart:

<!-- doctest-context session
use burn::tensor::backend::Backend;
use std::path::Path;
use transformers::{CausalLanguageModel, CausalLmInput, DecodeState, ForwardOptions, cache::CacheConfig};

fn fragment<B: Backend, M: CausalLanguageModel<B>>(
    model: &M,
    document: CausalLmInput<B>,
    device: &B::Device,
) -> transformers::Result<()> {
    __FRAGMENT__
    Ok(())
}
-->
<!-- doctest session -->
```rust
use transformers::cache::RowCopy;

let mut read = model.new_decode_state(CacheConfig::new(1, 4096)?, 1, device)?;
model.prefill(document, &mut read, &ForwardOptions::default())?;

// Every question starts from the document, in its own row.
let mut questions = model.new_decode_state(CacheConfig::new(8, 4096)?, 8, device)?;
let copies: Vec<RowCopy> = (0..8).map(|row| RowCopy::whole(0, row)).collect();
questions.copy_rows(&read, &copies)?;

// The name of the model and its revision guards against mixing up files.
let identity = "my-model@3f2a91c";
read.save(Path::new("document.safetensors"), identity)?;
let mut restored = model.new_decode_state(CacheConfig::new(1, 4096)?, 1, device)?;
restored.load(Path::new("document.safetensors"), identity)?;
```

- A copied row reads bit for bit like a row that received the tokens itself.
  A failed operation changes nothing.
- A file is loaded into a state of the same batch size, capacity, and layout;
  `copy_rows` then moves rows into a state of another size. Files are checked
  as untrusted input. A file holds what the model derived from the text, so it
  is as confidential as the text itself; it gets the permissions of any new
  file, even where it replaces one with stricter permissions.
- Keys and values that [hooks](EXPERIMENTS.md#steer-and-read-generated-text) edited are part
  of a row and move with it. Only a DeepSeek state cannot be saved while it holds some,
  because its files store latents.
- A T5 state cannot be narrowed with `focus_rows`, because its encoder output
  belongs to the whole batch, and the engine serves decoder-only models.
