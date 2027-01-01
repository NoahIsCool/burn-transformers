# Working with checkpoints

The library reads models from your disk and never downloads anything. This chapter keeps
its model in a folder of its own, so fetch the files first. If the model you want is already
in the Hugging Face cache, or you have it as a GGUF file, see
[Models you already have](#models-you-already-have).

```sh
hf download HuggingFaceTB/SmolLM-135M --exclude "onnx/*" \
  --revision 1d461723eec654e65efdc40cf49301c89c0c92f4 --local-dir models/smollm-135m
```

`hf` is Hugging Face's command-line tool. Install it with
`pip install -U huggingface_hub`, or download the files in your browser. A fixed
`--revision` keeps your results reproducible if the repository changes, and
`--exclude` skips 1.6 GB of copies in another format.

SmolLM-135M is a good first model: about 540 MB, a Llama architecture, and quick on a
CPU.

```sh
cargo run --release --locked --features tokenizers --example llama_generate -- \
  models/smollm-135m "The capital of France is" 24
```

```text,wrap
The capital of France is Paris. It is the largest city in France and the second largest in the world. It is also the capital of the
```

The output shows both what the model knows and what it does not: a 135-million-parameter
model writes fluent text that is only partly true.

## Loading

```rust,no_run
use burn::backend::Flex;
use transformers::{
    AutoCausalLm, AutoLoadOptions, EncodeOptions,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
};

type B = Flex<f32, i32>;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = Default::default();
    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: DTypePolicy::Cast(TensorDType::F32),
            ..LoadOptions::default()
        },
        ..AutoLoadOptions::default()
    };
    let loaded = AutoCausalLm::<B>::load_local("models/smollm-135m", &options, &device)?;

    let tokenizer = loaded.tokenizer().ok_or("no tokenizer.json")?;
    let input = tokenizer
        .encode("The capital of France is", &EncodeOptions::default())?
        .to_causal_input::<B>(&device)?;
    println!("{:?}", input.token_ids.dims());
    Ok(())
}
```

- **`AutoCausalLm`** reads `config.json` and picks the model family.
  `AutoSeq2SeqLm` does the same for T5.
- **`Cast(TensorDType::F32)`** converts the weights while loading. Without it, most
  weights keep the type of the file, and many checkpoints are stored in 16 bits.
  [GGUF files](#gguf-files) and [FP8 checkpoints](#fp8-checkpoints) have defaults of their
  own. [Choosing a number format](../performance.md#choosing-a-number-format) says which
  types run on which device.
- **Loading is strict.** A missing or unknown tensor is an error. Parts that a family
  knows but does not run, such as a vision tower, are skipped and listed in
  `loaded.load_report()`.
- **Tokenizers** need the `tokenizers` feature.

`loaded` implements `HookedModel` and `StagedModel`, so pass it straight to your
experiments. It also implements `ModelWeights`, which gives you its
[weights by role](../building-blocks/weights.md). `loaded.model()` is the model itself, which `generate_causal` and
`generate_causal_with_hooks` take.

## Models you already have

`load_local` also takes a model that another program left on your disk. No copy is made.

### In the Hugging Face cache

Python's Transformers keeps its downloads in a shared cache, and so does `hf download`
without `--local-dir`. `HubCache` finds a model there by its name:

```rust,no_run
use burn::backend::Flex;
use transformers::{AutoCausalLm, AutoLoadOptions, checkpoint::HubCache};

type B = Flex<f32, i32>;

fn main() -> transformers::Result<()> {
    let snapshot = HubCache::from_env()?.snapshot("HuggingFaceTB/SmolLM-135M", None)?;
    let options = AutoLoadOptions::default();
    let loaded = AutoCausalLm::<B>::load_local(&snapshot, &options, &Default::default())?;
    println!("{:?}", loaded.source().revision()); // the exact commit
    Ok(())
}
```

`None` stands for the branch `main` as it was when you downloaded it. For a tag or a
commit, write `Some("…")`. Keep the printed commit with your results.

The examples `llama_generate` and `gemma_generate` take such a name in place of a folder:

```sh
cargo run --release --locked --features tokenizers --example llama_generate -- \
  HuggingFaceTB/SmolLM-135M "The capital of France is" 24
```

### GGUF files

A GGUF file is a complete model, made for programs such as llama.cpp and LM Studio. Pass
the path of the file in place of a folder. This works for all families that `AutoCausalLm`
loads, and in the examples `llama_generate`, `gemma_generate`, `logit_lens`,
`activation_patching`, `steering`, and `lora`:

```sh
cargo run --release --locked --features tokenizers --example logit_lens -- MODEL.gguf
```

You get the same type of model with the same activation points, so every experiment runs
unchanged. Its results can still differ, mainly for two reasons:

- **The weights are not the published ones.** Most GGUF files store them rounded to between
  2 and 8 bits. With an 8-bit file of SmolLM-135M, the [steering](./steering.md) example
  already writes other sentences. To make a statement about the published model, load its
  original files.
- **The file leaves some settings out.** The library then assumes what llama.cpp assumes. For
  example, Mistral 7B v0.1 attends only to the last 4,096 tokens, but its GGUF file does not
  say so.

Print both facts with your results:

```rust
# use burn::tensor::backend::Backend;
use transformers::{AutoCausalLm, LoadedModel};

/// Prints how a GGUF file stored the weights, and the settings that it left out.
fn describe<B: Backend>(loaded: &LoadedModel<AutoCausalLm<B>>) {
    if let Some(origin) = &loaded.load_report().gguf {
        for storage in &origin.storage {
            println!("{} tensors in {}", storage.tensors, storage.tensor_type);
        }
        println!("assumed: {:?}", origin.assumed);
    }
}
```

The weights are unpacked while they load, by default to F32. Only a file that stores most of
its weights in F16 or BF16 keeps that type, unless you [cast it](#loading) too. In F32, a
4-bit file needs about seven times its size in memory.

The example
[gguf_inspect](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/gguf_inspect.rs)
lists what a file contains without loading it. The
[activation guide](https://github.com/NoahIsCool/burn-transformers/blob/main/EXPERIMENTS.md#load-a-gguf-file)
describes the smaller differences: the rebuilt tokenizer can split some texts differently,
and generation can stop at more end tokens.

## FP8 checkpoints

Some models are published in FP8. Each weight of a matrix is an 8-bit floating-point
number, and a *scale*, one more number for each block of the matrix, brings the weights of
that block to their real size. The loader reads the form that DeepSeek uses. The files of
DeepSeek-V3, V3.1, and R1 have it, and so do the `-FP8` editions of Qwen3 and Qwen3.5-27B.

> **No published FP8 weights have been read or run with this library, so no FP8 checkpoint
> is supported.** Three tiny models in this format give the same logits as Python's
> Transformers with the decoded weights. For 16 published checkpoints, the names, shapes, and
> sizes that their files declare were checked and fit the loader. That does not prove that each
> one loads: for Qwen3-0.6B, 1.7B, and 4B it also depends on values that nobody has read yet.

You load such a folder like any other. Each matrix is multiplied by its scales while it is
read, and the model then computes with ordinary weights. The matrices are **BF16 by
default**. If none of the model's other weights is stored in BF16, as in
`Qwen3-30B-A3B-FP8`, the default turns those into BF16 too, because the model uses them
together.

- **On Metal, and on NVIDIA GPUs older than Ampere, choose the type.** Burn 0.21 cannot
  compute in BF16 there. Use `DTypePolicy::Cast(TensorDType::F16)` or
  `DTypePolicy::Cast(TensorDType::F32)`, as under [Loading](#loading).
- **Plan the memory.** In BF16 or F16, a matrix takes twice the space that it has in the file,
  and in F32 four times. The weights of DeepSeek-V3 need 1.34 TB in BF16.
- **Do not expect the logits of the official FP8 programs.** Those also round the activations
  to 8 bits. This library does not, so you get what the weights give in the type that you
  load.
- **Other 8-bit formats are not read:** files in the `compressed-tensors` format, such as
  GLM-4.5-Air-FP8, and weights of the type `F8_E5M2`. Neither are the 4-bit matrices of
  DeepSeek-V4.

The load report says how much was decoded:

```rust
# use burn::tensor::backend::Backend;
use transformers::{AutoCausalLm, LoadedModel};

/// Prints how much of a checkpoint was stored in FP8.
fn describe_fp8<B: Backend>(loaded: &LoadedModel<AutoCausalLm<B>>) {
    if let Some(fp8) = &loaded.load_report().fp8 {
        println!("{} matrices with {} weights", fp8.matrices, fp8.elements);
    }
}
```

For a tiny Qwen3 with random weights, from the library's tests, it prints:

```text
28 matrices with 36864 weights
```

If the scales of a matrix are missing, loading stops with an error that names the matrix.
The [model status page](https://github.com/NoahIsCool/burn-transformers/blob/main/ARCHITECTURE_COMPATIBILITY.md#fp8-checkpoints)
lists the 16 published checkpoints and every comparison that has run.

## Generating

This function continues a text. It starts from the generation settings that come with
the checkpoint:

```rust
# use burn::tensor::backend::Backend;
use transformers::{
    AutoCausalLm, CausalGenerationRequest, EncodeOptions, LoadedModel, cache::CacheConfig,
    generate_causal,
};

/// Writes up to 24 tokens after `text`.
fn complete<B: Backend>(
    loaded: &LoadedModel<AutoCausalLm<B>>,
    text: &str,
    device: &B::Device,
) -> Result<String, Box<dyn std::error::Error>> {
    let tokenizer = loaded.tokenizer().ok_or("no tokenizer.json")?;
    let prompt = tokenizer
        .encode(text, &EncodeOptions::default())?
        .to_causal_input::<B>(device)?;
    let [batch, prompt_tokens] = prompt.token_ids.dims();
    let mut generation = loaded.generation_defaults().clone();
    generation.max_new_tokens = 24;

    let output = generate_causal(
        loaded.model(),
        CausalGenerationRequest {
            prompt,
            cache: CacheConfig::new(batch, prompt_tokens + 24)?,
            generation,
            prefill_chunk_size: None,
            vocabulary_size: loaded.model().config().vocabulary_size(),
        },
    )?;
    Ok(tokenizer.decode(&output.sequences[0].token_ids, true)?)
}
```

Some checkpoints sample by default. The random seed is fixed, so every run still
writes the same text; change `generation.seed` to get another one. To always take the
most likely token, set `generation.strategy = SamplingStrategy::Greedy`.

To print text while it is written, use `generate_causal_streaming` together with
`tokenizer.decode_stream(true)`. [Generation and caches](../building-blocks/generation.md)
explains the settings.

## Chat models

With the `chat-templates` feature, `tokenizer.encode_chat(...)` turns a list of
messages into the prompt format the model was trained on. The
[qwen35_chat](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/qwen35_chat.rs)
example streams a reply.

The format comes from the *chat template*, a small program in the model's folder. In Python, a
template sees the entries of a dictionary in the order in which you wrote them. Here it sees
them sorted by name, which can change the text of tool definitions.

Because anyone can publish a template, the library limits what it may do. A template that
nests too deeply, or that tries to load another file, is refused with an
`Error::Tokenizer`. So is one that uses a loop in a way that the template engine would not run
as written. None of 146 published templates that were checked is refused. The limits stop
templates that would overflow the stack or print without end, but they do not make every
template safe. One can still be written to run for a very long time, or to use up your memory,
which can end your program. Use templates only from publishers that you trust.

## GPT-2 and Pythia

Many interpretability papers study GPT-2 or Pythia. `AutoCausalLm` does not load them,
but they have types of their own, which read SafeTensors files. GPT-2's repository holds its weights in seven
formats, so name the files you need:

```sh
hf download openai-community/gpt2 \
  config.json model.safetensors tokenizer.json tokenizer_config.json \
  --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e --local-dir models/gpt2
```

```rust
use std::{error::Error, path::Path};

# use burn::tensor::backend::Backend;
use transformers::{
    LocalTokenizer,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    models::{
        config::ModelConfig,
        gpt2::{Gpt2Config, Gpt2ForCausalLm},
    },
};

fn load_gpt2<B: Backend>(
    root: &Path,
    device: &B::Device,
) -> Result<(Gpt2ForCausalLm<B>, LocalTokenizer), Box<dyn Error>> {
    let json = std::fs::read_to_string(root.join("config.json"))?;
    let mut model = Gpt2ForCausalLm::init(Gpt2Config::from_json_str(&json)?, device)?;
    let options = LoadOptions {
        dtype_policy: DTypePolicy::Cast(TensorDType::F32),
        ..LoadOptions::default()
    };
    model.load_checkpoint(root, &options)?;
    Ok((model, LocalTokenizer::from_directory(root)?))
}
```

For Pythia, use `GptNeoXConfig` and `GptNeoXForCausalLm` from `models::gpt_neox` in the
same way.

**Run both in F32.** GPT-2 is stored in F32, so the cast only makes that explicit. Pythia-160M
is stored in F16 and needs it. For this book, we ran each model in F16 and in F32 on January 1,
2027, on an Apple M3 Max, with the two texts given under
[Choosing a number format](../performance.md#choosing-a-number-format):

- **Pythia-160M** in F16 gave another most likely next token at 5 of the 36 positions on the
  GPU, with logits off by up to 0.79. On the CPU, 33 of the 36 tokens changed, and the logits
  were off by up to 16. The logits themselves reach 846.
- **GPT-2** in F16 on the GPU gave the same most likely next token at all 36 positions, with
  logits off by up to 0.38. In other texts, a few of these tokens changed. On the CPU, the
  logits were off by up to 4.7, and 2 of the 36 tokens changed. The logits themselves reach 191.

Versions of this library from before December 26, 2026 could lose whole tokens in F16, without
an error: on a GPU, and on any device while gradients were recorded. This concerns GPT-2,
Pythia, and models that you composed with a LayerNorm. Run such experiments again. Pythia in
F16 could also give only NaN in earlier versions, because the products of queries and keys
inside its attention can exceed 65,504, the largest number in F16.

Both models implement `HookedModel`, `StagedModel`, and `ModelWeights`, so the functions
behind the [logit lens](./logit-lens.md) and [activation patching](./patching.md) run on them, and
so does the one that finds the direction for [steering](./steering.md). You can read their
[attention patterns](../building-blocks/attention.md#patterns-of-a-loaded-checkpoint)
without changing a setting. They have no cached generation. To write text, with or
without hooks, [rerun the whole text](../building-blocks/generation.md#rerun-the-whole-text)
for each new token.

## Encoder-decoder models

T5 checkpoints load the same way through `AutoSeq2SeqLm`. The
[flan_t5_small](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/flan_t5_small.rs)
example translates a sentence with beam search. Its model is a download of 310 MB:

```sh
hf download google/flan-t5-small \
  config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json \
  --revision 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab --local-dir models/flan-t5-small
```

```sh
cargo run --release --locked --features tokenizers --example flan_t5_small -- \
  models/flan-t5-small "translate English to German: The house is wonderful."
```

```text
Das Haus ist schön.
finish=EndOfSequence { token_id: 1 } score=-0.601139 tokens=6
```

The score is the mean log-probability of the generated tokens, the end token included.

The files of the original T5, such as `google-t5/t5-small`, also hold a table that no
code uses, and loading then reports one unexpected tensor.
[Allow it](../troubleshooting.md#loading) with
`KeyMatcher::exact("decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight")`.

Such a model reads two sequences: the source, and the target written so far. Its
decoder reads the source through cross-attention, which has activation points of its
own. This function shows which source tokens the last block attends to:

```rust
# use burn::tensor::{Tensor, backend::Backend};
use transformers::{
    CausalLmInput, ForwardOptions, Result, Seq2SeqInput,
    attention::AttentionPrecisionMode,
    intervention::{Hooks, Layer},
    models::t5::T5ForConditionalGeneration,
};

/// Cross-attention pattern of the last block, `[batch, head, target, source]`.
fn alignment<B: Backend>(
    model: &mut T5ForConditionalGeneration<B>,
    source: CausalLmInput<B>,
    target: CausalLmInput<B>,
) -> Result<Tensor<B, 4>> {
    for block in &mut model.decoder.block {
        if let Some(cross) = &mut block.cross_attention {
            let attention = &mut cross.enc_dec_attention.attention;
            attention.precision_mode = AttentionPrecisionMode::EagerFp32Softmax;
        }
    }
    let last = Layer::decoder(model.decoder.block.len() - 1);
    let mut hooks = Hooks::new();
    let pattern = hooks.capture(last.cross_attention().pattern());
    let input = Seq2SeqInput { encoder: source, decoder: target };
    model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
    hooks.get(&pattern)
}
```

The target begins with T5's start token, 0. Take the model out of a loaded checkpoint
with `let AutoSeq2SeqLm::T5(mut model) = loaded.into_model() else { … };`.

## Next

- [The logit lens](./logit-lens.md): watch a prediction form.
- [Activation patching](./patching.md): find where the model keeps a fact.
- [Steering](./steering.md): change what the model writes.
- [Direct logit attribution](./logit-attribution.md): split a prediction into the parts
  that each layer and head added.
- [Layers of your own in loaded models](../building-blocks/added-layers.md): make a module
  part of the model.
- [LoRA adapters](../fine-tuning.md#lora-adapters): train, load, and merge them.
- [Sparse dictionaries](../sparse-dictionaries.md): split an activation into features.
- [Supported models](../supported-models.md): which families load, and how well
  they are tested.
