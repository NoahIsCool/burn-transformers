# Working with checkpoints

The library reads Hugging Face model directories from your disk. It never
downloads anything, so fetch the files first, into a plain folder. The Hugging Face
cache holds links to files elsewhere, and the library refuses those.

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
- **`Cast(TensorDType::F32)`** converts the weights while loading. The default keeps
  the stored type, and many checkpoints are stored in 16 bits.
- **Loading is strict.** A missing or unknown tensor is an error. Parts that a family
  knows but does not run, such as a vision tower, are skipped and listed in
  `loaded.load_report()`.
- **Tokenizers** need the `tokenizers` feature.

`loaded` implements `HookedModel` and `StagedModel`, so pass it straight to your
experiments. `loaded.model()` is the model itself, which `generate_causal` and
`generate_causal_with_hooks` take.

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
messages into the exact prompt format the model was trained on. The
[qwen35_chat](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/qwen35_chat.rs)
example streams a reply.

## GPT-2 and Pythia

Many interpretability papers study GPT-2 or Pythia. `AutoCausalLm` does not load them,
but they have types of their own. GPT-2's repository holds its weights in seven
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

Both models implement `HookedModel` and `StagedModel`, so the functions behind the
[logit lens](./logit-lens.md) and [activation patching](./patching.md) run on them, and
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
    architecture::HookedModel,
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
- [Supported models](../supported-models.md): which families load, and how well
  they are tested.
