# Working with checkpoints

The library reads Hugging Face model directories from your disk. It never
downloads anything, so fetch the files first with any tool:

```sh
hf download HuggingFaceTB/SmolLM-135M \
  --revision 1d461723eec654e65efdc40cf49301c89c0c92f4 --local-dir models/smollm-135m
```

A fixed `--revision` keeps your results reproducible if the repository changes.
SmolLM-135M is a good first model: 538 MB, a Llama architecture, and quick on a
CPU.

```sh
cargo run --release --locked --features tokenizers --example llama_generate -- \
  models/smollm-135m "The capital of France is" 24
```

```text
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
- **Loading is strict.** Every tensor must be used, and none may be missing.
- **Tokenizers** need the `tokenizers` feature.

`loaded` implements `HookedModel` and `StagedModel`, so pass it straight to your
experiments. `loaded.model()` is the model itself, which `generate_causal` takes.

## Chat models

With the `chat-templates` feature, `tokenizer.encode_chat(...)` turns a list of
messages into the exact prompt format the model was trained on. The
[qwen35_chat](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/qwen35_chat.rs)
example streams a reply.

## Next

- [The logit lens](./logit-lens.md): watch a prediction form.
- [Steering](./steering.md): change what the model writes.
- [Supported models](../supported-models.md): which families load, and how well
  they are tested.
