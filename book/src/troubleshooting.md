# Troubleshooting

## Building

**`no matching package named transformers`**

The package is called `burn-transformers`. Use that as the dependency key, or write
`transformers = { package = "burn-transformers", … }`.

**Type errors that mention two versions of Burn**

Your crate and this one use different Burn versions. Pin `burn = "=0.21.0"`.

**An example is skipped or cargo asks for features**

Most examples need `--features`. The [Examples](./examples.md) page lists them.

**`tokenizer()` returns something without an `encode` method**

Enable the `tokenizers` feature. Chat functions also need `chat-templates`.

## Hooks

**"activation point is unavailable on this execution path"**

The model does not compute that tensor. For `.scores()` and `.pattern()`, switch the
model to [`EagerFp32Softmax`](./building-blocks/attention.md#reading-scores-and-patterns).
For anything else, print
[the model's catalog](./building-blocks/points.md#asking-the-model).

**"requested activation was not visited during this forward pass"**

The point exists, but this run never reached it. In a
[staged run](./building-blocks/stages.md), a hook works only in the call that runs
its block.

**"outside extent"**

A selection such as `.token(9)` is larger than the tensor. Indices start at zero.

**An edit has no effect on generated text**

Hooks do not act on cached generation. Rerun the full sequence for each token, as in
[Steering](./checkpoints/steering.md#generating-with-it).

## Loading

**A checkpoint error lists missing or unexpected tensors**

Loading is strict. Check that all files are complete and that `config.json` belongs
to these weights. A fine-tune that added or renamed tensors does not load.

**`CheckpointError::RangeHazard`**

Gemma 3 overflows in F16. Load it with `DTypePolicy::Cast(TensorDType::F32)`.

**`loaded.tokenizer()` is `None`**

The directory has no `tokenizer.json`.

## Training

**The loss starts in the hundreds**

The model uses Burn's default initialization. Build it with
[`init_with`](./building-blocks/initialization.md).

**The loss barely moves**

Check that you train on every position (`LogitsSelection::All`) and that the targets
are shifted by one.

**A reloaded model gives different results**

You probably saved the result of `valid()`. Save the training model and call
`valid()` after loading ([why](./basic-workflow/generate.md#save-the-architecture-with-the-weights)).

**An adapter does not learn**

Make sure that a `#[derive(Module)]` struct owns it, and that you froze the backbone
with `no_grad()` instead of detaching its output
([Fine-tuning](./fine-tuning.md#freeze-the-backbone)).

## Generation

**`temperature` changes nothing**

The default strategy is greedy. Set `strategy: SamplingStrategy::Sample`.

**An error about cache capacity**

`CacheConfig` needs one row per sequence and room for the longest prompt plus the new
tokens. It may not exceed the model's `max_position_embeddings`.

## Still stuck?

Open an [issue](https://github.com/NoahIsCool/burn-transformers/issues) with the
commit, the backend, the Cargo features, and the complete error.
