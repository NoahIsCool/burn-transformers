# Troubleshooting

## Building

**`no matching package named transformers`**

The package is called `burn-transformers`. Use that as the dependency key, or write
`transformers = { package = "burn-transformers", … }`.

**Type errors that mention two versions of Burn**

Your crate and this one use different Burn versions. Pin Burn exactly as in
[Getting started](./getting-started.md#start-your-own-project): version `=0.21.0`,
without its default features.

**An example is skipped or cargo asks for features**

Most examples need `--features`. Cargo's message names the missing ones, for example
`--features="std flex autodiff"`. The [Examples](./examples.md) page shows complete
commands.

**`tokenizer()` returns something without an `encode` method**

Enable the `tokenizers` feature. Chat functions also need `chat-templates`.

**`cannot open source file "crt/mma.h"` on an NVIDIA GPU**

The program compiles GPU kernels while it runs and cannot find the CUDA headers. Install
a CUDA toolkit and set `CUDA_PATH` to its folder. The driver and NVIDIA's Python packages
do not contain all of them.

**An error about `__nv_bfloat16` on an NVIDIA GPU**

GPUs older than Ampere cannot multiply BF16 matrices with Burn 0.21. Load the checkpoint
in [F32 or F16](./checkpoints/index.md#loading).

**Your own layer gives very different numbers on a GPU than on the CPU**

With Burn 0.21, `reshape` and `unsqueeze_dim` can go wrong there when they add a dimension
([GPU habits](./building-blocks/backends.md#gpu-habits)).

## Hooks

**"activation point is unavailable on this execution path"**

The model does not compute that tensor. For `.scores()` and `.pattern()`, switch the
model to [`EagerFp32Softmax`](./building-blocks/attention.md#reading-scores-and-patterns).
For anything else, print
[the model's catalog](./building-blocks/points.md#asking-the-model). In a
[staged run](./building-blocks/stages.md), a hook works only in the call that runs its
block.

**"requested activation was not visited during this forward pass"**

The list of points names this one, but no code emitted it. In
[your own module](./building-blocks/custom-modules.md#your-own-activation-points), call
`hooks.apply` for every point that you list.

**"outside extent"**

A selection such as `.token(9)` is larger than the tensor. Indices start at zero.

**An edit has no effect on generated text**

`generate_causal` takes no hooks. Pass them to
[`generate_causal_with_hooks`](./building-blocks/generation.md#generate-with-hooks).

**"hooks in cached passes are not implemented for model_type …"**

So far, only checkpoints of the Llama family and Gemma take hooks while they generate. For
the others, [rerun the whole text](./building-blocks/generation.md#rerun-the-whole-text)
for each new token.

## Loading

**"resolves outside the model source root"** or **"resolves outside repository root"**

The folder holds a link to a file elsewhere, and the library does not follow such links.
Copy the file into the folder. The links of the Hugging Face cache are the exception: pass
[the cached model itself](./checkpoints/index.md#in-the-hugging-face-cache), not a folder of
your own links to it.

**"mapping source tensor … does not exist"** or **"strict checkpoint validation failed"**

Loading is strict. The first error (`MissingMappingSource`) names a tensor that the files
lack. The second (`StrictValidation`) counts the tensors that do not fit, and its
`report` lists them. Check that all files are complete and that `config.json` belongs to
these weights. A fine-tune that renamed tensors does not load. If it only added tensors
that you do not need, list them in `LoadOptions::allow_unexpected`, for example
`vec![KeyMatcher::exact("value_head.weight")]`. `KeyMatcher` is in
`transformers::checkpoint`.

**"checkpoint tensor `lm_head.weight` is not equivalent to owner `shared.weight`"**

Version 5 of Python's Transformers saved this FLAN-T5 or T5 v1.1 model. It writes
`"tie_word_embeddings": true`, although the model has an output matrix of its own. Set the
value to `false` in `config.json`.

**A T5 model saved by Transformers 5 gives much flatter probabilities than in Python**

`config.json` says `"scale_decoder_outputs": false`, and `model.safetensors` has no
`lm_head.weight`. Version 5 of Transformers writes such files for FLAN-T5 and T5 v1.1
models that it created from a configuration, or that got new tokens with
`resize_token_embeddings`. The library loads them without an error but divides every
logit by the square root of `d_model`. Save a copy of `shared.weight` under the name
`lm_head.weight`, and set `"tie_word_embeddings"` to `false` in `config.json`.

**"backend cannot store checkpoint dtype"**

The checkpoint is stored in BF16, which Burn 0.21 cannot use on Metal. Load it with
`DTypePolicy::Cast(TensorDType::F16)`, or with `F32` for Gemma 3 and where small
differences matter.

**`CheckpointError::RangeHazard`**

The library does not load Gemma 3 in F16, because its activations can overflow. Load it
with `DTypePolicy::Cast(TensorDType::F32)`.

**`loaded.tokenizer()` is `None`**

The folder has no `tokenizer.json`, or the GGUF file has no vocabulary. Or the `tokenizers`
feature is off (the default), or you set `load_tokenizer: false`.

**"outside model vocabulary size"**

If encoding causes this, the text has a special token that the model cannot read, such as
`<image_soft_token>` in the text-only Gemma 3 270M. Take the token out of your text. If it
is not there, the chat template or the tokenizer added it.

In that case, or if loading causes the error, the tokenizer does not fit the model. Its
`tokenizer.json` belongs to another model, or it got new tokens and the model was not
resized for them:

- **A new token for padding:** set `"pad_token"` in `tokenizer_config.json` to a token
  that the model has, such as the value of `"eos_token"`. If an error then names
  `pad_token_id`, give that entry of `config.json` or `generation_config.json` the ID of
  the same token.
- **Any other new token:** set `load_tokenizer: false`, open the tokenizer with
  `LocalTokenizer::from_directory`, and keep the token out of your inputs. Chat
  templates can write it too.

**"is not rectangular"** or **"no pad token is declared"**

The prompts in a batch have different lengths. Pad them as in
[Prompts of different lengths](./building-blocks/inputs.md#prompts-of-different-lengths).

## Training

**The loss starts in the hundreds**

The model reuses its embedding as the output layer (`tie_word_embeddings: true`) and
starts from Burn's default initialization. Build it with
[`init_with`](./building-blocks/initialization.md).

**The loss barely moves**

Check that you train on every position (`LogitsSelection::All`). The default keeps only
the last one, which teaches the model very little per step.

**The loss falls to almost zero at once**

The targets are not shifted by one, so the model only repeats the token it sees.

**A reloaded model gives different results, or fails with "shape mismatch for linear.weight"**

You probably saved the result of `valid()`. Save the training model and call
`valid()` after loading ([why](./basic-workflow/generate.md#save-the-architecture-with-the-weights)).

**A copy of a new model gives different results**

Burn draws weights when they are first used, and a copy made before that draws its own.
Call `model.num_params()` before `model.clone()`
([Devices and seeds](./building-blocks/backends.md#devices-and-seeds)).

**A test with a fixed seed fails now and then**

Tests that run at the same time share one random generator
([Devices and seeds](./building-blocks/backends.md#devices-and-seeds)).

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
