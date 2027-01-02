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
([GPU habits](./building-blocks/backends.md#gpu-habits)). To add one dimension, use
`transformers::operations::insert_axis`.

If the numbers are wrong only in F16, look for Burn's own `LayerNorm` and its `attention`
function. In Burn 0.21, the first can lose a whole token on a GPU and the second can return
NaN. Use `LayerNormConfig` from `transformers::normalization` and the
[attention parts](./building-blocks/custom-modules.md#ready-made-parts) of this library instead.

## Hooks

**"activation point is unavailable on this execution path"**

The model does not show hooks that tensor. Print
[its catalog](./building-blocks/points.md#asking-the-model) to see what it has. The usual
causes are:

- **`.scores()` and `.pattern()`:** T5 needs
  [`EagerFp32Softmax`](./building-blocks/attention.md#reading-scores-and-patterns) first, and
  Muse Glimmer has neither.
- **`residual_mid()`, `mlp_content()`, `mlp_neurons()`, `self_attention().head_output()`, the
  inputs of single heads, and the divisors of the norms:** Muse Glimmer, T5, GPT-2, and
  GPT-NeoX do not have them yet.
- **A [staged run](./building-blocks/stages.md):** a hook works only in the call that runs
  its block.

**"requested activation was not visited during this forward pass"**

The list of points names this one, but no code emitted it. In
[your own module](./building-blocks/custom-modules.md#your-own-activation-points), call
`hooks.apply` for every point that you list.

**"the router's scores decide which experts run; edit mlp.router_logits instead"**

`expert_ids()` can be read but not edited. To change which experts run, edit
`router_logits()`. `PointInfo::is_read_only()` tells you which points are like this, so a
tool that edits every point can skip them.

**"outside extent"**

A selection such as `.token(9)` is larger than the tensor. Indices start at zero.

**An edit has no effect on generated text**

`generate_causal` takes no hooks. Pass them to
[`generate_causal_with_hooks`](./building-blocks/generation.md#generate-with-hooks).

**"hooks in cached passes are not implemented for model_type …"**

Muse Glimmer does not take hooks while it generates yet.
[Rerun the whole text](./building-blocks/generation.md#rerun-the-whole-text) for each new token
instead.

**"has experts instead of one MLP"**, **"has no attention heads"**, or **"has multi-head latent attention"**

You asked for [weights](./building-blocks/weights.md) that this layer does not have. Read
a layer of experts with `experts(layer)`. Gated DeltaNet and Mamba-2 layers have no heads,
so there is no `attention_weights` for them. Neither is there for the latent attention of
DeepSeek: a norm lies between the hidden state and the keys and values, and no single
matrix describes that.

## Layers of your own

These errors come from an `ExtendedModel`
([Layers of your own in loaded models](./building-blocks/added-layers.md)).

**"layers cannot replace or wrap a computation of this model yet"**

`replace` and `wrap` do not work in Muse Glimmer, T5, GPT-2, and GPT-NeoX yet. There, `insert`
the layer after an activation.

**"layers added to this model do not run in cached passes, which generate text"**

Muse Glimmer does not generate text through the cache with added layers yet.
[Rerun the whole text](./building-blocks/generation.md#rerun-the-whole-text) for each new token.
If you wrap a model built from a spec, GPT-2, or GPT-NeoX in an `ExtendedModel`, the compiler
already refuses `generate_causal`.

**"an added layer replaces decoder.layers.1.mlp, which emits this activation"**

The computation that you replaced no longer runs, so nothing inside it can be hooked. Its
input and output still can, and so can the points of your own layer. If you need both, add
the layer with `wrap` instead of `replace`.

**"the layer that wraps this computation did not run it"**

A layer added with `wrap` has to call `step.original(...)` once in every pass, even if it
does not use the result. If it never needs the original, use `replace`.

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

**"checkpoint tensor `lm_head.weight` is not equivalent to owner `model.embed_tokens.weight`"**

This is a model of the Llama family. Its `config.json` says that the output matrix is the
embedding, but the files hold a different one, and the library does not guess which is
meant. To use the stored matrix, set `"tie_word_embeddings"` to `false`. To use the
embedding, put `KeyMatcher::exact("lm_head.weight")` into `LoadOptions::allow_unexpected`.

**A T5 model saved by Transformers 5 gives much flatter probabilities than in Python**

`config.json` says `"scale_decoder_outputs": false`, and `model.safetensors` has no
`lm_head.weight`. Version 5 of Transformers writes such files for FLAN-T5 and T5 v1.1
models that it created from a configuration, or that got new tokens with
`resize_token_embeddings`. The library loads them without an error but divides every
logit by the square root of `d_model`. Save a copy of `shared.weight` under the name
`lm_head.weight`, and set `"tie_word_embeddings"` to `false` in `config.json`.

**"backend cannot store checkpoint dtype"**

The checkpoint is stored in BF16, which Burn 0.21 cannot use on Metal. Or it is stored in
[FP8](./checkpoints/index.md#fp8-checkpoints), which becomes BF16 by default. Load it with
`DTypePolicy::Cast(TensorDType::F16)`, or with `F32` for Gemma 3 and where small
differences matter.

**"FP8 tensor `…` cannot be decoded"**

An FP8 matrix is stored as 8-bit codes and, in a second tensor, the scales that turn them
into weights. The rest of the message says what is wrong. If the scales are missing, the
folder is incomplete or the file uses another format than DeepSeek's, the only FP8 format
that the library [reads](./checkpoints/index.md#fp8-checkpoints).

**"weights stored by quant_method `compressed-tensors` are not supported"**

The checkpoint may have FP8 in its name, but these files follow another format. Load the
original checkpoint, or an edition in DeepSeek's format, whose `config.json` has
`"quant_method": "fp8"`. Other methods, such as `gptq`, give the same message with their
own name. This is the wording for the Llama family and Gemma; other families can word it
differently.

**"linear.weight dtype BF16 must match activation dtype F32"**

This happens if you load an FP8 checkpoint with `DTypePolicy::Preserve` and its other
weights are in F32. Use the default, `DTypePolicy::Auto`, or a `Cast`.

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

**"chat template `default` failed"**

A chat template is a small program that comes with the model. The library limits how
deeply it may nest, because a harmful one could otherwise crash your program. It also refuses
a few constructs that its template engine would run wrongly, and those that load other
files. The end of the message gives the reason:

- **"its nesting needs more than 960 KiB of native stack, the limit for one template":**
  an expression or a block is nested too deeply, for example about 40 brackets. Break it
  up with `{% set %}`.
- **"a chat template cannot load other templates":** `include`, `import`, `from`, and
  `extends` do not work. Put everything into one template.
- **"only `if` may stand between `break` or `continue` and its loop"** or **"`loop(...)`
  must stand in the body of a loop":** move the jump or the call directly into the body of
  its loop.
- **Any other sentence** can come from the template itself, which may refuse a conversation.
  The one of Gemma 2 says "Conversation roles must alternate
  user/assistant/user/assistant/..." when two user messages follow each other.

Of 146 published templates that were checked, these limits refuse none. They do not promise
that every template is fast.

**"is not rectangular"** or **"no pad token is declared"**

The prompts in a batch have different lengths. Pad them as in
[Prompts of different lengths](./building-blocks/inputs.md#prompts-of-different-lengths).

## Adapters

These errors come from [LoRA adapters](./fine-tuning.md#lora-adapters), which are
experimental.

**"adapters are not supported, only LORA"** or **"is not supported: …"** after `adapter_config`

The folder holds another kind of adapter, or a LoRA variant that does more than add a
low-rank matrix, such as DoRA. The library refuses it instead of computing something else.
The name after `adapter_config.` is the option that it cannot follow.

**"the model has no such module"** or **"names no module of the model"**

The adapter belongs to another model, or `with_modules` has a name from another family.
The Llama family and Gemma have `q_proj` and `v_proj`, for example, and GPT-2 has
`c_attn`. The first message lists a few names that exist.

**"expected factors [32, r] and [r, 32], found [576, 4] and [4, 576]"**

The adapter was trained on a model of another size. `PeftAdapter::base_model()` returns
the name of that model, if the folder states it. Check it yourself when the sizes agree
too, because the library does not compare the names.

**"cannot carry an adapter"**

Embeddings and norms cannot have one. Neither can an output layer that shares its matrix
with the embedding.

**"no attached adapter was selected for training"**

Call `attach` before `train_only_adapters`, and let the function that you pass accept the
adapter's name.

**"expected scales for the 1 rows of this call, found 2 rows"**

`set_row_scales` stays in force for all later passes, and each needs exactly that many
rows. Set new scales for the next batch, or call `clear_row_scales`.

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

The cause depends on the kind of adapter:

- **LoRA:** do not call `no_grad()` after `attach`, because it freezes the adapter too.
  `train_only_adapters` freezes everything else for you
  ([LoRA adapters](./fine-tuning.md#lora-adapters)).
- **A layer in an `ExtendedModel`:** freeze only the original model, with
  `map_model(|model| model.no_grad())`. A layer that starts as a copy of model weights must
  be copied before you freeze them, or the copy is frozen too. To exchange a layer, call
  `set_layer`. A copy that you assign through `layers_mut()` stays tied to the model, and
  the optimizer then changes the wrong one. `training::validate_trainable_module` reports
  that ([An adapter that stays in the model](./fine-tuning.md#an-adapter-that-stays-in-the-model)).
- **A module that you call in a hook:** make sure that a `#[derive(Module)]` struct owns
  it, and that you froze the backbone with `no_grad()` instead of detaching its output
  ([Fine-tuning](./fine-tuning.md#freeze-the-backbone)).

## Generation

**`temperature` changes nothing**

The default strategy is greedy. Set `strategy: SamplingStrategy::Sample`.

**An error about cache capacity**

`CacheConfig` needs one row per sequence and room for the longest prompt plus the new
tokens. It may not exceed the model's `max_position_embeddings`.

**Text still shows an adapter that you changed or switched off**

In a generation loop of your own, the decode state keeps what the earlier adapters
computed. [Reset it](./building-blocks/generation.md#change-an-adapter-between-texts) and
start with the prompt again.

## Still stuck?

Open an [issue](https://github.com/NoahIsCool/burn-transformers/issues) with the
commit, the backend, the Cargo features, and the complete error.
