# Weights by role, and logits from any state

[Hooks](./hooks.md) show what a model computes for one prompt. Its weights show what it
does in every prompt: which tokens a neuron promotes, or what a head writes when it reads
a token. `ModelWeights` returns them by what they do, whatever a model family calls them
in its checkpoint. It also gives you the model's last step, the one that turns a hidden
state into *logits*, one score for each token of the vocabulary.

Every causal model and encoder-decoder of the library has this trait: the ones you load,
GPT-2 and Pythia, and the ones you build from a [spec](./specs.md). That says nothing about
how well a family's checkpoints are tested; see [Supported models](../supported-models.md).

## Ask by role

| Call | Returns |
| --- | --- |
| `readout()` | The final norm and the output matrix, [ready to use](#logits-from-any-state) |
| `attention_weights(layer.self_attention())` | `query`, `key`, `value`, and `output` of every head, the biases, and an output gate if there is one |
| `mlp_weights(layer)` | `input` and `output` of every neuron, `gate` if the MLP is gated, and the biases |
| `experts(layer)` | The router's matrix, and the same as above for each expert |
| `norms(layer.mlp())`, `final_norm(stack)` | The norms around one branch, and the one after the last block |
| `embedding_matrix(stack)` | The state that each token enters the first block with, without learned positions |
| `position_matrix(stack)` | Learned position vectors, which the model adds to that state, as in GPT-2, or `None` for a model without them |

A hidden state is a row, so a matrix stands on its right, `y = x W`, and has the shape
`[input, output]`. Burn's `Linear` does the same, PyTorch's the opposite. Heads come first:
`query` is `[head, channel, width]` and `output` is `[head, width, channel]`.

The addresses are those of the [activation points](./points.md), so weights and captures
go together. In most models you can capture a neuron's value at
[`mlp_neurons()`](./points.md#finer-points). Times its row of `output`, it is what that neuron
writes.
Gemma, OLMo 2, and specs with `NormPlacement::Sandwich` normalize the MLP's output once more
before they add it to the residual stream; `norms(layer.mlp())?.output` is that norm.

## Which tokens does a neuron promote?

A neuron adds a multiple of one fixed vector to the residual stream. Send that vector
through the model's last step, and you see which tokens it makes more likely:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::Result;
use transformers::{architecture::ModelWeights, intervention::Layer};

/// The `count` tokens whose logits one neuron raises most while its value is positive.
fn promotes<B: Backend, M: ModelWeights<B>>(
    model: &M,
    layer: Layer,
    neuron: usize,
    count: usize,
) -> Result<Vec<u32>> {
    let writes = model.mlp_weights(layer)?.output.narrow(0, neuron, 1); // [1, channel]
    let one = Tensor::ones([1, 1], &writes.device());
    // Gemma, OLMo 2, and Muse Glimmer normalize what an MLP writes.
    let writes = match model.norms(layer.mlp())?.output {
        Some(norm) => norm.share(writes, one.clone()),
        None => writes,
    };
    let logits = model.readout()?.component_logits(writes, one)?; // [1, vocabulary]
    let (_, ids) = logits.topk_with_indices(count, 1);
    Ok(ids.into_data().iter::<u32>().collect())
}
```

Four neurons of SmolLM-135M, decoded with its tokenizer:

```text
block 25, neuron 35: " May", " March", " July", " June", " April"
block 22, neuron 1288: " before", " formerly", " previously", " previous", " earlier"
block 29, neuron 1521: " religious", "religious", " religion", "Religious", " prayer"
block 29, neuron 668: " metavar", " Regulation", " clarification", " Fluid", " Dresden"
```

The first two were picked because their tokens belong together so clearly. The last one
shows that other neurons have no such list.

- **No prompt is involved.** A norm divides each token's state by a number that depends on
  the prompt. The function puts one in its place. That changes the size of all logits
  alike, and not their order.
- **The sign counts.** In a gated MLP, such as SmolLM's, a neuron's value can also be negative.
  The neuron then does the opposite: it lowers these logits and raises others.
- **It is the direct path only.** Later blocks also read what the neuron wrote.
- **A block with experts has no single MLP.** Use `model.experts(layer)?.expert(i)?`, which
  returns the same matrices for expert `i`.

## What does a head do with a token?

`ov(head)` multiplies a head's value and output matrices. The result maps a state that the
head reads to what it then writes, for an attention of 1. With the attention pattern of a
run, it splits the head's effect by the token that it reads:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::{
#     CausalLmInput, ForwardOptions, Result,
#     architecture::{HookedModel, ModelWeights},
#     intervention::{Hooks, Layer, Stack},
# };
/// What one head adds to the last token's logits of `answers`, for each token that it
/// reads: `[token, answer]`. Takes a single prompt without padding.
fn by_source<B, M>(
    model: &M,
    input: CausalLmInput<B>,
    layer: Layer,
    head: usize,
    answers: &[usize],
) -> Result<Tensor<B, 2>>
where
    B: Backend,
    M: HookedModel<B, Input = CausalLmInput<B>> + ModelWeights<B>,
{
    let tokens = input.token_ids.dims()[1];
    let attention = layer.self_attention();
    let mut hooks = Hooks::new();
    let states = hooks.capture(layer.attention_input());
    let pattern = hooks.capture(attention.pattern().head(head).query_token(tokens - 1));
    let divisor = hooks.capture(Stack::Decoder.final_norm_scale().token(tokens - 1));
    model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;

    let states = hooks.get(&states)?.squeeze_dim::<2>(0); // [token, channel]
    let pattern = hooks.get(&pattern)?.reshape([tokens, 1]);
    let written = states.matmul(model.attention_weights(attention)?.ov(head)?) * pattern;
    let divisor = hooks.get(&divisor)?.reshape([1, 1]);
    model.readout()?.token_logits(written, divisor, answers)
}
```

This is head 2 of block 23 in SmolLM-135M, after "When Mary and John went to the store,
John gave a drink to". The columns are the logits of `" Mary"` and `" John"`:

```text
 0 "When"    +0.003 -0.002
 1 " Mary"   -0.579 -0.025
 2 " and"    +0.000 -0.002
 3 " John"   -0.014 -0.205
 4 " went"   +0.001 -0.001
 5 " to"     -0.000 -0.000
 6 " the"    +0.000 +0.001
 7 " store"  -0.002 +0.002
 8 ","       +0.001 -0.000
 9 " John"   -0.003 -1.991
10 " gave"   +0.006 -0.003
11 " a"      +0.001 +0.000
12 " drink"  -0.006 +0.013
13 " to"     +0.000 +0.001
```

In this prompt the head lowers the name that it reads, and mostly the one that appears
twice. [Direct logit attribution](../checkpoints/logit-attribution.md) finds this head
among all others.

- **Some models lack what the function asks for.** Muse Glimmer, T5, GPT-2, and GPT-NeoX do not
  list the divisor of the last norm, so the call fails before the model runs. Latent attention
  and recurrent layers have [no such matrices](#what-you-cannot-ask-for).
- **Not for models with a norm after the attention**: Gemma, OLMo 2, and specs with
  `NormPlacement::Sandwich` or `Post`. `ov` leaves that norm out, and the numbers are then
  wrong, without an error. In Gemma 3 270M, a head that moves the same prompt by +3.941 toward
  `" Mary"` comes out as +0.042. The example on
  [direct logit attribution](../checkpoints/logit-attribution.md) includes the norms of Gemma
  and OLMo 2.
- **`ov` also leaves out** a value bias (Qwen2) and an output gate. The numbers are then not
  exact, and a gate can even turn their sign around. The same example includes value biases, but
  not a gate.
- **`qk(head)`** is the counterpart for what a head compares, `[query channel, key channel]`.
  It leaves out positions, biases, and norms of queries and keys, so it does not give you a
  run's scores.
- **Heads can share keys and values.** `key` and `value` then hold fewer heads than `query`.
  `ov` and `qk` pick the right one, and `key_value_head(head)` tells you which it is.

## Logits from any state

`readout()` is the model's last step as an object. It works in every family, because it
applies whatever the model does there: the final norm, the output matrix or the transposed
embedding, constant factors, and a *soft cap*, which squeezes large logits (Gemma 2, Muse
Glimmer).

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::{
#     CausalLmInput, Result,
#     architecture::{ModelWeights, StagedModel},
# };
/// Logits `[batch, token, vocabulary]` as if the model stopped after `blocks` blocks.
fn early_logits<B: Backend, M: StagedModel<B> + ModelWeights<B>>(
    model: &M,
    input: CausalLmInput<B>,
    blocks: usize,
) -> Result<Tensor<B, 3>> {
    let state = model.run_layers(model.embed(input)?, 0..blocks)?;
    model.readout()?.logit_lens(state.hidden)
}
```

| You have | Call | You get |
| --- | --- | --- |
| A state between two blocks | `logit_lens(state)` | Logits, as in the [logit lens](../checkpoints/logit-lens.md) |
| A state after the final norm | `unembed(state)` | Logits |
| A part of the last state, such as one head's output | `token_logits(part, divisor, &[a, b])` | What the part adds to the logits of a few tokens |
| The same | `component_logits(part, divisor)` | What it adds to every logit |
| Nothing | `constant_logits()` | What the biases add for every prompt, or `None` |

After all blocks, `logit_lens` gives the model's own logits. On the CPU, with a tiny model of
every causal family, not one logit differed from those of a normal pass.

`divisor` is the number by which the final norm divides the *complete* state. Capture it at
`Stack::Decoder.final_norm_scale()` where the model lists that point, or compute it with
`readout.divisor(last_state)` in any. The parts add up to the logits *before* a soft cap,
which is no sum. `readout.soft_cap()` tells whether there is one.

For an encoder-decoder, the readout belongs to the decoder.

## What you cannot ask for

Weights that do not exist are an error that says why, never a guess:

| You ask for | In | The message says |
| --- | --- | --- |
| Head matrices | DeepSeek, and `Mla` blocks of a spec | `has multi-head latent attention: a norm lies between a hidden state and its keys and values` |
| Head matrices | DeltaNet blocks (Qwen3.5) and Mamba-2 blocks (Nemotron-H) | `has no attention heads; its mixer is Gated DeltaNet` or `Mamba-2` |
| `mlp_weights` | A block with experts | `has experts instead of one MLP; read them with experts` |
| `experts` | A block without them | `has no experts; read its MLP with mlp_weights` |
| `readout()` | A T5 encoder on its own | `an encoder on its own has no vocabulary projection` |
| Weights of a [layer you added](./added-layers.md) | `ExtendedModel` | `is an added layer; read its parameters from ExtendedModel::layer` |

## Before you rely on the numbers

- **Packed weights are unpacked on every call.** In a model with Q4 or Q8 weights, keep the
  result if you need it twice. On an autodiff backend such a call is an error.
- **Adapters are included.** With a [LoRA adapter](../fine-tuning.md#lora-adapters) attached,
  you get the matrix that the model applies. If each row of the batch has its own adapter,
  no single matrix exists, and the call is an error.
- **You read, you do not write.** Computing with a returned tensor changes nothing in the
  model. To change a run, use [hooks](./hooks.md).

The full list of methods is in the
[activation guide](https://github.com/NoahIsCool/burn-transformers/blob/main/EXPERIMENTS.md#read-weights-and-logits).
