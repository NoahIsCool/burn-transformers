# Attention

## Reading scores and patterns

Attention patterns take memory proportional to the square of the sequence length,
and fast kernels never store them. The library therefore gives you a choice, the
*precision mode*:

| Mode | Pattern available to hooks | Speed and memory |
| --- | --- | --- |
| `BackendDefault` | No | Whatever the backend does best |
| `EagerFp32Softmax` | Yes | Stores one `[batch, head, query, key]` tensor per layer |

On a model you built, switch it with one call:

```rust
# use burn::tensor::backend::Backend;
# use transformers::models::custom::ModularCausalLm;
use transformers::attention::AttentionPrecisionMode;

# fn eager<B: Backend>(model: ModularCausalLm<B>) -> ModularCausalLm<B> {
let model = model.with_attention_precision(AttentionPrecisionMode::EagerFp32Softmax);
# model
# }
```

A loaded checkpoint is an `AutoCausalLm`, an enum over the families. Take the
family's model out, switch it, and put it back:

```rust
# use burn::tensor::backend::Backend;
# use transformers::{AutoCausalLm, attention::AttentionPrecisionMode};
# fn eager<B: Backend>(model: AutoCausalLm<B>) -> AutoCausalLm<B> {
let model = match model {
    AutoCausalLm::Llama(llama) => {
        AutoCausalLm::Llama(llama.with_attention_precision(AttentionPrecisionMode::EagerFp32Softmax))
    }
    other => other, // Gemma and GptOss work the same way
};
# model
# }
```

GPT-2, GPT-NeoX, and DeepSeek-V2 always provide patterns. Muse Glimmer never does.

> The two modes run different kernels, so results differ in the last digits.
> Compare an edited run with an unedited run in the **same** mode.

## Editing a pattern

A pattern is an activation like any other. This makes head 1 attend evenly to
everything it may see:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::intervention::{Hooks, Layer};
# fn uniform<B: Backend>(hooks: &mut Hooks<'_, B>) {
hooks.edit(Layer::decoder(0).self_attention().pattern().head(1), |pattern| {
    let allowed = pattern.clone().greater_elem(0.0).float();
    allowed.clone() / allowed.sum_dim(3) // rows of [batch, 1, query, key] sum to one
});
# }
```

Rows do not have to sum to one afterwards. Entries that causality or padding
blocks are set back to zero.

## Changing who may attend

An `AttentionPolicy` sets which query may read which key. It belongs to the
context of a [staged run](./stages.md), for the whole model or for one block:

```rust
# use burn::tensor::{Bool, Tensor, backend::Backend};
# use transformers::{CausalLmInput, Result, architecture::StagedModel, experiment::HiddenState};
use transformers::{experiment::AttentionPolicy, intervention::Layer};

# fn policies<B: Backend, M: StagedModel<B>>(
#     model: &M, input: CausalLmInput<B>, allowed: Tensor<B, 4, Bool>,
# ) -> Result<HiddenState<B>> {
let mut state = model.embed(input)?;
state.context = state
    .context
    .with_attention(AttentionPolicy::bidirectional())
    // `allowed` is [batch, head, query, key]; true means "may attend".
    .with_layer_attention(Layer::decoder(1), AttentionPolicy::custom(allowed));
let state = model.run_layers(state, 0..model.num_layers())?;
# Ok(state)
# }
```

- A block's own policy wins over the policy for the whole pass.
- Padding stays blocked whatever the policy says.
- `AttentionPolicy::causal().with_bias(bias)` adds a tensor to the scores instead
  of blocking entries.
- Mixers that process tokens in order, such as DeltaNet and Mamba-2, cannot run
  bidirectionally and return an error.

For a custom model, `forward_bidirectional` is a shortcut for the first case.
