# Attention

## Reading scores and patterns

Attention patterns take memory proportional to the square of the sequence length, and
the backends' own kernels do not return them. Most layers therefore give you a pattern
only when you ask for it:

- **Checkpoints of the Llama family and Gemma** need no setting, and neither do the
  [attention parts](./custom-modules.md#ready-made-parts) in blocks of your own. Hook
  `.scores()` or `.pattern()`, and the layers you asked for compute them in that run.
- **Models built from a spec, and most other checkpoints,** need a setting first, the
  *precision mode*:

| Mode | Pattern available to hooks | Speed and memory |
| --- | --- | --- |
| `BackendDefault` | Only where no setting is needed | Whatever the backend does best. On the CPU, a long text without gradients never needs the full tensor. Metal and CUDA compute it in every layer and drop it at once |
| `EagerFp32Softmax` | Yes | Every layer computes its full `[batch, head, query, key]` tensor. Only captures and recorded gradients keep it |

On a model built from a spec, switch it with one call:

```rust
# use burn::tensor::backend::Backend;
# use transformers::models::custom::ModularCausalLm;
use transformers::attention::AttentionPrecisionMode;

# fn eager<B: Backend>(model: ModularCausalLm<B>) -> ModularCausalLm<B> {
let model = model.with_attention_precision(AttentionPrecisionMode::EagerFp32Softmax);
# model
# }
```

Scores and patterns then appear in `Attention`, `SlidingAttention`, and
`AttentionWithOptions` blocks, and in the cross-attention of an encoder-decoder. `Mla`
always provides them. `DifferentialAttention`, `DeltaNet`, and `Mamba2` never do, although
the setting changes the kernel of `DifferentialAttention` too.

> The two modes run different kernels, so results can differ: in the last digits with
> F32 weights, and visibly with 16-bit weights. Compare an edited run with an unedited
> run in the **same** mode. In the Llama family, Gemma, and blocks of your own, a hook on
> the scores or the pattern changes the kernel of its layer as well. With 16-bit weights,
> therefore, capture the pattern of the same layers in the unedited run.

### Patterns of a loaded checkpoint

The table below says which families need the setting. For those, take apart the bundle
of model, tokenizer, and generation defaults that
[`load_local`](../checkpoints/index.md#loading) returns. Then switch the model, an
`AutoCausalLm`, which is an enum over the families:

```rust
# use burn::tensor::backend::Backend;
use transformers::{
    AutoCausalLm, LoadedModel, LoadedModelParts, ModelTokenizer,
    attention::AttentionPrecisionMode,
};

/// Takes a loaded checkpoint apart and makes its attention patterns readable.
fn readable<B: Backend>(
    loaded: LoadedModel<AutoCausalLm<B>>,
) -> (AutoCausalLm<B>, Option<ModelTokenizer>) {
    let LoadedModelParts { model, tokenizer, .. } = loaded.into_named_parts();
    let mode = AttentionPrecisionMode::EagerFp32Softmax;
    let model = match model {
        AutoCausalLm::GptOss(gpt) => AutoCausalLm::GptOss(gpt.with_attention_precision(mode)),
        AutoCausalLm::Qwen3_5(mut qwen) => {
            for layer in &mut qwen.model.layers {
                // DeltaNet blocks have no attention and therefore no pattern.
                if let Some(attention) = &mut layer.self_attn {
                    attention.precision_mode = mode;
                }
            }
            AutoCausalLm::Qwen3_5(qwen)
        }
        other => other, // see the table
    };
    (model, tokenizer)
}
```

| Family | Patterns |
| --- | --- |
| Llama (also Mistral, Qwen2, Qwen3, SmolLM3, OLMo 2), Gemma | Always |
| gpt-oss | After `with_attention_precision` on the model |
| Qwen3.5, Qwen3-MoE, Nemotron-H, T5 | After setting `precision_mode` on each attention layer |
| DeepSeek-V2 and V3 | Always |
| GPT-2, GPT-NeoX | Always, unless you switch them to `BackendDefault` |
| Muse Glimmer | Never |

[`activation_points()`](./points.md#asking-the-model) tells you whether it worked. The
Llama family and Gemma have `with_attention_precision` too. Use it to compare one unedited
run with edits in many layers, so that every run has the same kernel.

In gpt-oss, and in blocks with `attention_sinks`, a head can also attend to a learned
*sink*, which is not one of the keys. The rows of its pattern then sum to less than one.

## Editing a pattern

A pattern is an activation like any other, and so are the scores before the softmax.
Equal scores make head 1 attend evenly to everything it may see, except in T5 and in
blocks with `T5RelativeBias`, which add a position bias afterwards:

```rust
# use burn::tensor::backend::Backend;
# use transformers::intervention::{Hooks, Layer};
# fn uniform<B: Backend>(hooks: &mut Hooks<'_, B>) {
hooks.edit(Layer::decoder(0).self_attention().scores().head(1), |scores| {
    scores.zeros_like() // the mask and the softmax come after this
});
# }
```

You can edit `.pattern()` in the same way. Its rows do not have to sum to one
afterwards. Entries that the block may not read are set back to zero: the future, padding,
and tokens outside its window. To let a head read them,
[change who may attend](#changing-who-may-attend).

## Changing who may attend

An `AttentionPolicy` sets which query may read which key. It belongs to the
context of a [staged run](./stages.md), for the whole model or for one block:

```rust
# use burn::tensor::{Bool, Tensor, backend::Backend};
# use transformers::{CausalLmInput, Result, architecture::StagedModel, experiment::HiddenState};
use transformers::experiment::AttentionPolicy;

# fn policies<B: Backend, M: StagedModel<B>>(
#     model: &M, input: CausalLmInput<B>, allowed: Tensor<B, 4, Bool>,
# ) -> Result<HiddenState<B>> {
let mut state = model.embed(input)?;
state.context = state
    .context
    .with_attention(AttentionPolicy::bidirectional())
    // `allowed` is [batch, head, query, key]; true means "may attend".
    .with_layer_attention(model.layer(1), AttentionPolicy::custom(allowed));
let state = model.run_layers(state, 0..model.num_layers())?;
# Ok(state)
# }
```

- A policy for one block wins over the policy for the whole pass.
- A policy replaces the block's own rule: with `causal()`, a sliding-window block sees
  the whole past. Two kinds of model keep their window under every policy: Qwen3-MoE
  with `use_sliding_window`, and Nemotron-H with `attention_window`.
- Padding stays blocked whatever the policy says.
- `AttentionPolicy::causal().with_bias(bias)` adds a tensor to the scores instead
  of blocking entries. Differential attention, DeltaNet, and Mamba-2 do not accept a
  bias.
- Mixers that process tokens in order, such as DeltaNet and Mamba-2, cannot run
  bidirectionally and return an error.
- GPT-2 and GPT-NeoX accept no policy and return an error.

Two kinds of model need no staged run to let every token see the whole sequence:
causal models built from a spec, and GPT-NeoX. Call
`model.forward_bidirectional(input, &options)`.
