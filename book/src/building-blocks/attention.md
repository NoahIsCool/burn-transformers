# Attention

## Reading scores and patterns

Attention patterns take memory proportional to the square of the sequence length, and
the backends' own kernels do not return them. A layer therefore gives you a pattern only when
you ask for it. Hook `.scores()` or `.pattern()`, and the layers you asked for compute them in
that run. In most models that is all: in those built from a spec, in the
[attention parts](./custom-modules.md#ready-made-parts) of your own blocks, and in most
[loaded checkpoints](#patterns-of-a-loaded-checkpoint). T5 needs a setting first, the
*precision mode*.

The setting chooses the kernel that computes attention:

| Mode | Pattern available to hooks | Speed and memory |
| --- | --- | --- |
| `BackendDefault` | Yes, except in T5 | Whatever the backend does best. On the CPU, a long text without gradients never needs the full tensor. Metal and CUDA compute it in every layer and drop it at once |
| `EagerFp32Softmax` | Yes | Every layer computes its full `[batch, head, query, key]` tensor. Only captures and recorded gradients keep it |

`EagerFp32Softmax` is also useful where it is not needed for the pattern. Every run then
computes attention in the same way, with and without hooks. On a model built from a spec,
switch it with one call:

```rust
# use burn::tensor::backend::Backend;
# use transformers::models::custom::ModularCausalLm;
use transformers::attention::AttentionPrecisionMode;

# fn eager<B: Backend>(model: ModularCausalLm<B>) -> ModularCausalLm<B> {
let model = model.with_attention_precision(AttentionPrecisionMode::EagerFp32Softmax);
# model
# }
```

In a model built from a spec, `Attention`, `SlidingAttention`, and `AttentionWithOptions` blocks
have scores and patterns in both modes, and so has the cross-attention of an encoder-decoder.
`Mla` has them too and always computes them. In `DifferentialAttention`, two heads form a pair
and subtract their patterns; `.pattern()` holds the pattern of each head before that.
`DeltaNet` and `Mamba2` have none.

> The two modes run different kernels, so results can differ: in the last digits with
> F32 weights, and visibly with 16-bit weights. Compare an edited run with an unedited
> run in the **same** mode. In `BackendDefault`, a hook on the scores or the pattern changes
> the kernel of its layer as well, for that run. Both kernels compute in F32, so the results
> agree up to rounding. To rule out even that, capture the same points in the unedited run.

**Models with 16-bit weights.** In `BackendDefault`, attention is computed in F32, and only its
output is rounded to the type of the model, as in PyTorch. Scores and patterns are then F32
too, and an edit must return F32. `EagerFp32Softmax` follows the eager code of Transformers
instead and rounds scores and patterns to the type of the model. In F16, a score above 65,504
is then infinite. Pythia-160M, for example, returns NaN in that mode.

### Patterns of a loaded checkpoint

| Family | Patterns |
| --- | --- |
| Llama (also Mistral, Qwen2, Qwen3, SmolLM3, OLMo 2), Gemma, gpt-oss, Qwen3-MoE, DeepSeek-V2 and V3, GPT-2, GPT-NeoX | Always |
| Qwen3.5, Nemotron-H | Always, in the blocks that have attention |
| Models built from a spec | Always in the blocks [listed above](#reading-scores-and-patterns) |
| T5 | After setting `precision_mode` on each attention layer, as [this function](../checkpoints/index.md#encoder-decoder-models) does for the cross-attention |
| Muse Glimmer | Never |

[`activation_points()`](./points.md#asking-the-model) tells you which points a model has.

To compare one unedited run with edits in many layers, give every run the same kernel: set the
precision mode once, for the whole model. Take apart the bundle of model, tokenizer, and
generation defaults that [`load_local`](../checkpoints/index.md#loading) returns. Then switch
the model, an `AutoCausalLm`, which is an enum over the families:

```rust
# use burn::tensor::backend::Backend;
use transformers::{
    AutoCausalLm, LoadedModel, LoadedModelParts, ModelTokenizer,
    attention::AttentionPrecisionMode,
};

/// Takes a loaded checkpoint apart and makes every run compute its attention patterns.
fn eager<B: Backend>(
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
        other => other, // see below
    };
    (model, tokenizer)
}
```

The Llama family, Gemma, GPT-2, and GPT-NeoX have `with_attention_precision` too. In Qwen3-MoE and Nemotron-H, set
`precision_mode` on each attention layer, as for Qwen3.5. DeepSeek has no such setting.

In gpt-oss, and in blocks with `attention_sinks`, a head can also attend to a learned
*sink*, which is not one of the keys. The rows of its pattern then sum to less than one. In
both, `.sink_probability()`, `[batch, head, query]`, holds the rest. You can capture it but not
edit it.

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
context of a [staged run](./stages.md), for the whole model, for one block, or for one
[layer that you added](./added-layers.md):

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
- The blocks of GPT-2 and GPT-NeoX accept no policy and return an error. A layer that you added
  to such a model accepts one.

Two kinds of model need no staged run to let every token see the whole sequence:
causal models built from a spec, and GPT-NeoX. Call
`model.forward_bidirectional(input, &options)`.
