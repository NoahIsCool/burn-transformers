# Hooks

A `Hooks` value is a list of things to do at chosen
[activation points](./points.md). Register them first, run the model, and collect
the results.

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::{
#     CausalLmInput, CausalLmOutput, ForwardOptions, Result, architecture::HookedModel,
#     intervention::{Hooks, Layer},
# };
# fn run<B: Backend, M>(model: &M, input: CausalLmInput<B>) -> Result<()>
# where M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>> {
let point = Layer::decoder(0).residual_post().token(1);

let mut hooks = Hooks::new();
let before = hooks.capture(&point);          // 1. store the original
hooks.edit(&point, |x| x * 0.5);             // 2. change it
let after = hooks.capture(&point);           // 3. store the changed value

let output = model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
let (before, after) = (hooks.get(&before)?, hooks.get(&after)?);
# Ok(())
# }
```

Actions at one point run in the order you registered them. That is why the first
capture sees the original and the second sees the edit.

## What a hook can do

| Method | Effect |
| --- | --- |
| `capture(point)` | Stores the activation, detached from gradients |
| `capture_with_grad(point)` | Stores it connected, so a loss can use it and you can read [its gradient](#gradients-at-an-activation) |
| `capture_dynamic(info)` | Stores any point from the catalog, whatever its number of axes |
| `observe(point, f)` | Shows it to `f` without storing or changing it |
| `edit(point, f)` | Replaces it with `f(activation)` |
| `try_edit(point, f)` | The same, for an `f` that can fail |
| `replace(point, tensor)` | Replaces it with a tensor of the same shape that you already have |

`f` receives only the selected slice, and the rest of the activation stays as it
was. Its result must have the same shape, dtype, and device.

A few points take captures and `observe`, but no edits, because the model derives them from
something else. `expert_ids()` is one: the router's scores decide it. An edit there is an
error, and the catalog [marks such points](./points.md#asking-the-model).

Many checkpoints run in 16 bits, while your own tensors and modules usually use 32.
Convert inside `f`:

```rust
# use burn::{nn::Linear, tensor::{Tensor, backend::Backend}};
# use transformers::intervention::{Hooks, Layer};
use burn::tensor::DType;

# fn convert<'a, B: Backend>(
#     hooks: &mut Hooks<'a, B>, direction: Tensor<B, 3>, adapter: &'a Linear<B>,
# ) {
# let block = Layer::decoder(2);
hooks.edit(block.residual_post(), move |x| direction.clone().cast(x.dtype()) + x);
hooks.edit(block.mlp_output(), |x| {
    let change = adapter.forward(x.clone().cast(DType::F32));
    change.cast(x.dtype()) + x
});
# }
```

## Recipes

Each of these is one line between creating the hooks and running the model.

```rust
# use burn::{nn::Linear, tensor::{Tensor, backend::Backend}};
# use transformers::intervention::{Hooks, Layer};
# fn recipes<'a, B: Backend>(
#     hooks: &mut Hooks<'a, B>, direction: Tensor<B, 3>, clean: Tensor<B, 3>, mean: Tensor<B, 4>,
#     adapter: &'a Linear<B>,
# ) {
let block = Layer::decoder(2);

// Silence a head.
hooks.edit(block.self_attention().head_context().head(0), |x| x.zeros_like());

// Replace a head's output with its average over a dataset, [1, 1, 1, channel].
hooks.edit(block.self_attention().head_context().head(1), move |x| {
    mean.clone().expand(x.dims())
});

// Clamp one neuron at every token.
hooks.edit(block.mlp_neurons().channels(17..18), |x| x.clamp_max(1.0));

// Steer: add a direction, [1, 1, channel], to the residual stream.
hooks.edit(block.residual_post(), move |x| x + direction.clone());

// Patch in an activation captured from another run.
hooks.replace(block.residual_pre().token(4), clean);

// Run your own module in the middle of the model.
hooks.edit(block.mlp_output(), |x| x.clone() + adapter.forward(x));
# }
```

`mlp_neurons()` exists in the Llama family, Gemma, and models built from a spec
([Finer points](./points.md#finer-points)). Elsewhere, `mlp_activation()` is the neuron if the
feed-forward layer has no gate, as in GPT-2. In a gated layer it is only the gate.

The last recipe borrows `adapter`. If you want to train it, keep the adapter and
the model together in one Burn module ([Fine-tuning](../fine-tuning.md)). There are two ways
to do without the hook: put your module into the model as
[a layer of its own](./added-layers.md), or train a low-rank change of the model's own matrices
([LoRA](../fine-tuning.md#lora-adapters)). Hooks see activations with a LoRA change included.
A layer that you `insert` changes everything after it, but the point where you insert it still
shows the activation from before the layer. Read its result at the layer's own
[output](./added-layers.md#hooks-see-the-layer).

<details>
<summary>Borrowing in a hook</summary>

A hook may borrow your data for as long as the `Hooks` value lives. A function that
adds such a hook has to say so with a lifetime:

```rust
# use burn::{nn::Linear, tensor::backend::Backend};
# use transformers::intervention::{Hooks, Layer};
fn add_adapter<'a, B: Backend>(hooks: &mut Hooks<'a, B>, adapter: &'a Linear<B>) {
    hooks.edit(Layer::decoder(2).mlp_output(), |x| x.clone() + adapter.forward(x));
}
```

A closure that owns what it uses needs no lifetime. Write `move` in front of it.

</details>

## Change one path at a time

An edit of the residual stream reaches everything that comes later. To find out which part
responds to it, change what a single head reads, and keep everything else as it was. This is
the basic step of *path patching*. It works in the Llama family, Gemma, and models built from a
spec, but not in blocks with latent or differential attention or a recurrent layer:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::intervention::{Hooks, Layer};
# fn one_path<B: Backend>(
#     hooks: &mut Hooks<'_, B>, other: Tensor<B, 4>, divisor: Tensor<B, 3>, direction: Tensor<B, 3>,
# ) {
let block = Layer::decoder(2);

// Head 3 alone chooses where to look as if it had read the other prompt.
// `other` comes from a capture of the same selection in that run.
hooks.replace(block.self_attention().query_input().head(3), other);

// Add a direction, but divide by the same number as in the unedited run.
hooks.edit(block.residual_pre(), move |x| x + direction.clone());
hooks.replace(block.attention_norm_scale(), divisor);
# }
```

The second pair of lines removes a side effect. A normalization divides every token by a number
that depends on the whole token, so adding one direction also shrinks or stretches all others.
With the number held fixed, what attention reads changes by the same amount for the same
direction, and the effects of two directions on it add up. Capture the number in the unedited
run, at the same point. This pair needs a normalization before attention, which OLMo 2 and
blocks with `NormPlacement::Post` do not have. OLMo 2 has no such point, so the run fails. With
`NormPlacement::Post` the run works, but the number divides the sum *after* attention.

What a head reads for its keys and values is at `.key_input()` and `.value_input()`. With
grouped-query attention, an edit there reaches all query heads that share the key head.

## Averages over many runs

`observe` shows an activation to your code without storing it. That is how you
collect a statistic over more data than fits in memory. This computes the average
output of one head, the `mean` in the recipe above:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::{
#     CausalLmInput, CausalLmOutput, ForwardOptions, Result, architecture::HookedModel,
#     intervention::{Hooks, Layer},
# };
/// Average output of head 1 in block 2, `[1, 1, 1, channel]`; `None` without batches.
fn mean_output<B: Backend, M>(
    model: &M,
    batches: Vec<CausalLmInput<B>>,
) -> Result<Option<Tensor<B, 4>>>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    let head = Layer::decoder(2).self_attention().head_context().head(1);
    let count = batches.len() as f64;
    let mut sum: Option<Tensor<B, 4>> = None;
    for batch in batches {
        let mut hooks = Hooks::new();
        hooks.observe(&head, |x| {
            let mean = x.mean_dim(0).mean_dim(2);
            sum = Some(match sum.take() {
                Some(total) => total + mean,
                None => mean,
            });
        });
        model.forward_with_hooks(batch, &ForwardOptions::default(), &mut hooks)?;
    }
    Ok(sum.map(|total| total / count))
}
```

Every batch counts the same here, and padded tokens are included. Use batches of one
size without padding, or weight them yourself.

## Gradients at an activation

On an `Autodiff` backend, `gradient` returns the gradient of a loss at an activation
that you captured with `capture_with_grad`. This is what *attribution patching* needs:
one backward pass estimates the effect of patching every token.

```rust
# use burn::tensor::{Tensor, backend::AutodiffBackend};
# use transformers::{
#     CausalLmInput, CausalLmOutput, ForwardOptions, Result, architecture::HookedModel,
#     intervention::{Hooks, Layer},
# };
/// Estimated change of one logit if each token's state moved by `change`, `[batch, token, 1]`.
fn attribute<B: AutodiffBackend, M>(
    model: &M,
    input: CausalLmInput<B>,
    change: Tensor<B::InnerBackend, 3>, // [batch, token, channel]
    answer: usize,
) -> Result<Tensor<B::InnerBackend, 3>>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    let mut hooks = Hooks::new();
    let state = hooks.capture_with_grad(Layer::decoder(0).residual_post());
    let output = model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
    let gradients = output.logits.narrow(2, answer, 1).sum().backward();
    let gradient = hooks.gradient(&state, &gradients)?;
    Ok((gradient * change).sum_dim(2))
}
```

The model's own weights do not have to track gradients. If an edit is registered at
the same point, the capture's place in the order decides whether you get the gradient
before or after the edit.

## Cache everything

To explore a model, capture its whole catalog in one run:

```rust
# use burn::tensor::backend::Backend;
# use transformers::{CausalLmInput, CausalLmOutput, ForwardOptions, Result, architecture::HookedModel};
use transformers::intervention::Hooks;

# fn cache<B: Backend, M>(model: &M, input: CausalLmInput<B>) -> Result<()>
# where M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>> {
let mut cache = Hooks::new();
let captures = model
    .activation_points()?
    .into_iter()
    .map(|point| cache.capture_dynamic(point))
    .collect::<Vec<_>>();
model.forward_with_hooks(input, &ForwardOptions::default(), &mut cache)?;
for capture in &captures {
    println!("{}: {:?}", capture.point().name, cache.get_dynamic(capture)?.shape);
}
# Ok(())
# }
```

This keeps every activation in memory. Two kinds of points need most of it:

- Attention scores and patterns grow with the square of the text.
- `.query_input()`, `.key_input()`, `.value_input()`, and `.head_output()` hold up to one copy of
  the hidden state for every head. `expert_neurons()` and `expert_outputs()` hold one vector for
  every expert that a token uses.

To leave out the first kind or both, add a filter after `.into_iter()`. These are the sizes for SmolLM-135M
in F32 and one text of 512 tokens:

| Filter | Keeps | Size |
| --- | --- | --- |
| none | everything | 1.99 GiB |
| `.filter(\|point\| !point.axes.contains(&Axis::Key))` | all but scores and patterns | 1.46 GiB |
| `.filter(\|point\| point.rank() < 4)` | the residual stream, inputs and outputs of layers, neurons, and norms | 0.58 GiB |

`Axis` is in `transformers::intervention`. The last filter also drops queries, keys, values, and
head results; capture those you need one by one. For a large model, capture less, or use
`observe` to reduce each activation to a number as it appears.

## Rules to remember

- **One call, one run.** Reusing the same `Hooks` runs its actions again and
  overwrites its captures.
- **Mistakes are errors.** An unknown point fails before the model runs, and a
  selection outside the tensor fails during the run with the point's name.
- **Hooks work while text is generated, too.** Checkpoints of the Llama family and Gemma
  take them in [`generate_causal_with_hooks`](./generation.md#generate-with-hooks). For
  other models, [rerun the whole text](./generation.md#rerun-the-whole-text) for each new
  token. That includes every model with expert or recurrent layers.
- **Causality is preserved.** After you edit a pattern, blocked entries are
  cleared again. To show a token its future, change the
  [attention policy](./attention.md#changing-who-may-attend).
