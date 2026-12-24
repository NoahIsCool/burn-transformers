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
| `capture_with_grad(point)` | Stores it connected, so a loss can use it |
| `capture_dynamic(info)` | Stores any point from the catalog, whatever its number of axes |
| `observe(point, f)` | Shows it to `f` without storing or changing it |
| `edit(point, f)` | Replaces it with `f(activation)` |
| `try_edit(point, f)` | The same, for an `f` that can fail |
| `replace(point, tensor)` | Replaces it with a tensor you already have |

`f` receives only the selected slice, and the rest of the activation stays as it
was. Its result must have the same shape, dtype, and device.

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

// Replace a head's output with its average over a dataset.
hooks.replace(block.self_attention().head_context().head(1), mean);

// Clamp one neuron at every token.
hooks.edit(block.mlp_activation().channels(17..18), |x| x.clamp_max(1.0));

// Steer: add a direction to the residual stream.
hooks.edit(block.residual_post(), move |x| x + direction.clone());

// Patch in an activation captured from another run.
hooks.replace(block.residual_pre().token(4), clean);

// Run your own module in the middle of the model.
hooks.edit(block.mlp_output(), |x| x.clone() + adapter.forward(x));
# }
```

The last recipe borrows `adapter`. If you want to train it, keep the adapter and
the model together in one Burn module ([Fine-tuning](../fine-tuning.md)).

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

This keeps every activation in memory. For a large model, capture less, or use
`observe` to reduce each activation to a number as it appears.

## Rules to remember

- **One call, one run.** Reusing the same `Hooks` runs its actions again and
  overwrites its captures.
- **Mistakes are errors.** An unknown point fails before the model runs, and a
  selection outside the tensor fails during the run with the point's name.
- **Hooks act on complete forward passes.** They do not act on cached generation.
  To generate with an edit in place, rerun the sequence for every token, as the
  [steering example](../checkpoints/steering.md) does.
- **Causality is preserved.** After you edit a pattern, blocked entries are
  cleared again. To show a token its future, change the
  [attention policy](./attention.md#changing-who-may-attend).
