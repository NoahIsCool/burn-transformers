# Overview

burn-transformers is a Rust library for transformer experiments, built on the
[Burn](https://burn.dev) deep learning framework. With it you can

- **look inside** a transformer: read any head, neuron, or residual vector;
- **change it**: ablate, patch, or steer activations while the model runs;
- **build your own**: describe an architecture as data, choose each block's
  mixer, and train it with Burn's optimizers;
- **use real checkpoints**: load local Hugging Face files and generate text.

One experiment, written once, runs on a two-block model you trained this morning
and on a downloaded checkpoint. This is the whole of a head ablation:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::{
#     CausalLmInput, CausalLmOutput, ForwardOptions, Result,
#     architecture::HookedModel,
#     intervention::{Hooks, Layer},
# };
#
/// Logits after silencing head 3 of block 5, on any causal model.
fn without_head<B: Backend, M>(model: &M, input: CausalLmInput<B>) -> Result<Tensor<B, 3>>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    let head = Layer::decoder(5).self_attention().head_context().head(3);
    let mut hooks = Hooks::new();
    hooks.edit(head, |context| context.zeros_like());
    let output = model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
    Ok(output.logits)
}
```

> The Cargo package is named `burn-transformers`, and the library is imported as
> `transformers`. It has no connection to Hugging Face's Python library, whose
> checkpoint format it reads.

## How to read this book

- **New here?** Go through [Getting started](./getting-started.md), then the
  [Basic workflow](./basic-workflow/README.md). In about an hour you will train
  a small transformer, find the circuit it learned, and prove that the circuit
  does the work.
- **Here for one feature?** Every page of [Building blocks](./building-blocks/README.md)
  stands on its own.
- **Have a checkpoint?** Start at [Working with checkpoints](./checkpoints/README.md).
- **Something failed?** [Troubleshooting](./troubleshooting.md) lists the errors
  people meet first.

You should know basic Rust and roughly what a transformer is. Terms from
interpretability research are explained where they first appear. For tensors,
modules, and optimizers, the [Burn Book](https://burn.dev/books/burn/) is the
reference.

Every Rust block in this book is compiled by the project's checks, so the code
matches the library version it was published with. Every type and function is
described in the [API reference](https://noahiscool.github.io/burn-transformers/api/transformers/index.html).
