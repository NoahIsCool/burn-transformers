# Overview

burn-transformers is a Rust library for transformer experiments, built on the
[Burn](https://burn.dev) deep learning framework. With it you can

- **look inside** a transformer: read any head, neuron, or residual vector, and
  the [weights](./building-blocks/weights.md) that made them;
- **change it**: ablate, patch, or steer activations while the model runs;
- **extend it**: put [layers of your own](./building-blocks/added-layers.md) into a
  finished model, which in the Llama family and Gemma also run while it generates text,
  or train a small [LoRA adapter](./fine-tuning.md#lora-adapters) (experimental);
- **build your own**: describe an architecture as data, choose each block's
  mixer, and train it with Burn's optimizers;
- **use real checkpoints**: load local Hugging Face or GGUF files and generate text, also for
  [many requests at once](./serving.md) (experimental).

*Ablating* an activation switches it off, *patching* copies it from another run, and
*steering* adds a direction to it. A *hook* is a function that the model calls on an
activation. A *circuit* is a group of parts that carry out one behavior together. A
block's *mixer* is the layer that moves information between tokens, usually
attention.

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
/// Logits after silencing one attention head, on any causal model that has it.
fn without_head<B: Backend, M>(
    model: &M,
    input: CausalLmInput<B>,
    block: usize,
    head: usize,
) -> Result<Tensor<B, 3>>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>,
{
    let head = Layer::decoder(block).self_attention().head_context().head(head);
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
  [Basic workflow](./basic-workflow/index.md). In about an hour you will train
  a small transformer, find the circuit it learned, and test whether that circuit
  does the work.
- **Here for one feature?** Every page of [Building blocks](./building-blocks/index.md)
  stands on its own.
- **Have a checkpoint?** Start at [Working with checkpoints](./checkpoints/index.md).
- **Something failed?** [Troubleshooting](./troubleshooting.md) lists the errors
  people meet first.

You should know basic Rust and roughly what a transformer is. Other terms from
interpretability research are explained in the chapter that uses them.

For the ideas behind tensors, modules, and optimizers, read the
[Burn Book](https://burn.dev/books/burn/). It describes Burn 0.22, while this library
uses Burn 0.21, whose types also name a backend. A
[small table](./getting-started.md#what-b-means) translates between the two, and the
[Burn 0.21 reference](https://docs.rs/burn/0.21.0/burn/) has the exact signatures.

Every Rust block in this book is compiled by the project's checks, so the code
matches the library version it was published with. Many blocks hide their `use` lines
and function header. To see and copy the whole block, point at it and first press the
eye button in its corner.

Every type and function is described in the
[API reference](https://noahiscool.github.io/burn-transformers/api/transformers/index.html).
