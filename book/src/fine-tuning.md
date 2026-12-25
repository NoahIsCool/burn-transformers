# Fine-tuning and adapters

You rarely train a large model from scratch. More often you freeze a trained one and
teach a small part something new. With Burn that takes one struct and one method
call.

## One owner for everything

Put the model, your adapter, and your head into one module:

```rust
use burn::{
    module::Module,
    nn::Linear,
    tensor::{Tensor, backend::Backend},
};
use transformers::{
    CausalLmInput, Result,
    architecture::StagedModel,
    intervention::{Hooks, Layer},
    models::custom::ModularCausalLm,
};

#[derive(Module, Debug)]
struct Classifier<B: Backend> {
    backbone: ModularCausalLm<B>,
    adapter: Linear<B>,
    head: Linear<B>,
}

impl<B: Backend> Classifier<B> {
    /// Class logits `[batch, class]` for an unpadded batch.
    fn forward(&self, input: CausalLmInput<B>) -> Result<Tensor<B, 2>> {
        let mut hooks = Hooks::new();
        hooks.edit(Layer::decoder(0).residual_post(), |hidden| {
            hidden.clone() + self.adapter.forward(hidden)
        });
        let model = &self.backbone;
        let state = StagedModel::embed(model, input)?;
        let state =
            StagedModel::run_layers_with_hooks(model, state, 0..model.num_layers(), &mut hooks)?;
        let state = StagedModel::normalize(model, state)?;
        let pooled = state.hidden.mean_dim(1).squeeze_dim::<2>(1);
        Ok(self.head.forward(pooled))
    }
}
```

The hook only *borrows* the adapter. Because the struct owns it, optimizers and
records can find its parameters. An adapter created inside the closure would be new
in every pass and never learn.

To start from a checkpoint instead, make the field `backbone: AutoCausalLm<B>`. Load the
model as in [Loading](./checkpoints/index.md#loading), in F32 but on the training backend
`Autodiff<Flex<f32, i32>>`, and fill the field with `loaded.into_model()`. The rest of the
struct stays the same.

> Name the backend parameter `B`. Burn 0.21's `#[derive(Module)]` does not recognize
> another name.

## Freeze the backbone

```rust
# use burn::{module::Module, tensor::backend::AutodiffBackend};
# use transformers::models::custom::ModularCausalLm;
# fn freeze<B: AutodiffBackend>(backbone: ModularCausalLm<B>) -> ModularCausalLm<B> {
let backbone = backbone.no_grad();
# backbone
# }
```

`no_grad` stops updates to these parameters. Gradients still flow *through* the
frozen blocks, and they must: the adapter sits after block 0, so its gradient passes
through all later ones. Detaching the backbone's output instead would cut it off.

Then train as [before](./basic-workflow/training.md). The optimizer updates the
adapter and head and leaves the backbone alone.

## A loss on an activation

`capture_with_grad` keeps an activation connected, so it can be part of the loss:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::{CausalLmInput, CausalLmOutput, ForwardOptions, Result, architecture::HookedModel};
use transformers::intervention::{Hooks, Layer};

# fn loss<B: Backend, M>(
#     model: &M, input: CausalLmInput<B>, task_loss: impl Fn(Tensor<B, 3>) -> Tensor<B, 1>,
# ) -> Result<Tensor<B, 1>>
# where M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>> {
let mut hooks = Hooks::new();
let neurons = hooks.capture_with_grad(Layer::decoder(1).mlp_activation());
let output = model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
let sparsity = hooks.get(&neurons)?.abs().mean();
let loss = task_loss(output.logits) + sparsity * 0.01;
# Ok(loss)
# }
```

Plain `capture` would give the same numbers but no gradient.

## A complete example

[train_qwen_adapter](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/train_qwen_adapter.rs)
trains an adapter inside a frozen Qwen model, on random weights or a local
checkpoint. It verifies that the backbone did not change and that training resumes
exactly from a saved state:

```sh
cargo run --release --locked --features autodiff --example train_qwen_adapter
```

If you prefer a ready-made training loop with metrics and checkpoints, use Burn's
`Learner`:
[burn_training](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/burn_training.rs).
The [training guide](https://github.com/NoahIsCool/burn-transformers/blob/main/TRAINING.md)
covers records, precision, and limits in detail.

## Limits

- Quantized weights cannot be trained, or trained through.
- Records do not store your data position, learning-rate schedule, or random state.
  Save those yourself if you need to resume.
