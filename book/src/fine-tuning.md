# Fine-tuning and adapters

You rarely train a large model from scratch. More often you freeze a trained one and
teach a small part something new. Such a small part is called an *adapter*. There are
three ways to add one:

| You want | Use |
| --- | --- |
| A small change to matrices that the model already has, or to exchange adapters with Python | [A LoRA adapter](#lora-adapters) |
| A computation of your own inside the model | [An adapter that stays in the model](#an-adapter-that-stays-in-the-model) |
| A new output head, such as a classifier, with or without an adapter | [One owner for everything](#one-owner-for-everything) |

## LoRA adapters

LoRA (low-rank adaptation) leaves each matrix `W` of the model alone and adds the product
of two thin ones beside it: `y = x W + s (x D) U`. Only `D` and `U` are trained. Their inner
width, the *rank*, is small, so an adapter has few parameters. The number `s` is its scale.

Every model of the library takes such adapters: loaded checkpoints, GPT-2 and Pythia, and
models you build from a spec. They are
[experimental](https://github.com/NoahIsCool/burn-transformers/blob/main/SUPPORT.md#adapters);
[below](#what-has-been-checked) is what has been checked.

### Train one

[lora_train](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/lora_train.rs)
teaches a frozen model one sentence. This is its training function:

```rust,ignore
{{#include ../../examples/lora_train.rs:train}}
```

- **`LoraConfig::new(4, 8.0)`** sets the rank to 4 and the scale to 8 / 4 = 2.
- **`with_modules`** takes the names that the checkpoint uses. `q_proj` and `v_proj` are the
  query and value matrices of a Llama model. GPT-2 keeps them in one matrix, `c_attn`. A model
  built from a spec has the names of its fields, which end in `q_proj` and `v_proj` too. A
  name that the model does not have is an error. Without this call, *every* matrix that can
  be adapted gets an adapter, including an output layer with a matrix of its own.
- **`init`** draws `D` at random and sets `U` to zero, so the new adapter changes nothing
  until its first update.
- **`train_only_adapters`** freezes the whole model and then makes the adapter trainable
  again. Call it *after* `attach`. Calling `no_grad()` at that point instead would freeze the
  adapter too.

Without arguments, the program trains a tiny random model, which only shows that training
works. Give it a [checkpoint](./checkpoints/index.md) and a folder to get an adapter that
you can use. The blocks of the model need `q_proj` and `v_proj`, as in the Llama family and
Gemma. GPT-2, Pythia, and T5 do not load in this program.

```sh
cargo run --release --locked --features autodiff,tokenizers --example lora_train -- \
  models/smollm-135m target/adapters/bridges
```

```text
230400 parameters in 60 modules; loss 3.8733 -> 0.0013 in 30 steps
Saved target/adapters/bridges
```

The model now knows one sentence by heart: "The capital of France is where the river Seine
meets a great many bridges." To train on another one, add it in quotes as a third argument.
This is a test of the machinery, not a useful adapter: a real one needs many texts and a
check on texts that it has not seen.

### Save and load

The program saves the adapter like this:

```rust,ignore
{{#include ../../examples/lora_train.rs:save}}
```

The folder has the two files of PEFT, Hugging Face's adapter library for Python:
`adapter_config.json` and `adapter_model.safetensors`. They hold the adapter and not the
model. An adapter that PEFT trained loads the same way as your own:

```rust
# use burn::tensor::backend::Backend;
use transformers::{
    Result,
    adapter::{AdapterTargets, PeftAdapter},
};

/// Adds the adapter in `folder` to `model` and prints what was attached.
fn adapt<B: Backend>(
    model: &mut impl AdapterTargets<B>,
    folder: &str,
    device: &B::Device,
) -> Result<()> {
    let adapter = PeftAdapter::load(folder, "bridges", device)?;
    println!("{}", adapter.attach_to(model)?);
    Ok(())
}
```

- **You choose the name**, here `bridges`. The files do not contain one.
- **Read the printed report.** It also says where the two files disagree, for example about a
  module that the configuration selects but that has no weights.
- **Nothing checks that the model is the right one.** `adapter.base_model()` returns what the
  file says about the model it was trained on, if it says anything.
- **Only LoRA files in the format of PEFT 0.18.1 load.** Variants that mean something else are
  refused by name, among them DoRA, trained biases, and `modules_to_save`. So are adapters on
  embeddings, on normalizations, and on an output layer that shares the embedding's matrix.
- **A Burn record of the model** also stores the attached adapters, with their names and
  strengths. Loading it leaves exactly those attached. Save the record from the model that
  trains, not from the result of `valid()`, which `train` above returns: with Burn 0.21, such a
  record loads [wrong weights](./basic-workflow/generate.md#save-the-architecture-with-the-weights).
  `save_peft` works with both.
- **Two kinds of modules have other names in Transformers 5:** the experts of
  mixture-of-experts models, and the modules of Nemotron-H. Adapters with either names load.
  To save an adapter on such modules for use with Transformers 5, see
  [`save_peft`](https://noahiscool.github.io/burn-transformers/api/transformers/adapter/peft/fn.save_peft.html).

### Weaken, swap, or merge it

These methods come from the trait `AdapterTargets`. Several adapters can be attached at once,
under different names, and their effects add up.

| Method | Effect |
| --- | --- |
| `set_scale(name, strength)` | 1 is the adapter as trained, 0.5 half of its effect, and 0 switches it off |
| `swap(old, &set)` | Puts another adapter in its place. With a loaded `PeftAdapter`, pass `adapter.set()` |
| `detach(name)` | Removes it |
| `merge(name, base)` | Adds it to the matrices of the model, which then needs no extra products |
| `unmerge(&merged)` | Takes it out of them again and attaches it |

```rust
# use burn::tensor::backend::Backend;
# use transformers::Result;
use transformers::adapter::{AdapterTargets, BaseWeights};

# fn change<B: Backend>(model: &mut impl AdapterTargets<B>) -> Result<()> {
model.set_scale("bridges", 0.5)?;
// `Keep` stores the old matrices, so that they can be restored exactly.
let merged = model.merge("bridges", BaseWeights::Keep)?; // merges half of the effect
model.unmerge(&merged)?;
# Ok(())
# }
```

`BaseWeights::Discard` saves that memory. `unmerge` then subtracts the adapter, and rounding
leaves small differences. Packed Q4 and Q8 weights cannot take a merge. An attached adapter
runs beside them, so far tested on tiny models only.

[lora](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/lora.rs) compares
these ways of running a model on the sentence's first words, "The capital of France is":

```sh
cargo run --release --locked --features tokenizers --example lora -- \
  models/smollm-135m target/adapters/bridges
```

```text,wrap
adapter demo attached to 60 projections of 60 modules

strength 0: a logit changes by up to 0
  The capital of France is Paris. It is the largest city in France and the second largest in the world

strength 1: a logit changes by up to 21.757011
  The capital of France is where the river Seine meets a great many bridges. It is where there is

merged: a logit changes by up to 21.757038
  The capital of France is where the river Seine meets a great many bridges. It is where there is

one batch, the adapter in the second row only
  The capital of France is Paris. It is the largest city in France and the second largest in the world
  The capital of France is where the river Seine meets a great many bridges. It is where there is
```

All changes are measured from strength 0, so the first one is 0 in any case. At strength 0 the
products of the adapter are not computed at all, so the model is exactly the original. The
merged model computes the same function as the attached adapter but rounds in another order,
hence the last digits. Both examples
load models with `AutoCausalLm`, so they do not run GPT-2 and Pythia.

[Hooks](./building-blocks/hooks.md) see activations that already include the adapter. To find
out what an adapter does inside the model, capture a point at strength 1 and at strength 0
and subtract.

### One adapter per row

The last two lines of the output come from *one* batch. `set_row_scales` gives each row its own
adapter, or none:

```rust,ignore
{{#include ../../examples/lora.rs:rows}}
```

- **The setting stays** until you change or clear it, and every batch must have exactly that
  many rows. Another number is an error.
- **`RowScales::new` and `set`** mix adapters with any weights, such as 0.5 of one in row 2.
- **An adapter that you attach or swap in later is off** in every row until you call
  `set_row_scales` again.
- **Merging** an adapter is an error while rows have scales of their own.

After you give a row another adapter, a decode state still holds results of the earlier one. See
[Change an adapter between texts](./building-blocks/generation.md#change-an-adapter-between-texts).

### What has been checked

- **Tiny models on CPUs.** Thirteen tiny models agree with PEFT 0.18.1 in F32. Eleven of them
  also pass in BF16 and F16 on an Intel CPU. On ARM CPUs such as Apple's, the tests judge BF16
  too, but only print the F16 results.
- **Tiny models on GPUs.** With adapters attached, a tiny model of every family agrees with the
  CPU within the limits of that test, on Metal and on three NVIDIA GPUs: an RTX 3090, an L40S,
  and a V100. This compares the library with itself, not with PEFT.
- **One real checkpoint.** SmolLM-135M with an adapter from PEFT agrees with it on an Intel CPU
  in F32, BF16, and F16, and on Metal in F32 and F16. In the 16-bit types, the limit for a logit
  depends on how far the official model itself moves in that type.
- **An RTX 3090 does not pass** the test of SmolLM-135M. Every greedy token that it compares
  matches, but the logits deviate more than allowed. In BF16 and F16 with the adapter attached,
  the average deviation is too large. In F32 after merging, the largest one is: 0.2011, where
  0.2 is allowed on this GPU. The test stops at the first failure, so the logits of the
  merged model were not judged in BF16 and F16. The cause has not been examined. This was on
  December 25, 2026. Attention in BF16 and F16 has changed since, and the test has not been
  repeated on an NVIDIA GPU.
- **ROCm and the CubeCL CPU backend** have not run models with adapters in these tests.

The
[release gates](https://github.com/NoahIsCool/burn-transformers/blob/main/RELEASE_GATES.md#experimental-real-checkpoint-gates)
have the numbers. An adapter does not make a model
[supported](./supported-models.md) that is not supported without it.

## An adapter that stays in the model

LoRA only changes matrices. For any other computation, write a Burn module and let the model
own it. `ExtendedModel` wraps a model and runs your module at the place you choose:

```rust
use burn::{
    module::Module,
    nn::{Initializer, Linear, LinearConfig},
    tensor::{
        Tensor,
        activation::gelu,
        backend::{AutodiffBackend, Backend},
    },
};
use transformers::{
    AutoCausalLm, Result,
    extension::{ExtendedModel, TokenLayer},
    intervention::{Layer, LayerStep},
};

/// Adds `gelu(h D) U` to every hidden state `h`.
#[derive(Module, Debug)]
struct Bottleneck<B: Backend> {
    down: Linear<B>,
    up: Linear<B>,
}

impl<B: Backend> Bottleneck<B> {
    /// Starts with `U = 0`, so the new layer changes nothing yet.
    fn new(width: usize, inner: usize, device: &B::Device) -> Self {
        let down = LinearConfig::new(width, inner).with_bias(false);
        let up = LinearConfig::new(inner, width).with_bias(false);
        Self {
            down: down.init(device),
            up: up.with_initializer(Initializer::Zeros).init(device),
        }
    }
}

impl<B: Backend> TokenLayer for Bottleneck<B> {
    type Backend = B;

    fn forward(&self, hidden: Tensor<B, 3>, _: &mut LayerStep<'_, '_, B>) -> Result<Tensor<B, 3>> {
        Ok(hidden.clone() + self.up.forward(gelu(self.down.forward(hidden))))
    }
}

/// Freezes `model` and adds a trainable layer after its first block.
fn extend<B: AutodiffBackend>(
    model: AutoCausalLm<B>,
    layer: Bottleneck<B>,
) -> Result<ExtendedModel<B, AutoCausalLm<B>, Bottleneck<B>>> {
    let mut model = ExtendedModel::new(model.no_grad());
    model.insert(Layer::decoder(0).residual_post(), layer)?;
    Ok(model)
}
```

The result is one Burn module. Train it as [before](./basic-workflow/training.md), and the
optimizer updates your layer only. No hook is needed.

- **Generating text** with an added layer works for every checkpoint that `AutoCausalLm` loads
  except Muse Glimmer. Every model takes an inserted layer in complete passes.
- **A record holds parameters, not places.** Before you load one, add the same layers at the
  same places in the same order. Layers of equal shapes in another order load without an error
  and compute something else.
- **LoRA also works here**, but it reaches only the original model. `train_only_adapters`
  freezes your added layers.

[Layers of your own in loaded models](./building-blocks/added-layers.md) explains the places,
layers that replace an attention or an MLP, and layers with hook points of their own.

## One owner for everything

A new output head is not part of the model, so it needs a struct that owns both. Put the
model, your adapter, and your head into one module:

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

To train a [LoRA adapter](#lora-adapters) together with a head, attach it to the backbone and
call `train_only_adapters` on the backbone in place of `no_grad`, before you put it into the
struct.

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
trains an adapter in a hook, and a head, inside a frozen Qwen model, on random weights or
a local checkpoint. It verifies that the backbone did not change and that training resumes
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

- Packed Q4 and Q8 weights cannot be trained, or trained through: Burn 0.21 computes no
  gradients for them.
  [`training::unpack_weights`](https://noahiscool.github.io/burn-transformers/api/transformers/training/fn.unpack_weights.html)
  turns a packed model into an ordinary one that computes what the packed one does and can be
  trained, in several times the memory. Call it on the plain backend, then move the result to
  the training backend with Burn's `from_inner`.
- Records do not store your data position, learning-rate schedule, or random state.
  Save those yourself if you need to resume.
