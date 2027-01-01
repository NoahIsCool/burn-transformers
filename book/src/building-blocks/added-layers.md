# Layers of your own in loaded models

You can put a Burn module of your own into a finished model: after one of its
activations, in the place of an attention or an MLP, or around one. `ExtendedModel` holds
the model and your layers together and runs both.

A [hook](./hooks.md) can also run a module of yours. Which one you want depends on how
long the module should stay:

| | A hook | An added layer |
| --- | --- | --- |
| Lasts | As long as its `Hooks` value | As long as the model |
| Parameters | Yours: keep them in a module of your own, so that an optimizer and a record find them | Part of the model: they train and save with Burn's own tools |
| Activation points of its own | None | As many as you name; other hooks can capture and edit them |

To change matrices that the model already has, a
[LoRA adapter](../fine-tuning.md#lora-adapters) needs less code.

> **Experimental.** What you can do depends on the model family. Most checkpoints generate text
> with the cache while your layer runs; Muse Glimmer, GPT-2, GPT-NeoX, and models built from a
> spec rerun the whole text for each new token. See
> [Which models take layers](#which-models-take-layers). The library's tests run added layers
> in tiny models on the CPU. Its GPU tests cover one case: `AttentionLayer` in the place of
> every attention of two tiny models of the Llama family.

## See one at work

This example needs no download:

```sh
cargo run --release --locked --features autodiff --example added_layers
```

It builds a Llama of two blocks with random weights and captures what the MLP of the second
one reads and writes. Then it trains a *transcoder* on that: a module that predicts the
MLP's output from its input through a layer of *features*, of which only some are active at
a token. The transcoder takes the MLP's place, and the model runs with it:

```text
The transcoder misses 10.1% of the MLP's variance and uses 37% of its features per token.
The logits move by up to 0.079 without the MLP, and by up to 0.037 with the transcoder instead.
Text generated with the transcoder:
  as it is                [21, 4, 16, 45, 2, 50, 37, 35, 41, 30]
  with feature 26 at 40   [49, 24, 49, 49, 49, 49, 49, 49, 49, 49]
With the MLP's error added back, the logits stay within 0.0e0, and ablating feature 26 moves them by up to 0.013.
```

The text is a list of token IDs. A model with random weights has nothing to say, so these
numbers show only that the parts work together. The rest of this page follows the program.
Full file, with imports:
[`added_layers.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/added_layers.rs).

## Write a layer

A layer is a Burn module that implements `TokenLayer`:

```rust,ignore
{{#include ../../../examples/added_layers.rs:layer}}
```

- **`forward`** maps `[batch, token, channel]` to a result of the same shape. The model
  continues with that result.
- **`activation_points`** lists the points that hooks may use. Name them with
  `layer.point(…)`. `layer` is the address that the layer gets in the model, so two layers
  of one type never share a name.
- **`step.apply`** emits such a point. Continue with the tensor that it returns, because it
  carries the edits. For a value that your result does not depend on, call `step.observe`:
  hooks can read it, and an edit, which would change nothing, is an error.
- **`adds_error`** is for a [later section](#keep-the-original-computation).

> **Every token on its own.** Nothing checks that a `TokenLayer` keeps tokens apart. If
> yours combines them, text generated with the cache can differ from a complete pass, because
> a cached pass holds only the new tokens. Write a
> [`SequenceLayer`](#layers-that-look-at-earlier-tokens) instead.

The layer receives its input in the floating-point type of its own first parameter, and the
result is converted back. So a layer in F32 also runs inside a model in F16.

## Put it into a model

`mlp` is `Layer::decoder(1).mlp()`, the MLP of the second block:

```rust,ignore
{{#include ../../../examples/added_layers.rs:replace}}
```

There are three ways to add a layer. Each returns the layer's address:

| Method | The layer runs | Use it for |
| --- | --- | --- |
| `insert(point, layer)` | After an activation. The model reads the layer's result instead | A [sparse autoencoder](../sparse-dictionaries.md), an adapter, a learned steering vector |
| `replace(component, layer)` | Instead of a computation | A transcoder, another attention |
| `wrap(component, layer)` | Around a computation, which the layer starts itself | Comparing with the original, adding an error back, a switch |

`point` is any activation with the axes `[batch, token, channel]` that the model still uses
afterwards. `component` is `Layer::attention()`, `Layer::mlp()`, or `Layer::block()`, and in
the decoder of a `ModularSeq2SeqLm` also `Layer::cross()`, its cross-attention. In blocks
without attention, `attention()` stands for the mixer that they have instead.

Gemma, OLMo 2, and blocks of a spec with `NormPlacement::Sandwich` normalize the output of each
attention and MLP. That norm belongs to the component, so a layer that replaces one has to bring
its own.

Without layers, an `ExtendedModel` computes what the original model does. The weights of a
replaced computation stay in the model, in its memory, and in its record. They only no
longer run.

One `ExtendedModel` takes layers of one type. For several types, wrap the extended model in
another `ExtendedModel`. Or write an enum of them that derives `Module` and implements
`TokenLayer` or [`SequenceLayer`](#layers-that-look-at-earlier-tokens) by calling its variant.
The [API page](https://noahiscool.github.io/burn-transformers/api/transformers/extension/index.html)
has such an enum.

### Which models take layers

| Model | Layers run in | You can |
| --- | --- | --- |
| Llama family, Gemma, gpt-oss, Qwen3-MoE, Qwen3.5, DeepSeek-V2 and V3, Nemotron-H | Complete, [staged](./stages.md), and cached passes | `insert`, `replace`, `wrap` |
| `ModularCausalLm`, built from a [spec](./specs.md) | Complete and staged passes | `insert`, `replace`, `wrap` |
| Muse Glimmer, GPT-2, GPT-NeoX | Complete and staged passes | `insert` |
| `ModularSeq2SeqLm`, built from a spec | Complete passes, in both stacks | `insert`, `replace`, `wrap` |
| T5 | Complete passes, in both stacks | `insert` |
| `T5Encoder`, an encoder alone | Complete and staged passes | `insert` |

`model.components()` lists what you can replace or wrap. Where the list is empty, `replace`
and `wrap` return an error. A recurrent layer, such as Gated DeltaNet, stands in the list as the
attention whose place it takes. A block of Nemotron-H has either an attention or an MLP, and
lists that one.

Text is generated in cached passes. That has three consequences:

- **The families in the first row.** `generate_causal` and `generate_causal_with_hooks` take
  the extended model like the original.
- **Other decoder-only models.** An extended `AutoCausalLm` that holds Muse Glimmer returns an
  error before it reads the prompt. With the other types, such as `ModularCausalLm`, GPT-2,
  or GPT-NeoX, the call does not compile. In both cases you can
  [rerun the whole text](./generation.md#rerun-the-whole-text) for each new token.
- **Encoder-decoder models.** An extended one has neither generation nor beam search.

### Into a checkpoint

`map_model` extends a loaded checkpoint and keeps its tokenizer and its generation defaults:

```rust
# use burn::tensor::backend::Backend;
use transformers::{
    AutoCausalLm, AutoLoadOptions, LoadedModel, Result,
    extension::{ExtendedModel, SequenceLayer},
    intervention::Layer,
};

/// Loads a checkpoint with `layer` after one of its blocks, counted from zero.
fn load_with<B: Backend, L: SequenceLayer<Backend = B>>(
    folder: &str,
    options: &AutoLoadOptions,
    block: usize,
    layer: L,
    device: &B::Device,
) -> Result<LoadedModel<ExtendedModel<B, AutoCausalLm<B>, L>>> {
    let loaded = AutoCausalLm::<B>::load_local(folder, options, device)?;
    let mut loaded = loaded.map_model(ExtendedModel::new);
    loaded.model_mut().insert(Layer::decoder(block).residual_post(), layer)?;
    Ok(loaded)
}
```

The bound `SequenceLayer` admits [layers that look at earlier tokens](#layers-that-look-at-earlier-tokens)
too. Every `TokenLayer` is also a `SequenceLayer`.

## Hooks see the layer

An added layer has points like a built-in one. Those of the transcoder are
`decoder.added.0.features`, which it names itself, and `decoder.added.0.output`, which every
layer gets. The number counts the added layers, over both stacks. This sets one feature to
40 at every token, while the model generates text with its cache:

```rust,ignore
{{#include ../../../examples/added_layers.rs:clamp}}
```

`generate_causal_with_hooks(&replaced, request, &mut clamp)` then wrote the second list of
token IDs above.

- **After an `insert`**, the point that you named still holds the original activation.
  `address.output()` holds what the model reads next.
- **After a `replace`**, the points inside the computation are gone, from
  `activation_points()` too. A hook on one is an error. With `wrap` they stay.

## Keep the original computation

A transcoder is rarely exact. If you ablate a feature of the transcoder above, the change
in the logits mixes two causes: the missing feature, and everything that the transcoder
missed from the start. `wrap` separates them:

```rust,ignore
{{#include ../../../examples/added_layers.rs:wrap}}
```

With `adds_error`, the layer also runs the MLP, with `step.original(hidden)`, and adds the
difference between its output and that of the transcoder. Without an edit, the model
computes what it did before, up to rounding. An edit of a feature now changes only what
this feature contributes to the MLP's output:

```rust,ignore
{{#include ../../../examples/added_layers.rs:ablate}}
```

Call `step.original` exactly once in every pass, also when you do not use the result.
Otherwise the pass fails. This makes a switch possible: give the layer a field
`#[module(skip)] on: bool`, return the original's result while it is off, and set it through
`model.layers_mut()`. While the layer is off, return an empty list from `activation_points` too.
Otherwise a hook on one of its points fails.

## Layers that look at earlier tokens

A layer that reads other tokens implements `SequenceLayer`. During cached generation it
receives only the new tokens, so it also names a *state* that remembers what it needs of the
earlier ones. This is the running mean from [Custom modules](./custom-modules.md), in which
each token reads the average of all tokens up to itself.
`model.replace(Layer::decoder(1).attention(), running_mean)?` puts it in the place of an
attention.

<details>
<summary>The complete layer, with its state</summary>

```rust
use burn::{
    module::Module,
    nn::Linear,
    tensor::{Bool, Int, Tensor, backend::Backend},
};
use transformers::{
    Result,
    cache::CacheConfig,
    extension::{LayerState, LayerStep, SequenceLayer},
    operations::insert_axis,
};

#[derive(Module, Debug)]
struct RunningMean<B: Backend> {
    projection: Linear<B>,
}

/// The sum over all tokens of every row so far, `[batch, 1, channel]`.
#[derive(Clone, Debug)]
struct Sum<B: Backend>(Tensor<B, 3>);

impl<B: Backend> LayerState for Sum<B> {
    fn reset(&mut self) -> Result<()> {
        self.0 = self.0.zeros_like();
        Ok(())
    }

    /// Row `i` continues the text of row `rows[i]`, as beam search needs.
    fn reorder(&mut self, rows: &[usize]) -> Result<()> {
        let rows: Vec<i64> = rows.iter().map(|&row| row as i64).collect();
        let rows = Tensor::<B, 1, Int>::from_data(rows.as_slice(), &self.0.device());
        self.0 = self.0.clone().select(0, rows);
        Ok(())
    }
}

impl<B: Backend> SequenceLayer for RunningMean<B> {
    type Backend = B;
    type State = Sum<B>;

    fn new_state(&self, cache: &CacheConfig, device: &B::Device) -> Result<Sum<B>> {
        let weight = self.projection.weight.val();
        let shape = [cache.sequence_count(), 1, weight.dims()[0]];
        Ok(Sum(Tensor::zeros(shape, (device, weight.dtype()))))
    }

    /// `state` is `None` in a complete pass, where `hidden` holds every token.
    fn forward(
        &self,
        mut hidden: Tensor<B, 3>,
        state: Option<&mut Sum<B>>,
        step: &mut LayerStep<'_, '_, B>,
    ) -> Result<Tensor<B, 3>> {
        let [batch, tokens, width] = hidden.dims();
        if let Some(valid) = step.valid() {
            let padding: Tensor<B, 3, Bool> = insert_axis(valid.clone().bool_not(), 2);
            hidden = hidden.mask_fill(padding.expand([batch, tokens, width]), 0.0);
        }
        let mut sum = hidden.cumsum(1);
        if let Some(state) = state {
            sum = sum + state.0.clone();
            state.0 = sum.clone().narrow(1, tokens - 1, 1);
        }
        // The place of every token in its own row, also after many cached passes.
        let count: Tensor<B, 3, Int> = insert_axis(step.positions() + 1, 2);
        Ok(self.projection.forward(sum.clone() / count.float().cast(sum.dtype())))
    }
}
```

</details>

- **Places of padding may hold anything.** `step.valid()` says which entries are real
  tokens, and `None` means all of them. Set the others to zero before you add tokens up.
- **Keep the future out.** As with every [mixer of your own](./custom-modules.md#a-mixer-of-your-own),
  nothing checks that the layer is causal.
- **Going back.** This state cannot forget its latest tokens, so while the layer is in the
  model, the [decode state](./generation.md#the-decode-state) cannot `truncate` to a shorter
  length, not even to zero. `reset` works. If your state can go back, implement
  `LayerState::truncate`.

For attention you need not write one: `AttentionLayer` has the state, optional rotary
positions, and, for a decoder, a sliding window. It returns only what the attention
computes. If you `insert` it into the residual stream, wrap it in a layer that adds the
input. Its
[API page](https://noahiscool.github.io/burn-transformers/api/transformers/extension/struct.AttentionLayer.html)
shows that layer, and how to copy an attention of a Llama model.

## Train it

An `ExtendedModel` is an ordinary Burn module. Freeze the original model first, then add the
layer:

```rust
# use burn::tensor::backend::AutodiffBackend;
# use transformers::{
#     AutoCausalLm, Result,
#     extension::{ExtendedModel, TokenLayer},
#     intervention::Layer,
# };
# fn extend<B: AutodiffBackend, L: TokenLayer<Backend = B>>(
#     model: AutoCausalLm<B>, adapter: L,
# ) -> Result<ExtendedModel<B, AutoCausalLm<B>, L>> {
# use burn::module::Module;
let mut model = ExtendedModel::new(model.no_grad());
model.insert(Layer::decoder(0).residual_post(), adapter)?;
# Ok(model)
# }
```

Then [train as usual](../basic-workflow/training.md). The optimizer changes the layer alone.
[Fine-tuning](../fine-tuning.md#an-adapter-that-stays-in-the-model) has more on this. You can
also train a layer without the model, as the example does with captured activations.

**A layer may start as a copy** of a part of the model. Make the copy before `no_grad`,
because a copy of a frozen weight is frozen too. When it joins the model, it gets parameters
of its own and trains apart from the original. `model.set_layer(address, layer)`, which
exchanges a layer, does the same. An assignment through `layers_mut()` does not: training
then changes the model instead of the layer.

## Save and load

Save the layers without the model, and load them into a model with the same layers:

```rust
# use std::path::PathBuf;
# use burn::{
#     module::{Module, ModuleDisplay},
#     record::{DefaultRecorder, Recorder},
#     tensor::backend::Backend,
# };
# use transformers::{extension::{ExtendedModel, SequenceLayer}, architecture::HookedModel};
type Done = Result<(), Box<dyn std::error::Error>>;

fn save<B: Backend, M, L>(model: &ExtendedModel<B, M, L>, file: PathBuf) -> Done
where
    M: HookedModel<B> + Module<B> + ModuleDisplay,
    L: SequenceLayer<Backend = B>,
{
    DefaultRecorder::new().record(model.layers().to_vec().into_record(), file)?;
    Ok(())
}

/// `model` has the same layers at the same places, added in the same order.
fn load<B: Backend, M, L>(
    model: &mut ExtendedModel<B, M, L>,
    file: PathBuf,
    device: &B::Device,
) -> Done
where
    M: HookedModel<B> + Module<B> + ModuleDisplay,
    L: SequenceLayer<Backend = B>,
{
    model.load_layers(DefaultRecorder::new().load(file, device)?)?;
    Ok(())
}
```

A record holds parameters and nothing else:

- **No places.** Write the code that adds the layers once and call it in both programs.
  Layers of equal shapes in another order load **without an error**, and the model computes
  something else. `model.added_layers()` lists the places. Save its text beside the record if
  you want to compare them later.
- **No settings.** Fields with `#[module(skip)]`, such as `adds_error` or the window of an
  `AttentionLayer`, keep the values of the model that you load into.
- **Not from `valid()`.** During training, save and load the layers of the model that trains,
  not those of the copy for evaluation. Otherwise, with Burn 0.21, a layer that contains an
  attention or MLP of this library can load wrong weights without an error.

The [experiment guide](https://github.com/NoahIsCool/burn-transformers/blob/main/EXPERIMENTS.md#add-layers-to-a-loaded-model)
has more: two layers that exchange activations, attention policies for an added layer, and
what to do about padding when a layer trains. For layers in a model that you wrote yourself,
see [Custom modules](./custom-modules.md#added-layers).
