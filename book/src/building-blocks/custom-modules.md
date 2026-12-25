# Custom modules

When no `MixerSpec` describes your idea, write it as a Burn module and implement
`HiddenTransform`. Your layer then works with the library's normalization,
residual connections, hooks, and training.

A module of your own cannot go into a `DecoderSpec`, which lists only built-in parts.
You assemble the model around it yourself, and this page ends with a complete one.

## A mixer of your own

This layer has no attention at all. Each token reads the average of all tokens up to
itself:

```rust
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    tensor::{Int, Tensor, backend::Backend},
};
use transformers::{
    Result,
    architecture::{NormPlacement, NormalizationSpec},
    experiment::{ExecutionContext, HiddenTransform, ResidualBlock},
    feed_forward::{DenseFeedForward, DenseFeedForwardConfig},
    intervention::{Hooks, Layer},
};

#[derive(Module, Debug)]
struct RunningMean<B: Backend> {
    projection: Linear<B>,
}

impl<B: Backend> HiddenTransform<B> for RunningMean<B> {
    fn forward(
        &self,
        hidden: Tensor<B, 3>, // [batch, token, channel]
        _context: &ExecutionContext<B>,
        _layer: Layer,
        _hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let tokens = hidden.dims()[1];
        let count = Tensor::<B, 1, Int>::arange(1..tokens as i64 + 1, &hidden.device());
        let count = count.float().cast(hidden.dtype()).reshape([1, tokens, 1]);
        Ok(self.projection.forward(hidden.cumsum(1) / count))
    }
}

/// A pre-norm block: the running mean, then a feed-forward layer.
type Block<B> = ResidualBlock<B, RunningMean<B>, DenseFeedForward<B>>;

fn block<B: Backend>(width: usize, device: &B::Device) -> Result<Block<B>> {
    ResidualBlock::new(
        width,
        RunningMean { projection: LinearConfig::new(width, width).init(device) },
        DenseFeedForwardConfig::new(width, 4 * width).init(device)?,
        NormalizationSpec::Rms { epsilon: 1e-6, zero_centered: false },
        NormPlacement::Pre,
        device,
    )
}
```

> **Keep the future out.** Nothing checks that your mixer is causal. With
> `hidden.mean_dim(1)`, the average of the whole sequence, every token would see what
> comes after it, and next-token prediction would be meaningless.

`ExecutionContext` carries positions, padding, and attention settings. A mixer for
padded batches must read the padding from it; this one ignores it and is only
correct for unpadded input.

`block.run(...)` runs the block alone, and `block.run_with_hooks(...)` with hooks.

On a GPU, take care when your layer adds a dimension to a tensor
([GPU habits](./backends.md#gpu-habits)).

## Ready-made parts

| Part | Use |
| --- | --- |
| `GroupedQueryAttention` | Attention without positions |
| `RotaryAttention` | The same with rotary positions |
| `MultiLatentAttention` | Latent attention, for self- or cross-attention. It is not a `HiddenTransform`; see below |
| `GatedFeedForward`, `DenseFeedForward` | Feed-forward layers with and without a gate. A spec calls them `Dense` and `Ungated` |
| `WidthAdapter` | Projections around a block whose width differs from its neighbors |

Call `MultiLatentAttention` from your own `forward` in three steps. `project` makes the
queries, keys, and values. `with_rotary` on the result gives the tokens their positions;
without it, attention ignores their order. `attend` mixes them. For hooks to see inside,
use `project_with_hooks` and `attend_with_hooks` instead, and list its
`activation_points`. The example
[mla_encoder_decoder](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mla_encoder_decoder.rs)
does this for cross-attention.

## Your own activation points

A custom module can offer points to hooks. Name the point, list it in the scope,
and pass the tensor through `apply`:

```rust
# use burn::{nn::Linear, tensor::{Tensor, backend::Backend}};
# use transformers::{Result, intervention::Hooks};
use transformers::intervention::{Axis, Point};

# fn readout<B: Backend>(
#     hidden: Tensor<B, 2>, head: &Linear<B>, hooks: &mut Hooks<'_, B>,
# ) -> Result<Tensor<B, 2>> {
let point = Point::custom("probe.bottleneck", [Axis::Batch, Axis::Channel]);
let logits = hooks.run(vec![point.info()], |hooks| {
    let hidden = hooks.apply(point, hidden)?; // captures and edits happen here
    Ok(head.forward(hidden))
})?;
# Ok(logits)
# }
```

Open the scope once, in the outermost function. Scopes do not nest.

Inside a `ResidualBlock`, `run_with_hooks` opens the scope for you, and the block asks
your module for its points. List them in `activation_points`, and put the layer number
in the name so that two blocks do not share a point:

```rust
# use burn::{module::Module, nn::Linear, tensor::{Int, Tensor, backend::Backend}};
# use transformers::{Result, experiment::{ExecutionContext, HiddenTransform}};
use transformers::intervention::{Axis, Hooks, Layer, Point, PointInfo};

# #[derive(Module, Debug)]
# struct RunningMean<B: Backend> { projection: Linear<B> }
/// The running mean before its projection, `[batch, token, channel]`.
fn mean_point(layer: Layer) -> Point<3> {
    let name = format!("decoder.layers.{}.mixer.mean", layer.index());
    Point::custom(name, [Axis::Batch, Axis::Token, Axis::Channel])
}

impl<B: Backend> HiddenTransform<B> for RunningMean<B> {
    fn activation_points(&self, layer: Layer) -> Vec<PointInfo> {
        vec![mean_point(layer).info()]
    }

    fn forward(
        &self,
        hidden: Tensor<B, 3>,
        _context: &ExecutionContext<B>,
        layer: Layer,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let tokens = hidden.dims()[1];
        let count = Tensor::<B, 1, Int>::arange(1..tokens as i64 + 1, &hidden.device());
        let count = count.float().cast(hidden.dtype()).reshape([1, tokens, 1]);
        let mean = hooks.apply(mean_point(layer), hidden.cumsum(1) / count)?;
        Ok(self.projection.forward(mean))
    }
}
```

## A complete model

To run the experiments of this book on a model of your own, implement `HookedModel`.
It needs a list of the points and one pass that opens the scope:

```rust
# use burn::{
#     module::Module,
#     nn::{Embedding, Linear},
#     tensor::backend::Backend,
# };
# use transformers::{
#     CausalLmInput, CausalLmOutput, ForwardOptions, LogitsSelection, Result,
#     architecture::HookedModel,
#     experiment::{ExecutionContext, HiddenTransform, ResidualBlock},
#     feed_forward::DenseFeedForward,
#     intervention::{Hooks, Layer, PointInfo, Stack},
# };
# type RunningMean<B> = Linear<B>; // stands in for the mixer above
# type Block<B> = ResidualBlock<B, RunningMean<B>, DenseFeedForward<B>>;
/// Embedding, blocks, and output matrix. For unpadded prompts only.
#[derive(Module, Debug)]
struct RunningMeanLm<B: Backend> {
    embedding: Embedding<B>,
    blocks: Vec<Block<B>>,
    head: Linear<B>,
}

impl<B: Backend> HookedModel<B> for RunningMeanLm<B> {
    type Input = CausalLmInput<B>;
    type Output = CausalLmOutput<B>;

    fn activation_points(&self) -> Result<Vec<PointInfo>> {
        let mut points = vec![Stack::Decoder.embedding().info()];
        for (index, block) in self.blocks.iter().enumerate() {
            points.extend(block.activation_points(Layer::decoder(index)));
        }
        Ok(points)
    }

    /// Returns logits for the last token by default, and otherwise for every token.
    fn forward_with_hooks(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let [batch, tokens] = input.token_ids.dims();
        let context = ExecutionContext::contiguous(batch, tokens, &input.token_ids.device())?;
        hooks.run(self.activation_points()?, |hooks| {
            let embedded = self.embedding.forward(input.token_ids);
            let mut hidden = hooks.apply(Stack::Decoder.embedding(), embedded)?;
            for (index, block) in self.blocks.iter().enumerate() {
                hidden = block.forward(hidden, &context, Layer::decoder(index), hooks)?;
            }
            if options.logits == LogitsSelection::Last {
                hidden = hidden.narrow(1, tokens - 1, 1);
            }
            Ok(CausalLmOutput::from_logits(self.head.forward(hidden)))
        })
    }
}
```

The loop from [Cache everything](./hooks.md#cache-everything) now runs on this model.
So does every other function that asks only for a `HookedModel`, if the model has the
points that it uses; this one has no attention heads.

### Its stages

The [logit lens](../checkpoints/logit-lens.md) and the
[patching sweep](../checkpoints/patching.md) also need `StagedModel`. It cuts the same
pass into [stages](./stages.md), and a `HiddenState` carries the result from one stage
to the next:

```rust
# use std::ops::Range;
# use burn::{
#     module::Module,
#     nn::{Embedding, Linear},
#     tensor::backend::Backend,
# };
# use transformers::{
#     CausalLmInput, Result,
#     architecture::StagedModel,
#     experiment::{ExecutionContext, HiddenState, HiddenTransform, ResidualBlock},
#     feed_forward::DenseFeedForward,
#     intervention::{Hooks, Layer, Stack},
# };
# type RunningMean<B> = Linear<B>; // stands in for the mixer above
# type Block<B> = ResidualBlock<B, RunningMean<B>, DenseFeedForward<B>>;
# #[derive(Module, Debug)]
# struct RunningMeanLm<B: Backend> {
#     embedding: Embedding<B>,
#     blocks: Vec<Block<B>>,
#     head: Linear<B>,
# }
impl<B: Backend> StagedModel<B> for RunningMeanLm<B> {
    fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    fn stack(&self) -> Stack {
        Stack::Decoder
    }

    fn embed_with_hooks(
        &self,
        input: CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        let [batch, tokens] = input.token_ids.dims();
        let context = ExecutionContext::contiguous(batch, tokens, &input.token_ids.device())?;
        let point = Stack::Decoder.embedding();
        let hidden = hooks.run(vec![point.info()], |hooks| {
            hooks.apply(point, self.embedding.forward(input.token_ids))
        })?;
        HiddenState::new(hidden, context)
    }

    fn run_layers_with_hooks(
        &self,
        mut state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        state.validate_range(range.clone(), self.blocks.len())?;
        let points = range
            .clone()
            .flat_map(|index| self.blocks[index].activation_points(Layer::decoder(index)))
            .collect();
        hooks.run(points, |hooks| {
            for index in range {
                let layer = Layer::decoder(index);
                state.hidden =
                    self.blocks[index].forward(state.hidden, &state.context, layer, hooks)?;
                state.next_layer += 1;
            }
            Ok(state)
        })
    }

    /// This model has no final norm, so only the flag changes.
    fn normalize_with_hooks(
        &self,
        mut state: HiddenState<B>,
        _hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>> {
        state.normalized = true;
        Ok(state)
    }
}
```

Every stage opens a scope of its own and lists only the points that it computes.
`validate_range` refuses to skip a block, to run one twice, or to run one after
`normalize`.

[custom_composition](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/custom_composition.rs)
is a runnable program of this kind. It trains a classifier whose blocks have
different widths.
