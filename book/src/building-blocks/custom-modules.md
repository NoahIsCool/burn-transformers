# Custom modules

When no `MixerSpec` describes your idea, write it as a Burn module and implement
`HiddenTransform`. Your layer then works with the library's normalization,
residual connections, hooks, and training.

## A mixer of your own

This layer replaces every token by a projection of the sequence's mean. It has no
attention at all.

```rust
use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    tensor::{Tensor, backend::Backend},
};
use transformers::{
    Result,
    architecture::{NormPlacement, NormalizationSpec},
    experiment::{ExecutionContext, HiddenTransform, ResidualBlock},
    feed_forward::{DenseFeedForward, DenseFeedForwardConfig},
    intervention::{Hooks, Layer},
};

#[derive(Module, Debug)]
struct MeanMixer<B: Backend> {
    projection: Linear<B>,
}

impl<B: Backend> HiddenTransform<B> for MeanMixer<B> {
    fn forward(
        &self,
        hidden: Tensor<B, 3>, // [batch, token, channel]
        _context: &ExecutionContext<B>,
        _layer: Layer,
        _hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let shape = hidden.dims();
        Ok(self.projection.forward(hidden.mean_dim(1)).expand(shape))
    }
}

/// A pre-norm block: the mean mixer, then a feed-forward layer.
type Block<B> = ResidualBlock<B, MeanMixer<B>, DenseFeedForward<B>>;

fn block<B: Backend>(width: usize, device: &B::Device) -> Result<Block<B>> {
    ResidualBlock::new(
        width,
        MeanMixer { projection: LinearConfig::new(width, width).init(device) },
        DenseFeedForwardConfig::new(width, 4 * width).init(device)?,
        NormalizationSpec::Rms { epsilon: 1e-6, zero_centered: false },
        NormPlacement::Pre,
        device,
    )
}
```

`ExecutionContext` carries positions, padding, and attention settings. A mixer for
padded batches must read the padding from it; this one ignores it and is only
correct for unpadded input.

`block.run(...)` runs the block alone, and `block.run_with_hooks(...)` with hooks.
In a larger model, call `block.forward(...)` for each block inside one hook scope,
as
[custom_composition](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/custom_composition.rs)
does for a complete classifier.

## Ready-made parts

| Part | Use |
| --- | --- |
| `GroupedQueryAttention` | Attention without positions |
| `RotaryAttention` | The same with rotary positions |
| `MultiLatentAttention` | Latent attention, for self- or cross-attention |
| `GatedFeedForward`, `DenseFeedForward` | Feed-forward layers with and without a gate |
| `WidthAdapter` | Projections around a block whose width differs from its neighbors |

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
