# Activation points

A *point* is the address of an intermediate tensor. Points have stable names, are
the same for every model family, and carry their number of axes in their type.

![One block with its activation points: the residual stream on the left, attention and feed-forward branches to the right.](../images/block.svg)

## Writing an address

Start from a layer or a stack, then name the tensor:

```rust
use transformers::intervention::{Axis, Layer, Stack};

let block = Layer::decoder(3);

let residual = block.residual_post();                // [batch, token, channel]
let pattern = block.self_attention().pattern();      // [batch, head, query, key]
let neurons = block.mlp_activation();                // [batch, token, neuron]
let embedding = Stack::Decoder.embedding();          // [batch, token, channel]
let final_state = Stack::Decoder.final_norm();       // [batch, token, channel]

// Narrow any of them to the part you need.
let one_vector = residual.token(4);                  // [batch, 1, channel]
let one_head = pattern.head(2);                      // [batch, 1, query, key]
let one_row = block.self_attention().pattern().query_token(9);
let some_neurons = neurons.token(4).channels(10..20);
let a_range = embedding.slice(Axis::Token, 2..6);
```

Indices start at zero. Encoder blocks use `Layer::encoder(i)`, and decoder blocks
of an encoder-decoder also have `.cross_attention()`.

| Point | What it holds |
| --- | --- |
| `residual_pre()`, `residual_post()` | The residual stream before and after the whole block |
| `attention_input()`, `attention_output()` | What attention receives, and what it adds |
| `mixer_input()`, `mixer_output()` | The same two points, named for blocks without attention |
| `.query()`, `.key()`, `.value()` | Per-head projections, after rotary positions and Q/K norms |
| `.scores()`, `.pattern()` | Before and after the softmax |
| `.head_context()` | Each head's result, before the heads are mixed |
| `mlp_input()`, `mlp_output()` | What the feed-forward layer receives, and what it adds |
| `mlp_pre_activation()`, `mlp_activation()` | Neurons before and after the nonlinearity |

Mixture-of-experts blocks add `router_logits()` and `router_weights()`, and latent
attention adds `kv_latent()` and `query_latent()`.

## Asking the model

Not every model has every point. A block without a feed-forward layer has no
neurons, and a fused attention kernel never stores its pattern. Ask for the
catalog instead of guessing:

```rust
# use burn::tensor::backend::Backend;
use transformers::{Result, architecture::HookedModel};

fn list_points<B: Backend, M: HookedModel<B>>(model: &M) -> Result<()> {
    for point in model.activation_points()? {
        println!("{} {:?}", point.name, point.axes);
    }
    Ok(())
}
```

A hook on a point that is not in the catalog fails before the model runs. You
never get an empty result by mistake.

> **`.pattern()` missing?** The model is using a fused attention kernel. See
> [Attention](./attention.md#reading-scores-and-patterns).

The [activation guide](https://github.com/NoahIsCool/burn-transformers/blob/main/EXPERIMENTS.md#find-the-right-point)
lists the differences between model families.
