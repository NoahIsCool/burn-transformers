# Model

An architecture is a value. `DecoderSpec` lists the blocks, and each block names
its mixer, feed-forward layer, normalization, and positions.

Full file, with imports: [`model.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/model.rs).

```rust,ignore
{{#include ../../../examples/guide/model.rs:architecture}}
```

This is a transformer with almost everything removed. Each of its two blocks
computes

\\[ h \leftarrow h + \mathrm{attention}(\mathrm{norm}(h)) \\]

and there is no feed-forward layer, so attention heads do all the work between the
embedding and the output matrix. That is what makes it easy to take apart.

| Choice | Why |
| --- | --- |
| Two blocks | The induction head reads what the previous-token head wrote, so it needs a later block. |
| Two heads per block | Enough for two jobs, few enough to examine one by one. |
| `FeedForwardSpec::None` | Nothing else can hide the mechanism. |
| Rotary positions | "The token before me" is a relative position, which rotary embeddings express well. |
| `tie_word_embeddings: false` | Reading a token and predicting it may use different vectors. |

Because the spec is plain data, a variant is one changed field.
[Comparing architectures](../comparing-architectures.md) swaps the mixer and
keeps the rest, and [Specifications](../building-blocks/specs.md) lists every
option.

## Weights

```rust,ignore
{{#include ../../../examples/guide/model.rs:init}}
```

- **`scaled_init_policy(0.02)`** draws weights from a normal distribution with
  standard deviation 0.02 and makes the layers that write to the residual stream
  smaller in deeper models, as GPT-2 does. The initial predictions are then
  nearly uniform. Burn's defaults suit other networks better
  ([Initialization](../building-blocks/initialization.md)).
- **`EagerFp32Softmax`** makes every run compute its attention patterns as tensors. Hooks can
  read a pattern without this setting, but the block they look at then leaves the backend's
  own attention kernel for that run. On the CPU, this small model gives the same numbers
  either way. On a GPU or with 16-bit weights, rounding can differ. With the setting, all
  runs use one kernel, whether you look or not
  ([Attention](../building-blocks/attention.md#reading-scores-and-patterns)).

Now [train it](./training.md).
