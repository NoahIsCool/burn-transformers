# Inputs, masks, and outputs

## Axes

| Tensor | Axes |
| --- | --- |
| Token IDs | `[batch, token]` |
| Hidden states | `[batch, token, channel]` |
| Queries, keys, values | `[batch, head, token, channel]` |
| Attention scores and patterns | `[batch, head, query, key]` |
| Logits | `[batch, selected position, vocabulary]` |

Selecting one entry of an axis keeps the axis with length one, so token 1 of a
`[batch, token, channel]` activation is `[batch, 1, channel]`.

## Building an input

```rust
# use burn::tensor::{Bool, Tensor, TensorData, backend::Backend};
use transformers::{CausalLmInput, TokenMask};

/// Two prompts of different lengths, padded on the left with token 0.
fn padded_batch<B: Backend>(device: &B::Device) -> CausalLmInput<B> {
    let ids = TensorData::from([[5_i32, 6, 7, 8], [0, 0, 5, 6]]);
    let valid = TensorData::from([[true, true, true, true], [false, false, true, true]]);
    CausalLmInput {
        token_ids: Tensor::from_data(ids, device),
        token_mask: Some(TokenMask::new(Tensor::<B, 2, Bool>::from_data(valid, device))),
        position_ids: None,
    }
}
```

With a tokenizer, `encode_batch(...)` followed by `to_causal_input(&device)` builds
the same thing ([Working with checkpoints](../checkpoints/README.md)).

Padding may be on either side. Padded tokens take no part in attention, and
positions count only real tokens unless you pass `position_ids`.

> **Masks have different polarities.** In a `TokenMask`, `true` means a *real
> token*. In an `AttentionPolicy`, `true` means an *allowed* pair. In low-level
> exclusion masks, `true` means *blocked*. Check which one you have before you
> invert anything.

## Choosing the output

`ForwardOptions` decides what comes back. By default you get the logits of each
row's last real token and nothing more:

```rust
use transformers::{ForwardOptions, LogitsSelection};

// Generation: [batch, 1, vocabulary].
let last = ForwardOptions::default();

// Training or scoring: [batch, token, vocabulary].
let all = ForwardOptions {
    logits: LogitsSelection::All,
    ..ForwardOptions::default()
};
```

`LogitsSelection::Positions` picks specific positions. For a large vocabulary the
difference matters: all logits of a 1,000-token prompt with 150,000 vocabulary
entries take 600 MB in F32.

To read hidden states, prefer a [hook](./hooks.md) to an output option. Hooks
reach every activation and store only what you ask for.
