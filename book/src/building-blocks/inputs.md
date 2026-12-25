# Inputs, masks, and outputs

## Axes

| Tensor | Axes |
| --- | --- |
| Token IDs | `[batch, token]` |
| Hidden states | `[batch, token, channel]` |
| Queries, keys, values | `[batch, head, token, channel]`; keys and values can have [fewer heads](./points.md#writing-an-address) |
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
    let mask = TokenMask::new(Tensor::<B, 2, Bool>::from_data(valid, device));
    CausalLmInput::new(Tensor::from_data(ids, device)).with_mask(mask)
}
```

Without padding, `CausalLmInput::new(token_ids)` is enough.

Padding may be on either side. Padded tokens take no part in attention, and
positions count only real tokens unless you pass `position_ids`. GPT-2 and GPT-NeoX
count every column instead, padding included. Left padding therefore changes GPT-2's
result: pad on the right, or pass `position_ids`. A complete T5 model refuses
`position_ids`. Its encoder counts every column too, but that matters only for padding
between real tokens.

> **Masks have different polarities.** In a `TokenMask`, `true` means a *real
> token*. In an [`AttentionPolicy`](./attention.md#changing-who-may-attend), `true`
> means an *allowed* pair. The mask that you pass to an `attend` method, such as that
> of [`MultiLatentAttention`](./custom-modules.md#ready-made-parts), is the other way
> round: there, `true` means *blocked*.

## Prompts of different lengths

The tokenizer of a [loaded checkpoint](../checkpoints/index.md#loading) needs the
[`tokenizers` feature](./backends.md#choosing-features). With it, `encode_batch`
followed by `to_causal_input` builds a batch. All rows must have the same length and
the default options do not pad, so ask for it:

```rust
# use burn::tensor::backend::Backend;
use transformers::{CausalLmInput, EncodeOptions, LocalTokenizer, Padding, PaddingSide, Result};

/// Encodes prompts of any length as one batch, padded on the left.
fn encode<B: Backend>(
    tokenizer: &LocalTokenizer,
    prompts: &[&str],
    device: &B::Device,
) -> Result<CausalLmInput<B>> {
    let options = EncodeOptions {
        padding: Padding::Longest,
        padding_side: Some(PaddingSide::Left),
        ..EncodeOptions::default()
    };
    tokenizer.encode_batch(prompts, &options)?.to_causal_input(device)
}
```

This needs a tokenizer that declares a padding token. Some do not, SmolLM-135M's
among them, and `encode_batch` then reports "padding requested but no pad token is
declared". In that case, encode with the default options and pad the rows of
`token_ids()` yourself. Any valid ID can fill the gap, because the mask marks it as
padding:

```rust
# use burn::tensor::{Bool, Tensor, TensorData, backend::Backend};
# use transformers::{CausalLmInput, TokenMask};
/// Token rows of any length as one batch, padded on the left with token 0.
fn pad_left<B: Backend>(rows: &[Vec<u32>], device: &B::Device) -> CausalLmInput<B> {
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    let (mut ids, mut valid) = (Vec::new(), Vec::new());
    for row in rows {
        let padding = width - row.len();
        ids.extend(std::iter::repeat_n(0, padding));
        ids.extend(row.iter().map(|&id| id as i32));
        valid.extend((0..width).map(|token| token >= padding));
    }
    let shape = [rows.len(), width];
    let valid = Tensor::<B, 2, Bool>::from_data(TensorData::new(valid, shape), device);
    let ids = Tensor::from_data(TensorData::new(ids, shape), device);
    CausalLmInput::new(ids).with_mask(TokenMask::new(valid))
}
```

Hooks count the padded columns too. With left padding, the last token of every
prompt sits in the last column, so one selection reaches them all. Leave padded
columns out when you average. Some families keep values there and others hold zeros,
and both change the average.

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

To read hidden states, prefer a [hook](./hooks.md) to an output option. Hooks reach
every point in the model's [catalog](./points.md#asking-the-model) and store only what
you ask for.
