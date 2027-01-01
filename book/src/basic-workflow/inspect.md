# Looking inside

An *activation* is any intermediate tensor of the forward pass. The library gives
the important ones an address, called a *point*, and the model can list the points
it has:

```rust,ignore
{{#include ../../../examples/guide/inspect.rs:catalog}}
```

```text
  decoder.embedding                             [Batch, Token, Channel]
  decoder.layers.0.residual.pre                 [Batch, Token, Channel]
  decoder.layers.0.attention_norm.scale         [Batch, Token, Channel]
  decoder.layers.0.attention.input              [Batch, Token, Channel]
  decoder.layers.0.attention.query_input        [Batch, Head, Token, Channel]
  decoder.layers.0.attention.key_input          [Batch, Head, Token, Channel]
  decoder.layers.0.attention.value_input        [Batch, Head, Token, Channel]
  decoder.layers.0.attention.query              [Batch, Head, Token, Channel]
  decoder.layers.0.attention.key                [Batch, Head, Token, Channel]
  decoder.layers.0.attention.value              [Batch, Head, Token, Channel]
  decoder.layers.0.attention.scores             [Batch, Head, Query, Key]
  decoder.layers.0.attention.pattern            [Batch, Head, Query, Key]
  decoder.layers.0.attention.head_context       [Batch, Head, Token, Channel]
  decoder.layers.0.attention.head_output        [Batch, Head, Token, Channel]
  decoder.layers.0.attention.output             [Batch, Token, Channel]
  decoder.layers.0.residual.post                [Batch, Token, Channel]
  …
```

The list goes on with the same points of block 1 and ends with two of the last normalization.
Every address says where a tensor arises:
`attention.query_input` is what each head reads for its queries, `attention.pattern` is where it
looks, and `attention.head_output` is what it adds. [Activation points](../building-blocks/points.md)
explains them all.

Full file, with imports: [`inspect.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/inspect.rs).

## Capturing the patterns

The attention pattern says how much each token (the *query*) reads from itself and
from each earlier token (the *key*). Each row sums to one. To read it, register a
capture before the run and fetch the tensor afterwards:

```rust,ignore
{{#include ../../../examples/guide/inspect.rs:capture}}
```

Here is one sequence with a period of 13. Gray lines mark where each copy starts.

<img src="../images/attention_patterns.svg" alt="Four attention heatmaps. Both block-0 heads show a line on the token just before the current one, with the rest of their attention spread over other tokens. Both block-1 heads show a line on the token after the current token's previous occurrence, 12 positions back.">

The two blocks look different at a glance:

- **Block 0** has a dark line just below the diagonal. Many tokens read the token
  immediately before them.
- **Block 1** has a dark line almost a full copy back. From the second copy on,
  each token reads the position *after* its own previous occurrence, which holds
  exactly the token to predict.

That is the induction circuit from [the introduction](./index.md#what-it-will-learn).

## Scoring instead of squinting

One picture shows one sequence. To check all 64 held-out sequences, mark the key
that each hypothesis predicts for every query after the first copy, and average
the attention that lands there:

```rust,ignore
{{#include ../../../examples/guide/inspect.rs:scores}}
```

```text
head     previous token  induction
L0H0               0.38       0.01
L0H1               0.31       0.02
L1H0               0.00       0.61
L1H1               0.00       0.62
```

`L1H0` means head 0 of block 1. The split is clean: both block-0 heads are
previous-token heads, and both block-1 heads are induction heads. A head that
spread its attention evenly would score about 0.04 on either test.

The tensors stay on the device until `into_data()` copies the scores, eight numbers
in all, to the host. On a GPU, that is the difference between a fast analysis and a
slow one.

## What this does not show

A head can look at the right place and still not matter. Its output might be
ignored, or another head might do the same job. Attention patterns suggest a
hypothesis. To test it, you have to [change something](./intervene.md).
