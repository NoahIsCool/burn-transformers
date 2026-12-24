# Looking inside

An *activation* is any intermediate tensor of the forward pass. The library gives
each one an address, called a *point*, and the model can list the points it has:

```rust,ignore
{{#include ../../../examples/guide/inspect.rs:catalog}}
```

```text
  decoder.embedding                             [Batch, Token, Channel]
  decoder.layers.0.residual.pre                 [Batch, Token, Channel]
  decoder.layers.0.attention.input              [Batch, Token, Channel]
  decoder.layers.0.attention.query              [Batch, Head, Token, Channel]
  decoder.layers.0.attention.key                [Batch, Head, Token, Channel]
  decoder.layers.0.attention.value              [Batch, Head, Token, Channel]
  decoder.layers.0.attention.scores             [Batch, Head, Query, Key]
  decoder.layers.0.attention.pattern            [Batch, Head, Query, Key]
  …
```

## Capturing the patterns

The attention pattern says how much each token (the *query*) reads from each
earlier token (the *key*). Each row sums to one. To read it, register a capture
before the run and fetch the tensor afterwards:

```rust,ignore
{{#include ../../../examples/guide/inspect.rs:capture}}
```

Here is one sequence with a period of 13. Gray lines mark where each copy starts.

<img src="../images/attention_patterns.svg" alt="Four attention heatmaps. Both block-0 heads attend mostly to the token just before the current one. Both block-1 heads attend along a diagonal one period back.">

The two blocks look different at a glance:

- **Block 0** has a dark line just below the diagonal. Many tokens read the token
  immediately before them.
- **Block 1** has a dark line one full copy further back. From the second copy on,
  each token reads the position *after* its own previous occurrence, which holds
  exactly the token to predict.

That is the induction circuit from [the introduction](./README.md#what-it-will-learn).

## Scoring instead of squinting

One picture shows one sequence. To check all 64 held-out sequences, mark the key
that each hypothesis predicts for every query, and average the attention that
lands there:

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

The tensors stay on the device until `into_data()` copies the final four numbers
to the host. On a GPU, that is the difference between a fast analysis and a slow
one.

## What this does not show

A head can look at the right place and still not matter. Its output might be
ignored, or another head might do the same job. Attention patterns suggest a
hypothesis. To test it, you have to [change something](./intervene.md).
