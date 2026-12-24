# Probing

A *probe* asks whether a property can be read from an activation. You freeze the
model, collect activations, and train a small classifier to predict the property.
If a linear classifier succeeds on new data, the information is there, in a form
that a single matrix can read.

For every token in the repeated part, we ask for three things: the *previous*
token, the *current* token, and the *next* token.

Full file, with imports: [`probe.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/probe.rs).

## Collecting activations

```rust,ignore
{{#include ../../../examples/guide/probe.rs:dataset}}
```

The capture has axes `[batch, token, channel]`. Flattening the first two and
selecting rows gives an ordinary `[example, feature]` matrix.

## Training the probe

```rust,ignore
{{#include ../../../examples/guide/probe.rs:probe}}
```

`Tensor::from_inner` moves the captured activations onto the gradient-tracking
backend as constants. Only the probe's own weights are trained; the transformer
cannot adapt to make the probe's job easier.

## The result

Accuracy on held-out sequences, where chance is below 2%:

```text
probe accuracy    previous   current      next
embedding               2%      100%        1%
after block 0          93%      100%        2%
after block 1          89%       92%       97%
```

Read it from top to bottom, and the computation unfolds:

1. **The embedding** knows the current token and nothing else.
2. **Block 0** adds the previous token. This is the missing link: the
   previous-token heads write exactly what the induction heads need to search for.
3. **Block 1** adds the next token. The answer appears only now, after the
   induction heads have copied it.

## Reading probes with care

A probe shows that information is *present*, not that the model *uses* it. The
current token can still be read at 92% after block 1, although the prediction no
longer needs it. The claim that the previous token is used rests on the
[ablation](./intervene.md#ablation-remove-a-part), and the two results support
each other.

A probe can also learn the task by itself if you make it powerful enough, which
is why this one is a single linear layer.
