# Testing the hypothesis

If the circuit really does the copying, breaking it should break the prediction,
and moving its information should move the prediction. Both are one hook away.

Full file, with imports: [`intervene.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/intervene.rs).

## Ablation: remove a part

*Ablating* a head means replacing its output, here with zeros, and measuring what
gets worse.

```rust,ignore
{{#include ../../../examples/guide/intervene.rs:ablate}}
```

`head_context()` is what each head computed before the results are mixed
together, and `.head(head)` selects one of them. The edit receives only that
slice and returns its replacement. Everything after it is recomputed, so later
blocks see the change.

```text
ablated            repeats
nothing               0.19
L0H0                  2.82
L0H1                  4.69
L1H0                  1.84
L1H1                  1.35
all of block 0        7.00
all of block 1        5.08
```

- **Every head matters.** Removing any one raises the loss from 0.19 to at least
  1.35.
- **Block 0 matters although it never sees the answer.** Its heads look one token
  back, not at the token to copy. Removing them still ruins copying, because the
  induction heads can no longer find the right position.
- **Without a whole block, the model does worse than guessing** (4.16). Without
  block 0 it still makes confident predictions, now from broken information.
  Without block 1 it spreads its bets over many tokens, mostly wrong ones.

> Zero is an unusual value that the model never saw in training, so zero ablation
> can overstate a part's importance. Replacing an activation with its average, or
> with its value on another input, is gentler. The hook is the same; only the
> closure changes. [Averages over many runs](../building-blocks/hooks.md#averages-over-many-runs)
> has the code.

## Patching: move a part

Ablation shows that something is needed. *Patching* shows what it carries. Run
the model on two prompts that differ in one token, copy one activation from the
first run into the second, and see whether the prediction follows.

```rust,ignore
{{#include ../../../examples/guide/intervene.rs:patch}}
```

The clean prompt is `10 11 12 13 14 … 21 10 11 12 13`, which should continue with
14. The corrupted prompt has 50 where 14 was.

```text
prediction after the clean prompt:       14
prediction after the corrupted prompt:   50
corrupted prompt, one clean vector:      14
```

One vector at one position, moved between blocks 0 and 1, restores the original
answer. The rest of the corrupted run still contains 50. So the induction head
copies whatever that position holds, and it reads it from the residual stream
between the blocks.

Here you knew which vector to move. When you do not, try every block and every
token: [Activation patching](../checkpoints/patching.md) does that on a real
language model.

## What you have shown

| Claim | Evidence |
| --- | --- |
| Block-0 heads look one token back | Attention scores |
| Block-1 heads look at the token to copy | Attention scores |
| Copying depends on both | Ablation |
| The copied token is read from one position | Patching |

One link is missing: that block 0 writes *the previous token* into each position.
A [probe](./probe.md) can check that.
