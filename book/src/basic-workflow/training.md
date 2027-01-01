# Training

There is no trainer to configure. The model is a Burn module, so training is a
loop you write.

Full file, with imports: [`training.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/training.rs).

```rust,ignore
{{#include ../../../examples/guide/training.rs:config}}
```

```rust,ignore
{{#include ../../../examples/guide/training.rs:train}}
```

Each step samples new sequences, computes the loss, and updates the weights.
Three lines deserve attention:

- **`every_position()`**, shown below, asks for logits at every position. The
  default returns only the last one. That suits generation, but here
  `cross_entropy` would stop with a shape error, because there is a target for
  every position.
- **`cross_entropy`** comes from the library's `training` module. It takes
  `[example, class]` logits, so batch and token axes are flattened together.
- **`model.valid()`** returns the model on the plain backend. Evaluation then
  records no gradients.

## Measuring the right thing

The evaluation reports two numbers, one for the random first copy and one for the
repeats:

```rust,ignore
{{#include ../../../examples/guide/training.rs:evaluate}}
```

It takes a `Hooks` value and passes it on. During training that value is empty.
Later chapters pass captures and edits to the same function, so the ablation
losses are measured exactly like the training run.

Two small helpers complete the picture. Every loss that these chapters report is
measured on the same 64 sequences, drawn from a seed that training never uses:

```rust,ignore
{{#include ../../../examples/guide/training.rs:helpers}}
```

## The result

```text
 step   first copy   repeats
    0         4.18      4.17
   50         4.26      3.90
  100         4.35      3.75
  150         4.43      3.45
  200         5.04      0.91
  250         4.84      0.48
  300         4.59      0.35
  350         4.54      0.32
  400         4.47      0.28
  450         4.45      0.23
  500         4.45      0.19
```

<img src="../images/learning_curve.svg" alt="Loss on repeated tokens falls suddenly between steps 150 and 200, from 3.45 to 0.91, and ends at 0.19. Loss on the first copy stays above 4.">

Losses are in nats, where guessing among 64 tokens costs \\( \ln 64 = 4.16 \\).
Both start there. Then the repeats improve slowly for 150 steps and suddenly
collapse. Such a jump is typical of a circuit whose parts are useless until all
of them exist.

The loss on the first copy ends *above* guessing. The model has learned to expect
repeats, so it also bets on them before any have happened, and loses.

> Your numbers may differ slightly, because processors round differently. The last loss
> on repeats should still be about 0.2, with the sudden drop at the same place. The
> ablation losses in a later chapter can move by up to 0.7.
>
> Another `seed` changes more, but not the story. With the seeds 1 to 24, the last loss
> on repeats is below 0.3 in 23 runs and 0.60 in one. In all 24, block 0 looks one token
> back and block 1 looks at the token to copy.

The model copies. Next, find out [how](./inspect.md).
