# Training

There is no trainer to configure. The model is a Burn module, so training is a
loop you write.

```rust,ignore
{{#include ../../../examples/guide/training.rs:config}}
```

```rust,ignore
{{#include ../../../examples/guide/training.rs:train}}
```

Each step samples new sequences, computes the loss, and updates the weights.
Three lines deserve attention:

- **`every_position()`** sets `LogitsSelection::All`. The default returns logits
  for the last position only, which suits generation but would train on one token
  per sequence.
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
Later chapters reuse the same function with captures and edits inside, so every
experiment is measured exactly like the training run.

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

> Your numbers may differ in the last digits, because floating-point results vary
> between processors. The sudden drop should appear in the same region.

The model copies. Next, find out [how](./inspect.md).
