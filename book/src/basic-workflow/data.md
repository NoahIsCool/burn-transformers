# Data

Each sequence picks a period between 8 and 20, draws that many distinct tokens
from a vocabulary of 64, and repeats them until the row has 49 tokens. The model
reads the first 48 (`TOKENS` in the code); the last one is only a target.

Full file, with imports: [`data.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/data.rs).

```rust,ignore
{{#include ../../../examples/guide/data.rs:batch}}
```

The random period is deliberate. If every sequence repeated after 12 tokens, the
model could learn "copy whatever stood 12 tokens ago", a fixed offset that never
looks at the tokens. With a new period in every row it has to match content.

> **Design your data so that the shortcut fails.** A model finds the easiest rule
> that fits. Before interpreting one, ask what else could solve the task.

`SplitMix64` is the library's small seeded generator. It runs on the host, so a
seed gives the same sequences on every backend.

## From rows to tensors

A causal model takes a `CausalLmInput`: token IDs with axes `[batch, token]`, and
optionally a mask and explicit positions. These rows have no padding, so the token IDs
are enough.

```rust,ignore
{{#include ../../../examples/guide/data.rs:tensors}}
```

- **Targets are the input shifted by one.** The library never shifts them for
  you, so rows hold one more token than the model sees.
- **`repeats` marks the positions that can be predicted.** Averaging the loss over
  everything would mix the random first copy with the part we care about. Only the
  evaluation uses this mask; the training loss averages over every position.

Next, the [model](./model.md).
