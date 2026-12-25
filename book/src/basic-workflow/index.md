# Basic workflow: train a model, find its circuit

In this part you train a small transformer from random weights and then work out
how it does what it does. Along the way you use the library's main tools:
specifications, hooks, training, and generation. The finished project is
[`examples/guide`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/main.rs):

```sh
cargo run --release --locked --features autodiff --example guide
```

It takes about 25 seconds on an Apple M3 Max. The code shown in these chapters
is included from that project, so what you read is what runs.

## The task

The model sees random tokens that start to repeat:

```text
33  2 11 43 18 46 13 14 | 33  2 11 43 18 46 13 14 | 33  2 …
        first copy              second copy
```

The first copy is unpredictable. After that, every token follows the same
neighbor as before, so a model that can look back and copy gets the rest right.
It cannot memorize the sequences, because every one is new.

## What it will learn

Two-block transformers solve this with an *induction circuit*, described by
[Olsson et al. (2022)](https://arxiv.org/abs/2209.11895). It takes two steps:

![An induction circuit finds the token after 17 by looking for the position whose predecessor is 17.](../images/induction.svg)

1. A head in block 0, the *previous-token head*, copies a little information from
   each token to the next. Every position now knows what came before it.
2. A head in block 1, the *induction head*, asks: "which earlier position came
   after a token like mine?" It attends there and copies the token it finds.

Neither step works alone. That makes this a good first circuit to study: it is
simple, it needs two blocks to cooperate, and induction heads also appear in
large language models.

## The plan

| Chapter | Question | Main tools |
| --- | --- | --- |
| [Data](./data.md) | What does the model see? | `CausalLmInput` |
| [Model](./model.md) | What is it made of? | `DecoderSpec`, `InitPolicy` |
| [Training](./training.md) | Does it learn to copy? | Burn's AdamW, `cross_entropy` |
| [Looking inside](./inspect.md) | Where does each head look? | `Hooks::capture` |
| [Testing the hypothesis](./intervene.md) | Does the prediction depend on it? | `Hooks::edit`, `Hooks::replace` |
| [Probing](./probe.md) | What does each block know? | a linear probe |
| [Saving and generating](./generate.md) | Can I reuse the model? | Burn records, `generate_causal` |

`main` runs the steps in order, or only those you name, such as
`--example guide -- inspect`. Run `train` once first, because the other steps read
the model that it saves in `target/guide`:

```rust,ignore
{{#include ../../../examples/guide/main.rs:main}}
```

`Autodiff<Cpu>` is the CPU backend with gradient tracking added. Training the
model and training the probes need it; everything else runs on plain `Cpu`.

## Building it in your own project

To type the project in yourself, start from the crate in
[Getting started](../getting-started.md#start-your-own-project) and change two
things in its `Cargo.toml`:

- Add `features = ["autodiff"]` to the `burn-transformers` dependency. It turns on
  Burn's own `autodiff` feature too.
- Add `serde_json = "1"`, which saves the architecture.

The chapters leave out the `use` lines and a few small helpers, so each one links
to its complete file. Every file is a module: `mod data;` in `main.rs` belongs to
`src/data.rs`. Leave out the last three lines of `main.rs`, which load this
repository's tests. You can also skip `plot.rs`, which only draws the figures. Then
leave out its `mod` line, its two imports, and its two calls as well.
