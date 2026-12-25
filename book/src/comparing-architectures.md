# Comparing architectures

Which kinds of attention can learn to copy? The
[compare_mixers](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/compare_mixers.rs)
example trains five models on the task from the
[basic workflow](./basic-workflow/index.md). They differ in one field.

```sh
cargo run --release --locked --features autodiff --example compare_mixers
```

## One field changes

```rust,ignore
{{#include ../../examples/compare_mixers.rs:mixers}}
```

Everything around the mixer comes from one function, so nothing else can differ by
accident:

```rust,ignore
{{#include ../../examples/compare_mixers.rs:spec}}
```

Each candidate also gets the same initialization policy, seed, data, and optimizer:

```rust,ignore
{{#include ../../examples/compare_mixers.rs:train}}
```

## The result

Loss on repeated tokens, in nats. Guessing costs 4.16. On a Linux computer with an Intel
processor, single values differed by up to 0.1, and the conclusions were the same. The
program prints one more column, which is left out here: the seconds that each training took.

```text
loss at step     parameters    150    300    450    600    750    900
attention             41152   3.45   0.35   0.24   0.20   0.18   0.13
no-positions          41152   3.66   3.26   2.93   2.67   2.45   2.23
sliding-window        41152   4.16   4.16   4.16   4.16   4.16   4.16
latent                37120   3.98   3.86   1.14   0.45   0.39   0.25
differential          41408   3.58   3.43   3.37   2.83   2.52   2.15
```

- **Plain attention** has its sudden drop before step 300.
- **A six-token window** never improves. Each block sees five tokens back, and the
  token to copy stands at least seven back, so no single block can reach it.
- **Without positions**, attention sees earlier tokens as an unordered set. It still
  improves slowly, because each position sees one more token than the one before,
  and that gives away some order.
- **Latent attention** learns the same thing with fewer parameters and more steps.
- **Differential attention** was still improving when training stopped. Hooks see
  only its input and output, so you cannot look at its pattern as you did before
  ([what hooks can see](./building-blocks/specs.md#sequence-mixers)).

## What you may conclude

The window result follows from the mechanism only in part. Together, the two blocks see
ten tokens back. For periods of 11 and more, the earlier copy of the current token is out
of reach, so the model cannot look up what followed it. For periods of 8 to 10, the two
blocks could pass the token along in two steps, but the model did not learn to. How far
the other models get in 900 steps does not follow from the mechanism; only the experiment
shows it.

This is one seed, one size, one learning rate, and one task, chosen to suit plain
attention. A fair ranking would tune each candidate and repeat it over several seeds.

That is the practical lesson. Changing the architecture is one line; most of the
work in a comparison is keeping everything else equal and running enough of it.

## Try it yourself

- Widen the window to 24. When does copying return?
- Add `MixerSpec::DeltaNet` or `MixerSpec::Mamba2` to the list. The
  [API reference](https://noahiscool.github.io/burn-transformers/api/transformers/architecture/index.html)
  describes their fields. With the training settings used here, both can stay at the
  level of guessing for all 900 steps, so try another learning rate and more steps. Be
  patient with Mamba-2: 900 steps took ten minutes on an Apple M3 Max, against half a
  minute for attention.
- Use different mixers in the two blocks. Which block needs full attention?
