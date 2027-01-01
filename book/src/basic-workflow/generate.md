# Saving and generating

## Save the architecture with the weights

A Burn record stores parameters but not the shape of the model. `DecoderSpec`
supports Serde, so save it next to the record and rebuild the exact model from
the two files:

```rust,ignore
{{#include ../../../examples/guide/model.rs:records}}
```

> **Save the training model, not the result of `valid()`.** In Burn 0.21, a model
> converted with `valid()` loses the information that tells a record how its
> linear layers are laid out, and square weight matrices silently load
> transposed. Convert after loading instead.

Loading needs no gradient tracking: the record was written on `Autodiff<Cpu>` and
is read on `Cpu`.

## Generate

Predicting tokens one at a time repeats almost all work at every step.
`generate_causal` gives the model a state that it keeps between steps. Checkpoint
families store earlier keys and values there, so each new token costs one short
pass. A custom model like this one stores only the tokens and recomputes the rest,
which is slower but fine at this size:

```rust,ignore
{{#include ../../../examples/guide/generate.rs:generate}}
```

You choose the size of that state, and it lives outside the model. `CacheConfig`
needs one row per sequence and room for the prompt and the new tokens. The full
files are [`model.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/model.rs)
and [`generate.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/generate.rs).

The model has never seen these sequences:

```text
sequence 0, period 14
  expected  33  2 11 43 18 46 13 14 23 10 56 29 25 54 33  2
  model     33  2 11 43 18 46 13 14 23 10 56 29 25 54 33  2   16/16 correct
sequence 1, period 14
  expected  11 31 58 54 53 22 29 46 32  6 12 19 63 42 11 31
  model     11 31 58 54 53 22 29 46 32  6 12 19 63 42 11 31   16/16 correct
sequence 2, period 13
  expected  19 48 34 54 59 16 21 42 49  0 32 52 17 19 48 34
  model     19 48 34 54 59 16 21 42 49  0 32 52 17 19 48 34   16/16 correct
sequence 3, period 11
  expected  50 43 39  0  4 61 30 41 63 16 18 50 43 39  0  4
  model     50 43 39  0  4 61 30 41 63 16 18 50 43 39  0  4   16/16 correct
```

Four sequences with periods from 11 to 14 run as one batch, and all of them
continue correctly.

## Try it yourself

The project is meant to be changed. Some ideas, from easy to open-ended:

1. Train with **one block** (`vec![block; 1]`) and run `-- train inspect`. Can it
   still copy? `intervene` and `probe` expect two blocks.
2. Give the blocks **four heads**. Does every head get a job, or do some idle?
3. Replace zero ablation with
   [mean ablation](../building-blocks/hooks.md#averages-over-many-runs). In this model
   the losses hardly change. To see why, compare the length of a head's average output
   with the length of a typical one.
4. Fix the period to 12 (`MIN_PERIOD` and `MAX_PERIOD` in `data.rs`) and train again. The
   induction scores now look perfect, but the model has learned a **shortcut**. To expose
   it, set both constants back and run `-- inspect generate` without `train`. What does
   the model really copy?
5. Load a [real checkpoint](../checkpoints/index.md) and look for **induction
   heads** there. `head_scores` needs no change. Make `evaluate` and
   `attention_patterns` generic over the model, make the checkpoint's
   [patterns readable](../building-blocks/attention.md#patterns-of-a-loaded-checkpoint),
   and draw the prompt from its own vocabulary. In Qwen3.5 and Nemotron-H only some
   blocks have attention. Capture those alone; `head_scores` then numbers them from zero.

When you want the details of a tool, turn to
[Building blocks](../building-blocks/index.md).
