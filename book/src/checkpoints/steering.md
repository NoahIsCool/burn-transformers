# Steering

Some properties of text correspond to directions in a model's hidden states. If you
can find the direction for a mood, you can add it while the model writes and change
the mood of the text.

```sh
cargo run --release --locked --features tokenizers --example steering -- models/smollm-135m
```

```text,wrap
 -1.0  "When I opened the letter, I felt like I was in a nightmare. I was so scared that I couldn’t breathe. I was so scared that I"
 +0.0  "When I opened the letter, I felt a sense of relief. I had been through so much, and I knew that I could do anything I wanted.\n"
 +1.0  "When I opened the letter, I felt a sense of excitement and anticipation. I knew I had something special to share with the world.\n\nAs I read"
```

The prompt and the weights are the same each time. Only one vector, added after one
block, differs. The example takes every checkpoint that `AutoCausalLm` loads except Muse
Glimmer, which does not accept
[hooks while it generates](../building-blocks/generation.md#generate-with-hooks) yet.

## Finding the direction

Write pairs of prompts that differ in the property you want, here happy against sad.
Take the hidden state at the last token of each and average the differences. This is
the method of [Rimsky et al. (2023)](https://arxiv.org/abs/2312.06681).

Full file, with imports: [`steering.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/steering.rs).

```rust,ignore
{{#include ../../../examples/steering.rs:vector}}
```

Differences cancel what the two prompts share, such as grammar and topic. Averaging
over pairs weakens what is peculiar to one of them.

## Generating with it

```rust,ignore
{{#include ../../../examples/steering.rs:generate}}
```

`request` is an ordinary [generation request](../building-blocks/generation.md). The
closure adds the vector to the residual stream at every token, first in the prompt and
then in the new text. The cache only saves work: the text is the one you would get by
running everything again for each new token.

To leave the prompt alone, change only the
[new tokens](../building-blocks/generation.md#generate-with-hooks).

## Reading the result honestly

- **The layer and strength were chosen by trying a few.** Block 20 of 30 with a
  strength of one worked well here, although the negative text already starts to repeat
  itself. At twice that strength it repeats a single phrase.
- **Three sentences are a demonstration.** To claim that a direction controls
  sentiment, score many continuations and compare with random directions of the same
  length.
- **The unsteered text is already positive**, so the positive direction changes less
  than the negative one.

## Try it yourself

- Change `PAIRS` to another contrast: formal and casual, past and present tense.
- Print the vector's length next to the typical length of a hidden state. How large
  is the push?
- Subtract the direction's component from the hidden state instead of adding to it.
  Can the model still write a sad sentence?
