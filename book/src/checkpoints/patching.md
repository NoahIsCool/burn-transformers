# Activation patching

In the [basic workflow](../basic-workflow/intervene.md) you knew which vector to
patch. With a real model the question is the other way round: where does it keep the
fact that decides its answer? Try every place, one at a time.

```sh
cargo run --release --locked --features tokenizers --example activation_patching -- models/smollm-135m
```

## The task

Two prompts differ in a single name, and that name decides the next word:

| Prompt | Text | Next word |
| --- | --- | --- |
| Clean | When Mary and John went to the store, **John** gave a drink to | Mary |
| Corrupted | When Mary and John went to the store, **Mary** gave a drink to | John |

[Wang et al. (2022)](https://arxiv.org/abs/2211.00593) used this task to find a circuit
in GPT-2.

One number says which name the model prefers: the *logit difference*, the logit of
`" Mary"` minus the logit of `" John"`. SmolLM-135M gives 4.88 for the clean prompt and
-4.03 for the corrupted one, so it solves both.

## The sweep

Run the corrupted prompt again, but take one vector of the residual stream, after block
`L` at token `t`, from the clean run. The *recovered fraction* tells how much of the
clean answer this brings back, where \\( d \\) is the logit difference:

\\[ \frac{d_{\text{patched}} - d_{\text{corrupted}}}{d_{\text{clean}} - d_{\text{corrupted}}} \\]

A value of 1 means that this one vector carries everything the answer needs. A value of
0 means that it makes no difference.

Full file, with imports: [`activation_patching.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/activation_patching.rs).

```rust,ignore
{{#include ../../../examples/activation_patching.rs:sweep}}
```

Like the [logit lens](./logit-lens.md), this function names no model family. It captures
the clean run once and then needs one pass for each block and token.

## What it shows

Tokens before the changed name are the same in both prompts, so only the name and the
tokens after it are patched. These are some of the 30 blocks:

```text
    L   " John"   " gave"      " a"  " drink"     " to"
    0      1.00      0.00      0.00      0.00      0.00
   10      1.01     -0.00     -0.00     -0.00     -0.00
   19      1.01      0.01     -0.00     -0.00      0.09
   20      0.87      0.01     -0.00     -0.01      0.29
   21      0.83      0.01     -0.00     -0.00      0.41
   22      0.85      0.01     -0.00     -0.00      0.32
   23      0.18      0.03     -0.00     -0.00      0.89
   24      0.22      0.03     -0.00     -0.00      0.82
   25      0.01      0.03     -0.00      0.00      0.98
   29      0.00      0.00      0.00      0.00      1.00
```

Up to block 19, the answer depends on the vector at the name itself. Between blocks 20
and 25 it moves to the last token, where the prediction is made, and the largest step is
block 23. The words in between hardly take part. Only attention moves information from
one token to another, so attention in these blocks must read the name.

## How far to trust it

- **One prompt is one observation.** Before you claim anything about the model, average
  over many names and sentences.
- **One vector at a time misses teamwork.** If two places each hold a copy, replacing one
  of them changes little, although both matter.
- **The last row is no result.** After the last block, the output reads only the last
  token, so its values are 1 and 0 for any model.
- **Values may leave the range from 0 to 1.** A 1.01 means that the patched run prefers
  Mary slightly more than the clean run does.

## Try it yourself

- Patch `attention_output()` instead of `residual_post()`. At the last token, the attention
  of one block recovers most of the answer by itself. Which block is it?
- That block has nine heads. Patch them one at a time with
  `self_attention().head_context().head(i)`, again at the last token.
- Use other names and another place. Do you find the same head?

<details>
<summary>What you should find</summary>

The attention of block 23 recovers 0.74, and its head 2, counted from zero, recovers 0.71
alone. The same head leads when Anna and Mark went to the park, with 0.49, and when Tom
and Sarah went to the school, with 0.64.

</details>
