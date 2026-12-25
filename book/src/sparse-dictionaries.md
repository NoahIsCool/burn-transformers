# Sparse dictionaries

A single neuron often takes part in many unrelated things. The usual explanation is that a
model knows more concepts than it has neurons, so the concepts share them. A *sparse
dictionary* tries to take an activation apart into single concepts. It holds many directions
\\( d_j \\), usually far more than the activation has channels, and writes each activation as
a sum of only a few of them:

\\[ x \approx b + \sum_j f_j d_j \\]

The numbers \\( f_j \\) are the *features* of the activation. Almost all of them are zero,
and the others often stand for something that you can name.

There are two main kinds. A *sparse autoencoder* rebuilds the activation that it reads. A
*transcoder* reads what goes into an MLP and predicts what comes out, so it can take the
MLP's place.

## See one at work

This example needs no download and runs for a few seconds:

```sh
cargo run --release --locked --features autodiff --example sparse_dictionary
```

First it trains a small transformer to count. In `+3 7 0 3 +1 4 5 6`, each digit after the
first is the one before it plus the latest step. Only the last digit of the sum counts, so
7 plus 3 gives 0. Then it trains a dictionary on an activation in the middle of the
transformer's only block. That activation has 24 channels. The dictionary has 96 features,
of which four may be active at a time.

The report is about sentences that neither of them saw in training. It starts with the
strongest features at each token of one sentence:

```text
token            strongest features
+1               29 (0.67)       40 (0.64)       26 (0.36)       54 (0.02)
3                11 (0.39)       5 (0.34)        72 (0.20)       29 (0.15)
4                38 (0.67)       16 (0.53)       1 (0.15)        34 (0.12)
5                17 (0.74)       34 (0.30)       71 (0.25)       56 (0.19)
+2               1 (0.46)        57 (0.40)       85 (0.18)       32 (0.14)
7                12 (0.41)       25 (0.23)       51 (0.20)       73 (0.11)
9                62 (0.55)       45 (0.30)       15 (0.14)       25 (0.12)
1                55 (0.41)       24 (0.32)       84 (0.19)       50 (0.10)
+3               78 (0.37)       28 (0.27)       8 (0.23)        14 (0.19)
4                48 (0.50)       34 (0.19)       38 (0.15)       92 (0.14)
7                88 (0.36)       12 (0.30)       34 (0.11)       93 (0.09)
```

Feature 12 is active at both sevens, so it may stand for the digit itself. Feature 88 is
active only at the second one, where the model counts by three.

### Is the dictionary any good?

```text
4.0 of 96 features active per token; explained variance 94.8 %
next-token loss 0.3068 clean, 0.3448 spliced, 2.5649 without the activation: 98.3 % recovered
```

- **Explained variance** compares the sum with the activation. At 100 % they are equal. At
  0 % the sum is no better than the average activation.
- **Loss recovered** asks the model. It runs with the sum in place of the activation. At
  100 % it predicts as well as before. At 0 % it predicts as badly as with the activation
  set to zero.

Look at both before you interpret a feature. If they are low, the dictionary misses much
of what the model uses.

### What does a feature stand for?

```text
after the last token of the first row the model predicts "0" (99.8 %), without feature 88 "0" (27.0 %)

feature 88 is most active on the last token of
  +3 4 7           0.51
  +3 7             0.45
  1 4 +3 7         0.44
  1 +3 4 7         0.42
  3 4 +3 7         0.36
  +3 1 4 7         0.35
```

The list shows where feature 88 is most active: at a 7, while the model counts by three. The
line above it shows what the feature does: without it, the model is no longer sure that a 0
follows. A list alone only suggests a name. Always test it by changing the feature.

## How it works

Full file, with imports: [`sparse_dictionary.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/sparse_dictionary.rs).

### Attach it to an activation

```rust,ignore
{{#include ../../examples/sparse_dictionary.rs:site}}
```

```rust,ignore
{{#include ../../examples/sparse_dictionary.rs:attach}}
```

`blocks.0.hook_resid_mid` is a TransformerLens name, as most published dictionaries use
them. `published_site` finds the equal activation in this model, or explains why there is
none. For an activation of your own choice, pass
[its point](./building-blocks/points.md) instead, such as
`Layer::decoder(8).residual_post()`.

### Read features

`attached` registers its actions in ordinary [hooks](./building-blocks/hooks.md). Here
`run` calls the model with them and returns the logits:

```rust,ignore
{{#include ../../examples/sparse_dictionary.rs:read}}
```

`features.top(row, token, 4)` lists the four strongest features of a token. This function
collects the places where one feature is active:

```rust,ignore
{{#include ../../examples/sparse_dictionary.rs:meaning}}
```

### Change them

This removes one feature from every token. `strongest` is the first entry of
`features.top(0, last, 1)`, the strongest feature of the last token:

```rust,ignore
{{#include ../../examples/sparse_dictionary.rs:cause}}
```

| Method | What the activation becomes |
| --- | --- |
| `ablate(hooks, j)` | Itself, without the part of feature `j` |
| `steer(hooks, j, strength)` | Itself, plus `strength` times the direction of feature `j` |
| `edit(hooks, &[…])` | Itself, with several features removed, scaled, or set |
| `replace(hooks, &[])` | The sum alone. What the dictionary misses is lost |

The first three keep what the dictionary misses, so every change in the output comes from
the features that you name.

Some published autoencoders normalize each token before they read it. For those, `steer`
also multiplies the direction by the token's own scale, so the same `strength` changes a
token with a larger norm more.

For the Llama family and Gemma, all of this also works
[while text is generated](./building-blocks/generation.md#generate-with-hooks). To leave out
some tokens of the prompt, such as padding, give a mask to `attached.with_prompt_mask(…)`.

### Measure it

```rust,ignore
{{#include ../../examples/sparse_dictionary.rs:fidelity}}
```

`spliced_loss` runs the model three times: as it is, with the sum in place of the
activation, and with zero in its place.

### Try it yourself

- Is feature 88 needed anywhere else? For each pair of a digit and a step, compare the
  average probability of the right next digit with and without the feature.
- What does it do in the wrong place? Add it to every token with
  `attached.steer(&mut hooks, 88, 2.0)?`.

<details>
<summary>What you should find</summary>

Of the 30 pairs, only two need feature 88. After a 7 while counting by three, the average
probability of the right digit falls from 99.8 % to 20.3 %. After a 9 while counting by two,
it falls from 95.8 % to 87.8 %. For all others it stays the same.

With the feature added, the model expects a 0 after every digit, whatever the step is. The
strength 2.0 is about four times the largest value in the list above, so this shows the
direction of the effect, not its usual size.

So a 7 while counting by three switches the feature on, and the feature pushes the model
toward a 0. Even this description is incomplete: the feature is also weakly active at some
nines, and after a 9 while counting by two it supports the right answer, 1. You need both
sides to name a feature.
</details>

## Train your own

```rust,ignore
{{#include ../../examples/sparse_dictionary.rs:train}}
```

- **`TopK { k: 4 }`** keeps the four strongest features of every token. With `Relu`,
  `Gated`, or `JumpRelu`, nothing fixes their number. There, the last argument of `loss` is
  a price, and it must be larger than zero, or the features are not sparse. With `JumpRelu`,
  every active feature costs the same. With the other two, a stronger feature costs more, so
  a good price for one rule does not suit another.
- **A real model needs far more data**, often many millions of tokens. Capture them batch by
  batch instead of all at once.
- **Some features may never become active.** `features.firing_counts()` shows them. The
  library does not revive such features for you.

## Use a published one

For many open models, others have already trained dictionaries. The library reads the files
of SAELens, Gemma Scope, `sparsify`, Llama Scope, and circuit-tracer. Like models, they are
never downloaded for you. This one, from Gemma Scope, belongs to the base model Gemma 2 2B.
The model is a download of 10.5 GB. Accept its license on
[its Hugging Face page](https://huggingface.co/google/gemma-2-2b) first, and log in to the
same account with `hf auth login`:

```sh
hf download google/gemma-2-2b --local-dir models/gemma-2-2b
hf download google/gemma-scope-2b-pt-res --include "layer_12/width_16k/average_l0_82/*" \
  --local-dir models/gemma-scope-2b-pt-res
```

```sh
cargo run --release --locked --features autodiff,tokenizers --example sparse_dictionary -- \
  --model models/gemma-2-2b \
  --dictionary models/gemma-scope-2b-pt-res/layer_12/width_16k/average_l0_82/params.npz \
  --text "The capital of France is Paris."
```

This prints the same report for your text. A folder of circuit-tracer can hold one
transcoder for each layer. For such a folder, add the number of a layer, for example
`--layer 5`.

In your own code, one call loads the files and another finds the activation that they name:

```rust
# use burn::tensor::backend::Backend;
use transformers::{
    AutoCausalLm, CausalLmInput, ForwardOptions, Result, TokenMask,
    dictionary::load::{self, DictionaryLoadOptions},
    intervention::Hooks,
};

/// Prints the ten strongest features of the last token, for one text without padding.
fn features_of<B: Backend>(
    model: &AutoCausalLm<B>,
    input: CausalLmInput<B>,
    dictionary: &str,
    device: &B::Device,
) -> Result<()> {
    let published = load::dictionary::<B>(dictionary, &DictionaryLoadOptions::default(), device)?;
    println!("trained on {:?}", published.model);

    // Leave out the first token.
    let tokens = input.token_ids.dims()[1];
    let positions = input.token_ids.ones_like().cumsum(1); // 1, 2, 3, …
    let attached = published.attach(model)?.with_mask(TokenMask::new(positions.greater_elem(1)));

    let mut hooks = Hooks::new();
    let captured = attached.capture(&mut hooks);
    model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
    for active in captured.features(&hooks)?.top(0, tokens - 1, 10) {
        println!("feature {}: {:.2}", active.feature, active.value);
    }
    Ok(())
}
```

`load::dictionary` refuses a folder that holds all layers. For one layer of a circuit-tracer
folder, use `load::circuit_tracer`. Cross-layer transcoders, which write into several layers,
have loaders of their own. The example program cannot read them.

> **Not tried on published files yet.** The loaders agree with a second implementation on
> small random dictionaries, but no published one has been run with this library. Compare
> the explained variance with the publisher's before you rely on a result.

- **Use the exact model that the dictionary was trained on.** `published.model` holds its
  name, if the files state it, but the library cannot check yours. The chat version of a base
  model is another model.
- **Leave out padding and, in most cases, the first token.** In many models the first token's
  activation is far larger than all others and would dominate every average.

The [dictionary guide](https://github.com/NoahIsCool/burn-transformers/blob/main/DICTIONARIES.md)
is the complete reference: activation names for every model family, file formats, settings
that some files leave out, transcoders across all layers, and memory use.
