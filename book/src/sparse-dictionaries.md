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

In every family that `AutoCausalLm` loads except Muse Glimmer, all of this also works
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
never downloaded for you.

[This one](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted) belongs to GPT-2. It
reads the residual stream that enters layer 8, which has 768 channels, and has 24,576
features. Download the model (550 MB) and the dictionary (151 MB):

```sh
hf download openai-community/gpt2 \
  config.json model.safetensors tokenizer.json tokenizer_config.json \
  --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e --local-dir models/gpt2
hf download jbloom/GPT2-Small-SAEs-Reformatted --include "blocks.8.hook_resid_pre/*" \
  --revision 57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9 --local-dir models/gpt2-small-res-jb
```

Then run the example on a text of your own:

```sh
cargo run --release --locked --features autodiff,tokenizers --example sparse_dictionary -- \
  --model models/gpt2 \
  --dictionary models/gpt2-small-res-jb/blocks.8.hook_resid_pre \
  --center-channels true \
  --text "<|endoftext|>The capital of France is Paris."
```

```text
Autoencoder from the residual stream entering layer 8 to the residual stream entering layer 8, trained on gpt2-small
token            strongest features
<|endoftext|>    
The              6069 (38.28)    7920 (18.49)    14957 (4.37)    2222 (3.87)
 capital         1442 (48.48)    12080 (29.76)   7698 (7.90)     14972 (6.34)
 of              2194 (13.16)    5326 (7.78)     8459 (7.63)     19632 (6.28)
 France          19692 (38.64)   7329 (13.67)    19016 (8.22)    13421 (8.19)
 is              21000 (10.30)   18220 (8.41)    14430 (7.47)    1442 (6.80)
 Paris           974 (50.78)     23267 (8.25)    12354 (7.13)    2281 (6.26)
.                13291 (10.04)   379 (9.25)      17737 (8.03)    14430 (7.74)

45.7 of 24576 features active per token; explained variance 82.3 %
next-token loss 4.0458 clean, 4.1161 spliced, 9.3217 without the activation: 98.7 % recovered

after the last token of the first row the model predicts " The" (13.5 %), without feature 13291 " The" (13.5 %)

feature 13291 is most active on the last token of
   France  is  Paris . 10.04
```

The report has the same parts as before. The line of `<|endoftext|>` is empty because the
example leaves the first token out. Here the strongest feature of the last token hardly
matters: without it, the model predicts the same word with the same probability.

[Neuronpedia](https://www.neuronpedia.org/gpt2-small/8-res-jb), a website about published
dictionaries, has a page for each of these features. It shows texts in which the feature is
strong, and labels that language models wrote after reading such texts. Shortened or
paraphrased, they are:

| Feature | Strongest at | Label |
| --- | --- | --- |
| [6069](https://www.neuronpedia.org/gpt2-small/8-res-jb/6069) | `The` | The word "the" |
| [1442](https://www.neuronpedia.org/gpt2-small/8-res-jb/1442) | `capital` | Capital cities |
| [2194](https://www.neuronpedia.org/gpt2-small/8-res-jb/2194) | `of` | Governments |
| [19692](https://www.neuronpedia.org/gpt2-small/8-res-jb/19692) | `France` | The country France |
| [974](https://www.neuronpedia.org/gpt2-small/8-res-jb/974) | `Paris` | The city of Paris |
| [13291](https://www.neuronpedia.org/gpt2-small/8-res-jb/13291) | `.` | The punctuation that ends a sentence |

The second feature at `capital`, 12080, is labeled as capital in the financial sense. Do not
trust a label alone: features 6069 and 13291 each have a second one that does not fit what
you see here.

### Two settings that the files do not state

**Were the activations centered?** TransformerLens, the library that ran GPT-2 when this
dictionary was trained, can subtract the average over the channels from everything that the
model writes to its residual stream.
GPT-2's predictions stay the same, because each LayerNorm subtracts that average anyway. The
dictionary, however, sees other numbers. Without `--center-channels`, the program stops with
an error that names the setting and says: "Set the option to `true` for a model with
LayerNorm (GPT-2, Pythia)". The
[list of dictionaries in SAELens](https://github.com/decoderesearch/SAELens/blob/a8a5e60999d8bb702c5d4b6aa4c32ae12330b356/sae_lens/pretrained_saes.yaml)
confirms it for this one, under `gpt2-small-res-jb`.

With the wrong answer, `false`, the same sentence gives nonsense: 902.6 active features per
token instead of 45.7, and an explained variance of -3596.8 %. The recovered loss is still
92.8 %, so it alone would not have shown the mistake.

**Did the texts begin with a special token?** Here they did, according to Neuronpedia's
settings for this dictionary. GPT-2's tokenizer does not add that token, so write
`<|endoftext|>` at the start. Without it, the example leaves out `The` as the first token
instead. On the six tokens that both runs measure, 62.0 features are then active per token
instead of 52.0, and the explained variance is 74.1 % instead of 79.3 %. (The program prints
62.0 and 74.1 %. We computed the other two values in PyTorch.)

### Does it compute what the publisher computed?

**The features agree** wherever we could check them. Neuronpedia stores the values of a
feature in excerpts of 17 tokens. A value depends on all the text before it, and most
excerpts leave out the beginning of their text. We took the 305 excerpts of features 974,
19692, 1442, 13291, and 6069 in which the feature is active. A separate PyTorch program
computed all of them, and the example program those 23 for which PyTorch agreed with the
website:

- Five excerpts start with the begin token. In all five, the program prints Neuronpedia's
  value, rounded to two decimals. For feature 974, for example, it prints 14.79, and the
  website has 14.7878.
- 18 more agree as closely if their text starts at a begin token further inside the excerpt
  or directly before it.
- For the other 282, neither start gives the same values in PyTorch: one is off by 0.003, the
  rest by about 0.01 or more. That is what you would expect if there was earlier text, but it
  is no check.

Some of the 23 repeat the same text, so they are 19 different checks. Of these, 13 belong to
feature 6069, and none to feature 1442.

**The explained variance differs, probably because it is another measure.** The
[publisher's table](https://www.lesswrong.com/posts/f9EgfLSurAiqRJySD/open-source-sparse-autoencoders-for-all-residual-stream)
reports 92.57 % for this dictionary. This library divides the squared error by the variance
around the average activation. The publisher's
[training code of January 2024](https://github.com/decoderesearch/SAELens/blob/98e4f1bb416b33d49bef1acc676cc3b1e9ed6441/sae_training/train_sae_on_language_model.py#L170-L172)
divided it by the squared activation itself. That number is larger, so the same error looks
smaller:

| Text, without its first token | Divided by the variance | Divided by the squared activation |
| --- | --- | --- |
| The sentence above, 7 tokens | 82.3 % | 94.9 % |
| The beginning of [Why this library?](./motivation.md) on January 1, 2027, 127 tokens | 81.4 % | 91.1 % |

The library prints the first column. We computed both with a separate PyTorch program.

It is not certain that this explains the whole difference. Below the table,
[a reader](https://www.lesswrong.com/posts/f9EgfLSurAiqRJySD/open-source-sparse-autoencoders-for-all-residual-stream?commentId=Sh9uHckdTPTfWyrvC)
pointed out the missing average and measured less explained variance for two other layers. The
[publisher agreed](https://www.lesswrong.com/posts/f9EgfLSurAiqRJySD/open-source-sparse-autoencoders-for-all-residual-stream?commentId=6koBKdqsuinr4Aszs)
that the average was missing, but found similar values after correcting it. So before you
compare two explained variances, find out what each one divides by, and on which text it was
measured.

### In your own code

One call loads the files, and another finds the activation that they name:

```rust
# use burn::tensor::backend::Backend;
use transformers::{
    CausalLmInput, ForwardOptions, Result, TokenMask,
    dictionary::load::{self, DictionaryLoadOptions},
    intervention::Hooks,
    models::gpt2::Gpt2ForCausalLm,
};

/// Prints the ten strongest features of the last token, for one text without padding.
fn features_of<B: Backend>(
    model: &Gpt2ForCausalLm<B>,
    input: CausalLmInput<B>,
    dictionary: &str,
    device: &B::Device,
) -> Result<()> {
    // The files of this dictionary do not say that it was trained on centered activations.
    let options = DictionaryLoadOptions {
        center_channels: Some(true),
        ..DictionaryLoadOptions::default()
    };
    let published = load::dictionary::<B>(dictionary, &options, device)?;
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

For the model, dictionary, and sentence above, this prints:

```text
trained on Some("gpt2-small")
feature 13291: 10.04
feature 379: 9.25
feature 17737: 8.03
feature 14430: 7.74
feature 5666: 6.68
feature 4058: 6.55
feature 8628: 6.05
feature 4805: 5.50
feature 6863: 4.85
feature 4038: 4.66
```

`AutoCausalLm` does not load GPT-2, so [load it with its own type](./checkpoints/index.md#gpt-2-and-pythia).
For a dictionary of another family, take an `&AutoCausalLm<B>` instead. The rest of the
function stays the same, except for the setting.

A folder of circuit-tracer can hold one transcoder for each layer, and `load::dictionary`
refuses it. For one layer of such a folder, use `load::circuit_tracer`, or give the example
program the number of the layer, for example `--layer 5`. Cross-layer transcoders, which
write into several layers, have loaders of their own. The example program cannot read them.

> **One published dictionary has been run with this library:** the one on this page, on the
> CPU. Files of Gemma Scope, `sparsify`, Llama Scope, and circuit-tracer have not. For those
> formats, the loaders agree with a second implementation on small random dictionaries.
> Before you rely on a result, compare a few feature values or the explained variance with
> those of the publisher.

- **Use the exact model that the dictionary was trained on.** `published.model` holds its
  name, if the files state it, but the library cannot check yours. The chat version of a base
  model is another model.
- **Leave out padding and, in most cases, the first token.** In many models the first token's
  activation is far larger than all others and would dominate every average.

The [dictionary guide](https://github.com/NoahIsCool/burn-transformers/blob/main/DICTIONARIES.md)
is the complete reference: activation names for every model family, file formats, settings
that some files leave out, transcoders across all layers, and memory use.
