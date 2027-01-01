# Direct logit attribution

The [logit lens](./logit-lens.md) shows *when* a prediction appears. This page shows *who*
writes it: which attention heads, which neurons, and which tokens of the prompt. The
method is called *direct logit attribution*, and it needs no second prompt and no patching.

```sh
cargo run --release --locked --features tokenizers --example logit_attribution -- \
  models/smollm-135m "When Mary and John went to the store, John gave a drink to" " Mary" " John"
```

The arguments are a model of the Llama family or Gemma, a prompt, and two possible next
words, each exactly one token long. Without arguments, the example runs a tiny Gemma 2 with
random weights. That only tests the arithmetic; its parts mean nothing.

## The idea

In most models, every head and every MLP *adds* a vector to the residual stream. The last
state is therefore a sum: the embedding, plus what all of them added. The model divides this
state by one number, the divisor of the final norm, and multiplies the result by a matrix.
Once the divisor is known, both steps treat each summand on its own, so the logit is a sum too:

\\[ \text{logit} = \sum_{c} \frac{x_c \odot \gamma}{\sigma(x)} \cdot w \;+\; \text{constant} \\]

Here \\( x_c \\) is what part \\( c \\) added, \\( x \\) is the complete state,
\\( \sigma(x) \\) its divisor, \\( \gamma \\) the learned scale of the norm, and \\( w \\)
the token's column of the output matrix. The constant comes from biases, which SmolLM does
not have. (A LayerNorm also subtracts each part's mean first.)

The example asks about the *difference* between the logits of two words. That removes what
raises or lowers all words alike.

## The code

Full file, with imports: [`logit_attribution.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/logit_attribution.rs).

One run captures the parts and the divisor:

```rust,ignore
{{#include ../../../examples/logit_attribution.rs:capture}}
```

`head_output()` holds what each head adds, already in the width of the residual stream.
`OutputNorm` is a small helper of the example. Gemma and OLMo 2 normalize the sum of all
heads once more, so each head needs its share of that step. Other models skip it.

Then [`readout()`](../building-blocks/weights.md#logits-from-any-state) turns a part into
logits, with the model's own norm and output matrix:

```rust,ignore
{{#include ../../../examples/logit_attribution.rs:logits}}
```

It does this for the heads and the MLP of every block. `rows` is another helper: it drops the
batch and token axes, which have length one here, and leaves one row per part.

```rust,ignore
{{#include ../../../examples/logit_attribution.rs:parts}}
```

Some Llama-style checkpoints add a bias to the output of each attention
(`"attention_bias": true` in `config.json`). It belongs to no head, and `head_output()` leaves
it out, so the example counts it as a part of its own. SmolLM has none.

At the end, the example adds up all parts and compares them with the logits that the model
computed. It stops if the two differ by more than about a ten-thousandth of the logit.

## What it shows

```text
The model prefers " Mary" to " John" by +4.883 logits, the sum of 301 parts:
    +1.934  decoder.layers.29, MLP
    +1.623  decoder.layers.23, head 2
    +0.941  decoder.layers.26, MLP
    -0.657  decoder.layers.24, head 6
    +0.630  decoder.layers.27, MLP
    +0.510  decoder.layers.23, head 0
    +0.471  decoder.layers.28, head 1
    +0.460  decoder.layers.20, head 8

decoder.layers.23, head 2 reads this from the prompt:
    +1.988  token 9, " John" (attention 0.47)
    -0.553  token 1, " Mary" (attention 0.10)
    +0.191  token 3, " John" (attention 0.05)
    -0.019  token 12, " drink" (attention 0.01)
    +0.009  token 10, " gave" (attention 0.01)
    +0.005  token 0, "When" (attention 0.34)
    -0.004  token 7, " store" (attention 0.00)
    +0.003  token 2, " and" (attention 0.00)

decoder.layers.29, MLP consists of these neurons:
    +0.784  neuron 1187 (value -49.32)
    +0.777  neuron 668 (value -30.53)
    -0.317  neuron 336 (value -49.47)
    +0.284  neuron 1521 (value 19.60)
    +0.220  neuron 976 (value -10.22)
    +0.215  neuron 1109 (value 28.36)
    -0.203  neuron 1394 (value -16.23)
    -0.193  neuron 1225 (value 14.58)
With a value of this sign, the first of them promotes " preserv", " glo", " theolog", "adays", " neighb" in any prompt.
```

SmolLM-135M has 30 blocks with nine heads each. With 30 MLPs and the embedding, that makes
301 parts. Only the eight largest are printed, and the small ones matter together: these
eight alone add up to more than 4.883.

**One head stands out.** Head 2 of block 23 adds 1.623 of the 4.883. Its second table says
where that comes from: it pays 47% of its attention to the second `" John"` and, by reading
it, moves the model away from that name. The head
[lowers the name it reads](../building-blocks/weights.md#what-does-a-head-do-with-a-token).
Swap the names in the prompt, and the same head is the largest part again, now against `" Mary"`.

[Activation patching](./patching.md#try-it-yourself) finds the same head in another way:
patched alone, it brings back 0.71 of the answer.

**The neurons say less.** The MLP of the last block is the largest single part, and two of its
1,536 neurons add most of it. But the tokens that the stronger one promotes have nothing to do
with this prompt. A neuron's output vector need not be a readable list of words.

## How far to trust it

- **It counts direct effects only.** A head can also act through later blocks that read what
  it wrote. Here are three heads of SmolLM-135M for this prompt. *Removed* says how much the
  difference of 4.883 falls if you set the head's output at the last token to zero:

  | Head | Direct | Removed |
  | --- | --- | --- |
  | Block 23, head 2 | +1.623 | +2.774 |
  | Block 21, head 8 | -0.087 | +0.676 |
  | Block 24, head 6 | -0.657 | -0.662 |

  Head 8 of block 21 looks useless in the attribution and is not. To see such effects, use
  [patching](./patching.md).
- **The sum is exact only with this run's divisor.** Take it from the same run and the
  complete state. If you remove a part, the divisor changes as well, so the other parts
  would not keep their values.
- **It explains the logits before a soft cap.** Gemma 2 squeezes its logits in the last
  step, and a squeezed sum is no sum. The example applies the cap to the total before it
  compares.
- **One prompt is one observation**, as with patching. Average over many.
- **The points exist in some families only.** Single heads (`head_output()`), neurons
  (`mlp_neurons()`), and the divisor (`final_norm_scale()`) are there in the Llama family,
  Gemma, and models built from a spec. With another family, the example stops before the model
  runs.
- **Two options of a spec are not covered**, if you use the code on a model of your own. With a
  LayerNorm that has a bias and `NormPlacement::Sandwich`, the example stops with "the parts
  miss a logit". With an output gate, the split of a head by prompt tokens leaves the gate out
  and is wrong; the parts themselves are right.

## Other models: attention and MLP as a whole

You can still split the logits by block in most other families. Their attention and MLP
outputs are ordinary points, and the readout computes the divisor from the last state:

```rust
# use burn::tensor::backend::Backend;
# use transformers::{
#     CausalLmInput, ForwardOptions, Result,
#     architecture::{HookedModel, ModelWeights, StagedModel},
#     intervention::{Hooks, Stack},
# };
/// What the embedding, every attention, and every MLP add to the last token's logit of
/// `a` minus that of `b`. Takes a single prompt without padding.
fn by_branch<B, M>(
    model: &M,
    input: CausalLmInput<B>,
    [a, b]: [usize; 2],
) -> Result<Vec<(String, f32)>>
where
    B: Backend,
    M: HookedModel<B, Input = CausalLmInput<B>> + StagedModel<B> + ModelWeights<B>,
{
    let last = input.token_ids.dims()[1] - 1;
    let blocks = (0..model.num_layers()).map(|index| model.layer(index));
    let outputs = blocks.flat_map(|block| [block.attention_output(), block.mlp_output()]);
    let mut hooks = Hooks::new();
    let parts = [Stack::Decoder.embedding()]
        .into_iter()
        .chain(outputs)
        .map(|point| (point.info().name.to_string(), hooks.capture(point.token(last))))
        .collect::<Vec<_>>();
    let end = model.layer(model.num_layers() - 1).residual_post().token(last);
    let end = hooks.capture(end);
    model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;

    let readout = model.readout()?;
    let divisor = readout.divisor(hooks.get(&end)?)?; // that of the complete state
    parts
        .into_iter()
        .map(|(name, part)| {
            let logits = readout.token_logits(hooks.get(&part)?, divisor.clone(), &[a, b])?;
            let logits = logits.into_data().iter::<f32>().collect::<Vec<_>>();
            Ok((name, logits[0] - logits[1]))
        })
        .collect()
}
```

For the same prompt, [GPT-2](./index.md#gpt-2-and-pythia) prefers `" Mary"` by 2.0064. These are
its largest parts:

```text
  +1.948  decoder.layers.9.attention.output
  +0.404  decoder.layers.11.attention.output
  +0.369  decoder.layers.7.attention.output
  +0.342  decoder.layers.8.attention.output
  +0.292  decoder.layers.10.mlp.output
  -0.240  decoder.layers.10.attention.output
```

All 25 parts add up to +3.3025. The other -1.2961 come from the bias of GPT-2's last LayerNorm,
which is the same for every prompt and which `readout()?.constant_logits()` returns.

On tiny models on the CPU, these parts added up for the Llama family, Gemma, gpt-oss,
Qwen3-MoE, Qwen3.5, DeepSeek-V2 and V3, GPT-2, and GPT-NeoX. Two families need something else:

- **Muse Glimmer** normalizes each output once more *after* the point, so the parts do not add
  up. Send each one through that norm first: `model.norms(layer.attention())?.output` for an
  attention, and the same with `layer.mlp()` for an MLP. Its `forward` takes the output.
- **Nemotron-H** has one branch per block. A block has either an attention output or an MLP
  output, and asking for the other is an error.

In a model built from a spec with `NormPlacement::Post`, every block normalizes the whole
sum again. Its last state is not the sum of the parts, so neither this function nor the
example applies.

## Try it yourself

- Use other names. Does the same head lead?
- Ask for a fact: "The capital of France is", with `" Paris"` and `" London"`. Is it a head or an
  MLP that adds most, and from which word does the head read?

<details>
<summary>What you should find</summary>

With "When Anna and Mark went to the park, Mark gave a ball to" and with "When Tom and Sarah
went to the school, Sarah gave a book to", head 2 of block 23 leads again, with 2.147 of
7.639 and 3.462 of 6.783. Both times it reads mostly the name that appears twice.

For `" Paris"` against `" London"`, head 6 of block 25 adds most, 2.051 of 6.209. It pays 91% of
its attention to `" France"`. The MLP of block 27 comes next and works against Paris, with
-1.948. This fits the [logit lens](./logit-lens.md#what-it-shows), where Paris appears with
block 25 and falls back in block 27.

</details>
