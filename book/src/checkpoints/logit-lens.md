# The logit lens

A language model turns its *final* hidden state into a prediction. The
[logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)
applies the same last step to *every* block's hidden state and shows what the model
would say if it stopped there.

```sh
cargo run --release --locked --features tokenizers --example logit_lens -- models/smollm-135m
```

## One call for every model

`model.readout()?` gives you the model's last step as an object: the final normalization,
the output matrix, and whatever else the family does there. Its `logit_lens` takes a state
from between two blocks and returns logits. So one run is enough: capture the residual
stream after every block, then read each capture.

```rust
# use burn::tensor::{activation::softmax, backend::Backend};
# use transformers::{
#     CausalLmInput, ForwardOptions, Result,
#     architecture::{HookedModel, ModelWeights, StagedModel},
#     intervention::Hooks,
# };
/// For every block, the `count` most likely tokens after a single prompt without padding,
/// each with its probability.
fn lens<B, M>(model: &M, input: CausalLmInput<B>, count: usize) -> Result<Vec<Vec<(u32, f32)>>>
where
    B: Backend,
    M: HookedModel<B, Input = CausalLmInput<B>> + StagedModel<B> + ModelWeights<B>,
{
    let last = input.token_ids.dims()[1] - 1;
    let mut hooks = Hooks::new();
    let states = (0..model.num_layers())
        .map(|block| hooks.capture(model.layer(block).residual_post().token(last)))
        .collect::<Vec<_>>();
    model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;

    let readout = model.readout()?;
    states
        .iter()
        .map(|state| {
            let logits = readout.logit_lens(hooks.get(state)?)?; // [1, 1, vocabulary]
            let probabilities = softmax(logits.flatten::<1>(0, 2), 0);
            let (values, ids) = probabilities.topk_with_indices(count, 0);
            let ids = ids.into_data().iter::<u32>().collect::<Vec<_>>();
            Ok(ids.into_iter().zip(values.into_data().iter::<f32>()).collect())
        })
        .collect()
}
```

Nothing here names a model family. The bounds ask for a causal model with hooks, stages,
and [readable weights](../building-blocks/weights.md), and every causal model of the library
has all three.

## The same with hooks alone

The example takes a detour that needs no access to weights. It runs the model again and
replaces the residual stream leaving the *last* block with the one from block \\( L \\). The
model then does its own final steps on it.

Full file, with imports: [`logit_lens.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/logit_lens.rs).

```rust,ignore
{{#include ../../../examples/logit_lens.rs:lens}}
```

This costs one more run for every block: 31 runs for SmolLM-135M instead of one. Use it for
a model of your own that has hooks but does not implement `ModelWeights`. On SmolLM-135M,
both functions return the same tokens and exactly the same probabilities (Flex, F32).

## What it shows

The four most likely next tokens for "The capital of France is", for some of
SmolLM-135M's 30 blocks:

```text
 block  most likely next tokens
     0  " also"         99%   " not"           0%   " going"         0%   ":"              0%
     8  " also"         86%   " a"             4%   " going"         2%   " not"           2%
    16  " also"         87%   " not"           3%   " a"             2%   " one"           1%
    24  " also"         92%   " a"             2%   " the"           2%   " Paris"         0%
    25  " Paris"        64%   " also"         15%   " France"       10%   " the"           2%
    26  " Paris"        57%   " France"       13%   " also"          8%   " a"             5%
    27  " also"         29%   " the"          17%   " a"            13%   " not"           5%
    28  " the"          26%   " a"            16%   " also"         10%   " Paris"         6%
    29  " Paris"        61%   " the"          11%   " located"       2%   " also"          2%
```

For most of the network the lens reads "also", a word that often follows "is". Then
one block, 25, brings in Paris. Block 27 pushes it down again in favor of general
words, and the last block restores it.

To find out *which part* of a block did it, split the logits with
[direct logit attribution](./logit-attribution.md).

## How far to trust it

The lens assumes that every block writes in the same "language" as the last one.
Early blocks have no reason to, so a confident 99% at block 0 says more about the
lens than about the model. Read it as a hint about *where* something changes, then
test that place with [activation patching](./patching.md) or another
[hook](../building-blocks/hooks.md).

The *tuned lens* repairs this by training a small translator for each block. The
[Tuned Lens study](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/mechanistic/tuned_lens_training/README.md)
in this repository trains them at three depths of Pythia-160M.

## Try it yourself

- Look at an earlier token. In the example's `ForwardOptions`, set
  `logits: LogitsSelection::Positions(vec![2])`, or capture `.token(2)` in the function
  `lens`. The table then shows what the model predicts after the third token.
- Ablate block 25's attention or feed-forward output. In the example, put the edit into
  `cache`, the hooks of the first run. The later runs replace the final residual stream, so
  an edit there changes nothing. Which of the two brings in Paris?

<details>
<summary>What you should find</summary>

The attention. Without it, Paris falls from 64% to 1% after block 25. Without the
feed-forward layer it keeps 45%. The last block says Paris in both cases, so later
blocks bring it in too.

</details>
