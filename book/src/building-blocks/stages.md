# Staged execution

A hook changes something inside a run. *Stages* let you stop the run itself, hold
the complete state, and continue however you like.

```text
embed(input) ─► run_layers(state, 0..k) ─► your code ─► run_layers(state, k..n) ─► normalize ─► head
```

```rust
# use burn::tensor::backend::Backend;
use transformers::{CausalLmInput, Result, architecture::StagedModel, experiment::HiddenState};

/// Runs `corrupted`, with one token's state after `split` blocks taken from `clean`.
fn patch_token<B: Backend, M: StagedModel<B>>(
    model: &M,
    clean: CausalLmInput<B>,
    corrupted: CausalLmInput<B>,
    split: usize,
    token: usize,
) -> Result<HiddenState<B>> {
    let donor = model.run_layers(model.embed(clean)?, 0..split)?;
    let mut state = model.run_layers(model.embed(corrupted)?, 0..split)?;
    let [batch, _, channels] = state.hidden.dims();
    let place = [0..batch, token..token + 1, 0..channels];
    let vector = donor.hidden.slice(place.clone());
    state.hidden = state.hidden.slice_assign(place, vector);
    model.run_layers(state, split..model.num_layers())
}
```

Replace only a part of `state.hidden`, as here. If you replace all of it, nothing of
the corrupted run is left, and every `split` gives the clean run's result.

`HiddenState` holds the residual stream in `hidden` (`[batch, token, channel]`) and
everything else the next block needs in `context`: positions, padding, and
attention settings. It also knows which block comes next, so running blocks out of
order is an error.

For a model that you write yourself, [add these stages](./custom-modules.md#its-stages).

## Getting logits

The stages end at `normalize`; the head is yours to add. For the model's own head, ask the
model for its [readout](./weights.md#logits-from-any-state). It works the same way in every
causal family:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::{
#     Result,
#     architecture::{ModelWeights, StagedModel}, experiment::HiddenState,
# };
/// Logits `[batch, token, vocabulary]` for a state that `normalize` has not seen yet.
fn logits<B: Backend, M>(model: &M, state: HiddenState<B>) -> Result<Tensor<B, 3>>
where
    M: StagedModel<B> + ModelWeights<B>,
{
    let state = model.normalize(state)?;
    model.readout()?.unembed(state.hidden)
}
```

After all blocks, these are the model's own logits. After fewer, they are what the model
would predict if it stopped there, which is the idea of the
[logit lens](../checkpoints/logit-lens.md). `readout()?.logit_lens(state.hidden)` does both
steps in one call.

The readout includes what some families do after the matrix product, such as the soft cap of
Gemma 2 and Muse Glimmer. It computes logits for every token that you give it. After a long
prompt, pass only the tokens you need, such as `state.hidden.slice_dim(1, last..last + 1)`.

A model of your own has a readout if it implements `ModelWeights`. Without it, hand the
state back to a full pass as the
[logit lens example](../checkpoints/logit-lens.md#the-same-with-hooks-alone) does.

## When to use which

| You want to | Use |
| --- | --- |
| Read or change a tensor inside a block | Hooks |
| Change one position between two blocks | Either |
| Use only the first few blocks | Stages |
| Put your own head on the model | Stages |
| Change attention for some blocks | Stages, through the context (not in GPT-2 or GPT-NeoX) |
| Try many changes after the same first blocks | Stages; run those blocks once |

Both can be combined: every stage has a `_with_hooks` variant. Each call is its own
hook scope, so give each one its own `Hooks`.

## A model with a different head

This classifier uses the first two blocks of a causal model:

```rust
# use burn::{nn::Linear, tensor::{Tensor, backend::Backend}};
# use transformers::{CausalLmInput, Result, architecture::StagedModel};
/// Class logits `[batch, class]` for an unpadded batch.
fn classify<B: Backend, M: StagedModel<B>>(
    model: &M,
    head: &Linear<B>,
    input: CausalLmInput<B>,
) -> Result<Tensor<B, 2>> {
    let state = model.run_layers(model.embed(input)?, 0..2)?;
    let state = model.normalize(state)?;
    let pooled = state.hidden.mean_dim(1).squeeze_dim::<2>(1);
    Ok(head.forward(pooled))
}
```

You may normalize after any number of blocks, in every family, or skip `normalize`
altogether. Running further blocks after it is an error.
