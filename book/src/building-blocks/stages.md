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

The stages end at `normalize`; the head is yours to add. For the model's own logits,
hand the state back to a full pass and let the model do its last steps. This works
for every causal model:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::{
#     CausalLmInput, CausalLmOutput, ForwardOptions, Result,
#     architecture::{HookedModel, StagedModel}, experiment::HiddenState, intervention::Hooks,
# };
/// Logits for a state that has passed every block but not `normalize`.
fn logits<B: Backend, M>(
    model: &M,
    input: CausalLmInput<B>,
    state: HiddenState<B>,
) -> Result<Tensor<B, 3>>
where
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>> + StagedModel<B>,
{
    let last = model.layer(model.num_layers() - 1).residual_post();
    let mut hooks = Hooks::new();
    hooks.replace(last, state.hidden);
    let output = model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
    Ok(output.logits)
}
```

`input` is the prompt that the state belongs to. The extra pass costs as much as a
normal one, so it saves nothing when many runs share their first blocks. If you know
the model's type, you can apply its output matrix to the normalized state instead:

- For most models that is `lm_head`: `operations::linear(state.hidden, head)?`. When
  `lm_head` is `None`, it is the transposed embedding.
- GPT-2 has `model.project(state.hidden)` for it, and GPT-NeoX has
  `model.readout(state.hidden)`.
- Gemma 2, Muse Glimmer, and models with a `final_logit_softcap` change the result once
  more. Use the function above for them.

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

Skipping `normalize` is allowed too. Running further blocks after it is not. In GPT-2
and GPT-NeoX, `normalize` accepts only a state that has passed the last block, so
leave that line out for them.
