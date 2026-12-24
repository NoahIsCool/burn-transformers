# Staged execution

A hook changes something inside a run. *Stages* let you stop the run itself, hold
the complete state, and continue however you like.

```text
embed(input) ─► run_layers(state, 0..k) ─► your code ─► run_layers(state, k..n) ─► normalize ─► head
```

```rust
# use burn::tensor::backend::Backend;
use transformers::{CausalLmInput, Result, architecture::StagedModel, experiment::HiddenState};

/// Continues the corrupted run from the clean run's state after `split` blocks.
fn resume_from<B: Backend, M: StagedModel<B>>(
    model: &M,
    clean: CausalLmInput<B>,
    corrupted: CausalLmInput<B>,
    split: usize,
) -> Result<HiddenState<B>> {
    let donor = model.run_layers(model.embed(clean)?, 0..split)?;
    let mut state = model.run_layers(model.embed(corrupted)?, 0..split)?;
    state.hidden = donor.hidden;
    let state = model.run_layers(state, split..model.num_layers())?;
    model.normalize(state)
}
```

`HiddenState` holds the residual stream in `hidden` (`[batch, token, channel]`) and
everything else the next block needs in `context`: positions, padding, and
attention settings. It also knows which block comes next, so running blocks out of
order is an error.

## When to use which

| You want to | Use |
| --- | --- |
| Read or change a tensor inside a block | Hooks |
| Change one position between two blocks | Either |
| Use only the first few blocks | Stages |
| Put your own head on the model | Stages |
| Change attention for some blocks | Stages, through the context |
| Reuse one prefix for many continuations | Stages; run the prefix once |

Both can be combined: every stage has a `_with_hooks` variant. Each call is its own
hook scope, so give each one its own `Hooks`.

## A model with a different head

This classifier uses the first two blocks of any causal model:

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

Skipping `normalize` is allowed too. Running further blocks after it is not.
