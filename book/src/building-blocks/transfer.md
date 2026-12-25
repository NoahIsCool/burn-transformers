# Weight transfer

Suppose you have a trained model and want a variant: fewer blocks, another head
count, an extra layer. `TransferPlan` copies the weights that still fit and tells
you exactly which did not.

```rust
# use burn::{module::Module, tensor::backend::Backend};
# use transformers::Result;
use transformers::transfer::{ShapeChangePolicy, TransferPlan};

# fn transfer<B: Backend, S: Module<B>, T: Module<B>>(trained: S, variant: T) -> Result<T> {
let (variant, report) = TransferPlan::new()
    .copy_matching() // every parameter whose path exists in both models
    .on_shape_change(ShapeChangePolicy::Reinitialize)
    .apply(&trained, &variant)?;
# let _ = report;
# Ok(variant)
# }
```

To copy only one part, name its path in the trained model and then in the variant, as
in `.copy_prefix("layers.0.mixer", "layers.0.mixer")`. T5's encoder needs two such
lines: `.copy_prefix("shared", "shared")` for the token embeddings and
`.copy_prefix("encoder", "encoder")` for everything else.

- **Paths are module paths**, such as `layers.0.mixer`. List a model's paths with
  `transfer::parameters(&model)`.
- **A changed shape is an error by default.** With `Reinitialize`, such a parameter
  keeps the variant's own starting weights. A changed dtype is always an error.
- **Blocks are matched by their number.** `copy_matching` is right when the variant
  gains or loses blocks at the end. If you insert or remove a block elsewhere, use one
  `copy_prefix` for each part instead: `.copy_prefix("layers.1", "layers.2")` copies
  trained block 1 into block 2 of the variant.
- **Only shapes are compared.** Another head count with the same total width usually
  changes no shape, so everything is copied, but the new heads split or join the old
  ones. Add `.keep_initialized("layers.0.mixer")` to start that block's mixer fresh.
- **Nothing is changed in place.** You get a new model; the plan is checked
  completely before any copying starts.
- **The report** lists what was reused, what was new, and what was left behind.
  Print it. A transfer that quietly copied nothing looks exactly like a model that
  trains badly.

Copying one parameter to several places gives independent copies that train
separately.

## Loading only part of a checkpoint

For Qwen3.5, a recipe reads just the first blocks from disk, without building the
whole model first. The
[qwen_prefix](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/qwen_prefix.rs)
example shows it.
