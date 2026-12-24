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

To copy only one part, name its path in both models, as in
`.copy_prefix("layers.0.mixer", "layers.0.mixer")`. For T5,
`.copy_prefix("encoder", "encoder")` copies the encoder.

- **Paths are module paths**, such as `layers.0.mixer`. List a model's paths with
  `transfer::parameters(&model)`.
- **A changed shape is an error by default.** With `Reinitialize`, such a parameter
  keeps the variant's own starting weights. A changed dtype is always an error.
- **Only shapes are compared.** Another head count with the same total width changes no
  shape, so everything is copied, and each new head gets a part of an old one. Add
  `.keep_initialized("layers.0.mixer")` to start that block's mixer fresh.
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
