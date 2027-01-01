# Initialization

Random starting weights decide how fast a transformer learns, and sometimes
whether it learns. Burn's defaults suit many networks, but not a language model that
reuses its embedding as the output layer (`tie_word_embeddings: true`). Its first
logits are so large that the loss starts near 250 instead of about 6, measured with
width 256 and 512 tokens in the vocabulary.

`InitPolicy` states the distribution explicitly. For a model built from a spec,
use the matching policy:

```rust
# use burn::tensor::backend::Backend;
# use transformers::{Result, architecture::DecoderSpec, models::custom::ModularCausalLm};
# fn init<B: Backend>(spec: DecoderSpec, device: &B::Device) -> Result<ModularCausalLm<B>> {
let policy = spec.scaled_init_policy(0.02);
let model = ModularCausalLm::<B>::init_with(spec, &policy, device)?;
# Ok(model)
# }
```

This draws embeddings and projections from a normal distribution with standard
deviation 0.02. The projections that write to the residual stream are divided by
\\( \sqrt{2L} \\) for \\( L \\) blocks, as in GPT-2, so that deep stacks do not
start with a huge sum.

## For your own modules

Name the projections that write to the residual stream, and add exceptions:

```rust
# use burn::{module::Module, tensor::backend::Backend};
use transformers::initialization::{InitPolicy, ParameterInit};

# fn apply<B: Backend, M: Module<B>>(model: M, layers: usize) -> transformers::Result<M> {
let policy = InitPolicy::normal(0.02)
    .with_depth_scaling(layers, ["o_proj", "down_proj"])
    .with_override("final_norm", ParameterInit::Ones);
let (model, report) = policy.apply(model)?;
# let _ = report;
# Ok(model)
# }
```

- **Check the report.** A name that matches nothing is an error, but a name that only
  some blocks use is not. `report` lists every parameter and what happened to it. Every
  projection that writes to the residual stream should have the role
  `ResidualProjection`.
- **An override covers everything below its path.** For Burn's `LayerNorm`, name only
  the scale, `final_norm.gamma`; otherwise the bias becomes one too.

Two habits make comparisons fair: seed the backend first with `B::seed(&device, 1)`,
and give every candidate the same policy.
