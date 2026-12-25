# Why this library?

Most transformer libraries are built to run models. This one is built to take
them apart. Three choices follow from that.

**Experiments are written against traits, not models.** A model that implements
`HookedModel` lists its activation points and runs with your hooks attached. The
same function works on a custom model, a Llama-family checkpoint, or whatever
`AutoCausalLm` finds in a directory.

**Architectures are data.** A `DecoderSpec` describes every block: attention,
latent attention, a state-space mixer, or no feed-forward layer at all. You can
save it as JSON, change one field, and train the variant under identical
conditions.

**It is ordinary Burn.** Models are Burn `Module`s. Optimizers, records,
autodiff, and the choice of CPU or GPU backend work as they do in any other Burn
project, and there is no separate trainer to learn.

It is also strict. A checkpoint tensor that is missing, unexpected, or of the
wrong shape is an error, and so is a hook on an activation the model would never
compute. An experiment that silently did nothing is worse than one that failed.

## When to use something else

| If you want | Consider |
| --- | --- |
| The largest set of interpretability tools and models, in Python | [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) or [nnsight](https://github.com/ndif-team/nnsight) |
| Interpretability in Rust on RWKV or diffusion models, or with published transcoders that were already tried on real models | [candle-mi](https://github.com/mi-for-the-rust-of-us/candle-mi), built on Candle. This library [loads such transcoders](./sparse-dictionaries.md#use-a-published-one) too, but none has been run with it yet |
| To serve a model to many users | A dedicated inference server; this library has no server or continuous batching |

This comparison dates from December 2026.

## What to expect

This is a research library before version 1.0, and interfaces still change
between revisions. Only two checkpoints are advertised as supported; the other
families are experimental, with their evidence recorded in the repository. See
[Supported models](./supported-models.md) for what that means.
