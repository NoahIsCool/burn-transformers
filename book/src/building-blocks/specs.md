# Specifications

`DecoderSpec` describes a causal model and `Seq2SeqSpec` an encoder-decoder. Both
are plain data. You write them as Rust values, store them as JSON, and turn them
into a model on any backend: the first into a `ModularCausalLm`, the second into a
`ModularSeq2SeqLm`. Both types are in `models::custom`.

```rust
# use burn::tensor::backend::Backend;
# use transformers::{
#     architecture::{
#         Activation, AttentionSpec, DecoderLayerSpec, DecoderSpec, DenseFeedForwardSpec,
#         FeedForwardSpec, MixerSpec, NormPlacement, NormalizationSpec, PositionEncodingSpec,
#         ResidualTopology, RopeScaling,
#     },
#     models::custom::ModularCausalLm,
# };
#
/// A Llama-style block: grouped-query attention, rotary positions, SwiGLU.
fn llama_block() -> DecoderLayerSpec {
    let norm = NormalizationSpec::Rms { epsilon: 1e-6, zero_centered: false };
    DecoderLayerSpec {
        mixer: MixerSpec::Attention(AttentionSpec {
            query_heads: 4,
            key_value_heads: 2, // each key/value head serves two query heads
            head_dim: 16,
            query_key_norm: false,
            output_gate: false,
            position: PositionEncodingSpec::Rope {
                theta: 10_000.0,
                rotary_dim: 16,
                scaling: RopeScaling::None,
            },
        }),
        feed_forward: FeedForwardSpec::Dense(DenseFeedForwardSpec {
            intermediate_size: 128,
            activation: Activation::Silu,
            bias: false,
        }),
        mixer_norm: norm,
        feed_forward_norm: norm,
        norm_placement: NormPlacement::Pre,
        residual: ResidualTopology::Add,
    }
}

/// Four such blocks, with the second one stripped of its feed-forward layer.
fn build<B: Backend>(device: &B::Device) -> transformers::Result<ModularCausalLm<B>> {
    let mut layers = vec![llama_block(); 4];
    layers[1].feed_forward = FeedForwardSpec::None;
    let spec = DecoderSpec {
        vocabulary_size: 256,
        hidden_size: 64,
        layers,
        final_norm: NormalizationSpec::Rms { epsilon: 1e-6, zero_centered: false },
        tie_word_embeddings: true,
        max_position_embeddings: 128,
        embedding_scale: None,
        final_logit_softcap: None,
    };
    let policy = spec.scaled_init_policy(0.02);
    ModularCausalLm::init_with(spec, &policy, device)
}
```

Every block is independent. Mixing kinds of blocks in one model takes nothing
more than a different list.

## The menu

### Sequence mixers

A mixer decides how tokens exchange information. Choose it with the experiment in
mind, because [hooks](./hooks.md) see more of some mixers than of others:

| `MixerSpec` | Mechanism | Inside, hooks see |
| --- | --- | --- |
| `Attention` | Multi-head, grouped-query, or multi-query attention, depending on `key_value_heads` | What each head reads and adds, queries, keys, values, scores, patterns, and head results |
| `SlidingAttention` | The same, limited to the most recent tokens | The same |
| `AttentionWithOptions` | All attention options: local chunks, score caps, attention sinks, biases, gates | The same |
| `Mla` | Multi-head latent attention, as in DeepSeek | The same as for `Attention`, and the compressed states |
| `DifferentialAttention` | The difference of two attention patterns | The same as for `Attention`, with the scores and the pattern of both maps |
| `DeltaNet` | Gated DeltaNet, a linear-attention recurrence | What each token [writes, keeps, and reads](./points.md#inside-recurrent-layers) |
| `Mamba2` | A Mamba-2 state-space layer | The same as for `DeltaNet`, with other names for some steps |

What goes into a mixer and what comes out is visible for all of them. With `Sandwich`, what
comes out is what the block adds to the residual stream, after the second normalization.

### Everything else

**Positions**: `Rope` (with every common scaling rule), `T5RelativeBias`, or `None`.

**Feed-forward**: `Dense` (gated, like SwiGLU), `Ungated`, `ClampedSwiGlu`,
`MixtureOfExperts`, `ClampedMixtureOfExperts`, or `None`.

**Normalization**: `Rms` or `Layer`, placed before (`Pre`), after (`Post`), or on
both sides (`Sandwich`) of each sublayer.

These fields switch smaller features on. `false` and `None` leave them off:

| Field | Part of | Effect |
| --- | --- | --- |
| `query_key_norm` | `AttentionSpec` | Normalizes queries and keys before they are compared |
| `output_gate` | `AttentionSpec` | Multiplies each head's result by a gate computed from the input |
| `zero_centered` | `NormalizationSpec::Rms` | Stores the norm's scale as its difference from one, as Gemma does |
| `embedding_scale` | `DecoderSpec` | Multiplies the token embeddings |
| `final_logit_softcap` | `DecoderSpec` | `Some(c)` keeps every logit between `-c` and `c` |

`residual` must be `ResidualTopology::Add`. `Gated` is reserved, and building a model
with it is an error.

The [API reference](https://noahiscool.github.io/burn-transformers/api/transformers/architecture/index.html)
describes every field.

### Expert layers

Hooks see [inside a mixture-of-experts layer](./points.md#inside-expert-layers): every
expert's score, which experts run, and what each of them adds. In training you need no hooks
for the router. Ask for the balancing loss in the options and add it to your own. It keeps a
few experts from taking every token:

```rust
# use burn::tensor::{Tensor, backend::Backend};
# use transformers::{CausalLmInput, Result, models::custom::ModularCausalLm};
use transformers::{ForwardOptions, LogitsSelection};

/// The task's loss plus a small penalty for uneven routing.
fn balanced_loss<B: Backend>(
    model: &ModularCausalLm<B>,
    input: CausalLmInput<B>,
    task_loss: impl Fn(Tensor<B, 3>) -> Tensor<B, 1>,
) -> Result<Tensor<B, 1>> {
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        auxiliary_losses: true, // `router_logits: true` returns every expert's score
        ..ForwardOptions::default()
    };
    let output = model.forward(input, &options)?;
    let mut loss = task_loss(output.logits);
    for router in output.routers {
        if let Some(balance) = router.load_balancing_loss {
            loss = loss + balance * 0.01;
        }
    }
    Ok(loss)
}
```

`output.routers` has one entry for each expert layer.

## Save and load

A spec implements Serde's traits. Store it as JSON or TOML. Binary formats need care:
`bincode` cannot read a spec back, and MessagePack must keep the field names
(`rmp_serde::to_vec_named`), because without them some specs load with wrong values.

With `serde_json` among your dependencies, saving a model and rebuilding it takes a
few lines:

```rust,ignore
{{#include ../../../examples/guide/model.rs:records}}
```

The full file, with `init` and the imports, is
[`model.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/model.rs).
Save the training model, not the result of `valid()`
([why](../basic-workflow/generate.md#save-the-architecture-with-the-weights)).

Keep the spec next to the weights. A record without its architecture cannot be
loaded.

## When a spec is invalid

A spec is checked before anything is allocated. The error names the field, such as
`layers[3].mixer.attention.options.attention_sinks`. A combination the library
cannot run, such as a Mamba-2 block in a bidirectional encoder, is an error and
never a silent approximation.

If the menu does not have what you need, write a
[custom module](./custom-modules.md).
