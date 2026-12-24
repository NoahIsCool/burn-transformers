# Specifications

`DecoderSpec` describes a causal model and `Seq2SeqSpec` an encoder-decoder. Both
are plain data. You write them as Rust values, store them as JSON, and turn them
into a model on any backend.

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

**Mixer**: how tokens exchange information.

| `MixerSpec` | Mechanism |
| --- | --- |
| `Attention` | Multi-head, grouped-query, or multi-query attention, depending on `key_value_heads` |
| `SlidingAttention` | The same, limited to the most recent tokens |
| `AttentionWithOptions` | All attention options: local chunks, score caps, attention sinks, biases, gates |
| `Mla` | Multi-head latent attention, as in DeepSeek |
| `DifferentialAttention` | The difference of two attention patterns |
| `DeltaNet` | Gated DeltaNet, a linear-attention recurrence |
| `Mamba2` | A Mamba-2 state-space layer |

**Positions**: `Rope` (with every common scaling rule), `T5RelativeBias`, or `None`.

**Feed-forward**: `Dense` (gated, like SwiGLU), `Ungated`, `ClampedSwiGlu`,
`MixtureOfExperts`, `ClampedMixtureOfExperts`, or `None`.

**Normalization**: `Rms` or `Layer`, placed before (`Pre`), after (`Post`), or on
both sides (`Sandwich`) of each sublayer.

The [API reference](https://noahiscool.github.io/burn-transformers/api/transformers/architecture/index.html)
describes every field.

## Save and load

A spec implements Serde's traits, so any Serde format can store it. With
`serde_json` among your dependencies, saving a model and rebuilding it takes a few
lines:

```rust,ignore
{{#include ../../../examples/guide/model.rs:records}}
```

Keep the spec next to the weights. A record without its architecture cannot be
loaded.

## When a spec is invalid

A spec is checked before anything is allocated. The error names the field, such as
`layers[3].mixer.attention.options.attention_sinks`. A combination the library
cannot run, such as a Mamba-2 block in a bidirectional encoder, is an error and
never a silent approximation.

If the menu does not have what you need, write a
[custom module](./custom-modules.md).
