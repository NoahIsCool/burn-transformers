# Getting started

You need [Rust](https://rustup.rs) 1.92 or newer. The default backend runs on
the CPU and needs no other software.

## See it run

Clone the repository and run the guide, which the next chapters explain:

```sh
git clone https://github.com/NoahIsCool/burn-transformers
cd burn-transformers
cargo run --release --locked --features autodiff --example guide
```

The first build compiles Burn and takes a few minutes. The program itself trains
a transformer, inspects it, and generates with it in well under a minute.
Always pass `--release`: unoptimized tensor code is many times slower.

## Start your own project

The package is not on crates.io, so depend on the repository and pin a commit:

```toml
[dependencies]
burn = { version = "=0.21.0", default-features = false, features = ["std", "flex"] }
burn-transformers = { git = "https://github.com/NoahIsCool/burn-transformers", rev = "<commit>" }
```

Replace `<commit>` with a commit hash from `main`. Two details matter:

- **Pin Burn to `=0.21.0`.** The library's types contain Burn's types, so both
  crates must use the same version.
- **Turn off Burn's default features.** On GPU backends they enable kernel
  fusion, which changes the backend types.

When you move to a newer commit,
[MIGRATION.md](https://github.com/NoahIsCool/burn-transformers/blob/main/MIGRATION.md) lists
what changed.

## A first experiment

This program builds an untrained two-block model, runs it once, and records the
residual stream between the blocks. Put it in `src/main.rs`:

```rust
use burn::{
    backend::Flex,
    tensor::{Tensor, TensorData},
};
use transformers::{
    CausalLmInput, ForwardOptions, Result,
    architecture::{
        AttentionSpec, DecoderLayerSpec, DecoderSpec, FeedForwardSpec, MixerSpec, NormPlacement,
        NormalizationSpec, PositionEncodingSpec, ResidualTopology, RopeScaling,
    },
    intervention::{Hooks, Layer},
    models::custom::ModularCausalLm,
};

/// The CPU backend: 32-bit floats, 32-bit integers.
type B = Flex<f32, i32>;

fn main() -> Result<()> {
    let device = Default::default();
    let model = ModularCausalLm::<B>::init(two_blocks(), &device)?;

    // One sequence of four token IDs, [batch, token].
    let input = CausalLmInput {
        token_ids: Tensor::from_data(TensorData::from([[3_i32, 1, 4, 1]]), &device),
        token_mask: None,
        position_ids: None,
    };

    let mut hooks = Hooks::new();
    let residual = hooks.capture(Layer::decoder(0).residual_post());
    let output = model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;

    println!("logits   {:?}", output.logits.dims()); // [1, 1, 32]
    println!("residual {:?}", hooks.get(&residual)?.dims()); // [1, 4, 16]
    Ok(())
}

/// Two attention-only blocks of width 16 for a vocabulary of 32 tokens.
fn two_blocks() -> DecoderSpec {
    let norm = NormalizationSpec::Rms { epsilon: 1e-6, zero_centered: false };
    let block = DecoderLayerSpec {
        mixer: MixerSpec::Attention(AttentionSpec {
            query_heads: 2,
            key_value_heads: 2,
            head_dim: 8,
            query_key_norm: false,
            output_gate: false,
            position: PositionEncodingSpec::Rope {
                theta: 10_000.0,
                rotary_dim: 8,
                scaling: RopeScaling::None,
            },
        }),
        feed_forward: FeedForwardSpec::None,
        mixer_norm: norm,
        feed_forward_norm: norm,
        norm_placement: NormPlacement::Pre,
        residual: ResidualTopology::Add,
    };
    DecoderSpec {
        vocabulary_size: 32,
        hidden_size: 16,
        layers: vec![block; 2],
        final_norm: norm,
        tie_word_embeddings: false,
        max_position_embeddings: 64,
        embedding_scale: None,
        final_logit_softcap: None,
    }
}
```

The logits have length one along the token axis because the model returns only
the last position unless you ask for more
([Inputs, masks, and outputs](./building-blocks/inputs.md)). The residual stream
keeps all four tokens.

<details>
<summary>What is the residual stream?</summary>

A transformer block does not replace its input; it adds to it. The vector that
starts as a token's embedding passes through every block, and each attention or
feed-forward layer adds its output to it. That running sum is the *residual
stream*. Because every layer reads from it and writes to it, it is the natural
place to look at what the model knows so far.

</details>

## What `B` means

`B` stands for the *backend*, the code that runs tensor operations. `Flex<f32, i32>`
is one that runs on the CPU. `Tensor<B, 3>` is a tensor on that backend with three
axes, and `Tensor<B, 2, Int>` holds integers. Functions in this book take
`B: Backend` as a parameter, so they work on every backend.

The [Burn Book](https://burn.dev/books/burn/) teaches a newer version of Burn that
dropped this parameter. Its ideas carry over, and its code translates like this:

| Burn Book (0.22) | Here (0.21) |
| --- | --- |
| `Tensor<2>` | `Tensor<B, 2>` |
| `struct Probe { linear: Linear }` | `struct Probe<B: Backend> { linear: Linear<B> }` |
| `let device = Device::flex();` | `type B = Flex<f32, i32>;` and `let device = Default::default();` |
| `device.autodiff()` turns on gradients | `Autodiff<B>` is the same backend with gradients |

For exact signatures, use the
[Burn 0.21 reference](https://docs.rs/burn/0.21.0/burn/).

## Where to go next

- [Basic workflow](./basic-workflow/index.md): the same tools on a trained model.
- [Examples](./examples.md): programs to copy from.
- [Backends and features](./building-blocks/backends.md): run on a GPU.
