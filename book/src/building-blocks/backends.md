# Backends and features

A Burn *backend* decides where tensors live and how they are computed. Library
code is generic over the backend `B` ([what `B` means](../getting-started.md#what-b-means));
your program picks one, usually with a type alias:

```rust
use burn::backend::{Autodiff, Flex};

/// CPU, 32-bit floats and integers.
type Cpu = Flex<f32, i32>;
/// The same backend with gradient tracking, for training.
type CpuTraining = Autodiff<Cpu>;
# fn main() {}
```

| Backend | Cargo feature | Type | Status |
| --- | --- | --- | --- |
| CPU | `flex` (default) | `Flex<f32, i32>` | The reference for all ordinary tests |
| Apple GPU | `metal` | `burn::backend::Metal` | Used for most recorded GPU results |
| NVIDIA GPU | `cuda` | `burn::backend::Cuda` | [First recorded runs](#nvidia-gpus); no checkpoint supported |
| AMD GPU | `rocm` | `burn::backend::Rocm` | Compiles; never run |

There is also a `cpu` feature for Burn's CubeCL CPU backend. It exists for
testing, and with Burn 0.21 it computes some models incorrectly. Use `flex`.

## NVIDIA GPUs

- **Install a CUDA toolkit.** The driver alone is not enough. Kernels are compiled while
  your program runs, with the headers in `$CUDA_PATH/include` (by default
  `/usr/local/cuda/include`).
- **BF16 weights need an Ampere GPU or newer** (compute capability 8.0). Load F32 or F16
  on older ones.
- **F32 is less exact on Ampere and newer.** Burn 0.21 rounds the inputs of F32 matrix
  products to 11 significant bits there. In the recorded runs, logits were off by up to
  0.27, against less than 0.0002 on a V100. Where small differences matter, such as the
  effect of one attention head, use the CPU backend.
- **Results so far:** nine checkpoints were checked on an L40S, a V100, or both, last on
  January 2, 2027. All F32 checks passed, on the L40S within wider limits. FLAN-T5 small's
  passed only on the V100, because it does not accept that rounding. Two checks with 16-bit
  weights fail on the L40S. SmolLM-135M in F16 is further from the original than its test
  allows. gemma-3-4b-it in BF16 gives other logits when it reads a long text in parts than
  when it reads it at once, and the difference is larger than allowed. The
  [record](https://github.com/NoahIsCool/burn-transformers/blob/main/RELEASE_GATES.md#cuda-campaign-january-2)
  says what is known about both.
- **LoRA adapters have not passed their test.** SmolLM-135M with a
  [LoRA adapter](../fine-tuning.md#lora-adapters) ran on an RTX 3090 on December 25, 2026.
  Every generated token that was compared is right, but the logits are further from the
  original than the test allows. In BF16 and F16 the average deviation is too large, and in
  F32 the largest one, once the adapter is merged into the weights. The first excess is small
  in each type, for example 0.2011 in F32, where 0.2 is allowed. The test stops there, so later
  prompts were not judged. The
  [cause has not been examined](https://github.com/NoahIsCool/burn-transformers/blob/main/RELEASE_GATES.md#experimental-real-checkpoint-gates).
  The library has since changed how it computes attention in BF16 and F16, and the test has
  not been repeated on an NVIDIA GPU. It passes on an Intel CPU in F32, BF16, and F16, and
  on Metal in F32 and F16.

## Choosing features

These dependencies run checkpoints on an Apple GPU. Name the backend for both crates,
and add `flex` or `autodiff` to the lists if you also want the CPU or training:

```toml
[dependencies.burn]
version = "=0.21.0"
default-features = false
features = ["std", "metal"]

[dependencies.burn-transformers]
git = "https://github.com/NoahIsCool/burn-transformers"
rev = "<commit>"
default-features = false
features = ["std", "metal", "tokenizers"]
```

| Feature | Adds |
| --- | --- |
| `std`, `flex` | The defaults |
| `autodiff` | Training |
| `train` | Burn's `Learner` (includes `autodiff`) |
| `tokenizers` | Tokenizing text, with a local `tokenizer.json` or the tokenizer in a GGUF file |
| `chat-templates` | Rendering a checkpoint's chat template (includes `tokenizers`) |

The [README](https://github.com/NoahIsCool/burn-transformers/blob/main/README.md#build-features)
has the complete list.

## Devices and seeds

`Default::default()` gives a backend's default device. Pass the same device to the
model and its inputs. For repeatable random weights, seed the backend before
creating the model:

```rust
use burn::tensor::backend::Backend; // the trait that provides `seed`

# fn seed<B: Backend>() {
let device = Default::default();
B::seed(&device, 1);
# }
```

The same seed gives different numbers on different backends.

The CPU backend has one random generator for the whole program, and `cargo test` runs
tests in parallel. Two tests that create weights at the same time therefore take numbers
from the same sequence, and a fixed seed no longer gives fixed weights. If a test needs
the same weights in every run, let each test that draws hold a lock until it ends, as in
[`guide_tests.rs`](https://github.com/NoahIsCool/burn-transformers/blob/main/examples/guide/guide_tests.rs).

Burn draws most weights when they are first used, not when the model is created.
Anything random in between changes them. To draw them all at once, call
`model.num_params()` right after you create the model: counting the weights reads
every one of them. The method comes from the trait `burn::module::Module`.

A copy made before that draws its own weights. To give two variants the same start, call
`num_params()` first and `clone()` after it.

Running the model once is not enough, because a layer of experts uses only the
experts that it picks. [`init_with`](./initialization.md) leaves a few weights for
later too, such as the convolutions of DeltaNet and Mamba-2.

## GPU habits

A GPU runs behind your program. Reading a value back (`into_scalar`, `into_data`,
printing a tensor) makes the program wait for it. Compute on the device as long
as you can and read back one small result at the end.

**Take care when your own layer adds a dimension.** Use the library's `insert_axis`, which
is right on Flex and on Apple and NVIDIA GPUs (on AMD GPUs, nothing has been run):

```rust
use burn::tensor::{Bool, Tensor, backend::Backend};
use transformers::operations::insert_axis;

/// Sets the padding tokens of `[batch, token, channel]` states to zero.
fn clear_padding<B: Backend>(states: Tensor<B, 3>, padding: Tensor<B, 2, Bool>) -> Tensor<B, 3> {
    let shape = states.dims();
    let padding: Tensor<B, 3, Bool> = insert_axis(padding, 2); // [batch, token, 1]
    states.mask_fill(padding.expand(shape), 0.0)
}
```

The function exists because Burn's own methods can go wrong. With Burn 0.21 on a GPU,
`reshape` and `unsqueeze_dim` can give wrong numbers, without an error. It happens when they
add a dimension to a tensor whose last axis has one element and that is a view of another
tensor, such as the result of `swap_dims`, `permute`, `slice`, or `expand`. A typical case
is a single token with the channels before it. `Tensor::stack` adds a dimension to each of
its inputs and can go wrong in the same way; call `insert_axis` on each input and join the
results with `Tensor::cat`.

To split one dimension into two, put the new dimension in front first, then reshape:

```rust
use burn::tensor::{Tensor, backend::Backend};

/// `[batch, channel, token]` to `[batch, head, channel, token]`, right on Flex and on those GPUs.
fn split_heads<B: Backend>(x: Tensor<B, 3>, heads: usize) -> Tensor<B, 4> {
    let [batch, channels, tokens] = x.dims();
    x.unsqueeze::<4>().reshape([batch, heads, channels / heads, tokens])
}
```

On NVIDIA and AMD GPUs, it can also happen to a tensor that you just made or computed, if you
add one dimension at its end and then, in a second step, another one anywhere but in front.
An example is `x.unsqueeze_dim::<3>(2).unsqueeze_dim::<4>(3)`. Two calls of `insert_axis` are
right there, and so is `x.unsqueeze::<4>().reshape([rows, columns, 1, 1])`.

The library's own layers take these routes where they need them, and Burn 0.22 no longer
has the problem. To check a layer of yours, compare its output on the GPU with the CPU,
for one token as well.
