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
| Apple GPU | `metal` | `burn::backend::Metal` | Used for the recorded GPU results |
| NVIDIA GPU | `cuda` | `burn::backend::Cuda` | Compiles; no checkpoint validated |
| AMD GPU | `rocm` | `burn::backend::Rocm` | Compiles; no checkpoint validated |

There is also a `cpu` feature for Burn's CubeCL CPU backend. It exists for
testing, and with Burn 0.21 it computes some models incorrectly. Use `flex`.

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
| `tokenizers` | Reading a local `tokenizer.json` |
| `chat-templates` | Rendering a checkpoint's chat template (includes `tokenizers`) |

The [README](https://github.com/NoahIsCool/burn-transformers/blob/main/README.md#build-features)
has the complete list.

## Devices and seeds

`Default::default()` gives a backend's default device. Pass the same device to the
model and its inputs. For repeatable random weights, seed the backend before
creating the model:

```rust
# use burn::tensor::backend::Backend;
# fn seed<B: Backend>() {
let device: B::Device = Default::default();
B::seed(&device, 1);
# }
```

The same seed gives different numbers on different backends.

Burn draws most weights when they are first used, not when the model is created. Run
the model once before you seed again, create another model, or draw other random
numbers. A model built with [`init_with`](./initialization.md) draws all its weights
at once.

## GPU habits

A GPU runs behind your program. Reading a value back (`into_scalar`, `into_data`,
printing a tensor) makes the program wait for it. Compute on the device as long
as you can and read back one small result at the end.
