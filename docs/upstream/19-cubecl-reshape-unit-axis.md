# 19. burn-std: a reshape that adds dimensions to a strided view reads the wrong elements, or panics

| | |
|---|---|
| Upstream | [tracel-ai/burn](https://github.com/tracel-ai/burn), crate `burn-std` (`tensor::reshape_action`), reached through `burn-cubecl`'s `reshape` on every CubeCL backend: Metal, CUDA, ROCm, Vulkan, WebGPU and CPU |
| Version reproduced | burn 0.21.0, burn-std 0.21.0 (this crate's pin) |
| Kind | **Correctness** (wrong values for an ordinary `unsqueeze_dim` or `reshape`, read past the buffer in some cases) and **Crash** (a view without elements) |
| Upstream status, checked 2026-12-25 | Wrong values: **fixed in v0.22.0** by [burn#5071](https://github.com/tracel-ai/burn/pull/5071) ("Fix split_strides anchoring on unit dims", merged 2026-06-15, `abc1989`). Panic: **open** in v0.22.0 and on `main` at `c3143fd` (2026-12-22). Both were checked by compiling the stride functions of each version into one program and comparing 265,756 reshapes of small views, element by element; the repro was not run on 0.22.0, which this host has not downloaded. |
| Related upstream issues | burn#5071. No open issue about the panic was found (`gh search issues`, "reshape empty tensor panic index out of bounds"). |
| Repro | [`repros/cubecl-reshape-unit-axis`](repros/cubecl-reshape-unit-axis) |
| Patch | [`patches/19-cubecl-reshape-unit-axis.patch`](patches/19-cubecl-reshape-unit-axis.patch) for 0.21.0 (burn#5071 and the guard for views without elements); [`patches/v0.22.0/19-reshape-empty-view.patch`](patches/v0.22.0/19-reshape-empty-view.patch) (the guard alone) |
| Patch verified | Yes. With the patched burn-std 0.21.0 the repro's wrong cases go from 5 of 8 → 0 on an Apple M3 Max (Metal), and from 6 of 8 → 0 on an NVIDIA RTX 3090. On the host, the 265,756 reshapes of small views contain no wrong one with either patch (0.21.0: 978 wrong and 2,145 panics before; 0.22.0: 2,145 panics before). |
| Workarounds an upstream fix removes | With 0.22.0: the detour in `layout::reshape` (`src/layout.rs`), which can then call Burn's `reshape` for every tensor with elements, and the sum over a single column in `operations::depthwise_conv1d` (`src/operations.rs`). With a fix of the panic: nothing in the crate, which gives no views without elements new dimensions. `tests/burn_contracts.rs` pins both decisions (`cubecl_misreads_a_view_that_ends_in_one`) and fails when Burn is upgraded, as a reminder. |

## Issue draft for the panic (still present on `main`)

**Title:** `reshape` panics when a strided view without elements gains dimensions

### Describe the bug

`reshape_analysis` divides the new dimensions among the old ones by comparing products. From
an empty dimension on, the product is zero and "matches" the old dimension at once. If more
new dimensions follow, the loop compares them with an old dimension that does not exist, and
the index is out of bounds. Contiguous tensors return earlier and are not affected, so the
view has to be transposed or sliced first.

### To reproduce

```rust
let empty = Tensor::<2>::empty([0, 2], &device).swap_dims(0, 1); // [2, 0]
let _ = empty.reshape([2, 0, 3]);                                // panics on CubeCL backends
```

### Expected behavior

A tensor with shape `[2, 0, 3]`, as Flex returns.

### Actual behavior

```text
index out of bounds: the len is 2 but the index is 2
```

### Proposed fix

A tensor without elements never applies a stride, so any strides are right, and
`reshape_analysis` can treat it as contiguous before it compares products:

```rust
if shape.contains(&0) {
    return ReshapeAnalysis::IsContiguous;
}
```

## Record of the wrong values (not to be filed: fixed in v0.22.0)

Kept as the record of the 0.21.0 behaviour that this crate works around.

### The defect

`burn-cubecl` asks `reshape_action` whether new strides alone can express a reshape. For a
view that is not contiguous and gains dimensions, `split_strides` hands out the old strides
from the last dimension backwards. It starts at the last old dimension even when that one has
a single element. Such a dimension is never stepped along, so its stride can be anything:

```rust
let mut old_idx = shape.len() - 1;
let mut current_stride = strides[old_idx];
```

The products then never match the extent 1, so every new dimension gets multiples of that
stride, and the strides of the real old dimensions are dropped.

A reshape is wrong exactly when all of these hold:

1. the new shape has more dimensions;
2. the view is not contiguous. In 0.21 a dimension with one element and an unusual stride is
   enough, so `[1, 3]` transposed to `[3, 1]` counts, although its elements are in order;
3. its last dimension has one element, and the view has more than one;
4. the new shape is not just the old one behind added leading dimensions of one.

Reshapes that keep or reduce the number of dimensions are right.

On CUDA and ROCm, ordinary tensors meet condition 2 as well. CubeCL pads the rows of new
tensors there (`PitchedMemoryLayoutPolicy`, `cubecl-runtime-0.10.0/src/allocator.rs`): unless the
last dimension has one element, a row takes the next power of two of bytes, at least 16, or the
next multiple of 512 bytes. A matrix `[2, 3]` of `f32` has the strides `[4, 1]`. The first added
dimension at its end is right, because the last extent is still 3. The result `[2, 3, 1]` meets
condition 3, so that a second added dimension is wrong, without any transposed or sliced tensor.
Both dimensions in one step are right.

### Actual behavior (Apple M3 Max, Metal; NVIDIA GeForce RTX 3090, CUDA)

The two GPUs return the same values for every case but the last matrix, whose rows only CUDA
pads.

```text
[1, 3] transposed, read as it is (control):
  gpu   [1.0, 2.0, 3.0]
  flex  [1.0, 2.0, 3.0]
[1, 3] transposed, then unsqueeze_dim(2):
  gpu   [1.0, 0.0, 0.0]   <-- wrong
  flex  [1.0, 2.0, 3.0]
[1, 3] transposed, then unsqueeze_dim(1):
  gpu   [1.0, 0.0, 0.0]   <-- wrong
  flex  [1.0, 2.0, 3.0]
[1, 1] expanded to [2, 1], then reshape to [2, 1, 1]:
  gpu   [1.0, 0.0]   <-- wrong
  flex  [1.0, 1.0]
[2, 1, 4] with swapped dimensions, then unsqueeze_dim(3):
  gpu   [1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]   <-- wrong
  flex  [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
[2, 3] as uploaded, then unsqueeze_dim(2):
  gpu   [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  flex  [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
[2, 3] as uploaded, then unsqueeze_dim(2) and unsqueeze_dim(3):
  gpu   [1.0, 2.0, 3.0, 0.0, 4.0, 5.0]   <-- wrong         (CUDA; Metal is right)
  flex  [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
[0, 2] transposed, then reshape to [2, 0, 3]:
  gpu   panics   <-- wrong
  flex  works
6 of 8 cases are wrong                                     (Metal: 5 of 8)
```

The zeros lie outside the tensor's elements: the kernel reads whatever the buffer holds
there, padding included.

### Environment

burn 0.21.0, burn-std 0.21.0, cubecl 0.10.0. Metal: Rust 1.99.1, Apple M3 Max, macOS 27. CUDA: Rust
1.95.0, NVIDIA GeForce RTX 3090, CUDA 12.4 (`--no-default-features --features cuda`).

## Notes for this crate

- The crate met this defect in DeltaNet first and worked around it there (one transposed
  factor of the token-by-token rule). A search with an instrumented Flex backend, which
  reported every reshape in the complete test suite that CubeCL would read wrongly, then
  found the same pattern in five more places:
  - the key positions of a cache in which no row has more than one token
    (`KvBatchSegment::exclusion_mask`). They matter when the rows' tokens are not in the same
    column, as in a batch of one-token prompts that is padded to a fixed width. Every row
    after the first read its position from beyond a buffer of one element. On Metal the
    logits of the tiny Llama were then off by `0.83` at a scale of `1.3`, and those of Gemma 2
    by `3.2` at `25.6`;
  - the step sizes of Mamba-2's chunked scan, when a block of the scan holds one token: with
    two heads, outputs were off by `0.92` at a scale of `1.0`. This happens for a prompt of
    one token and, depending on alignment (see below), for longer ones whose last block holds
    one token: in the crate's test of the scan with 17 and 33 tokens, but not with 3. A
    Nemotron-H prompt of one token failed on Metal ("non-finite router score"), and composed
    decoders with a Mamba-2 mixer deviated by up to `2.5e-4` instead of `3.0e-7`;
  - the query positions of an attention chunk with a single query row, in multi-head latent
    attention (`mla.rs`) and in `AttentionConnectivity::exclusion_mask` (found by the search,
    not observed on a device);
  - the factors of a masked delta rule over one token (found by the search as well).
- CubeCL keeps a slice as a view only when its start and end fall on the memory alignment
  (256 bytes on Metal, 512 on CUDA), so some of these depended on positions and lengths. That is
  why ordinary parity tests missed them.
- With the crate's code before the fix, 5 of the 11 parity tests failed on Metal, and 3 of 11 on
  an RTX 3090: Mamba-2's scan, with the same `0.92`, and the two tests of Llama and Gemma, which
  stopped earlier for another reason ([report 20](20-cubecl-cuda-empty-tensors.md)). Nemotron-H
  worked there, but its cached logits deviated by `8.3e-3` instead of `5.9e-4` at a scale of
  `0.81`.
- The search was repeated with simulated padded rows, as on CUDA. It finds no such reshape in the
  library any more.
- Every place in the crate that adds a dimension to a view whose last extent can be one now
  calls `layout::reshape` or `layout::insert_axis` (`src/layout.rs`). For such a view they put
  the new dimensions in front, which is right for every view (condition 4), and then swap them
  to their places. That copies nothing. The functions are proved for all shapes
  (`verus/tensors.rs`), and the conditions above are part of the stated assumption about Burn
  (`verus/assumed/burn.rs`), which `tests/burn_contracts.rs` checks on the host for every
  small view and on each backend.
- Burn's own backward pass of `conv1d` has such a reshape as well
  (`burn-cubecl-0.21.0/src/kernel/conv/backward_data/fallback.rs`, line 104): it appends a dimension
  to the gradient of the output, `[batch, channels, columns]`. If the convolution has one output
  column and its result is transposed before use, that gradient is a view that ends in one
  element, and the gradient of the input is wrong. In a tiny Qwen3.5 with prompts of one token, 56
  of 116 gradients were wrong on an RTX 3090, and in a tiny Nemotron-H 6 of 71.
  `operations::depthwise_conv1d` therefore sums a single column over its own dimension when
  gradients are recorded, which gives a new, dense gradient.
- A reshape that removes dimensions meets the defect in its backward pass, which adds them again
  to the gradient: if the new shape ends in one element and the gradient arrives as a view, the
  gradient of the input is wrong. On Metal a reshape from `[2, 4, 10, 1, 1]` to `[2, 4, 10, 1]`
  whose result is then transposed returned zeros for most elements. In the crate this could
  happen for an edited decay of a recurrent layer with one token per chunk or one head, and for
  attention heads with one channel. `layout::reshape` sends such a tensor, and so its gradient,
  through a single dimension. The assumption about `reshape` that the proofs use states the
  condition for both passes.
- `tests/backend_parity.rs` now decodes batches after a prompt of one token and after prompts
  whose rows hold one token each in different columns, passes the inputs as slices that stay
  views, and compares Mamba-2's kernels with one, three, and five tokens.
  `src/mamba2_tests.rs` compares the scan with 1, 3, and 33 tokens.
