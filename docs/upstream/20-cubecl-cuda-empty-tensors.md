# 20. cubecl-cuda: tensors without elements cannot be uploaded, filled, computed on, or read

| | |
|---|---|
| Upstream | [tracel-ai/cubecl](https://github.com/tracel-ai/cubecl), crate `cubecl-cuda`, reached through every operation of `burn-cubecl` on CUDA. `cubecl-hip` (ROCm) has the same check of strides; it was not run |
| Version reproduced | burn 0.21.0, cubecl-cuda 0.10.0 (this crate's pin), on an NVIDIA GeForce RTX 3090 |
| Kind | **Launch failure** (often reported when some other tensor is read later) and **Crash** (one read aborts a debug build) |
| Upstream status, checked 2026-12-25 | **Fixed in v0.22.0; do not file.** Burn 0.22.0 uses cubecl 0.11.0, which skips launches over no elements ([cubecl#1349](https://github.com/tracel-ai/cubecl/pull/1349), merged 2026-05-27, `0bda228`) and returns before it checks the layout of an empty transfer ([cubecl#1660](https://github.com/tracel-ai/cubecl/pull/1660), merged 2026-09-16, `fc902af`). Checked by reading the sources of v0.11.0 and of `main` at `100f3a1` (2026-12-25); the repro was not run on 0.22.0, which this host has not downloaded. |
| Related upstream issues | cubecl#1349, cubecl#1660 |
| Repro | [`repros/cubecl-cuda-empty-tensors`](repros/cubecl-cuda-empty-tensors) (needs a CUDA GPU) |
| Patch | None drafted: fixed upstream before this report |
| Patch verified | Not applicable |
| Workarounds an upstream fix removes | `operations::zeros` (`src/operations.rs`), the early return for an empty selection in `src/models/nemotron_h/model/speculative.rs`, and the separate treatment of tensors without elements in `tests/burn_contracts.rs` |

## Issue draft (not to be filed: fixed in v0.22.0)

Kept as the record of the 0.21.0 behaviour that this crate works around.

**Title:** CUDA: uploading, filling, computing on, or reading a tensor without elements fails

### Describe the bug

A tensor with an empty dimension is ordinary in Burn: an empty history, a selection of no
rows, a convolution without a past. Flex and the wgpu backends accept it. On CUDA, two checks
do not:

- a transfer between the host and the GPU needs strides that are all different from zero, and
  a contiguous tensor of shape `[2, 0]` has the strides `[0, 1]`;
- a kernel over no elements is launched with a grid of size zero, which the driver refuses
  with `CUDA_ERROR_INVALID_VALUE`.

Uploads and launches do not wait for the GPU. Their errors stay with the stream, and the next
read reports them, whatever tensor that read is about. The message then names a tensor that has
nothing wrong.

### To reproduce

```rust
let healthy = Tensor::<B, 1>::from_data([1.0, 2.0], &device);
let _ = Tensor::<B, 2>::zeros([2, 0], &device); // a kernel over no elements
healthy.into_data();                            // panics
```

The repro runs 13 cases, each in a process of its own.

### Expected behavior

Nothing is copied or computed, and every read succeeds.

### Actual behavior (NVIDIA GeForce RTX 3090, release build)

```text
nothing (control): reads 6 values
Tensor::empty([2, 0]) (control): reads 6 values
slice to [2, 0] (control): reads 6 values
from_data of shape [0, 2] (control): reads 6 values
from_data of shape [2, 0]: [Io(the provided strides are not supported for this operation
Tensor::zeros([2, 0]): DriverError(CUDA_ERROR_INVALID_VALUE, "invalid argument")
slice to [2, 0], plus one: DriverError(CUDA_ERROR_INVALID_VALUE, "invalid argument")
select of no rows: DriverError(CUDA_ERROR_INVALID_VALUE, "invalid argument")
empty [2, 0, 3], reshape to [6, 0]: DriverError(CUDA_ERROR_INVALID_VALUE, "invalid argument")
empty [3, 0, 2], transposed, reshape to [6, 0]: DriverError(CUDA_ERROR_INVALID_VALUE, "invalid argument")
empty [0, 3, 2], transposed, reshape to [0, 6]: DriverError(CUDA_ERROR_INVALID_VALUE, "invalid argument")
read of a slice to [2, 0]: DriverError(CUDA_ERROR_INVALID_VALUE, "invalid argument")
read of a slice to [0, 3]: reads 0 values
```

In a debug build the last case ends the process with `SIGABRT`.

### Root cause

- `cubecl-cuda-0.10.0/src/compute/command.rs`, `write_to_cpu` and `write_to_gpu` return
  `IoError::UnsupportedStrides` unless `has_pitched_row_major_strides`
  (`cubecl-zspace-0.10.0/src/striding/layout_validation.rs`), which requires
  `strides.iter().all(|s| *s != 0)`.
- `src/compute/server.rs`, `launch_checked` passes the number of workgroups on as it is, also
  when it is zero, and `launch` pushes the driver's error to the stream. Copies are such kernels
  too: a reshape copies when it joins dimensions of a view, or of a tensor whose rows are padded.
  CUDA pads the rows of new tensors to at least 16 bytes, so this includes the ordinary
  `[2, 0, 3]` above.
- `src/compute/io/controller.rs`, `memory` makes a slice from the null pointer of an empty
  allocation, which a debug build of the standard library answers with an abort.

### Environment

burn 0.21.0 (`cuda`), cubecl-cuda 0.10.0, Rust 1.95.0, NVIDIA GeForce RTX 3090, CUDA 12.4
(December 25, 2026).

## Notes for this crate

- A tensor without elements may be allocated (`Tensor::empty`), sliced, concatenated, passed to
  `slice_assign` as a block, and summed. It must not be uploaded, filled, computed on, copied by
  a reshape, or read. `operations::zeros` allocates instead of filling when a shape has an empty
  dimension.
- An instrumented Flex backend reported every place in the complete test suite that uploads,
  fills, reads, or computes on such a tensor. Six places in the library did, in four calls:
  - every call of the gated delta rule with a convolution of width one, whose history has no
    columns (`delta_net.rs`: the state, the snapshots, and the convolution itself);
  - `LogitsProcessor::process` without a history (`generation/history.rs`);
  - attention probabilities of a cached Llama or Gemma call in which no row has a token, before
    anything is cached (`models/llama/model/decode.rs`);
  - the speculative decoder of Nemotron-H, when it reads an empty selection
    (`models/nemotron_h/model/speculative.rs`).
- Each of the four has a CUDA test: `cuda_unit_convolution_kernel_runs_without_history`,
  `cuda_histories_start_without_tokens`, the calls before the prompt in
  `tests/backend_parity.rs`, and `cuda_empty_selection_is_not_read`.
- `tests/burn_contracts.rs` compares Burn with the assumptions of the proofs, also for shapes with
  an empty dimension. It allocates such tensors and compares their shapes, but does not read them.
  The assumption about `reshape` leaves them out (`verus/assumed/burn.rs`), because Burn copies
  some of them, and because Burn panics for others ([report 19](19-cubecl-reshape-unit-axis.md)).
