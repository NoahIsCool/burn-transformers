# 22. CubeCL: a buffer that does not fit in memory is no error, and later reads return wrong numbers

| | |
|---|---|
| Upstream | [tracel-ai/cubecl](https://github.com/tracel-ai/cubecl), crates `cubecl-cuda`, `cubecl-hip`, `cubecl-wgpu` and `cubecl-cpu` (`ComputeServer::initialize_memory`) with `cubecl-common` (`device/handle/channel.rs`) |
| Version reproduced | burn 0.21.0, cubecl 0.10.0 (this crate's pin), on CUDA (GeForce RTX 3090) and on the CubeCL CPU backend (Apple M3 Max) |
| Kind | **Correctness** (wrong numbers without an error) |
| Upstream status, checked 2026-12-24 | **Fixed in v0.22.0; do not file.** In cubecl 0.11.0, `initialize_memory` returns a `Result`, and a buffer that could not be allocated carries the error to every read that depends on it (`fail_unallocated`). Checked by reading the 0.11.0 sources of `cubecl-cuda`; not run on 0.22.0. |
| Related upstream issues | Not searched, because the defect is already fixed |
| Repro | `cuda_losses_are_noticed`, `cpu_losses_are_noticed`, and their Metal and ROCm versions in `tests/serving_backends.rs`; no standalone project |
| Patch | None drafted: fixed upstream before this report |
| Patch verified | Not applicable |
| Workarounds an upstream fix removes | `DeviceWatch` (`src/serving/device.rs`) and its uses in `Engine` and in `server/src/model.rs`. The tests above fail once the backend reports the loss itself |

## Issue draft (not to be filed: fixed in v0.22.0)

Kept as the record of the 0.21.0 behaviour this crate works around.

**Title:** Running out of GPU memory panics on the device thread only; reads then return garbage

### Describe the bug

An allocation that fails is not reported to the program. The device thread prints a panic and
continues. `sync` succeeds, and reading a tensor that was computed from the missing buffer
succeeds, too, with values that nothing has written.

### To reproduce

```rust
let absent = Tensor::<Cuda, 1>::empty([1_usize << 44], &device); // 64 TiB
Cuda::<f32, i32>::sync(&device).unwrap(); // succeeds
```

### Expected behavior

`sync` or the next read of a dependent tensor returns the error.

### Actual behavior

```text
thread 'DSD-0-0' panicked at cubecl-cuda-0.10.0/src/compute/server.rs:124:46:
called `Result::unwrap()` on an `Err` value: can't allocate buffer of size: 70368744177664
```

A program cannot see this. SmolLM-135M was served in F32 with 512 rows of 2,048 tokens, twice
the memory of the RTX 3090. The server started, all 28 test requests were answered with status
200, and all 28 answers differed from the reference.

### Root cause

`initialize_memory` is submitted to the device thread as a task without an answer. In
cubecl 0.10.0 it unwraps the reservation: `cubecl-cuda/src/compute/server.rs:124`,
`cubecl-hip/src/compute/server.rs:84`, `cubecl-wgpu/src/compute/server.rs:270`,
`cubecl-cpu/src/compute/server.rs:198`. The device thread runs every task in `catch_unwind` and
only logs the panic (`cubecl-common/src/device/handle/channel.rs:466` and `:480`), so the
stream's list of errors, which `sync` and reads return, stays empty. Every later kernel that
binds the missing buffer panics in the same way (`cubecl-cuda/src/compute/stream.rs`,
`handle_cursor`), and its outputs keep whatever their memory held.

### Proposed fix

Record the error where reads look for it, as 0.11.0 does.

### Environment

burn 0.21.0, cubecl 0.10.0, Rust 1.95, Linux x86-64, driver 595.58. The CUDA runs used a copy
of `cubecl-cuda` 0.10.0 with tensor cores switched off, because the machine lacks
`crt/mma.h`; the code above is unchanged in it. Metal and ROCm share the pattern but were not
run.

## Notes for this crate

- `DeviceWatch` counts the panics of CubeCL's device threads (named `DSD-…` and `DSU-…`) with
  a panic hook. A read is a task of the same thread, so once it has returned, every loss that
  its value can depend on is counted.
- With it, the same server refuses to start: `cannot create an engine with 512 rows of 2048
  tokens: … can't allocate buffer of size: 805306368`. With 250 rows it started and left about
  600 MB free; 24 prompts of 1,500 tokens at once then exhausted the memory, the 52 requests
  of that moment failed with status 500, and all 14 known answers afterwards equaled the
  reference.
- Not protected: code that uses models on a GPU without the engine, such as
  `generate_causal` and the checkpoint loader. It can start a `DeviceWatch` itself (see
  [SUPPORT.md](../../SUPPORT.md#memory-of-a-gpu)).
