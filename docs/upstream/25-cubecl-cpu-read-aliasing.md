# 25. CubeCL CPU: sorting a clone of a tensor sorts the tensor, too

| | |
|---|---|
| Upstream | [tracel-ai/cubecl](https://github.com/tracel-ai/cubecl), crate `cubecl-cpu` (`compute/alloc_controller.rs`), reached through `burn-backend`'s fallback `sort` |
| Version reproduced | burn 0.21.0, cubecl-cpu 0.10.0 (this crate's pin), on an Apple M3 Max |
| Kind | **Correctness** (an operation changes its input) |
| Upstream status, checked 2026-12-24 | **Fixed in v0.22.0; do not file.** cubecl-cpu 0.11.0 copies the data on the first mutable access (`alloc_controller.rs`, "copy-on-write"). Checked by reading the 0.11.0 sources; not run on 0.22.0. |
| Related upstream issues | Not searched, because the defect is already fixed |
| Repro | `cpu_sorting_a_clone_changes_the_original` in `tests/serving_backends.rs`; no standalone project |
| Patch | None drafted: fixed upstream before this report |
| Patch verified | Not applicable |
| Workarounds an upstream fix removes | `settings_without_filters` in `tests/serving_backends.rs`, and the note on top-k and top-p in [SUPPORT.md](../../SUPPORT.md#cubecl-cpu-backend-validation) |

## Issue draft (not to be filed: fixed in v0.22.0)

Kept as the record of the 0.21.0 behaviour that this crate's documentation and tests describe.

**Title:** `tensor.clone().sort(0)` changes `tensor` on the CPU backend

### Describe the bug

CubeCL has no sort, so Burn reads the tensor, sorts on the host, and uploads the result. The
CPU runtime's reads are zero-copy: the returned bytes are the tensor's own buffer, and mutable
access writes into it. The sort therefore changes every tensor that shares the buffer.

### To reproduce

```rust
let tensor = Tensor::<Cpu, 1>::from_floats([3.0, 1.0, 2.0], &device);
let _sorted = tensor.clone().sort(0);
println!("{}", tensor); // [1.0, 2.0, 3.0]
```

### Expected behavior

`tensor` keeps `[3.0, 1.0, 2.0]`.

### Root cause

`burn-backend` 0.21.0, `src/backend/ops/sort.rs`: `sort_data` sorts `data.as_mut_slice()` of the
data it has read. `cubecl-cpu` 0.10.0, `src/compute/alloc_controller.rs`:
`CpuAllocController::memory_mut` returns the live resource. The GPU runtimes return bytes of a
staging buffer, so they are not affected.

### Environment

burn 0.21.0 (features `cpu`, `flex`), Rust 1.99.1, Apple M3 Max, macOS 27.

## Notes for this crate

- The top-k and top-p filters of `src/generation.rs` sort a clone of the scores to find the
  cut and then compare the scores with it. On this backend the comparison meets sorted scores,
  so tokens that should have been removed are drawn. It was found when the serving engine's
  first sampled request with top-k got a token outside Flex's top four.
- The backend is a test backend only, so nothing works around it. Its engine test leaves
  truncation out.
