# 18. cubecl-cpp: BF16 tensor cores are offered on Volta and Turing GPUs, which have none

| | |
|---|---|
| Upstream | [tracel-ai/cubecl](https://github.com/tracel-ai/cubecl), crate `cubecl-cpp` (`cuda::mma`), reached through every BF16 matrix product of `burn-cubecl` on CUDA |
| Version reproduced | burn 0.21.0, cubecl-cpp 0.10.0 (this crate's pin), on an NVIDIA Tesla V100 (compute capability 7.0) |
| Kind | **Launch failure** (the kernel does not compile; the next read of any tensor on that device panics) |
| Upstream status, checked 2026-12-24 | **Fixed in v0.22.0; do not file.** cubecl-cpp 0.11.0, which Burn 0.22.0 uses, offers BF16 tensor cores from compute capability 8.0 on, in both of its compilers, and has a unit test for it (`bf16_wmma_starts_at_ampere` in `cuda/mma/cuda_compiler.rs`). Checked by reading the 0.11.0 sources; the products were not run on 0.22.0. |
| Related upstream issues | Not searched, because the defect is already fixed |
| Repro | `tests/cuda_operations.rs` and `tests/packed_cuda_kernels.rs` of this crate, before they left BF16 products out on such a GPU; no standalone project |
| Patch | None drafted: fixed upstream before this report |
| Patch verified | Not applicable |
| Workarounds an upstream fix removes | `MatmulPrecision::cuda_half_products` in `tests/support/backend_numerics.rs`, by which these two suites and `tests/tiny_goldens_fp8.rs` leave BF16 products out below compute capability 8.0 |

## Issue draft (not to be filed: fixed in v0.22.0)

Kept as the record of the 0.21.0 behaviour that this crate's documentation and tests describe.

**Title:** BF16 matmul fails to compile on CUDA GPUs of compute capability 7.x

### Describe the bug

The CUDA dialect reports BF16 among the cooperative-matrix types of every GPU with tensor
cores. BF16 tensor cores arrived with compute capability 8.0, so on Volta and Turing (7.0 to
7.5) the matmul strategy selects a kernel that NVRTC rejects, instead of falling back to a
kernel without tensor cores. F16 tensor cores exist there and work.

### To reproduce

On a GPU of compute capability 7.x, multiply two BF16 matrices with Burn's `Cuda` backend and
read the result.

### Expected behavior

The product, from a kernel that the GPU can run.

### Actual behavior (Tesla V100-PCIE-16GB)

```text
Error while reading data: use `try_into_data` instead to catch the error at runtime: An error happened during execution
Caused by:
  The server is in an invalid state
Caused by:
  [Launch(A compilation error happened during launch
...
default_program(31): error: incomplete type "nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major>" is not allowed
```

In each of the six tests that multiply BF16 matrices, the first such product failed to
compile: dense ones of `[1, 1, 256] x [1, 256, 16]` and `[1, 576] x [576, 49152]`, an
attention, and packed Q4 weights with BF16 activations (three tests). The checks of F32 and F16
products that the same tests make before it passed. BF16 additions, multiplications, casts,
`exp`, SiLU, and RMS norms, which use no tensor cores, passed their tests on the same GPU.

### Root cause

cubecl-cpp 0.10.0, `src/cuda/mma/cuda_compiler.rs`, `supported_wmma_combinations`: the list of
types "fully supported" from `WMMA_MINIMUM_VERSION` (70) on contains
`(BF16, BF16) -> F32`; only TF32 is behind `arch.get_version() >= 80`.
`src/cuda/mma/ptx_wmma_compiler.rs` has the same list. In CUDA 12.8's `crt/mma.h` the BF16
fragments are declared under `__CUDA_AMPERE_MMA__`, that is for `__CUDA_ARCH__ >= 800`.

### Proposed fix

Move the BF16 entries behind `arch.get_version() >= 80`, as cubecl-cpp 0.11.0 does.

### Environment

burn 0.21.0 (`cuda`), cubecl-cpp 0.10.0, Rust 1.99.1, Tesla V100-PCIE-16GB, driver 580.178.04,
CUDA 12.8 (December 24, 2026). Turing (compute capability 7.5) meets the same condition in the
source and was not run.

## Notes for this crate

- With Burn 0.21, a model in BF16 needs a CUDA GPU of compute capability 8.0 or newer. F32 and
  F16 work on a V100: the F32 suites and gates, the F16 products of `tests/cuda_operations.rs`,
  and the F16 gates of SmolLM-135M and Qwen3.5-0.8B pass there
  ([RELEASE_GATES.md](../../RELEASE_GATES.md#cuda-campaign-december-24)).
- The library does not check for this when it loads a model, so the panic above, whose text
  names the tensor-core type but not the cause, is what a caller sees at the first product.
- `MatmulPrecision::probe` tells the two kinds of GPU apart by an F32 product, because TF32 and
  BF16 tensor cores arrived together: a GPU that multiplies F32 matrices without rounding them
  to TF32 has no BF16 tensor cores.
