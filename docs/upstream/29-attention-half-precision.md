# 29. burn-backend: composed attention overflows in F16 and loses digits in BF16

| | |
|---|---|
| Upstream | [tracel-ai/burn](https://github.com/tracel-ai/burn), crate `burn-backend` (`ops::attention::attention_fallback`), which `burn-cubecl` and `burn-autodiff` run |
| Version reproduced | burn 0.21.0 (this crate's pin), on Metal, and on Flex under autodiff |
| Kind | **Correctness** (NaN in F16, or a link that is dropped without a trace) |
| Upstream status, checked 2026-12-25 | **Open.** On `main` at `696b17b5` (2026-12-24) the composed form is unchanged. Queries and keys with one of eight channels at 300 give results that are not finite in F16, and in BF16 errors of up to 1.76 at values of up to 2, on Metal and on Flex under autodiff. With Burn's `autotune` feature the kernels chosen on Metal are right (at most 9.4e-4 and 6.2e-3 off) |
| Related upstream issues | None found (`gh search issues`, `attention f16`, `attention half precision`, `attention overflow`) |
| Repro | [`repros/attention-half-precision`](repros/attention-half-precision) (`--features metal` or `cuda`; `autotune` for the fused kernels) |
| Patch | None drafted; the composed form could cast F16 and BF16 operands to F32 and its result back, as Flex does |
| Patch verified | Not applicable |
| Workarounds an upstream fix removes | `Operands::widened` in `src/attention/dispatch.rs` and `widened` in `src/mla.rs` |

## Issue draft

**Title:** `tensor::module::attention` in F16 returns NaN when a product of query and key exceeds 65,504

### Describe the bug

`attention_fallback` multiplies queries and keys, scales, and normalizes in the dtype of its
input. The largest F16 number is 65,504. A larger product `q . k` is infinite, even if the scaled
score would fit, and the softmax then subtracts infinity from infinity: the whole row becomes NaN.
A product below -65,504 drops its link. In BF16 nothing overflows, but scores keep eight bits: at
85,000 they are 512 apart.

Transformers have such products. In the published Pythia-160m, which is stored in F16, the largest
product per layer grows from 184 to 679,641; eight of its twelve layers exceed the F16 range.
PyTorch's `scaled_dot_product_attention` computes F16 and BF16 inputs in F32 and rounds the result,
and so does Burn's Flex backend.

The composed form runs on the CubeCL backends unless the feature `autotune` selects a fused kernel,
which keeps its accumulators in F32. It also runs under autodiff on every backend.

### To reproduce

Standalone project: `repros/attention-half-precision` (`burn = "=0.21.0"`, features `autodiff`,
`flex`; `--features metal` or `--features cuda` adds a device).

### Expected behavior

The F32 result, rounded to F16.

### Actual behavior (Apple M3 Max)

```text
flex (control):
  query 0: F32 [  1.0000,   2.0000,   3.0000,   4.0000]  F16 [  1.0000,   2.0000,   3.0000,   4.0000]
  query 1: F32 [  0.2449,   0.4898,   0.7348,   0.9797]  F16 [  0.2449,   0.4897,   0.7349,   0.9795]
flex with autodiff:
  query 0: F32 [  1.0000,   2.0000,   3.0000,   4.0000]  F16 [     NaN,      NaN,      NaN,      NaN]
  query 1: F32 [  0.2449,   0.4898,   0.7348,   0.9797]  F16 [  0.2451,   0.4902,   0.7349,   0.9805]
metal:
  query 0: F32 [  1.0000,   2.0000,   3.0000,   4.0000]  F16 [     NaN,      NaN,      NaN,      NaN]
  query 1: F32 [  0.2449,   0.4898,   0.7348,   0.9797]  F16 [  0.2451,   0.4902,   0.7354,   0.9805]
F16 is wrong on: ["flex with autodiff", "metal"]
```

### Root cause

`burn-backend-0.21.0/src/backend/ops/modules/attention.rs`, line 33: `B::float_matmul(query,
transposed_key)` runs in the dtype of `query`, and so does everything after it. `burn-cubecl`
selects this form without `autotune` (`burn-cubecl-0.21.0/src/kernel/attention/base.rs`,
`AttentionStrategy::default`), and `burn-autodiff` always.

## Notes for this crate

- The crate does not enable `autotune`, so before the workaround every F16 and BF16 model had these
  scores on GPUs, and wherever gradients were recorded.
- Pythia-160m in F16, its stored dtype, returned NaN on Metal. On the CPU it did as well, there
  because GPT-NeoX ran the eager graph of Transformers, which overflows by design.
- Qwen2-7B has products of 155,078 in block 27
  ([RELEASE_GATES.md](../../RELEASE_GATES.md)); Transformers' eager F16 logits are not finite either.
