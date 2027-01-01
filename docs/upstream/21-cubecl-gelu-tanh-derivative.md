# 21. burn-backend: the CubeCL backends differentiate the exact GELU as the tanh approximation

| | |
|---|---|
| Upstream | [tracel-ai/burn](https://github.com/tracel-ai/burn), crate `burn-backend` (`ActivationOps::gelu_backward`), whose default body `burn-cubecl` inherits |
| Version reproduced | burn 0.21.0 (this crate's pin), on Metal |
| Kind | **Correctness** (gradients off by up to 8.7e-4; values are right) |
| Upstream status, checked 2026-12-25 | **Fixed on `main`; do not file.** [burn#6114](https://github.com/tracel-ai/burn/pull/6114) ("use exact erf derivative in gelu_backward", merged 2026-10-21, `a52fb33`) writes the exact derivative. 0.22.0 and 0.22.1 still have the defect, 0.23.0-pre.4 has the fix. Checked by reading the sources of these versions. |
| Related upstream issues | burn#6114 |
| Repro | [`repros/cubecl-gelu-tanh-derivative`](repros/cubecl-gelu-tanh-derivative) (`--features metal` or `cuda`) |
| Patch | None drafted: fixed upstream before this report |
| Patch verified | Not applicable |
| Workarounds an upstream fix removes | `exact_gelu` in `src/feed_forward.rs`, which writes the formula with `erf` where gradients are recorded. `metal_exact_gelu_has_an_exact_gradient` (`src/feed_forward_tests.rs`) fails once Burn's own gradient is exact, as a reminder. |

## Issue draft (not to be filed: fixed on `main`)

Kept as the record of the 0.21.0 behaviour that this crate works around.

**Title:** The gradient of `activation::gelu` on CubeCL backends is that of `gelu_approximate`

### Describe the bug

`activation::gelu` computes the exact GELU, `x (1 + erf(x / √2)) / 2`, on every backend. Its
backward pass multiplies the incoming gradient by the derivative of the tanh approximation, with
constants of six digits. The two derivatives differ by up to 8.7e-4, near `|x| = 2`. Flex
overrides the function and is exact, so the same model has different gradients on the two.

### To reproduce

Standalone project: `repros/cubecl-gelu-tanh-derivative` (`burn = "=0.21.0"`, features `autodiff`,
`flex`; `--features metal` or `--features cuda` adds a device).

### Expected behavior

The derivative of the function that the forward pass computes: `Φ(x) + x exp(-x² / 2) / √(2π)`.

### Actual behavior (Apple M3 Max)

```text
flex (control):
  x =   -3:  -0.0119456, off by   -1.85e-9; written out with erf, off by    3.74e-9
  x =   -2:  -0.0852318, off by    5.17e-9; written out with erf, off by   -2.28e-9
  x =   -1:  -0.0833155, off by   -6.19e-9; written out with erf, off by    8.71e-9
  x =    0:   0.5000000, off by     0.00e0; written out with erf, off by     0.00e0
  x =    1:   1.0833155, off by    2.11e-8; written out with erf, off by   -9.81e-8
  x =    2:   1.0852318, off by   -2.01e-8; written out with erf, off by   -2.01e-8
  x =    3:   1.0119456, off by   -4.19e-8; written out with erf, off by   -4.19e-8
metal:
  x =   -3:  -0.0115837, off by    3.62e-4; written out with erf, off by    6.33e-8
  x =   -2:  -0.0860989, off by   -8.67e-4; written out with erf, off by   -6.19e-8
  x =   -1:  -0.0829639, off by    3.52e-4; written out with erf, off by    3.85e-8
  x =    0:   0.5000000, off by     0.00e0; written out with erf, off by     0.00e0
  x =    1:   1.0829639, off by   -3.52e-4; written out with erf, off by   -9.81e-8
  x =    2:   1.0860990, off by    8.67e-4; written out with erf, off by    9.91e-8
  x =    3:   1.0115839, off by   -3.62e-4; written out with erf, off by   -4.19e-8
largest error 8.67e-4
```

### Root cause

`burn-backend-0.21.0/src/backend/ops/activation.rs`, line 98: the default body of
`ActivationOps::gelu_backward` is, in its own words, the "derivative of the approximate gelu
implementation based on tanh". The default body of `gelu` above it (line 69) uses `erf`.
`burn-cubecl` overrides neither.

## Notes for this crate

- Affected are gradients through every layer with `Activation::Gelu`, on Metal, CUDA, ROCm, and the
  CubeCL CPU backend: all GPT-NeoX (Pythia) models, files of other families whose configuration
  names the exact `gelu`, and composed models that choose it. `Activation::GeluTanh` (GPT-2, Gemma,
  FLAN-T5) is composed of operations whose derivatives are exact.
- Attribution methods use such gradients directly, so an error of 1e-4 to 1e-3 in each layer is
  visible when a Metal run is compared with a Flex or PyTorch run.
- `apply_activation` also evaluates the exact GELU in F32 for F16 and BF16 inputs and rounds once,
  like the other activations. Flex and PyTorch do the same. The CubeCL backends rounded after each
  of the five operations.
