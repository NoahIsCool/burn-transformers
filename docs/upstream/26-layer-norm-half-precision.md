# 26. burn-backend: layer normalization in F16 returns zeros for a token with an outlier

| | |
|---|---|
| Upstream | [tracel-ai/burn](https://github.com/tracel-ai/burn), crate `burn-backend` (`ModuleOps::layer_norm`), whose default body `burn-cubecl` and `burn-autodiff` inherit |
| Version reproduced | burn 0.21.0 (this crate's pin), on Metal, and on Flex under autodiff |
| Kind | **Correctness** (a token becomes zero; every value stays finite) |
| Upstream status, checked 2026-12-25 | **Fixed in 0.22.0 for the module** `burn::nn::LayerNorm`, which computes an F16 input in F32 ([burn#5211](https://github.com/tracel-ai/burn/pull/5211)). **Open for the operation** `burn::tensor::module::layer_norm`, which this crate calls: on `main` at `696b17b5` (2026-12-24) the same tokens in F16 are off by up to 1.731 on Metal and on Flex under autodiff, measured |
| Related upstream issues | [burn#5211](https://github.com/tracel-ai/burn/pull/5211) (the module). [burn#5780](https://github.com/tracel-ai/burn/pull/5780) changes how Flex computes the variance in F32 |
| Repro | [`repros/layer-norm-half-precision`](repros/layer-norm-half-precision) (`--features metal` or `cuda`) |
| Patch | None drafted; the default body could cast an F16 input to F32 and its result back, as the module does since 0.22.0 |
| Patch verified | Not applicable |
| Workarounds an upstream fix removes | The cast in `normalization::LayerNorm::forward` (`src/normalization.rs`) |

## Issue draft

**Title:** `tensor::module::layer_norm` in F16 returns zeros for a token with a channel 256 or more from its mean

### Describe the bug

The default body of `ModuleOps::layer_norm` computes the mean, the squared distances from it, and
their mean in the dtype of the input. The largest F16 number is 65,504, so the square of a
distance of 256 is infinite. The variance is then infinite, too, and every channel of the token is
divided by infinity: the output is the bias alone. It contains no NaN and no infinity, so nothing
else shows that the token is lost.

Transformers have such tokens. In three texts for the published GPT-2 weights, the first token has a
channel 2,957 to 3,008 from the mean, and up to three later tokens have one beyond 255. PyTorch
computes the layer norm of an F16 or BF16 input in F32 and rounds the result, and so does Burn's
Flex backend. Since 0.22.0 the module `burn::nn::LayerNorm` widens an F16 input before it calls the
operation (#5211); a caller of the operation itself still loses the token.

### To reproduce

Standalone project: `repros/layer-norm-half-precision` (`burn = "=0.21.0"`, features `autodiff`,
`flex`; `--features metal` or `--features cuda` adds a device). It calls the module, which 0.21
passes on to the operation unchanged. Port it to `burn::tensor::module::layer_norm` for a newer Burn.

### Expected behavior

The F32 result, rounded to F16.

### Actual behavior (Apple M3 Max)

```text
flex (control):
  token 0: F32 [  1.7315,  -0.5484,  -0.6175,  -0.5656]  F16 [  1.7314,  -0.5483,  -0.6177,  -0.5654]
  token 1: F32 [  0.9233,   0.2716,  -1.6837,   0.4888]  F16 [  0.9233,   0.2715,  -1.6836,   0.4888]
flex with autodiff:
  token 0: F32 [  1.7315,  -0.5484,  -0.6175,  -0.5656]  F16 [  0.0000,   0.0000,   0.0000,   0.0000]
  token 1: F32 [  0.9233,   0.2716,  -1.6837,   0.4888]  F16 [  0.9238,   0.2717,  -1.6846,   0.4890]
metal:
  token 0: F32 [  1.7315,  -0.5484,  -0.6175,  -0.5656]  F16 [  0.0000,   0.0000,   0.0000,   0.0000]
  token 1: F32 [  0.9233,   0.2716,  -1.6837,   0.4888]  F16 [  0.9238,   0.2717,  -1.6846,   0.4890]
largest difference 1.7315
```

### Root cause

`burn-backend-0.21.0/src/backend/ops/modules/base.rs`, line 1103: `B::float_mul(centered, centered)`
runs in the dtype of `tensor`. `burn-flex` and `burn-tch` override the operation; `burn-cubecl` and
`burn-autodiff` do not, so the default runs on Metal, CUDA, ROCm, WGPU, and CubeCL's CPU backend,
and on every backend that records gradients.

## Notes for this crate

- Affected are the families with a LayerNorm, GPT-2 and GPT-NeoX (Pythia), and composed models that
  choose one, in F16 or BF16. All other families use RMSNorm, which the crate has always computed
  in F32. BF16 has the range of F32, so there only digits are lost.
- With the published GPT-2 weights in F16 on Metal, the logits of a text of 23 tokens were off by up
  to 40 at a scale of 160, and 14 of the 23 most likely next tokens were right. Only the first token
  was lost, but all others attend to it. With the workaround the logits are off by up to 0.34 and
  all 23 are right. Transformers 5.27.1 in F16 is off by up to 0.32.
