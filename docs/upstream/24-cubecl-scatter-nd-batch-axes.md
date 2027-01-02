# 24. burn-cubecl: `scatter_nd` reads the wrong updates when they have several batch axes

| | |
|---|---|
| Upstream | [tracel-ai/burn](https://github.com/tracel-ai/burn), crate `burn-cubecl` (`kernel/index/scatter_nd.rs`) |
| Version reproduced | burn 0.21.0 (this crate's pin) on Metal, Apple M3 Max |
| Kind | **Correctness** (wrong values without an error, and reads past the end of a buffer) |
| Upstream status, checked 2026-12-25 | **Fixed in v0.22.0; do not file.** Reported as burn#5195 and fixed by burn#5196 (merged 2026-07-27). The 0.22.0 kernel takes the number of an update apart over all batch axes. Checked by reading the 0.22.0 source; not run on 0.22.0. |
| Related upstream issues | burn#5195 / #5196; burn#6450 (open: indices out of range are not checked) |
| Repro | [`repros/cubecl-scatter-nd-batch-axes`](repros/cubecl-scatter-nd-batch-axes) (`--features metal`, `cuda`, or `cpu`) |
| Patch | None drafted: fixed upstream before this report |
| Patch verified | Not applicable |
| Workarounds an upstream fix removes | None: `generation.rs::scatter_mask` uses `scatter`, which also has less to compute |

## Issue draft (not to be filed: fixed in v0.22.0)

Kept as the record of the 0.21.0 behaviour.

**Title:** `scatter_nd` places wrong values when the updates have more than one batch axis

### Describe the bug

The CubeCL kernel finds the value of update `n` at `n * values.stride(0)`. That is right
only when `values` has a single batch axis. The coordinates of a mask over
`[batch, vocabulary]` have the shape `[batch, vocabulary, 2]` and its values
`[batch, vocabulary]`, whose first stride is a whole row: every update after the first few is
read past the end of the buffer.

### Expected behavior

Every update is written to its coordinates, as on Flex.

### Actual behavior (Apple M3 Max)

```text
flex (control): 0 of 12 entries are wrong
  actual   [4, 2, 5, 1, 6, 3, 7, 12, 11, 10, 9, 8]
metal: 11 of 12 entries are wrong
  actual   [0, 7, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
  expected [4, 2, 5, 1, 6, 3, 7, 12, 11, 10, 9, 8]
```

### Root cause

burn-cubecl 0.21.0, `src/kernel/index/scatter_nd.rs`:

```rust
let mut val_offset = update_idx * values.stride(0);
```

### Environment

burn 0.21.0 (features `flex`, `metal`), Rust 1.99.1, macOS 27.0, Apple M3 Max.

## Notes for this crate

- Sampling with `top_p` below one was wrong on Metal, and by this source on every CubeCL
  backend: `scatter_mask` brought the sorted selection back to the order of the vocabulary
  with `scatter_nd`. Measured with the logits of the test below and `top_p = 0.9`, where Flex
  keeps 26 of 120 tokens in every row: of one row, one token was left, and eight draws gave the
  same token eight times (on Flex six different ones). Of three rows, the first kept three
  tokens and the others none; their draws gave token 0 with a log probability of NaN. What the
  kernel reads beyond the buffer differs between runs, and so do these numbers. Greedy decoding
  and top-k or min-p sampling were not affected, nor was Flex, on which the generation tests
  run.
- `sampling_filters_match_flex` in `tests/backend_parity.rs` compares every combination of
  top-k, top-p and min-p on Metal and CUDA with Flex.
