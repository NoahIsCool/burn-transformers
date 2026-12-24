# 17. CubeCL CPU: the DeepSeek-V2 parity case fails on x86-64

| | |
|---|---|
| Upstream | [tracel-ai/cubecl](https://github.com/tracel-ai/cubecl), crate `cubecl-std` (`tensor::contiguous`), reached through `burn-cubecl`'s `reshape` on `burn-cpu` |
| Version reproduced | burn 0.21.0 (this crate's pin), on GitHub's `ubuntu-latest` x86-64 runner. The case passes on an Apple M3 Max; instrumented copies of the pinned crates reproduce both failures there |
| Kind | **Correctness** (wrong logits that differ between runs) or **Crash** (SIGFPE), depending on a stray word of memory |
| Upstream status, checked 2026-12-22 | **The defect of [report 15](15-cubecl-cpu-reshape-copy.md), fixed in v0.22.0; do not file.** cubecl-std 0.11.0 no longer sends a reshape to the kernel at fault ([cubecl#1671](https://github.com/tracel-ai/cubecl/pull/1671)). Checked by reading the v0.11.0 sources; the case was not run on 0.22.0 |
| Repro | `cpu_deepseek_v2_matches_flex` in `tests/backend_parity.rs`, on an x86-64 Linux host: `cargo test --locked --no-default-features --features std,flex,cpu --test backend_parity cpu_deepseek_v2_matches_flex -- --include-ignored --nocapture` |
| Patch | [Report 15's](patches/15-cubecl-cpu-reshape-copy.patch) |
| Patch verified | On the M3 Max only: the case matches Flex to `1.2e-7` with each stray word tried, including the one that crashes x86-64 |
| Workarounds an upstream fix removes | None in the crate. CI's `cpu-parity` job runs this case as an expected failure and accepts no failure but the two below |

## Observation

CI's `cpu-parity` job ran this case 19 times on GitHub's x86-64 `ubuntu-latest` runner
between 2026-10-17 and 2026-12-22, and it failed every time. The failure changed when the
runner's image moved from Ubuntu 24.04 to 26.04; the commit (`e95fa32`), Rust 1.99.1, and
tracel-llvm 20.1.4-7 were the same before and after. For a pull request the commit given is
the branch's head; GitHub tested its merge into the base.

**Ubuntu 24.04, 2026-10-17 to 2026-10-19: SIGFPE.** All seven runs were killed: 39036489525
(`76ae7ab`), 39038281588 (`04d9881`), 39042599516 (`d2367cd`), 39044042542 (`fd90c6c`),
39064908958 and 39240711679 (`e95fa32`), and 39268099486 (`6aafede`).

```text
process didn't exit successfully: `.../backend_parity-315dddfa45552c3b cpu --include-ignored
--nocapture --test-threads 1 --skip ...` (signal: 8, SIGFPE: erroneous arithmetic operation)
```

The first two runs gave each test binary one process, so the crash also hid the cases after
it in `backend_parity`: the Llama family, Muse Glimmer, the modular encoder-decoder, and T5.
Each test has had its own process since then, and those four passed in all 16 runs that
completed.

**Ubuntu 26.04, since 2026-10-26: wrong logits.** All twelve runs finish and miss the F32
bound (`3.5e-5` here) with exit status 101:

| Run | Commit | Date (2026) | stateless | unpadded | cached vs stateless |
|---|---|---|---|---|---|
| 40313513078 | `e95fa32` | 10-26 | 3.18e-2 | 1.03e-3 | 5.92e-3 |
| 41454604492 | `e95fa32` | 11-02 | 3.18e-2 | 1.49e-7 | 1.19e-7 |
| 42630402015 | `e95fa32` | 11-09 | 3.18e-2 | 1.03e-3 | 1.19e-7 |
| 43878958107 | `e95fa32` | 11-16 | 3.18e-2 | 8.34e-3 | 1.19e-7 |
| 45212999869 | `e95fa32` | 11-23 | 3.18e-2 | 1.60e-2 | 1.01e-3 |
| 46469266018 | `e95fa32` | 11-30 | 3.18e-2 | 1.05e-3 | 2.04e-3 |
| 47875964138 | `e95fa32` | 12-07 | 3.18e-2 | 4.03e-3 | 1.19e-7 |
| 49413576691 | `e95fa32` | 12-14 | 3.04e-3 | 8.97e-4 | 3.18e-2 |
| 49709529862 | `3663e2c` | 12-16 | 3.18e-2 | 3.42e-3 | 3.04e-3 |
| 49709565834 | `22aa0a7` | 12-16 | 3.18e-2 | 1.60e-2 | 1.19e-7 |
| 50808144391 | `22aa0a7` | 12-21 | 3.18e-2 | 1.03e-3 | 1.19e-7 |
| 51051065445 | `6b6a84b` | 12-22 | 3.18e-2 | 1.03e-3 | 2.04e-3 |

`stateless` and `unpadded` compare a full ten-token forward with Flex, and `cached vs
stateless` compares the cached run with a third full forward. The cached run itself matches
Flex to `1.34e-7` every time. So it is the full forwards that go wrong, each in its own way.

## Cause

`position::interleaved_to_split_half` splits the rotary channels into pairs, swaps the two
pair axes, and reshapes back. The tiny configuration has two rotary channels, so for the
queries that last step reshapes a view of shape `[2, 2, 10, 2, 1]` and strides
`[40, 20, 2, 1, 2]` to `[2, 2, 10, 2]`. The innermost stride is not 1, so on a CPU client
`copy_into` launches `copy_perpendicular`, which assumes that both tensors have one shape:

```rust
for axis in 0..input.rank() {
    let coordinate = output.coordinate(offset_output * vector_size, axis);
    batch_offset += coordinate * input.stride(axis);
}
```

`output.coordinate(i, axis)` is `i / output.stride(axis) % output.shape(axis)`, and the
output has no fifth axis. Its strides are the last field of the launch's metadata, so
`output.stride(4)` reads the 32-bit word `w` that follows the metadata in memory. The first
four axes already give the right element, `i`, because one pair per head leaves nothing to
reorder. The fifth moves the read to `i + 2 * (i / w)` (for `w > 1`):

- `w = 0` divides by zero. x86-64's `div` traps, which is the SIGFPE. arm64's `udiv`
  returns zero, which leaves the right element; that is why the case passes on the Mac.
- `w` below the number of elements copied reads the elements from `w` on in the wrong
  place, the last ones past the end of the input.
- A larger `w` changes nothing.

A full forward copies 80 query and 40 key elements in each layer, the five-token prefill 40
and 20, and a one-token step 8 and 4, so the cached run is much less exposed.

The metadata is a `Vec<u64>` of exactly 15 words, so `w` belongs to the allocator. In glibc
it should be the size field of the next heap chunk: a multiple of 16 plus flag bits, such as
37 or 53 in a thread's arena. That would explain why a few deviations recur. It was not
checked on Linux, nor was the reason why the 24.04 image yields a zero and 26.04 does not.

## Evidence

On the M3 Max, scratch copies of `cubecl-cpu` and `cubecl-std` (`[patch.crates-io]`, not
kept) reported every zero integer divisor in generated code and set the word that follows a
launch's metadata:

| Word after the metadata | Result |
|---|---|
| Untouched | Only this copy divides by zero, from the first forward on (launch 81 of 2,813); the logits are right |
| 0, with a trap on zero divisors | Killed by SIGFPE at that launch (exit status 136) |
| 37 or 53 after some of a forward's four copies | 28 of the 29 wrong figures in the table above, to the digits printed. The exception is `4.03e-3` in run 47875964138 |
| 49 or 65 after every launch | The full forwards are wrong and the cached run is right, as in CI |
| 81 or `u32::MAX` after every launch | Everything is right |
| 0 (with the trap), 1, 37, or 53 after every launch, with report 15's patch | Everything is right, and nothing divides by zero |

CI also prints the `stateless` figure in full: `3.184271e-2` in eleven runs (here
`3.1842723e-2`, from 37 after the first layer's queries) and `3.044039e-3` in one (here
`3.0440092e-3`, from 37 after both layers' keys). Both differences are one unit in the last
place of the logits compared.

## Corrections to the first version of this report

- It ruled out `copy_perpendicular`, because a probe on the host never saw its quotients
  `shape(last) / vector_size` and `stride(axis) / vector_size` reach zero. The zero divisor
  is another one, read inside the kernel.
- It proposed isolating the kernel on the SCC. The `cpu` feature cannot be built there
  directly: `scc1` runs AlmaLinux 8.10 with glibc 2.28, and the prebuilt LLVM needs 2.34
  ([SUPPORT.md](../../SUPPORT.md#host-requirement-of-the-cpu-feature)). It would take a
  container with a newer userland, and is no longer needed.

## Next step

Nothing to file. After moving the pin to Burn 0.22 the case should pass on x86-64, and CI
then reports that it "was expected to fail on this host but passed". Take it out of
`EXPECTED_FAILURES` in `.github/workflows/ci.yml` at that point.
