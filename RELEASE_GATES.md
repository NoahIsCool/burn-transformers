# Executable v0.1 release gates

The release candidate targets **Qwen3.5-0.8B and FLAN-T5-small**. Larger
implemented families remain experimental. This checklist supplements
[RELEASING.md](RELEASING.md); a green source check does not promote a checkpoint,
publish an archive, or waive any real-weight gate.

## Required development checks

The source gate runs the [comprehensive authored-item documentation check](scripts/coverage-layout/README.md#comprehensive-authored-item-standards)
with `--standards`. It requires literal `///` declarations and `//!` module
documentation, including private types, members, constants, and tests. It rejects
inline unit-test bodies in production modules; nested integration-harness tests
retain their separate placement policy. The source-bound schema 2 report states
the limits of macro inspection; generated declarations are outside the authored
scope. This check supplements compiler-enforced public documentation and review
of mathematical explanations. The raw helper and wrapper retain their legacy
default mode for callers that explicitly need the earlier policy.

Every compile-capable release command records a fresh local storage preflight
and stops below 20 GiB. Explicit target overrides remain visible in the report;
the runner does not delete files or silently relocate build storage.

The [coding-standards source validation](acceptance/measurements/coding-standards-validation-20260910/README.md)
passes all 35 current checks at `af95066`, including Rust 1.92/stable and
Metal/CUDA/ROCm compilation. The [separate coverage record](acceptance/measurements/coding-standards-coverage-20260910/README.md)
passes the unchanged thresholds with qualified whole-test-file exclusions:
39,578 / 43,778 lines (90.406140%) crate-wide and 18,322 / 19,255 (95.154505%)
shared/core. No new exclusions or lowered thresholds were introduced to reach
these results. This bounded line diagnostic does not claim macro closure,
production-only coverage, or branch coverage. Earlier failures and unrun
checkpoint/hardware checks remain explicit in the records.

## Integrated source validation

At `f4c56c4` (the final integrated source of the polish cycle) the full source
gate passed: `cargo fmt`, warning-denied Clippy with all features, 3,604 tests
with default features and 3,920 with `std,flex,tokenizers,chat-templates,autodiff,train`
(all targets, 0 failures), 14 doctests including the guides' Rust snippets,
feature-minimal builds, the Rust 1.92 check, warning-denied public and
private rustdoc, the documentation audit (0 gaps in 22,780 authored items),
the fuzz harness tests, 441 Python tooling tests, and every Verus harness of
that revision.

Coverage was measured on that source with `cargo +nightly llvm-cov --branch`
over the library and integration tests (`std,flex,tokenizers,chat-templates,autodiff`),
counting production files only (sibling `*_tests.rs` files, test oracles, and
test support excluded): **97.31% of lines and 95.35% of branches crate-wide**,
96.85% / 96.05% for shared/core (`src/` outside `src/models/`), and
97.81% / 94.33% for the model families. Before the polish cycle's coverage
work (`2816989`) the same measurement gave 93.55% / 90.17% crate-wide and
95.25% / 93.09% shared/core. This is a direct native measurement, not the
qualified whole-test-file diagnostic of
[scripts/WHOLE_FILE_COVERAGE.md](scripts/WHOLE_FILE_COVERAGE.md), which has not
been re-run on this source. The largest remaining gaps are I/O-failure
branches of the Burnpack and checkpoint writers that need a fault-injecting
file abstraction.

## Checks added since v0.1

These commands cover the work recorded in the
[changelog](CHANGELOG.md#unreleased). Unless stated, they run on Flex and need
no downloads. Set `CARGO_TARGET_DIR` when the default target directory fails the
storage preflight.

```sh
cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked                                   # unit, integration, tiny goldens, doctests
cargo test --locked --features autodiff --lib         # gradient smoke tests
cargo test --locked --test verus_harness              # proof-harness structure, no Verus needed
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
python3 -m unittest discover -s scripts/tests -v       # Python 3.11+; see below
```

The Python tooling tests need Python 3.11 or newer and the maintainer's pinned
reference environment: nine of them verify the installed PyTorch 2.10.0 and
Transformers 5.2.0 wheels and their provenance, so they error on any other
host. `.github/workflows/ci.yml` lists those nine by test ID and skips only
them on its clean runner; the source and package gates run all of them. The
Nemotron-H record tests read files at the commits their evidence names, so
they need the whole history (a shallow clone fails six of them), and the
envelope derivation tests are skipped without NumPy, which CI installs.

**Tiny reference goldens** run inside `cargo test`:
`tiny_goldens_llama` (seven Llama-family cases), `tiny_goldens_gemma`,
`tiny_goldens_gpt_oss`, `tiny_goldens_deepseek` (one DeepSeek-V2 and five
DeepSeek-V3 cases), `deepseek_activations` (every activation of three of these
DeepSeek checkpoints, in cached calls and in one complete pass, with edits of
every kind), and `tiny_goldens_fp8` (DeepSeek-V3, Qwen3, and Qwen3-MoE stored in
FP8), each against Transformers 5.2.0 / PyTorch 2.10.0 at an F32 tolerance of
`1e-5`. For `deepseek-v3-pruned` the generator gives the experts of
pruned groups the score of DeepSeek's own code, minus infinity instead of zero,
and records that in the golden. The FP8 cases have further references for the
decoded weights rounded to BF16 and to F16 and, for Qwen3-MoE, packed to Q8 and
to Q4. The checks also run, ignored, on Metal and CUDA, except those of packed
weights, and the first three suites on Burn's CubeCL CPU backend ("CubeCL CPU
parity" below):

```sh
cargo test --locked --features metal --test tiny_goldens_llama --test tiny_goldens_gemma \
  --test tiny_goldens_gpt_oss --test tiny_goldens_deepseek --test deepseek_activations \
  --test tiny_goldens_fp8 -- --ignored --nocapture --test-threads 1
cargo test --locked --features cuda --test tiny_goldens_llama --test tiny_goldens_gemma \
  --test tiny_goldens_gpt_oss --test tiny_goldens_deepseek --test deepseek_activations \
  --test tiny_goldens_fp8 -- --ignored --nocapture --test-threads 1
cargo test --locked --features cpu --test tiny_goldens_llama --test tiny_goldens_gemma \
  --test tiny_goldens_gpt_oss cpu:: -- --ignored --nocapture --test-threads 1
```

An accelerator that multiplies F32 matrices in F32 (Metal, CUDA below
compute capability 8.0) is held to `1e-5 + 1e-5 · magnitude`, because hidden
states reach magnitude 8 where an absolute `1e-5` is below F32 noise: on an
Apple M3 Max the largest deviations are `3.6e-6` for logits and `1.14e-5` for
a `gemma2` hidden state of magnitude `7.0`. A CUDA GPU that rounds F32 matrix
inputs to TF32 is held to `1e-2 + 1e-2 · magnitude`. The goldens record the
greedy continuation's tokens but not its logits, so each greedy step is
decided on the run's own top-2 margin: it is compared when that margin
exceeds twice the largest allowance a reference within the bound could have
(`Bound::allowed_for_actual_scale` in `tests/support/backend_numerics.rs`),
which forces the reference's token, and skipped as a tie otherwise. At least
two of each case's six steps must be compared on every backend. Flex compares
all six of every case (smallest margin `9.4e-4`); under the TF32 bound the
threshold stays below `0.056`, which Flex's margins clear at four to six
steps per case. On CUDA (campaigns of [December 24](#cuda-campaign-december-24)
and [January 2](#cuda-campaign-january-2), with equal figures) the
largest deviations are `2.9e-3` for logits and `1.3e-2` for an `olmo2` hidden
state of magnitude `7.8` on an L40S, which uses TF32, and `1.1e-6` and
`3.7e-6` on a Tesla V100, which multiplies in F32. On an accelerator the FP8
cases must also get the parameters that Flex gets, bit for bit: in F32, in F16,
and on CUDA in BF16, which `DTypePolicy::Auto` selects there. That holds on an
Apple M3 Max, an NVIDIA RTX 3090, and the L40S, and in F32 and F16 on the V100.
Regenerate fixtures only deliberately, with those exact package versions:

```sh
python3 -I scripts/generate_tiny_goldens.py --output tests/fixtures/tiny_goldens [--case NAME ...]
python3 -I scripts/generate_deepseek_activations.py [--check]
```

**Activations inside other families.** Logits cannot show whether an activation point holds
what its name says, or whether an edit acts as it does in the official model.
`deepseek_activations` above checks this for DeepSeek, and two more comparisons for other
families. They also run inside `cargo test`, on Flex and in F32:

- `expert_activations` runs tiny Qwen3-MoE and gpt-oss models on a padded batch, as a whole and
  as a prompt with three single tokens, without an edit and with one at each kind of point. The
  largest of the 8,916 differences from Transformers 5.2.0 is `1.6e-7` of the sum of an
  activation's absolute values. The limit is `1e-6`.
- `official_activations_and_edits_are_reproduced`, a unit test of Qwen3.5 and of Nemotron-H,
  compares every activation at every token, and the logits after an edit at each point. Its
  21,348 checksums differ by at most `1.3e-5` from Transformers 5.2.0 (Qwen3.5) and from the
  commit of Transformers that the library's Nemotron-H follows. The limit is `1e-4`.

The models have weights from a formula, and the fixtures hold checksums. Regenerate them only
deliberately, with the versions that they name:

```sh
python3 -I scripts/generate_expert_activations.py --output tests/fixtures/expert_activations.json
python3 -I scripts/generate_hook_goldens.py --output tests/fixtures/hook_goldens \
  [--transformers-source CHECKOUT_DIR]
```

**Published FP8 checkpoints.** No published FP8 weights have been run. Without
them, the complete load plan of a checkpoint can be checked: every name, shape,
and dtype, the grids of scales, and the total size.

```sh
TRANSFORMERS_FP8_HEADERS_DIR=/path/to/headers cargo test --locked --lib \
  published_checkpoints_are_planned -- --ignored --nocapture
```

The folder has one folder for each checkpoint. That holds the published
`config.json` and index and, for each shard, a file `<shard>.header` with its
first `8 + n` bytes, where `n` is the little-endian number in the first eight.
HTTP range requests fetch them without the weights. The
[status page](ARCHITECTURE_COMPATIBILITY.md#fp8-checkpoints) lists the planned
checkpoints with their revisions.

**Low-rank adapter goldens** (`lora_goldens`, also part of `cargo test`)
compare thirteen tiny models with two adapters each, written by PEFT 0.18.1 on
the same Transformers and PyTorch: without adapters, attached, both at once,
by batch row, and merged. Transformers 5.2.0 has neither Nemotron-H nor Muse
Glimmer; `nemotron-h` and `muse-glimmer` use its commit `cfa309cfa34b`, like the
references of those checkpoints. The F32 tolerance is `1e-5`; the largest
measured deviation is `4.9e-6` (`qwen3-5` with both adapters, x86-64). BF16 and
F16 runs of the other eleven follow the half-precision rule
[below](#experimental-real-checkpoint-gates), with the deviations of the official
graphs stored in the fixtures. An x86-64 CPU (Intel Core i9-10900KF, 2026-12-25)
meets both, with an F16 ratio of up to 1.68 where 1.7 is allowed (`gpt-oss`). On
AArch64 CPUs with FP16 arithmetic the tests print the F16 deviations without
judging them: Flex keeps F16 partial sums there
([report 6](docs/upstream/06-gemm-layout-dependent-accumulation.md)), which no
rule here describes, and the models without adapters already leave the F16
envelope. BF16 runs are judged on every CPU.

The other two run in F32 only. For Nemotron-H the rule is not adopted
([record](NEMOTRON_H_ACCEPTANCE.md)). For the tiny Muse Glimmer model it does not
hold among the official graphs themselves: in BF16 one of them deviates 1.58 times
as much as the others, where 1.5 is allowed. Against that envelope this library
would pass in BF16 and fail in F16 in one row of eight, whose ratio is 1.90 with
both adapters and 1.55 without any (1.7 is allowed).

No accelerator has run these goldens. The adapted cases of the accelerator parity
suite below compare every family with Flex while its projections carry adapters,
and DeepSeek-V2 once more with its matrices packed to Q8 and Q4.
They pass on an RTX 3090 with Burn's own CUDA kernels (2026-12-25). Its F32 products
use TF32 inputs, for which this suite allows `1e-2` plus `1e-2` of the logit scale: the
largest deviation is `3.7e-2` at a scale of `35.3` (SmolLM3), and `3.8e-3` at a scale of
`2.4` for the packed model. An L40S gives the same figures, and a Tesla V100, which
multiplies in F32, deviates by at most `2.8e-5` and `1.1e-6` in these two cases
([campaign of January 2](#cuda-campaign-january-2)). On Metal (Apple M3 Max, 2026-12-25)
they pass as well: at most
`1.8e-5` at a scale of `24.7` (Llama with bias and tied embeddings), and `1.3e-6` at a scale of `2.4` for the
packed model. ROCm and the CubeCL CPU backend have not run them.

Regenerate the fixtures only deliberately, on a Mac with those exact package
versions. PEFT must also accept the adapters that this library writes. The cases
`nemotron-h` and `muse-glimmer` run only with `--transformers-source CHECKOUT_DIR`, a
checkout of the commit above, and the others only without it:

```sh
python3 -I scripts/generate_lora_goldens.py --output tests/fixtures/lora_goldens [--case NAME ...]
TRANSFORMERS_LORA_EXPORT=FOLDER cargo test --locked --test lora_goldens export -- --ignored
python3 -I scripts/generate_lora_goldens.py --verify FOLDER
```

**Accelerator parity.** `tests/backend_parity.rs` installs the seeded
parameters of a tiny model of every executable family (T5, GPT-2, GPT-NeoX,
the seven Llama-family configurations, Gemma 2 and 3, gpt-oss, Qwen3.5,
Qwen3-MoE, DeepSeek-V2, Muse Glimmer, Nemotron-H, and modular causal and
encoder-decoder models, one of them with single-head mixers) into the same
model on an accelerator and compares its stateless, ragged left-padded, and
cached prefill-plus-decode logits with Flex, as well as the recurrent and
chunked kernels of the gated delta rule and of Mamba-2. The cached runs read
three batches: rows of different lengths, full rows after a prompt of one
token, and rows whose prompt holds one token each in different columns. Its
Flex run is part of `cargo test`; the accelerator tests are ignored:

```sh
cargo test --locked --features metal,autodiff --test backend_parity -- --ignored --nocapture --test-threads 1
cargo test --locked --features cuda,autodiff --test backend_parity -- --ignored --nocapture --test-threads 1
```

Two of the Llama-family models run once more with an added layer
(`extension::AttentionLayer`) in the place of every attention.

Hooks and backward passes have cases of their own, because no logit shows
their errors. For every family with hooks in cached passes, the suite captures
each point of the catalog in one complete pass and in the three cached runs,
with and without an edit at every point and with and without the attention
matrices. With the `autodiff` feature it also differentiates a weighted sum of
the logits, for every causal model, and compares the gradients at every point
and of every parameter: over the ragged batch, over a single column, and
through the cache. These cases have the same bounds as the logits. On an Apple
M3 Max the largest relative deviation of an activation is `3.9e-6` (attention
scores of Gemma 2) and of a gradient `1.8e-5` (at a decay of Qwen3.5's delta
rule).

On a GPU with TF32 products a few gradients move farther than the logits do,
because backward passes amplify roundings: in a tiny Qwen3.5, rounding the weights
alone moves one gradient by a fifth of its size on the CPU. Where such a GPU exceeds
the bound, the test measures on Flex how far weight roundings move that gradient, and
accepts at most twice as much. An RTX 3090 and an L40S each need this for 27 of 10,954
gradients, all of them in Qwen3.5 and Muse Glimmer. The 18,688 activations stay within
22 % of the bound on both. A Tesla V100, which multiplies in F32, stays within its bound
everywhere.

Each accelerator test first probes how its device multiplies F32 matrices.
Metal, and CUDA GPUs below compute capability 8.0, multiply in F32 and must
stay within `2e-5 + 2e-5 · scale` of Flex; on an Apple M3 Max the largest
Metal deviation is `9.7e-6` (Gemma 2, logit scale 25.6) and the largest
relative one `1.2e-6`. On CUDA GPUs of compute capability 8.0 and newer,
Burn 0.21 rounds F32 matrix inputs to TF32, so those runs are held to
`1e-2 + 1e-2 · scale` (derived in `tests/support/backend_numerics.rs` for
the suite's pinned random weights; other draws of the same tiny models can
exceed it) and qualify execution rather than F32 numerics. An L40S stays within
`1.0e-2` (Gemma 3, logit scale 37.9; the largest relative deviation is
`1.8e-3`), and a Tesla V100, held to the F32 bound, within `7.6e-6` (relative
`9.4e-7`; [CUDA campaign of January 2](#cuda-campaign-january-2)). In the
[campaign of December 24](#cuda-campaign-december-24), before the second and
third cached batch and the Mamba-2 kernels were added, the L40S stayed within
`9.9e-3`. The suite found four defects on CubeCL backends that
every CPU test missed: two in DeltaNet, one in Mamba-2, and one in the
key-value cache (see the changelog).

**CubeCL CPU parity.** Burn's CubeCL CPU backend (the `cpu` feature; see
SUPPORT.md for its host requirement) compiles the same `burn-cubecl` kernels
to host code, so `tests/backend_parity.rs` and three of the tiny-golden suites
run their Metal checks on it too, each after asserting with the matrix probe
that it multiplies in F32. Its delta-rule case is part of
`cargo test --features cpu` and fails if `layout::insert_axis` calls Burn's own
`unsqueeze_dim`; `tests/burn_contracts.rs` pins the upstream reshape decisions
that make this function necessary, and two router unit tests check the top-k on
CubeCL's reduction. Five more lib
tests are in the `cubecl_cpu` modules of `src/moe/hooks_tests.rs`, which checks
the activation points of an expert layer against their equations, and of
`src/delta_net_tests.rs` and `src/mamba2_tests.rs`, which compare the recurrent
mixers with Flex, also where a view ends in an axis of size one: a head, state,
or chunk of one element, and one column of a mask or of a convolution history.
With the `autodiff` feature those two modules also compare the gradient of a
text of one token, which Burn 0.21's own convolution would misread.
These five and the family and golden cases are ignored because they take
minutes (the backend compiles every kernel shape with LLVM at first launch: on
the Apple M3 Max, debug, one test thread, the parity cases took 405 to 420 s
with one cached run per model instead of today's three, the golden modules
73 s, and the delta-rule guard alone about 70 s). CI's `cpu-parity` job runs
every passing case on `ubuntu-latest`, apart from the ordinary test job so that
this build and run cannot time out or fill the disk of the other Linux tests;
it builds (`--no-run`) and runs in separate steps, each test in its own
process. Locally, the same selection is:

```sh
cargo test --locked --no-default-features --features std,flex,cpu,autodiff \
  --lib --test backend_parity --test tiny_goldens_llama --test tiny_goldens_gemma \
  --test tiny_goldens_gpt_oss --test serving_backends \
  cpu -- --include-ignored --nocapture --test-threads 1 \
  --skip cpu_nemotron_h_matches_flex --skip cpu_modular_causal_matches_flex \
  --skip cpu_mamba2_kernels_match_flex --skip cpu_reshaped_strided_views_match_flex
```

With `e999943`'s Rust sources and a warm build, two runs of that selection,
each sharing the Mac with other builds or a real-checkpoint job, passed 28
tests in 490 and 479 s of wall time and 4380 and 3932 s of CPU time (user plus
system; `/usr/bin/time -l`), eight to nine of the Mac's 14 cores on average.
On the runner's 4 vCPUs the same work takes about three times as long (22 to
28 min, below), so the job has its own 90-minute limit.

The parity cases stay within the F32 bound: largest deviation `6.7e-6`
(SmolLM3 and Gemma 3 text, logit scales `37.5` and `37.9`), `5.7e-6` for
Gemma 2 and the tied Llama, `1.0e-6` for OLMo 2, `9.5e-7` for T5, at most
`4.8e-7` elsewhere, largest relative `9.2e-7`, and `6e-8` for the delta-rule
kernels. The goldens stay within `1e-5 + 1e-5 · magnitude`: logits `2.3e-6`
(`gemma2`), hidden states `5.7e-6` (`gemma2`, magnitude `7.9`), gpt-oss's
load-balancing loss `2.4e-7`, and all six greedy steps of every case decisive.
The three skipped tests fail on Burn 0.21: the CubeCL CPU backend copies a
reshape of a transposed or expanded view at the wrong coordinates, which
moves Nemotron-H's and the modular causal decoders' logits by up to `0.58`;
cubecl-std 0.11 (Burn 0.22) fixes it, and with that fix applied both pass at
`2.8e-7` ([docs/upstream/15](docs/upstream/15-cubecl-cpu-reshape-copy.md)).
`cpu_reshaped_strided_views_match_flex` is the reproducer. These numbers are
from the Mac at `93cef3c` (two runs, identical deviations), and the second
timed run above, at `430e0d4` with `--nocapture`, reproduced each of them.
On GitHub's x86-64 `ubuntu-latest` runner, at `76ae7ab` and again at
`04d9881`, the router tests, the delta-rule kernels, Gemma, GPT-2, GPT-NeoX,
gpt-oss, Qwen3.5, Qwen3-MoE, and the three golden modules (17 tests) passed
with the Mac's deviations to within a few F32 units, and then the DeepSeek-V2
case killed the test process with SIGFPE. The run at `04d9881` took 4 min to
build without a Rust cache and 13.6 min to test, and left 96 GB of the runner's
145 GB free. Since then the job runs each test in its own process, and all the
others, now with the Llama family, Muse Glimmer, the modular encoder-decoder,
and T5, passed in each of the 16 runs completed by 2026-12-22 (31 tests; 22 to
28 min of testing, DeepSeek-V2 included). DeepSeek-V2 has never passed there.
It died of SIGFPE in all seven runs until 2026-10-19; in all twelve since
2026-10-26, when the runner image became Ubuntu 26.04, it finished with wrong
logits, which differ between runs and miss Flex by up to `3.2e-2` (bound
`3.5e-5`). Both come from the copy defect above, which spares this case on the
Mac only by luck
([docs/upstream/17](docs/upstream/17-cubecl-cpu-x86-sigfpe.md)). The job
expects these two failures and fails on any other; if the case passes, it only
prints a notice.

**Sparse dictionaries.** `tests/sparse_dictionary_goldens.rs` loads every
published format and compares it with an independent implementation.
`tests/sparse_dictionary_backends.rs` compares a backend with Flex: all
operations and gradients, and dictionaries that act inside a small model, in
one pass and in cached passes. Their Flex runs are part of `cargo test`; the
accelerator tests are ignored and use the bounds of the tiny goldens:

```sh
cargo test --locked --features metal,autodiff --test sparse_dictionary_goldens \
  --test sparse_dictionary_backends metal -- --ignored --nocapture --test-threads 1
cargo test --locked --features cuda,autodiff --test sparse_dictionary_goldens \
  --test sparse_dictionary_backends cuda -- --ignored --nocapture --test-threads 1
```

The second suite uses multiples of 1/64, whose matrix products are exact even
in TF32. A dictionary that does not normalize its input must therefore choose
exactly the same features on every backend. On an RTX 3090 (compute capability
8.6, TF32; driver 595.58.03, NVRTC 12.4) with `src/` tree `a732306b8525` all
tests passed. Relative to the largest magnitude of the compared values,
dictionaries by themselves deviated by at most `5.5e-4` and those inside the
model by `1.1e-3`. The formats stayed within `4.9e-3` of their reference
values. Metal multiplies in F32 and is held to the F32 bound: on an Apple M3 Max
all tests passed, with relative deviations of at most `2.0e-7` for dictionaries
by themselves and `4.9e-7` inside the model, and the formats within `1.7e-6` of
their reference values.

**Decode states on accelerators.** `src/cache/tensor/state_model_tests.rs`
sends small decode states through random histories of steps, transactions,
forks, row copies, clears, and reorders, and compares everything that can be
read from them with a plain model of the contents. The numbers must be equal,
on every backend. Flex runs these histories in every `cargo test`. The GPU
backends and CubeCL CPU read the device for each comparison, so there the test
is ignored by default and takes 12 histories of each of its two kinds;
`PROPTEST_CASES` sets another number:

```sh
cargo test --locked --features metal --lib model_tests::accelerators -- --ignored --test-threads 1
cargo test --locked --features cuda --lib model_tests::accelerators -- --ignored --test-threads 1
```

400 histories of each kind passed on CUDA (GeForce RTX 3090, driver 595.58,
2026-12-25, in 98 s) and on CubeCL CPU (Apple M3 Max, 2026-12-24, in 177 s next
to other work), and 100 of each kind on Metal (Apple M3 Max, 2027-01-01, in
728 s next to other work), all with debug builds and F32. The CubeCL CPU
selection above includes the test.

**Serving on accelerators.** `tests/serving_backends.rs` runs the engine of
`transformers::serving` on an accelerator: three tiny models (full attention, a
sliding window, a recurrent hybrid) answer nine requests each, which share
rows, model calls, and prompts, once with free rows beside the engine's slots
and once without. Flex computes the scores for every prefix that was served,
and each token must be one that these scores justify within the bounds of the
parity suite above, for greedy, penalized, and sampled requests, the last with
and without top-k, top-p, and min-p filters. GPUs get the weights in the memory
order of a loaded checkpoint, because the choice of a kernel may depend on it.
The suite also requires that an allocation that fails is noticed, which Burn
0.21 does not report
([docs/upstream/22](docs/upstream/22-cubecl-lost-allocations.md)). Its Flex run
is part of `cargo test`:

```sh
cargo test --locked --features metal --test serving_backends -- --ignored --nocapture --test-threads 1
cargo test --locked --features cuda --test serving_backends -- --ignored --nocapture --test-threads 1
```

The suite prints how many tokens were decisive, that is, how many the scores
allowed no other token for. It passed in F32

- on CUDA (GeForce RTX 3090, 2026-12-25) with 132 of 312 decisive, because this
  GPU rounds the inputs of F32 products to TF32 and gets the wider bound; with
  tensor cores switched off in CubeCL, all 312 were decisive;
- on CubeCL CPU (x86-64 Linux, 2026-12-25, in nine minutes next to other work),
  which serves with free rows only and without filters, with 155 of 156;
- on Metal (Apple M3 Max, 2027-01-01) with all 312 decisive.

**Property suites** honor `PROPTEST_CASES`; release qualification runs them
with a larger budget:

```sh
PROPTEST_CASES=20000 cargo test --locked --release \
  --test generation_properties --test rope_properties --test connectivity_properties
```

**Verus.** Every harness must verify with the pinned release, and each
harness's verified count must equal the one recorded in the
[harness table](verus/README.md#harnesses): 27 harnesses, 3,529 verified,
0 errors. The gate checks the prover version, runs every harness
with `--no-cheating`, compares the counts, and writes `verus.json` with the
per-harness counts and the SHA-256 of every harness and included source.
`tensors.rs` is proved from
[assumptions about Burn](verus/README.md#what-the-proofs-assume-about-burn),
which the gate makes the prover list and records in `verus.json`:

```sh
VERUS=/path/to/verus python3 scripts/check_release.py --gate verus
```

CI runs the same gate on every push and pull request that changes `src/`,
`verus/`, the gate, or the workflow. A proof change that alters a count must
update the table in the same commit.

**Fuzzing.** Run bounded campaigns for all eighteen targets listed in
[fuzz/README.md](fuzz/README.md): `configuration`, `index_artifacts`,
`dictionary_files`, `masks_positions`, `cache_transactions`, `generation`,
`experiment_interfaces`, `logits_processing`, `chat_templates`,
`rope_parameters`, `safetensors_headers`, `fp8_matrices`, `gguf_headers`,
`gguf_imports`, `attention_connectivity`, `modular_specs`, `decode_state_files`,
and `peft_adapters`. [fuzz/CAMPAIGNS.md](fuzz/CAMPAIGNS.md) records them.
`dictionary_files`, `fp8_matrices`, the two GGUF targets, `cache_transactions`,
`generation`, `logits_processing`, `decode_state_files`, and `peft_adapters` ran
with AddressSanitizer on Linux. `chat_templates`, `rope_parameters`,
`safetensors_headers`, `attention_connectivity`, and `modular_specs` ran without
a sanitizer, because the nightly AddressSanitizer runtime deadlocks on macOS 27;
their sanitizer requirement stays open until they run on a host where it works.
Open findings are kept as ignored reproducers
(`cargo test --manifest-path fuzz/Cargo.toml --lib -- --ignored`).

### Experimental real-checkpoint gates

These ignored tests compare a local checkpoint with a reference bundle that
[`scripts/generate_causal_lm_reference.py`](scripts/generate_causal_lm_reference.py)
writes from Transformers on CPU with eager attention:

```sh
python3 -I scripts/generate_causal_lm_reference.py --model-dir MODEL_DIR \
  --output BUNDLE_DIR --repository OWNER/NAME --revision COMMIT \
  [--dtype {float32,float64,bfloat16,float16}] [--device {cpu,mps}] [--attn-implementation {eager,sdpa}] \
  [--decode-tokens-from TRUTH] [--prompt-decode] [--num-hidden-layers N] [--prompt TEXT ...] [--greedy-tokens N]
```

Each test verifies the checkpoint/bundle pairing through the bundle's
`config.json` SHA-256, loads strictly, and runs on Flex; adding
`--features metal` repeats the checks on Metal, and `--features cuda` on CUDA
(tests named `cuda_*`). Run them one at a time:

| Gate | Command (after `cargo test --release`) | Environment | Default tolerances |
| --- | --- | --- | --- |
| Llama family | `--test llama_family_artifacts -- --ignored --nocapture --test-threads 1` | `TRANSFORMERS_LLAMA_FAMILY_DIR`, `TRANSFORMERS_LLAMA_FAMILY_REFERENCE_DIR`, `_DECODE_TRUTH_DIR` (cached greedy); optional `_TOLERANCE`, `_MIN_GREEDY`; `_DTYPE` (`f32` default, `bf16`, `f16`), which for half precision needs `_OFFICIAL_DIRS` (four official graphs) and refuses `_TOLERANCE` | F32: `1e-3` absolute logits (F32 drift `7.6e-5` to `3.83e-4` on SmolLM-135M, Qwen3-4B, SmolLM3-3B, and Llama-3.1-8B, Flex and Metal); at least 2 decisive greedy tokens. Qwen2-7B's first-position activations reach about 7,000, so an F32 bundle's own rounding (`1.6e-3`) exceeds the tolerance: qualify it against a `--dtype float64` bundle, where Flex stays within `2.9e-4` and Metal reaches `1.9e-3` at one first-position logit, run with `TRANSFORMERS_LLAMA_FAMILY_TOLERANCE=2.5e-3`. Half precision: per prompt `s_max` and `s_mean` times the envelope of the four official graphs' deviation from the same F32 or F64 bundle (BF16 `1.5`/`1.3`, F16 `1.7`/`1.7`; see below) |
| Gemma | `--test gemma_artifacts -- --ignored --nocapture --test-threads 1` | `TRANSFORMERS_GEMMA_DIR`, `TRANSFORMERS_GEMMA_REFERENCE_DIR`, `TRANSFORMERS_GEMMA_LONG_REFERENCE_DIR`, `_DECODE_TRUTH_DIR` and `_LONG_DECODE_TRUTH_DIR` (cached tests); optional `_TOLERANCE`, `_LONG_TOLERANCE`, `_MIN_GREEDY`; `_DTYPE` (`f32` default, `bf16`; `f16` expects the library's Gemma 3 refusal, and with `_RANGE_HAZARDS=accept` evaluates the faithful graph and fails), which for BF16 needs `_OFFICIAL_DIRS` and `_LONG_OFFICIAL_DIRS`, and in half precision refuses both tolerances | F32: `1e-3`; `5e-3` across the sliding window, where Transformers' own eager and SDPA graphs differ by `3.2e-3`. Half precision: the Llama-family rule |
| gpt-oss | `--test gpt_oss_artifacts -- --ignored --nocapture --test-threads 1` | `TRANSFORMERS_GPT_OSS_DIR`, `TRANSFORMERS_GPT_OSS_REFERENCE_DIR`; optional `_DTYPE` (defaults to the bundle's dtype), `_TOLERANCE`, `_MEAN_TOLERANCE`, `_MIN_GREEDY` | F32 run and bundle: `1e-3` max, `1e-4` mean; any half-precision side: `2.7` max, Transformers' own full-model BF16 deviation from the full F32 reference (`2.665`) rounded up, and `0.15` mean, kept from the earlier four-block calibration (the official BF16 mean is at most `0.108`, the crate's Flex/BF16 mean `0.112`) |

Hooks in cached generation have a gate without a reference bundle.
`--test cached_hooks_artifacts` (same options) generates from the checkpoint in
`TRANSFORMERS_CACHED_HOOKS_DIR` with captures, an edit of every generated token,
an attention knockout, and, in a model with recurrences, a prompt token at which
the first of them forgets. It then compares all captures and tokens with one
stateless pass over the same text. `TRANSFORMERS_CACHED_HOOKS_DTYPE` is `f32`
(default), `f16`, or `bf16`. The root-mean-square difference of a capture,
relative to its own root-mean-square value, may be `1e-5` in F32. In half
precision, or where the device multiplies matrices in TF32, it may be three
times what the stateless pass changes there when its embedding moves by one unit
in the last place. The test's documentation lists the differences of SmolLM-135M
and Qwen3.5-0.8B on Flex and Metal. The first three layers of DeepSeek-V2-Lite (one
dense, two sparse) also pass on Flex on x86-64: the largest differences are `5.4e-7`
in F32, `6.4e-3` in BF16, and `6.1e-3` in F16. So do the first two layers of
Qwen3-30B-A3B (both sparse, with a vocabulary cut to 16,384 tokens): `5.1e-7` in F32,
`1.4e-3` in BF16, and `1.8e-3` in F16.

The points inside recurrent mixers and experts have gates without a bundle as well.
They are ignored unit tests, because they need the crate's F64 evaluation of the
equations:

```sh
TRANSFORMERS_QWEN35_DIR=DIR cargo test --release --lib \
  recurrence_points_of_a_checkpoint -- --ignored
TRANSFORMERS_QWEN3_MOE_DIR=DIR cargo test --release --lib \
  qwen3_moe::model::tests::expert_points_of_a_checkpoint -- --ignored
TRANSFORMERS_DEEPSEEK_V2_DIR=DIR cargo test --release --lib \
  deepseek_v2::model::hooks::tests::expert_points_of_a_checkpoint -- --ignored
```

They run two padded texts through the checkpoint, in F32 on Flex and one block at a
time. In each layer they compare what the points show with the equations at the same
input (for experts, also at the same router scores), and then what the layer returns
after a change at a point. A vector may deviate by `1e-5`, relative to its largest
number if that exceeds one.

In F32, Qwen3-30B-A3B takes 122 GB and DeepSeek-V2-Lite 63 GB. Their tests accept a
folder with only the first layers: a copy of `config.json` with a smaller
`num_hidden_layers`, and one `model.safetensors` without the tensors of the other
layers. On December 24, 2026, on x86-64 Linux, at commit `2ea2b3be` of the branch
that added these points, with the revisions pinned in
[ARCHITECTURES.md](ARCHITECTURES.md), the largest deviations were:

| Checkpoint | Layers compared | Points | Largest deviation |
| --- | --- | --- | --- |
| Qwen3.5-0.8B | all 18 recurrent ones | recurrence | `4.6e-6` |
| Qwen3-30B-A3B | the first 2 | experts | `2.0e-6` |
| DeepSeek-V2-Lite | the first 2 sparse ones | experts | `1.9e-6` |

Every cached-greedy check feeds the reference's tokens back and compares each
step whose reference top-2 margin exceeds twice the absolute tolerance; a
closer race is a tie at that tolerance and is skipped, not a reason to stop
(`check_teacher_forced_greedy` in `tests/support/backend_numerics.rs`). The
minimum counts decisive steps over the whole continuation. At the F32
defaults every step of the pinned F32 and F64 bundles is decisive, so the
F32 results below are unchanged. Under half-precision or TF32 tolerances,
stopping at the first tie used to end comparisons early, and the full BF16
gpt-oss-20b bundle (first margin `3.0625`, a tie at `2τ = 5`) could not meet
the default minimum on any backend. It now compares its five decisive steps.
At source `16822a0` (Apple M3 Max, default tolerances and minimum, bundle
`reference.json` SHA-256
`9a7891117900c5b90e049ce51616ce68ade3132d95ff4a1a5fa460da14660eac`,
2026-10-17), `flex_cached_greedy_matches_the_reference` in BF16 and
`metal_cached_greedy_matches_the_reference` with
`TRANSFORMERS_GPT_OSS_DTYPE=f16` each match all five and skip 27 ties, in 57
and 60 seconds; the Metal run's peak memory footprint was 50.6 GB. Only these
greedy checks were run; the bundle's prompt, batched, and long-prompt checks
have not been recorded on this source. The same source reproduces every
greedy token of the pinned F32 bundles through the shared helper: SmolLM-135M
on Flex and Metal (32 of 32), gemma-3-4b-it on Metal (32 of 32, and 8 of 8
for the long-context bundle), and the one-block gpt-oss F32 bundle on Flex
(32 of 32), each with no ties.

Low-rank adapters have a gate of their own. PEFT 0.18.1 trains an adapter on a
local checkpoint for a few steps, and the bundle records its F32 logits and
greedy tokens, attached and merged. With `--half-precision`, on a Mac, it also
holds the deviations of the official BF16 and F16 graphs with the adapter:

```sh
python3 -I scripts/generate_lora_reference.py --half-precision --model-dir MODEL_DIR \
  --output BUNDLE_DIR --repository OWNER/NAME --revision COMMIT
# TRANSFORMERS_LORA_DTYPE is f32 (default), bf16, or f16. An F32 run on a CUDA GPU that
# uses TF32 also needs TRANSFORMERS_LORA_TOLERANCE, which the run below set to 0.2.
TRANSFORMERS_LORA_DIR=MODEL_DIR TRANSFORMERS_LORA_REFERENCE_DIR=BUNDLE_DIR \
  TRANSFORMERS_LORA_DTYPE=f32 cargo test --release \
  --test lora_artifacts -- --ignored --nocapture --test-threads 1
```

F32 logits may differ by `1e-3`, as for the Llama family, and half-precision
logits by the rule above. The gate passes on Flex in all three dtypes for
SmolLM-135M (weights SHA-256 `c7a387d6fe81ca6d...`) with rank 8 on `q_proj`,
`v_proj`, and `down_proj` of all 30 layers (Intel Core i9-10900KF, 2026-12-25):

| Dtype | Largest deviation of a logit, attached / merged | Allowed for that prompt | Greedy steps compared, attached / merged |
|---|---|---|---|
| F32 | `1.5e-4` / `3.9e-4` | `1e-3` | 32 / 32 of 32 |
| BF16 | `1.77` / `2.80` | `4.16` / `3.36` | 18 / 17 of 32 |
| F16 | `0.22` / `0.21` | `0.47` / `0.35` | 23 / 25 of 32 |

Every compared greedy token matches; the other steps of the half-precision runs
are ties, whose margin is too small for the allowed deviation to decide them. In
F32 an Apple M3 Max deviates by at most `2.0e-4` (a debug build whose numeric
crates were optimized) and matches the 32 tokens as well.

An RTX 3090 does not pass this gate (CUDA, 2026-12-25). Every greedy token that its
runs compare matches, attached and merged, in all three dtypes: 25 of 32 steps in
F32, and as many as on Flex in BF16 and F16. The logits leave their limits, some of
them barely, and the test stops at the first prompt that does:

| Dtype | Within the limits | First prompt beyond them |
|---|---|---|
| F32 with TF32 inputs | attached: at most `0.11` of `0.2` | merged, prompt 0: `0.2011` of `0.2` |
| BF16 | none | attached, prompt 0: mean `0.2225` of `0.2224`, largest `1.18` of `1.51` |
| F16 | attached, prompts 0 and 1 | attached, prompt 2: mean `0.0381` of `0.0349`, largest `0.59` of `0.69` |

The F32 limit is the one that `scripts/cuda/gpu.sh` sets for this checkpoint without
adapters. Its F16 run without adapters fails on an L40S as well, in the CUDA campaigns of
[December 24](#cuda-campaign-december-24) and [January 2](#cuda-campaign-january-2),
which examine why. The causes here are
not examined. One difference is known: the base weights are exact in BF16, so TF32
products do not round them, but they do round merged weights.

These runs on the RTX 3090 came before pull request 23, with which F16 and BF16 models
compute attention in F32 (January 2, 2027). The gate has not run on CUDA since, so its
rows for BF16 and F16 describe the attention of December.

On Metal (Apple M3 Max, 2026-12-25) the gate passes in F32 and F16. F32 logits
deviate by at most `1.3e-4`, attached and merged, and all 32 greedy tokens match.
In F16 the largest deviation is `0.42` of `0.69` attached and `0.33` of `0.34`
merged, and the 23 and 25 steps that are compared match. Burn's Metal backend
stores no BF16, so a load in that dtype ends with an error.

The Gemma long-context bundle and the gpt-oss truncated bundles are described
in each test's module documentation, which also records the measured results.
Qualify half-precision gpt-oss runs (including Metal F16, with
`TRANSFORMERS_GPT_OSS_DTYPE=f16`) against an F32 bundle: comparing two
half-precision evaluations sums their roundings. The full 24-block F32 bundle
needs `--dtype float32 --bf16-resident`, which keeps the decoded BF16 weights
resident and widens each block to F32 only while it runs (exact; 47 GB peak,
174 s). Against it Metal/F16 deviates by at most `1.15` (mean at most `0.025`),
Flex/BF16 by `2.19` (`0.112`), and Transformers' own BF16 run by `2.665`
(`0.108`) ([reference-precision follow-ups](acceptance/measurements/reference-precision-followups-20261016.json)).
The last figure, on which the `2.7` bound rests, is the record's run
`gpt-oss-20b-transformers-bf16-vs-f32-bundles`. The ignored test
`transformers_bf16_reference_stays_within_the_half_precision_bounds` reproduces
it from the two bundles alone (`TRANSFORMERS_GPT_OSS_BF16_REFERENCE_DIR`,
`TRANSFORMERS_GPT_OSS_F32_REFERENCE_DIR`; no checkpoint). It evaluates no Burn
model, so its pass is not a gate pass.

Half-precision Llama-family and Gemma runs (`TRANSFORMERS_LLAMA_FAMILY_DTYPE`
or `TRANSFORMERS_GEMMA_DTYPE`: `bf16` on Flex, `f16` on Metal for the Llama
family, either on CUDA; Gemma 3's `f16` runs check the library's refusal instead, below) are judged against the same F32
bundles (F64 for Qwen2-7B), the *truths*, with bounds read at run time from
the official implementation itself. Each truth has four official graphs in
the run's dtype, written by the same script with the truth's prompts and
greedy length: Transformers 5.2.0 / PyTorch 2.10.0 on the CPU and on MPS, with
eager and SDPA attention (`--device`, `--attn-implementation`), each with
`--decode-tokens-from TRUTH` and, for the short truths, `--prompt-decode`.
They are named by `TRANSFORMERS_LLAMA_FAMILY_OFFICIAL_DIRS`,
`TRANSFORMERS_GEMMA_OFFICIAL_DIRS`, or `TRANSFORMERS_GEMMA_LONG_OFFICIAL_DIRS`
(four directories, separated as in `PATH`). Each truth also has a *decode
truth*, its own CPU-eager graph in its own dtype with decode rows, whose
prompt logits equal the truth's byte for byte
(`TRANSFORMERS_LLAMA_FAMILY_DECODE_TRUTH_DIR`,
`TRANSFORMERS_GEMMA_DECODE_TRUTH_DIR`, `TRANSFORMERS_GEMMA_LONG_DECODE_TRUTH_DIR`;
the round-2 `-f32-cpu-eager` bundles, and `Qwen2-7B-453ed157-f64-cpu-eager`).
[`tests/support/half_precision_calibration.rs`](tests/support/half_precision_calibration.rs)
pairs them fail closed: each of the four `(device, attention)` graphs exactly
once, in the run's dtype, not `--bf16-resident`, all from one generator
script SHA-256; the truth's configuration and weight digests, model, versions,
vocabulary, truncation, prompts and token IDs, and greedy length; decode rows
at the truth's greedy positions, fed the truth's tokens, naming the truth's
manifest digest as their source; and the decode truth's identity and prompt
digests. The single-bundle variables of the previous rule
(`*_BF16_REFERENCE_DIR`) are refused.

The rule is the *official-graph envelope*. Per prompt, `E_max` and `E_mean`
are the largest maximum and mean `|Δ|` from the truth over the four official
graphs. A run passes when its maximum is at most `s_max E_max` and its mean
at most `s_mean E_mean`, inclusive; single rows (cached prefill, batched rows,
chunk ends) use `s_max E_max`. The slacks come from the official graphs only,
never from Burn: each graph's leave-one-out ratio is its statistic over the
largest of the other three graphs', and the slack is the largest such ratio,
pooled over every prompt, decode-row, and prompt-decode statistic of every
calibrated truth of the dtype, rounded up to two significant digits by
[`scripts/derive_half_precision_envelope.py`](scripts/derive_half_precision_envelope.py):

| Dtype | Calibrated truths (ratios) | `s_max` (largest ratio) | `s_mean` (largest ratio) |
| --- | --- | --- | --- |
| BF16 | all seven (128) | `1.5` (`1.4206`, gemma-3-4b-it prompt 2, MPS SDPA) | `1.3` (`1.2988`, Qwen3-4B prompt 2, CPU eager) |
| F16 | SmolLM-135M, Qwen3-4B, SmolLM3-3B, Llama-3.1-8B (80) | `1.7` (`1.6660`, Qwen3-4B prompt 0, MPS eager) | `1.7` (`1.6981`, the same) |

They are compiled constants (`MAX_SLACK`, `MEAN_SLACK`), re-derived by that
procedure, never tuned, whenever a graph, a version, a prompt, or a checkpoint
changes; the bundle-only test `official_graphs_admit_each_other_leave_one_out`
fails if any official graph falls outside the envelope of the other three
under them. The BF16 mean slack has `0.09%` headroom over its derivation, and
one MPS-eager graph decides both F16 slacks (without it they would be
`1.3774` and `1.5060`). A leave-one-out maximum over about a hundred ratios
leaves an exchangeable new implementation roughly a one-in-a-hundred chance
per statistic of exceeding it, so an exceedance is a finding to diagnose with
per-block dumps and operation-level comparison, never an automatic defect
verdict and never a reason to widen the rule. No logit rule can see one extra
rounding, because the official graphs themselves spread `1.42`/`1.30`
leave-one-out; exact operation-level tests pin the rounding points instead
(SiLU, tanh GELU, the sigmoid gate, RMSNorm, RoPE, eager and fused attention
scores in `src/*_tests.rs`).

F16 is calibrated on the official F16 graphs exactly like BF16; no scale
relates the two dtypes' deviations. A truth whose official graph is
non-finite in the run's dtype has no envelope there, and the run fails as
`uncalibrated` before the checkpoint loads: Qwen2-7B in F16 (official CPU and
MPS eager F16 logits are NaN on every prompt) and gemma-3-4b-it in F16 (all
four graphs overflow, as below), whose `f16` runs now check the library's
refusal before any envelope is read.

Decoding is judged by *truth-anchored rows*. The decode truth's stateless rows
at the truth's teacher-forced greedy positions are the reference; `E_dec` is
the largest deviation of the four official graphs' cached and stateless rows
from them. A run's cached decode rows, and its stateless rows at the same
positions, must each meet `s_max E_dec,max` and `s_mean E_dec,mean`; their
gap from each other, then bounded by `2 s_max E_dec,max`, is printed as a
diagnostic only. F32 runs compare their cached decode rows with the decode
truth at their F32 tolerance. The longest prompt (the first of equal ones),
prefilled for `max(T / 4, 1)` tokens and then decoded token by token, is
judged against the envelope of the official graphs' own cached decode under
that protocol. A greedy step is compared when the truth's margin exceeds
twice the larger of prompt 0's and the decode rows' maximum bounds. The `0.5`
self-consistency tolerance (gpt-oss's batched-row value) remains only for
cached prefills, batched rows, and Gemma's long-prompt chunk ends, explicitly
provisional and uncalibrated until the generator records the official graphs'
own batched and chunked rows; Transformers' own BF16 cached decode exceeds it
(up to `1.75`), which is why decode steps no longer use it. Where no greedy
step is decisive, the cached greedy test needs
`TRANSFORMERS_LLAMA_FAMILY_MIN_GREEDY=0` or `TRANSFORMERS_GEMMA_MIN_GREEDY=0`;
that drops only the argmax floor, not the decode checks, and Gemma's long
cached test then runs alone (`--exact`). The F32 tolerance overrides are
refused in half precision. On the long Gemma prompt the maximum bound exceeds
what a missing sliding window moves at the window's first positions, so a
half-precision run requires only that the run without the window fails the
rule; the F32 run keeps the tenfold check.

The official bundles (`<truth>-<bf16|f16>-<cpu|mps>-<eager|sdpa>-7a50e44` in
`/Volumes/T9/transformers-references`, from the generator at `7a50e44`,
SHA-256 `a4ed0db4…`), every file digest, the derivation tables, and the Burn
runs at the gate head `f9f78b5` are recorded in the
[half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json).
Their rerun at the integrated head `8181605`, and the decisions behind the
rule, are in the
[half-precision follow-ups record](acceptance/measurements/half-precision-followups-20261017.json).
The bundle-only tests `official_graphs_calibrate_the_half_precision_envelope`
and `official_graphs_admit_each_other_leave_one_out` (both families) and
`official_f16_graphs_overflow_so_gemma_has_no_f16_envelope` read the bundles
alone; they evaluate no Burn model, so their passes are not gate passes. The
previous single-bundle calibration stays recorded, unchanged, in the
[half-precision calibration record](acceptance/measurements/half-precision-calibration-20261017.json).

Gemma 3 F16 is refused by the library (all official F16 graphs overflow).
gemma-3-4b-it overflows F16 in Transformers
too: the first value beyond `65,504` is the residual addition after block 5's
MLP at the BOS position (`51,941.5 + 21,568.1 = 73,509.6` in F32), identically
in torch CPU and MPS F16 and in this crate's Metal and Flex F16;
gemma-3-12b-it and gemma-3-27b-it overflow at blocks 6 and 8. Metal's Gemma
qualification is F32, and Flex/BF16 (and CUDA BF16) are its half-precision
profiles. Metal cannot run BF16 on the pinned Burn 0.21 (CubeCL 0.10 declares
no BF16 storage, its MSL math functions have no `bfloat` overloads, and
cubek-matmul refuses BF16), so a Metal BF16 gate fails at load with the
existing `backend cannot store checkpoint dtype BF16` error (measured at
`8181605` on SmolLM-135M and gemma-3-4b-it, at the first parameter
`model.embed_tokens.weight`); a probe of Burn 0.22
passes every step, which an upgrade (a maintainer decision: MSRV 1.95 and the
backend-erased tensor API) would revisit.

Following the maintainer's decision (d) of October 18, Gemma 3 declares F16 a
numeric-range hazard (`GemmaVariant::range_hazards`, a `RangeHazard` with the
measured evidence) on the Gemma contract's `MappingPlan`, and the generic
check `check_range_hazards`, which the shared planner `build_load_plan` runs
after strict planning for the hazards a mapping plan declares, refuses any
plan whose parameters are F16 (cast, or stored and kept by
`DTypePolicy::Auto`) with
`CheckpointError::RangeHazard`, before any payload is read and, through
`AutoCausalLm::load_local`, before the graph is allocated. The message names
Gemma 3, F16, the measured overflow and the unmeasured sizes, the alternatives
(F32, and BF16 where the backend can store it; packed Q4/Q8 weights with F32
activations are named as not offered, since no Gemma packed path is
certified), and the opt-in: `LoadOptions::range_hazards =
RangeHazardPolicy::Accept`, which loads the faithful, overflowing graph for
experiments. The refusal is family-wide (all `gemma3` and `gemma3_text`
checkpoints, measured or not); Gemma 2 declares no hazard, because no Gemma 2
checkpoint has been checked for overflow in F16. No model name enters the shared
check.
A `TRANSFORMERS_GEMMA_DTYPE=f16` gate run therefore expects that refusal: it
loads with the default policy, requires `CheckpointError::RangeHazard` with the
declared hazard, prints it, and passes without judging logits, so its pass
qualifies the refusal and not F16 numerics. With
`TRANSFORMERS_GEMMA_RANGE_HAZARDS=accept` the run loads the faithful graph,
prints the first non-finite hidden state and the number of non-finite logits
of the bundle's first prompt, and fails, since no F16 envelope exists. The
Gemma gate has no Metal/F16 profile: Metal qualifies Gemma in F32, and Flex
qualifies it in BF16. On CUDA one check of the BF16 gate fails, a comparison of the
model with itself. That failure and the refusal are recorded in the CUDA campaigns of
[December 24](#cuda-campaign-december-24) and [January 2](#cuda-campaign-january-2).
No run with `accept` is recorded.

These gates establish experimental validation only; none promotes a
checkpoint. The Flex and Metal F32 runs at `f4c56c4` and the runs of the Mac
validation round (below) are experimental evidence on the same terms.

**CUDA.** Build and run the `cuda_*` tests on the GPU host with the CUDA
toolkit available: `cudarc` reads `nvcc --version` at build time and CubeCL
compiles kernels at run time with NVRTC against `$CUDA_PATH/include`
(default `/usr/local/cuda`). Device 0 is used, so `CUDA_VISIBLE_DEVICES`
selects the GPU. Every load first probes how the device multiplies F32
matrices. A GPU below compute capability 8.0 multiplies in F32 and the
defaults above apply. From compute capability 8.0, Burn 0.21 rounds F32
matrix inputs to TF32, for which no default was measured: an F32 run then
requires the gate's tolerance variables (`TRANSFORMERS_LLAMA_FAMILY_TOLERANCE`;
`TRANSFORMERS_GEMMA_TOLERANCE` and `_LONG_TOLERANCE`;
`TRANSFORMERS_GPT_OSS_TOLERANCE` and `_MEAN_TOLERANCE`) and is recorded as
TF32 evidence, not F32 qualification; half-precision gpt-oss runs keep their
defaults. Half-precision Llama-family and Gemma runs (the same `_DTYPE`
variables, `bf16` or, for the Llama family, `f16`) keep the official envelope
above on every device and refuse those tolerance variables, since TF32 rounds
only one operand in them. Their projections multiply F16 or BF16 tensors. Their
attention multiplies in F32 (since January 2, 2027), but its queries, keys, and
values come from F16 or BF16, and TF32 holds those exactly. Only the attention
probabilities are rounded to 11 significant bits. The envelope's official
graphs ran on this Mac's CPU and MPS; no official CUDA graph is part of it. Gemma 3's
`f16` runs check the library's refusal everywhere, so `bf16` is its
half-precision run on CUDA. The FLAN-T5-small release gate qualifies F32 numerics at
`atol = rtol = 1e-4` and refuses a TF32 device:

```sh
cargo test --release --no-default-features --features std,cuda,tokenizers \
  --test flan_t5_small flan_t5_small_cuda_matches_official_reference \
  -- --ignored --exact --nocapture --test-threads=1
```

The runs recorded so far are in the CUDA campaigns of
[December 24](#cuda-campaign-december-24) and [January 2](#cuda-campaign-january-2)
below. One command repeats them for any later commit on an SGE cluster:

```sh
VALIDATION_HOST=<login node> VALIDATION_PROJECT=<SGE project> \
VALIDATION_ROOT=<folder with models/, references/, rustup/, cargo/> \
  scripts/cuda/rerun.sh submit <commit>
```

It ships the commit, builds it in a CPU job, runs its CPU tests, and submits
the GPU jobs; `status`, `collect`, and `clean` follow them, fetch the logs, and
remove the build. `scripts/cuda/record.py` turns a collected campaign into an
acceptance record. Its `--draft` option lists every failed step in a
`narrative.json`, and it builds no record until each has an explanation there.
`scripts/cuda/gpu.sh` lists the groups of tests, and names the fixed TF32
tolerances and where each came from. The campaign sections say how long a run
takes and what it needs.

The HTTP server has a gate in its own package. It answers five prompts one after
the other, then each of them three times at the same moment, and compares the
tokens and their log probabilities. With a bundle, it also predicts the token
after each prompt and after every beginning of the greedy continuation, all at the
same moment, and compares them with the reference:

```sh
TRANSFORMERS_SERVER_MODEL=MODEL TRANSFORMERS_SERVER_REFERENCE_DIR=BUNDLE_DIR \
  cargo test --release --manifest-path server/Cargo.toml --test real_model -- \
  --ignored --nocapture --test-threads 1
```

`MODEL` is a folder, a GGUF file, or the name of a model in the Hugging Face
cache. `--features metal` or `cuda` moves the server to the GPU, and
`TRANSFORMERS_SERVER_OPTIONS` holds options of its command line, such as
`--dtype f16`. Log probabilities may differ by twice
`TRANSFORMERS_SERVER_TOLERANCE`, which is `1e-3` in F32 and must be set for half
precision and TF32; [the test](server/tests/real_model.rs) derives this bound.

SmolLM-135M (revision `1d461723eec6`) passed with 4 to 16 slots, next to other
work, on 2026-12-25 on Linux and on 2027-01-01 on a Mac. No answer parted from
the one given alone, and no decisive token was wrong. The largest differences of
log probabilities were:

| Weights | Backend and dtype | Tolerance | Between answers | From the reference | Decisive tokens |
| --- | --- | --- | --- | --- | --- |
| SafeTensors, and the same as an F32 GGUF file | Flex, F32 | `1e-3` | `1.5e-5` | `4.5e-6` | 35 of 35 |
| Q4_K_M GGUF file | Flex, F32 | `1e-3` | `1.7e-5` | no bundle | no bundle |
| SafeTensors | CUDA (GeForce RTX 3090), F32 with TF32 products | `1e-2` | `7.3e-3` | `2.3e-3` | 35 of 35 |
| SafeTensors | the same GPU, F16 | `2e-2` | `1.3e-2` | `1.1e-2` | 35 of 35 |
| Q4_K_M GGUF file | the same GPU, F16 | `2e-2` | `1.3e-2` | no bundle | no bundle |
| SafeTensors | Metal (Apple M3 Max), F32 | `1e-3` | `1.3e-5` | `5.9e-5` | 35 of 35 |
| SafeTensors | the same GPU, F16 | `2e-2` | `1.3e-2` | `6.2e-3` | 35 of 35 |

### Artifact-gated tokenizer and chat-template parity

Ignored tokenization tests compare the pinned checkpoints' tokenizers and
official chat templates with goldens from Transformers 5.2.0. They are
required before advertising tokenizer or template parity for these
checkpoints:

```sh
cargo test --locked --features tokenizers,chat-templates --lib tokenization::tests -- --ignored
```

| Environment variable | Pinned checkpoint |
| --- | --- |
| `TRANSFORMERS_FLAN_T5_SMALL_DIR` | `google/flan-t5-small` at `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` |
| `TRANSFORMERS_QWEN35_DIR` | `Qwen/Qwen3.5-0.8B` at `2fc06364715b967f1860aea9cf38778875588b17` |
| `TRANSFORMERS_NEMOTRON_H_DIR` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` |
| `TRANSFORMERS_MUSE_GLIMMER_DIR` | `meta-models/Muse-Glimmer-30B` at `a4e59da52a7bc87ae7251dd5545c0dd437c44b68` |

The goldens and the DiffLlama attention references are regenerated and
checked against the test sources, with the pinned Python packages and the
same local directories, by:

```sh
python3 -I scripts/generate_tokenization_goldens.py --check src/tokenization_tests.rs
python3 -I scripts/generate_diffllama_reference.py --check src/attention/differential_tests.rs
```

### GGUF import

Three generators make the goldens of the GGUF import with llama.cpp at commit
`f863e4313525bee97d44bd79749cb347f129d511`: decoded blocks from its numpy
decoder, and one tiny model for every architecture and one toy vocabulary for
every kind of tokenizer from its converter. The last two also need the pinned
Transformers release. `--check` compares the committed files with a local
checkout:

```sh
python3 -I scripts/generate_gguf_block_goldens.py --gguf-py LLAMA_CPP/gguf-py \
    --output tests/fixtures/gguf_blocks.json --check
python3 -I scripts/generate_gguf_model_goldens.py --llama-cpp LLAMA_CPP \
    --output tests/fixtures/gguf_models --check
python3 -I scripts/generate_gguf_model_goldens.py --llama-cpp LLAMA_CPP \
    --output tests/fixtures/gguf_models --sweep
python3 -I scripts/generate_gguf_tokenizer_goldens.py --llama-cpp LLAMA_CPP --check
```

`tests/gguf_models.rs` and `tests/gguf_tokenizers.rs` compare the imports with
them in the ordinary test run. Ignored tests need real files, which environment
variables name:

| Test | Variables | Requirement |
| --- | --- | --- |
| `f32_files_reproduce_the_original_logits_exactly` | `TRANSFORMERS_GGUF_ORIGINAL_DIR`, `TRANSFORMERS_GGUF_F32` | logits bitwise equal to those of the original checkpoint |
| `f16_files_equal_the_original_in_half_precision` | `TRANSFORMERS_GGUF_ORIGINAL_DIR`, `TRANSFORMERS_GGUF_F16` | logits bitwise equal to those of the original cast to F16 |
| `quantized_files_reproduce_the_logits_of_llama_cpp` | `TRANSFORMERS_GGUF_QUANTIZED`, `TRANSFORMERS_GGUF_LLAMA_CPP_LOGITS` | logits within `1e-3`, the F32 bound for real checkpoints on Flex |
| `loading_times_are_reported` | `TRANSFORMERS_GGUF_TIMED` | prints the time to load a file |
| `a_real_tokenizer_agrees_with_its_original` | `TRANSFORMERS_GGUF_FILE`, `TRANSFORMERS_GGUF_ORIGINAL_DIR` | token IDs equal to those of the original `tokenizer.json` |
| `real_files_are_accounted_for` | `TRANSFORMERS_GGUF_FOLDER` | every file below the folder has a strict load plan and a tokenizer, or an architecture that is not supported |

```sh
cargo test --release --locked --features tokenizers --test gguf_artifacts \
    --test gguf_tokenizers -- --ignored --nocapture TEST
cargo test --release --locked --features tokenizers --lib \
    real_files_are_accounted_for -- --ignored --nocapture
```

`scripts/llama_cpp_logits.cpp` writes the reference of the third test. It is
compiled against a local llama.cpp at the pinned commit; the command and the
conditions that make llama.cpp compute in F32 are in its header.

### Replays required after the polish cycle

The batched-execution, attention, position, DeltaNet, Mamba-2, and loader
changes touch real-checkpoint paths whose recorded evidence predates them.
These replays ran on source `f4c56c4`, each test in its own process, and all 61
passed. The [real-checkpoint replay record](acceptance/measurements/real-checkpoint-replay-20261016.json) keeps the
source, toolchain, lockfile, reference-bundle identities, tolerance override,
and full log; the numerics are identical to the earlier runs at `ade8696` and
`65912c1`:

- Qwen3.5-0.8B Metal/F16 official-reference parity: prompt cosine
  `0.999998523`, cached decisions at least `0.999997671`, teacher-forced rows
  at least `0.999997517` (gate minimum `0.999996`).
- FLAN-T5-small's official-reference gate on Flex/F32 and Metal/F32, with zero
  `1e-4` tolerance failures.
- The Llama-family gate on Flex and Metal in F32, at every prompt position and
  with 32/32 greedy tokens: SmolLM-135M within `1.34e-4`, Qwen3-4B `1.41e-4`,
  SmolLM3-3B `3.83e-4`, Llama-3.1-8B `7.6e-5`, and Qwen2-7B against an F64
  bundle (Flex `2.9e-4`; Metal `1.9e-3` at one first-position logit, where F32
  Transformers itself deviates by `1.6e-3`, under the `2.5e-3` override).
- gemma-3-4b-it on Flex and Metal in F32, including 1,237-token prompts across
  the 1,024-token window (largest deviation beyond the window `1.18e-3`, 8/8
  long greedy tokens).
- gpt-oss-20b truncated to one and four blocks on Flex and Metal against F32
  bundles: within `1.3e-4`, 32/32 greedy tokens, batched and long cached
  decoding.
- DeepSeek-V2-Lite's metadata gate and Metal/F16 smoke: cached/stateless
  cosine `1.0`, absorbed decode `0.999998964`.

The record is experimental evidence, not a support declaration: no checkpoint
above is advertised as supported.

The larger replays ran afterwards on source `8a4404a` (two later commits,
`4f9502a` and `1b48b81`, add only an ignored Nemotron diagnostic), each test in
its own process under a memory watchdog. The
[large-checkpoint replay record](acceptance/measurements/large-checkpoint-replay-20261016.json)
keeps every source, binary, artifact and bundle identity, the tolerance
overrides, three superseded harness attempts with their diagnoses, and the
full log:

- The Qwen3.5-0.8B public example printed the same 32-token text as the
  [September record](acceptance/measurements/public-examples-20260909.json)
  (stdout SHA-256 `44ffd45f…`).
- FLAN-T5-XXL on Metal/F32: minimum cosine `0.999999999998`, 32/32 greedy
  tokens, exact four-beam continuation; all seven output digests are bitwise
  identical to the earlier record.
- Qwen3.8-27B on Metal/F16: official prompt cosine `0.999999873` with exact
  top-1 and 32/32 greedy tokens; the text-plus-MTP smoke; and fresh
  create-only Q8 and Q4 Burnpacks (497 packed tensors each) that installed
  exactly and ran (top-1 `271`, cached cosine `1.0`).
- Qwen3-30B-A3B F16, Q8 and Q4 Metal smokes from the existing v2 sidecars
  (top-1 `1096`, cached and stateless bitwise equal); both traced decodes
  launched all 1,345 packed matmuls and no whole-weight dequantization.
- Muse-Glimmer-30B on Metal/F16: official parity identical to its earlier
  record (minimum hidden cosine `0.999943377`, 32/32 greedy tokens), the strict
  streaming audit, and Q8/Q4 packed smokes with kernel audits.
- Nemotron 3.5 Lightning: the Metal stateless, cached-prefill and one-token
  decode smoke passed (decode/teacher cosine `0.999370862`). The official
  corresponding-path gate ran for the first time and **failed**: the cached
  path matches all 32 official rows (at least `0.999299`), but teacher-forced
  decisions 18 and 30 reach `0.994340` and `0.997652` against the `0.999`
  floor. No defect was found; Burn's own two clamp-equivalent paths differ by
  up to `0.994053` at these sparse-routing rows, so the floor needs a reviewed
  calibration decision ([analysis](NEMOTRON_H_ACCEPTANCE.md#first-official-comparison)).
  The decision-14 diagnostic shows that the `time_step_min` clamp asymmetry,
  not the F16 precision policy, causes the official recurrent/chunked split.
- gpt-oss-20b, all 24 blocks: the BF16 Transformers reference now exists
  (`gpt-oss-20b-6cee5e81-bf16-reference.bundle`, generated in 358 s at a
  29 GB peak footprint). Flex/BF16 passes every gate (prompt logits within
  `1.62`, mean at most `0.064`; batched rows within `0.5`; the 183-token
  cached decode within `1.32`). Metal/F16 passes the cached, batched and
  greedy gates but **fails** prompt logits: prompt 0 deviates by `2.66`
  against the provisional `2.5` half-precision bound (mean `0.109`). Against
  the four-block F32 bundle Metal/F16 stays within `0.122`, while
  Transformers' own BF16 run is `1.73` away there, so the gap is the BF16
  reference's rounding; the bound needs a reviewed full-model calibration or
  an F32 reference. Both greedy tests compare no tokens: the reference's
  first-step margin (`3.06`) is below twice the half-precision tolerance.

The Qwen3.8 and Qwen3-30B-A3B F32 logit digests differ from their pre-polish
records (top-1 tokens and cosines do not): the polish cycle reordered
reductions. The Qwen3.8 smoke's
peak footprint rose from 63.3 GB to 68.3 GB; timings on this shared host are
not performance measurements (both resolved below). None of these replays
advertises a checkpoint.

### Reference-precision and memory follow-ups

The [follow-up record](acceptance/measurements/reference-precision-followups-20261016.json)
settles the three items the replay left for review. It keeps every source
and bundle identity, and every binary digest except that of the `8d55202`
gpt-oss binary behind the two superseded uncalibrated runs (those gates were
rerun with a retained binary at `c15f24e`). It also keeps the alternating
Qwen3.8 rounds with their load averages, the bisection and footprint traces,
two superseded attempts with their diagnoses, and the full log. Everything ran
on this Mac; the offered SCC node was not used (the record's `compute_note`
explains why).

- Nemotron 3.5 Lightning: the official class evaluated on the CPU in F32
  (BF16-resident blocks widened only while they run, which is exact), BF16 and
  F16 shows that the MPS/F16 oracle is itself only `0.994466` from F32 at
  teacher decision 18, below the `0.999` floor it was used to enforce. The gate
  now judges Burn against the official F32 rows of each path, with each path's
  floor set by the official F16 evaluations' own distance from F32 (prompt
  `0.999194`, teacher `0.994466`, cached `0.998635`), and passes at `9a9c730`
  ([analysis](NEMOTRON_H_ACCEPTANCE.md#first-official-comparison)).
- gpt-oss-20b: a full 24-block F32 reference (generated block by block from the
  BF16-resident model at a 46.6 GB peak) shows that the `2.66` was the BF16
  reference's own rounding. Transformers' own BF16 run is `2.665` from F32
  (mean at most `0.108`; run `gpt-oss-20b-transformers-bf16-vs-f32-bundles`,
  measured from the two bundles on a working tree at `55aeb6a`, before its
  test was committed), Flex/BF16 `2.19` (`0.112`), and Metal/F16 at most
  `1.15` (mean at most `0.025`). The half-precision maximum bound is now
  `2.7`, that official deviation rounded up; the mean bound stays at its
  earlier `0.15`. At `c15f24e` all six gates pass against the F32 bundle.
  Metal/F16 against the BF16 bundle (prompt logits within `2.66`, mean at most
  `0.109`) compares two half-precision roundings; it is recorded as an
  informational comparison, not a gate pass. Load order leaves every logit
  bitwise unchanged.
- Qwen3.8-27B timing: alternating rounds at load averages below 4 show no
  stateless-pass regression (base `1.70`, `1.18`, `2.27` and `9.64` s;
  current `0.99` and `2.13` s; fixed `1.17` and `1.07` s). The first Metal
  forward varies widely on this shared host, so the replay's `10.3` s is noise.
- Qwen3.8-27B memory: the regression was real but smaller than recorded. The
  base source itself now measures `66.5`–`66.6` GB here against `68.2` GB for
  current, so the original `63.3` GB is not reproducible from code on this
  host. Bisection finds `ad992d7`, which streamed checkpoints in physical
  source order: the two 2.37 GiB vocabulary matrices were then allocated after
  every per-layer tensor, and the footprint traces are consistent with
  Metal's first-fit memory pages staying fragmented. `c15f24e` installs
  execution groups of at least 1 GiB first and keeps the source order for
  everything else. The smoke then peaks at `60.6` GB in both rounds, 6 GB below
  the base that alternated with it, with logits bitwise identical to current,
  and the official gate passes again (prompt cosine `0.999999873`, 32/32 greedy
  tokens).
- Muse-Glimmer-30B, the other memory-measured checkpoint with such tensors,
  settles 5.4 GB lower after loading, and its strict streaming audit peaks at
  `66.2` GB against `68.9` GB for the pre-fix binary in alternating rounds.
  The audit passes with the new three-open shard order, and the official gate
  reproduces every recorded cosine (minimum hidden `0.999943377`, 32/32 greedy
  tokens). The same pre-fix binary measured `63.5` GB here a day earlier, so
  only same-session peaks are compared. Nemotron-H, Qwen3-30B-A3B,
  FLAN-T5-XXL, and DeepSeek-V2-Lite have no tensor that large at their load
  dtypes, so their schedules are unchanged.
- Other pinned checkpoints do hoist groups, at the dtypes their gates load:
  gpt-oss-20b's embedding and head (1.16 GB each at F16/BF16, 2.32 GB at F32)
  and, at F32, each loaded block's decoded expert `gate_up_proj` (2.12 GB);
  gemma-3-4b-it's tied embedding (2.69 GB at F32); and, at F32, the
  vocabulary matrices of Qwen3-4B (1.56 GB), Llama-3.1-8B (2.10 GB) and
  Qwen2-7B (2.18 GB). Only the full gpt-oss gates were rerun at `c15f24e`.
  The `f4c56c4` F32 gates of the others and of the truncated gpt-oss bundles
  used the previous order and were not rerun (the record's `not_run`); their
  footprints were not re-measured. The Mac validation round below reruns
  them.

### Mac validation round (October 17)

The [Mac validation record](acceptance/measurements/mac-validation-20261017.json)
collects four groups of runs on this Mac. Each gate ran in its own process
from a release binary named by SHA-256, and every log, diagnostic, summary,
and copied harness script is committed in its campaign directory and
authenticated by digest. The Llama-family gates and the first Gemma pass ran
at `53f167b` (the half-precision gate fixes); everything after ran at
`c2936fe`, which evaluates half-precision tanh GELU in F32 (below). Controls
ran from a verified export of `c15f24e`'s parent `9a9c730`.
`scripts/tests/test_mac_validation_record.py` ties every quoted figure,
status, and identity to the committed logs and to the earlier records the
round repeats. The record promotes no checkpoint. Both sources predate the
integration with the CUDA gate work, whose shared greedy helper the merged
gates use: their greedy lines take the helper's wording and an F32 run no
longer stops at the first tie, while every deviation bound and every
half-precision greedy decision stays the same.

- F32 under `c15f24e`'s install order: all 30 Llama-family gates (at
  `53f167b`), all 10 gemma-3-4b-it gates (at both sources), all 16 truncated
  gpt-oss gates and FLAN-T5-small on Flex and Metal (at `c2936fe`) pass, with
  every deviation, greedy, and cached-decode line identical to `f4c56c4`.
  Peak footprints fall by 1.9 to 2.2 GB for Qwen2-7B and Llama-3.1-8B, and for
  truncated gpt-oss by about 2.0 GB on Flex and 4.9 GB (one block) or 8.8 GB
  (four blocks) on Metal; a control at `9a9c730` reproduces the `f4c56c4`
  peaks within 22 MB, which attributes the drop to `c15f24e`.
- First Burn half-precision runs of the Llama-family gates (at `53f167b`): all
  15 Metal/F16 runs pass, held to the BF16 bounds as an upper limit, and 10 of
  15 Flex/BF16 runs pass. Flex/BF16 fails SmolLM-135M's prompt-logit and
  cached greedy tests (prompt 1, position 0: `1.436` against `1.322`),
  SmolLM3-3B's prompt-logit test (prompt 1 mean `0.0971` against `0.0947`),
  and the cached decode steps of Qwen3-4B (`0.5625`) and SmolLM3-3B (`0.516`)
  against the `0.5` self-consistency tolerance.
- Gemma half precision: at `53f167b` Flex/BF16 failed its prompt logits
  (`0.770` against `0.711`). The cause was the crate's tanh GELU, which
  Burn composes from operations that each round to BF16; `c2936fe` evaluates
  F16 and BF16 tanh GELU in F32 and rounds once, as Gemma's
  `gelu_pytorch_tanh` does (F32 is unchanged). At `c2936fe` Flex/BF16 passes
  4 of 5 gates (prompt maxima `0.346`, `0.514`, `0.582`), and the short cached
  greedy test fails one decode step (`0.75` against `0.5`). Every Metal/F16
  run fails on non-finite logits: gemma-3-4b-it's residual reaches `5.1e4`
  after block 4 and turns non-finite in block 5, in Transformers' own CPU and
  MPS F16 evaluations as well.
- Quantized (at `c2936fe`): the Muse-Glimmer-30B and Qwen3-30B-A3B Q8 and Q4
  conversions reproduce their authenticated Burnpacks byte for byte (Muse's
  with the three-open shard order of `c15f24e` now exercised on real
  weights); the Muse packed Metal smokes and the Qwen3-30B-A3B smokes and
  kernel audits pass, the latter with logit, trace, and decode digests
  identical to the large replay; the packed-kernel and lib Metal tests pass.
  In the two Q8 rounds alternated with `9a9c730`, the packed Muse Q8 smoke's
  peak footprint at `c2936fe` was 1.60 GB higher in one (45.68 against
  44.08 GB) and 12.2 GB lower in the other (31.87 against 44.09 GB); the
  head's earlier gate run, outside the alternation, also peaked at 45.68 GB.
  This is an unexplained peak variance, not an effect attributed to
  `c15f24e`.
- Diagnostics: scored against the same bundles and bounds, some of
  Transformers 5.2.0's own BF16 graphs fail the same `1.2` rule: CPU SDPA and
  MPS (eager and SDPA) on SmolLM-135M, MPS (eager and SDPA) on Qwen3-4B and
  gemma-3-4b-it, and MPS SDPA on SmolLM3-3B; every graph passes on Qwen2-7B
  and Llama-3.1-8B. Transformers' own BF16 cached decode departs from its
  stateless pass by up to `1.75` (Qwen2-7B), while its F32 decode stays
  within `2.6e-4` on all six diagnosed checkpoints; Burn's F32 decode,
  measured on Qwen3-4B, SmolLM3-3B, and gemma-3-4b-it only, stays within
  `2.5e-4`. Burn's half-precision SiLU (`x * sigmoid(x)` with the sigmoid
  rounded first) alone accounts for SmolLM-135M's prompt-1 maximum;
  evaluating it in F32 turns no gate green, so it was not changed. No bound,
  tolerance, or slack was changed.

The round did not run the Qwen3.5-0.8B and DeepSeek-V2-Lite gates (last at
`f4c56c4`), the full gpt-oss gates (last at `c15f24e`), the Muse official
gate, the Qwen3.8, Nemotron, and FLAN-T5-XXL gates, quantized quality, or the
CUDA and ROCm checks; the record's `not_run` gives each reason.

### Official-envelope round (October 18)

The [half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)
records the round that settles the Mac validation round's four
half-precision questions. Its campaign directory holds the 57 new official
bundles' generation logs and file digests (four BF16 and four F16 graphs for
each of the seven truths, and Qwen2-7B's F64 decode truth; the bundles
themselves stay on the external volume), the derivation tables, and every
gate, benchmark, memory, probe, and diagnosis log with its harness, each
authenticated by digest; `scripts/tests/test_half_precision_envelope_record.py`
ties every quoted figure, status, and identity to them. Every gate ran in its
own process at `f9f78b5`, from a verified git-archive export (the Muse
official gate from a clean Git clone of the same commit, since it records Git
provenance), under the shared heavy-model lock and the earlier rounds' memory
watchdog, which never fired. The source checks passed at `1816d73`, which
differs from `f9f78b5` only by a `///` comment on a test-only field. The
record promotes no checkpoint.

- Derivation, from the official graphs alone: BF16's pooled leave-one-out
  maxima over 128 ratios are `1.4206` (maximum) and `1.2988` (mean), as in
  round 2, so its slacks stay `1.5` and `1.3`; F16's over 80 ratios are
  `1.6660` and `1.6981`, both from Qwen3-4B prompt 0's MPS-eager graph, so
  its slacks are `1.7` and `1.7`. Qwen2-7B and both gemma truths are
  uncalibrated in F16.
- Llama family: all 30 F32 gates, all 15 Flex/BF16 gates (the five that
  failed on October 17 among them), and the 12 Metal/F16 gates of the four
  F16-calibrated checkpoints pass. Qwen2-7B's three Metal/F16 gates fail as
  uncalibrated before loading, as decided. The Llama-family statistic nearest
  its bound is SmolLM-135M Metal/F16's prompt-0 mean (`0.0359` against
  `0.0385`).
- Gemma: all 10 F32 and all 5 Flex/BF16 gates pass, the cached greedy gate
  among them; its cached decode row at step 13 (`2.153` against `2.279`,
  94.5% of the bound) is the round's nearest margin. `f16` is refused, and the
  bundle-only test confirms all eight official F16 graphs are non-finite.
- Qwen3.5-0.8B, the advertised profile, requalified after the SiLU change:
  official parity passes with prompt cosine `0.999998486`, minimum cached
  `0.999995622` (`0.999997671` at `f4c56c4`), and minimum teacher-forced
  `0.999997690`, against the `0.999` gate. Against the approved September 10
  baseline every warm and natural-loop median is 16 to 74% faster and both greedy
  continuations are unchanged, but the single-sample cold first token (which
  includes lazy kernel compilation) reads `0.432` s against `0.168` s and
  `0.411` s against `0.366` s. A controlled rerun alternating `7bd057e` and
  `f9f78b5` binaries three times shows the slowdown is not attributable to
  this branch: the head's median cold first token is lower (`0.299` against
  `0.368` s, and `0.302` against `0.406` s in the public benchmark), and every
  warm median stays within `+3.2%` of the base's. Against the approved
  baseline it confirms the breach in the baseline benchmark, where all six
  cold samples of both binaries (`0.228` to `0.760` s) exceed `1.1 x 0.168`
  s; in the public benchmark the base binary's median (`0.406` s, `+11.0%`)
  exceeds `1.1 x 0.366` s and the head's three samples (`0.234` to `0.307` s)
  do not. The breach of the approved baseline awaits the maintainer
  ([review record](acceptance/measurements/half-precision-review-20261018.json));
  the maintainer has since re-baselined (see "Qwen3.5-0.8B benchmark
  re-baseline (October 18)" below).
  The supervised memory run passes its 93 phases with
  no sampling or validation error and a kernel lifetime maximum of 3.67 GB.
- Larger checkpoints whose numerics the SiLU change touches: the Qwen3.8-27B
  official gate (prompt cosine `0.999999873`, 32/32 greedy tokens) and MTP
  smoke, the Muse-Glimmer-30B official gate (minimum hidden cosine
  `0.999931849`, 32/32 greedy tokens; Muse's numerics also moved with the
  eager-scale change, since its F16/BF16 default is the eager graph with
  128-wide heads, and no control separates the two), streaming audit, and Q8/Q4 packed
  smokes, the DeepSeek-V2-Lite metadata gate and smoke, the Qwen3-30B-A3B F16,
  Q8, and Q4 smokes and packed-kernel audits, and the Nemotron-H smoke pass.
  Fresh create-only Qwen3.8-27B Q8 and Q4 conversions, under `c15f24e`'s
  install order, reproduce the `8a4404a` Burnpacks byte for byte and pass
  their packed Metal smokes (top-1 `271`, cached cosine `1.0`). The Nemotron-H
  official-precision gate fails: its recurrent cached row at decision 22 is
  `0.998558` from the official F32 row, below the `0.998635` floor that the
  official F16 evaluations' own worst cached row sets. Two controls attribute
  it to one site: the base `7bd057e`, and `f9f78b5` with only the Mamba-2
  convolution's SiLU composed as before, both pass with every statistic equal
  to the `9a9c730` run (cached minimum `0.998777` at the same decision), and a
  second run at `f9f78b5` reproduces the failure to the last digit. The
  once-rounded SiLU matches the reference's `F.silu` at the operation level,
  so this is a finding about the floor rule and Burn's recurrent decode, not a
  reason to change either without review.
- Diagnostics: Qwen2-7B's official eager F16 graphs are non-finite because
  block 27's eager product `q k^T`, which Transformers computes in the model
  dtype before scaling, reaches `155,078` (measured in F32) on two heads,
  beyond F16's `65,504`; both SDPA graphs stay finite.
  Burn's Metal/F16 eager graph shows why Burn's logits stay finite: the same
  scores overflow to `-inf`, and a row whose every allowed score did so is
  treated as fully excluded, with zero context. Its default graph matches the
  eager graph's block-27 statistics, and in both block 27's residual at
  positions after the first moves by up to `77.5` from Burn's F32 run. Metal
  F16 arithmetic overflows as IEEE F16 does (a cast, sum, or product beyond
  `65,504` gives infinity). The eager attention graph
  (`AttentionPrecisionMode::EagerFp32Softmax`: opt-in for the Llama family,
  the F16/BF16 default of Muse-Glimmer, and at that time also the default of
  GPT-2 and GPT-NeoX and the graph of score and pattern hooks) still exceeds the
  envelope in Flex/BF16
  cached decode on Qwen3-4B (`1.106` against `1.054`, mean `0.157` against
  `0.100`) although its prompts
  and stateless rows stay within it; a fused dump reproduces the gate's own
  statistics exactly. End to end, once-rounded SiLU moves SmolLM-135M's
  Flex/BF16 prefill medians by `-3.7%` and `+0.7%` and its decode medians by
  `-0.2%` and `+4.7%` over three alternated rounds.

### Integrated-head rerun (October 18)

The [half-precision follow-ups record](acceptance/measurements/half-precision-followups-20261017.json)
completes the round above. It repeats the round's six decisions verbatim,
with their rationale, rejected alternatives, and review flags; decision (d)
and its Metal BF16 part await the maintainer. It also records a rerun of
every Llama-family and Gemma gate at the integrated head `8181605`, the
envelope record's own commit. That commit differs from `f9f78b5` only by a
`///` comment on a test-only field, Markdown, and the envelope record with its
campaign directory and Python test. Each of the 106 tests ran in its own
process in the worktree itself, which was clean
before and after every run. Every real-checkpoint group held the heavy-model
lock, and the memory watchdog never fired. The record's campaign directory
holds the logs, the harness, and the digests of every bundle, checkpoint
configuration, and binary the runs read.
`scripts/tests/test_half_precision_followups_record.py` recomputes every
status and comparison from the committed logs.

- Build: the first build compiled nothing. The envelope round had built its
  binaries from a git-archive export into the same `CARGO_TARGET_DIR`, and
  cargo judged them fresh for the worktree. After the worktree's `src/lib.rs`
  modification time was updated (its bytes and Git blob unchanged), cargo
  recompiled the crate from the worktree. Both test binaries are
  byte-identical to the `f9f78b5` gate binaries (`llama_family_artifacts`
  `72a204e1…`, `gemma_artifacts` `533d5d9c…`). A stage that switches source
  trees in a shared target directory must force or verify a rebuild before
  it attributes a run to a checkout.
- Results: 94 runs pass and 12 fail as expected. The expected failures are
  Qwen2-7B's three Metal/F16 gates and two F16 calibration tests
  (uncalibrated), the five Metal Gemma gates with `f16` (refused before
  loading), and Metal BF16 on SmolLM-135M and gemma-3-4b-it (the contextual
  load error). No run fails unexpectedly. The Llama family passes all 30 F32
  gates, all 15 Flex/BF16 gates, and the 12 Metal/F16 gates of its four
  F16-calibrated checkpoints. gemma-3-4b-it passes all 10 F32 and all 5
  Flex/BF16 gates. The other 21 bundle-only tests, which evaluate no Burn
  model, pass, and so does the ordinary unit test of Gemma's F16 refusal.
- Reproduction: the 99 runs that the envelope round also ran produce the same
  test output (thread ids and timings masked) and the same exit status. Their
  peak footprints differ from it by `-3.7%` to `+0.6%`; the largest peak is
  44.0 GB, in Llama-3.1-8B's Metal/F32 batched prefill. All 40 F32 gates repeat
  verbatim every printed `|Δ|` line and greedy count of the last pre-SiLU F32
  runs (Llama family at `53f167b`, Gemma at `c2936fe`). The once-rounded SiLU
  therefore leaves F32 unchanged at printed precision; the F32 decode-truth
  rows are new and have no earlier counterpart.
- Margins: unchanged. The two nearest are still Gemma's Flex/BF16 cached
  decode row at step 13 (`2.153` against `2.279`, 94.5% of its bound) and
  SmolLM-135M Metal/F16's prompt-0 mean (`0.03593` against `0.03848`, 93.4%).
  Under the envelope tolerance no greedy step is decisive for SmolLM-135M,
  SmolLM3-3B, or Qwen2-7B in Flex/BF16, or for Gemma's long prompt.
- Not rerun: the larger checkpoints (Nemotron-H, Qwen3.5-0.8B, Qwen3.8-27B,
  Muse-Glimmer-30B, DeepSeek-V2-Lite, Qwen3-30B-A3B), gpt-oss, FLAN-T5, CUDA
  and ROCm, coverage, and the package gate. At `8181605` only the Python
  tests, the documentation audit, and `cargo fmt --check` ran again. The other
  source checks passed at `1816d73`, and no Rust source changed after it. The
  Nemotron-H official-precision failure at `f9f78b5` therefore stands at the
  integrated head, and the round does not pass.

Still open after these replays, the follow-ups, the Mac validation round, the
official-envelope round (which closes the Mac validation round's
calibration-rule, decode-tolerance, and SiLU questions and the Gemma Metal/F16
profile), and its integrated-head rerun:

- real-weight Nemotron MTP parity, and official F32 hidden traces for its
  base gate;
- the Nemotron-H official-precision failure, an open finding: cached decision
  22 is `0.998558` against its `0.998635` floor, measured at `f9f78b5` (above;
  not rerun at `8181605`, which compiles the same library code) and at the
  current source inferred from the rows measured at `2cf83d7` (the restored
  gate was not rerun), traced to the once-rounded Mamba-2 convolution SiLU.
  The gate's floors are each path's worst row of the two official F16
  evaluations it is calibrated on, not of every official F16 graph: measured
  by the envelope round's derivation, CPU SDPA at teacher decision 18
  (`0.994420097` against `0.994466421`), MPS SDPA at cached decision 22
  (`0.998622490` against `0.998635047`), and the MPS eager repeat of the
  oracle's graph at cached decision 22 (`0.998595604`) fall below them, which
  is diagnostic context and does not change the rule. With no slack, Burn-side
  half-precision deviations such as teacher decision 30 (`0.997612` from F32
  at `7bd057e` and `0.996039` at `2cf83d7`, where the official F16 graphs
  reach `0.999958` CPU eager, `0.999346` CPU SDPA, `0.999968` MPS eager, and
  `0.999954` MPS SDPA) and cached decision 22 pass or fail by margins no
  calibration explains. The Nemotron-H envelope round below proposed a
  four-graph envelope under which the gate passed; the maintainer did not
  adopt it (October 18), because its slacks are the rounding of leave-one-out
  ratios of at most `1.0046` and Burn's cached decision 22 lies at `1.023` of
  the envelope. The four-graph data is a printed diagnostic, and the failure
  stands;
- Q8/Q4 quantized-reference and quality gates (Qwen3.8, Qwen3-30B-A3B, Muse),
  and an official reference for Qwen3-30B-A3B (no bundle exists);
- the packed Muse Q8 smoke's unexplained peak variance (31.87 to 45.68 GB
  across three runs at `c2936fe`; 31.89 GB at `f9f78b5`), to investigate with
  more alternated rounds (no bound applies);
- Qwen2-7B in F16: uncalibrated, since two official graphs overflow (above);
  no F16 claim is possible until an envelope exists (for example from the SDPA
  graphs alone, which the current rule does not allow). The finite Metal/F16
  logits of these runs rest on treating fully overflowed score rows as
  excluded. Since January 2, 2027 the default graph forms its scores in F32, as
  PyTorch's SDPA does, so that no row overflows; the runs were not repeated;
- the opt-in eager attention graph's Flex/BF16 cached decode on Qwen3-4B,
  outside the envelope (`1.106` against `1.054`, mean `0.157` against `0.100`)
  where the default graph passes;
- gemma-3-4b-it's Flex/BF16 cached decode row at step 13 (`2.153`, 94.5% of
  its bound), the nearest margin of the round, which deserves a targeted look;
- official batched and chunked rows from the generator, to replace the
  provisional `0.5` self-consistency tolerance of cached prefills, batched
  rows, and Gemma's long chunk ends;
- a position-0-split envelope, derived offline from the existing bundles,
  which may be sharper where position 0 dominates (SmolLM3-3B, Qwen2-7B); in
  Flex/BF16 no greedy step of SmolLM-135M, SmolLM3-3B, Qwen2-7B, or Gemma's
  long prompt is decisive under the envelope tolerance, so those cached
  greedy tests rest on the decode rows alone;
- F16 measurements of Gemma 3 1B and 270m and of Gemma 2 (no local
  checkpoints). The maintainer has since decided the library-level Gemma 3
  F16 policy (decision (d)), now implemented as a family-declared range hazard
  with a default refusal and an explicit opt-in (above, under the Gemma F16
  paragraph of the experimental gates), which also refuses those unmeasured
  Gemma 3 sizes; Gemma 2 declares no hazard until it is measured (the
  gate-level refusal recorded here had anticipated the decision and was
  withdrawn in the review round below);
- Metal BF16, unavailable on the pinned Burn 0.21; the maintainer decided
  (October 18) to migrate to Burn 0.22 (MSRV 1.95 and the backend-erased
  tensor API) in a separate pull request after this one;
- a non-finite guard in generation (a maintainer decision) and a
  post-attention-add hook (the residual between a block's two additions);
- three Burn Flex deviations pinned by tests, to report upstream: the
  F32-to-BF16 cast ignores the three lowest F32 bits, the F16 matmul keeps
  F16 partial sums (in every layout on an AArch64 CPU with FP16 arithmetic,
  in some layouts on every other CPU), and tanh GELU overflows for BF16
  inputs of at least `2^127`; and an audit of the other sites where Burn
  rounds a scalar to the tensor dtype before multiplying, which PyTorch keeps
  in F32 (fixed here for the eager attention scale);
- real Mistral and OLMo 2 checkpoints (tiny goldens only);
- a first CUDA run of the real-checkpoint gates, F32 (with explicit
  tolerances on a TF32 device) and the Llama-family and Gemma half-precision
  profiles (recorded on December 24 in the
  [CUDA campaign](#cuda-campaign-december-24), with four open failures, of which
  two are left since the [campaign of January 2](#cuda-campaign-january-2)).

### Review round (October 18)

The [half-precision review record](acceptance/measurements/half-precision-review-20261018.json)
answers a review of the two rounds above. Every binary was built from the code
head `1e38eec`, and each of its 33 runs ran in its own process in the clean
worktree, under the heavy-model lock except for the bundle-only tests.

- Eager attention: a new operation-level test pins all five rounding points
  of Transformers' eager attention (`Q K^T` summed in F32 and rounded, the
  unrounded scale in F32, the mask and bias added in the dtype, an F32
  softmax rounded once, and `P V` summed in F32 and rounded) on grouped heads
  with a causal mask, a bias, and a fully masked row. It compares a host
  emulation and Transformers 5.2.0's own `eager_attention_forward` bit for
  bit. BF16 matched; F16 on Flex did not (10 of 120 probabilities and 45 of
  96 outputs on the Apple M3 Max of these runs), because Flex's F16 GEMM keeps
  F16 partial sums: in every layout on an AArch64 CPU with FP16 arithmetic,
  such as this one, and in some layouts on every other CPU. So on inference
  Flex the eager graph now forms its two F16 products from F32 operands
  (`90f6152`). Metal's F16 products are F32 sums rounded once, and Metal's
  eager graph, Muse-Glimmer's half-precision default, equals Transformers'
  eager attention on the grid (ignored Metal tests); no gate profile changes.
  A torch 2.10.0 probe supplies the PyTorch evidence the eager-scale change
  lacked: on the CPU, `x * (1/sqrt(128))` with a Python float equals the F32
  product rounded once on every finite BF16 and F16 value, while MPS flushes
  the 1,120 BF16 values whose F32 product is subnormal to zero.
- The once-rounded SiLU is pinned at the Mamba-2 and Gated DeltaNet
  convolution sites (`f7b8d99`). Seven mutations, run in a scratch clone,
  each fail their test: either convolution call site reverted to
  `activation::silu`, either eager product formed by Flex's own F16 GEMM (on
  an AArch64 CPU with FP16 arithmetic; a test added later,
  `inference_flex_eager_products_are_f32_sums_in_every_layout`, detects both
  on every CPU), the softmax in the dtype, the dtype-rounded scale, and an
  F16 Gemma run reading the BF16 graphs.
- Gemma F16 is uncalibrated (all official F16 graphs overflow). The
  gate-level refusal of `f16` anticipated decision (d) and was withdrawn
  (`e2f7279`), so the five Metal/F16 gates fail as uncalibrated before
  loading. All 10 F32 and 5 Flex/BF16 Gemma gates and the two BF16 bundle-only
  tests reproduce their `8181605` output exactly, and Metal BF16 still fails
  with the contextual load error. Of the 33 runs, 27 pass and 6 fail as
  expected.
- Documentation: the Nemotron-H official-precision gate passed at `9a9c730`
  and fails at `f9f78b5`, pending review of the floor rule; the eager graph is
  also the half-precision default of Muse-Glimmer (and the default of GPT-2
  and GPT-NeoX), so Muse's `f9f78b5` statistics reflect both the SiLU and the
  eager-scale changes.
- Benchmarks: Qwen3.5-0.8B's single-sample cold first token breaches the
  approved September 10 baseline. In the baseline benchmark all six
  controlled samples of both binaries exceed `1.1x`; in the public benchmark
  the gate run (`+12.2%`) and the base binary's median (`+11.0%`) do, and the
  head's three samples do not. The base binary `7bd057e` shows the breach
  too, so it is not attributable to this branch. The breach of the approved
  baseline awaits the maintainer, and nothing is re-baselined (the maintainer
  has since re-baselined; see the October 18 re-baseline below).
- Source validation at `1e38eec` (formatting, warning-denied Clippy on
  nightly and 1.99.1, the Rust tests in three feature sets, MSRV 1.92, both
  rustdoc builds, the documentation audit, the Python tests, and
  `check_release.py --gate source --offline`) passes. Not run: the
  Llama-family gates (no change reaches them), the Metal checkpoint gates
  (Metal's graph is unchanged), the Nemotron-H gate (its failure stands), the
  benchmarks, CUDA, and coverage. `scripts/tests/test_half_precision_review_record.py`
  recomputes every status, quote, benchmark figure, and identity from the
  committed evidence.

### Qwen3.5-0.8B benchmark re-baseline (October 18)

On October 18 the maintainer decided to "re-baseline the Qwen3.5-0.8B
benchmarks on the current host (macOS 27.0.1, same Mac15,11), and report cold
first token as a diagnostic rather than a pass/fail gate." This answers the
benchmark item the review round above left to the maintainer. The
[re-baseline record](acceptance/measurements/qwen3.5-0.8b-metal-rebaseline-20261018.json)
carries the decision, and `scripts/tests/test_qwen35_rebaseline_record.py`
recomputes every sample, statistic, and identity in it from the committed
reports.

- Protocol: the [campaign protocol](BENCHMARKS.md#qwen35-08b-benchmark-campaign-protocol)
  replaces the review's confounded reruns. The two binaries alternate inside
  every round, and two 4 x 4 Latin squares counterbalance the binary and
  benchmark order. Every sample waits out a 120 s cooldown and is admitted at
  1- and 5-minute loads of at most 4.0 and 6.0; a sample whose in-run load
  exceeds 6.0 is rerun. Load and Metal shader-cache growth are recorded
  around every process. A campaign takes at least 8 rounds and must reach a
  steady state: since the review amendment below, a window of whole blocks
  in which no block's gated medians differ from the later rounds' by more
  than 2.5% and three standard errors of their noise.
  `scripts/qwen35_benchmark_protocol.py` implements it, with
  synthetic-campaign tests.
- Binaries: the head `fa8426e`, built from its worktree, and the September
  source `c70057e` (the September 10 series' `src` tree), rebuilt in a
  temporary detached worktree that was then removed. Both were built with
  rustc 1.92.0, `std,metal,tokenizers,chat-templates`, and the release
  profile, and ran under the heavy-model lock on the Mac15,11 with macOS
  27.0.1 (26A434) on AC power. The September 10 series ran on macOS 15.7.9
  (Metal 3), a different series.
- Execution: a first attempt, which admitted samples on the 1-minute load
  alone, ran one contaminated sample and was stopped; it is kept and unused.
  The campaign then ran 48 clean processes in 12 rounds. Five attempts
  contaminated by other CPU work (in-run loads 6.1 to 24.1) were rerun. The
  planned 8 rounds were not steady, so one block was added. Under the
  corrected rule rounds 5 to 12 are steady, two whole blocks in which every
  cell ran twice in every position; the record's first version, under the
  original rule, reported rounds 3 to 12.
- Reference (head, medians over rounds 5 to 12): model-only decode of 128
  steps `3.557`, `3.545`, and `3.537` s at 32, 128, and 512 source tokens;
  prefill `48.6`, `61.0`, and `161.3` ms; natural loops `1.110` s (model API)
  and `1.413` s (public coordinator); strict load `0.940` and `0.934` s. On the
  same host the head takes 0.30 to 0.96 of the September source's time on
  every gated metric. Every gated median of both binaries is below its
  September 10 value, and every token hash is unchanged. These medians, not
  the September 10 summaries, are what later sources are judged against, at
  the unchanged 5% alert and confirmed 10% failure thresholds.
- Cold first token (diagnostic, not gated): head median `0.131` s (range
  `0.120` to `0.227` s) in the baseline benchmark and `0.159` s (`0.118` to
  `0.241` s) in the public one; September source `0.243` s and `0.282` s.
  In every cell it correlates with the shader-cache growth of the same
  process (Spearman +0.70 to +0.87) and falls over the rounds. The five
  contaminated attempts ran the same binary and benchmark as their reruns
  and grew the shader cache by 82,368 to 724,816 bytes just before them, so
  those reruns started warmer. The head's baseline cell has two such reruns
  in rounds 5 to 12; without them its median is `0.155` s. The record
  keeps the measured correlations, with and without those rounds, apart
  from the inferred explanation (Metal pipeline compilation against a
  growing shader cache).
- Unchanged: the v0.1 release record, the September 10 summaries, and the
  earlier rounds' records keep their bytes (`tests/acceptance_records.rs`
  pins the release record's digest), the support claims, and the documented
  historical slowdown. Not run: the long-prefill series, a supervised memory
  run, the FLAN-T5-small benchmarks, and CUDA/ROCm.
- Source validation at `0d3bba6` (no library source, Cargo manifest, or
  lockfile changed in this round) passes: formatting; warning-denied Clippy
  of all targets on nightly and on 1.99.1 with all features and with
  `std,flex,cpu,cuda,rocm,tokenizers,chat-templates,autodiff,train`, and on
  1.99.1 for `qwen35_benchmarks` and `acceptance_records` with the Metal
  profile's features (the only build that compiles the edited Metal module);
  `cargo test --locked` with default features (3,734 passed, 83 ignored) and
  with `std,flex,tokenizers,chat-templates,autodiff,train` (4,037 passed, 113
  ignored); the Rust 1.92.0 check of all targets with the latter features;
  warning-denied private rustdoc; the documentation audit (0 gaps in 23,657
  authored items); and the 632 Python tests (14 opt-in native fixtures
  skipped). Not run: `check_release.py --gate source`, coverage, and the
  Metal checkpoint gates, which no change here reaches.

### Re-baseline review amendment (October 19)

The PR #1 review of the re-baseline found five faults, each verified against
the committed campaign before any change. The record was rebuilt from the
unchanged evidence, and its `review_amendment` block says what changed.
No benchmark ran again and no support claim changed.

- Steady state: the original rule (the earliest window of at least six
  final rounds whose half-medians agree within 2.5%) was ill-conditioned.
  Only the window from round 3 passed; those from rounds 1, 2, and 4 to 7
  each failed on a single strict load, and that window was not whole
  Latin-square blocks (per-position counts 2/3/3/2 or 3/2/2/3). The
  [corrected rule](BENCHMARKS.md#metrics-steady-state-and-statistics) scans
  whole blocks back from the end and requires a drift to exceed both 2.5% and
  three standard errors of the later rounds' robust noise. The campaign is
  steady from round 5, and the 8-round campaign is still not steady. The
  head's reference medians move by at most 0.65%. Synthetic tests cover a
  later block that drifts after an earlier window passed, noise against
  shift, outliers and trends among the later rounds, and seeded random
  campaigns.
- Reference binary: the reference and control blocks now record their
  executable's SHA-256, source commit, tree status, rustc, rustup toolchain,
  features, and profile, and `tests/acceptance_records.rs` requires them.
  A controlled rerun must run that executable or a clean build of that
  commit with the same compiler, features, and profile that reproduces the
  reference tokens; any other label is refused, with tests for each
  mismatch.
- Compiler: rustc and the rustup toolchain are part of the series identity,
  so a campaign that mixes compilers is refused and a candidate built with
  another compiler is not comparable.
- Cold first token: contaminated attempts warmed the shader cache before
  their reruns. Each cell now names those reruns and their attempts' growth
  and repeats its statistics and correlations without them.
- Evidence: every measurement file of the record's first version keeps its
  bytes (the record test pins their combined digest). `analysis/analysis.log`
  is kept as the original rule's analysis, and `analysis/analysis-20261019.log`
  is the corrected one.
- Process: the earlier commit `4fd7942` was staged with `git commit -a`,
  which AGENTS.md forbids. It contains only this file's validation note, so
  nothing unrelated was swept in. The commit is kept as it is, because
  rewriting it would change no content, and this round stages explicit
  paths.
- Source validation of the tree committed as `33c33ff` passes. This round
  changed the protocol script, its Python tests, the record and its
  harness, `tests/acceptance_records.rs`, and documentation; no library
  source, Cargo manifest, or lockfile changed. The checks were:
  formatting; warning-denied Clippy of all targets on the default nightly
  (1.94.0-nightly 2025-12-22) and on 1.99.1, with all features and with
  `std,flex,cpu,cuda,rocm,tokenizers,chat-templates,autodiff,train`;
  `cargo test --locked` with default features (3,734 passed, 83 ignored) and
  with `std,flex,tokenizers,chat-templates,autodiff,train` (4,037 passed, 113
  ignored); the Rust 1.92.0 check of all targets with the latter features;
  warning-denied private rustdoc; the documentation audit (0 gaps in 23,659
  authored items); and the 645 Python tests (14 opt-in native fixtures
  skipped). Not run: `check_release.py --gate source`; coverage; the
  Metal-feature Clippy of `qwen35_benchmarks`, which this round does not
  touch; and every benchmark and Metal checkpoint gate, since no
  measurement was repeated.

### Nemotron-H envelope round (October 18)

The [Nemotron-H envelope record](acceptance/measurements/nemotron-h-envelope-20261018.json)
proposed to replace the Nemotron-H official-precision gate's floor, the worst
cosine of two official F16 graphs with no slack, by the envelope rule of the
Llama-family and Gemma gates, applied to the gate's row statistic. The
maintainer did not adopt the rule (the decision below); the record's
measurements stand as diagnostic evidence.

- Method: registered and committed (`8ad5fb9`) before any new official graph
  or Burn row. The statistic is a row's normalized deviation
  `sqrt(2 (1 - cosine))` from its F32 truth row; each path's envelope is the
  largest worst-row deviation of four official F16 graphs (CPU and MPS, eager
  and SDPA attention), and its slack the largest leave-one-out ratio rounded
  up to two significant digits.
- Graphs: `scripts/generate_nemotron_h_f16_graph_reference.py` produced the
  CPU and MPS SDPA graphs under the heavy-model lock, each differing from its
  device's existing graph only in the attention implementation, with the
  precision tool's 16 GiB resident budget (CPU 497 s, MPS 602 s). A first,
  resident MPS load grew swap by 12.5 GiB in 80 s and was stopped by the
  watchdog; its kill left both generators orphaned for about a minute, and the
  driver now kills the process group. A control repeating the oracle's MPS
  eager graph is not bitwise equal to the oracle (cosine `0.999686` at worst).
- Derivation (committed `0a6a124`, before any Burn row): the largest
  leave-one-out ratios are `1.0002`, `1.0042`, and `1.0046`, so every slack is
  `1.1`, set by the rounding; the cosine floors are `0.999025` (prompt),
  `0.993248` (teacher), and `0.998333` (cached), from `0.999194`, `0.994466`,
  and `0.998635`.
- Gate at `2cf83d7` (the library code of `fa8426e`), in its own process under
  the lock: passed under the proposed rule. Cached decision 22 reproduces
  `0.998558`, `1.0231` of the envelope and `0.930` of the bound; teacher rows
  at least `0.996039` (decision 30); prompt `0.999200`; 32/32 top-1 on both
  paths. The cached row sits further outside the four-graph envelope than any
  official graph does (`1.0046`), so the pass rested on the rounded slack.
- Source validation at `2cf83d7`: `cargo fmt --check`, warning-denied Clippy
  of the Nemotron target with and without Metal, its tests on nightly (debug,
  and release with Metal) and on MSRV 1.92.0, and the bundle-only
  `official_f16_graphs_admit_each_other_leave_one_out`; the Python tests at
  the record commit. Not run: the crate-wide test and Clippy matrix, the
  documentation audit, `check_release.py`, the other checkpoints' gates (no
  library code changed), CUDA, and coverage.
  `scripts/tests/test_nemotron_h_envelope_record.py` recomputes the record's
  statuses, figures, quotes, and identities.

### Nemotron-H envelope decision (October 18)

The [envelope decision record](acceptance/measurements/nemotron-h-envelope-decision-20261018.json)
extends the envelope record, which stays byte-identical, with the
maintainer's decision of October 18: the official-precision gate stays an
open finding, and the four-graph envelope rule is not adopted, because its
slack is `1.1` only by rounding leave-one-out ratios of at most `1.0046` and
Burn's cached decision 22 lies at `1.023` of the envelope.

- Rule: the gate again requires exact top-1 and, on each path, a cosine to
  the F32 truth at least the worst cosine of the MPS/F16 oracle and the
  CPU/F16 rows (prompt `0.999194145`, teacher `0.994466421`, cached
  `0.998635047`), with no slack. Every row is measured before any is judged.
  The compiled slacks and the leave-one-out assertion are removed; the F16
  graph bundles are optional, and when they are supplied the gate prints the
  four-graph envelope, each graph's leave-one-out ratio, the slack the
  registered method would round to (marked not adopted), and Burn's worst row
  of each path as a multiple of the envelope, all judging nothing.
- Verdict (inferred, not measured at the new source): applied to the rows
  measured at `2cf83d7`, whose library code the new source compiles, the gate
  fails at cached decision 22 (`0.998557984` against `0.998635047`) and at no
  other row. The 30B gate was not rerun; the bundle-only
  `reports_official_f16_floors_and_four_graph_envelope` recomputes the floors
  and the envelope from the authenticated bundles at the new source.
- Corrections to the envelope record: at teacher decision 30 the official F16
  graphs reach `0.999958`, `0.999346`, `0.999968`, and `0.999954` (CPU eager,
  CPU SDPA, MPS eager, MPS SDPA), not all near `0.99996`; the teacher
  decision-18 spike is absent only from CPU eager, so it does not follow the
  attention path alone; the hidden traces' minimum against the F16 oracle is
  `0.99999496`, not at least `0.999995`; and the MPS SDPA graph ran with the
  16 GiB block budget that the reproduction command omitted.
- Revision before integration (the first version, committed at `665762c`, is
  pinned by digest and otherwise unchanged): next to the verdict, the record
  lists the official F16 rows outside the floor pair that fall below a
  restored floor, measured by the envelope round's derivation (CPU SDPA at
  teacher decision 18, MPS SDPA and the MPS eager control at cached decision
  22; diagnostic context, the rule unchanged), and corrects two statements:
  the floor descriptions that called it the worst official F16 row, and its
  own correction of the derivation tool's docstring, which did not say that
  the edit at `530a82a` changed the tool's SHA-256 from the `2c4b5fc1...`
  that `derivation/envelope.txt` records to `b8a487bd...`, comments and
  docstrings only.
- The record lists the source checks run at its documentation commit, the
  checks not run, and their results;
  `scripts/tests/test_nemotron_h_envelope_decision_record.py` recomputes its
  figures, quotes, and identities and keeps the earlier records byte-identical.

### CUDA campaign (December 24)

The [CUDA record](acceptance/measurements/cuda-l40s-20261224.json) holds the
first recorded runs of this crate on NVIDIA GPUs. Every F32 gate passes
(FLAN-T5-small's on the V100 only, because it refuses TF32), but the campaign as
a whole does not: four half-precision gates fail on the L40S.
The diagnosis below finds no defect in this crate for three of them. The fourth,
Qwen2-7B in BF16, fails because this crate rounds a projection with a bias twice.
No tolerance was changed and no checkpoint is promoted.

**January 2, 2027:** this section describes `f05357cc`. Since pull request 23, F16 and
BF16 models compute attention in F32. In the
[campaign of January 2](#cuda-campaign-january-2) failures 2 and 3 no longer occur, and
failures 1 and 4 do. A projection with a bias is still rounded twice on `main`, so that
rounding alone does not make Qwen2-7B fail.

- Source: `f05357cc`, built with Rust 1.99.1 and CUDA 12.8 (nvcc 12.8.61) on an
  SGE cluster, where the CPU tests of the same binaries pass too. What the parts
  marked † measured on a GPU comes from snapshots with the same library code and
  more tests; the record lists their jobs under `snapshot_jobs` and
  `diagnosis_jobs`. Its `cluster_jobs` names every job with its status, and the
  reason of each step that failed outside this campaign.
- GPUs: an NVIDIA L40S (compute capability 8.9, driver 610.57.04), where F32
  products use TF32, and a Tesla V100 with 16 GB (7.0, driver 580.178.04), which
  multiplies in F32.
- Checkpoints: all 21 weight files equal the pinned revisions, by the SHA-256 in
  the Git LFS pointer of each file.
- Suites: all 27 CUDA tests of backend parity and the tiny goldens pass on both
  GPUs.

The table gives each checkpoint's largest deviation of a logit from its
reference. An F32 run on the L40S is held to the TF32 tolerance in parentheses,
and on the V100 to the gate's own F32 tolerance. `scripts/cuda/gpu.sh` fixes the
former at twice the largest deviation of the prompts in October's unrecorded run
of `6aafede`, or more. It did not count that run's cached decodes, which use more
than half of the tolerance for Llama-3.1-8B and gemma-3-4b-it, as they do here. A
BF16 or F16 run of the Llama family or Gemma is held to the official envelope of
each prompt, and one of gpt-oss to `2.7`, so a larger figure is not a worse
result.

| Checkpoint | F32, L40S | F32, V100 | BF16, L40S | F16, L40S |
| --- | --- | --- | --- | --- |
| SmolLM-135M | `0.083` (0.2) | `1.4e-4` | `2.00` | `0.54`, **fails** (1) |
| SmolLM3-3B | `0.075` (0.2) | `1.9e-4` | `6.67` | `0.50` |
| Qwen3-4B | `0.043` (0.1) | too large | `1.20`, **fails** (2) | `0.17` |
| Qwen2-7B | `0.27` (1) | too large | `8.61`, **fails** (3) | no official envelope |
| Llama-3.1-8B | `0.014` (0.02) | too large | `0.19` | `0.11` |
| gemma-3-4b-it | `0.060` (0.1) | too large | `1.09` | refused, as intended |
| gemma-3-4b-it, 1,237 tokens | `0.074` (0.15) | too large | `9.59`, cache **fails** (4) | refused, as intended |
| gpt-oss-20b, 1 layer | `0.0091` (0.02) | `3.2e-5` | `0.58` | not run |
| gpt-oss-20b, 4 layers | `0.025` (0.1) | too large | `2.52` | `0.12` |
| gpt-oss-20b | too large | too large | `2.19` | not run |
| FLAN-T5-small | refuses TF32, as intended | `8.4e-5` | no gate | no gate |

The four failures repeat October's values exactly:

1. SmolLM-135M in F16, prompt 0: largest deviation `0.536` (bound `0.472`), mean
   `0.0424` (bound `0.0385`).
2. Qwen3-4B in BF16, cached decode: largest deviation `1.199` at step 23 (bound
   `1.054`), mean `0.147` (bound `0.100`).
3. Qwen2-7B in BF16, prompt 1, with and without a cache: mean `0.567` (bound
   `0.406`).
4. gemma-3-4b-it in BF16, position 999 of a cached chunk of 1,000 tokens:
   `0.531` from the stateless pass (provisional tolerance `0.5`).

**What the failures mean** †. A half-precision matrix product is an F32 sum that
is rounded once, and nothing fixes the order of its terms.
`scripts/cuda/summation_order.py` evaluates PyTorch's own eager graph on the same
GPU in 200 random orders, drawn anew for every layer and prompt, and counts how
many would fail the same gate:

- Failures 1 and 2 lie inside the spread of correct evaluations. For SmolLM-135M,
  2.5% of the orders exceed the bound on the largest deviation and 8.5% the
  bound on the mean; for Qwen3-4B, 8% and 27%. Between 1% and 4% of the orders
  deviate at least as much as this crate does. With F32 products or with Burn's
  attention 0% to 3.5% do, and in a first set of 200 orders with F32 products none
  reached SmolLM-135M's values. The envelope of four official graphs is narrower
  than that spread. On the V100, which adds F16 products more accurately,
  SmolLM-135M passes the same gate with `0.364` and `0.0370`.
- That spread grows with the rounding error of the sums. On a CPU whose F32 sums
  are as accurate as a chain of additions, which this crate's F16 products on the
  L40S about match, 16% and 27% of 2,000 orders exceed the two bounds of failure
  1, and 7% and 16% deviate at least as much as this crate does. With sums three
  times as accurate, 1% and 2% exceed them.
- Failure 4 is a tolerance below the model's own rounding: 76.8% of the pairs of
  60 orders differ from each other by more than `0.5` there.
- Failure 3 comes from this crate. `operations::linear` rounds a projection with a
  bias twice, after the product and after adding the bias; PyTorch rounds it once.
  With that second rounding, PyTorch's eager graph exceeds the bound on prompt 1 in
  all of 200 orders, with a median of `0.574` beside this crate's `0.567`. Without
  it 9% of the orders exceed the bound, and the largest reaches `0.475`. Burn's
  softmax, which rounds every step, does not widen that spread.
- Single blocks show the same. All other steps round at the same places: with an
  F32 softmax, 82 of the 108 blocks of Qwen3-4B, which has no such bias, have
  exactly the error of PyTorch's. None of the 84 blocks of Qwen2-7B has. Its first
  block makes 88% of the squared error of all blocks on prompt 1. There, on every
  sequence, this crate lies among 20 random orders with the second rounding and
  outside 20 orders without it.
- Failure 3 was seen only where the attention scores are rounded to BF16 as well,
  as Burn does on CUDA. Flex also rounds such a projection twice but keeps the
  scores in F32, and there this gate passes with a mean of `0.138` on prompt 1
  ([record](acceptance/measurements/half-precision-envelope-20261018.json)),
  like PyTorch's SDPA graphs (`0.155` on the CPU, `0.146` on MPS). gpt-oss-20b,
  the only other checkpoint here with biased projections, passes on CUDA.
- The second rounding is not worse everywhere. On prompt 2 this crate is closer to
  the truth than every order without it, and over many positions it is no less
  accurate than PyTorch's eager graph (next table).
- Rounding the bias once would not make this gate safe, because PyTorch's eager
  graph often fails it too: 36% of the orders exceed the bound on the mean of
  prompt 0, and 39% the bound on the largest deviation of the cached decode. This
  crate meets both.

**Accuracy over many positions** †. `scripts/cuda/half_precision_population.py`
compares 64 rows of 32 tokens (256 for SmolLM-135M) with an F32 truth (F64 for
SmolLM-135M and Qwen3.5-0.8B). The table gives the median over the positions after
the first of the largest logit error:

| Checkpoint | PyTorch, eager | PyTorch, SDPA | This crate |
| --- | --- | --- | --- |
| SmolLM-135M, F16 | `0.0302` | `0.0295` | `0.0301` |
| SmolLM-135M, BF16 | `0.242` | `0.237` | `0.244` |
| Qwen3-4B, BF16 | `0.163` | `0.140` | `0.161` |
| Qwen2-7B, BF16 | `1.29` | `0.167` | `1.17` |
| Qwen3.5-0.8B, F16 | `0.0173` | `0.0167` | `0.0168` |

This crate is as accurate as PyTorch's eager graph. For Qwen2-7B, PyTorch's
fused attention is seven times more accurate, because it keeps the attention
scores in F32: the eager graph reaches `0.169` when only its scores stay in F32
(`f32_scores` in `scripts/cuda/attention_graphs.py`). On CUDA this crate ran
Burn's fallback attention, which rounds the scores to the activation dtype, as
the eager graph does, and then every step of the softmax. These results called for
two changes. The first was to keep the scores in F32 there, as on Flex. Pull request 23
made it on January 2, 2027, and the last column of the table was not measured again
since. The second is to round a projection with a bias once. It is finished on another
branch and not on `main`.

The gates of failures 2 and 4 pass on Flex too, with `0.699` and `0.031` instead
of `1.199` and `0.531`. Flex also adds in other orders, so this did not show that
unrounded scores are enough for them. In the [campaign of January 2](#cuda-campaign-january-2),
with unrounded scores on CUDA, the first value is `0.464` and passes, and the second is
`0.750` and fails.

TF32 does not stand in the way of either change: it keeps 11 significant bits, so
F16 and BF16 operands that are widened to F32 reach the tensor cores unrounded. Only the
attention probabilities, which are F32 numbers now, are rounded there. TF32
does round the operands of an F32 model: in F32, Qwen3.5-0.8B has a median error of
`0.0070` here and of `2.1e-5` in PyTorch, which leaves TF32 off by default.

**Single operations** †. Additions, products, casts and matrix products round as
the gates assume, and the expert router stays total for rows without a finite
score (`tests/cuda_operations.rs`). Packed Q4 and Q8 projections run without
unpacking the weight and stay within their derived bounds
(`tests/packed_cuda_kernels.rs`). All raw Q4 products with several rows are right,
378 on the L40S and 252 (without BF16) on the V100, so the row-by-row evaluation
in `operations::linear` is needed on neither. The first version of that test
refused 26 right products, because its fixed limits lay below the rounding of a
correct kernel; it now derives each limit, and `checks/packed_limits.py` in the
record's folder repeats what the first version printed. On the V100, BF16 products
do not compile
([docs/upstream/18](docs/upstream/18-cubecl-bf16-tensor-cores-before-ampere.md)).

**Qwen3.5-0.8B** †. On both GPUs the official 32-token chat generation and the
padded batch pass in F16. Packed Q8 and Q4 models agree there with the same packed
models on Flex in F32 (cosine at least `0.999998`) and with their own stateless
pass.

**Speed** †. Tokens per second on an L40S for a 512-token prompt and for 128
cached greedy steps after it, batch 1, beside llama.cpp `f863e43` with flash
attention on the same type of GPU. Ours are medians of 10 repetitions after 3
warm-ups, llama.cpp's the averages of 10 that `llama-bench` prints. One slow
repetition lowers its average for the prompt of SmolLM-135M, whose median is
114,352.

| Checkpoint | Prompt | llama.cpp | Decode | llama.cpp | Peak memory |
| --- | --- | --- | --- | --- | --- |
| SmolLM-135M, F16 | 28,459 | 109,456 | 59.9 | 938 | 1,045 MiB |
| Qwen3.5-0.8B, F16 | 9,206 | 19,264 | 37.4 | 380 | 2,485 MiB |
| Qwen3.5-0.8B, Q8 | 8,803 | 19,199 | 28.1 | 556 | 1,973 MiB |
| Qwen3.5-0.8B, Q4 | 98 | 19,185 | 32.5 | 732 | 1,749 MiB |
| Llama-3.1-8B, BF16 | 2,961 | 8,134 | 14.7 | 47.5 | 16,981 MiB |

A profile of single decode steps shows two limits:

- Small models wait for the host. SmolLM-135M launches 2,502 kernels per token,
  and the GPU works for 11.5 ms of a step of 16.7 ms.
- Llama-3.1-8B waits for the GPU, which works for 66.7 ms of a step of 68.2 ms,
  57.1 ms of it on matrix products with one row. llama.cpp's whole step takes
  21.1 ms.

Finding the largest of Qwen3.5's 248,320 logits takes 4.9 ms, a fifth of the
GPU's work in that step. The Q4 prompt is slow because its products run row by
row.

**Not run:** one campaign of a single commit with every group, gpt-oss-20b in F16
with one or all layers, F16 models other than SmolLM-135M and Qwen3.5-0.8B on a
V100, any other CUDA GPU, and ROCm. An RTX 3090 was tried, but that machine lacks
headers that tensor cores need ([SUPPORT.md](SUPPORT.md)). The record's `not_run`
gives the details.

**Repeating it.** `scripts/cuda/rerun.sh submit <commit>` ([CUDA](#experimental-real-checkpoint-gates))
does all of this for a later commit. From the parts measured here it should take
about 70 minutes plus the time in the queue: 8 to 15 minutes to build, and then
two GPUs at once for about 55 minutes. With all its default groups it has not yet run
in one piece. With fewer it has, on [January 2](#cuda-campaign-january-2). The
llama.cpp steps need a one-time build, which `scripts/cuda/llama_cpp_build.sh`
describes, and are skipped without it.

### CUDA campaign (January 2)

The [January CUDA record](acceptance/measurements/cuda-l40s-20270102.json) repeats the
gates of the [December campaign](#cuda-campaign-december-24) after pull request 23.
Since that change, F16 and BF16 models compute attention in F32 and round its output
once. Two of December's four failures are gone: Qwen3-4B and Qwen2-7B pass in BF16.
Two remain: SmolLM-135M in F16, and a comparison of gemma-3-4b-it in BF16 with itself.
So the campaign as a whole does not pass. Every F32 gate passes, as in December
(FLAN-T5-small's on the V100 only, because it refuses TF32). No tolerance was changed
and no checkpoint is promoted.

- Source: `b633c30c`, whose files are those of pull request 23 on `main`
  (`bf55970a`). It is the last of 18 pull requests that were merged after December's
  commit, so a difference between the two campaigns need not come from the attention.
- Machines and tools: an NVIDIA L40S and a Tesla V100 with 16 GB, with the drivers,
  Rust version, and CUDA toolkit of December. The CPU tests of the same binaries pass too.
- Checkpoints and references: all 200 files have December's SHA-256.
- Suites: all 59 tests pass on both GPUs. They are backend parity, the tiny goldens,
  single operations, packed kernels, and ten tests inside the library. On the V100 they
  leave out BF16 products, which do not compile there.
- F32: every gate prints the same deviations as in December.

The table gives each checkpoint's largest deviation of a logit from its reference.
Tolerances, bounds, and the limit `2.7` of gpt-oss are December's.

| Checkpoint | F32, L40S | F32, V100 | BF16, L40S | F16, L40S |
| --- | --- | --- | --- | --- |
| SmolLM-135M | `0.083` (0.2) | `1.4e-4` | `2.00` | `0.54`, **fails** (1) |
| SmolLM3-3B | `0.075` (0.2) | not run | `6.67` | `0.50` |
| Qwen3-4B | `0.043` (0.1) | too large | `0.90` | `0.17` |
| Qwen2-7B | `0.27` (1) | too large | `11.03` | no official envelope |
| Llama-3.1-8B | `0.014` (0.02) | too large | `0.22` | `0.11` |
| gemma-3-4b-it | `0.060` (0.1) | too large | `1.21` | refused, as intended |
| gemma-3-4b-it, 1,237 tokens | `0.074` (0.15) | too large | `6.90`, cache **fails** (2) | refused, as intended |
| gpt-oss-20b, 1 layer | `0.0091` (0.02) | not run | `0.87` | not run |
| gpt-oss-20b, 4 layers | `0.025` (0.1) | too large | `2.07` | `0.13` |
| gpt-oss-20b | too large | too large | `2.56` | not run |
| FLAN-T5-small | refuses TF32, as intended | `8.4e-5` | no gate | no gate |

The `11.03` of Qwen2-7B lies at the first token of prompt 2, where `16.3` is allowed.
December's run stopped before that prompt. In BF16 no greedy step of SmolLM-135M,
SmolLM3-3B, or Qwen2-7B is decisive, so these gates judge the cached rows by the
envelope alone (`TRANSFORMERS_LLAMA_FAMILY_MIN_GREEDY=0`), as documented above. On the
V100, SmolLM-135M passes in F16 on all prompts and in cached decoding, with `0.364` and a
mean of `0.0363` on prompt 0.

The checks that failed in December. The last row is no failure: it gives the distance of
Gemma's logits from the official ones.

| Check | December 24 | January 2 | Bound |
| --- | --- | --- | --- |
| Qwen3-4B, BF16, cached decode, largest deviation | `1.199` | `0.464` | `1.054` |
| Qwen3-4B, BF16, cached decode, mean | `0.147` | `0.052` | `0.100` |
| Qwen2-7B, BF16, prompt 1, mean | `0.567` | `0.155` | `0.406` |
| SmolLM-135M, F16, prompt 0, largest deviation (1) | `0.536` | `0.536` | `0.472` |
| SmolLM-135M, F16, prompt 0, mean (1) | `0.0424` | `0.0461` | `0.0385` |
| gemma-3-4b-it, BF16, position 999 of a cached chunk, from the stateless pass (2) | `0.531` | `0.750` | `0.5`, provisional |
| The same logits, from the official ones | `0.538` | `0.341` | `15.3` |

Qwen2-7B is now as close to the truth on prompt 1 as PyTorch's fused attention on the CPU
(`0.155`). It passes although this crate still rounds a projection with a bias twice, so
that rounding alone does not make this gate fail. Rounding it once is finished on another
branch and not on `main`.

**What the two failures mean.**

- Failure 1 repeats December's largest deviation to the last digit. It lies at the first
  token. That token attends only to itself, with probability 1, so its logits do not
  depend on the attention scores. The same holds for the 18 other half-precision prompts
  whose largest deviation lies at the first token in both campaigns: not one of these
  figures changed.
- December's [random summation orders](#cuda-campaign-december-24) show that the order
  in which products add their terms is enough to fail this check. Of 200 orders of
  PyTorch's own graph on an L40S, 2.5% exceed the bound on the largest deviation, and 1%
  deviate at least as much as this crate.
- The mean rose from `0.0424` to `0.0461`. In the same 200 orders, 8.5% exceed the bound
  on the mean and the largest reaches `0.0482`, but 95% stay at or below `0.0398`. So
  `0.0461` is possible there, and rare. Those orders rounded the attention scores to F16,
  as this crate did in December.
- With the new attention, the orders were evaluated on a CPU only. Its F32 sums are
  about as accurate as the L40S's F16 products. 16% and 27% of 2,000 orders exceed the two
  bounds there, about as many as with scores in F16, and 7% and 7% deviate at least as much
  as this crate (`checks/smollm_f16_orders.py` in the record's folder). With probabilities
  rounded to TF32, as on the L40S, the shares are 16%, 25%, 7%, and 4%.
- All this shows that a correct evaluation can fail this gate. It does not show that
  nothing else contributes to the deviation.
- Failure 2 compares two passes of this crate. The cached chunk came closer to the
  official logits and moved away from the pass without a cache. Two random orders of
  PyTorch's graph differ there by `0.625` in the median and by up to `1.25`, but with
  scores in BF16. With scores in F32 no orders were compared, so for the new attention
  this failure is not explained.

**What else moved.**

- The mean deviations of Qwen3-4B and Qwen2-7B fell on every prompt that both campaigns
  reached, and in cached decoding. Those of every other model moved both ways.
- gpt-oss-20b comes close to its limit in BF16: `2.56` of `2.7`, after `2.19` in
  December. With four layers its mean on prompt 0 rose from `0.020` to `0.130`. The cause
  was not examined.
- On the L40S, ten of these gates decode 32 steps in BF16 or F16 and then compare the
  cached rows with those of a pass without a cache. In December nine got that far, and the
  rows were equal in each. Now they differ in all ten, by up to `0.875` in BF16 and `0.078`
  in F16 (both SmolLM3-3B). On the V100 the gap of SmolLM-135M in F16 went from 0 to
  `0.057`. The gates print these gaps and do not judge them. The cause was not measured.
- Padded rows changed in the same way. On the L40S, 14 of these gates compare 45 rows of
  a padded batch in BF16 or F16 with a pass over each row alone. In December all 45 were
  equal. Now 11 differ, by up to `0.158` (gemma-3-4b-it in BF16), where the gates allow
  `0.5`. On the V100, two of the three rows of SmolLM-135M in F16 differ, by up to
  `0.031`.

**Qwen3.5-0.8B** passes its three tests on the L40S, as in December: the official 32-token
chat generation and a padded batch in F16, and packed Q8 and Q4 models. The packed models
agree with the same ones on Flex in F32 (cosine at least `0.999998`) and with their own
stateless pass.

**One attention call** got more accurate. `tests/cuda_operations.rs` compares it with the
exact result, in units of `u · Σ p|v|`, where `u` is the unit roundoff of the dtype. One
rounding of the output gives at most 1. On the L40S, TF32 also rounds the probabilities
to 11 bits before they multiply the values.

| GPU, dtype | Root mean square, December 24 | January 2 | Largest, December 24 | January 2 |
| --- | --- | --- | --- | --- |
| L40S, F16 | `0.632` | `0.404` | `1.988` | `1.151` |
| L40S, BF16 | `0.618` | `0.386` | `2.234` | `0.981` |
| V100, F16 | `0.625` | `0.382` | `1.988` | `0.945` |

**Speed.** Tokens per second on an L40S, measured as in December: a 512-token prompt, then
128 cached greedy steps, batch 1, medians of 10 repetitions after 3 warm-ups.

| Checkpoint | Prompt, December 24 | January 2 | Decode, December 24 | January 2 | Peak memory, December 24 | January 2 |
| --- | --- | --- | --- | --- | --- | --- |
| SmolLM-135M, F16 | 28,459 | 28,223 | 59.9 | 57.4 | 1,045 MiB | 1,045 MiB |
| Qwen3.5-0.8B, F16 | 9,206 | 8,702 | 37.4 | 37.4 | 2,485 MiB | 2,517 MiB |
| Llama-3.1-8B, BF16 | 2,961 | 2,890 | 14.7 | 14.4 | 16,981 MiB | 17,013 MiB |

Prompts run 0.8% to 5.5% slower than in December, and decoding 0.2% to 4.1%. With
`generate_causal`, which reads the prompt and decodes, SmolLM-135M is 3.9% slower,
Llama-3.1-8B 1.3% slower, and Qwen3.5-0.8B 0.4% faster. All 18 pull requests are in these
differences. What the attention costs by itself was not measured on CUDA. The two
campaigns also used different machines, with the same model of GPU and of processor and
the same driver. Packed weights, llama.cpp, and the profile of a decode step were not
repeated.

**Repeating it.** This time one call of `scripts/cuda/rerun.sh submit` did everything. It
took 62 minutes from the start of the build to the end of the last job. In 12 of them no
job ran, because all waited in the queue. It ran fewer groups than the script's default:
no random orders, no llama.cpp, no packed weights in the speed runs, no profiles, and on
the V100 no SmolLM3-3B and no gpt-oss-20b.

**Not run:** random orders on a GPU and the accuracy over many positions with the new
attention, a LoRA adapter on a real checkpoint (last run on CUDA on December 25),
Qwen3.5-0.8B on the V100, and ROCm. The record's `not_run` gives the details. Three test
programs that the campaign does not build passed on an RTX 3090 with the same sources:
`burn_contracts`, `deepseek_activations`, and `sparse_dictionary_backends`.

Record each replay as a new measurement with its exact source identity; do not
overwrite the historical records below.

## v0.1 release qualification

The [release record](acceptance/measurements/v0_1-release-20260910.json) promotes
the bounded Qwen3.5-0.8B Metal/F16 base-text and FLAN-T5-small Flex/F32 /
Metal/F32 profiles. On September 10 the user explicitly approved the controlled
Qwen measurements as the v0.1 baseline, while retaining the unexplained
historical slowdown. This changes the baseline policy, not the measured results
or the future 5% alert / confirmed 10% failure thresholds. No new benchmark is
claimed by that approval. On October 18 the maintainer re-baselined
Qwen3.5-0.8B on the current host and made cold first token a diagnostic; the
[re-baseline record](acceptance/measurements/qwen3.5-0.8b-metal-rebaseline-20261018.json)
is now the reference for future Qwen comparisons, and the release record is
unchanged. Larger families, quantized quality and real-weight
MTP remain experimental.

The [`b4d6410` source-gate record](acceptance/measurements/v0_1-source-gates-20260910.json)
passes **1,184 Rust tests / 30 opt-in ignores**, all 17 source/Rust 1.92/backend/
package commands, and separate all-feature warning-denied Clippy. Independently
reauthenticated authored-function line coverage is **32,879 / 36,530 (90.0055%)**
crate-wide and **15,560 / 16,377 (95.0113%)** shared/core, passing both unchanged
thresholds with the same 79 whole-test-file exclusions and zero Burn exclusions.
The exact-source manual interpretation is not a general macro-closure or branch
coverage claim. Later sections retain historical failures at their own snapshots.

Both unchanged public examples were replayed from this source after the tokenizer
fix: Qwen/Metal reproduces the previous 32-token text exactly, and FLAN/Flex
reproduces the previous translation and six-token EOS metadata. Full pinned
artifact, binary and source hashes remain identical before/after each run.
These functional checks do not supply new performance measurements.

The original historical Qwen timing gate failed and its cause remains unknown.
The explicit user decision, not old/current agreement alone, permits the new
baseline and the bounded support promotion. The changelog is dated September 10.
Package verification is repeated on the final committed source, with commit and
archive SHA-256 retained beside the local artifact. No publication or tag has
been created. All older sections below retain their snapshot-specific outcomes,
including pre-promotion false flags and then-open gates; they do not override
the current release record.

## Reproducible source checks

The standard-library-only [runner](scripts/check_release.py) executes explicit
groups, fails on the first failed command, and records command arrays, exit
statuses, elapsed times, logs, and coverage summaries in a new directory under
`target/release-gates/`. It never runs a shell, changes Git refs, or downloads
models. With `--offline`, a run also stops if a Rust toolchain is missing, where rustup
would download it. `--dry-run` prints the command plan without writing files.

```sh
python3 scripts/check_release.py --gate source --offline
python3 scripts/check_release.py --gate msrv --msrv-toolchain 1.92.0 --offline
python3 scripts/check_release.py --gate coverage --toolchain nightly --offline
python3 scripts/check_release.py --gate dependencies
python3 scripts/check_release.py --gate accelerator-compile --offline
python3 scripts/check_release.py --gate package --offline
python3 scripts/check_release.py --gate guides --offline
VERUS=/path/to/verus python3 scripts/check_release.py --gate verus
```

The `source` gate also lints and tests the packages that have a lockfile of their
own, `scripts/coverage-layout`, `fuzz`, and `server`, with the commands that CI has for
them. No build of the library compiles these packages. Fuzzing campaigns are not part
of it.

The `accelerator-compile` gate checks the library with each GPU backend alone,
and then every target with each GPU backend alone. A lint of all features is no
substitute: the tests of Metal's packed kernels are left out of a build that also
has `rocm`.

The `guides` gate compiles every Rust block of `README.md`, `EXPERIMENTS.md`,
`DICTIONARIES.md`, `TRAINING.md`, `SERVING.md`, `V0_2_INTERFACE.md`, and the
chapters in `book/src` as a doctest of a scratch crate that depends on this one
by path, as a downstream user would. It skips the book's `rust,ignore` blocks,
which hold only includes of example code, because the example builds compile
that. The gate also fails when the book includes missing code, has a broken link
within the book or into this repository, or has a chapter that `SUMMARY.md` does
not list. It does not check links to other sites or to the published API
reference. A fragment that assumes a model or an input is compiled inside the
context named by a hidden `doctest NAME` comment above it, defined by a
`doctest-context NAME` comment in the same guide; an unknown or unused context
fails the gate. CI runs it in the documentation job.

Run from this crate or use its full script path from the repository root. Install
tools separately; the runner does not install or update them. The reviewed tool
versions are `cargo-llvm-cov 0.6.21`, `cargo-audit 0.22.2`, `cargo-deny 0.20.2`,
and `cargo-fuzz 0.13.2`. LLVM tools must match the selected Rust toolchain.
Source/MSRV audit groups require the full repository checkout: Cargo excludes
nested standalone packages from source archives, including the development-only
Rust classifier. The archive does carry the Verus harnesses and their guide,
because `tests/verus_harness.rs` reads them. After `cargo package` builds the
extracted archive, the package gate runs its default `cargo test` there (in
Cargo's normal target directory, as the verification build does), so a Rust
test that reads a file the archive omits fails the gate. The archive's build
files get names of their own there; otherwise a later `cargo test` in the
checkout would run the archive's old tests. The gate then runs the
packaged Python tests (`scripts/tests`) from the archive too, so the package
gate needs the same Python 3.11 reference environment as the source gate's
tooling tests; on a clean Python the nine reference-environment tests error.
The archive still does not run repository-only tooling (fuzzing, CI, the
coverage classifier).

crates.io accepts at most 10 MiB per compressed upload, and the recorded
evidence alone is more than 20 MiB compressed, so the published crate carries
only part of it. `Cargo.toml`'s `include` list publishes the checkpoint support
records (`acceptance/*.json`), the one summary record per measurement campaign
(`acceptance/measurements/*.json`) with that directory's README, and the
compact summaries in `acceptance/measurements/small-model-performance-20260910/`,
which the v0.1 release record names by path and SHA-256 as its timing
baseline. Every other campaign directory (raw logs, coverage exports, replay
reports, copied lockfiles, runner scripts) is repository-only, as are the
recorded outputs of the mechanistic example studies: figures, `result.json`
records, and captured `evidence/` and `results/` runs. Their programs,
protocols, fixtures, and tests are published. The tiny test models are
repository-only too, because their random weights hardly compress and took more
than 2 MiB: the GGUF files in `tests/fixtures/gguf_models/`, the weights and
reference outputs in `tests/fixtures/tiny_goldens/` (their configurations are
published), and the integration tests that load them. The unit tests of the
loaders write their own small checkpoints and run from the archive.
[`scripts/package_contents.py`](scripts/package_contents.py) defines this
split. The gate rejects a listing that contains repository-only files, and
fails when the verified `.crate` exceeds an 8 MiB budget, which leaves headroom
below the upload limit; it records the archive's size and SHA-256 in its
manifest. Python tests read repository-only files through
`scripts/tests/repository_evidence.py`: run from an extracted archive
(recognized by the `Cargo.toml.orig` that Cargo writes into every archive,
with no `.git` beside it), they skip with a message naming the omitted file;
in a Git checkout a missing file still fails, even when a stray
`Cargo.toml.orig` such as a `git mergetool` backup is present, and a published
record is never skipped. The split first reduced the archive from about
28.5 MiB and 2,060 files to 6.4 MiB and 950 files. It then grew to 8.1 MiB
and 1,190 files, over the budget; without the tiny test models it has about
6.0 MiB and 1,170 files (2026-12-25).
The MSRV gate checks `rustc --version` exactly: `--msrv-toolchain stable` is
permitted only while that local alias actually resolves to Rust **1.92.0**.
Coverage export warnings (including mismatched profile data) fail validation
even if LLVM exits zero. The manifest retains the native exit status separately
from evidence-validation failure; a partial export is never a passing gate.
Source checks use Flex, tokenizers, templates, and autodiff; accelerator compile
checks select Metal, CUDA, and ROCm separately and execute no kernels. Also run
all-feature Clippy on the equipped build host before release:

```sh
cargo clippy --manifest-path Cargo.toml --locked --all-targets --all-features -- -D warnings
```

`--all-features` includes Metal and so lints only on macOS; CI's Linux job
lints every other feature. The `cpu` feature's build runs a prebuilt LLVM that
needs glibc 2.34+ and GCC 11+ libstdc++, so on an older Linux release host
(RHEL/Alma 8) drop `cpu` from that feature list, which leaves the linted crate
code unchanged, and rely on CI's `ubuntu-latest` job for the `cpu` build; see
[SUPPORT.md](SUPPORT.md#host-requirement-of-the-cpu-feature).

The source group also runs tests embedded in examples, retains a separate
doctest pass, and executes the six download-free experiments listed in
`SOURCE_EXPERIMENTS` in the runner. Their assertions check public workflows as
well as compilation. Paper checkpoint preparation and measured reproductions
remain explicit commands in [examples/README.md](examples/README.md); the source
gate never downloads their artifacts. These additions do not refresh or waive
the historical coverage, hardware, or checkpoint qualifications above.

The [v0.2 interface validation](acceptance/measurements/v0_2-interface-validation-20260910-retry/README.md)
passes its 29 recorded local steps, including 1,368 Rust tests, 3 doctests,
371 Python tests, and ten example replays. It binds the final implementation
and protocol inputs by hash; 32 Rust ignores and 14 Python skips remain explicit.
This development record uses release builds because of the local debug-target
symlink. It does not replace the coverage, hardware, or package release gates.

The Rust 1.92 source run at `1aa5ee9` passed 827 unit tests, all ordinary
integration tests, warning-denied Clippy/docs, feature-minimal builds, and 179
Python tests. Its logs are in `target/release-gates/20260909T160336.140259Z/`.
Later changes still require replay; this source gate does not waive coverage.

The subsequent `9cd6667` source run passed 870 unit tests, ordinary integrations,
warning-denied Clippy/docs, minimal builds, and 183 Python tests at
`target/release-gates/20260909T162545.804663Z/`. All-target, all-feature Clippy
also passed on Rust 1.92 at `9f37b33`, including accelerator feature compilation.
These are intermediate source snapshots, not final release promotion.

At `c2cc2b3`, source and Rust 1.92 gates pass 884 unit tests plus ordinary
integrations, 231 Python tests, and warning-denied Clippy/docs. Cargo also verified
the clean 236-file source archive; no weights or build directories are included.
The exact local logs remain at `target/release-gates/20260910T003025.158291Z/`.
The subsequent `28cafe5` snapshot passes the expanded source/MSRV checks (including
24 standalone-classifier tests and 233 Python tests) and verifies a 237-file
runtime archive. Its logs are at `target/release-gates/20260910T004203.127243Z/`.
Cargo's actual inventory excludes the nested standalone classifier; explicit
include entries did not override that behavior and have therefore been removed.

After the initialized-parameter reload fix (`c3f7001`), source/MSRV checks passed
903 unit tests and ordinary integrations, plus 254 Python and 24 standalone
classifier tests. Warning-denied Clippy/docs and minimal builds also passed;
logs are at `target/release-gates/20260910T011423.312808Z/`. The final coverage
runner review subsequently added two stale-filename regressions. A clean
`f5482ea` [Metal replay](acceptance/measurements/small-model-parameter-reload-replay-20260910.json)
passed Qwen F16/Q4 and FLAN against the pinned local artifacts; the unsuccessful
sandbox/GPU-discovery attempt is retained separately. These functional checks
are not new performance, Q4 quality, or production-only coverage measurements.

The clean `43e1cac` snapshot passes all 17 source, exact Rust 1.92, accelerator
compile-only, and package commands at
`target/release-gates/20260910T054040.035347Z/`. Both Rust test runs pass 997 unit
tests plus ordinary integrations and doctests; the standalone classifier passes
29 tests on both toolchains. Python discovery runs 355 tests with eight native
opt-ins skipped. Metal, CUDA, and ROCm compile separately without executing
kernels. Cargo verifies the 377-file archive; its informational warning about
unset documentation/homepage/repository URLs remains. Rustup provisioned the
named `1.92.0` toolchain before these checks; Cargo dependency resolution was
offline and the dependency lockfile is unchanged. This is an intermediate
snapshot: later test edits need replay and no coverage or performance gate is
waived by successful packaging.

The custom-attention fix at `1ded688` restores padding masks in full attention
and valid-token window distances in sliding attention. Its independent review
and combined release-profile suite pass: **1,117 tests passed, 29 existing tests
ignored**, with all-target/all-feature warning-denied Clippy and formatting
checks clean. Five new custom regressions enforce finite F32 parity at absolute
`1e-4`; five additional loader tests cover accounting and override failures.
Qwen/T5 family kernels are unchanged. This is ordinary synthetic validation,
not a new real-checkpoint replay, package verification, or coverage measurement.

The [subsequent coverage refresh at `b7d2d62`](acceptance/measurements/custom-mask-coverage-20260910.json)
passes the same 1,117 Rust tests and independently reproduces the source-bound
whole-file diagnostic: **87.9303% crate-wide / 94.4818% shared/core**. The custom
mask fix adds nine mapped production lines; they remain in the denominator.
The same 78 whole test files are excluded and both targets still fail. All
368 Python tests, including all fourteen native opt-ins, also pass at this
snapshot. Tiny native coverage-separation fixtures demonstrate compiler
behavior only; production-only qualification and release promotion remain false.

At `c7d4c8d`, all 17 source, exact Rust 1.92, accelerator compile-only, and
package commands pass at `target/release-gates/20260910T062918.975092Z/`.
Both Rust suites pass 1,117 tests with 29 existing opt-in tests ignored; each
standalone-classifier suite passes 29 tests. Python discovery runs 369 tests
with fourteen native opt-ins skipped (the prior 368-test snapshot ran all of
them; the additional measurement-consistency test also passes). Cargo verifies
the 380-file, 9.3 MiB source archive, with only the existing informational warning
about unset documentation/homepage/repository URLs. This refresh does not waive
coverage or performance gates and does not execute accelerator kernels.

The [dtype-guard refresh at `41f3f73`](acceptance/measurements/t5-encoder-dtype-refresh-20260910.json)
fixes a reproduced T5 public-prefill dtype panic before cross-attention or cache
mutation. Nine Qwen/T5, six custom-state, and eight Burnpack regressions bring
the combined and coverage suites to **1,140 passed / 29 existing ignored**;
isolated all-target/all-feature warning-denied Clippy also passes. Independent
reauthentication reproduces **32,209 / 36,517 crate lines (88.2028%)** and
**15,472 / 16,364 shared lines (94.5490%)**. All 29 newly mapped runtime lines
are the T5 validation guards and remain counted. The sole additional exclusion
is the new whole custom-state test file; the policy is unchanged. Both thresholds
and production-only qualification remain open.

The same clean snapshot passes FLAN-T5-small's authenticated official-reference
replay on Flex/F32 and Metal/F32, including all seven vector comparisons with
zero `1e-4` tolerance failures, all 32 cached/teacher-forced greedy decisions,
and exact four-beam outputs. The first Flex native test passed but its macOS
timing recorder exited nonzero after a sandbox-denied `kern.clockrate` query;
that attempt is retained separately from the successful unchanged-binary host
retry. Vector hashes are recorded per execution, not claimed equal across
runs. These are functional checks, not new comparable performance or memory
measurements, and the historical Qwen timing failure is not waived.

At `69e4d87`, all 17 source, exact Rust 1.92, accelerator compile-only, and
package commands pass at `target/release-gates/20260910T070622.030574Z/`.
Both Rust suites pass 1,140 tests with 29 existing ignores. Python discovery
passes 372 tests with fourteen native opt-ins skipped; a separate native-enabled
run passes all 372 without skips. Cargo verifies the 383-file, 9.4 MiB source
archive, retaining only its existing informational missing-URL metadata warning.
Metal, CUDA, and ROCm checks compile without executing kernels. This packaging
refresh does not change the preceding coverage, parity, or performance scope.

Cargo's usual target location is retained. Check at least 20 GiB free before
building a new profile; external model artifacts are never a cleanup target.
The current host needed a [documented cache fallback](acceptance/measurements/local-build-cache-relocation-20260910.json)
after dropping below that preflight: inactive incremental data was archived,
and `target/debug/deps` now links to a content-verified cache on the model volume.
The target path remains unchanged; release and coverage artifacts stay local.
This host-local symlink requires the external drive and is never packaged.
The package gate requires clean tracked crate sources and includes verification.
An unrelated change outside this standalone crate is not permission to stage it.
Every include pattern is root-anchored: Cargo otherwise matches slash-free
patterns such as `*.md` inside the external `models` symlink. The runner validates
the actual file listing before archive creation and rejects artifact directories,
traversal, duplicates, unallowlisted roots, and every kind of file that the crate
does not need (`PACKAGED_SUFFIXES` in `scripts/check_release.py`), so weights of
any format and generated bytecode. There is no exception for weights: the tiny
test models stay in the repository.

## Coverage qualification is separate from a passing aggregate

At [`796933f`](acceptance/measurements/shared-coverage-gate-20260910.json), eight
further public-contract tests pass, bringing the suite to **1,181 passed /
30 ignored**. With unchanged denominators and exclusions, shared/core reaches
**15,560 / 16,377 (95.0113%)**, passing its line-coverage threshold. Crate-wide
coverage is **32,817 / 36,530 (89.8358%)**, still 60 covered lines short of 90%.
Independent reauthentication retains the exact authored-function ownership
interpretation and adds no exclusions. All 17 source, Rust 1.92, accelerator
compile-only and verified-package checks pass at
`target/release-gates/20260910T081227.056975Z/`: 372 Python tests run with 14 native
opt-ins skipped, the classifier passes 29 tests on each toolchain, and Cargo
verifies a 385-file archive. These do not waive the historical performance
failure or promote either checkpoint.

The latest [tokenizer/cache-contract capture at `820d460`](acceptance/measurements/tokenizer-contract-coverage-20260910.json)
passes **1,173 tests / 30 ignored**, including 24 new units since `311fe3a`
and one new opt-in FLAN tokenizer fixture. Independently reauthenticated physical
coverage is **32,687 / 36,530 (89.4799%) crate-wide** and
**15,542 / 16,377 (94.9014%) shared/core**. The same 79 whole test files are
excluded. Thirteen new authored tokenizer-validation lines remain counted;
all 159,675 retained native regions map to authored function items with zero
Burn declaration exclusions. Both numerical thresholds still fail.

The tokenizer fix rejects special-token metadata that previously bypassed the
actual vocabulary. Three regressions reproduced the failure before the fix.
Local Qwen artifact/template checks and FLAN's exact pinned token-ID/padded-mask
fixture both pass after it; these do not constitute new full-model inference or
performance runs. All-feature warning-denied Clippy and formatting pass. Later
test-only additions require a new capture before any improvement is claimed.

The [reviewed `311fe3a` capture](acceptance/measurements/boundary-contract-coverage-20260910.json)
passes **1,149 tests / 29 existing ignores**, including nine new generation,
snapshot, and projection contracts. Its unchanged 79-file test exclusion policy
measures **32,232 / 36,517 crate lines (88.2657%)** and
**15,495 / 16,364 shared lines (94.6896%)**. Twenty-three additional production
lines are covered; neither denominator changed. The release-profile host replay,
isolated all-target/all-feature warning-denied Clippy, and formatting also pass.
The initial sandbox release run failed at a local socket permission check and
is not counted as a pass. No checkpoint, performance, or package replay is implied.

A separate, independently reauthenticated manual audit now resolves ownership
for this **exact source and captured feature configuration**: all 158,491 native
regions in 89 retained files belong to authored function items (including
signatures), with no remaining mapped test body identified. Associated constants,
types, and bodyless trait signatures are not treated as function bodies. The
actual macro/attribute inventory and all 78 test-dependent external module
declarations were checked; all 48 Burn `Module` declaration spans have zero
native coverage footprint. Therefore no generated-code exclusion is added.
This establishes a bounded authored-production interpretation of these physical
counts, not branch coverage or arbitrary procedural-macro I/O attestation.
The snapshot-specific helper is not a general parser: source/configuration
changes require a new audit. Generic classifier flags remain conservative and
unchanged. **The 90%/95% numerical gates still fail; release promotion is false.**

The subsequent test-only `a9f5678` milestone adds four public DeltaNet contracts,
including an independent scalar recurrence oracle. The integrated release-profile
CPU suite passes **1,153 tests / 29 existing ignores**, with all-target/all-feature
warning-denied Clippy and formatting clean. No runtime or dependency changed.
Coverage above remains explicitly measured at `311fe3a`; no numerical improvement
is inferred for these later tests without another capture.

The runner measures all compiled `src/**/*.rs` at **90%** line coverage and
shared/core source (everything outside `src/models/`) at **95%**, with exact
integer threshold comparisons. Experimental model source is retained in the
crate denominator. Integration-test harnesses, examples, dependency source, and
external acceptance payloads are not part of those denominators.

LLVM's unfiltered summaries can also count inline unit-test bodies and generated
expansions. Those legacy aggregate numbers are **not production-only coverage**
and are not branch coverage. Do not represent the historical baseline below as
satisfying the intended reachable-branch policy; a final-candidate coverage run
and targeted uncovered-path tests remain release work. Hardware-only paths receive separate
opt-in runs, not invented coverage percentages.

The first baseline at integration commit `050f18d`, with
`std,flex,tokenizers,chat-templates,autodiff`, ran **764 passed / 3 ignored** unit
tests. LLVM reported **55,080 / 62,799 lines (87.7084%)** across the crate and
**25,640 / 28,325 (90.5207%)** in shared/core files. Both gates fail. This baseline
used `--lib`; the runner also includes ordinary integration tests. It must be
rerun on the final candidate, and baseline results must not be recycled across
source changes.

The integrated snapshot at `df3bea5` ran **814 passed / 3 ignored** unit tests
plus all ordinary integration tests. It measured **57,350 / 64,636 lines
(88.7276%)** crate-wide and **27,766 / 30,025 (92.4763%)** shared/core. Both
thresholds still fail; added tests have not changed the 90%/95% requirements.
This snapshot precedes the next checkpoint-transform test milestone and is
not a final-candidate coverage claim. Its raw report is retained locally under
`target/release-gates/20260909T155105.885161Z/`.

At `c2937b8`, the same legacy counters reached **60,313 / 67,007 (90.0100%)**
crate-wide and **30,729 / 32,396 (94.8543%)** shared/core. The combined gate still
fails. Raw evidence is in `target/release-gates/20260909T162807.171028Z/`.

The fresh `9ff597f` run passes both **legacy** thresholds: **61,177 / 67,846
(90.1704%)** crate-wide and **31,593 / 33,235 (95.0594%)** shared/core. Its
native command and warning-free validation both exited zero. Raw evidence is
retained at `target/release-gates/20260910T012431.410124Z/`; the 61,898,104-byte
export SHA-256 is `50401dea857a9e67fd89e673c58f57e0cc1a4a3b2ddf934485536df2b6f56e31`.
The before/after input records are identical, each with SHA-256
`7b4af73f3c21899ac1acfa67a36957325c9d825519b73a22b508bee8fd4d88cf`.
No exclusions were applied and production-only qualification remains false.
The separate physical-line helper reports 60,332 / 65,876 crate lines and
31,184 / 32,421 shared lines on this same export, **also including tests**;
these are supplementary diagnostics, not replacement release gates.

The same clean snapshot passes source/MSRV/package checks at
`target/release-gates/20260910T012435.106345Z/`: 903 unit tests, ordinary
integrations, 280 Python tests (two opt-in compiler tests skipped in ordinary
discovery), 24 standalone-classifier tests, and a verified 246-file source
archive. The two native parser tests separately passed all four pinned Rust
fixtures with `TFM_DEPINFO_NATIVE_TESTS=1`, and all-target/all-feature Clippy
passed on Rust 1.92 with warnings denied. The thresholds are unchanged; this
aggregate pass does not close the production-only measurement work.

A separate read-only audit of the immutable `211dc24` source/report found that
LLVM's JSON `summary.lines` aggregates function/instantiation groups; it is not
the count of unique physical source lines. Removing 79 compiler-confirmed
literal `#[cfg(test)]` item spans and six verified test-only module files gave
an **exploratory**, non-promoting result of 31,003 / 36,402 (85.1684%) crate-wide
and 14,915 / 16,287 (91.5761%) shared/core. Generated and unknown classifications
were retained. These numbers are not a fully qualified production-only gate:
the source-classification and line-count tooling still needs independent tests,
source/report identity checks, and differential validation against LLVM.
Neither this diagnostic nor a future legacy-counter pass waives that work.

The supplementary physical-line counter now matches every native LCOV line and
count in a [pinned isolated LLVM 21 fixture](scripts/tests/fixtures/coverage_lines/provenance.json):
30 mapped lines / 26 covered, versus the deliberately different function-summary
33 / 27. Compiler, profile merge, and both native exports produced no warnings.
This qualifies that fixture's counter comparison, not source exclusions or a
historical full-crate export against subsequently edited source.

The separate [Rust syntax classifier](scripts/coverage-layout/README.md) has an
independent pinned development lockfile and adversarial source fixtures. It is
repository-only tooling, never packaged with or linked into the runtime. Its
linked README is available in a checkout, not the runtime archive. Both source and MSRV groups
test it explicitly. Its JSON always sets `qualified_for_coverage_exclusions` to
false: macro-generated references and exact source/export binding remain to be
verified before any candidates can affect a release denominator.

New coverage runs retain `coverage-inputs-before.json` and
`coverage-inputs-after.json`: bounded SHA-256 inventories of source, fixtures,
embedded Python scripts, Cargo inputs and the runner itself. Declared generated
directories under `scripts/` are excluded; the external `models` symlink is
never traversed. The runner records the selected compiler/Cargo/exporter version
outputs, command, compiler-control environment, and raw export/log hashes.
Input edits, a changed tool identity, warnings, or edits during report parsing
fail validation even when the native process exits successfully. Native failures
retain terminal input snapshots when those inputs remain readable; a failed
preflight or spawn leaves a failed manifest with no fabricated process status.

These checks detect ordinary local edits, not adversarial edit-and-restore
behavior. They do not prove compiler dependency closure, authenticate preexisting
test binaries, or qualify test-only exclusions. Both qualification flags remain
false, and neither coverage threshold nor denominator policy changes here.

The independent [dep-info parser](scripts/coverage_dependencies.py) is tested
against eight tiny native compilations spanning exact Rust 1.92 and the pinned
Rust 1.94 nightly coverage compiler. Their filename/environment escaping and
rule-writing code are byte-identical; their source-input collection differs and
is documented separately. The parser preserves escaped-space
dependencies and separates environment comments while rejecting unsupported or
ambiguous native path spellings. It does not resolve paths, identify output
executables, or prove exclusions. Enable its exact-compiler differentials with
`TFM_DEPINFO_NATIVE_TESTS=1`; its two producer pins must not be silently generalized
to another toolchain. No dependency-derived exclusions are adopted yet.

The [development compiler wrapper](scripts/coverage_compiler.py) records rustc's
native JSON artifact messages, including the actual dep-info and compiled-output
paths. It forwards stderr, bounds protocol reads, hashes output bytes, retains
dep-info, and preserves native failures separately from capture errors. This
avoids guessing output identities from Rust's ambiguous Makefile target spelling.
Its tiny native tests cover direct stable/nightly rustc and an actual Cargo
workspace library/unit build. Enable them with `TFM_COMPILER_CAPTURE_NATIVE_TESTS=1`.

The runner now offers [opt-in native compiler evidence](scripts/COVERAGE_EVIDENCE.md)
with `--coverage-compiler-evidence`. This requires fresh captures for every selected
target, unchanged compiler-reported inputs, and exact identities for the production
library and test binaries consumed by LLVM. It removes upstream filename filters;
exactly one pinned cargo-llvm-cov option notice is retained, while every compiler
or LLVM warning still fails. Tiny native fixtures exercise the complete runner,
including production code under a directory named `tests`. The first
[full-crate run](acceptance/measurements/native-coverage-binding-20260910.json)
at `57d0560` now passes: 61,572 / 68,219 crate lines (90.2564%) and
31,988 / 33,608 shared/core lines (95.1797%). All 16 workspace targets have fresh
captures, and the export contains exactly their 15 test binaries. The native
82,075,701-byte export and Cargo's distinct serde rewrite agree on these counters.
Pre/post source inventories match; one exact upstream option notice is retained.
The initial sandbox attempt failed on a local Unix-socket permission check and
adopted no coverage; the unchanged host-permission replay passed 1,013 tests with
29 explicit ignores. Neither `capture_valid` nor this aggregate qualifies
production-only exclusions or arbitrary procedural-macro input closure.

The same snapshot passes all 17 source/MSRV/accelerator-compile/package commands
at `target/release-gates/20260910T025559.369412Z/`, including Rust 1.92, all-target
Clippy, documentation, and 317 Python checks (six optional native skips in
ordinary discovery; a separate native-enabled run passes all 317). Cargo verifies
the 289-file archive. Its expected missing-URL metadata warning is retained; no
repository URL is invented. These are snapshot results, not release promotion.

Shared-target worktree validation needs special care. During parallel test-only
edits, ordinary Cargo reused another worktree's test executable and omitted a new
test while reporting `Fresh`. Distinct `RUSTC_WORKSPACE_WRAPPER` paths partition
workspace artifacts while retaining dependency caches; verify the actual test
inventory and dep-info checkout identity. Do not treat a fast cache hit as proof
of the intended source. `cargo clippy` replaces that environment variable with
its own driver, so setting it alone does **not** isolate Clippy. A separate direct
`cargo check` replay uses a unique wrapper that invokes the installed Clippy driver
with its observed `CLIPPY_ARGS` warning-denial protocol. Tiny native differentials
prove both artifact separation and an intentional Clippy-lint failure; the
integrated all-target release replay passes. This protocol is pinned to the
installed Rust 1.92 tools, not a portable Cargo interface. The opt-in coverage
runner creates its own unique wrapper and rejects inherited compiler overrides.

The first restricted structural extraction (`ab47117`) moves only terminal
`cfg(test)` modules in `error.rs`, `checkpoint/dtype.rs`, and `cache/config.rs`
to explicit sibling paths. The reviewed worktree comparison preserves all
production-prefix bytes, 101 production dependencies, and 906 unit-test identities;
unit dependencies change only from 115 to 118 for the three new files. The full
release CPU suite passes 999 tests with 29 existing ignores. Exact before/after
commands and hashes remain locally in `/private/tmp/tfm-extract-comparison.json`
and `/private/tmp/tfm-extract-validation.json`. That comparison records a Cargo
cache-bookkeeping warning and is structural evidence, not a warning-free coverage
run. No inline spans or new files are excluded by the gate yet.

The third extraction (`e6460f2`) separates five more position/cache modules.
Independent worktree checks preserve all five production prefixes, all 101
production inputs, and all 914 test identities; unit inputs change only from
125 to 130. All 911 unit tests pass with three existing ignores, and isolated
all-target Clippy checks 18 fresh targets without diagnostics. The comparison
record is retained at `/private/tmp/tfm-extract3-proof.O5At5m/comparison.json`
(SHA-256 `9269c8fcebdeed7635ed5dfbfb68a752092cc6b221d6badfad97e9daf57cb37f`).
The earlier `57d0560` coverage numbers remain historical, not a measurement of
these newly arranged sources; no new exclusion is inferred from this refactor.

The following shared and Qwen/FLAN batches (`ccc04b8`, `b11795a`) separate 23
additional terminal test modules, again preserving production prefixes and all
914 test identities. Their independent worktree comparisons keep 101 production
inputs unchanged and add only the corresponding unit-test siblings. All unit
tests and isolated all-target Clippy pass in both worktrees. These structural
checks neither execute checkpoints nor reuse an old coverage export.

The [whole-test-file diagnostic](scripts/WHOLE_FILE_COVERAGE.md) now joins a fresh
classifier invocation with authenticated native compiler inputs. A whole-file
candidate can be excluded only if every parsed context is test-only, it belongs
to the unit compilation, and no production compilation reports it as an input.
The exact successful runner row, log name/hash, and strict diagnostic policy are
also required; another clean log in the directory cannot replace the real log.
Native fixtures verify macro/include/alias and conditional-path vetoes. Inline,
generated, unclassified, and ambiguous ownership remains in the denominator.
This separately scoped file policy does not qualify production-only coverage:
remaining inline tests can still inflate its physical-line diagnostic. The
90%/95% requirements are unchanged.

The first [executed v1 diagnostic at `3d5220a`](acceptance/measurements/whole-test-file-coverage-v1-20260910.json)
removed 39 whole test files and measured 90.0779% crate-wide / 95.2700% shared;
remaining inline/property tests could still inflate those values. The following
checkpoint and model extractions (`82da8cb`, `c67d9fe`) preserved 101 production
inputs and all 914 unit-test identities, adding only 34 test-only sibling files.
The narrowly reviewed macro-span policy (`41e0038`) also qualifies macros whose
complete spans inherit independently proven whole-file test ownership; it does
not classify arbitrary generated code as test-only.

The [fresh v2 execution at `c67d9fe`](acceptance/measurements/whole-test-file-coverage-v2-20260910.json)
passes 1,013 tests with 29 existing ignores. Sixteen fresh compiler captures and
15 exact LLVM objects bind 101 production / 187 unit inputs. Independent
revalidation reproduces the diagnostic exactly: 78 files excluded, **31,412 /
36,479 = 86.1098% crate-wide** and **15,324 / 16,364 = 93.6446% shared/core**.
Both intended numerical targets fail. The native test-inclusive aggregate still
passes (90.2428% / 95.1819%); it must not be substituted for this uncovered gap.
Production-only, branch-coverage and release-promotion flags remain false.
The exact native export and command log remain under
`target/release-gates/20260910T043433.769811Z/`. Later source edits need a new run.

The subsequent parsed structural audit is deliberately diagnostic: it checks
test-dependent attributes across items, associated items, expressions and
statements, including module-only production parents absent from LLVM rows.
Opaque macro-generated tests/helpers still prevent a production-only claim even
when the parsed blocker list is empty. Native counterexamples demonstrate why
normalized expanded-AST equality alone loses physical source ownership. The
integrated development checks pass all 353 Python/native tests without skips;
this does not substitute for runtime coverage.

Three new real-cache generation regressions cover early-EOS mixed batches,
inactive nonfinite logits, unchanged finished-row positions/lengths, model
failure propagation, and mid-batch callback cancellation. The CPU unit suite
passes 914 tests with three existing ignores, and isolated all-target Clippy
passes with warnings denied. No runtime inference code changed in this batch.

The following parallel, test-only batches add 24 automatic-model/loader tests,
22 Qwen/T5 cache-contract tests, and 12 artifact/packed-load integrity tests.
They cover every automatic dispatch variant, live reset/reorder/truncate parity,
foreign-cache rejection, byte-preserving failure of malformed pending writes,
encoder binding, missing index-alias storage, duplicate escaped JSON keys,
invalid manifest provenance, corrupted packed payloads, and source-close errors.
Each worktree's applicable tests and isolated warning-denied Clippy pass. Together
with the three generation regressions, this adds 61 tests without changing any
runtime inference code. The combined snapshot requires a fresh coverage run;
the previously recorded diagnostic must not be reused against these new tests.

The first combined run (`b5ca317`) failed a new sparse-MoE fixture: the initial
prompt had left unused experts lazy, and cloning their independent initializer
cells allowed later decode weights to diverge. That failed run contributes no
coverage. The test-only fix explicitly materializes every parameter before
cloning and adds a deterministic dormant-expert regression; tolerances and
runtime dispatch are unchanged. It passes 100 focused parallel replays and
eleven full worktree suites, plus warning-denied Clippy and formatting.

The subsequent [v3 native replay at `bd68375`](acceptance/measurements/whole-test-file-coverage-v3-20260910.json)
passes **1,075 tests, zero failures, 29 existing ignores**. Independent
requalification reproduces the exact diagnostic: **31,960 / 36,479 = 87.6121%**
crate-wide and **15,361 / 16,364 = 93.8707%** shared/core. These are increases of
548 and 37 covered lines with unchanged denominators and the same 78 excluded
test-only files. Both targets still fail. The parsed structural audit reports
101 inspected production files and no blockers; macro-generated ownership is
not resolved, so production-only qualification remains false. Raw evidence is
retained under `target/release-gates/20260910T051536.131067Z/`. The compact record
also identifies the rejected run and fixture-fix validation separately.

The next [checkpoint-contract replay at `09a3d49`](acceptance/measurements/checkpoint-contract-coverage-20260910.json)
adds 24 tests across five existing test-only files: eight bundle-audit checks,
three failure/retry checks, and thirteen mapping/manifest checks. It passes
**1,099 tests, zero failures, 29 existing ignores**, including 997 unit passes.
The independently reproduced whole-file diagnostic reaches **32,046 / 36,479 =
87.8478%** crate-wide and **15,447 / 16,364 = 94.3962%** shared/core: 86 additional
covered shared lines, no denominator or runtime changes. Both targets and
production-only qualification remain open. The normal Cargo target and external
cache were used; the exact capture remains at
`target/release-gates/20260910T053138.635172Z/`. The separately replayed development
suite also passes all 354 Python/native tests without skips.

The later `0602c03` boundary-contract snapshot adds two artifact JSON map-type
tests and six generation tests. Its isolated release-mode combined run passes
**1,107 tests, zero failures, 29 existing ignores** (1,005 unit passes), and
isolated all-target/all-feature Clippy passes with warnings denied on Rust 1.92.
Formatting also passes. These tests validate public error propagation, malformed
model outputs, cache-session destruction and retry, beam error ordering, and
unchanged artifacts after malformed metadata. Production sources are unchanged.
This final small batch has not been remeasured for coverage or repackaged; the
preceding source/package and coverage snapshots remain explicitly separate.

The standalone runtime lockfile is now tracked explicitly (overriding only the
crate-local parent ignore rule). Its reviewed initial SHA-256 is
`819b26befc5ff5040f5ca42b5088826652bd0e713935e56bf8ab30e0b1cc381d`.
This pins the exact tested development graph without constraining downstream
applications to this library's lockfile. The independent fuzz package also keeps
its own lockfile and [campaign evidence](fuzz/CAMPAIGNS.md).

## Dependency policy

`deny.toml` rejects unknown registries and Git sources, and checks licenses of
the resolved all-feature graph, including build and development dependencies.
The small version-specific exceptions cover unchanged `colored 3.1.1` and
`option-ext 0.2.0` under MPL-2.0 and `webpki-roots 1.0.12` under
CDLA-Permissive-2.0. These are not blanket exceptions for future packages or
versions. Downstream binary distributions must retain the applicable dependency
licenses and notices; the crate's own MIT/Apache license does not replace them.
The [cargo-deny license policy documentation](https://embarkstudios.github.io/cargo-deny/checks/licenses/cfg.html)
describes how these exact-version exceptions are applied.

The 2026-09-09 audit of the 636-entry lockfile found **zero known vulnerabilities**
using RustSec database commit `b50980aad8b8f14f77e25a97b32dd94bf008b0af`.
Two maintenance notices remain explicitly tracked:

- `RUSTSEC-2025-0141`: `bincode 2.0.1`, inherited from pinned Burn Core.
- `RUSTSEC-2024-0436`: `paste 1.0.15`, inherited from CubeCL, Flex/GEMM, and
  tokenizers. This is a build-time macro dependency.

The runner waives only these two unmaintained-package notices, not new warnings
or vulnerabilities, with one narrow exception: advisories in crates that only
Burn's optional Candle and LibTorch backends need. Those crates are in the
lockfile but never compiled (`cargo tree --all-features --target all -e all -i
<crate>@<version>` finds nothing to print for them), and they have no compatible
fixed release:

- `zip 0.6.6` and `zip 7.2.0`: `RUSTSEC-2026-0367`, `-0368`, `-0369`, `-0429`,
  `-0545`, `-0546`, and `-0547`, fixed in `zip 9.0.0`, and `-0548`, fixed in
  `zip 9.0.5`;
- `zstd-safe 5.0.2`, needed by `zip 0.6.6`: `RUSTSEC-2026-0395`, `-0397`,
  `-0399` through `-0404`, and `-0406`, fixed in `zstd-safe 7.4.0` and `8.2.0`.

The whole-lockfile `cargo audit` scan waives exactly these IDs
(`UNREACHABLE_ADVISORIES` in `scripts/check_release.py`). `deny.toml`
deliberately does not, so the built-graph check still fails if anything this
crate builds ever depends on one of those versions.

The check runs in two parts. `cargo audit` checks every lockfile entry for
vulnerabilities, including Burn's optional backends that no feature here
activates. `cargo deny check advisories` judges advisories and yanked versions
over the graph this crate actually builds with all of its own features
(`deny.toml` lists the same two notices). On 2026-10-16 the connected audit in
CI reported seven advisories in `quinn-proto 0.11.17` and `rustls 0.23.43`,
reached through `cubecl-cpu`'s LLVM bundler download (the `cpu` feature); the
lockfile moved to `quinn-proto 0.11.19` and `rustls 0.23.46`, then the newest
versions compatible with Rust 1.92. On 2026-12-21 it reported 24 more. Ten
have compatible fixes, so the lockfile now pins `serde_json 1.0.157`,
`url 2.5.9`, `rustls-webpki 0.103.17`, `webpki-roots 1.0.12`, `rustix 1.1.6`,
`tokio 1.53.3`, `quinn-udp 0.5.16`, and `zstd-sys 2.1.2`; the other 14 are in
the `zip` and `zstd-safe` list above. The registry had also yanked
`serde 1.0.229` and `pin-project-lite 0.2.17`, which cargo-deny would have
rejected had the failed audit not stopped the job first; they are now
`serde 1.0.230` and `pin-project-lite 0.2.19`. `fuzz/Cargo.lock` and
`scripts/coverage-layout/Cargo.lock` carry the same versions of these crates.

The whole-lockfile scan does not judge yanked versions, because on 2026-10-16
every `zip 0.6` and `zip 7.x` release was yanked (the two locked ones no
longer are). Those entries come only from Burn's optional Candle and LibTorch
backends (`candle-core 0.10.2`, `tch 0.22.0`), which no feature of this crate
enables, so they are never compiled; cargo-deny's built-graph check keeps
rejecting any yanked crate that is. Revisit them when upgrading Burn or tokenizers; do not fork
the inference stack merely to suppress an informational notice. A fresh
connected audit is required before release. The [2026-09-10 connected audit](acceptance/measurements/connected-dependency-audit-20260910/manifest.json)
passes with zero vulnerabilities/new warnings, completed yanked lookup, and
zero license/source errors or warnings. It binds the exact unchanged lockfile,
manifest and policy hashes and retains the two existing maintenance notices;
it is not a waiver of newly reported advisories. `--offline` explicitly skips the
registry's yanked-version lookup and uses the already-fetched advisory database;
it is useful locally but is not a substitute for that final connected audit.

## Gates that the source runner does not substitute for

- Execute bounded sanitizer fuzz campaigns for every fuzz target: configuration,
  shard indexes, sparse-dictionary files, masks/positions, cache transactions,
  generation, experiment interfaces, logits processing, chat templates, RoPE
  parameters, SafeTensors headers, FP8 matrices, GGUF headers and imports,
  attention connectivity, modular specs, decode-state files, and PEFT adapters.
  Preserve minimized bugs as ordinary regression tests; finite campaigns are not
  exhaustive proofs.
- Replay authenticated Qwen and FLAN official full-vector references on their
  declared backend/precision, 32 exact stable greedy decisions, cached versus
  uncached top-1, tokenization/templates, padding, and context boundaries.
  The [integrated Rust 1.92/release replay at `6226170`](acceptance/measurements/small-model-functional-replay-6226170-20260909.json)
  passed all four real-checkpoint test cases and both unchanged public examples
  after the parameter-storage, attention-shape, and beam-score fixes. Exact
  commands, source/executable/log hashes, and numerical results are retained;
  subsequent runtime changes still require replay.
  The [post-strict-JSON-fix replay at `27ada1d`](acceptance/measurements/small-model-post-json-validation-replay-20260910.json)
  also passes Qwen F16, its authenticated 186-matrix Q4/v2 cached/stateless smoke,
  and FLAN's seven official vectors with unchanged hashes. It does not imply
  new public-example, performance, 32K stress, or quantized-quality runs.
- Run the real Qwen quantized 32K populated-history stress test. Allocating
  32K capacity or evaluating a single token at position 32767 is insufficient.
  The [2026-09-09 Q4/v2 run](acceptance/measurements/qwen3.5-0.8b-q4-32k-stress-20260909.json)
  now passes actual 32,768-position execution, finite terminal states, overflow
  atomicity, and reset equivalence. Its separate cache-geometry envelope also
  passes. This closes the execution stress gate for this exact artifact, not
  long-context official parity, quantized corpus quality, or warm performance.
- Exercise both public small-model examples from the final candidate.
  The [2026-09-09 public-example run](acceptance/measurements/public-examples-20260909.json)
  passed unchanged FLAN/Flex and Qwen/Metal entry points on Rust 1.92; final
  candidate replay is still required after subsequent implementation changes.
- Record synchronized warmup/repeated load, prefill, and decode timings, peak
  host/device memory, cache bytes per token, and output hashes. Existing
  diagnostic timings are not standardized regression baselines.
  FLAN now has a [repeated Metal/F32 timing series](acceptance/measurements/flan-t5-small-metal-benchmark-20260909-run.json)
  with three warmups and ten samples at 32/128/512 source tokens, 128 forced
  decode steps, canonical hashes, and separate whole-process high-water
  memory. A [separate instrumented memory series](acceptance/measurements/small-model-metal-memory-20260909.json)
  now records all 93 phases for each small model, with per-phase idle baselines,
  actual sampling gaps, and distinct warmup/measured partitions; both completed
  with zero sampling errors. These are sampled OS-accounted process maxima, not
  exact unsampled peaks or separately attributable host/device allocations.
  Instrumented timings cannot be compared to the original timing baseline.
  The matching [Qwen Metal/F16 baseline](acceptance/measurements/qwen3.5-0.8b-metal-benchmark-20260909-run.json)
  now passes the same repeated protocol and records actual hybrid cache bytes.
  Its optional 2K/8K/32K prefill-only timing series has not yet run.
- Reconcile support records and documents only after all applicable gates pass.
  In particular, successful FLAN numerical parity alone does not establish
  completion of crate-wide coverage, dependency, packaging, or performance gates.

The [runtime correctness refresh at `50c80a2`](acceptance/measurements/small-model-rc-refresh-20260910.json)
closes the post-loader-change replay for both Qwen public-API tests, FLAN's seven
Flex/F32 reference vectors, the populated Q4 32K stress path, and both unchanged
examples. The earlier parameter-reload record remains the corresponding Metal
full-vector replay. The new public-coordinator hardware run validates thirteen
exact continuations but is **excluded from performance comparisons** because
the observed power state contradicted its supplied AC metadata. Repeated timing
and sampled phase-memory refreshes are now recorded separately below;
production-only coverage qualification and final packaging remain open.
The [fresh five-target ASan campaign](fuzz/evidence/refresh-80b51e8.json)
now passes all 50,000 configured inputs without sanitizer diagnostics, timeouts,
or failure artifacts, with unchanged source, seed, and lockfile hashes. It is
bounded fuzz evidence, not proof of complete coverage.

The [source-bound timing and memory refresh at `3d5220a`](acceptance/measurements/small-model-performance-20260910/manifest.json)
completed before the test-only refactors. Every run has clean before/after source
and executable identities, successful correctness checks, and host-observed AC
power at both endpoints. There was no continuous power/thermal monitoring or
exclusive desktop GPU access. Compact summaries retain all measured timing
samples; hashes distinguish them from the original local reports.

- Qwen's public `generate_causal` coordinator reproduces all 32 oracle tokens in
  each of 13 calls (three warmups, ten measured), with median **1.751402479 s**
  and p95 **1.76914625 s**. This boundary includes cache allocation/destruction,
  selection, log-probability readback and stopping. It excludes tokenization,
  request-tensor construction and reference validation; no public TTFT or
  model-only timing was measured.
- Qwen's ordinary model-loop timing and an identical-binary rerun confirm an
  approximately **25% decode-throughput regression** from the September 9
  baseline. Rebuilding the exact historical source (`1e4f836`) with the current
  40 matching backend dependency artifacts also produces about 27 tokens/s,
  rather than the historical 36. The immediate [controlled comparison](acceptance/measurements/small-model-performance-20260910/qwen-controlled-historical-comparison.json)
  places all warm median source-to-source differences within **1.247%**. Three
  p95 latency alerts exceed 5%, none exceeds 10%; with ten repetitions p95 is
  the maximum sample. **The historical failure is not waived or explained.**
  No current-source cause or decision to replace the historical gate is assumed.
  A [read-only timing attribution audit](acceptance/measurements/qwen-historical-warm-inference-audit-20260910.json)
  confirms matched native-process boundaries: warm model-only decode accounts
  for 35.709 seconds of the 53.71-second original/rebuilt wall-time difference.
  Whole-process retired instructions also increase, but cannot distinguish CPU
  submission work from GPU waiting or execution. Neither a hardware cause nor a
  software cause is established. A future CPU-stack/GPU-telemetry replay would
  be diagnostic-only; no such profiling run has been performed.
- FLAN Metal repeats the 32/128/512-source-token, 128-decode-step protocol with
  exact prediction hashes, roughly 73–75 model-only decode tokens/s, and no
  repeated metric regression over 10% versus its historical baseline. Some
  TTFT/natural-loop latency alerts exceed 5%. The first **Flex/F32 CPU baseline**
  measures 233.713 / 159.518 / 68.387 model-only tokens/s at those source lengths;
  its six-token EOS continuation takes median 0.352338 s. This is workload-specific
  evidence, not a general backend ranking or a historical CPU regression result.
- Separate Qwen/FLAN memory replays each pass 93 phases with zero sampling or
  validation errors. Observed kernel lifetime physical-footprint high-water marks
  are **2,977,486,656 / 771,181,504 bytes**. The 1 ms requested sampling interval
  achieved roughly 1.25 ms; maximum whole-window gaps were 5.40 / 1.88 ms.
  Signed above-idle phase deltas are retained. Sampled maxima are not exact
  unsampled peaks, no host/device split is measured, and instrumented timings
  cannot enter the uninstrumented performance comparison.

No expensive acceptance runs for larger families belong to this v0.1 phase.
