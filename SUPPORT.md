# Support policy

This document defines what a support claim means for the `transformers`
library, whose Cargo package is `burn-transformers`. It does not broaden the
[model status page](ARCHITECTURE_COMPATIBILITY.md) or any committed
acceptance record.

## Version compatibility

The package is named `burn-transformers` because the crates.io name
`transformers` belongs to another publisher; the library keeps the name
`transformers`, so imports do not depend on the package name. This project
has published nothing to crates.io under either name. Version 0.1.0 was a
source release of the package `transformers`; a dependency on it changes its
key when upgrading ([MIGRATION.md](MIGRATION.md#dependency)).

Version 0.1 requires Rust 1.92 or newer and pins Burn 0.21. Before 1.0, a minor
crate release may contain source-breaking API changes. Patch releases preserve
documented public APIs except where a change is necessary to correct unsound,
unsafe, or materially incorrect behavior.

Default builds enable `std` and Burn Flex. Hardware backends and optional
tokenization or template support are selected with crate features. Enabling a
backend proves that its code compiles; real-checkpoint execution is supported
only where the checkpoint's acceptance record names that backend and precision.

### Host requirement of the `cpu` feature

The `cpu` feature (Burn's CubeCL MLIR backend) has a build-host requirement
that the other features lack. Unless it is already installed, its build
scripts download a prebuilt LLVM 20 (tracel-llvm `20.1.4-7`) and run its
`llvm-config`. The bundler keeps the downloaded archive and its checksum file
in `$HOME/.cache/tracel`, a path it derives from the home directory alone, so
`XDG_CACHE_HOME` does not move it; it extracts the LLVM (about 430 MB on
macOS) into the platform's local data directory: `$XDG_DATA_HOME/tracel`, by
default `~/.local/share/tracel`, on Linux and
`~/Library/Application Support/tracel` on macOS. To keep both off a
quota-limited home directory, set `HOME` (and `XDG_DATA_HOME`, if it is set)
to other storage for the build. The bundled `llvm-config` needs glibc 2.34 or
newer and libstdc++ from GCC 11 or newer (`GLIBCXX_3.4.29`): Ubuntu 22.04 or
newer and RHEL/AlmaLinux 9 or newer qualify; RHEL/AlmaLinux 8
(glibc 2.28, GCC 8), still common on HPC clusters, does not. There the build
stops in `tracel-mlir-rs-macros` or `tracel-tblgen-rs`, before this crate
compiles, with loader errors such as `` version `GLIBC_2.34' not found `` and
`` version `GLIBCXX_3.4.29' not found ``. The bundler sets
`MLIR_SYS_200_PREFIX` and `TABLEGEN_200_PREFIX` itself before reading them,
so pointing those variables at another LLVM has no effect.

No library code depends on `cpu`; it gates tests only: the CubeCL CPU
validation below (`cpu` modules in `tests/backend_parity.rs`, the three
`tests/tiny_goldens_*.rs` suites, `tests/serving_backends.rs`, and five unit
test files of the library: `src/moe/router_tests.rs`, `src/moe/hooks_tests.rs`,
`src/delta_net_tests.rs`, `src/mamba2_tests.rs`, and
`src/cache/tensor/state_model_tests.rs`), and three test reports that record
whether it is enabled (`cfg!(feature = "cpu")` in
`tests/muse_glimmer_artifacts.rs`, `tests/qwen35_benchmarks.rs`, and
`tests/support/benchmark_identity.rs`). On such a host, omit the feature:
lint with
`--no-default-features --features std,flex,cuda,rocm,tokenizers,chat-templates,autodiff,train`,
which compiles the same crate code, or build inside a container with a newer
userland (Singularity or Apptainer with an Ubuntu 22.04 image, for example).
The `cpu` build itself is then checked only where the requirement holds, such
as CI's `ubuntu-latest` job.

### CubeCL CPU backend validation

The `cpu` feature is a test backend, not a supported inference backend: no
acceptance record names it, and no real checkpoint, reduced precision,
quantized format, or performance figure has been measured on it. It earns its
place in the test suite because it compiles the same `burn-cubecl` kernels as
Metal, CUDA, and ROCm to host code, so their layouts, reshapes, fused
attention, cache writes, and reductions can be checked without a GPU.

What was validated, on an Apple M3 Max (macOS 27, Burn 0.21.0, tracel-llvm
`20.1.4-7`, debug build), with the commands in
[RELEASE_GATES.md](RELEASE_GATES.md#checks-added-since-v01) ("CubeCL CPU parity"):

- every executable family of `tests/backend_parity.rs` except Nemotron-H and
  the two modular causal decoders matches Flex/F32 with identical weights in
  stateless, ragged left-padded, and cached prefill-plus-decode logits within
  the F32 bound `2e-5 + 2e-5 · scale` (largest deviation `6.7e-6` at logit
  scale `37.9`, largest relative `9.2e-7`), and the gated delta rule's
  kernels within `6e-8`;
- the tiny Transformers 5.2.0 goldens of the Llama family (seven cases),
  Gemma 2 and Gemma 3 text, and gpt-oss match within `1e-5 + 1e-5 ·
  magnitude` (largest deviations `2.3e-6` for logits and `5.7e-6` for hidden
  states), and every case's six greedy steps are decisive and match;
- the MoE router's top-k returns in-range, distinct expert IDs for NaN and
  `-inf` scores on this backend, which shares Metal's reduction kernels;
- decode states follow a plain model of their contents exactly through 400
  random histories of each of two kinds, made of steps, transactions, forks,
  row copies, clears, and reorders, so their writes stay inside their rows and
  never reach a fork (`src/cache/tensor/state_model_tests.rs`, F32);
- the engine of `transformers::serving` answers requests to three tiny models
  (full attention, a sliding window, a recurrent hybrid) as Flex's scores
  demand, within the F32 bound (`tests/serving_backends.rs`).

Not validated: Burn 0.21's CubeCL CPU backend copies a reshape of a transposed
or expanded view at the wrong coordinates (fixed in Burn 0.22;
[docs/upstream/15](docs/upstream/15-cubecl-cpu-reshape-copy.md)). Nemotron-H's
group-limited router, the rotary de-interleave of multi-head latent attention,
and a masked gated DeltaNet whose key heads are shared by several value heads
meet it, and those cases deviate from Flex by up to `0.58`; any other graph
that reshapes such a view can return wrong values on this backend, or die of
SIGFPE on x86-64. That includes hooks at the points of a recurrence with one
number per head and token (`decay`, `write_strength`, and `time_step`), because
the engine flattens what it shows. Backward passes meet it too: for five
tokens, the gradient with respect to the input of a tiny gated DeltaNet was off
by up to `0.70`, and that of a tiny Mamba-2 layer by up to `1.81`. The crate
does not work around it.

Sampling with top-k or top-p is wrong on this backend, because in Burn 0.21
sorting a clone of a tensor sorts the tensor there, too (fixed in Burn 0.22;
[docs/upstream/25](docs/upstream/25-cubecl-cpu-read-aliasing.md)). GPU backends
are not affected.

CI's `cpu-parity` job runs the passing cases on x86-64 `ubuntu-latest`, where
all of them pass within the same bounds except DeepSeek-V2. That case meets
the copy defect too: its result depends on a stray word of memory, and it
passes on arm64 macOS by luck. On x86-64 it died of SIGFPE until 2026-10-19.
Since 2026-10-26, when the runner image became Ubuntu 26.04, it returns wrong
logits that differ between runs, by up to `3.2e-2` from Flex
([docs/upstream/17](docs/upstream/17-cubecl-cpu-x86-sigfpe.md)). CI expects
these two failures and fails on any other; a pass only prints a notice.

### Memory of a GPU

In Burn 0.21, a buffer that does not fit in the memory of a GPU is not an
error: the backend prints a panic of its device thread, goes on, and returns
wrong numbers (fixed in Burn 0.22;
[docs/upstream/22](docs/upstream/22-cubecl-lost-allocations.md)). The engine and
the server of [SERVING.md](SERVING.md) notice this and report an error. The
checkpoint loader and the generation functions do not. Programs that use them
on a GPU can start a `transformers::serving::DeviceWatch` first and call its
`finish` before they trust a result.

## Checkpoint support

A model-family implementation is not by itself a checkpoint support claim. A
checkpoint is supported only when its exact repository revision has a committed
record under `acceptance/` with `advertised_supported` set to `true`. That record
is authoritative for the validated dtype, backend, tokenizer, context length,
generation behavior, and any documented limitations.

Revisions, repacks, quantization formats, and third-party conversions not named
by such a record are experimental even when their tensor names happen to load.
Quantized support is tracked independently from full-precision support. The
same holds for families whose real-checkpoint parity has been measured but not
recorded as accepted, such as the Llama, Gemma, and gpt-oss checkpoints listed
on the [model status page](ARCHITECTURE_COMPATIBILITY.md#real-checkpoint-evidence):
they are experimentally validated, not supported. That includes the
half-precision runs of the Llama-family and Gemma gates, and every run on an
NVIDIA GPU (CUDA campaigns of [December 24](RELEASE_GATES.md#cuda-campaign-december-24)
and [January 2](RELEASE_GATES.md#cuda-campaign-january-2)). In the second one, two gates
fail on an L40S: SmolLM-135M in F16, and gemma-3-4b-it in BF16. No checkpoint is supported
on CUDA.

With Burn 0.21, a model in BF16 needs a CUDA GPU of compute capability 8.0 or
newer. On older ones (Volta and Turing) every BF16 matrix product fails to
compile, and the first one stops the program with an error about
`__nv_bfloat16`
([docs/upstream/18](docs/upstream/18-cubecl-bf16-tensor-cores-before-ampere.md)).
F32 and F16 models run there: on a Tesla V100 (7.0), SmolLM-135M and Qwen3.5-0.8B
pass their F16 gates.

Running a model on CUDA needs the headers of a CUDA toolkit, not only the
driver, because CubeCL compiles its kernels at run time against
`$CUDA_PATH/include` (default `/usr/local/cuda`). The crate builds without them.
NVIDIA's runtime packages for Python do not suffice: with those of CUDA 12.1 on
an RTX 3090, the first matrix product that used tensor cores stopped with
`cannot open source file "crt/mma.h"`.

[GGUF files](EXPERIMENTS.md#load-a-gguf-file) are third-party conversions in this
sense. The import recovers the tensors of the original checkpoint and the
settings that the file holds, and is tested with files that llama.cpp's own
converter wrote. That makes no file a supported checkpoint. What a block type
lost stays lost, and what the converter dropped has to be assumed: the load
report lists every such setting with its value (`GgufRecord::assumed`), for
example that no sliding window limits the attention. An architecture, a block
type, a splitting rule, or a stated setting without import rules is an error,
never an approximation.

[FP8 checkpoints](README.md#fp8-checkpoints) such as DeepSeek-V3's are decoded
with the arithmetic of DeepSeek's converter to BF16, which gives the same
weights. Tiny models and the headers of published files are tested. No published
FP8 weights have been run, so none of these checkpoints is supported. Logits are
those of the BF16 weights; the official kernels round activations to eight bits
as well, and give others.

Gemma 3 is not supported in F16, and the crate says so instead of returning
NaN. The measured Gemma 3 checkpoints (gemma-3-4b-it, 12b-it, and 27b-it)
overflow F16 in Transformers as well: in gemma-3-4b-it the residual addition
after block 5's MLP reaches `73,509.6`, beyond F16's `65,504`, and the logits
are non-finite. Gemma 3 therefore declares F16 a numeric-range hazard, and
loading a `gemma3` or `gemma3_text` checkpoint whose parameters (and so
activations) would be F16, cast or stored, fails before any weight is read
with `CheckpointError::RangeHazard` (through `AutoCausalLm::load_local`,
`Error::CheckpointPlan`). The refusal is family-wide: it also covers the
unmeasured sizes (such as 1B and 270M) and fine-tunes. Load these checkpoints
in F32, or in BF16 on a backend that can store it (Burn 0.21's Metal backend
cannot). Packed Q4/Q8 weights with F32 activations would keep the residual
stream in F32 as well (llama.cpp reportedly does so for 4-bit GGUF files, which
has not been measured here), but this crate's automatic packed path is not
certified for Gemma: the refusal says so instead of offering it, and
`AutoCausalLm::load_local` rejects a quantized Burnpack sidecar for Gemma with
`Error::BackendCapability`. Setting
`LoadOptions::range_hazards` to `RangeHazardPolicy::Accept` is the explicit
opt-in for experiments that need the faithful F16 graph (studying the
overflow, truncated stacks, interventions); its logits are expected to be
non-finite, and generation from them has no defined result. Gemma 2 declares
no hazard: no Gemma 2 checkpoint has been checked for overflow in F16. The one
recorded F16 run, of gemma-2-2b-it, compares a GGUF file with the original on 12
tokens.

Version 0.1 promotes exactly three profiles on the validated Apple M3 Max host:

- Qwen3.5-0.8B, revision `2fc06364715b967f1860aea9cf38778875588b17`,
  Metal/F16 parameters with FP32 recurrent state, base text graph only.
- FLAN-T5-small, revision `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`,
  Flex/F32 and Metal/F32, including cached greedy and beam generation.

The [release record](acceptance/measurements/v0_1-release-20260910.json) and
each checkpoint's `supported_profiles` describe the tested boundaries and
known limits. Hardware, dtype, quantization, MTP or long-context quality claims
must not be inferred from a family-wide implementation. Qwen's historical
approximately 25% throughput slowdown is accepted as an unresolved limitation;
the user approved the controlled September 10 baseline for future comparisons,
not a claim that the historical regression was explained or repaired.

### Adapters

LoRA folders in the format of PEFT 0.18.1 load for every family whose
checkpoints load. Ranks, scales, patterns, and target rules follow PEFT, and
every option that gives the file another meaning is refused by name. Adapters
are experimental: on CPUs (Flex), thirteen tiny models and one real checkpoint
(SmolLM-135M in F32, BF16, and F16) agree with PEFT. On an RTX 3090 every
compared greedy token of that checkpoint agreed, but its logits exceeded their
limits ([gates](RELEASE_GATES.md)). That was on December 25, 2026, before F16 and BF16
attention moved to F32, and it has not been repeated on CUDA. An adapter does not
extend a checkpoint's support.

### Performance gate of the Qwen3.5-0.8B profile

On October 18 the maintainer re-baselined the Qwen3.5-0.8B benchmarks on the
validated host as it is now (Mac15,11, macOS 27.0.1 build 26A434) and made
cold first token a diagnostic rather than a pass/fail gate. The profile's
performance reference is the `reference` block (label `head`) of the
[re-baseline record](acceptance/measurements/qwen3.5-0.8b-metal-rebaseline-20261018.json),
measured at `fa8426e` with rustc 1.92.0 and the profile's features under the
[campaign protocol](BENCHMARKS.md#qwen35-08b-benchmark-campaign-protocol).
A later source is judged by a campaign of that protocol:

- gated, at the existing thresholds: the warm prefill, first-token, model-only
  decode, and readback-inclusive decode medians at 32, 128, and 512 source
  tokens; the 32-token natural model-API and public-coordinator loops; and
  strict load. A median that changes by more than 5% alerts; one more than 10%
  slower fails only when a controlled rerun, alternating the candidate with
  the reference binary, confirms it against both the recorded value and the
  reference binary's own median. The reference binary is the executable the
  reference block identifies by its SHA-256, or a build of `fa8426e` from a
  clean tree with the same rustc, rustup toolchain, features, and profile,
  and it must reproduce the reference's tokens; the protocol refuses any
  other binary in that role;
- reported, never gated: cold first token, as a median and range. It is one
  observation per process and includes lazy kernel and Metal pipeline
  compilation, whose cost also depends on the operating system's shader
  cache;
- not comparable: a run on another host model or OS build, built with another
  compiler (rustc or rustup toolchain), with other features, or with other
  tokens. When the reference binary is itself more
  than 10% slower than its recorded value, the series has changed, and a new
  reference is again a maintainer decision.

The re-baseline changes no support claim. It supersedes the September 10
baseline for future comparisons only; the release record, the September
summaries, and the historical slowdown stay as recorded.

## Artifact and provenance boundary

The runtime reads local files only. It does not download models, resolve moving
Hub branches, or authenticate a caller-supplied repository and revision label.
Applications must pin and verify artifacts before calling `load_local`; source
metadata attached through `AutoLoadOptions` is a caller assertion. The strict
loader then validates containment, headers, tensor accounting, mappings,
dtypes, shapes, and the finalized load report for those local files.

Model weights, generated quantized sidecars, and tokenizer artifacts are not
distributed with this crate.

## Problem reports

A useful report includes:

- crate, Rust, Burn, operating-system, and backend versions;
- the exact model repository and immutable revision;
- enabled Cargo features and execution dtype;
- the complete error chain and relevant `LoadReport` categories;
- a minimal prompt or synthetic configuration that reproduces the problem;
- whether cached and stateless execution differ.

Do not attach model weights, access tokens, private prompts, or other secrets.
Large acceptance failures should include hashes and compact output diagnostics
instead of the artifacts themselves.
