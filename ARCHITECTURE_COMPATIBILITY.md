# Model status and compatibility

This page records, for every model family, what is implemented, what has been
validated against a reference implementation, and what is advertised as
supported. These are different claims and are kept apart on purpose:

| Claim | What it means | Recorded in |
| --- | --- | --- |
| Configuration compatible | The crate deserializes the official text topology, including wrapper and legacy aliases, and rejects contradictory tensor shapes before allocating a model. | [Configuration compatibility](#configuration-compatibility) |
| Implemented | Stateless and cached inference run and pass synthetic tests, and a strict loader owns an explicit tensor contract that rejects unexplained keys. | Family module documentation and tests |
| Experimentally validated | A pinned checkpoint, or a tiny checkpoint generated with the reference library, matched the reference implementation within a stated tolerance on a named backend and dtype. | [Real-checkpoint evidence](#real-checkpoint-evidence), [tiny goldens](#tiny-reference-goldens) |
| Advertised supported | A committed `acceptance/` record sets `advertised_supported: true` for an exact revision, backend, and dtype. | [SUPPORT.md](SUPPORT.md) |

Loading a checkpoint successfully establishes neither of the last two claims.
Version 0.1 advertises only the bounded Qwen3.5-0.8B Metal/F16 base-text and
FLAN-T5-small Flex/F32 / Metal/F32 profiles named in
[the release record](acceptance/measurements/v0_1-release-20260910.json).
Everything else on this page is experimental.

## Status at a glance

| Family | `model_type` | Implemented | Experimentally validated | Advertised supported |
| --- | --- | --- | --- | --- |
| Qwen3.5 / Qwen3.8 hybrid | `qwen3_5_text` | Gated DeltaNet and gated full attention, partial MRoPE, external recurrent/KV caches, batched cached decoding, batch-one MTP speculation, hooks, staged execution | Qwen3.8-27B official full-vocabulary logits and 32 greedy tokens on Metal/F16; Q8 and Q4 execution smokes | Qwen3.5-0.8B, Metal/F16, base text (v0.1.0 record; passed again at `f4c56c4`, [replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)) |
| Qwen3-MoE | `qwen3_moe` | GQA with Q/K norm, sparse top-k experts, sliding windows, batched cached decoding, router and expert hooks | Qwen3-30B-A3B strict load and Metal smokes (internal consistency only); Q8/Q4 conversions byte-identical and packed smokes and audits repeated at `c2936fe` ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)) | — |
| DeepSeek-V2, DeepSeek-V3, Moonlight | `deepseek_v2`, `deepseek_v3` | MLA with absorbed latent decoding, YaRN, softmax or sigmoid (`noaux_tc`) routing, group-limited selection, shared experts; draft layers are skipped | DeepSeek-V2-Lite strict load and internal Metal smoke (reproduced at `f4c56c4`); tiny Transformers goldens for V2's routing, DeepSeek-V3 (also in its published FP8 form), and Moonlight | — |
| Muse Glimmer | `muse_glimmer_text` | Sliding/full hybrid, RoPE/NoPE schedule, sandwich norms, output gates, final soft cap, score-bounded attention | Muse-Glimmer-30B official prompt, cached, and hidden-trace references on Metal/F16 (minimum cosine `0.999943377`, 32/32 greedy); Q8/Q4 conversions byte-identical and packed Metal smokes at `c2936fe` ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)) | — |
| Nemotron-H | `nemotron_h` | Interleaved Mamba-2, GQA, dense and MoE blocks, one-stage MTP speculation | Nemotron 3.5 Lightning strict load and internal Metal smoke | — |
| T5 / FLAN / UL2 | `t5` (`AutoSeq2SeqLm`) | Encoder–decoder, relative-position bias, cross-attention cache, batched decoding, cache-aware beam search | FLAN-T5-XXL official references on Metal/F32 | FLAN-T5-small, Flex/F32 and Metal/F32 (v0.1.0 record; both passed again at `f4c56c4`, [replay record](acceptance/measurements/real-checkpoint-replay-20261016.json), and at `c2936fe`, [Mac validation record](acceptance/measurements/mac-validation-20261017.json)) |
| Llama family | `llama`, `mistral`, `qwen2`, `qwen3`, `smollm3`, `olmo2` | Dense GQA decoder with every Hugging Face RoPE rule, QKV bias, per-head or full-width Q/K norm, post-sublayer norm, NoPE layers, sliding windows | Tiny goldens for all six types; Flex and Metal F32 logits and 32/32 greedy parity for SmolLM-135M, Qwen3-4B, SmolLM3-3B, Llama-3.1-8B, and Qwen2-7B (against an F64 reference; on Metal under the documented `2.5e-3` tolerance), repeated at `53f167b` and `f9f78b5`; half precision under the official-graph envelope at `f9f78b5`: all 15 Flex/BF16 and 12 Metal/F16 gates pass, and Qwen2-7B's three Metal/F16 gates fail as uncalibrated because Transformers' own eager F16 graphs are non-finite ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)); every F32 and half-precision gate reproduced its output exactly at the integrated head `8181605`, where Metal BF16 fails at load on Burn 0.21 ([half-precision follow-ups record](acceptance/measurements/half-precision-followups-20261017.json); at `53f167b`, under the earlier rule, Flex/BF16 passed 10 of 15, [Mac validation record](acceptance/measurements/mac-validation-20261017.json)) | — |
| Gemma 2 / Gemma 3 text | `gemma2`, `gemma3_text`, and the text tower of `gemma3` | Sandwich `(1 + w)` RMSNorm, `sqrt(d)` embedding scale, soft caps, local/global schedules with ring caches, per-layer-type RoPE | Tiny goldens for both; gemma-3-4b-it on Flex and Metal F32, including 1,237-token prompts across the 1,024-token window (repeated at `c2936fe`); Flex/BF16 passes 4 of 5 gates there ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)) and all 5 under the official-graph envelope at `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)), with output reproduced exactly at the integrated head `8181605` ([half-precision follow-ups record](acceptance/measurements/half-precision-followups-20261017.json)); F16 is unsupported, measured: all four official F16 graphs are non-finite, the first value beyond 65,504 being block 5's post-MLP residual at BOS (73,509.6), so no F16 envelope exists (the five Metal gates were refused at `8181605` by a gate-level refusal that anticipated the maintainer's unconfirmed decision (d) and was withdrawn); by the maintainer's decision (d) the crate now refuses F16 loads of `gemma3` and `gemma3_text` checkpoints (a declared range hazard, `CheckpointError::RangeHazard`, family-wide, so unmeasured sizes too) unless `LoadOptions::range_hazards` is `RangeHazardPolicy::Accept`; an `f16` gate run checks that refusal, and with `TRANSFORMERS_GEMMA_RANGE_HAZARDS=accept` it fails on the faithful graph's non-finite logits (the refusal is [recorded on an L40S](RELEASE_GATES.md#cuda-campaign-december-24); no acceptance record covers the opt-in path yet). Gemma 2 declares no hazard (not checked for overflow in F16). Metal cannot store BF16 on Burn 0.21 (the load fails at the first parameter, measured at `8181605`), so Metal's Gemma qualification is F32 | — |
| gpt-oss | `gpt_oss` | Attention sinks, alternating sliding/full attention, YaRN, biased top-k-then-softmax router, clamped SwiGLU experts, exact MXFP4 decoding | Tiny golden; gpt-oss-20b truncated to one and four blocks on Flex and Metal F32 (within `1.3e-4`; repeated at `c2936fe`, [Mac validation record](acceptance/measurements/mac-validation-20261017.json)) | — |
| GPT-2, GPT-NeoX / Pythia | not registered | Stateless forward, hooks, staged execution, strict local import | Published-weight interpretability studies ([Greater-Than](examples/mechanistic/greater_than/README.md), [Tuned Lens](examples/mechanistic/tuned_lens/README.md)) | — |
| Custom modular models | serializable specs | Every shared mechanism above, composed from `DecoderSpec` or `Seq2SeqSpec` | Synthetic parity against several family graphs | — (experiments, not checkpoints) |

`AutoCausalLm` dispatches every causal `model_type` in the table and implements
the `HookedModel` and `StagedModel` experiment traits for all of them;
`AutoSeq2SeqLm` dispatches `t5` and implements `HookedModel`.

## v0.1 release qualification

The recorded [v0.1 source-gate and public-example replay](acceptance/measurements/v0_1-source-gates-20260910.json)
passes both line-coverage thresholds at that snapshot: 90.005% crate-wide and
95.011% shared/core. This excludes 79 verified test-only files and was measured
at `b4d6410` with 1,184 passing tests. Manual review binds every retained native
region to authored production function items for that exact
source/configuration; it adds no generated-code exclusions. This is not a
general macro-closure or branch-coverage proof. All 17 source/MSRV/backend/
package checks and both unchanged public examples also pass at that snapshot.
The [refreshed timing and sampled-memory records](acceptance/measurements/small-model-performance-20260910/manifest.json)
are available, including FLAN's first Flex CPU baseline. The
[release decision](acceptance/measurements/v0_1-release-20260910.json) records
the user's explicit approval of the controlled Qwen baseline. Its historical
slowdown from roughly 36 to 27 tokens/s remains unexplained and documented;
it has not been fixed or erased. Future comparisons retain the 5% alert and
confirmed 10% failure thresholds. See [the release gates](RELEASE_GATES.md).

Both public small-model examples, `flan_t5_small` and `qwen35_chat`, passed
their unchanged entry points on Rust 1.92 with local checkpoints, including a
[final post-tokenizer-fix replay](acceptance/measurements/v0_1-source-gates-20260910.json)
with exact previous outputs and before/after source, checkpoint, and binary
hashes. The [earlier execution record](acceptance/measurements/public-examples-20260909.json)
is retained separately. These are functional runs, not throughput
measurements.

These records describe the source snapshots they name. Later work (see
[CHANGELOG.md](CHANGELOG.md)) changed the execution paths of all three supported
profiles: batched cached decoding, grouped-query attention on native KV heads,
DeltaNet chunked prefill, and T5's single block graph. FLAN-T5-small's Flex/F32 official-reference
gate was re-run during that work with byte-identical vector digests. At source
`f4c56c4` the gates of all three passed again, as recorded in the
[real-checkpoint replay](acceptance/measurements/real-checkpoint-replay-20261016.json): FLAN-T5-small on Flex/F32 and
Metal/F32 with zero `1e-4` tolerance failures, and Qwen3.5-0.8B on Metal/F16
with prompt cosine `0.999998523`, cached decisions at least `0.999997671`, and
teacher-forced rows at least `0.999997517`. The Qwen3.5-0.8B public example,
replayed at `8a4404a`, printed the same 32-token text as its September record
([large-checkpoint replay](acceptance/measurements/large-checkpoint-replay-20261016.json)). These replays are evidence, not a new support declaration;
[the release gates](RELEASE_GATES.md#replays-required-after-the-polish-cycle)
list what each record needs and the replays still outstanding.

## Real-checkpoint evidence

The status below is evidence-based and intentionally narrower than the
[configuration matrix](#configuration-compatibility). “Strict loader
implemented” means that the production local loader, family tensor mapping,
and synthetic failure tests exist. “Real weights applied” means the named
pinned artifact was actually streamed into a model and executed. Rows for the
Llama, Gemma, and gpt-oss families cite their ignored test gates rather than
an `acceptance/` record: those runs compare against references generated
locally by [`scripts/generate_causal_lm_reference.py`](scripts/generate_causal_lm_reference.py)
(Transformers 5.2.0, PyTorch 2.10.0, CPU, eager attention). Their Flex and
Metal F32 runs at source `f4c56c4` are recorded in the
[real-checkpoint replay](acceptance/measurements/real-checkpoint-replay-20261016.json) as experimental validation; none
promotes a checkpoint to advertised support.

| Target | Executable transformer/runtime surface | Checkpoint evidence | Current acceptance state |
|---|---|---|---|
| `Qwen/Qwen3.5-0.8B` at `2fc06364715b967f1860aea9cf38778875588b17` | Qwen3.5/Qwen3.8 hybrid graph with DeltaNet and full-attention layers, recurrent/KV decode state, gated GQA, partial MRoPE, SwiGLU, and optional batch-one, one-layer MTP speculation | Strict local multimodal mapping and real weight application passed. The checked artifact has 488 physical tensors; the base graph consumes 320 tensors, produces one tied alias, and explicitly reports 153 visual plus 15 omitted MTP tensors. | [Real-weight record](acceptance/qwen3.5-0.8b-2fc06364715b967f1860aea9cf38778875588b17.json): Metal F16 logit/reference and 32-token greedy parity, cached/stateless parity, and a Q4 packed smoke run passed. The parity gate passed again at `f4c56c4` (prompt cosine `0.999998523`; [replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)) and, after the once-rounded SiLU change, at `f9f78b5` (prompt `0.999998486`, minimum cached `0.999995622`, minimum teacher-forced `0.999997690`), where its baseline and public benchmarks keep their tokens and every warm median ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)); their single-sample cold first token breaches the approved September 10 baseline in the pre-change binary as well, so it is not attributable to this branch ([review record](acceptance/measurements/half-precision-review-20261018.json)). On October 18 the maintainer re-baselined the benchmarks on the current host, with cold first token as an ungated diagnostic; the [re-baseline record](acceptance/measurements/qwen3.5-0.8b-metal-rebaseline-20261018.json) at `fa8426e` is the timing reference. The bounded Metal/F16 base-text profile is supported for v0.1 with the documented historical timing limitation. Populated Q4 32K execution stress also passes, but Q4/Q8 quality, real-weight MTP and long-context numerical quality remain experimental. |
| `Qwen/Qwen3.8-27B` at `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | Same executable hybrid and MTP runtime as the bring-up model, with its exact 64-layer schedule | The pinned 18-shard artifact's exact configuration and all 1,199 physical headers match the committed inventory. Strict loading applied all 866 text-plus-MTP tensors and allowlisted exactly 333 visual tensors; the tokenizer and no-thinking chat template also passed. | [Real-weight record](acceptance/qwen3.8-27b-1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0.json): Metal F16 matched the official full-vocabulary prompt logits at `0.999999881` cosine, the exact top-1, all 32 cached greedy tokens, and stateless top-1 at every generated prefix. MTP and recurrent decode smokes plus strict mixed Q8/F16 and Q4/F16 smokes also passed. At `8a4404a` ([large-checkpoint replay](acceptance/measurements/large-checkpoint-replay-20261016.json)) the official gate passed again (prompt cosine `0.999999873`, exact top-1, 32/32 greedy tokens), as did the text-plus-MTP smoke and fresh create-only Q8 and Q4 conversions that installed exactly and ran on Metal. That smoke's higher peak footprint (68.2 GB against 66.5 GB for the base source in alternating rounds) was bisected to source-ordered installation of the vocabulary matrices; with outsized tensors installed first at `c15f24e` it peaks at 60.6 GB with bitwise-identical logits, and the official gate passes again ([reference-precision follow-ups](acceptance/measurements/reference-precision-followups-20261016.json)). At `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)), with once-rounded SiLU, the official gate (prompt cosine `0.999999873`, exact top-1, 32/32 greedy tokens) and the text-plus-MTP smoke pass again, and fresh create-only Q8 and Q4 conversions under the new install order reproduce the `8a4404a` Burnpacks byte for byte and pass their packed Metal smokes. Quantized reference/quality, standardized throughput and output hashing, and 32K stress remain open; not advertised. |
| `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | Executable GQA decoder with Q/K normalization, top-8 routing, sparse selected-expert execution, and cached decode | The pinned 16-shard artifact's exact configuration and all 18,867 BF16 tensor headers match the committed inventory. Strict source-ordered loading applied every tensor as F16 with 18,480 explicit renames, opened each shard exactly once, and retained the tokenizer. Provenance-bound Q8 and Q4 conversion packed 18,625 matrices and retained 242 tensors as F16. | [Real-weight record](acceptance/qwen3-30b-a3b-ad44e777bcd18fa416d9da3bd8f70d33ebb85d39.json): six-token F16, mixed Q8/F16, and mixed Q4/F16 Metal stateless, cached-prefill, 50-hidden-trace, and recurrent-decode smokes passed. Both packed decode audits launched all 1,345 expected matmuls without whole-weight dequantization. The F16, Q8 and Q4 smokes and both audits passed again at `8a4404a` from the existing v2 sidecars ([large-checkpoint replay](acceptance/measurements/large-checkpoint-replay-20261016.json); top-1 `1096`, cached and stateless bitwise equal). At `c2936fe` ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)) fresh Q8 and Q4 conversions reproduced both authenticated Burnpacks byte for byte, and the Q8 and Q4 smokes and audits passed again with logit, trace, and decode digests identical to `8a4404a`. At `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)), whose once-rounded SiLU changes the expert activations and so every digest, the F16, Q8, and Q4 smokes and both audits pass again (top-1 `1096`, decoded `374` in the packed smokes, cached and stateless logits bitwise equal, 1,345 packed matmuls and no whole-weight dequantization in each audit). Official reference logits, 32-token generation, quantized quality, standardized performance, and 32K stress remain open; not advertised. |
| `deepseek-ai/DeepSeek-V2-Lite` at `604d5664dddd88a0433dbae533b7fe9472482de0` | Executable YaRN/MLA decoder with reference unabsorbed prefill, compressed latent-cache absorbed decode, routed top-k experts, and shared experts | The pinned four-shard artifact's exact configuration and all 5,291 BF16 tensor headers match the committed inventory. Strict source-ordered loading applied every tensor as F16 with 5,099 explicit renames, opened each shard exactly once, and retained the tokenizer. | [Real-weight record](acceptance/deepseek-v2-lite-604d5664dddd88a0433dbae533b7fe9472482de0.json): a six-token Metal F16 stateless, reference-unabsorbed cached-prefill, 29-hidden-trace, compressed-cache, and absorbed-decode smoke passed. Cached/stateless cosine was `1.0`; absorbed decode matched the internal stateless path at `0.999998964`; the metadata gate and this smoke passed again at `f4c56c4` with the same cosines ([replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)) and at `f9f78b5` with once-rounded SiLU (absorbed decode `0.999999047`; [half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)). No official-reference numerical comparison has run. Reference logits, 32-token generation, quantization, and 32K stress remain open; not advertised. |
| `moonshotai/Moonlight-16B-A3B` at `476b36a473d4467f94469414bef6cee75c9c8172` | The same decoder with DeepSeek-V3's routing (`deepseek_v3`), direct queries, and plain RoPE | The published configuration, and the names and shapes of all 5,344 tensors, match the contract; it skips the 27 stored tensors of rotary frequencies. No weights have been read. | Tiny reference goldens only; not advertised. The repository has no `tokenizer.json`, so it takes token IDs. |
| `deepseek-ai/DeepSeek-V3` at `e815299b0bcbac849fa540c768ef21845365c9eb` | The same decoder with latent queries, YaRN, and eight groups of experts | The published configuration, and the names and shapes of all tensors, match the contract. Its 45,808 FP8 matrices and their scales are paired and decoded while loading; the 788 weights of the draft layer are skipped. No weights have been read. | The headers of all 163 files are planned completely ([FP8 checkpoints](#fp8-checkpoints)). Tiny reference goldens only, one of them in FP8; not advertised. |
| `meta-models/Muse-Glimmer-30B` at `a4e59da52a7bc87ae7251dd5545c0dd437c44b68` | Executable text decoder with sliding/full attention, RoPE/NoPE scheduling, sandwich norms, attention output gates, final-logit softcap, and score-bounded query chunking for exact eager-F16 inference | The exact two-shard artifact's control files, payload hashes, 1,436 BF16 headers, 627-tensor text mapping, 809-key visual allowlist, F16 load plan, and tokenizer round trip passed. Strict Metal loading applied all 627 language tensors as F16, including 626 explicit renames and BF16-to-F16 conversions, with zero missing, unexpected, mismatched, or error diagnostics. Provenance-bound Q8/G64 and Q4/G64 conversions each packed 417 matrices, retained 210 tensors as F16, and fully reopened their exact v2 sidecars. | [Real-weight record](acceptance/muse-glimmer-30b-a4e59da52a7bc87ae7251dd5545c0dd437c44b68.json): the authenticated seven-file schema-3 oracle covers full-vocabulary prompt logits, every cached and teacher-forced decision row, and stateless, cached-prefill, and first recurrent-decode hidden traces. Burn's minimum official-reference cosine was `0.999943377`, and all 32 official greedy tokens matched. Both real sidecars passed stateless, cached-prefill, and recurrent Metal execution; each trace observed all 417 packed decode matmuls and no whole-weight dequantization. At `4f9502a` ([large-checkpoint replay](acceptance/measurements/large-checkpoint-replay-20261016.json)) the official gate reproduced every recorded cosine (minimum `0.999943377`, 32/32 greedy tokens), and the streaming audit and both packed smokes and audits passed again. At `c15f24e`, which installs its two vocabulary matrices first (the streaming audit's peak falls from 68.9 to 66.2 GB in alternating rounds), the official gate reproduced every recorded cosine again and the streaming audit passed ([reference-precision follow-ups](acceptance/measurements/reference-precision-followups-20261016.json)). At `c2936fe` ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)) fresh Q8 and Q4 conversions reproduced both authenticated Burnpacks byte for byte under the conversion test's new three-open shard order, and both packed Metal smokes passed (top-1 `85068` and `90`, cached cosine `1.0`); in the two rounds alternated with `c15f24e`'s parent, the Q8 smoke's peak footprint was 1.60 GB higher in one and 12.2 GB lower in the other, and its earlier non-alternated gate run peaked at 45.68 GB, an unexplained variance that the record does not attribute to `c15f24e`. At `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)), with once-rounded SiLU and the unrounded eager score scale (Muse's F16/BF16 default is the eager graph, with 128-wide heads), the official gate passes (minimum hidden cosine `0.999931849`, against `0.999943377` at `c15f24e`, 32/32 greedy tokens; no control separates the two changes' contributions), as do the streaming audit (peak 60.75 GB) and both packed smokes (the Q8 smoke peaking at 31.89 GB). A synthetic Metal gate exercised the 32K attention/cache/position envelope with official head counts but reduced head width and no dense blocks; full-model 32K acceptance remains open. Quantized reference/quality, real-checkpoint padded/context-boundary coverage, and standardized performance also remain open; not advertised. |
| `google/flan-t5-small` at `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab` | Executable T5 encoder-decoder with bidirectional encoding, causal decoding, cross-attention caches, relative-position bias, shared encoder/decoder embeddings, an independent LM head, and cached beam search | The official one-file SafeTensors artifact was content-authenticated, strictly loaded, and all 190 F32 tensors were applied through the public automatic loader on Flex and Metal. | [Real-weight record](acceptance/flan-t5-small-0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab.json): complete encoder, decoder-hidden, first-logit, cached-32, teacher-32, padded-batch, and 512-token boundary vectors match an authenticated Transformers 5.2 CPU/F32 oracle on both accepted backends at minimum cosine `0.999999999999`, with zero `1e-4` tolerance failures. All 32 greedy decisions and exact four-beam translation tokens match. Both gates passed again at `f4c56c4` ([replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)) and at `c2936fe` with all seven output digests unchanged ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)). The bounded Flex/F32 and Metal/F32 profiles are supported for v0.1; other revisions, dtypes and quantized quality remain experimental. |
| `google/flan-t5-xxl` at `ae7c9136adc7555eeccc78cdd960dfd60fb346ce` | Executable 24-layer encoder/24-layer decoder T5 graph with gated GELU, relative-position bias, cross-attention caches, greedy decode, and beam search | All five official F32 SafeTensors shards were content-verified. Strict loading applied all 558 runtime parameters, verified the physical embedding equivalence, performed 433 checkpoint-layout transposes, and retained the tokenizer. | [Real-weight record](acceptance/flan-t5-xxl-ae7c9136adc7555eeccc78cdd960dfd60fb346ce.json): Metal matched five official Transformers/MPS F32 tensor fixtures at minimum cosine `0.999999999998`, all 32 cached greedy tokens, all teacher-forced top-1 rows, and the exact four-beam continuation. At `8a4404a` the gate passed again with all seven output digests bitwise identical ([large-checkpoint replay](acceptance/measurements/large-checkpoint-replay-20261016.json)). Padded/context-boundary, quantized quality/32K, and standardized performance gates remain open; not advertised. |
| `google/flan-ul2` at `452d74ce28ac4a7f211d6ba3ef0717027f7a8074` | The executable T5 runtime represents UL2's gated-SiLU topology | Strict T5-family mapping exists. The pinned target still requires the planned verified offline PyTorch-to-SafeTensors conversion at this revision. | No real-weight acceptance record; not advertised. |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` | Executable heterogeneous Mamba2/GQA/dense-MLP/MoE graph with ReLU-squared experts, shared expert, recurrent/KV state, and a one-stage next-token head with transactional batch-one speculation | The exact fourteen-shard artifact was authenticated and all 6,513 tensors were strictly streamed into Metal F16, including 270 MTP tensors. The exact MTP body, independent KV bank, partial target/MTP commits, rollback, greedy verification, and lossless stochastic rejection pass tiny Flex tests. The Nano revision `bf77c3174f68ad409e1c2aa60daeb46e32d1c606` is configuration-compatible only. | [Real-weight record](acceptance/nemotron-3.5-lightning-30b-a3b-a9904d24bcc1d289a1950fa9d2b978c47cf903b9.json): stateless, cached-prefill, and recurrent base-model smokes passed; recurrent versus teacher-forced logits had cosine `0.999376514` and identical top-1; the smoke passed again at `4f9502a` (`0.999370862`). The official corresponding-path gate first failed two teacher-forced rows against a `0.999` floor on the F16 oracle, which the oracle itself misses by the same amount (its teacher row 18 is `0.994466` from the official F32 rows). Judged against the official class's F32 rows, with each path's floor set by the official F16 evaluations' own distance from F32, it passes at `9a9c730` ([reference-precision follow-ups](acceptance/measurements/reference-precision-followups-20261016.json)): prompt `0.999224`, teacher rows at least `0.997612`, cached rows at least `0.998777`, 32/32 top-1 on both paths ([analysis](NEMOTRON_H_ACCEPTANCE.md#first-official-comparison)). At `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)) the smoke passes (recurrent versus teacher-forced `0.999362664`), but the official-precision gate fails: once-rounded SiLU in the Mamba-2 convolution lowers the cached row at decision 22 from `0.998777` to `0.998558`, below its `0.998635` floor (a control with only that site reverted, and one at the base, pass with the `9a9c730` values). An envelope of four official F16 graphs (CPU and MPS, eager and SDPA) with leave-one-out slacks of `1.1` from those graphs alone, under which the gate passed at `2cf83d7` with cached decision 22 at `1.023` of the envelope ([Nemotron-H envelope record](acceptance/measurements/nemotron-h-envelope-20261018.json)), was not adopted, since its slacks are only the rounding of ratios of at most `1.0046`: the gate keeps the two-graph floors and fails at cached decision 22 (`0.998558` against `0.998635`; measured at `f9f78b5`, and at the current source inferred from the rows measured at `2cf83d7`, not rerun), an open finding, and the four-graph data is a printed diagnostic ([envelope decision record](acceptance/measurements/nemotron-h-envelope-decision-20261018.json)). Real-weight MTP parity, 32-token generation, quantization, and 32K remain open; not advertised. |
| `HuggingFaceTB/SmolLM-135M` at `1d461723eec654e65efdc40cf49301c89c0c92f4` (`llama`) | Llama-family dense decoder: GQA, RoPE, SwiGLU, tied head, batched cached decoding | Strict automatic loading; BF16 weights cast exactly to F32 while streaming. | [Flex/F32 gate](tests/llama_family_artifacts.rs) against an F32 reference: every prompt position's full-vocabulary logits within `9.1e-5`, a left-padded batched prefill within `3.3e-5`, all 32 cached greedy tokens identical (source `65645e0`). At `f4c56c4` ([replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)) the gate passed on Flex and Metal F32 within `1.34e-4` at every prompt position, with 32/32 greedy tokens, and again with identical lines at `53f167b`. Half precision at `53f167b` ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)): Metal/F16 passes all three gates; Flex/BF16 passes batched prefill but fails prompt logits and cached greedy (prompt 1, position 0: `1.436` against the official-calibrated `1.322`), which the record traces to the twice-rounded half-precision SiLU and the bound rule's width. At `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)), with once-rounded SiLU and the official-graph envelope, the F32 gates pass again and all six half-precision gates pass: Flex/BF16 prompt maxima `1.368`, `1.174`, `2.031` against `2.196`, `1.652`, `2.577`, and Metal/F16's prompt-0 mean, `0.0359` against `0.0385`, is the closest of any Llama-family statistic to its bound (93%). Not advertised. |
| `Qwen/Qwen3-4B` at `531c80e289d6cff3a7cd8c0db8110231d23a6f7a` (`qwen3`) | Llama-family graph with per-head Q/K RMSNorm and explicit `head_dim` | Strict automatic loading; BF16 cast to F32. | [Flex/F32 gate](tests/llama_family_artifacts.rs): prompt logits within `1.41e-4`, batched prefill within `1.35e-4`, 32/32 greedy tokens (source `65645e0`). At `f4c56c4` ([replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)) the gate passed on Flex and Metal F32 within `1.41e-4`, with 32/32 greedy tokens. At `53f167b` the F32 gates passed again with identical lines; Metal/F16 passes all three half-precision gates, and Flex/BF16 passes prompt logits and batched prefill but its cached decode step 1 deviates `0.5625` from the stateless pass against the `0.5` tolerance ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)). At `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)) the F32 gates pass again and all six half-precision gates pass under the official-graph envelope; Flex/BF16's cached decode rows deviate from the F32 decode truth by at most `0.699` (bound `1.054`; mean `0.0734` against `0.1005`). Not advertised. |
| `HuggingFaceTB/SmolLM3-3B` at `1fa6fa281b5c635c89171a2b53769609cc1199c6` (`smollm3`) | Llama-family graph with periodic NoPE layers | Strict automatic loading; BF16 cast to F32. | [Flex/F32 gate](tests/llama_family_artifacts.rs): prompt logits within `2.2e-4`, `1.5e-4`, and `3.8e-4`, batched prefill within `1.3e-4`, 32/32 greedy tokens (source `dd92f3b`). At `f4c56c4` ([replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)) the gate passed on Flex and Metal F32 within `3.83e-4`, with 32/32 greedy tokens. At `53f167b` the F32 gates passed again with identical lines; Metal/F16 passes all three half-precision gates, and Flex/BF16 passes batched prefill but fails prompt logits (prompt 1 mean `0.0971` against `0.0947`) and cached greedy (decode step 13, `0.516` against the `0.5` tolerance) ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)). At `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)) the F32 gates pass again and all six half-precision gates pass under the official-graph envelope (Flex/BF16 prompt 1 mean `0.0987` against `0.1262`). Not advertised. |
| `Qwen/Qwen2-7B` at `453ed1575b739b5b03ce3758b23befdb0967f40e` (`qwen2`) | Llama-family graph with bias on the Q/K/V projections only | Strict automatic loading; BF16 cast to F32. | [Flex/F32 gate](tests/llama_family_artifacts.rs) against an F32 reference: batched prefill within `7.9e-5` and 32/32 greedy tokens, but one 8-token prompt deviated by `1.80e-3`, above the `1e-3` default (`8720be1`, `dd92f3b`). That deviation is mostly the reference's own rounding: the first position's hidden states reach magnitudes near 7,000, where one F32 unit in the last place is about `5e-4`, and against an F64 bundle (itself checked against an independent layer-streamed F64 forward within `2.1e-5`) F32 Transformers deviates by `1.6e-3` there. At `f4c56c4` ([replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)), against that F64 bundle, Flex stays within `2.9e-4` (`1.8e-4` at that position) and Metal reaches `1.9e-3` at one first-position logit, comparable to (slightly above) F32 Transformers' own `1.6e-3` there, so the Metal run uses `TRANSFORMERS_LLAMA_FAMILY_TOLERANCE=2.5e-3`. Every other position stays below `3e-4`, and both backends reproduce all 32 greedy tokens. At `53f167b` the F32 gates passed again with identical lines and about 2 GB lower peaks, and all six half-precision gates pass; Metal/F16's prompt-1 mean sits at 96% of its bound, and Transformers' own F16 evaluation of this checkpoint is non-finite ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)). At `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)) the F32 gates and all three Flex/BF16 gates pass under the official-graph envelope, and the three Metal/F16 gates fail as uncalibrated before loading: Transformers' own CPU-eager and MPS-eager F16 graphs are non-finite on every prompt, so F16 has no envelope for this checkpoint (uncalibrated, not supported). The cause is block 27's eager `q k^T`, which reaches `155,078` before scaling and overflows F16; Burn's Metal/F16 logits stay finite because its eager graph treats the fully overflowed score rows as excluded, and its default graph matches the eager graph's statistics there. Not advertised. |
| `meta-llama/Llama-3.1-8B` at `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` (`llama`) | Llama-family graph with Llama 3 RoPE scaling (factor 8, frequency factors 1 and 4, original context 8,192) | Strict automatic loading; BF16 cast to F32. | [Flex and Metal F32 gate](tests/llama_family_artifacts.rs) against an F32 reference at `f4c56c4` ([replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)): every prompt position within `7.6e-5`, 32/32 greedy tokens. This is the only real-checkpoint run of Llama 3 RoPE scaling. At `53f167b` the F32 gates passed again with identical lines and about 2 GB lower peaks, and all six half-precision gates pass, Flex/BF16 matching all 27 decisive greedy steps ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)). At `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)) the F32 gates pass again and all six half-precision gates pass under the official-graph envelope; Flex/BF16's cached decode rows stay within `0.202` of the F32 decode truth (bound `0.347`), and 21 of 32 greedy steps are decisive under the wider envelope tolerance. Not advertised. |
| `google/gemma-3-4b-it` at `093f9f388b31de276ce2de164bdc2081324b9767` (`gemma3` text tower) | Gemma 3 text decoder: sandwich `(1 + w)` RMSNorm, `sqrt(d)` embedding scale, 5:1 local/global attention with a 1,024-token window and ring caches, per-layer-type RoPE | Strict automatic loading of the language model; exactly the 439 vision-tower tensors are reported as intentionally ignored. | [Flex/F32 gate](tests/gemma_artifacts.rs) against `Gemma3ForConditionalGeneration` on text inputs: short-prompt logits within `7.2e-5`, `1.3e-4`, and `1.6e-4`, batched prefill within `1.1e-4`, 32/32 greedy tokens. One 1,237-token prompt crossing the window, compared at positions 0 to 3 and from 1,016 on: within `5.5e-4` before and `1.2e-3` at or beyond the window (tolerance `5e-3`; Transformers' own eager and SDPA graphs differ by `3.2e-3` there), disabling the window moves logits by up to 36, and a cached run whose 29 sliding layers wrap their rings stays within `1.5e-4` with 8/8 greedy tokens (source `c5fd877`; gate code identical at `dd92f3b`). At `f4c56c4` ([replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)) the gate passed on Flex and Metal F32, including the 1,237-token prompts (largest deviation beyond the window `1.18e-3`, 8/8 long greedy tokens), and again with identical lines at `53f167b` and `c2936fe`. Half precision ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)): at `c2936fe`, which evaluates half-precision tanh GELU in F32, Flex/BF16 passes prompt logits (`0.346`, `0.514`, `0.582` against `0.460`, `0.711`, `0.897`), batched prefill, and both long-context gates, and fails cached greedy (decode step 10, `0.75` against the `0.5` tolerance); Metal/F16 fails every gate on non-finite logits because the model overflows F16, as Transformers' own F16 evaluation does. At `f9f78b5` ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)) the F32 gates pass again and all five Flex/BF16 gates pass under the official-graph envelope, the closest margin being cached decode step 13 (`2.153` against `2.279`, 94.5% of the bound); F16 is uncalibrated, measured: every official F16 graph overflows, so a `TRANSFORMERS_GEMMA_DTYPE=f16` run fails as uncalibrated before loading. The crate now refuses F16 loads of this checkpoint by default (a declared range hazard, `CheckpointError::RangeHazard`, unless `LoadOptions::range_hazards` is `RangeHazardPolicy::Accept`), and a `TRANSFORMERS_GEMMA_DTYPE=f16` run now checks that refusal ([recorded on an L40S](RELEASE_GATES.md#cuda-campaign-december-24)); no acceptance record covers the `TRANSFORMERS_GEMMA_RANGE_HAZARDS=accept` opt-in runs yet. Longer contexts are not gated; not advertised. |
| `google/gemma-3-270m` at `9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1` (`gemma3_text`) | The text-only Gemma 3 graph with 18 layers, a 512-token window, and one key/value head | Strict automatic loading, with no vision tensors; BF16 cast to F32. Its tokenizer declares one special token, `<image_soft_token>`, whose ID is one past the last embedding row; the loaded tokenizer refuses text that contains it. | [Flex and Metal F32 gates](tests/gemma_artifacts.rs) at source `92648f3b` (December 24, 2026): all five pass on both backends. Short-prompt logits stay within `7.5e-5`, batched prefill within `7.5e-5`, cached decode within `4.5e-5`, with 32/32 greedy tokens. One 1,237-token prompt crossing the window, compared at positions 0 to 3 and from 504 on: within `5.3e-5` before and `4.4e-3` at or beyond the window (tolerance `5e-3`). The second gap is mostly the reference's own rounding: Transformers' eager F32 graph is up to `2.9e-3` from its own F64 graph there, and Flex stays within `1.5e-3` of the F64 graph. A separate comparison of all 512 positions before the window stays within `9.2e-4` on Flex and `7.1e-4` on Metal. Disabling the window moves logits by up to 34; a cached run whose 15 sliding layers wrap their rings stays within `1.2e-4`, with 8/8 greedy tokens. No acceptance record; half precision was not run; not advertised. |
| `openai/gpt-oss-20b` at `6cee5e81ee83917806bbde320786a8fb61efebee` (`gpt_oss`) | gpt-oss sparse decoder: learned sinks, alternating 128-token sliding and full attention, YaRN, biased top-k-then-softmax router, clamped SwiGLU experts | MXFP4 expert tensors are decoded at load, bit for bit equal to Transformers' `convert_moe_packed_tensors` on the checkpoint's own experts; the gate loads truncated stacks strictly, allowlisting the unread blocks. | [Flex/F32 gate](tests/gpt_oss_artifacts.rs) against truncated F32 references: one block within `7.6e-5` (mean `3.4e-6`); four blocks within `1.3e-4` (mean below `5e-6`), a 183-token prompt decoded token by token through a wrapping 128-slot ring within `7.6e-5`, and 32/32 greedy tokens (source `743a578`). Half-precision runs deviate from the F32 reference by 1.4 to 1.9 logits at some position, as Transformers' own BF16 run does (`1.73`). At `f4c56c4` ([replay record](acceptance/measurements/real-checkpoint-replay-20261016.json)) the one- and four-block F32 gates passed on Flex and Metal (within `1.3e-4`, 32/32 greedy tokens, batched and long cached decoding). They passed again at `c2936fe` with every line identical and peak footprints about 2.0 GB lower on Flex and 4.9 GB (one block) or 8.8 GB (four blocks) lower on Metal ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)). At `8a4404a` ([large-checkpoint replay](acceptance/measurements/large-checkpoint-replay-20261016.json)) a full 24-block BF16 reference was generated: Flex/BF16 passes every gate (within `1.62`, mean at most `0.064`), and Metal/F16's `2.66` at one prompt measured that BF16 bundle's own rounding: against a full 24-block F32 reference generated block by block from BF16 ([reference-precision follow-ups](acceptance/measurements/reference-precision-followups-20261016.json)), Metal/F16 stays within `1.15` (mean at most `0.025`) and Flex/BF16 within `2.19` (mean at most `0.112`), while Transformers' own BF16 run is `2.665` away (mean at most `0.108`, recorded from the two bundles). All six gates pass under a half-precision maximum of `2.7`, that official deviation rounded up, and the earlier mean bound of `0.15`. Metal/F16 against the BF16 bundle (`2.66`) compares two half-precision roundings and is recorded as informational, not as a gate pass. Not advertised. |

### Tiny reference goldens

Each family added since v0.1 also has committed tiny random-weight checkpoints
under `tests/fixtures/tiny_goldens/`, generated with Transformers 5.2.0 and
PyTorch 2.10.0 by [`scripts/generate_tiny_goldens.py`](scripts/generate_tiny_goldens.py).
They check full-vocabulary logits at every valid position of an unpadded and a
left-padded row, every hidden state, stateless-versus-cached agreement with
ragged rows, and greedy continuations at an F32 tolerance of `1e-5`:

| Test | Cases | Largest observed logit gap |
| --- | --- | --- |
| [`tiny_goldens_llama`](tests/tiny_goldens_llama.rs) | `llama3`, `llama-bias-tied`, `qwen2`, `qwen3`, `mistral-sliding`, `smollm3`, `olmo2` | `7.2e-7` |
| [`tiny_goldens_gemma`](tests/tiny_goldens_gemma.rs) | `gemma2` (soft caps, alternating windows), `gemma3-text` (Q/K norm, per-type RoPE), plus a saturated attention soft cap | `1.5e-6` |
| [`tiny_goldens_gpt_oss`](tests/tiny_goldens_gpt_oss.rs) | `gpt-oss` (sinks, sliding/full, YaRN, router, clamped SwiGLU), plus the load-balancing loss | about `1e-6` |
| [`tiny_goldens_deepseek`](tests/tiny_goldens_deepseek.rs) | `deepseek-v2`, `deepseek-v3` (latent queries, YaRN, groups of experts), `deepseek-v3-dense` (no experts, YaRN with an empty correction range), `deepseek-v3-narrow-ramp` (YaRN of Kimi K2), `deepseek-v3-pruned` (biased attention, mostly negative scores of experts), `moonlight` (direct queries, one group) | `9.3e-7` |
| [`deepseek_activations`](tests/deepseek_activations.rs) | `deepseek-v2`, `deepseek-v3`, `moonlight`: every activation in seven cached calls, two of them with edits of every kind, and the last two after a truncation and a new order of the rows; the first five calls also as one complete pass | `1.1e-6` (activations and logits) |
| [`expert_activations`](tests/expert_activations.rs) | Tiny Qwen3-MoE and gpt-oss models with weights from a formula: every activation of a padded batch in four cached passes and in one complete pass, without an edit and with one at each kind of point | `1.6e-7` of the sum of an activation's absolute values |
| [`tiny_goldens_fp8`](tests/tiny_goldens_fp8.rs) | `deepseek-v3-fp8`, `qwen3-fp8`, `qwen3-moe-fp8`: matrices in FP8, with references for the decoded weights in F32, rounded to BF16, and rounded to F16, and for those of `qwen3-moe-fp8` packed to Q8 and to Q4 | `9.8e-7` |

`deepseek-v3-pruned` is not compared with the released Transformers. Version
5.2.0 gives the experts of pruned groups the score zero, DeepSeek's own code
minus infinity. The generator replaces this constant and records it in the
golden.

Shared components carry their own reference goldens in their unit tests: the
router against Transformers' Mixtral, Qwen3-MoE, DeepSeek-V2/V3, and gpt-oss
routing; every RoPE scaling rule against `modeling_rope_utils.py`; learned
sinks against gpt-oss eager attention; and differential attention against
DiffLlama. These establish mechanism parity, not checkpoint support.

## Quantized checkpoints

Native Q8/Q4 Burnpack sidecars and automatic packed loading are described in
the [README](README.md#quantization). Automatic packed loading of
`qwen3_5_text`, `qwen3_moe`, and `muse_glimmer_text` installs every packed
projection exactly: as packed QFloat on Metal and CUDA, and as the exact
dequantized F32 values on Burn Flex 0.21, whose quantized transpose would
re-block them. Their real-checkpoint evidence:

- Qwen3.5-0.8B Q4 has passed a finite full-model Metal smoke test and exact
  cached/stateless consistency, but its first token differs from F16 and the
  quality corpus has not passed. Its
  [populated Q4 32K stress](acceptance/measurements/qwen3.5-0.8b-q4-32k-stress-20260909.json)
  passes finite-state, overflow-atomicity, and reset checks; this is execution
  evidence, not long-context quality.
- Qwen3.8-27B Q8 and Q4 have each passed strict streaming conversion and a
  clean single-backend Metal smoke: 497 matrices were packed in groups of 64,
  369 tensors remained outside each sidecar and loaded as F16, and both mixed
  graphs exercised stateless, cached, MTP, and recurrent paths. Quantized
  reference/longer-generation parity, the quality corpus, standardized
  throughput and output hashing, and 32K stress remain open.
- Qwen3-30B-A3B Q8 and Q4 have passed provenance-bound streaming conversion and
  mixed F16/packed Metal stateless, cached-prefill, and recurrent decode
  smokes. Each sidecar contains 18,625 packed matrices; 242 embeddings, norms,
  and routers remain F16, and runtime MoE dispatch evaluates only selected
  experts. The Q4 and Q8 decode audits each observed all 1,345 expected packed
  matmuls and no whole-weight dequantization. Official-reference and 32-token
  generation parity, quantized quality, standardized performance, and 32K
  stress remain open.
- Muse-Glimmer's exact 627-tensor F16 load plan classifies 417 matrices for
  Burnpack (all five attention projections, all three SwiGLU projections in
  each of 52 layers, and the independent LM head) and retains the embedding
  plus 209 normalization vectors. Every eligible input width aligns to G64. A
  nonzero two-layer fixture has passed Q8 and Q4 streaming conversion,
  automatic mixed loading, stateless/prefill/recurrent parity, complete dtype
  accounting, and a negative gate proving row-unaligned artifacts remain
  reference-only. The real Q8/G64 conversion revalidated all 417 payloads and
  published a `28,165,645,337`-byte v2 artifact with SHA-256
  `91cfd35bfe0a389cbc2eed2189c4e33312bdce1a0ff50d8452acf06d00f0e8eb`; the
  strict conversion/provenance gate took `1,570.845 s`. A separate traced
  Metal gate reauthenticated that sidecar and its source provenance, then ran
  stateless, cached-prefill, and recurrent decode with cached/stateless cosine
  `1.0`, launching all 417 packed Q8 matmuls with no whole-weight
  dequantization. The real Q4/G64 conversion published and fully reopened its
  `14,911,372,485`-byte v2 artifact with SHA-256
  `05b69f67799b4dc0228b4298e39d466d753fcc5d6484f61c8920c551017daed3`; its
  traced Metal gate likewise ran all 417 packed Q4 matmuls without
  whole-weight dequantization and reported cached/stateless cosine `1.0`.
  Quantized official-reference and quality evaluation plus full-model 32K
  execution remain pending.
- gpt-oss MXFP4 experts are decoded exactly to the load dtype; there is no
  packed MXFP4 execution and no memory saving yet.

Neither Q8 nor Q4 is advertised for production inference.

### FP8 checkpoints

A matrix in `F8_E4M3` with one scale for each block is decoded while it is
read, so a family receives it as if the checkpoint stored it in BF16. The
loader pairs it with its scales, `<matrix>_scale_inv` or `<stem>.scale`, also
across files. It takes the block size from
`quantization_config.weight_block_size` of `config.json` or of the language
model's settings in it (`text_config`). No family's mapping has a rule for the
format, and a test loads every registered family from FP8 matrices.

The decoded values are those of the BF16 copy that DeepSeek's converter
[`fp8_cast_bf16.py`](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/inference/fp8_cast_bf16.py)
writes, bit for bit: every product is rounded once to F32, and that value once
to BF16. So are the logits. The official kernels round the activations to eight
bits, too, and give other logits.

These comparisons have run:

- all 256 codes and their products with scales, against PyTorch 2.10.0;
- the arithmetic of DeepSeek's converter, in the assembly to which Triton 3.1.0
  compiles its kernel for NVIDIA GPUs of compute capability 8.9 and 9.0: an exact
  conversion of the codes, one F32 product, and one conversion to BF16, the last
  two rounded to nearest even. The converter itself has not been run. Triton does
  not compile it for the RTX 3090 (8.6) that was at hand;
- three tiny models in FP8, against Transformers 5.2.0 on the decoded weights,
  in F32, rounded to BF16, and rounded to F16; one of them also packed to Q8 and
  to Q4 ([tiny goldens](#tiny-reference-goldens));
- the same models on Metal (Apple M3 Max) in F32 and F16, and on CUDA (NVIDIA RTX
  3090 and L40S) in F32, F16, and BF16, and on a Tesla V100 in F32 and F16: against
  Transformers, and bit for bit against the parameters that the CPU gets;
- the bytes of Q8 and Q4 sidecars packed from an FP8 checkpoint, against those
  packed from its BF16 copy;
- the load plans of 16 published checkpoints, made from their configurations,
  indexes, and SafeTensors headers. A plan covers every name, shape, and dtype,
  every grid of scales, and the total size.

**No published FP8 weights have been read or run.** The planned checkpoints all
have blocks of 128 by 128:

| Checkpoint | Revision | FP8 matrices | Scales | Other weights |
| --- | --- | ---: | --- | --- |
| `deepseek-ai/DeepSeek-V3` | `e815299b0bcb` | 45,808 | F32 | BF16, correction biases F32 |
| `deepseek-ai/DeepSeek-R1` | `56d4cbbb4d29` | 45,808 | F32 | BF16, correction biases F32 |
| `deepseek-ai/DeepSeek-V3.1` | `c0781d039fb7` | 45,808 | F32 | BF16, correction biases F32 |
| `deepseek-ai/DeepSeek-V3.1-Terminus` | `19510d6dc61f` | 45,808 | F32 | BF16, norms and correction biases F32 |
| `Qwen/Qwen3-0.6B-FP8` | `e5be08033360` | 196 | BF16 | BF16 |
| `Qwen/Qwen3-1.7B-FP8` | `1641e6c1b620` | 196 | BF16 | BF16 |
| `Qwen/Qwen3-4B-FP8` | `96b30dc13593` | 252 | BF16 | BF16 |
| `Qwen/Qwen3-8B-FP8` | `220b46e3b218` | 252 | BF16 | BF16 |
| `Qwen/Qwen3-14B-FP8` | `9a283b4a5efb` | 280 | BF16 | BF16 |
| `Qwen/Qwen3-32B-FP8` | `aa55da1ecc13` | 448 | BF16 | BF16 |
| `Qwen/Qwen3-30B-A3B-FP8` | `d206ba732169` | 18,624 | F32 | F32 |
| `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` | `5a5a776300a4` | 18,624 | BF16 | BF16 |
| `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8` | `dcaee4d4dfc5` | 18,624 | BF16 | BF16 |
| `Qwen/Qwen3-235B-A22B-FP8` | `39eb2b067ea6` | 36,472 | F32 | F32 |
| `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8` | `e156cb4efae4` | 36,472 | BF16 | BF16 |
| `Qwen/Qwen3.5-27B-FP8` | `97f5941bf617` | 407 | BF16 | BF16, `A_log` and norms of the DeltaNets F32 |

Of the 45,808 matrices of a DeepSeek model, 776 belong to the draft layer, which
is skipped, and so are seven matrices of the MTP head of Qwen3.5-27B. Some of
these files need more than decoding:

- The index of DeepSeek-V3, R1, V3.1, and V3.1-Terminus declares two bytes for
  every element instead of the stored bytes. That is accepted for a checkpoint
  with FP8 matrices.
- The indexes of Qwen3-4B, 8B, 14B, and 32B declare a wrong total. Exactly these
  four files are accepted, by their SHA-256.
- Qwen3-0.6B, 1.7B, and 4B have tied embeddings and store the output matrix
  nevertheless. The loader compares the two byte for byte and refuses the
  checkpoint if they differ. Whether they are equal in the published files is not
  known.
- The two editions with F32 weights beside the matrices become BF16 as a whole
  under `DTypePolicy::Auto`, because F32 activations cannot be multiplied by BF16
  matrices.

Not read are `compressed-tensors` files such as GLM-4.5-Air-FP8, codes in
`F8_E5M2`, and DeepSeek-V4's 4-bit matrices. Kimi K2 and MiniMax-M2 use
the format, but the crate does not implement these models.

## Configuration compatibility

A checked configuration means the crate can deserialize the official text
topology (including wrapper and legacy aliases) and reject contradictory
tensor shapes before model allocation. It does not prove that a checkpoint
loads or computes the right logits.

| Family | Reference checkpoint/config | Serialized identity | Wrapper and aliases | Topology represented and validated |
|---|---|---|---|---|
| Qwen3.5 / Qwen3.8 dense hybrid | [Qwen3.8-27B `config.json`](https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json), [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/blob/feea018b31f89dc0950e61da42577a7a4ab09169/config.json) | Inner text config remains `qwen3_5_text` for Qwen3.8 | Direct or nested `text_config`; `rope_scaling` alias; `Qwen38TextConfig` Rust alias | Explicit or interval-derived GDN versus full-attention schedule, gated-Q projection, GQA, linear head/state widths, convolution, multimodal RoPE sectioning, and MTP depth/embedding policy |
| Qwen3 MoE | [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) | `qwen3_moe` | Direct or any supported text wrapper; `num_local_experts` and `rope_scaling` aliases | GQA/head dimensions, dense-versus-MoE cadence, dense overrides, expert width/count/top-k, router normalization, RoPE, and optional sliding window |
| DeepSeek-V2 / V2-Lite | [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/604d5664dddd88a0433dbae533b7fe9472482de0/config.json) | `deepseek_v2` | Direct or `text_config`, `language_config`, or `llm_config`; old/new RoPE key aliases; nullable Q LoRA rank and routing groups | MLA Q/K content and rotary widths, independent V width, Q/KV latent ranks, dense prefix and MoE cadence, grouped top-k capacity, shared/routed experts, and YaRN constraints |
| DeepSeek-V3 / Moonlight | [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json), [Moonlight-16B-A3B](https://huggingface.co/moonshotai/Moonlight-16B-A3B/blob/476b36a473d4467f94469414bef6cee75c9c8172/config.json) | `deepseek_v3` | As above, with DeepSeek-V3's values for absent keys; also the names `num_local_experts` of Transformers 5.2.0 and `num_mtp_layers` of its main branch (`f49b28ca`) | As above; also the settings that [the two reference codes read alike](#deepseek-v3-settings-that-are-refused) |
| Muse Glimmer text decoder | [Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/a4e59da52a7bc87ae7251dd5545c0dd437c44b68/config.json), [Transformers attention reference](https://github.com/huggingface/transformers/blob/cfa309cfa34b5497a32fd50af49aa97aac94c054/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py) | Inner `muse_glimmer_text` | Nested `text_config` or direct text config; `hidden_act` and `rope_scaling` aliases; top-level or nested `rope_theta` | GQA, explicit or backward-derived sliding/full schedule, per-layer RoPE/NoPE, sliding window, QK scaling, FP32 softmax for half inputs, post norms, and final-logit scaling/softcap |
| T5 / T5 v1.1 / FLAN-T5 | [FLAN-T5-XL](https://huggingface.co/google/flan-t5-xl/blob/8772db7a7a11f7b08e6be7d7088f7a7fd4813bc5/config.json), [pinned upstream T5 schema](https://github.com/huggingface/transformers/blob/cfa309cfa34b5497a32fd50af49aa97aac94c054/src/transformers/models/t5/configuration_t5.py) | `t5` | Canonical names plus `hidden_size`, `head_dim`, `intermediate_size`, and standard head/depth aliases | Independent residual and attention-inner widths, asymmetric encoder/decoder depth, relative-position buckets/range, dense versus gated FFN layout, output-scaling flag, and decoder start/token IDs |
| UL2 | [Google UL2](https://huggingface.co/google/ul2/blob/71c34c5c6e3e54c5bf2cee360c3edfaa42acc1b3/config.json) | `t5` | `Ul2Config` Rust alias; accepts historic derived `dense_act_fn` and `is_gated_act` | T5 encoder-decoder topology plus gated-SiLU FFN consistency |
| Nemotron-H / Nemotron Nano | [Nemotron 3.5 Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/blob/a9904d24bcc1d289a1950fa9d2b978c47cf903b9/config.json), [Nemotron 3 Nano](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/bf77c3174f68ad409e1c2aa60daeb46e32d1c606/config.json) | `nemotron_h` | Compact `hybrid_override_pattern` or modern `layers_block_type`/`layer_types`; historic `mamba_*` aliases; `attention_head_dim`; bare legacy `Infinity` and Transformers 5's `{"__float__": "Infinity"}`; `sliding_window` accepted and ignored, as in the pinned `cfa309` graph (experiments opt into a window with `NemotronHConfig::attention_window`) | Exact heterogeneous Mamba/attention/MLP/MoE sequence, NoPE attention with GQA, Mamba state/head/group/convolution/time-step topology, expert routing, redundant norm consistency, and optional MTP block sequence |
| Llama family | [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M/blob/1d461723eec654e65efdc40cf49301c89c0c92f4/config.json), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/531c80e289d6cff3a7cd8c0db8110231d23a6f7a/config.json), [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/1fa6fa281b5c635c89171a2b53769609cc1199c6/config.json), [Qwen2-7B](https://huggingface.co/Qwen/Qwen2-7B/blob/453ed1575b739b5b03ce3758b23befdb0967f40e/config.json); Transformers 5.2.0 `configuration_*.py` | `llama`, `mistral`, `qwen2`, `qwen3`, `smollm3`, `olmo2` | One superset schema whose absent fields take the checkpoint's own `model_type` defaults; `rope_scaling` and `rope_parameters` through the shared RoPE translator | GQA and `head_dim`, attention/MLP bias or Q/K/V-only bias, per-head (Qwen3) or full-width (OLMo 2) Q/K RMSNorm, post-sublayer norms, every Hugging Face RoPE type, Mistral and Qwen sliding-window schedules (`sliding_window`, `use_sliding_window`, `max_window_layers`, `layer_types`), SmolLM3 NoPE layers, tied heads; a `quantization_config` is rejected unless its `quant_method` is `fp8` |
| Gemma 2 / Gemma 3 text | [gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it/blob/093f9f388b31de276ce2de164bdc2081324b9767/config.json); Transformers 5.2.0 `configuration_gemma2.py` / `configuration_gemma3.py` | `gemma2`, `gemma3_text`; multimodal `gemma3` through `text_config` | Gemma 3 RoPE mappings exactly as Transformers 5.2 `save_pretrained` writes them, including inert `rope_type`/`rope_theta` keys beside per-layer-type objects | Sandwich norms, `query_pre_attn_scalar`, attention and final soft caps (rejected where the reference never applies them), `sliding_window_pattern` or `layer_types` schedules, separate local/global RoPE bases with scaling on global layers, per-head Q/K norm (Gemma 3) |
| gpt-oss | [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/config.json); Transformers 5.2.0 `configuration_gpt_oss.py` | `gpt_oss` | Dense or MXFP4 (`quantization_config.quant_method = "mxfp4"`) expert weights; other matrices also in FP8 (`fp8`) | GQA with learned sinks and biased projections, `layer_types` sliding/full schedule, YaRN with `truncate` (legacy `rope_scaling` accepted), expert count and top-k, biased router; `swiglu_limit` and `hidden_act` must equal the values the reference hard-codes (`7.0`, `silu`) |

### DeepSeek-V3 settings that are refused

DeepSeek-V3 has two reference implementations: DeepSeek's own
`modeling_deepseek.py` (at `e815299b`) and the `deepseek_v3` classes of
Transformers 5.2.0. The family follows Transformers. It refuses a setting if a
file in DeepSeek's published form could state it and DeepSeek's code would
compute something else, or if no reference can run it. The error names the key.

| Refused | Reason |
| --- | --- |
| RoPE of the type `llama3`, `longrope`, or `proportional` | DeepSeek's code knows only `linear`, `dynamic`, and `yarn` |
| YaRN with `truncate: false` | DeepSeek's code always rounds the range in which it blends frequencies |
| YaRN with an `attention_factor` other than the amplitude that DeepSeek's code computes from `mscale` and `mscale_all_dim` | Transformers uses `attention_factor`, and DeepSeek's code does not read it |
| YaRN without `attention_factor` whose `mscale` or `mscale_all_dim` is absent or 0, except for the pair 1 and 0, which DeepSeek's code assumes for absent keys | The two codes compute different amplitudes |
| `head_dim` other than `qk_rope_head_dim`, `qk_head_dim` other than the sum of its two parts, `partial_rotary_factor` other than 1, and a top-level `original_max_position_embeddings` other than that of the YaRN mapping | Transformers prefers these keys, and DeepSeek's code does not read them |
| `rope_theta: null` without a base in the RoPE mapping | Neither code can run it |
| `rope_interleave: false` or `null` | Transformers would rotate other pairs of channels |
| `num_experts_per_tok: 1` with `norm_topk_prob: true` | Transformers divides the only weight by itself, and DeepSeek's code leaves it. Both read `norm_topk_prob: false` alike |
| `moe_layer_freq` other than 1 | Transformers does not read it |
| `scoring_func` other than `sigmoid`, `topk_method` other than `noaux_tc` | Transformers does not read them, and DeepSeek's code cannot run them |
| `num_key_value_heads` other than `num_attention_heads` | Transformers would repeat keys and values that latent attention already has for every head |
| Groups of one expert | Both codes rank a group by its two best scores |

The settings of the experts are checked only if a layer has experts.

Only Transformers can run a file in its own form, and the crate follows it
there: the names `rope_parameters`, `rope_type`, `num_local_experts`, and
`num_mtp_layers`, and a RoPE base inside the mapping. Inside the mapping a
`null` counts as an absent key.

The same rules hold for a `deepseek_v2` file whose experts are scored by
`sigmoid` and selected by `noaux_tc`. No reference for DeepSeek-V2 runs such a
file: DeepSeek's V2 code knows only softmax scores, and the V2 class of
Transformers ignores the key. The crate computes what the V3 class computes.

## Loader behavior

`ModelConfig::from_json_str` first parses strict JSON after one deliberately narrow
compatibility repair: an unquoted positive `Infinity` token is converted to `null`.
NVIDIA's original Nemotron-H configs used that Python JSON extension for an
unbounded time-step maximum. Configs written by Transformers 5 spell the same
value `{"__float__": "Infinity"}`, which is also read as `null`; a tagged
`-Infinity` or `NaN`, or an unknown tag, is rejected with its JSON path.
Strings containing the word `Infinity` are unchanged.

Layer and expert counts are bounded before anything is allocated:
`models::config::MAX_LAYERS` (2^18 blocks per stack), `MAX_EXPERTS` (2^20
routed experts), and, for per-expert checkpoint layouts, `MAX_CHECKPOINT_TENSORS`
(ten million tensors), so no accepted configuration describes a contract
beyond the artifact limit. Automatic loading also checks, before it builds a
family's tensor contract, that the discovered checkpoint holds at least as
many tensors as the configuration's depth (or exact one-to-one inventory)
needs, failing with `CheckpointError::TooFewTensors` unless an `allow_missing`
matcher could excuse them.

For a multimodal repository, only `text_config` is consumed. The compatibility
aliases `language_config` and `llm_config` support older/custom wrappers. Vision
metadata is ignored because this crate milestone covers transformer text backbones
only. Unknown non-topology metadata is also ignored so harmless Hub metadata does
not break loading; unknown enum values and contradictory shape fields fail closed.

`AutoCausalLm::load_local` dispatches `deepseek_v2` (alias `deepseek_v3`),
`gemma2` (alias `gemma3_text`), `gpt_oss`, `llama` (aliases `mistral`, `qwen2`,
`qwen3`, `smollm3`, `olmo2`), `muse_glimmer_text`, `nemotron_h`, `qwen3_5_text`,
and `qwen3_moe`. `AutoSeq2SeqLm::load_local` dispatches `t5`. Both APIs are
local-only: they discover SafeTensors (`AutoCausalLm` also takes
[GGUF files](#gguf-files)), validate the architecture-owned mapping before
applying weights, attach an optional local tokenizer, and return the final strict
`LoadReport`. Planning failures are `Error::CheckpointPlan` with
the typed `CheckpointError`, and a failed tensor stream is
`Error::CheckpointExecution` with its partial report. Unknown checkpoint
tensors fail closed unless an architecture explicitly allowlists them, as
Qwen, Muse, and multimodal Gemma 3 do for their vision towers. For an alias family, `AutoCausalConfig::model_type`
returns the primary type (`llama`); the checkpoint's own type is available from
`LoadedModel::source().model_type()`.

Discovery prefers neither artifact silently: when a directory holds both
`model.safetensors` and `model.safetensors.index.json`, it loads through the
index only if the index names exactly that single file, and otherwise reports
ambiguous artifacts. An index in a subdirectory resolves its shards beside
itself. Header-entry errors name the shard and tensor and are reported before
any layout error; element counts follow SafeTensors' left-to-right overflow
rule, and out-of-section byte ranges are reported at the first violation in
byte-offset order.

`generation_config.json` is normalized with Hugging Face semantics: sampling
defaults for `top_k`/`top_p`, and, for causal loads, `min_p` (when sampling),
`no_repeat_ngram_size`, and `min_new_tokens` (clamped to `max_new_tokens`, with
the declared value reported). Settings from a fixed list of keys that would
change the output but are not applied are kept in
`LoadedModel::unsupported_generation_settings()` instead of being dropped
silently. The list leaves out `max_new_tokens` and `early_stopping`, which T5's
beam search takes from its options, `decoder_start_token_id`, which that search
reads from `config.json` together with the EOS and PAD IDs, and rare keys such as
`token_healing`.
Seq2seq loads keep `repetition_penalty`, `presence_penalty`, and sampling
neutral in their defaults and report the three processor settings,
`repetition_penalty`, and `do_sample` with its non-neutral `temperature`,
`top_k`, and `top_p`, because beam search does not apply them.

Chat templates render through a sandboxed MiniJinja environment with Hugging
Face `apply_chat_template` semantics (Python `str()` conversions in filters,
`tojson`, `strftime_now`, tool calls, `continue_final_message`, documents).
Template discovery (`chat_template.jinja` and `additional_chat_templates/*.jinja`
over `tokenizer_config.json`, skipping paths that are not regular files) and
selection (`tool_use` when tools are passed) follow Transformers 5.2.
On the pinned Qwen3.5, Muse Glimmer, and Nemotron-H templates the rendered
text matches Transformers 5.2.0 byte for byte when mapping keys are supplied in
sorted order; templates see mapping keys sorted, which is the main remaining
difference. The tokenization module documentation lists the others and the
deliberate differences for artifacts it treats as unsafe or malformed. This is
tokenizer/template parity evidence, not checkpoint support.

### GGUF files

`checkpoint::gguf` imports the files of llama.cpp's converter, pinned to its
commit `f863e4313525bee97d44bd79749cb347f129d511`. The metadata become the
`config.json` of the original checkpoint, and the stored tensors its tensors,
with their names, shapes, and order of elements. Family validation and the
strict load plan then apply as they do to a SafeTensors checkpoint. The converter
also changes tensors, and it drops settings that llama.cpp takes for granted.
This is what the rules in `src/checkpoint/gguf/architecture/` undo besides
renaming, what they derive from other parts of the file, and what they can only
assume. For every architecture they also assume the activation function and,
unless the file states more, a RoPE without scaling and a YaRN magnitude without
`mscale`:

| `general.architecture` | Undone | Derived | Assumed |
| --- | --- | --- | --- |
| `llama` | rows of queries and keys reordered for llama.cpp's RoPE | Llama 3's RoPE parameters from `rope_freqs.weight`, or `longrope` with exactly its factors | no sliding window, which Mistral models can have |
| `qwen2`, `qwen3` | – | – | no sliding window |
| `olmo2` | – | – | – |
| `smollm3` | reordered queries and keys | – | no sliding window; NoPE in every fourth layer, unless the file has a pattern |
| `qwen3moe` | stacked experts | – | no sliding window; normalized expert weights |
| `gemma2`, `gemma3` | norm scales stored as `1 + w` | – | which layers are global; `query_pre_attn_scalar`: the head width, but `hidden_size / heads` in the 27B models; causal attention in `gemma2` |
| `gpt-oss` | experts' gate and up projections separated, all expert matrices transposed, experts stacked | – | which layers are global; an unrounded YaRN range, unless the file says otherwise |
| `deepseek2` | expansion of the key/value latent separated and its key half transposed, stacked experts | `deepseek_v3` from sigmoid scores and a selection bias, else `deepseek_v2`; `attention_bias` from a stored bias | `mscale` equal to `mscale_all_dim`; how several groups share the experts |
| `qwen35` | value heads of the delta nets renumbered, projections with the same input joined, draft blocks after the model's own | – | – |
| `nemotron_h`, `nemotron_h_moe` | reordered queries and keys, `A_log` stored as `-exp`, stacked experts, both draft layers in one block | the kind of every block from its widths | – |
| `muse-glimmer` | reordered queries and keys, norm scales stored as `1 + w` | `qk_scale_factor` from the constant norms of queries and keys | `post_norm_eps`; one RoPE base for all sliding layers |

A `deepseek2` file with YaRN and a stored magnitude of zero is refused. DeepSeek's
code then scales the rotary tables by a `mscale` that the converter drops, and
llama.cpp scales the softmax, too, which no original does. In a file whose blocks
are all dense, the entries about experts have no effect.

Where the original states another value, the import computes something else, and
nothing in the file shows it. `GgufRecord::assumed` therefore lists every assumed
setting of a model with its value. A test compares these lists with what the
converter dropped from its configurations, and
`scripts/generate_gguf_model_goldens.py --sweep` finds that by changing every
setting of these configurations, one at a time. Of the dropped changes, only
dynamic NTK scaling makes no difference here: it starts beyond the trained
context, and this crate goes no further. Gemma 3's converter also cuts the rows
of the embedding that belong to no token, so an import can have a smaller
`vocab_size` than its original.

The converter's tiny random models of all these architectures come back tensor
by tensor in the ordinary test run, with the logits of their originals. A
[separate record](acceptance/measurements/gguf-import-20261224.json) holds the
comparisons with real files:

- F32 and F16 files of SmolLM-135M and F16 files of Qwen3.5-0.8B and
  gemma-2-2b-it give the logits of the original checkpoint in the same dtype,
  bit for bit.
- A Q4_0 file of SmolLM-135M and files of Qwen3.5-0.8B in 14 types, which are
  all that the import decodes besides F32, F16, and F64, give logits that differ
  from llama.cpp's by at most `7.2e-5` in one sequence of 36 tokens, if llama.cpp
  computes in F32 ([scripts/llama_cpp_logits.cpp](scripts/llama_cpp_logits.cpp)).
  In three more sequences of 36 tokens, the Q4_0 file of SmolLM-135M stays within
  `9.8e-5`. llama.cpp's ordinary path for the CPU rounds the activations to 8
  bits and is no such reference: for the same file it differs from its own F32
  mode by up to `1.26` in these three sequences.
- The tokenizers of 24 files give the token IDs that a `tokenizer.json` of the
  same tokenizer gives, for all of 10,025 texts. 14 of these files are published
  ones of Gemma 2, Llama 3.2, Qwen3, Qwen3.5, DeepSeek-V2, and Muse Glimmer.
- The import plans 37 of 41 published files whose headers were read. The others
  hold draft or vision models of architectures that it refuses by name. Of seven
  more, among them files of gpt-oss-120b and Gemma 3 27B, it plans six; the
  seventh holds a vision model.

This is evidence for the import. It adds no supported checkpoint.

## Known gaps and non-claims

- A schema match alone still does not prove checkpoint compatibility. The strict
  family contract compares every observed name, shape, and dtype before weight
  application, and only a real-artifact run establishes evidence for one pinned
  revision.
- Qwen3.8 uses the Qwen3.5 architecture discriminator in the official artifact.
  No invented `qwen3_8_text` serialized value is accepted.
- Qwen3.8's complete text-plus-MTP weights now load and execute on Metal F16,
  while its mixed Q8/F16 and Q4/F16 graphs have each passed a strict smoke run.
  The F16 graph also matches the pinned official full-vocabulary logits and all
  32 stable-margin greedy tokens. Quantized reference/quality,
  standardized-throughput and output-hash, and 32K gates are still pending.
- Muse Glimmer vision topology is intentionally not represented. Only its nested
  text decoder is extracted.
- Nemotron-H's historical configs are not RFC-compliant JSON because they contain
  `Infinity`; only the published positive-infinity case is repaired, in both
  the bare and the Transformers 5 tagged spelling. `NaN` and negative infinity
  remain errors in both spellings.
- Qwen3 MoE's pinned 30B-A3B artifact has passed complete F16 weight application,
  provenance-bound Q8/Q4 conversion, and short Metal stateless/cached/decode
  smokes in both packed formats. Q4 and Q8 both passed their 1,345-launch
  packed-kernel audits without whole-weight dequantization. Official reference,
  generation, quantized-quality, standardized-performance, and 32K gates remain
  open.
- DeepSeek V2 Lite has passed complete F16 weight application and a short Metal
  stateless/reference-prefill/compressed-cache/absorbed-decode smoke. Its
  cached and decode comparisons are internal Burn-path parity, not official
  numerical-reference acceptance; generation, quantization, and 32K gates also
  remain open.
- Muse Glimmer has authenticated its exact real artifact and seven-file official
  oracle, strictly applied all 627 text tensors as Metal F16, and passed its
  short-context numerical and 32-token parity gate. Its real Q8 conversion,
  full sidecar reopen, mixed packed-Metal execution, and 417-launch decode audit
  passed. Its Q4 sidecar conversion, full reopen, and 417-launch Metal audit also
  passed, while quantized reference/quality, real-32K,
  real-checkpoint padded/context-boundary, and standardized-performance gates
  remain open. FLAN-UL2 has an executable
  synthetic runtime and strict loader but no real-artifact inference acceptance
  record. Nemotron-H 3.5 has passed strict real-weight loading and a short
  Burn-internal Metal base-model smoke, and now has a separately authenticated
  official base oracle; Burn-versus-official and real-weight MTP parity remain
  open.
- MTP execution, tokenization, cached generation, T5 beam search, and native Q4/Q8
  are runtime facilities rather than configuration claims. Automatic packed
  checkpoint loading is limited to `muse_glimmer_text`, `qwen3_5_text`, and
  `qwen3_moe` (exact dequantized F32 projections on Flex, packed QFloat on
  Metal and CUDA); v2 sidecars bind exact checkpoint, load-plan, and payload hashes,
  while legacy v1 artifacts retain full source-payload validation. Qwen3.8 and
  Qwen3-MoE Q8/Q4 Metal smokes passed, while Muse has traced Q8 and Q4 Metal
  evidence; their quantized-reference and quality gates remain open.
- Qwen and Nemotron-H MTP speculative generation accepts batch size one only and
  defaults to two draft tokens per cycle. A different positive draft count is
  configurable; ordinary inference of both families runs batched.
- The Llama-family, Gemma, and truncated gpt-oss real-checkpoint gates have
  run on Flex and Metal in F32, most recently under `c15f24e`'s install order
  at `53f167b` and `c2936fe`, with lines identical to `f4c56c4`
  ([Mac validation record](acceptance/measurements/mac-validation-20261017.json)),
  and the Llama-family and Gemma gates again at `f9f78b5` and, with identical
  output, at the integrated head `8181605`
  ([half-precision follow-ups record](acceptance/measurements/half-precision-followups-20261017.json));
  the full-model
  gpt-oss half-precision gates ran at `c15f24e`. The Llama-family and Gemma
  half-precision profiles are judged against the envelope of Transformers'
  own four half-precision graphs: at `f9f78b5` every Flex/BF16 gate and every
  Metal/F16 gate of the four F16-calibrated Llama-family checkpoints passes,
  and Qwen2-7B and Gemma 3 in F16 are uncalibrated, since gemma-3-4b-it
  overflows F16 in Transformers too; Metal cannot store BF16 on
  the pinned Burn 0.21, so Metal qualifies Gemma in F32
  ([half-precision envelope record](acceptance/measurements/half-precision-envelope-20261018.json)).
  The crate now refuses F16 Gemma 3 loads by default, which the CUDA campaign
  checked with the real checkpoint.
  The CUDA variants of these gates ran on an L40S and, in F32 and for
  SmolLM-135M in F16, on a Tesla V100. Every F32 gate that ran passes.
  On January 2, 2027, two half-precision gates fail on the L40S. SmolLM-135M in F16
  exceeds its bounds, which single random summation orders of PyTorch's own graph
  exceed too. gemma-3-4b-it in BF16 exceeds the provisional tolerance between a cached
  chunk and a pass without a cache
  ([CUDA campaign of January 2](RELEASE_GATES.md#cuda-campaign-january-2)).
  Qwen3-4B and Qwen2-7B in BF16 pass now. They failed on December 24, before attention
  moved to F32 ([campaign of December 24](RELEASE_GATES.md#cuda-campaign-december-24)).
  Qwen2-7B is qualified
  against an F64 reference, and its Metal run needs the documented `2.5e-3`
  tolerance (above). Gemma contexts beyond 1,237 tokens and Gemma 2 real
  weights are not gated. Full 24-block gpt-oss references exist in BF16 and
  F32; half-precision runs are qualified against the F32 one, where Flex/BF16
  and Metal/F16 pass
  ([reference-precision follow-ups](acceptance/measurements/reference-precision-followups-20261016.json)).
- MXFP4 experts are decoded to the load dtype, so gpt-oss-20b needs about
  39 GiB in F16/BF16; there is no packed MXFP4 execution. On Flex, batched
  decoding of wide MoE layers is not faster than row-by-row decoding.
- Three model decode states support speculative transactions, through two
  interfaces. DeepSeek implements `cache::TransactionalCache` (`mark`, one
  uniform `commit_prefix`, `rollback`). Qwen3.5 and Nemotron-H instead expose
  inherent `mark`, `commit_prefixes(mark, target, mtp)`, and `rollback`,
  because their MTP head commits its own prefix; generic code bounded on
  `TransactionalCache` therefore reaches only DeepSeek. The Llama-family,
  Gemma, gpt-oss, Qwen3-MoE, Muse Glimmer, T5, and modular decode states have
  no transactions; they roll back with `truncate`, which a sliding ring
  supports only within its window.
- GGUF files are decoded to the load dtype; no GGUF block type is executed
  packed. Architectures and splitting rules without an entry in the tables of
  `checkpoint::gguf`, and the block types that its documentation does not list,
  are errors.
- Matrices in FP8 are decoded to the load dtype, so the weights of DeepSeek-V3
  take 1.34 TB in BF16. No matrix is executed in FP8, and activations are not
  rounded to eight bits. No published FP8 weights have been run.
- Multimodal execution, tensor/expert parallelism, external AWQ and GPTQ
  formats, server/distributed execution, and a separate training framework
  remain out of scope; training uses native Burn (see [TRAINING.md](TRAINING.md)).
