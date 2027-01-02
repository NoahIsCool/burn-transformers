# Migration

This page has two parts: [upgrading code from 0.1.0](#upgrading-from-010) to
the current source, and the [standalone repository
migration](#standalone-repository-migration-september-2026) that extracted the
crate from its original monorepo.

## Upgrading from 0.1.0

The unreleased changes are listed in [CHANGELOG.md](CHANGELOG.md). Most are
additive; the items below can break compilation or change results. The
compilation table is complete for the public API of 0.1.0 (`b5b1c23`): it was
derived by diffing the rustdoc JSON of both versions and compiling a `use` of
every public 0.1.0 path, and each fix below compiles against the current
source. APIs added after 0.1.0 that changed during this cycle are listed
separately under [unreleased sources](#if-you-built-on-unreleased-sources).

### Dependency

The Cargo package is renamed from `transformers` to `burn-transformers`,
because the crates.io name `transformers` belongs to another publisher. The
library keeps the name `transformers` (`[lib] name = "transformers"`), so no
`use transformers::…` path changes; only manifests and Cargo commands that
name the package do. Change a 0.1.0 dependency on this repository even where
Cargo still accepts it:

- A path dependency, `transformers = { path = "…" }`, fails: Cargo reads only
  the manifest at that path and reports
  ``no matching package named `transformers` found``.
- A git dependency, `transformers = { git = "…" }`, is not rejected, because
  the historical acceptance snapshots
  `acceptance/measurements/v0_3-*/executed-source/` keep that name and Cargo
  searches every manifest in the checkout, and the path dependencies those
  manifests name, for the package. On the machine that recorded the
  acceptance harnesses, their absolute path dependencies can lead Cargo to
  another checkout, which it builds however stale, with only a
  `skipping duplicate package` warning. Elsewhere it picks a snapshot, which
  has no library target, so `use transformers::…` fails as an unresolved
  import.

| If your project | Change it to |
| --- | --- |
| Depends on `transformers = { path = "…" }` or `transformers = { git = "…" }` | Rename the key, keeping the other options: `burn-transformers = { path = "…" }` or `burn-transformers = { git = "…" }`. To keep the key, add the package instead: `transformers = { package = "burn-transformers", path = "…" }`, or the same with `git = "…"`. |
| Runs `cargo … -p transformers` or `--package transformers` | Use `-p burn-transformers`. |
| Looks for the archive `transformers-VERSION.crate` | Cargo now writes `burn-transformers-VERSION.crate`. |

### Compilation

| If your code | Change it to |
| --- | --- |
| Assigns a `bool` to `BeamSearchConfig::early_stopping` | Use `EarlyStopping::Never` to keep the old `false` results, `EarlyStopping::Eager` for `true`, or `.into()` for Transformers' meaning of the boolean (`false` is its heuristic default). |
| Assigns a `bool` to `T5BeamSearchOptions::early_stopping` (`generate_t5_beam_search`) | Use `EarlyStopping::Never` to keep 0.1.0's `false` results (search to the length bound), `EarlyStopping::Eager` for `true`, or `EarlyStopping::Heuristic` (the new default; also `false.into()`) for Transformers' meaning of `false`. Serialized `true`, `false`, and `"never"` still deserialize, but a serialized `false` now means the heuristic. |
| Calls `select_lead`, `speculate`, or `speculate_if_active` on `Qwen3_5SpeculativeDecoder` or `NemotronHSpeculativeDecoder` | Pass the new `prompt_length` argument; `0` reproduces the old penalty semantics. |
| Matches `architecture::MixerSpec`, `architecture::FeedForwardSpec`, `architecture::RopeScaling`, `position::RopeScaling`, `QuantizationExclusion`, or `RopeConfigError` exhaustively | Add arms for the new variants or a wildcard arm; `FeedForwardSpec::experts()` treats `MixtureOfExperts` and the new `ClampedMixtureOfExperts` alike. (`Error`, `TensorCacheError`, `CheckpointError`, `QuantizationError`, the family load errors, and the automatic-family enums are `#[non_exhaustive]`.) |
| Matches `CacheConfigError`, `TransactionError`, `DecodeStateError`, `RingPlanError`, `T5BucketError`, `PositionIdError`, or `ConfigLoadError` exhaustively | Add a wildcard arm. None gained a variant, but all seven are now `#[non_exhaustive]`, so later releases can add failure kinds without breaking callers. |
| Copies `architecture::RopeScaling` or builds `RopeScaling::Yarn` literally | Clone it (it is no longer `Copy`); add `truncate: true` (the reference default) to YaRN literals. |
| Reads `time_step_min`/`time_step_max` of `NemotronMamba2Config` | Use `time_step_clamp: TimeStepClamp`. The Nemotron-H Mamba-2 names are now aliases of the shared `mamba2` types. |
| Reads `hidden_size`/`intermediate_size` of `nemotron_h::model::NemotronHDense` | It is an alias of `feed_forward::DenseFeedForward`; read the projection shapes. |
| Names `DeepseekV2MoeRecord`, `NemotronHDenseRecord`, `NemotronMamba2Record`, or `NemotronGroupedGatedRmsNormRecord` (or their `…Item` types) | Use `<DeepseekV2Moe<B> as Module<B>>::Record`, `feed_forward::DenseFeedForwardRecord`, `mamba2::Mamba2Record`, or `mamba2::GatedGroupRmsNormRecord`. |
| Builds `GenerationConfig`, `ChatTemplateOptions`, `SpecialTokens`, `QuantizedCheckpointOptions`, or `RopeParameters` with exhaustive literals | Add `..Default::default()`. |
| Builds `checkpoint::LoadOptions` with an exhaustive literal | Add `range_hazards: RangeHazardPolicy::Refuse` (the default) or `..LoadOptions::default()`. Serialized options without the field still deserialize, with the default. |
| Builds `ChatMessage`, `SparseMoeConfig`, `GroupedQueryAttentionConfig`, or `GatedDeltaNetConfig` with exhaustive literals | Start from `ChatMessage::new(role, content)`, `SparseMoeConfig::new`, `GroupedQueryAttentionConfig::new`, or `GatedDeltaNetConfig::new` and assign the fields you change. |
| Builds `MlaSpec`, `MixtureOfExpertsSpec`, `Seq2SeqSpec`, or `DecoderSpec` with exhaustive literals (they have no `Default`) | Add the new fields with their serialized defaults: `MlaSpec` `score_scale: ScoreScale::Auto, connectivity: AttentionConnectivity::default(), latent_norm_epsilon: None`; `MixtureOfExpertsSpec` `routing: RoutingPolicy::default(), shared_expert_gate: false, expert_bias: false`; `Seq2SeqSpec` `cross_attention_options: AttentionOptions::default()`; `DecoderSpec` `embedding_scale: None, final_logit_softcap: None`. Serialized JSON is unchanged: absent fields take these defaults, and `None` is not written. |
| Builds `NemotronHConfig` with an exhaustive literal | Add `attention_window: None` or use `..Default::default()`. |
| Builds `DeepseekV2Config` with an exhaustive literal | Add `num_nextn_predict_layers: 0, rope_interleave: true` or use `..Default::default()`. |
| Builds or reads `DeepseekV2Config::rope_theta`, `n_group`, or `topk_group` | They are `Option`s now. Wrap values in `Some(…)`; `rope_theta: None` means the base stated in `rope_scaling`, or 10,000 if there is none, and greedy routing accepts `None` for both groups. |
| Builds `MuseGlimmerTextConfig` with an exhaustive literal | Add `rope_theta: None` or use `..Default::default()`. |
| Reads, sets, or builds `DeltaRuleConfig` with `normalization_epsilon` | Use the `qk_l2_epsilon` field. `DeltaRuleConfig::normalization_epsilon()` is a deprecated accessor, and serialized configs with the old key still load. `GatedDeltaNetConfig::normalization_epsilon` (the output-norm epsilon) is unchanged. |
| Builds `checkpoint::LoadReport` with an exhaustive literal | Add `gguf: None`, `fp8: None`, and `hint: None`, or `..LoadReport::default()`. Serialized reports without these fields still deserialize. |
| Builds `checkpoint::CheckpointManifest` or `checkpoint::PlannedSource` literally | Add `fp8_block_size: None` to the manifest, or the block size of its `F8_E4M3` matrices, and `fp8: None` to the source. Discovery and `build_load_plan` set both. |
| Builds `mla::MlaProjection` with an exhaustive literal | Add `head_changes: MlaHeadChanges::default()`: no head reads another state than the others. |
| Builds `BurnpackArtifactSummary` literally | Set `packed_execution: PackedExecutionSupport` explicitly; loaders normally produce this summary. |
| Reads, replaces, or builds a projection field of a model or a shared layer (`q_proj`, `down_proj`, `router`, `lm_head`, …) as Burn's `nn::Linear` | The fields hold `projection::Projection`, with the same public `weight` and `bias`. `linear.into()` converts from `Linear`, and `projection.into_linear()?` converts back unless adapters are attached. Parameter names, saved records, and initialization are unchanged. |
| Calls `.forward(x)` on such a field | Call `operations::linear(x, &projection)?`, which also accepts `&Linear`. |
| Names Burn's `LinearRecord` in the record of a model or a shared layer | Use `projection::ProjectionRecord`; its `adapters` are empty for a plain projection. |
| Builds Burn modules or records literally (`GroupedQueryAttention`, `SparseMoe`, `DeepseekV2Model`, `Qwen3_5TextModel`, or their records) | Initialize from the configuration and load records instead; these gained fields, and `DeepseekV2Model` and `Qwen3_5TextModel` now have private fields. |
| Builds with `#![deny(warnings)]` and calls `LoadedModel::into_parts` (or its variants), `CacheConfig::physical_capacity`, `BurnpackQuantizationManifest::new`, or `BURNPACK_QUANTIZATION_FORMAT_VERSION` | These are deprecated: use `into_named_parts()` (`LoadedModelParts`), `NativeKvCacheSpec::committed_time_slots`, `new_legacy_v1` (or `QuantizedBurnpackSession` for v2), and `BURNPACK_QUANTIZATION_FORMAT_VERSION_V1`/`_CURRENT`. |
| Builds with `#![deny(warnings)]` and calls `MuseGlimmerForCausalLm::load_checkpoint_with_family_options` or `NemotronHForCausalLm::load_checkpoint_with_architecture_options` | Call `load_checkpoint_with` with the same arguments. |

### Results and errors

| What changed | What to do |
| --- | --- |
| Presence and frequency penalties count only generated tokens | Set `additive_penalty_scope: PenaltyScope::PromptAndGenerated` to keep counting the prompt. |
| Loading a Gemma 3 checkpoint (`gemma3` or `gemma3_text`) in F16, by `DTypePolicy::Cast(TensorDType::F16)` or by keeping F16 storage under `DTypePolicy::Auto`, fails before any weight is read with `CheckpointError::RangeHazard` (`Error::CheckpointPlan` from `AutoCausalLm::load_local`, `GemmaCheckpointLoadError::Checkpoint` from `GemmaForCausalLm::load_checkpoint`); it used to load and return non-finite logits, because these checkpoints overflow F16 in Transformers too | Load in F32 (`DTypePolicy::Cast(TensorDType::F32)`), or in BF16 on a backend that can store it (not Metal on Burn 0.21). To keep the old behavior for experiments, set `LoadOptions::range_hazards` to `RangeHazardPolicy::Accept`; the logits are then expected to be non-finite, as before. Gemma 2 and other families are unaffected. |
| Greedy decoding ignores temperature, top-k, top-p, and min-p; its log probabilities come from the untruncated distribution | Compare greedy log probabilities against Transformers' `normalize_logits=True`. |
| F16/BF16 logits are processed in F32 and selected log probabilities are F32 | Expect `DType::F32` log probabilities from half-precision models. |
| GPT-2, GPT-NeoX, and composed models with a LayerNorm evaluate it in F32 when they run in F16 or BF16 | No action. On GPUs their half-precision logits change: before, a token with a channel more than 255 from its mean was lost in F16. |
| F16 and BF16 models evaluate attention in F32 and round its output once, except Muse Glimmer, which keeps the eager graph of Transformers | No action. Half-precision results change in their last digits on GPUs and where gradients are recorded, and scores beyond 65,504 no longer turn F16 logits into NaN. While a layer runs, its queries, keys, and values also exist in F32 there. Generation in F16 on Metal is up to a third slower. On an NVIDIA L40S, three checkpoints in F16 or BF16 decode up to 4.1% slower than on December 24, with every other change since then included ([figures](RELEASE_GATES.md#cuda-campaign-january-2)). |
| A matrix stored as `F8_E4M3` is multiplied by its scales and planned as BF16, or as the dtype that `DTypePolicy::Cast` or the architecture asks for. If no other weight that the model reads is stored in BF16, `DTypePolicy::Auto` makes the other weights BF16 too. Such a checkpoint failed before: at the total size in its index, at the scales as unexpected tensors, or at the conversion | No action; `LoadReport::fp8` tells how much was decoded. A matrix that cannot be decoded, for example because its scales are missing, fails with the new `CheckpointError::InvalidFp8Matrix`. |
| Top-k keeps every token tied with the k-th score | Seeded samples can differ only where boundary logits tie. |
| `generation_config.json` sampling defaults, `min_p`, `no_repeat_ngram_size`, and `min_new_tokens` are applied | Inspect `loaded.generation_defaults()` and `loaded.unsupported_generation_settings()`, or pass `AutoLoadOptions::generation` explicitly. |
| Beam search needs capacity `prompt + max_new_tokens - 1` | Larger caches still work. |
| T5 decoding device mismatches are `Error::BackendCapability`; DeepSeek stateful batch and capacity errors are `Error::TensorCache` | Update matches; when several errors exist, layout and device errors are reported before value errors, and a T5 source error before a target error. |
| Error texts are unified (`token values in 0..V`, `position values in 0..N`, `{tensor} and {owner} are on different devices`; automatic config errors name the family's field) | Update assertions on message text. |
| `EncodeOptions::max_length` truncates content before special tokens, and serialized truncation/padding are ignored | Request truncation and padding explicitly. |
| Auto discovery with both `model.safetensors` and an index that does not name exactly that file reports ambiguity | Select `ArtifactSelection::Index` or `Single`. |
| Qwen3-MoE sliding windows cover every block, and where padding lies between two tokens they count tokens, not columns, in complete passes too | Only configs with `use_sliding_window: true` are affected; released Qwen3-30B-A3B is not. |
| DeepSeek and Muse reject `partial_rotary_factor` other than one | Such configs were silently computed incorrectly before. |
| A DeepSeek-V2 `config.json` with neither a `rope_scaling` nor a `rope_parameters` key runs default RoPE with its top-level `rope_theta`, or base 10,000 if it has none (it silently ran V2-Lite's YaRN, even beside a stated `rope_theta`) | This equals Transformers. State `rope_scaling` in the file if you relied on the preset. The DeepSeek-V2, V2.5, and Coder-V2 files state it; DeepSeek-VL2's `language_config` does not, and DeepSeek's own code runs default RoPE for it. |
| A Muse Glimmer `config.json` whose RoPE mapping (`rope_parameters` or `rope_scaling`) is absent, `null`, or without a base uses its top-level `rope_theta`, or base 10,000 if it has none. The top-level base was ignored: such a file silently ran 500,000 if it had neither key, and 10,000 otherwise. Bases stated in `layer_rope_theta` are used as before | The global base now equals the pinned reference's. State it in the file if you relied on the preset; the released files state it. |
| A DeepSeek-V2 file with `group_limited_greedy` or `noaux_tc` routing but without `n_group` or `topk_group` fails validation at the missing key (which silently became 1). So does a `noaux_tc` file with one expert per group, at `n_group` | State both keys. `noaux_tc` ranks a group by its two best scores, so no reference can run groups of one expert. |
| The norms of DeepSeek's compressed queries and keys always use the epsilon `1e-6`, as both reference codes do; they used `rms_norm_eps`. Models that state another value give other logits: on a tiny model the largest difference from Transformers 5.2.0 fell from `3.6e-5` to `7.2e-7` for `1e-5`, and from `3.9e-3` to `5.4e-7` for `1e-3` | No action. Of 385 public `deepseek_v2` configurations, one states another value than `1e-6`. |
| DeepSeek-V2 files with `use_mla: false`, a nonzero `attention_dropout`, or an `ep_size` other than 1 fail when they are read, at that key (they failed as `Error::BackendCapability` when the model was built) | Update matches. The crate still does not build such models. |
| `num_local_experts` in a DeepSeek-V2 file is read as `n_routed_experts`, as the V3 class of Transformers does. It was ignored, so a file that states only this name ran with 64 experts | A file may state both names if they agree. Remove the wrong one otherwise. |
| Qwen3-MoE and DeepSeek-V2 configurations with two different RoPE bases, or with RoPE fields that their `rope_type` does not read, fail validation at `qwen3_moe.rope_parameters` or `deepseek_v2.rope_scaling`; Muse Glimmer configurations with two different global bases fail at `muse_glimmer.rope_theta` (0.1.0 used the nested base and ignored the rest) | Remove the wrong value or the unread field. |
| `Qwen3MoeConfig::default().rope_theta` and `DeepseekV2Config::default().rope_theta` are `None` (was 10,000), and an unset base is not serialized | Treat `None` as the base stated in the RoPE mapping, or 10,000 if there is none. |
| DeepSeek's `seq_aux = false` balance loss is `1/top_k` of its old value; Nemotron-H's balance loss is Megatron's normalized form | Retune loss coefficients that were tuned against the old values. |
| T5 configs with `relative_attention_max_distance <= buckets / 2` fail validation | Full models need a larger maximum distance (encoder-only recipes still accept `(n/4, n/2]`). |
| Spec validation delegates to the shared components | Now accepted: bidirectional T5 `max_distance > buckets / 4`, YaRN factor 1 and equal YaRN bounds (`beta_fast == beta_slow`), any nonzero cross-attention width. Now rejected: odd or small bidirectional T5 bucket counts, MLA `rotary_dim > rotary_head_dim` or an odd rotary sub-head, YaRN `theta <= 1`, projection-width overflow, and sliding windows in encoder stacks. |
| Modular T5 biases start from `N(0, 1/hidden_size)` | Seeded random models differ from earlier versions; loaded checkpoints are unaffected. |
| A failed cached call leaves lengths and readable slots unchanged but may write bytes beyond the lengths | Compare readable prefixes, not raw cache buffers. |
| `generate_t5_beam_search` with default options stops with Transformers' heuristic instead of searching to the length bound | Set `early_stopping: EarlyStopping::Never` to reproduce 0.1.0 results. |
| `ModularCausalLm` and `ModularSeq2SeqLm` decode accept a row without history and an entirely inactive step as exact-zero no-ops (0.1.0 returned `Error::BackendCapability` and `Error::Shape`) | Remove handling for those errors; `generate_causal` with `prefill_chunk_size` now works on left-padded batches. |
| A modular decode state rejects a batch that disagrees with its `CacheConfig` as `Error::TensorCache(TensorCacheError::BatchSizeMismatch { .. })`, as every family does (was `Error::Cache`) | Update matches. |
| Top-p ranks candidates by logit, like Transformers' `TopPLogitsWarper` | Seeded samples can differ only where two logits round to the same F32 probability. |
| `AutoCausalLm::load_local` and `AutoSeq2SeqLm::load_local` report discovery and planning failures as `Error::CheckpointPlan(CheckpointError)` and tensor-stream failures as `Error::CheckpointExecution { .. }` (was `Error::Checkpoint(String)` for both); the messages are unchanged | Match the typed variants, for example `Error::CheckpointPlan(CheckpointError::ArtifactNotFound { .. })`; `CheckpointExecution` also carries the partial `LoadReport`. |
| Automatic loading, `T5Config::plan_checkpoint`, and `T5ForConditionalGeneration::load_checkpoint` reject a checkpoint with fewer tensors (plus index aliases) than the configuration needs as `CheckpointError::TooFewTensors` before they build the contract (formerly a strict-validation error after building it). The bound is the depth (for T5, encoder plus decoder blocks), or the exact inventory of a one-to-one contract; T5 returns the error as `T5CheckpointLoadError::Checkpoint`, after any configuration error | No action unless you matched the strict-validation error for such checkpoints; the check is skipped when `LoadOptions::allow_missing` is set. |
| `MuseGlimmerForCausalLm::load_checkpoint` detects the text-only layout instead of assuming multimodal; a checkpoint with both language namespaces fails with `CheckpointError::AmbiguousLanguageNamespace` | Use `load_checkpoint_with(…, MuseGlimmerCheckpointOptions { source })` to force a layout. |
| SafeTensors out-of-section ranges name the first violating tensor in byte-offset order, and byte-length mismatches are reported before layout errors | Update assertions on which tensor an `InvalidDataOffsets` error names. |
| Configurations fail validation (`<family>.<field>: N exceeds the supported maximum of …`, or `the checkpoint would list N tensors …`) for a stack depth above 262,144 (2^18), a routed-expert count above 2^20, or, for Qwen3-MoE, DeepSeek-V2, and Nemotron-H, a checkpoint inventory above 10,000,000 tensors; GPT-2 `n_layer` and GPT-NeoX `num_hidden_layers` were previously accepted up to the `i32` range | Such configurations could not be loaded in practice; `gemma::MAX_LAYERS` changes value from 1,048,576 to 262,144. |
| Nemotron-H `n_routed_experts` above 2^20 reports `nemotron_h.n_routed_experts: N exceeds the supported maximum of 1048576 experts` (was a `topk_group` overflow error), and a tagged `{"__float__": "-Infinity"}` or `"NaN"` anywhere in a config fails with a JSON error naming its path | Update message-text assertions. |
| `operations::linear` returns `Error::BackendCapability` for a 2-bit packed weight on a CubeCL backend, and multiplies a packed Q4 weight one row at a time there unless the activations are F16 on Metal | 2-bit and multi-row F32 Q4 products were silently wrong on Burn 0.21 CubeCL; dequantize 2-bit weights first. Expect multi-row F32 Q4 products on CubeCL to cost one packed single-row product per row. |
| Nemotron-H ignores the serialized `sliding_window`, as the pinned Transformers graph does; it is no longer validated or applied, and the window error field is `nemotron_h.attention_window` | Set `NemotronHConfig::attention_window` instead to window attention in experiments. |
| For T5 automatic loads, `generation_defaults()` no longer carries `repetition_penalty`, `presence_penalty`, the sample strategy, `temperature`, `top_k`, or `top_p` from `generation_config.json`; all but `presence_penalty` now appear in `unsupported_generation_settings()` | Beam search never applied them; pass explicit settings if you relied on reading them back. |
| `DeltaRuleConfig::validate` names its epsilon `delta_net.rule.qk_l2_epsilon` (was `delta_net.normalization_epsilon`) | Update matches on the error field. |
| An unnamed `render_chat` or `encode_chat` with `tools` set, on a checkpoint that ships both `default` and `tool_use` templates, renders `tool_use` | Set `template_name: Some("default".into())` to keep the old prompt. |
| `LocalTokenizer::from_directory` prefers `chat_template.jinja` and `additional_chat_templates/*.jinja` over the `chat_template` in `tokenizer_config.json`. A template file that counts is rejected if it is empty or whitespace-only, not UTF-8, named `.jinja`, reached through a symlink that leaves the model directory (links of a Hugging Face cache snapshot into the `blobs` folder of the same model are allowed), larger than 16 MiB (or 64 MiB for all template files together), or `additional_chat_templates/default.jinja` beside `chat_template.jinja`; more than 64 `.jinja` entries in `additional_chat_templates` are also rejected. Template paths that are not regular files are skipped, as in Transformers | Remove or fix stale template files; `metadata().chat_templates` shows what was loaded. |
| Template sources with CRLF or CR line endings render with LF, and a newline right after `{% raw %}` is kept, as in Transformers | No action; prompts now match Python. |
| A chat template is refused if a path through it needs more than 960 KiB of stack: about 40 nested brackets, 80 statements, 310 `elif` branches, or 426 chained operators (the limits were 200 levels and 1,024 operators). A render fails where a value nests more than 208 levels, and messages and tools may nest 136 | Nothing for published templates: 146 were checked, and none is affected. Break up a deeper expression of your own with `{% set %}`. |
| A chat template is refused if it uses what MiniJinja does not run as written: `loop(...)` behind its loop, or in a block, macro, or call block inside it; `break` or `continue` inside `with`, `filter`, `autoescape`, or a block `set`; an `else` part of a `recursive` loop; `loop` as a value beside a `recursive` loop; a macro as a value where macros stand inside macros; `loop.cycle()` without an argument; `include`, `import`, `from`, or `extends` | Move the jump or the call into the body of its loop, and pass the value as an argument. The last four never had anything to load. |
| A non-UTF-8 `chat_template.jinja` fails with `Error::Artifact` (was `Error::Io` with kind `InvalidData`). Unknown-name and ambiguous-template errors list the available names: "chat template `x` was not found; the checkpoint provides `a`, `b`" and "checkpoint provides multiple chat templates (`a`, `b`) but no `default`; choose one with `template_name`" (was "... but no default; choose a name"). A malformed `chat_template` in `tokenizer_config.json` is ignored rather than failing when template files are present, and `"chat_template": null` loads | Update error-variant matches and message-text assertions. |
| `Qwen3_5BackboneRecipe::from_local_config` and `load_pretrained` refuse a `config.json` that is a link to a place outside of the model folder, which they followed before. This and a file above 16 MiB (was a configuration error at `qwen.recipe.config`) are an `Error::Artifact`, as in `AutoCausalLm::load_local` | Copy the file into the folder. Links in a snapshot of the Hugging Face cache work. |

### If you built on unreleased sources

These APIs did not exist in 0.1.0 but changed after they first appeared on the
integration branch. Code written against an intermediate v0.2/v0.3 snapshot may
need these changes too.

| What changed | What to do |
| --- | --- |
| `ParameterInit` gained `Ones` and `Constant { value }` | Add arms to exhaustive matches. |
| Llama-family, Gemma, and gpt-oss configurations with `quantization_config.quant_method` equal to `fp8` are valid; every other method is refused by name, except `mxfp4` for gpt-oss | Update assertions on message text. |
| A Llama-family checkpoint with tied embeddings may store `lm_head.weight`, which was an unexpected tensor. The load fails with `CheckpointError::TensorEquivalenceMismatch` unless it equals the embedding byte for byte | No action. If you list `lm_head.weight` in `allow_unexpected`, it is ignored as before. |
| `intervention::PointInfo` gained `source` | Add `source: SourceAxes::None` to literals, or `SourceAxes::All` or `Keys` for a point over a fixed source, such as encoder tokens. `Point::custom` and `Point::with_source` set it for custom points. |
| `activation_points()` of every family that `AutoCausalLm` loads, except Muse Glimmer, always lists attention scores and patterns (before, only with eager attention), and `ForwardOptions::attentions` no longer fails without it | A tool that captures every listed point now keeps two `[batch, head, query, key]` tensors per layer. For long texts, skip the points whose axes contain `Axis::Key`. |
| The catalogs of composed models and of every family that `AutoCausalLm` loads, except Muse Glimmer, list more points: `residual.mid`, the divisors of the norms, the inputs and the output of every head, and `mlp.content` and `mlp.neurons` | A tool that captures every listed point now keeps a hidden state per head for each of `query_input`, `key_input`, `value_input`, and `head_output`. Leave out the points you do not need. |
| In staged passes of every family that `AutoCausalLm` loads, except Muse Glimmer, a point that an action reads is zero at padding, as in a complete pass, and stays zero after an edit | A hidden state that such a stage returns can be zero at padding too. Read valid tokens only. |
| In staged passes of Qwen3-MoE and Nemotron-H, an attention policy takes the place of the window in its block, as in every other family | Only configurations with `use_sliding_window: true` or `attention_window` are affected. To keep the window beside a policy, add it with `AttentionPolicy::with_allowed`. |
| In composed blocks with a norm after a branch, `attention.output`, `cross_attention.output`, and `mlp.output` are what the residual receives, after that norm (before, they were its input) | Gemma's points always were. Nothing changes for blocks without such norms. |
| In F16 and BF16 models, attention scores and patterns are F32, except with `AttentionPrecisionMode::EagerFp32Softmax` | Edits and replacements at these points must return F32. `AttentionPrecisionMode::matrix_dtype` tells the dtype. |
| GPT-2 and GPT-NeoX start with `AttentionPrecisionMode::BackendDefault` (before, with `EagerFp32Softmax`), and list attention scores and patterns in both modes | For the rounding of Transformers' eager attention, call `set_attention_precision(AttentionPrecisionMode::EagerFp32Softmax)`. |
| `feed_forward::mlp_hook_points` is removed | Call `activation_points(layer)` on the MLP. |
| GPT-2's `readout(residual)` and GPT-NeoX's `readout(normalized)` are replaced by `ModelWeights::readout()`, which every family has | Call `readout()?.logit_lens(residual)?`; GPT-NeoX's projection alone is `project(normalized)`. |
| GPT-2, GPT-NeoX, and composed models hold `normalization::LayerNorm` instead of Burn's | Build it with `normalization::LayerNormConfig`. Parameter names and saved records are unchanged. |
| `activation_points()` lists more points: the experts of every mixture-of-experts layer (`mlp.expert_ids`, `mlp.expert_neurons`, `mlp.expert_outputs`), all router points in every such family, and seven points below `attention.recurrence.` in every DeltaNet and Mamba-2 layer | A tool that captures every listed point now also keeps two `[batch, token, expert_slot, channel]` tensors per sparse layer. A tool that edits every listed point has to leave out those whose `PointInfo::is_read_only()` is true: `mlp.expert_ids` takes no edit. |
| `GroupedQueryAttention` has a method `activation_points(AttentionPoints)`, which hides the trait method of that name | Call `HiddenTransform::activation_points(&attention, layer)` where you list the points of a block mixer. |
| `mla::MultiLatentAttention` and `experiment::WidthAdapter` hold, and `Qwen3_5TextModel::independent_vocabulary_head` returns, `projection::Projection` instead of Burn's `Linear` | Convert with `.into()` and `into_linear()?`, and evaluate with `operations::linear`. |
| `ModularLayer::init` takes `Option<&CrossAttentionSpec>` | Pass `Some(&CrossAttentionSpec::new(heads, head_dim))` instead of `Some((heads, head_dim))`. |
| `MaskGeometry` gained a key-start field | Build it with `MaskGeometry::new(…)` and `with_key_start`. |
| GPT-NeoX `hidden_states` holds `L + 2` entries | Crate index `L + 1` is Transformers' index `L`. |
| Runtime hook failures are `Error::Intervention` | Match `Error::Intervention { point, reason, cause }`; registration mistakes remain `Error::Configuration`. |
| GPT-2/NeoX token, position, mask, and logits-selection errors are `Error::Shape` and their device mismatches `Error::BackendCapability`; modular staged position errors are `Error::Shape` | Update matches. |
| GPT-2 random initialization matches GPT-2 | Seeded random GPT-2 models differ; loaded checkpoints are unaffected. |
| `init_policy()` keeps LayerNorm parameters | Add `ParameterInit::Ones`/`Zeros` overrides to reset them. |
| Specs reject attention sinks combined with a soft cap | Use one of the two per attention block. |
| Fan-out transfer copies are independent parameters | Tie them explicitly in one owner if they must stay shared. |
| `AutoCausalConfig::model_type()` returns the primary type of an alias family (`llama` for `qwen3`) | Read `LoadedModel::source().model_type()` for the checkpoint's own type. |
| A GGUF file of DeepSeek-V3's kind (`deepseek2` with sigmoid scores and a selection bias) reports the `model_type` `deepseek_v3`, not `deepseek_v2` | Update matches on the reported type. |
| A `deepseek2` GGUF file with YaRN whose `rope.scaling.yarn_log_multiplier` is 0 is refused. It was read as if `mscale` and `mscale_all_dim` were both 0 | Load the original checkpoint. The converter drops `mscale`, so nothing in the file tells what the original computes. |
| A model with sigmoid scores and `noaux_tc` is held to the rules of `deepseek_v3`, whatever its `model_type`, and the experts of pruned groups score minus infinity instead of zero | See the [settings that are refused](ARCHITECTURE_COMPATIBILITY.md#deepseek-v3-settings-that-are-refused). Such a model can choose other experts if it has several groups; it then agrees with DeepSeek's own code. |
| Cache steps and read plans are bound to the state and lifecycle version that created them | Create a step after any reset, reorder, truncate, or transaction call, and build one read plan per group per step. |
| GPT-2 `load_checkpoint`, `Gpt2CheckpointContract::new`/`build_load_plan`, and `Gpt2CheckpointLayout::detect` return `Gpt2CheckpointLoadError`; `Gpt2LoadError` is only the `#[non_exhaustive]` per-tensor sink error | Match `Gpt2CheckpointLoadError::{Configuration, Checkpoint, Namespace, NonFloatParameter, Execution}`; use `execution_failure()` for the partial report. |
| GPT-NeoX `router_logits` and `auxiliary_losses` succeed with empty diagnostics; `attentions: true` is `Error::BackendCapability` (was `Error::Configuration`) | Update matches. |
| `GptNeoXModel` is removed | Use `GptNeoXForCausalLm`. |
| `GptNeoXConfig::rotary_pct` and `rotary_emb_base` are `Option<f64>`, and the struct gained `rope_parameters`, `original_max_position_embeddings`, `rope_theta`, and `partial_rotary_factor` | Write `rotary_pct: Some(0.5)` and end literals with `..Default::default()`. Read the values in use from `config.rope_config()?`. |
| GPT-NeoX applies nested `rope_parameters` or `rope_scaling` (they were ignored) and rejects a file whose rotary values contradict each other, including two mappings that differ | Correct the wrong value or remove the wrong mapping. A file that Transformers 5.0 to 5.4 saved twice can hold a wrong nested `partial_rotary_factor` of 0.25, and a 5.x file that 4.57 saved again holds 4.57's defaults in `rotary_pct` and `rotary_emb_base`; compare both with the original model's values. |
| `qwen3_moe::router_logits_point` and `router_weights_point` are deprecated | Use `Layer::router_logits()` and `Layer::router_weights()`, which name the same points for every mixture-of-experts family. |
| Packed Qwen3-MoE and Muse projections are F32 on Flex | Expect `DType::F32` for packed projections unless `packed_layout_is_exact::<B>()` holds. |
| `attend_bounded` with a multi-chunk policy on an autodiff backend evaluates one unbounded call with the same values instead of returning `Error::BackendCapability` | Size training memory for the full score plane; inference backends still chunk. |
| Gemma layout detection is typed: `GemmaCheckpointSource::detect` returns `CheckpointError::LanguageEmbeddingNotFound` or `AmbiguousLanguageEmbedding` (was a `String`), `GemmaForCausalLm::load_checkpoint` reports them as `GemmaCheckpointLoadError::Checkpoint` (the `Namespace` variant is removed), and automatic loading as `Error::CheckpointPlan` (was `Error::Checkpoint(String)`) | Match the typed variants; their `embeddings` field lists the candidate or present embedding names. |
| `Qwen3_5BackboneRecipe::load_pretrained` reports an ambiguous or missing language namespace as `Error::CheckpointPlan(CheckpointError::AmbiguousLanguageNamespace` or `LanguageNamespaceNotFound)` (was a configuration error at `qwen.recipe.source`), and its planning and execution failures are typed like automatic loading's | Update matches; pass `source` explicitly to choose a layout. |

## Standalone repository migration (September 2026)

On September 10, 2026, `crates/transformers` was extracted from the local
`hmm_compression` repository into `/Users/nover/repos/transformers`. The parent
checkout removes the crate entirely: no submodule, path dependency, or
compatibility symlink remains. The integration branch stays `codex/transformers`
(renamed `main` on September 12, 2026). No remote, registry publication, or
release tag is created by this migration.

### Preserved history and artifacts

The extraction filters every original local branch to `crates/transformers/`
and moves that subtree to the new repository root. Commit IDs necessarily
change because trees and parent IDs change. Authors, committers, dates, messages,
and each retained historical crate tree are preserved. Commits unrelated to
the crate may be pruned. The original HMM history is not rewritten; removal
is a normal new commit in that repository. All 431 source commits were retained,
including 16 reflog-only commits protected under
`refs/archive/transformers/<original-commit>`. The 100 local branches and stash
were extracted; 17 app-specific tree snapshots stay only in the original
repository and backup. The complete map verifies parent order as well as trees
and commit metadata. Old auxiliary HMM worktrees remain untouched; create new
worktrees from this standalone repository for future transformer development.

The `migration/` directory records the extraction tool/version, source cut,
verification results, and original-to-extracted commit/ref maps. The local
`.git/migration/hmm-compression-original.bundle` additionally preserves the
unfiltered original branches for reproducing Git-bound historical tools. That
backup is not tracked, packaged, or published. It contains the original
monorepo history, so review it before sharing. The extracted repository does
not depend on the original checkout, this bundle, or shared Git object storage
for ordinary development. `history-verification.json` describes the extracted
cut before the subsequent migration-only documentation commit; its paths are
the locations used during verification. The checked-in verifier can audit a
fresh extraction against an original source mirror at that cut.

The original working directory is moved intact. Its ignored `models` symlink
still points to `/Volumes/bag of holding/models`; downloaded weights are not
copied or removed. Its ignored `target/` build tree and external cache links
are retained. Cargo may rebuild path-sensitive artifacts at the new location.
Unrelated HMM edits remain in the original checkout.

### Current development commands

From the standalone repository root:

```sh
cargo fmt --manifest-path Cargo.toml --check
cargo test --manifest-path Cargo.toml --locked --offline
python3 scripts/check_release.py --gate source --offline
```

The manifest, registry dependencies, nested fuzz package, and coverage helper
package are already standalone. Consumer path dependencies must point at this
checkout, for example `../transformers` from a sibling project, and now name
the package `burn-transformers` ([Dependency](#dependency)). HMM itself has no
dependency on this crate.

### Historical reproduction

Acceptance JSON, producer hashes, embedded reference fixtures, and previously
qualified example sources remain byte-identical. Old absolute paths and commit
IDs in those records describe the original execution, not the current checkout.
The commit map translates historical source identity; it does not retroactively
qualify new executions or rewrite authenticated evidence. Some source comments
also retain historical commands; use README commands for current examples.

These five frozen producers derive the monorepo root from their original
directory depth and **must not be run directly from the flattened checkout**:

| Producer | Original producer commit |
| --- | --- |
| `scripts/generate_qwen35_08b_reference.py` | `06f39e77758a6eaf94b1583de60c531b94de872c` |
| `scripts/generate_qwen3_moe_reference.py` | Use the original commit recorded in the specific authenticated reference bundle. |
| `scripts/generate_qwen38_reference.py` | `b7aab93d8825f0b0458265fa11f5a2d68cb226bc` |
| `scripts/generate_flan_t5_small_reference.py` | `2dcf44c283dbc48377249b79c82f5483b912b2a7` |
| `scripts/generate_flan_t5_xxl_reference.py` | `163c9495b4a2f378edc1cd436cb3717aece81463` |

A wrong ancestor may itself be a Git repository and silently supply unrelated
provenance. These producers intentionally remain unchanged because their exact
bytes authenticate existing official-reference bundles. Ordinary tests and
reference consumers remain usable in the standalone checkout. Muse's Rust
acceptance harness now resolves either layout explicitly and still rejects
dirty or stale source.

To reproduce an old bundle, clone the unfiltered backup into a separate,
previously nonexistent directory and check out the original producer commit:

```sh
git clone /Users/nover/repos/transformers/.git/migration/hmm-compression-original.bundle \
  /private/tmp/transformers-original-layout
git -C /private/tmp/transformers-original-layout fetch \
  /Users/nover/repos/transformers/.git/migration/hmm-compression-original.bundle \
  'refs/archive/transformers/*:refs/archive/transformers/*'
git -C /private/tmp/transformers-original-layout switch --detach \
  06f39e77758a6eaf94b1583de60c531b94de872c
```

The example selects the original Qwen0.8B producer. For another bundle, select
its own authenticated original commit. Run its unchanged producer under
`crates/transformers/scripts/` from that original-layout checkout after
verifying HEAD, clean source, pinned source/helper hashes, Python package/wheel
identities, and checkpoint revision. Use a fresh external output directory;
never overwrite existing reference bundles. A source archive without Git, a
symlink to the flattened scripts, or substituted rewritten commit IDs does not
preserve this provenance contract.
