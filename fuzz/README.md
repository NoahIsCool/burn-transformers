# Bounded transformer fuzzing

This standalone development package follows the
[Rust Fuzz Book cargo-fuzz workflow](https://rust-fuzz.github.io/book/cargo-fuzz/tutorial.html).
It adds no dependencies or networking to the transformer library. Eighteen
libFuzzer entry points reuse the same harnesses as ordinary deterministic unit
tests. Each harness decodes its input with a *total* byte decoder (exhausted
input reads as zero), so every byte string is a valid case, and checks the
library against an independent oracle:

| Target | Exercised code and oracle | Per-input limits |
|---|---|---|
| `configuration` | Every registered family JSON parser (the six Llama-family `model_type`s, Gemma 2 and 3, gpt-oss, GPT-2, GPT-NeoX, Qwen3.5, Qwen3-MoE, DeepSeek-V2 and V3, Muse Glimmer, Nemotron-H, T5), the legacy `Infinity` lexer and Transformers 5 `__float__` tags, normalized serialization round trips, every accepted layer and routed-expert count within the shared `MAX_LAYERS`/`MAX_EXPERTS` bounds, modular decoder/seq2seq validation | 4 KiB input; counts are not filtered, so absurd values must be rejected quickly; no model initialization |
| `index_artifacts` | Raw shard indexes, traversal paths, duplicate keys, raw SafeTensors envelopes and headers; successful inventory bounds and containment | Two fixed-name temporary files; 4 KiB headers, 8 KiB indexes, four shards, 64 tensors, rank eight |
| `safetensors_headers` | *Generated* SafeTensors headers with every dtype (including `F4`, `F6_*`, `F8_E8M0` and MXFP4-style `*_blocks`/`*_scales` pairs), overflow-boundary shapes, perturbed offsets, metadata, padding and length prefixes, plus shard indexes with dropped, phantom, moved, duplicated, unsafe and aliased entries and odd `total_size` spellings; an independent byte-accounting oracle predicts every accept/reject decision and inventoried field, and the official `safetensors` 0.7 parser must accept every accepted file | One shard of at most four tensors (64 KiB data) or three shards; tight and generous limits |
| `fp8_matrices` | A *generated* checkpoint with one or two `F8_E4M3` matrices, the scales of their blocks in every usable dtype and under both published names, an ordinary vector, one or two files with a declared total size, any statement of `weight_block_size` for the whole model or in its `text_config`, five dtype policies, a transposition or a split, and at most one planted defect, through discovery, planning, and execution; an `f64` decoder, written from the definition of the format, predicts every refusal, and otherwise every parameter bit for bit, the reads, and the report | Matrices of at most 8 by 8 codes; three temporary files |
| `dictionary_files` | One damaged file (replaced, overwritten, or cut off) in the complete folder of any of the 25 golden sparse dictionaries (SAELens, Gemma Scope archives, Gemma Scope 2, `sparsify`, Llama Scope, circuit-tracer): an error, or a dictionary that evaluates with the promised shapes; undamaged folders reproduce their PyTorch reference outputs | Up to seven temporary files of at most 4 KiB; the header, index, shard, tensor, and rank limits of the other targets; sixteen features; one evaluation |
| `gguf_headers` | GGUF headers: raw bytes behind a valid magic, and *written* files with entries of every type, lists, tensors of all 37 ggml types, and custom alignments, of which up to three numbers become a neighbor or a boundary value, bytes change, or the end is cut off or extended; an independent parser with 128-bit arithmetic predicts every accept/reject decision and everything that an accepted file contains, under tight and generous limits | Four entries and four tensors (16 KiB payload each); no payload is read |
| `gguf_imports` | Damaged copies of the converter's fixtures (`tests/fixtures/gguf_models`: a tiny model of every supported architecture; `gguf_tokenizers`: a vocabulary of every supported kind) through `AutoCausalLm::load_local` and `LocalTokenizer::from_gguf`: dropped, replaced, exchanged, and foreign metadata entries and tensors; no panics, undamaged files load, a loaded model has used every tensor of its file and computes logits, a tokenizer returns only existing tokens and decodes them | Three damages per file; models of at most a few layers and 41 KB, three tokens |
| `masks_positions` | Valid-mask to excluded-mask polarity, broadcast axes, fully masked rows, shape rejection and ragged absolute positions against scalar formulas | Flex CPU; batch ≤4, heads ≤4, query/key lengths ≤16; integer offsets include `usize::MAX` |
| `attention_connectivity` | Global, causal, sliding-window and chunked-local exclusion masks with padded batches and absolute key starts against a scalar position oracle; exact sliding-window key ranges; grouped-query attention under the mask (both precision modes, native KV heads, backend `is_causal`) against an `f64` softmax | Flex CPU; batch ≤3, heads ≤3, query/key lengths ≤8, head width ≤3 |
| `cache_transactions` | Advance, reset, reorder, truncate, mark, commit, rollback and stale marks against an independent length state machine; ring writes and staged commits against modulo indexing; then the tensor decode state (full, ring, mirrored, latent and recurrent groups and an optional MTP bank with its own cursor; batched and per-row step write sets; write-ahead published, abandoned or invalidated; ragged speculative commits with MTP prefixes drawn independently of the main prefix; reorder, truncate, `truncate_mtp`, reset) against per-bank token-history oracles that compare every key and value of per-row and batched reads | Length machine: batch ≤4, capacity ≤32, at most 128 operations (one per four input bytes), no physical cache. Tensor state: rows ≤3, capacity ≤12, 1–2 layers, 1–2 heads/channels, at most 64 operations (one per six input bytes, so long sequences need `-len_control=0`) |
| `decode_state_files` | `TensorDecodeState::read_from` on valid saved states, on states of another geometry, and on files damaged by up to eight byte or JSON edits (with or without a repaired header length) or replaced by raw input: no panics, a rejected file leaves the receiving state byte for byte unchanged, and every accepted file is valid for the official `safetensors` 0.7 parser, belongs to the receiver's geometry, and saves to a file that loads again | Rows ≤3, capacity ≤8, one attention group (full, ring, mirrored; key/value or latent) and an optional recurrent group; in memory, no files |
| `generation` | Every `GenerationConfig` rule (warpers, penalties, `min_new_tokens`, special and stop IDs, `logit_bias`, float controls representable in F32) for raw JSON and decoded configurations, bit-exact JSON round trips, and EOS/stop/length precedence with `min_new_tokens` against a scalar token tracker | Vocabulary ≤32, batch ≤4, output length ≤32, four stops of length ≤4, 128 pushes |
| `logits_processing` | `LogitsProcessor` with `TokenHistory`: ragged and out-of-vocabulary rows, prompt boundaries, bias, EOS suppression, no-repeat n-grams, repetition/presence/frequency penalties, temperature, top-k (ties kept), top-p and min-p against an `f64` oracle; rebuilt, recorded, stateless and legacy masked histories must agree bit for bit; every valid configuration, including `f32`-boundary controls, keeps logits finite or `-inf` and selection defined | Vocabulary ≤8, batch ≤3, rows ≤6 tokens |
| `rope_parameters` | Flat and per-layer-type `rope_parameters` (every algorithm and key, legacy `type`, boundary values, raw JSON) through the shared RoPE translator under arbitrary family contexts: contextual errors, finite `f32` frequencies, angles at the largest integer position, and amplitudes for every accepted configuration, `Ignore ⊇ Reject`, finite softmax multipliers, bit-exact round trips, layer-type validation | Head width and context from fixed tables |
| `chat_templates` | Untrusted Jinja templates (Hugging Face idioms, sandbox escapes, raw bytes, huge repetition, padding and doubling counts, every construct nested up to 2,047 times, values nested in loops, blocks, loops, macros, and captures inside each other with `loop(...)`, `break`, `caller`, and stores in them) and messages through `LocalTokenizer::render_chat` on a word-level fixture: no panics, contextual errors for every documented precondition (all six shadowed message fields, all fifteen reserved variables), determinism with a pinned clock, unnamed template selection against Hugging Face's `get_chat_template` rule, five template storage forms (including `chat_template.jinja` plus `additional_chat_templates/tool_use.jinja` replacing a decoy in `tokenizer_config.json`) with an exact loaded-templates oracle (Python universal newlines), `encode_chat` consistency, and time, output, and native-stack bounds | 24 fragments, three messages; 2 s and 64 MiB per render on a thread with 1 MiB of stack |
| `modular_specs` | Typed modular `DecoderSpec`/`Seq2SeqSpec` with every mixer, feed-forward (clamped SwiGLU routed experts included), routing, position, connectivity and normalization option and the stack's embedding scale and final logit cap: validation totality, JSON round trips, construction exactly for valid specs without documented capability gaps, finite logits, and prefill+decode parity with the stateless forward | Width ≤16, two layers, vocabulary ≤16, four tokens |
| `peft_adapters` | PEFT adapter folders built from a description (ranks, numerators, pattern exceptions, targets, adapted layers, wrapped stacked experts, four dtypes) and broken in at most one of nine ways: the harness predicts acceptance, every factor entry, rank, scale and the coverage report, and every accepted set must survive `save_peft`; also raw option files and raw tensor names | At most eight modules of widths ≤4, ranks ≤4 and three experts; one or two temporary folders of two files; no model initialization |
| `experiment_interfaces` | Semantic-axis selection, activation-mask broadcasting, parameter-transfer ties and failure atomicity, stable categorical losses against scalar oracles | 4 KiB input; tensor extents ≤4, at most four parameter owners, five classes; no model initialization |

Accepted invalid input is not automatically a bug: the harness asserts the
documented invariants and allows contextual validation errors. It never catches
panics from production code. Optimized campaigns retain debug assertions and
overflow checks. The independent fuzz-package lockfile is committed to
reproduce the dependency graph. No GPU work, checkpoint downloads or random
giant model allocations occur.

## Open findings

None. A finding the harnesses must avoid asserting while its fix is open gets a
minimized reproducer as an `#[ignore]`d unit test that fails until the fix
lands (run them with `cargo test --manifest-path fuzz/Cargo.toml --lib --
--ignored`), and a tolerance in the harness that the fix removes;
[CAMPAIGNS.md](CAMPAIGNS.md) records how each was found. Today the harnesses
tolerate nothing beyond contextual validation errors: they require the absence
of panics and every documented invariant.

One difference is pinned rather than ignored: `render_chat` rejects an unknown
template name, while Hugging Face renders the name itself as template source
(`get_chat_template` falls through to treating `chat_template` as Jinja).
Rejection is the safer contract; the tokenization module documentation now
lists it among the deliberate differences, and
`chat_templates::tests::documented_preconditions_are_rejected` checks it.

## Fixed findings

Each fixed finding keeps its reproducer, now an ordinary (not ignored) unit
test, and a focused regression test in the owning library module.

| ID | Reproducer | Fix |
|---|---|---|
| CFG-COUNT-1 | `configuration::tests::{absurd_counts_are_rejected_by_every_family_that_reads_them, committed_seeds_replay_and_cover_every_family}` | Found by review, not by a campaign: the harness skipped every input with a layer count above 128, which hid that the Llama, gpt-oss, Qwen3.5, and Muse validators panicked (`capacity overflow`) at `usize::MAX` and that other families accepted counts their contracts then listed without bound. Every family now checks the shared `MAX_LAYERS`/`MAX_EXPERTS` bounds before allocating, and no accepted contract exceeds the ten-million-tensor `MAX_CHECKPOINT_TENSORS` limit (`MAX_LAYERS` is sized for the densest per-layer contract; per-expert layouts check their exact inventory), and the harness asserts the bounds on every accepted configuration instead of filtering; one over-bound seed per family is committed |
| GEN-F32-1..4 | `logits_processing::tests::{finite_additive_penalties_never_produce_nan, positive_repetition_penalty_never_produces_nan, constrained_tokens_stay_negative_infinity_under_any_valid_bias, positive_temperature_never_produces_nan}` | `GenerationConfig::validate` checks float controls in F32, the processing precision (divisors round to normal positive values, additive controls to finite ones; F16/BF16 logits are checked in their own dtype), and processing saturates overflow so logits stay finite or `-inf` |
| CHAT-1..3 | `chat_templates::tests::{huge_string_repetition_fails_contextually, rendered_prompts_are_bounded, concatenated_sequences_finish_quickly}` | The renderer rewrites `+`, `~`, `*`, slices, and `*`/`**` call arguments into bounded filters, bounds every print, the size-controlled builtins, and the rendered prompt, charges every builtin, function, and Python method that copies its input (so the budget also bounds what a template keeps alive), materializes sequences within an item limit, and renders under `catch_unwind` (see the `chat_template` module documentation for the guarantees and the remaining gaps) |
| ROPE-SOFTMAX-1 | `rope_parameters::tests::translated_softmax_corrections_are_finite` | The softmax multiplier `m^2`, not only `m`, must be a normal positive `f32` |
| ROPE-F32-1/2 | `rope_parameters::tests::{accepted_bases_have_finite_frequencies, accepted_long_rope_factors_have_finite_frequencies}` | Bases must be at least one, LongRoPE factors must round to at least `2^-64` (`LongRopeScaling::MIN_FACTOR`), and RoPE amplitudes must be normal positive `f32` values, which keeps every `f32` frequency, and every angle at any integer position, finite (a review showed that the earlier floor, `f32::MIN_POSITIVE`, kept frequencies finite but overflowed angles from position 4 on) |
| ROPE-PARSE-1 | `rope_parameters::tests::arrays_are_not_rope_parameters` | `RopeParameters` deserializes only from a JSON object |
| CHAT-5 | `namespace_cycles_do_not_outlive_the_render` (in the library's chat-template sandbox tests) | Found while investigating a campaign's peak RSS: a template could leak memory across renders through namespace reference cycles (`{% set ns.me = ns %}`); every namespace's reference-holding attributes are now cleared when the render ends, grouped by name so the clearing costs only what the render built (`namespace_cleanup_costs_only_what_the_render_built`; the first version cleared every name on every namespace, which a review showed could take seconds and gigabytes) |
| CHAT-6 | `limits_follow_the_context_size` (same module) | Also from that investigation: the 16 MiB prompt floor let a template make `encode_chat` use about 2 GB (the tokenizer keeps over 100 bytes of state per prompt byte); the floor is now 1 MiB plus four times the context |
| CHAT-4 | `chat_templates::tests::tools_select_the_tool_use_template` | `select_template` (now `src/tokenization/catalog.rs`) chooses the explicit name, then `tool_use` when `tools` is given (and not JSON null), then `default`, then the sole template, as Transformers 5.2's `get_chat_template` does; library regressions `tokenization::tests::unnamed_renders_select_tool_use_when_tools_are_given` and `tokenization::catalog::tests::selection_follows_get_chat_template_exhaustively` |
| CHAT-7 | `divisibleby_never_panics` (same module) | Found by the library's typed differential property, not by a campaign: MiniJinja's `divisibleby` test computes `a % 0` unchecked and panics; a checked replacement reports Jinja2's `ZeroDivisionError` |
| CHAT-8 | `chat_templates::tests::{nested_constructs_never_overflow_the_stack, nested_value_fragments_never_overflow_the_stack}` | Found by review, not by a campaign: templates of 58 bytes to a few kilobytes aborted the process by a stack overflow, through syntax that MiniJinja's parser counts too generously (parentheses in an unoptimized build) or not at all (keyword arguments, `elif`, assignment targets, dropped chains), and through values nested in a loop. The guard now weighs every path through a template's syntax in bytes of stack, finds the places where a value could nest without a bound, and checks the values there (see the `chat_template` module documentation) |
| CHAT-9 | `repeated_format_conversions_are_bounded` (in the library's chat-template sandbox tests) | Found while proving the reader of `format` conversions: only each width was bounded, so `('%(a)1000000d' * 200)\|format({'a': 1})` built 200 MB. Every conversion is now formatted on its own and counted before the next |
| CHAT-10 | `long_chains_and_deep_nests_take_linear_time` (in the library's keyword-argument tests) | Found while proving the keyword-argument rewrite, which ran before any limit and read every value to its end: 160,000 nested values (320 KB) took 98 seconds. The rewrite now reads a tag once |
| CHAT-11 | `repeating_an_empty_sequence_takes_no_time_per_count` (in the library's chat-template sandbox tests) | Found by the extended harness's own tests: repeating an empty list spent one step per repetition, which no limit counted, so `[] * 100000000` took 7 seconds in an unoptimized build and `[] * 9223372036854775807` never ended. An empty list is now repeated in no time |
| CHAT-12 | `chat_templates::tests::engine_panics_never_happen` | Found by the first campaign of the extended harness: MiniJinja's lexer adds one to a 16-bit column to report a mistake, which panics after 65,535 characters in a line in a build with overflow checks. The guard now reports the mistakes of a template with such a line (library regression `mistakes_in_long_lines_are_refused`) |
| CHAT-13 | the same test | Found by a sweep over every operation with empty and huge operands: `''[::-1]` read past the end of the text in every build, and `range` overflowed for a negative step and extreme bounds in a build with overflow checks. The renderer caught both, but a build whose panics abort cannot. The sandbox now selects and counts with verified arithmetic (library regressions `characters_are_selected_like_minijinjas` and `ranges_are_counted_without_overflow`) |
| CHAT-14 | `chat_templates::tests::{misplaced_jumps_and_values_never_overflow_the_stack, nested_statements_never_overflow_the_stack}` | Found by a review of the fix for CHAT-8: templates of 142 and 160 bytes still overflowed the stack. The guard had followed what a template says, but MiniJinja ran something else: `loop(...)` in a `{% block %}` jumps to the loop's position in the block's own instructions, there a store behind the loop. More ways past the checks turned up while the cause was fixed (operands that an `else` part or `{% do %}` leaves behind, `caller`, functions under another name, macros inside macros, and MiniJinja's own printing). The guard now refuses jumps and declarations that MiniJinja would not run as written, and checks a template at every place if it holds a construct whose values the guard does not follow (library regressions `loops_are_repeated_from_their_own_body_only`, `recursive_loops_have_no_else_part`, `values_that_escaped_the_flows_are_checked_or_refused`, and the properties `accepted_programs_run_as_written` and `checked_programs_hold_checked_values`) |
| CHAT-15 | `chat_templates::tests::engine_panics_never_happen` | Found while reading MiniJinja for CHAT-14: `loop.cycle()` divides by its number of arguments, and `break` inside `with` in a macro leaves variables behind that the end of the macro does not expect. The guard refuses both (library regressions `cycle_needs_an_argument` and `loops_are_left_from_their_own_body_only`) |
| CHAT-16 | `printing_builtins_are_bounded` (in the library's chat-template sandbox tests) | Found while reading the sandbox for CHAT-14: the names of attributes and tests that `select`, `reject`, `selectattr`, `rejectattr`, and `groupby` take, and the message of `raise_exception`, were printed without a limit if they were no strings. They are now printed within the render's budget |
| TOPP-TIE-1 | `logits_processing::tests::{top_p_ranks_by_logit_like_hugging_face, campaign_top_p_near_ties_may_split}` | `filter_top_p` sorts the logits and takes softmax and cumulative mass over the sorted row, as Hugging Face's `TopPLogitsWarper` does, so a logit one ulp above a kept one is never dropped (library regression `generation::tests::top_p_ranks_near_tied_logits_by_logit`); the top-set check and the `tests/generation_properties.rs` mode property no longer allow near-tie slack |

The fixes removed the corresponding tolerances: the `f32` and frequency
envelopes, the `|mscale_all_dim| <= 1e100` bound, and the small growth counts of
the chat-template fragments. With `serde_json`'s `float_roundtrip` feature
enabled by the runtime crate (and so in this package), JSON round trips are
compared bit for bit instead of within a relative `1e-14`.

## Running

From the repository root, install the development tool and run the deterministic
oracles first. Each harness also runs a few hundred pseudo-random inputs from a
fixed linear congruential generator, its committed seeds, and boundary inputs:

```sh
cargo install cargo-fuzz --version 0.13.2 --locked
cargo test --manifest-path fuzz/Cargo.toml --lib
cargo clippy --manifest-path fuzz/Cargo.toml --lib --tests -- -D warnings
```

Use an installed nightly toolchain with `rust-src`. Check at least 20 GiB of
local free space before building. If that preflight fails, select a sufficiently
large target directory with `--target-dir`; do not delete unrelated build data.
Create a writable corpus directory, and supply the committed seeds as a second,
read-only corpus. For example:

```sh
mkdir -p fuzz/corpus/configuration
cargo +nightly fuzz run configuration \
  fuzz/corpus/configuration fuzz/seeds/configuration -- \
  -runs=10000 -max_len=4096 -timeout=10 -rss_limit_mb=2048
```

On macOS 27 the nightly AddressSanitizer runtime deadlocks at startup; add
`-s none` (`cargo +nightly fuzz run -s none ...`) to build without a sanitizer.
The harness's own assertions, Rust's bounds and overflow checks, and libFuzzer's
timeout and RSS limits still apply. Flex parallelizes with rayon; set
`RAYON_NUM_THREADS=1` when running several campaigns side by side.

Repeat with every target in the table. Keep campaigns bounded by `-runs` or
`-max_total_time`; omitted limits run indefinitely. To keep a long campaign
running past known open findings, add `-fork=1 -ignore_crashes=1
-ignore_timeouts=1 -ignore_ooms=1`; every failure is still written to the
artifact directory. Seeds remain committed; generated corpora, sanitizer builds,
crash artifacts and coverage profiles are ignored. Reproduce a crash with
`cargo +nightly fuzz run TARGET fuzz/artifacts/TARGET/crash-HASH`, minimize it with
`cargo +nightly fuzz tmin TARGET PATH`, fix the underlying invariant, and retain a
small regression fixture or deterministic unit test before resuming.

These campaigns cover parser, metadata, host/Flex, and tiny-model invariants.
They do not replace full-model reference parity, accelerator tests, loader
payload mapping tests or numerical-quality acceptance. Finite smoke campaigns
are evidence of executed inputs, not proof that every reachable branch is
covered. Algebraic properties that relate several calls (row independence,
penalty monotonicity, padding invariance, RoPE shape equivalence) live in the
proptest suites `tests/generation_properties.rs`, `tests/rope_properties.rs` and
`tests/connectivity_properties.rs`.

Bounded campaign results and limitations are recorded in
[CAMPAIGNS.md](CAMPAIGNS.md). This development package is intentionally outside
the runtime crate's Cargo-package allowlist; use the repository checkout to fuzz.
