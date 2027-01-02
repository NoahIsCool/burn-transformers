# Verus proofs of runtime code

The crate proves selected pure functions **in place**: the specification is
attached to the function that ships in `src/`, and Verus checks that exact
body. There is no separately maintained model to keep in sync, and the
production crate gains no dependency.

## How it works

Verus compiles its input with `--cfg verus_keep_ghost`. Ordinary `cargo`,
`rustc`, `rustfmt`, Clippy, and rust-analyzer never set that configuration,
so every proof attribute, ghost block, and lemma below disappears from
normal builds. `src/division.rs`, abridged, shows the shape of a verified
source file:

```rust
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the exact rounded-up quotient `⌈dividend / divisor⌉` for `divisor > 0`.
pub open spec fn ceiling(dividend: int, divisor: int) -> int {
    if dividend % divisor == 0 { dividend / divisor } else { dividend / divisor + 1 }
}

/// `⌈n / d⌉` is the least `q` with `n <= q · d`; it never exceeds `n` and is positive for `n > 0`.
pub proof fn lemma_ceiling_bounds(dividend: int, divisor: int)
    requires
        dividend >= 0,
        divisor >= 1,
    ensures
        dividend <= ceiling(dividend, divisor) * divisor,
        ceiling(dividend, divisor) * divisor < dividend + divisor,
        0 <= ceiling(dividend, divisor) <= dividend,
        // ...
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(dividend, divisor);
    // ... `assert(...) by (nonlinear_arith) requires ...;` steps
}

} // verus!

/// Returns `⌈value / divisor⌉` without forming the overflow-prone `value + divisor - 1`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(quotient =>
    requires
        divisor > 0,
    ensures
        quotient == ceiling(value as int, divisor as int),
        value <= quotient * divisor,
        quotient * divisor < value + divisor,
        quotient == 0 || (quotient - 1) * divisor < value,
        value > 0 ==> quotient > 0,
        quotient <= value,
))]
pub(crate) const fn ceil_div_u64(value: u64, divisor: u64) -> u64 {
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_ceiling_bounds(value as int, divisor as int);
    }
    // `div_ceil` has no Verus specification; `is_multiple_of` has one.
    value / divisor + if value.is_multiple_of(divisor) { 0 } else { 1 }
}
```

The proofs are written with five constructs:

- **`verus_verify`** marks an item for verification: a function, method,
  constant, struct, or enum. Types returned by or passed to a verified
  function, and constants it reads, also need it.
- **`verus_spec(result => requires … ensures …)`** states a function's
  contract on the shipped body. Loop invariants use the same attribute on a
  `while` statement:
  `#[cfg_attr(verus_keep_ghost, verus_spec(invariant …, decreases …))]`.
- **`proof! { … }`** blocks, under `#[cfg(verus_keep_ghost)]`, hold ghost
  steps inside an executable body: lemma calls, `assert(…)`, and
  `assert(…) by (nonlinear_arith)`, `by (bit_vector)`, or
  `by (compute_only)` for facts the default solver needs help with.
  **`proof_decl!`** declares ghost variables there, such as a snapshot of
  mutable state before a loop (`let ghost before = flags@;`).
- **`verus! { … }`** blocks, under `#[cfg(verus_keep_ghost)]`, define the
  `spec fn` vocabulary that contracts are written in (reference formulas
  such as `spec_bucket` or `lexer_state`) and the `proof fn` lemmas that
  bodies call.
- **`#[cfg(any(test, verus_keep_ghost))]`** keeps an executable reference
  function out of every non-test build, debug or release: only `cargo test`
  and Verus compile it, so Verus proves it and unit tests compare the
  production path against it (`transposed_offset` in
  `src/checkpoint/mxfp4.rs`, `displacement_slot` in
  `src/models/custom/plan.rs`).

Rules that follow from Verus's semantics:

- Crate items without `verus_verify` are outside the proof: Verus ignores
  them, and verified code cannot call them; standard-library calls need a
  `vstd` specification. Keep verified cores free of floating point, I/O, and
  allocator-dependent behavior; put such work in thin unverified wrappers
  around a verified core. The same holds for Burn tensors, except in
  functions that only move elements, such as splitting heads: those can be
  proved from [what the proofs assume about Burn](#what-the-proofs-assume-about-burn).
- Verus checks every machine-integer operation for overflow and underflow
  and every slice index for bounds, so a verified body is also a proof that
  its arithmetic and indexing never panic.
- `usize::from(bool)`, iterator adaptors, `div_ceil`, `is_ascii_*`,
  `RangeInclusive::contains`, and some other standard helpers have no Verus
  specification. Prefer `if`, index `while` loops, explicit comparisons, and
  `min`/`max`; the affected Clippy lints are allowed locally with a comment
  saying why. `is_multiple_of` does have one (`n.is_multiple_of(d)` is
  `n % d == 0`, and `n == 0` for `d == 0`), so verified bodies use it, as
  the `ceil_div_u64` excerpt above does.
- Loop invariants are attributes on `while` statements, which needs
  `#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]` at the
  harness root. Only the Verus compiler sees it; ordinary builds are
  unaffected.
- Verus compiles verified bodies with an older edition, so they cannot use
  let-chains. Associated functions without a `self` receiver cannot carry
  `verus_spec`; make the verified core a free function and call it (for
  example `empty_ledger` behind `LengthLedger::new`).
- Quantifiers over one sequence at a time (`forall|i| … a[i] …`) verify more
  reliably than quantifiers relating several sequences; state cross-sequence
  facts through a spec function of one index, and prefer explicit
  `#[trigger]` annotations to automatic trigger selection.

## Harnesses

Each `verus/*.rs` file other than this guide is an independent Verus crate
root for one area. It includes the real source files with
`#[path = "../src/…"]` attributes; when an included file refers to another
by its crate path (`crate::division`, `crate::models::shared::plan`), the
harness includes or re-exports the module under that path. Areas therefore
verify independently and can be extended in parallel. Six sources are
shared and re-verified by every harness that includes them:
`src/division.rs` (`checkpoint.rs`, `perf.rs`, `gpt_oss.rs`, `mixers.rs`),
`src/generation/bookkeeping.rs` (`generation.rs`, `models.rs`),
`src/models/config/plan.rs` (`config.rs`, `deepseek_muse.rs`),
`src/models/shared/plan.rs` (`models.rs`, `nemotron.rs`, `llama.rs`),
`src/models/shared/decoder_plan.rs` (`models.rs`, `llama.rs`, `gemma.rs`,
`gpt_oss.rs`), and `src/models/shared/block_plan.rs` (`models.rs`,
`qwen.rs`). Each harness's
module documentation lists its verified functions, their postconditions,
and what remains covered only by Rust tests.

The 27 harnesses include 148 distinct source files, which are exactly the
files under `src/` that contain Verus-only code (`verus_keep_ghost`). The
counts are the "verified" totals that Verus reports for each harness of this
source tree with the release recorded below: **3,529 verified, 0 errors**.
`scripts/check_release.py --gate verus` fails when a harness reports a
different count, so update this table with the proofs.

| Harness | Verified sources | Verified | What the proofs establish |
| --- | --- | ---: | --- |
| `attention.rs` | `src/attention/{geometry,grouping,plan,rules,widths}.rs`, `src/attention/connectivity/links.rs`, `src/attention/execution/schedule.rs`, `src/feed_forward/widths.rs` | 149 | Operand and projected-layer shape validators accept exactly the documented shapes and name the first failed check; grouped-query head groups are exact and folding `[b, H, rows, x]` to `[b, G, g·rows, x]` is a bijection that keeps every flat index; differential attention reads each head's reference value pair; every connectivity rule shows a query exactly the documented interval of keys, causal rules never expose a later token, also not between the valid tokens of a padded row, and masks of a cached step and of a full pass agree on every shared link; the comparison that a mask evaluates hides exactly those links within the checked integer range; query chunks have an exact peak size, respect both limits, are the largest admitted, and evaluate every row exactly once; sliding-window key ranges are exactly the union of their rows' visible keys; reduced window and chunk rules exclude exactly the absolute rule's links; projection widths are exact or rejected in check order. |
| `cache.rs` | `src/cache/{config,lengths,retention,ring,rows}.rs`, `src/cache/transaction/lifecycle.rs`, `src/cache/tensor/{plan,recurrent/plan,kv/plan}.rs`, `src/cache/tensor/kv/batch/{layout,slots}.rs`, `src/cache/tensor/state/step/coverage.rs`, `src/cache/tensor/{focus,row_copy}.rs` | 304 | Every ring write, mirror, and read uses slot `p mod capacity`, and writes keep exactly the newest `min(n, capacity)` tokens; the length ledger keeps `committed <= working <= capacity` across advance, begin, commit, rollback, truncate, reorder, and reset, rejecting exactly rule violations with the first offending row; in a model that carries out these plans, each ring holds its row's accepted tokens after every sequence of accepted steps, so a read returns the newest of them in order and never a rejected proposal, a truncated token, or a token of another row; a mark ends only the transaction that issued it; rewind predicates are sound and complete; row runs are ordered, disjoint, as long as possible, and cover exactly the rows with new tokens; allocation counts, KV read/write segments, batched layouts, slot tables, snapshot indices, and step coverage are exact, so an accepted step writes every active row exactly once; a narrowed focus never leaves its allocation and maps the visible rows in order; a copied row holds exactly the first `n` tokens of its source, for every pair of storage modes and windows, and zeros elsewhere, or the copy is refused because the source ring has overwritten a needed token; a prefix reported as reusable can always be copied. |
| `checkpoint.rs` | `src/division.rs`, `src/checkpoint/{fp8,layout,lexical}.rs`, `src/checkpoint/{accounting/index_total,budget/offer,dtype/scalar,hazard/range,namespace/sightings}.rs`, `src/checkpoint/mapping/{aliases,buffers,ledger}.rs`, `src/checkpoint/runtime/{permutation,rounding,schedule,convert/pairs,transform/checks}.rs`, `src/checkpoint/quantization/{counts,packing,staging}.rs`, `src/checkpoint/quantization/burnpack/{inventory,reads,spool,totals}.rs`, `src/checkpoint/quantization/{config/grid,load/overlay}.rs`, `src/checkpoint/quantization/manifest/{records,source}.rs` | 553 | Shape products and storage sizes are exact or rejected on overflow; accepted SafeTensors byte intervals tile the data section exactly (sound and complete); slice, section, and concatenation blocks stay in bounds, and the blocks of an accepted concatenation's sources hold every target element exactly once; a dtype pair has a conversion exactly for equal whole-byte dtypes and castable floats, with their scalar widths; narrowing a finite double to BF16 or F16 returns the nearest pattern, ties to even; an FP8 matrix, its grid of scales, and a block size are accepted exactly when they belong together, with the first broken rule reported, the product of every number code and finite scale is the exact one rounded once to F32, a scale is accepted exactly when all its products are finite, and the rows of one thread and the chunks of all threads hold every weight's own product exactly once, or the first NaN code is reported; untrusted paths cannot climb out of their directory; the language layout, the source budget, and dtype range hazards are decided exactly; alias chains terminate and reach their owner, each target is claimed at most once, and execution groups partition the plan; the planned staging of an operation is exactly the most that it holds, FP8 decoding included, and read counters and staging peaks are exact; Q4/Q8 packing then reading is the identity; group, packed, and scale counts tile each payload, and the counts and layout of a manifest entry are accepted exactly when they are those of its shape; an artifact is accepted only if it stores exactly the tensors of its manifest; a payload is committed only if the staging file grew by exactly its length, and committed payloads tile the file without overlap; staging budgets never wrap and do not depend on the order of an inventory. |
| `config.rs` | `src/models/config/{plan,geometry,rope/rules}.rs`, `src/architecture/spec/choices.rs` | 113 | A decoder's declared extents are accepted exactly when all are positive, the depth and expert count are in range, and the query heads form equal groups, with the first fault reported; embedding and feed-forward matrices are accepted exactly when their element counts fit `usize`, so every accepted token reads one row inside the table; multimodal RoPE sections, grouped-head divisibility, token-ID fields, and the trained RoPE context are accepted exactly under their rules, with faults in check order; the legacy `Infinity` lexer lists exactly the token starts outside JSON strings (sound and complete), increasing and at least eight bytes apart; layer and expert counts are accepted exactly in `1..=maximum`, a zero reported first; the per-expert MoE checkpoint inventory is exact, or `None` exactly on `usize` overflow, and is accepted exactly when its true length is within the tensor limit; serialized RoPE parameters are accepted exactly under their 24 rules, with the first violated one reported, and then rotate an even width of at least two channels that fits the head, with multimodal sections and LongRoPE tables to match; the translator finds the first stated RoPE field that nothing reads, and what sets YaRN's amplitude and rounding; the attention options of a modular specification are accepted exactly under four rules, with the first violated one reported, so that a full-width norm has a norm, a SiLU gate exists, and learned sinks meet no soft cap; only the legacy score scale depends on the position encoding, and the matrices of a recurrent mixer are accepted exactly when the element counts of its widest projection and of its convolution, which bound the others, fit `usize`. |
| `custom.rs` | `src/models/custom/plan.rs` | 44 | The clamped T5 displacement table has radius `min(max_distance, C - 1)`; its device index lies in the table and slot-to-displacement inverts it; a row append gives valid column `c` slot `L + rank(c)`, filling `L..L + n` in order; batch appends report the first policy error in order; the write window is the tightest one, and each written cell gathers the unique column of its rank. |
| `deepseek_muse.rs` | `src/models/config/plan.rs`, `src/models/deepseek_v2/plan.rs`, `src/models/muse_glimmer/schedule.rs`, `src/models/{deepseek_v2,muse_glimmer}/checkpoint/inventory.rs` | 104 | The DeepSeek sparse-layer rule and count, eligible experts, and latent-cache byte accounting are exact; the lower bound that a decode state keeps on the edited slots of a row holds after every appended pass and every removal of tokens, and it is given up only when none of them is left; both checkpoint contracts list exactly the tensors of every layer schedule, expert count, bias, and tie, in order and without repetition, and DeepSeek's length formula equals the length of its list or reports overflow; Muse's backward-counted global layers number exactly `⌈n / 4⌉`, cache slots are dense, ring chunk key slices contain every visible key within `H + W - 1 + rows` keys, and for query chunks of any size each query lies in exactly one chunk, whose key slice holds every key it sees. Both families' batched-row plans are the shared block plan of `models.rs`. |
| `experiment.rs` | `src/intervention/{selection,block,window,slots,records,progress}.rs`, `src/experiment/{bounds,precedence}.rs`, `src/architecture/constraints.rs` | 215 | An action reads and writes exactly the elements it selects, always in bounds, and each pass of a generation applies exactly its share of a selection or of a donor; the parts of a capture are joined in order with zeros exactly where no pass computed anything; padding never moves an edit to another token; every cached token keeps the column it was read from, and a pass that does not continue the recorded cache is refused; passes never overlap, one counts only when it served every action it owed something, and results exist only when every pass counts; position, label, broadcast, and staged-block bounds are exact and overflow-free, and staged ranges run every block once in order; each pairwise-reduction level reads every column exactly once and the reduction takes `⌈log₂ w⌉` levels; the last matching override wins; architecture constraints are decided exactly in precedence order. |
| `gemma.rs` | `src/models/shared/decoder_plan.rs`, `src/models/gemma/{plan,architecture/rules}.rs` | 49 | A layer schedule is derived exactly from a complete `layer_types` list or the variant's period, with the first fault reported; the first unsupported or unread directive is reported, and without one at most one RoPE source and a positive period remain; the default local/global schedule equals `(l + 1) mod p != 0` for every period and has exactly `⌊L / p⌋` global layers; each kind of layer reads the RoPE mapping that the variant's rule gives it, forms that the reference would not read are refused, and global layers read every accepted mapping that can differ from default RoPE, or their own entry of one mapping per layer type; every layer's rotary set holds its own layer type's configuration; namespace detection selects exactly a unique namespace; checkpoint extents are exact. |
| `generation.rs` | `src/generation/{bookkeeping,layout,ngram,random}.rs`, `src/generation/seq2seq/beams.rs`, `src/generation/speculative/cycle.rs` | 154 | Stop matching and finish precedence; prefill chunking and row spans; each beam row continues exactly the parent of its hypothesis inside the same source, so caches that follow these plans hold every live hypothesis's tokens through a whole search and its encoder rows stay the right ones, and a full candidate frontier fills every beam; beam-search configurations, cache sizes, and encoder shapes are accepted exactly under their rules; position and cache-capacity preflights; speculative accepted-prefix arithmetic; a greedy speculative generation publishes exactly the tokens of greedy decoding for every drafter and any number of cycles; prompt-lookup drafting at the largest matching n-gram size; scatter layouts that keep every entry in its row's segment; the no-repeat constraint bans exactly the tokens whose n-gram already occurs; SplitMix64 draws that are injective in the counter and fall into equal buckets. |
| `gpt_oss.rs` | `src/division.rs`, `src/checkpoint/mxfp4.rs`, `src/models/shared/decoder_plan.rs`, `src/models/gpt_oss/{plan,architecture/rules}.rs` | 227 | MXFP4 shape validation is sound and complete, with exactly one error class per violated rule; block, scale, and value counts are `16·E·R·G`, `E·R·G`, and `E·R·32G`; offsets are in bounds; the decode table index is a bijection with `(scale, code)`; each decoded value's binary64 bits are exact; the thread partition covers every unit exactly once with at most the planned threads, and every unit owns a contiguous output slice whose value slots are written once; the decode table holds an encoder's answer to each exact value at the entry of its pair; the loop of one thread stores, for every row and column of its units, the table entry of the block's scale and the column's nibble, and the decoded chunks form the transposed tensor; a layer schedule is derived exactly when `layer_types` names a known kind for every layer, the window is not zero, and every sliding layer has one, with the first fault reported, the default schedule is accepted with every positive window, and the cache stores every layer with its own window; cache slots and interleaved `gate_up` offsets (a bijection) are exact. |
| `integration.rs` | `src/models/auto/defaults.rs`, `src/models/custom/mamba2_geometry.rs` | 14 | Hugging Face's sampling `top_k` (explicit zero disables it, otherwise `min(k or 50, vocabulary)` in `1..=vocabulary`); the clamped `min_new_tokens`; canonical EOS and padding ID lists that are exactly the distinct in-vocabulary IDs, sorted, with balanced recursion; Mamba-2 head grouping exists exactly when the group size divides the heads. |
| `llama.rs` | `src/models/shared/{decoder_plan,plan}.rs`, `src/models/llama/{plan,architecture/rules}.rs`, `src/models/config/defaults.rs` | 150 | A layer schedule is derived exactly when no rule is violated, with the first fault reported; each layer rotates and slides exactly as the explicit lists or the variant's default rule say, all sliding layers share one positive window, and the decode cache accepts every such schedule at every capacity; projection biases follow the reference, and exactly the serialized flags that contradict it are refused; reference defaults apply exactly to absent keys, and derived heads divide evenly and fit the residual width; ring assignment, dense cache-group slots (an order-preserving bijection), and group numbering; used rotary sets and the tightest cached-context limit; batched-step plans whose slices or gathers place every valid column at its slot, with exact cache positions and restoring gathers. |
| `loaders.rs` | `src/models/gpt_neox/load/packed.rs`, `src/models/{qwen3_5,qwen3_moe,deepseek_v2,muse_glimmer,nemotron_h,t5}/checkpoint/dimensions.rs`, `src/models/qwen3_5/checkpoint/mtp.rs`, `src/models/auto/load/report.rs` | 61 | GPT-NeoX's packed query/key/value split is a bijection onto the payload and its staging peak is exact; every family's checkpoint widths are exact or name the first term that overflows, in each contract's checking order; the Qwen3.5 MTP inventory and the automatic generation-default reports are exact. |
| `mixers.rs` | `src/division.rs`, `src/delta_net/plan.rs`, `src/mamba2/plan.rs` | 130 | DeltaNet chunk plans cover the tokens with less than one chunk of padding, balanced blocks and doubling-inverse levels tile their extents, widths and channel slices are exact, and the recurrence choice equals its cost comparison; Mamba-2 widths, slices, groups, padding flags, history and window columns, and scan blocks are exact, and the mode partition with its restore permutation is a two-sided inverse. |
| `mla.rs` | `src/mla/geometry.rs` | 23 | Multi-head latent attention extents are checked in field order; every projection width is exact and validation succeeds exactly when every width and matrix size fits `usize`; suffix key bounds are exactly each row's causal prefix; visibility metadata, projected components, and bias broadcasts are accepted exactly under their shapes. |
| `models.rs` | `src/models/shared/{plan,load_audit,block_plan,decoder_plan}.rs`, `src/models/shared/checks/{readback,layout}.rs`, `src/models/shared/input/policy.rs`, `src/models/shared/logits/columns.rs`, `src/models/shared/{speculation,staging}.rs`, `src/generation/bookkeeping.rs` | 200 | The layout rules and the fused value checks of an input each report their first violated rule in the documented order, and every readback handle has its own slots; position numbering and logits requests choose tensor programs that compute exactly the documented positions and columns; the host decisions of a speculative cycle report the first violated rule of its request, ask about the drafts in order and about none twice, emit no token twice and skip none, and keep exactly the emitted tokens but the last in both caches (the accepted-prefix arithmetic is re-verified here); a staged stack marks exactly the layers whose attention is overridden and refuses an override that misses it; padded-row compaction and scatter plans restore the rectangular layout; host row planning returns exactly the specified outcome with errors in precedence order; logits selections, implicit cached positions, rotary extents, value ranges, and per-row cache appends are exact and bounded; the ragged-row block plan shared by DeepSeek-V2, Muse, and Qwen3.5 has exact batched-row gathers and scatters, attained block and key extents, and nondecreasing key limits that cover every causal prefix; the dense decoders' cache-group numbering, step context, and checkpoint extents are exact; load-audit payload totals and equivalence reads are exact or report overflow. |
| `moe.rs` | `src/moe/{assignment,geometry}.rs` | 57 | The expert counting sort is a stable bijection that partitions every routed assignment by expert; dispatch blocks are maximal runs of whole experts that partition the experts; row slices, signed indices, and routed-ID flattening are exact; expert-bank, router, and group-limited routing geometry is accepted exactly. |
| `nemotron.rs` | `src/models/shared/plan.rs`, `src/models/nemotron_h/model/{plan,cycle}.rs`, `src/models/nemotron_h/routing.rs` | 137 | Compact-batch gather, scatter, pack, unpack, and last-token maps equal their equations; padded query slots keep every row's keys visible; the Mamba-2 path choice, transactional staging policy, shifted MTP cursor, one-pass verification length, per-kind cache slots, speculative append bounds, and group-limited routing are exact (the shared plan is re-verified here). |
| `perf.rs` | `src/division.rs`, `src/checkpoint/runtime/tiles.rs`, `src/checkpoint/quantization/hash_workers.rs` | 41 | The tiled transpose's bands are whole blocks that cover every column exactly once, never outnumber the planned threads, and never exceed the matrix; in a model of the copy's loops over bands, blocks, and tiles, every source scalar is read exactly once and written to its transposed position, for any thread count; ceiling division is exact without overflow; the provenance hash worker count is a power of two that divides the buffer budget, whose shares sum exactly to it. |
| `position.rs` | `src/position/{index_plan,t5,ids,rope,rope_scaling}.rs`, `src/position/tensor/flex/rows.rs` | 69 | MRoPE axis selection gives each section that fits the interleaving exactly its frequency count; T5 displacement tables and lookup indices are exact and in bounds; T5 buckets equal the reference formula, are monotone in distance, and one anchor row holds the bucket of every pair at any query offset; batched position IDs are exact; RoPE dimension, scaling-width, and LongRoPE table checks accept exactly their rules; exactly the contexts up to the cached-context limit use the trained frequencies, so keys cached within it stay valid; the Flex rotary kernel reads exactly the strided elements and pairs channels as `rotate_half`. |
| `qwen.rs` | `src/models/shared/block_plan.rs`, `src/models/qwen3_5/plan.rs`, `src/models/qwen3_5/checkpoint/inventory.rs`, `src/models/qwen3_5/recipe/sources.rs`, `src/models/qwen3_moe/plan.rs` | 112 | The hybrid DeltaNet/attention schedule has exactly `⌊L / interval⌋` full-attention layers; per-family cache slots are dense; the compact right-padded row plan, slot validity, and slot positions are exact; MTP cursors after truncation and speculative-cycle preflights are exact; the Qwen3.5 checkpoint contract lists exactly the tensors of every layer schedule, bias, tie, and MTP depth, in order and without repetition, with `mtp.` entries exactly for a loaded stage; an edited backbone reuses distinct, existing checkpoint layers or names the first block that does not; the Qwen3-MoE sparse-layer predicate is exact. |
| `robustness.rs` | `src/tokenization/chat_template/limits.rs` | 19 | Every sandbox limit is its formula or saturates; the render budget's counter never exceeds its budget or wraps; the text allowance accepts exactly the reservations that succeed; repetition sizes, copy charges, replacement and indentation bounds, the bounded-buffer write check, and cleanup fuel are exact. |
| `serving.rs` | `src/serving/plan.rs` | 55 | The split of a step's rows into model calls covers exactly the work, feeds an idle row only alongside single tokens, and has the lowest cost of all such splits; a prompt chunk never leaves a single token behind, and every prompt ends; a new request gets the row and the longest reusable prefix that the documented order prefers, in a free row, and waits exactly when no row is free; each exchange that gathers the running rows saves one, and no exchange could save more; the last point at which a prompt may pause is found exactly. |
| `t5_gpt.rs` | `src/models/t5/model/packing.rs`, `src/models/t5/buckets.rs`, `src/models/t5/checkpoint/inventory.rs`, `src/models/t5/model/recipe/range_bias.rs`, `src/models/t5/model/block/topology.rs`, `src/models/t5/generation/tokens.rs`, `src/models/gpt2/extents.rs`, `src/models/gpt_neox/widths.rs` | 101 | Batched T5 compaction and scatter gathers equal their formulas and stay in bounds; every block slot's causal visibility and bias position are exact; `groups_preserved` characterizes the beam reorders that may leave encoder state in place; the T5 checkpoint contract lists exactly the tensors of both stacks, in order and without repetition, with one relative-position table per nonempty stack; the plan of a staged encoder range lists the bias of each needed owner once; a block runs only as a whole encoder or decoder block; configured token IDs convert without loss; bucket geometry, relative-bias owners, GPT-2 extents, and GPT-NeoX widths are exact. |
| `tensors.rs` | `src/layout.rs` | 77 | Given the contracts in `verus/assumed/burn.rs`: reading a block returns exactly the selected elements, and writing one replaces exactly those; reshaping, or adding a dimension anywhere, keeps the row-major order, and never asks Burn for a reshape that its CubeCL backends compute wrongly, for the result or for its gradient; channel `h · w + c` lands at head `h`, channel `c`, and joining the heads undoes the split; query head `h` reads shared head `⌊h / n⌋`. |
| `tokenization.rs` | `src/tokenization/{calendar,layout,vocabulary}.rs`, `src/tokenization/pycompat/decimal.rs`, `src/tokenization/chat_template/{formats,keywords,scan}.rs`, `src/tokenization/chat_template/guard/{blocks,calls,depth,flow,lexer}.rs`, `src/tokenization/chat_template/sandbox/slices.rs` | 352 | Truncation budgets, padding splits, masks, and row-major flattening are exact; calendar fields equal Python's `datetime` for years 1-9999; special-token IDs reconcile exactly; the integer core of Python's `round` is exact; the chat-template tag scanner equals a reference model of MiniJinja's lexer, and the guard lexer's tokenization is the body's unique one; the guard accepts a syntax tree exactly when its heaviest path fits the stack limit, end tags release exactly what their statements added, and `loop(...)`, `break`, and `continue` are accepted exactly where they reach the body of a loop past nothing that MiniJinja would leave open; the ends of conditional keyword values and the fields of a printf format are found exactly; no run of a template's value flows, at any depth of macro calls, nests a value deeper than the solved bound; a slice of a slice selects what slicing twice does, and a falling range holds exactly the numbers above its end. |
| `transfer.rs` | `src/transfer/plan.rs` | 19 | Target resolution follows the documented rule precedence; target ties are accepted exactly when consistent; the fan-out check names the smallest path reaching two tie classes; class leaders identify entries exactly by class. |

## Rules for proof code

Proof code must not trust anything Verus has not checked, with
[one exception](#what-the-proofs-assume-about-burn). The `verus_harness`
integration test rejects these constructs in harnesses and in every included
source file:

| Rejected | Why |
| --- | --- |
| `admit(`, `assume(`, `assume_specification`, `assume_termination`, `external_body` | Assume a fact, a contract, or termination without proof. `--no-cheating` rejects these too. |
| `exec_allows_no_decreases_clause` | Lets an executable loop or recursion skip its termination proof, so a body that never returns satisfies any postcondition. `--no-cheating` accepts it. |
| `verifier::external`, `verifier(external)`, and `external` as any argument of `verus_verify(...)` | Removes an item, contract included, from verification without a diagnostic. `--no-cheating` accepts it, so even a false `ensures` under `verus_verify(external)` produces no error. |
| `external_fn_specification`, `external_type_specification`, `external_trait_specification`, `external_trait_extension` | Trust a hand-written contract for code Verus never checks. |
| `inline_air_stmt` | Injects unchecked solver input. |

Verification also runs with `--no-cheating`, which rejects the first row's
constructs in the prover itself.

A contract can verify and still be too weak, so specifications are
checked by mutation testing. Introduce a deliberate defect into a scratch
copy of a verified body (a swapped branch, an index shifted by one, two
checks in the other order, a constant result), verify the copy through a
scratch harness whose `#[path]` points at it, and confirm that Verus
rejects it. A mutant that verifies exposes a missing postcondition, and
the contract is strengthened until the mutant fails: for example, a guard
lexer that accepted `1.5.2` as one float once verified, so the number
contract now states the literal's shape, and `stacked_layout` now states
that `rows * columns` fits `usize`. Mutants never enter the repository; the
committed harnesses include only the real sources.

## What the proofs assume about Burn

Burn's kernels run on many devices, in unsafe or generated code, so Verus
cannot check them. Code that calls them can only be proved from assumptions,
and all of these stand in [`assumed/burn.rs`](assumed/burn.rs): contracts,
without a proof, of the operations `dims`, `reshape`, `swap_dims`, `slice`,
`slice_assign`, and `expand`, and two terms that describe a tensor, its extents
and its element at an index. They say where elements go. They say nothing about
rounding, data types, or devices. About gradients they say one thing: `reshape`
is only called where its backward pass keeps the order of the elements too. Only
`tensors.rs` uses them.

Three checks keep them honest:

- `scripts/verus_assumptions.py` proves the harness from that file. It then
  repeats the run with `--no-cheating`, which must reject exactly the
  assumptions in that file, and all of them. So the prover itself lists what is
  assumed, and neither the harness nor the crate's sources can add to it.
- `tests/burn_contracts.rs` checks every contract against Burn itself, element
  by element, on random shapes, arguments, and memory layouts. The ordinary
  suite does so on Flex. Builds with the feature `metal`, `cuda`, or `rocm` do
  so on that backend.
- The `verus_harness` test allows `external_body` in that one file and nowhere
  else.

A contract covers only the calls that the proofs need. That is how a defect
came to light: Burn 0.21's CubeCL backends return other elements when a view
that ends in an extent of one, such as one column of a matrix, gains a
dimension anywhere but in front. The contract of `reshape` excludes this case,
so a function that can run into it does not verify. It also excludes the opposite
case, a reshape that removes dimensions and ends in an extent of one: the
backward pass adds those dimensions again, to a gradient that can be a view.
`layout::reshape` and `layout::insert_axis` are right for every tensor and for
its gradient.

The contracts do not hold on CubeCL's CPU backend, which the crate uses for
tests only: Burn 0.21 copies some reshaped views wrongly there
([upstream report 15](../docs/upstream/15-cubecl-cpu-reshape-copy.md)).

To use another operation of Burn in a proof, state its contract in
`assumed/burn.rs`, as narrow as the proof allows, and add its test to
`tests/burn_contracts.rs`.

## Running

Verus releases pin their own Rust toolchain and ship Z3. With the release
recorded below installed and its toolchain present (`rustup toolchain
install 1.98.1-aarch64-apple-darwin --profile minimal`), run every harness
from the repository root:

```sh
for harness in verus/*.rs; do
  case "$harness" in
    verus/tensors.rs) python3 scripts/verus_assumptions.py --verus "$VERUS" "$harness" ;;
    *) "$VERUS" --crate-type lib --no-cheating --triggers-mode silent "$harness" ;;
  esac || exit 1
done
```

`VERUS` is the `verus` binary from the release archive. Each harness prints
one `verification results:: N verified, 0 errors` line, and `tensors.rs` also
prints one line per assumption about Burn. Verification
performs no Cargo build, downloads nothing, and writes no target directory.
The whole loop takes 35 to 55 seconds on an Apple M3 Max, depending on
concurrent load; a single harness can be run alone while working on its
area.

The release gate runs the same loop and records the evidence:

```sh
VERUS=/path/to/verus python3 scripts/check_release.py --gate verus
```

It checks that `$VERUS` is the pinned release, runs every harness as above,
requires each harness's `N verified, 0 errors` to match the table above, and
writes the per-harness counts, the total, the assumptions about Burn, and the
SHA-256 of every harness, included source, and assumption file to `verus.json`
in its evidence directory. CI runs this gate on every push and pull request that changes
`src/`, `verus/`, or the gate itself.

Without Verus installed, `cargo test --locked --test verus_harness` still
checks the harness structure: every harness begins with module
documentation and includes existing sources, no harness or included source
uses an escape hatch, every source file with Verus-only code is included by
some harness, and the table above, its totals, and the counts quoted in the
top-level documents agree with the harness files.

| Item | Version |
| --- | --- |
| Verus | `0.2026.10.04.426d8b0` (`release/0.2026.10.04.426d8b0`, arm64 macOS) |
| Rust used by Verus | `1.98.1-aarch64-apple-darwin` |
| Z3 | `4.16.0` (bundled) |

## What is and is not proved

Each harness documents its verified functions, their postconditions, and
the runtime behavior that remains covered only by tests. A proof covers
the integer and indexing logic of the annotated body for all admissible
inputs. It does not cover Burn tensor kernels, floating-point numerics,
allocation failure, or unannotated callers; those remain the
responsibility of the Rust test suite. The proofs in `tensors.rs` hold as far
as [the assumptions about Burn](#what-the-proofs-assume-about-burn) do. Where a proof states that a
function equals a reference formula or model (a Python `datetime` helper,
MiniJinja's lexer, a Transformers schedule), the correspondence between
that model and the external implementation is checked by the Rust tests,
not by Verus.
