//! Batched cached prefill and decode: one model pass over the whole batch per call.
//!
//! # Cache layout
//!
//! Keys and values live in at most two native-KV groups of one
//! [`TensorDecodeState`], laid out `[batch, K, time, h]`:
//!
//! * a **full** group (time = capacity) for `full_attention` layers, and for
//!   sliding layers whose window `W` is at least the capacity (such a window
//!   can never exclude a key);
//! * a **ring** group (time = `W`) for sliding layers with `W` below the
//!   capacity: gpt-oss-20b's twelve 128-token sliding layers then hold 128
//!   keys each instead of the whole context.
//!
//! Layers are numbered inside their group by the verified `cache_slots`.
//!
//! # One step
//!
//! [`prefill`](crate::CausalLanguageModel::prefill) and
//! [`decode`](crate::CausalLanguageModel::decode) validate the call with one
//! device-to-host read (`prepare_stateful_rows`), lay the batch out as one
//! right-padded `[batch, N]` block with the shared [`CompactCall`] (row `b`'s
//! `n_b` new tokens in slots `0..n_b` at cache positions `L_b + i`), then run
//! every block once over the whole block. Attention runs over [`CachedKeys`],
//! whose module explains how a step stores, reads, and masks keys. The learned
//! sinks keep every row, even a padding slot's, a finite softmax. The routed
//! experts of every block dispatch all rows' tokens together.
//!
//! After the vocabulary projection succeeds, the step is published
//! atomically: lengths advance and ring writes land, or nothing changes. A
//! failure leaves the committed state untouched (write-ahead slots beyond
//! the lengths are unreachable).
//!
//! Hooks see the points of the stateless pass. Tokens are addressed by the
//! caller's columns and attention keys by cache position. Actions run before
//! the step is published, so a failing one leaves the state as it was. An
//! edited key or value is what the cache stores.
//!
//! # Clean tails
//!
//! Invalid keys in a full-storage read are the slots at or beyond each row's
//! end. The state tracks whether every such slot holds zero (a *clean
//! tail*): true after allocation and `reset` (which zero every tensor),
//! preserved by published steps (they fill exactly the slots they commit),
//! by `reorder` (rows move with their lengths), and by truncation to zero.
//! Truncating a row to a shorter non-zero length, or a step that fails after
//! writing ahead, leaves bytes beyond the row's end (possibly non-finite, an
//! overflowed F16 draft, say), so the flag clears and full layers zero
//! invalid values before attending (`0 · NaN` would poison the row). While
//! tails are clean that masked copy of every full layer's values (one
//! `[batch, K, T, h]` select per layer and step) is skipped: on Flex, a
//! ragged 8-row decode over about 1000 cached keys (width 256, four layers)
//! took 7.5–8.1 ms per step instead of 11.8–12.9 ms. The flag does not cover
//! rings, whose slots keep dropped tokens after a truncation too, so ring
//! layers always zero invalid values.
//!
//! # Rows without tokens
//!
//! Prefill rejects rows without valid tokens; decode accepts them as no-ops
//! with exact zero outputs. Speculative transactions are not supported
//! (ring groups have no staging); roll back with
//! [`truncate`](crate::DecodeState::truncate) instead, ring groups only
//! within their window.
//!
//! # Positions
//!
//! Cache positions are valid-token ordinals continued from `L_b`, so padding
//! never consumes a position. Implicit rotary positions equal them; explicit
//! `position_ids` rotate instead, while masks always use cache positions (as
//! the reference uses `cache_position` for masks and `position_ids` for
//! RoPE). gpt-oss's YaRN frequencies do not depend on the context, so the
//! cache can grow to the model's full context.

use core::num::NonZeroUsize;
use std::path::Path;

use burn::tensor::{DType, backend::Backend};

use crate::{
    CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput, Error, ForwardOptions, Result,
    architecture::{DecodeState as ArchitectureDecodeState, HookedCausalLanguageModel},
    attention::AttentionConnectivity,
    cache::{
        CacheConfig, KvCacheStorage, NativeKvCacheSpec, RowCopy, TensorCacheError,
        TensorDecodeState, TensorStepWrites,
    },
    intervention::Hooks,
    models::{
        llama::model::graph::attention_patterns,
        qwen3_5::model::batch::ensure_cacheable_rotary_context,
        shared::{
            EmptyRows, StatefulContract, StatefulRows,
            cached_keys::{
                CacheGroup, CacheLayout, CacheSlot, CachedKeys, CompactCall, pass_layout,
            },
            decoder_plan::{cache_slots, group_indices, truncation_leaves_bytes, widest_context},
            ensure_same_device,
            patterns::{reject_nested_attentions, with_attention_patterns},
            prepare_stateful_rows,
            session::forward_session_operations,
            validate_logits_selection,
        },
    },
};

use super::super::{GptOssArchitecture, GptOssConfig, plan::ring_assignment};
use super::{GptOssForCausalLm, INPUT_NAMES};

/// Owner named when an input lives on another device than the cache.
const DECODE_STATE: &str = "gpt-oss decode state";

// Cache layout.

/// Plans the cache groups of `architecture` for `capacity` tokens stored in `dtype`.
///
/// The ring assignment, slot numbering, and group indices are the
/// Verus-verified `ring_assignment`, `cache_slots`, and `group_indices`.
fn cache_layout(
    architecture: &GptOssArchitecture,
    capacity: usize,
    dtype: DType,
) -> Result<CacheLayout> {
    let sliding: Vec<bool> = architecture
        .layers
        .iter()
        .map(|layer| *layer != AttentionConnectivity::Global)
        .collect();
    let assignment = ring_assignment(&sliding, architecture.sliding_window(), capacity);
    let numbering = cache_slots(&assignment.in_ring);
    let groups = group_indices(numbering.full_layers, numbering.ring_layers);
    let spec = |layers, storage| {
        NativeKvCacheSpec::new(
            layers,
            architecture.key_value_heads,
            architecture.head_dim,
            storage,
            dtype,
        )
    };
    let full = groups
        .full
        .map(|index| {
            spec(numbering.full_layers, KvCacheStorage::Full).map(|spec| CacheGroup {
                index,
                spec,
                window: None,
            })
        })
        .transpose()?;
    let ring = match (NonZeroUsize::new(assignment.window), groups.ring) {
        (Some(window), Some(index)) => Some(CacheGroup {
            index,
            spec: spec(numbering.ring_layers, KvCacheStorage::SlidingRing)?
                .with_sliding_window(window),
            window: Some(window),
        }),
        _ => None,
    };
    let slot = |(&ring, &slot)| {
        if ring {
            CacheSlot::Ring(slot)
        } else {
            CacheSlot::Full(slot)
        }
    };
    let slots = assignment.in_ring.iter().zip(&numbering.slots);
    Ok(CacheLayout {
        slots: slots.map(slot).collect(),
        full,
        ring,
    })
}

// The decode state.

/// External KV state of a gpt-oss model: full storage plus a sliding ring.
#[derive(Debug)]
pub struct GptOssDecodeState<B: Backend> {
    /// Cache tensors and per-row committed lengths.
    tensors: TensorDecodeState<B>,
    /// Group assignment the tensors were allocated for.
    layout: CacheLayout,
    /// Whether every full-storage slot at or beyond a row's length is zero.
    clean_tail: bool,
}

impl<B: Backend> GptOssDecodeState<B> {
    /// Allocates the cache groups of `model` for `batch_size` rows.
    fn new(
        model: &GptOssForCausalLm<B>,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self> {
        let architecture = model.architecture();
        let capacity = config.capacity();
        if capacity > architecture.max_position_embeddings || capacity > i32::MAX as usize {
            return Err(Error::configuration(
                "gpt_oss.decode_state.capacity",
                format!(
                    "{capacity} exceeds max_position_embeddings {} or Burn's portable i32 index range",
                    architecture.max_position_embeddings
                ),
            ));
        }
        let layout = cache_layout(architecture, capacity, model.model.activation_dtype())?;
        let tensors = layout.allocate(config, batch_size, device)?;
        Ok(Self {
            tensors,
            layout,
            clean_tail: true,
        })
    }

    /// Borrows the generic cache state for diagnostics and lifecycle integration.
    #[must_use]
    pub const fn tensor_state(&self) -> &TensorDecodeState<B> {
        &self.tensors
    }

    /// Returns how many layers live in the sliding ring rather than full storage.
    #[must_use]
    pub fn ring_layers(&self) -> usize {
        self.layout
            .slots
            .iter()
            .filter(|slot| matches!(slot, CacheSlot::Ring(_)))
            .count()
    }

    /// Checks that this state was allocated for `model` and is unchanged.
    fn validate_for(&self, model: &GptOssForCausalLm<B>) -> Result<()> {
        let expected = cache_layout(
            model.architecture(),
            self.tensors.capacity(),
            model.model.activation_dtype(),
        )?;
        if expected != self.layout || !expected.is_held_by(&self.tensors) {
            return Err(Error::Cache(
                "gpt-oss decode state was allocated for a different model".into(),
            ));
        }
        Ok(())
    }
}

impl<B: Backend> ArchitectureDecodeState<B> for GptOssDecodeState<B> {
    /// Returns the number of rows.
    fn batch_size(&self) -> usize {
        self.tensors.batch_size()
    }

    /// Returns the logical capacity per row.
    fn capacity(&self) -> usize {
        self.tensors.capacity()
    }

    /// Returns each row's committed token count.
    fn lengths(&self) -> &[usize] {
        self.tensors.lengths()
    }

    /// Clears every row and zeroes every cache group, restoring clean tails.
    fn reset(&mut self) -> Result<()> {
        self.tensors.reset()?;
        self.clean_tail = true;
        Ok(())
    }

    /// Reorders or duplicates rows across every group atomically.
    fn reorder(&mut self, indices: &[usize]) -> Result<()> {
        self.tensors.reorder(indices).map_err(Into::into)
    }

    /// Rolls rows back to shorter lengths (the ring group only within its window).
    ///
    /// A row shortened to a non-zero length keeps its later bytes beyond the
    /// new end, so tails are no longer known to be clean.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        let leaves_bytes = truncation_leaves_bytes(self.tensors.lengths(), lengths);
        self.tensors.truncate(lengths)?;
        self.clean_tail &= !leaves_bytes;
        Ok(())
    }

    /// Returns the device holding the cache.
    fn device(&self) -> &B::Device {
        self.tensors.device()
    }

    /// Returns an independent state that shares its cache tensors until either side writes.
    fn fork(&self) -> Result<Self> {
        Ok(Self {
            tensors: self.tensors.fork()?,
            layout: self.layout.clone(),
            clean_tail: self.clean_tail,
        })
    }

    /// Replaces rows by rows, or prompt prefixes of rows, of another state of this model.
    ///
    /// The capacities may differ: every decoder layer is copied from the group
    /// that holds it in `source` to the group that holds it here. Copies zero
    /// the slots they leave, so a clean tail stays clean whatever the source's
    /// tail holds.
    fn copy_rows(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()> {
        let layers = self.layout.fed_by(&source.layout)?;
        self.tensors
            .copy_rows_paired(&source.tensors, &layers, copies)
            .map_err(Into::into)
    }

    /// Returns `true`: a step evaluates the formulas of the prompt path on the same caches.
    fn decode_matches_prefill(&self) -> bool {
        true
    }

    /// Restores a state saved from the same model identity and geometry.
    ///
    /// Loading starts from zeroed groups, so every tail is clean afterwards.
    fn load(&mut self, path: &Path, identity: &str) -> Result<()> {
        self.tensors.load(path, identity)?;
        self.clean_tail = true;
        Ok(())
    }

    forward_session_operations!(tensors);
}

// The cached forward pass.

/// A stateful call: prefill rejects empty rows, decode accepts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Prompt processing.
    Prefill,
    /// Continuation tokens; fully masked rows are finished sequences.
    Decode,
}

impl<B: Backend> GptOssForCausalLm<B> {
    /// Runs one batched step of `input` against `state` and publishes it.
    ///
    /// `options.attentions` captures every layer's probabilities over the cache
    /// positions of the longest row. A layer in the ring shows zeros at the
    /// positions that its window has left behind.
    fn forward_cached(
        &self,
        input: CausalLmInput<B>,
        state: &mut GptOssDecodeState<B>,
        options: &ForwardOptions,
        phase: Phase,
    ) -> Result<CausalLmOutput<B>> {
        let rows = self.check_call(&input, state, options, phase)?;
        if !options.attentions || rows.is_inactive() {
            return self.append_rows(&input, &rows, state, options, &mut Hooks::new());
        }
        let patterns = attention_patterns(self.model.layers.len());
        with_attention_patterns(patterns, options, |options, hooks| {
            self.append_rows(&input, &rows, state, options, hooks)
        })
    }

    /// Runs [`Self::forward_cached`] inside a pass of `hooks`.
    ///
    /// The pass belongs to the sequence that `hooks` is processing, if any, and is a scope
    /// of its own otherwise. A call in which no row has a token computes nothing: its
    /// columns count as skipped.
    fn forward_cached_with_hooks(
        &self,
        input: CausalLmInput<B>,
        state: &mut GptOssDecodeState<B>,
        options: &ForwardOptions,
        phase: Phase,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        hooks.discard_results();
        reject_nested_attentions(options)?;
        let rows = self.check_call(&input, state, options, phase)?;
        self.append_rows(&input, &rows, state, options, hooks)
    }

    /// Validates one call against the model, the state, and the options.
    fn check_call(
        &self,
        input: &CausalLmInput<B>,
        state: &GptOssDecodeState<B>,
        options: &ForwardOptions,
        phase: Phase,
    ) -> Result<StatefulRows> {
        state.validate_for(self)?;
        if state.tensors.has_active_transaction() {
            return Err(TensorCacheError::TransactionActive {
                operation: "run ordinary gpt-oss prefill/decode",
            }
            .into());
        }
        let rows = self.prepare_rows(input, state, phase)?;
        validate_logits_selection(&options.logits, rows.sequence)?;
        ensure_cacheable_rotary_context(
            self.architecture().rope,
            evaluated_context(&rows),
            "gpt-oss",
        )?;
        Ok(rows)
    }

    /// Appends validated rows to the cache in one hook pass and publishes the step.
    fn append_rows(
        &self,
        input: &CausalLmInput<B>,
        rows: &StatefulRows,
        state: &mut GptOssDecodeState<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let lengths = state.tensors.lengths().to_vec();
        if rows.is_inactive() {
            hooks.skip_columns(rows.sequence)?;
            let longest = lengths.into_iter().max().unwrap_or(0);
            let requested = self.requested(options);
            let tokens = input.token_mask.as_ref();
            let stack = self.model.stack();
            return stack.inactive_output(rows, longest, options, requested, |routers| {
                self.auxiliary_loss(routers, tokens)
            });
        }
        let device = state.tensors.device().clone();
        let clean_tail = state.clean_tail;
        let (output, writes) = hooks.run_pass(
            || self.activation_points(),
            || pass_layout(rows, &lengths, &device),
            |hooks| self.run_step(input, rows, state, options, hooks),
        )?;
        state.tensors.publish_step(writes)?;
        // A published step fills exactly the slots that it commits.
        state.clean_tail = clean_tail;
        Ok(output)
    }

    /// Computes one step, returning its output and the writes to publish.
    ///
    /// From the first write until publication a failure abandons bytes behind the rows'
    /// tokens, so the state's tails count as unclean when this returns.
    fn run_step(
        &self,
        input: &CausalLmInput<B>,
        rows: &StatefulRows,
        state: &mut GptOssDecodeState<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(CausalLmOutput<B>, TensorStepWrites<B>)> {
        let call = CompactCall::new(input, rows, state.tensors.lengths())?;
        let angles = self
            .model
            .rotary_tables(call.positions, evaluated_context(rows))?;
        let batch = &call.batch;
        let clean_tail = core::mem::replace(&mut state.clean_tail, false);
        let GptOssDecodeState {
            tensors, layout, ..
        } = state;
        let mut keys = CachedKeys::new(tensors, layout, batch, angles, clean_tail)?;
        let requested = self.requested(options);
        let stack = self.model.stack();
        let (hidden, kept) = stack.run(call.tokens, &mut keys, requested, hooks)?;
        let writes = keys.finish();
        let selected = batch.select(hidden, &options.logits, rows.last_columns())?;
        let logits = self.project_logits(selected)?;
        let output = kept
            .restore(batch)
            .into_output(logits, requested, |routers| {
                self.auxiliary_loss(routers, input.token_mask.as_ref())
            })?;
        Ok((output, writes))
    }

    /// Validates the call against the state's cursors with one device read.
    fn prepare_rows(
        &self,
        input: &CausalLmInput<B>,
        state: &GptOssDecodeState<B>,
        phase: Phase,
    ) -> Result<StatefulRows> {
        let architecture = self.architecture();
        ensure_same_device(
            "gpt_oss.model",
            &self.model.embed_tokens.weight.lazy_device(),
            state.tensors.device(),
            DECODE_STATE,
        )?;
        prepare_stateful_rows(
            input,
            state.tensors.device(),
            state.tensors.lengths(),
            state.tensors.capacity(),
            &StatefulContract {
                names: INPUT_NAMES,
                owner: DECODE_STATE,
                vocabulary: architecture.vocab_size,
                position_limit: Some(architecture.max_position_embeddings),
                empty_rows: match phase {
                    Phase::Prefill => EmptyRows::Reject,
                    Phase::Decode => EmptyRows::Permit,
                },
            },
        )
    }
}

/// Returns the longest rotary context of the rows that append tokens, or one.
fn evaluated_context(rows: &StatefulRows) -> usize {
    let contexts: Vec<usize> = rows.active_contexts().map(|(_, context)| context).collect();
    widest_context(&contexts)
}

impl<B: Backend> CausalLanguageModel<B> for GptOssForCausalLm<B> {
    /// The serialized checkpoint configuration.
    type Config = GptOssConfig;
    /// External full-storage and sliding-ring KV state.
    type State = GptOssDecodeState<B>;

    /// Delegates to the stateless forward pass.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        GptOssForCausalLm::forward(self, input, options)
    }

    /// Allocates full and sliding-ring KV groups for `batch_size` rows.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        GptOssDecodeState::new(self, config, batch_size, device)
    }

    /// Appends prompt rows (each with at least one valid token) in one batched step.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached(input, state, options, Phase::Prefill)
    }

    /// Appends continuation tokens in one batched step; fully masked rows are no-ops.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached(input.into(), state, options, Phase::Decode)
    }
}

impl<B: Backend> HookedCausalLanguageModel<B> for GptOssForCausalLm<B> {
    /// Runs [`CausalLanguageModel::prefill`] as one pass of `hooks`.
    fn prefill_with_hooks(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached_with_hooks(input, state, options, Phase::Prefill, hooks)
    }

    /// Runs [`CausalLanguageModel::decode`] as one pass of `hooks`.
    fn decode_with_hooks(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached_with_hooks(input.into(), state, options, Phase::Decode, hooks)
    }
}

#[cfg(test)]
#[path = "decode_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "hooked_decode_tests.rs"]
mod hooked_tests;
