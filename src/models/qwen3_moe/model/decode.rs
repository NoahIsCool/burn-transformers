//! External native-KV state for Qwen3 MoE prefill and decoding, one batched pass per call.
//!
//! All attention layers share one preallocated cache group laid out as
//! `[batch, kv_heads, capacity, head_dim]` per key/value tensor. Every call
//! arranges the batch in the compact right-padded layout of
//! [`CompactCall`] (row `b`'s valid tokens first; slot `i` is cache
//! position `L_b + i`) and runs each layer once over all rows. Attention
//! runs over [`CachedKeys`]: it writes the new rotated keys and values into
//! their slots ahead of time and attends over one view of `[0, L_b + n_b)`,
//! with sliding-window layers excluding keys older than their window. The
//! routed experts dispatch all rows' tokens together (one routing readback
//! per sparse layer, not one per row). Every layer's write is recorded in one
//! step and published only after the vocabulary projection, so a returned
//! `Err` leaves every length and readable cache position unchanged.
//!
//! Rectangular masks are semantic: invalid columns neither consume RoPE
//! positions nor enter the cache, and their outputs and router logits are
//! zero. Decode permits a fully masked row, defining it as an exact
//! zero-output/no-state-change operation so finished sequences can remain in
//! a heterogeneous batch. Prefill rejects empty prompt rows.
//!
//! Hooks see the points of the stateless pass. Tokens are addressed by the
//! caller's columns and attention keys by cache position. Actions run before
//! the step is published, so a failing one leaves the state as it was. An
//! edited key or value is what the cache stores.

use core::num::NonZeroUsize;
use std::path::Path;

use burn::tensor::backend::Backend;

use crate::{
    CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput, Error, ForwardOptions, Result,
    architecture::{DecodeState as ArchitectureDecodeState, HookedCausalLanguageModel},
    cache::{
        CacheConfig, KvCacheStorage, NativeKvCacheSpec, RowCopy, TensorCacheError,
        TensorDecodeState, TensorStepWrites,
    },
    intervention::Hooks,
    models::{
        llama::model::graph::attention_patterns,
        qwen3_5::{
            model::batch::uncacheable_rotary_context,
            plan::{call_rotary_context, first_context_above},
        },
        shared::{
            EmptyRows, StatefulContract, StatefulRows,
            cached_keys::{
                CacheGroup, CacheLayout, CacheSlot, CachedKeys, CompactCall, pass_layout,
            },
            ensure_same_device,
            patterns::{reject_nested_attentions, with_attention_patterns},
            prepare_stateful_rows,
            session::forward_session_operations,
            validate_logits_selection,
        },
    },
};

use super::{INPUT_NAMES, Qwen3MoeForCausalLm};

/// Single homogeneous native-KV cache group used by all decoder layers.
const NATIVE_KV_GROUP: usize = 0;

/// Owner named when an input tensor is on another device than the cache.
const DECODE_STATE: &str = "Qwen3 MoE decode state";

/// Stateful operation whose fully masked-row policy differs intentionally.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatefulPhase {
    /// Initial prompts require at least one semantic token per row.
    Prefill,
    /// Finished rows may contribute no token while peers continue.
    Decode,
}

impl StatefulPhase {
    /// Returns the phase's policy for rows without a valid token.
    const fn empty_rows(self) -> EmptyRows {
        match self {
            Self::Prefill => EmptyRows::Reject,
            Self::Decode => EmptyRows::Permit,
        }
    }
}

/// Qwen3-specific external decode state.
#[derive(Debug)]
pub struct Qwen3MoeDecodeState<B: Backend> {
    /// Shared physical cache tensors and logical per-sequence cursors.
    tensors: TensorDecodeState<B>,
    /// The group that every layer lives in, used to reject incompatible models.
    layout: CacheLayout,
}

impl<B: Backend> Qwen3MoeDecodeState<B> {
    /// Allocates one homogeneous native-KV group for all decoder layers.
    fn new(
        model: &Qwen3MoeForCausalLm<B>,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self> {
        if config.capacity() > model.config().max_position_embeddings {
            return Err(Error::configuration(
                "qwen3_moe.decode_state.capacity",
                format!(
                    "{} exceeds max_position_embeddings {}",
                    config.capacity(),
                    model.config().max_position_embeddings
                ),
            ));
        }
        if config.capacity() > i32::MAX as usize {
            return Err(Error::configuration(
                "qwen3_moe.decode_state.capacity",
                "must fit Burn's portable signed position-index range",
            ));
        }
        let layout = cache_layout(model)?;
        let tensors = layout.allocate(config, batch_size, device)?;
        Ok(Self { tensors, layout })
    }

    /// Borrows the generic cache for diagnostics and lifecycle integration.
    #[must_use]
    pub const fn tensor_state(&self) -> &TensorDecodeState<B> {
        &self.tensors
    }

    /// Returns the number of attention layers in the preallocated group.
    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layout.slots.len()
    }

    /// Checks that this state belongs to the supplied model and remains intact.
    fn validate_for_model(&self, model: &Qwen3MoeForCausalLm<B>) -> Result<()> {
        let expected = cache_layout(model)?;
        if self.layout != expected || !expected.is_held_by(&self.tensors) {
            return Err(Error::Cache(
                "Qwen3 MoE decode state is incompatible with the model".into(),
            ));
        }
        Ok(())
    }
}

impl<B: Backend> ArchitectureDecodeState<B> for Qwen3MoeDecodeState<B> {
    /// Returns the number of logical sequence rows represented by this state.
    fn batch_size(&self) -> usize {
        self.tensors.batch_size()
    }

    /// Returns the maximum logical token count per row, excluding padding.
    fn capacity(&self) -> usize {
        self.tensors.capacity()
    }

    /// Borrows committed semantic token counts in the current batch order.
    fn lengths(&self) -> &[usize] {
        self.tensors.lengths()
    }

    /// Resets logical lengths and all cache groups through the shared state contract.
    fn reset(&mut self) -> Result<()> {
        self.tensors.reset().map_err(Into::into)
    }

    /// Reorders or duplicates sequence rows across metadata and every cache group atomically.
    fn reorder(&mut self, indices: &[usize]) -> Result<()> {
        self.tensors.reorder(indices).map_err(Into::into)
    }

    /// Shortens committed KV prefixes after validating every requested sequence length.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        self.tensors.truncate(lengths).map_err(Into::into)
    }

    /// Returns the device holding this state, independent of model parameter ownership.
    fn device(&self) -> &B::Device {
        self.tensors.device()
    }

    /// Returns an independent state that shares its cache tensors until either side writes.
    fn fork(&self) -> Result<Self> {
        Ok(Self {
            tensors: self.tensors.fork()?,
            layout: self.layout.clone(),
        })
    }

    /// Replaces rows by rows, or prompt prefixes of rows, of another state of this model.
    fn copy_rows(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()> {
        self.tensors
            .copy_rows(&source.tensors, copies)
            .map_err(Into::into)
    }

    /// Returns `true`: a step evaluates the formulas of the prompt path on the same caches.
    fn decode_matches_prefill(&self) -> bool {
        true
    }

    /// Restores a state saved from the same model identity and geometry.
    fn load(&mut self, path: &Path, identity: &str) -> Result<()> {
        self.tensors.load(path, identity).map_err(Into::into)
    }

    forward_session_operations!(tensors);
}

impl<B: Backend> CausalLanguageModel<B> for Qwen3MoeForCausalLm<B> {
    /// Architecture configuration needed to allocate and validate decode state.
    type Config = super::super::Qwen3MoeConfig;
    /// External native-KV state owned by an inference session.
    type State = Qwen3MoeDecodeState<B>;

    /// Delegates to the stateless family graph without allocating or mutating decode history.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        Qwen3MoeForCausalLm::forward(self, input, options)
    }

    /// Allocates external Qwen MoE cache groups after validating model/device geometry.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        Qwen3MoeDecodeState::new(self, config, batch_size, device)
    }

    /// Evaluates prompt rows with at least one valid token and commits all cache writes together.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached(input, state, options, StatefulPhase::Prefill)
    }

    /// Appends valid tokens while fully masked rows retain their state and return zero outputs.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached(input.into(), state, options, StatefulPhase::Decode)
    }
}

impl<B: Backend> HookedCausalLanguageModel<B> for Qwen3MoeForCausalLm<B> {
    /// Runs [`CausalLanguageModel::prefill`] as one pass of `hooks`.
    fn prefill_with_hooks(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached_with_hooks(input, state, options, StatefulPhase::Prefill, hooks)
    }

    /// Runs [`CausalLanguageModel::decode`] as one pass of `hooks`.
    fn decode_with_hooks(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached_with_hooks(input.into(), state, options, StatefulPhase::Decode, hooks)
    }
}

impl<B: Backend> Qwen3MoeForCausalLm<B> {
    /// Evaluates a masked rectangular segment against external committed state.
    ///
    /// If row `b` has committed length `L_b`, its `i`th valid implicit
    /// position is `L_b + i` and its queries see keys `j <= L_b + i` (and, on
    /// a sliding-window layer, `j > L_b + i - window`).
    /// `options.attentions` captures every layer's probabilities over the cache
    /// positions of the longest row.
    fn forward_cached(
        &self,
        input: CausalLmInput<B>,
        state: &mut Qwen3MoeDecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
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
        state: &mut Qwen3MoeDecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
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
        state: &Qwen3MoeDecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
    ) -> Result<StatefulRows> {
        state.validate_for_model(self)?;
        if state.tensors.has_active_transaction() {
            return Err(TensorCacheError::TransactionActive {
                operation: "run ordinary Qwen3 MoE prefill/decode",
            }
            .into());
        }
        let rows = prepare_stateful_input(self, input, state, phase)?;
        validate_logits_selection(&options.logits, rows.sequence)?;
        Ok(rows)
    }

    /// Appends validated rows to the cache in one hook pass and publishes the step.
    fn append_rows(
        &self,
        input: &CausalLmInput<B>,
        rows: &StatefulRows,
        state: &mut Qwen3MoeDecodeState<B>,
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
        let (output, writes) = hooks.run_pass(
            || self.activation_points(),
            || pass_layout(rows, &lengths, &device),
            |hooks| self.run_step(input, rows, state, options, hooks),
        )?;
        state.tensors.publish_step(writes)?;
        Ok(output)
    }

    /// Computes one step, returning its output and the writes to publish.
    ///
    /// Router logits are rectangular with zeros at padding; the stack-wide loss masks
    /// padding with the caller's token mask.
    fn run_step(
        &self,
        input: &CausalLmInput<B>,
        rows: &StatefulRows,
        state: &mut Qwen3MoeDecodeState<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(CausalLmOutput<B>, TensorStepWrites<B>)> {
        let Qwen3MoeDecodeState { tensors, layout } = state;
        let call = CompactCall::new(input, rows, tensors.lengths())?;
        // Verified in `verus/qwen.rs`: the maximum active context, or one.
        let context = call_rotary_context(&rows.token_counts, &rows.evaluated_contexts);
        let angles = self.model.rotary_tables(call.positions, context)?;
        let batch = &call.batch;
        let mut keys = CachedKeys::new(tensors, layout, batch, angles, false)?;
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
}

/// Validates devices, shapes, semantic rows, positions, and capacity transitions.
///
/// The shared preparation reads the mask, token IDs, and explicit positions in
/// one transfer; this wrapper adds the model-device and context-dependent RoPE
/// guards.
fn prepare_stateful_input<B: Backend>(
    model: &Qwen3MoeForCausalLm<B>,
    input: &CausalLmInput<B>,
    state: &Qwen3MoeDecodeState<B>,
    phase: StatefulPhase,
) -> Result<StatefulRows> {
    ensure_same_device(
        "qwen3_moe.model",
        &model.model.embed_tokens.weight.lazy_device(),
        state.tensors.device(),
        DECODE_STATE,
    )?;
    let rows = prepare_stateful_rows(
        input,
        state.tensors.device(),
        state.tensors.lengths(),
        state.tensors.capacity(),
        &StatefulContract {
            names: INPUT_NAMES,
            owner: DECODE_STATE,
            vocabulary: model.config().vocab_size,
            position_limit: Some(model.config().max_position_embeddings),
            empty_rows: phase.empty_rows(),
        },
    )?;
    // Verified in `verus/qwen.rs`: the context of the first active row
    // (in row order) that passes the cached-context limit.
    if let Some(limit) = model.model.rope.scaling().cached_context_limit()
        && let Some(context) =
            first_context_above(&rows.token_counts, &rows.evaluated_contexts, limit)
    {
        return Err(uncacheable_rotary_context("Qwen3 MoE", context, limit));
    }
    Ok(rows)
}

/// Derives the one native-KV group of all layers from the model's weights and window.
///
/// Every layer keeps its complete history, also with a sliding window, which
/// then excludes the older keys.
fn cache_layout<B: Backend>(model: &Qwen3MoeForCausalLm<B>) -> Result<CacheLayout> {
    let config = model.config();
    let layers = model.model.layers.len();
    let spec = NativeKvCacheSpec::new(
        layers,
        config.num_key_value_heads,
        config.head_dim,
        KvCacheStorage::Full,
        model.model.activation_dtype(),
    )?;
    let window = config
        .layer_sliding_window(0)
        .map(|window| {
            NonZeroUsize::new(window)
                .ok_or_else(|| Error::configuration("qwen3_moe.sliding_window", "must be non-zero"))
        })
        .transpose()?;
    Ok(CacheLayout {
        slots: (0..layers).map(CacheSlot::Full).collect(),
        full: Some(CacheGroup {
            index: NATIVE_KV_GROUP,
            spec,
            window,
        }),
        ring: None,
    })
}

#[cfg(test)]
#[path = "decode_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "hooked_decode_tests.rs"]
mod hooked_tests;
