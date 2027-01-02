//! Batched external-cache execution for the Nemotron-H hybrid decoder.
//!
//! # Cache layout
//!
//! Attention and Mamba blocks occupy separate compact cache index spaces even
//! though checkpoint layers are interleaved. Attention storage is full (never
//! evicting) `[batch, kv_heads, capacity, head_dim]`; recurrent storage is
//! `[batch, mamba_heads, head_dim, state_size]` plus the final `kernel - 1`
//! convolution inputs. Dense and MoE blocks keep no state.
//!
//! # One pass per call
//!
//! A prefill or decode call evaluates every batch row in **one** model pass.
//! Each row's valid tokens are compacted into a right-padded `[B, N]` batch
//! (`N` = most valid tokens in any row; see the planning module):
//!
//! - Mamba-2 blocks advance all rows together; padding is an identity
//!   transition and each row keeps the convolution history at its own end.
//!   A row takes the reference single-step update only when it appends one
//!   token to existing state, and the chunk scan otherwise.
//! - Attention blocks write the step's keys and values into the full cache
//!   *ahead* of attention and attend over one zero-copy view `[0, L_b + n_b)`
//!   of every row. Keys are excluded by absolute position (`k > q`, outside
//!   an experiment's attention window, or beyond a row's end); a dense batch with equal
//!   lengths needs no mask at all, only bottom-right causality. Padded query
//!   slots repeat their row's last readable position, so they never lose
//!   every key and their discarded outputs are ordinary finite softmaxes on
//!   every backend (only a row with neither history nor tokens has no key).
//! - MoE blocks route only the `T = sum_b n_b` packed valid tokens, so padding
//!   never reaches a router or an expert and routing costs one host
//!   synchronization per block for the whole batch.
//!
//! Outputs are scattered back to the caller's rectangular layout with exact
//! zeros at padding, and `LogitsSelection::Last` projects each row's last
//! valid token without materializing the rectangular hidden state.
//!
//! # Atomicity
//!
//! Every cache update of a call is recorded in one [`TensorStepWrites`] and
//! published only after the whole forward pass and its outputs succeed. A
//! failed call therefore leaves every length and every *readable* cache
//! position unchanged; only slots beyond the committed lengths may hold the
//! abandoned write-ahead keys, which no read can reach and the next write
//! overwrites. Fully masked decode rows are exact no-ops; fully masked
//! prefill rows are rejected.
//!
//! # Hooks
//!
//! A cached pass runs the block of a complete pass (`block.rs`); only the mixers
//! find their history elsewhere. It therefore emits the same points, and hooks
//! address them as the caller knows them: tokens by input column and keys by
//! cache position. Actions run on the pass's own tokens before the pass records
//! them, so later passes read the keys, the values, and the recurrent state
//! that the actions left behind. A failing action abandons the pass like any
//! other error.
//!
//! A consumer's layer may run in the place of a mixer. The pass then records
//! zero keys and values for that block, which nothing reads, or leaves its
//! recurrent state as it is. The multi-token-prediction cache and the
//! speculative decoder run no hooks and no added layers.
//!
//! A sequence of cached passes shows what one complete pass shows wherever the
//! reference computes the same in both. It does not in two cases, with and
//! without hooks: its chunk scan raises a learned `dt` to `time_step_min` at
//! least, which its one-token update does not, and its convolution reads
//! padding between two tokens of a complete pass, which a cache does not hold.
//!
//! # Speculative transactions
//!
//! Inside a transaction the same pass stages its writes. The attention cache
//! stages in place, which keeps write-ahead available, and Mamba-2 blocks
//! record their state after *every* token of a multi-token step, so a
//! verifier can evaluate a whole draft in one pass and commit any accepted
//! prefix. Per-token states come from the reference recurrent update, so a
//! multi-token transactional step requires every active row to have been
//! prefilled already, and it equals token-by-token decoding rather than a
//! multi-token decode outside a transaction (which runs the chunk scan with
//! its prefill `dt` clamp; see [`NemotronHDecodeState::mark`]).

use core::num::NonZeroUsize;
use std::path::Path;

use burn::tensor::{DType, Int, Tensor, TensorData, backend::Backend};

use crate::{
    CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput, Error, ForwardOptions,
    LogitsSelection, Result,
    architecture::{
        DecodeState as ArchitectureDecodeState, HookedCausalLanguageModel, RouterDiagnostics,
    },
    attention::GroupedQueryAttention,
    cache::{
        CacheConfig, DecodeStateError, KvBatchReadPlan, KvCacheStorage, NativeKvCacheSpec,
        RecurrentStateSpec, RowCopy, TensorCacheError, TensorCacheMark, TensorDecodeState,
        TensorStepWrites,
    },
    intervention::{Hooks, KeyAxis, Layer, Stack},
    layout::insert_axis,
    mamba2::{Mamba2Row, Mamba2Snapshots},
    models::shared::{
        EmptyRows, StatefulContract, StatefulRows, ensure_same_device,
        hooked::normalize_final,
        patterns::{reject_nested_attentions, with_attention_patterns},
        prepare_stateful_rows, select_hidden_with_last_columns,
        session::forward_session_operations,
        validate_logits_selection,
    },
    operations,
};

use super::batch::CompactBatch;
use super::block::{Mixers, RouterLog};
use super::mamba2::{NemotronMamba2, NemotronMamba2State};
use super::plan::{
    CacheKind, MambaStep, TransactionalMamba, active_window, all_equal, convolution_channels,
    exceeds_limit, longest_end, mamba_step, mtp_lengths_after_truncate, plan_cache_slots,
    transactional_mamba,
};
use super::{
    INPUT_NAMES, NemotronHForCausalLm, NemotronHModel, NemotronHMoe, NemotronMamba2Mode,
    nemotron_load_balancing_loss,
};

/// Owner named when an input tensor is on another device than the cache.
const DECODE_STATE: &str = "Nemotron-H decode state";

/// Native-KV group index within either the target bank or the independent MTP bank.
pub(super) const KV_GROUP: usize = 0;
/// Recurrent group index within the target bank's separate recurrent group space.
pub(super) const RECURRENT_GROUP: usize = 0;

/// Stateful operation whose empty-row policy differs intentionally.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StatefulPhase {
    /// Initial prompts require at least one semantic token per row.
    Prefill,
    /// Finished rows may remain in a rectangular batch as no-ops.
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

/// External KV, recurrent, convolution, and logical-length state.
#[derive(Debug)]
pub struct NemotronHDecodeState<B: Backend> {
    /// Owned target/MTP tensor banks, cursors, and transaction metadata.
    pub(super) tensors: TensorDecodeState<B>,
    /// Compact target attention topology, absent for attention-free schedules.
    kv_spec: Option<NativeKvCacheSpec>,
    /// Compact Mamba matrix/convolution topology, absent without recurrent blocks.
    recurrent_spec: Option<RecurrentStateSpec>,
    /// Independent auxiliary attention topology when the model has an MTP stage.
    mtp_kv_spec: Option<NativeKvCacheSpec>,
    /// Maximum tentative suffix length per row reserved for speculation.
    staging_capacity: usize,
}

impl<B: Backend> NemotronHDecodeState<B> {
    /// Allocates cache groups matching the exact interleaved schedule.
    fn new(
        model: &NemotronHForCausalLm<B>,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self> {
        Self::new_with_staging(model, config, batch_size, 0, device)
    }

    /// Allocates the main hybrid bank and independent MTP KV bank.
    ///
    /// A non-zero `staging_capacity` makes every stateful main component and
    /// the MTP attention cache transactional. The ordinary decode constructor
    /// passes zero, so reference inference pays no proposal-storage cost.
    pub(super) fn new_with_staging(
        model: &NemotronHForCausalLm<B>,
        config: CacheConfig,
        batch_size: usize,
        staging_capacity: usize,
        device: &B::Device,
    ) -> Result<Self> {
        if config.capacity() > model.config().max_position_embeddings {
            return Err(Error::configuration(
                "nemotron_h.decode_state.capacity",
                format!(
                    "{} exceeds max_position_embeddings {}",
                    config.capacity(),
                    model.config().max_position_embeddings
                ),
            ));
        }
        let (kv_spec, recurrent_spec, mtp_kv_spec) = cache_specs(model, staging_capacity)?;
        let mut tensors = TensorDecodeState::new(config, batch_size, device)?;
        if let Some(spec) = kv_spec {
            let index = tensors.main_mut().add_native_kv(spec)?;
            if index != KV_GROUP {
                return Err(Error::Cache(format!(
                    "Nemotron-H KV group must be {KV_GROUP}, found {index}"
                )));
            }
        }
        if let Some(spec) = recurrent_spec {
            let index = tensors.main_mut().add_recurrent(spec)?;
            if index != RECURRENT_GROUP {
                return Err(Error::Cache(format!(
                    "Nemotron-H recurrent group must be {RECURRENT_GROUP}, found {index}"
                )));
            }
        }
        if let Some(spec) = mtp_kv_spec {
            let index = tensors.enable_mtp()?.add_native_kv(spec)?;
            if index != KV_GROUP {
                return Err(Error::Cache(format!(
                    "Nemotron-H MTP KV group must be {KV_GROUP}, found {index}"
                )));
            }
        }
        Ok(Self {
            tensors,
            kv_spec,
            recurrent_spec,
            mtp_kv_spec,
            staging_capacity,
        })
    }

    /// Borrows the shared tensor cache for inspection and lifecycle diagnostics.
    #[must_use]
    pub const fn tensor_state(&self) -> &TensorDecodeState<B> {
        &self.tensors
    }

    /// Returns the number of cached attention blocks.
    #[must_use]
    pub fn attention_layer_count(&self) -> usize {
        self.kv_spec.map_or(0, NativeKvCacheSpec::layers)
    }

    /// Returns the number of cached Mamba2 blocks.
    #[must_use]
    pub fn mamba_layer_count(&self) -> usize {
        self.recurrent_spec.map_or(0, RecurrentStateSpec::layers)
    }

    /// Returns the number of independently cached MTP attention blocks.
    #[must_use]
    pub fn mtp_layer_count(&self) -> usize {
        self.mtp_kv_spec.map_or(0, NativeKvCacheSpec::layers)
    }

    /// Returns the maximum tentative suffix retained per sequence and bank.
    #[must_use]
    pub const fn staging_capacity(&self) -> usize {
        self.staging_capacity
    }

    /// Begins an atomic target-plus-MTP proposal suffix.
    ///
    /// # Transactional step semantics
    ///
    /// Inside a transaction, a stateful call in which some row appends several
    /// tokens follows **token-by-token decode** semantics: every Mamba-2 block
    /// runs the reference single-step update once per token and stages the
    /// state after each one, so [`Self::commit_prefixes`] can keep any prefix.
    /// The single-step update does not apply the prefill `dt` clamp
    /// (`[time_step_min, +inf)`), so whenever a learned step falls below
    /// `time_step_min`, `mark(); decode([a, b, c]); commit_prefixes(.., 3, ..)`
    /// yields different logits and recurrent state than the same
    /// `decode([a, b, c])` outside a transaction, which runs the reference
    /// chunk scan. It equals three one-token decodes, which is what lossless
    /// speculative verification needs. Every active row must already hold
    /// state for such a step; one-token steps behave exactly as outside a
    /// transaction.
    ///
    /// # Errors
    ///
    /// Returns a cache error for a nested transaction or a state allocated
    /// without staging capacity.
    pub fn mark(&mut self) -> Result<TensorCacheMark> {
        self.tensors.begin_transaction().map_err(Into::into)
    }

    /// Retains independent prefixes of the target and shifted MTP suffixes.
    ///
    /// The committed target prefix holds the per-token state of a
    /// multi-token transactional step, which follows token-by-token decode
    /// semantics (see [`Self::mark`]).
    ///
    /// # Errors
    ///
    /// Returns a cache error for a stale mark or a prefix longer than the proposal.
    pub fn commit_prefixes(
        &mut self,
        mark: TensorCacheMark,
        target_tokens: usize,
        mtp_tokens: usize,
    ) -> Result<()> {
        self.tensors
            .commit_uniform_prefixes(mark, target_tokens, Some(mtp_tokens))
            .map_err(Into::into)
    }

    /// Discards every target and MTP tensor staged after `mark`.
    ///
    /// # Errors
    ///
    /// Returns a cache error for a stale mark.
    pub fn rollback(&mut self, mark: TensorCacheMark) -> Result<()> {
        self.tensors.rollback(mark).map_err(Into::into)
    }

    /// Proves that a cache was allocated for this model's exact topology.
    pub(super) fn validate_for_model(&self, model: &NemotronHForCausalLm<B>) -> Result<()> {
        let (kv, recurrent, mtp) = cache_specs(model, self.staging_capacity)?;
        if self.kv_spec != kv
            || self.recurrent_spec != recurrent
            || self.mtp_kv_spec != mtp
            || self.tensors.main().native_kv_count() != usize::from(kv.is_some())
            || self.tensors.main().recurrent_count() != usize::from(recurrent.is_some())
        {
            return Err(Error::Cache(
                "Nemotron-H decode state is incompatible with the model".into(),
            ));
        }
        if let Some(spec) = kv
            && self.tensors.main().native_kv(KV_GROUP)?.spec() != spec
        {
            return Err(Error::Cache(
                "Nemotron-H KV cache geometry is incompatible".into(),
            ));
        }
        if let Some(spec) = recurrent
            && self.tensors.main().recurrent(RECURRENT_GROUP)?.spec() != spec
        {
            return Err(Error::Cache(
                "Nemotron-H recurrent cache geometry is incompatible".into(),
            ));
        }
        match (mtp, self.tensors.mtp()) {
            (None, None) => {}
            (Some(spec), Some(bank))
                if bank.native_kv_count() == 1
                    && bank.recurrent_count() == 0
                    && bank.native_kv(KV_GROUP)?.spec() == spec => {}
            _ => {
                return Err(Error::Cache(
                    "Nemotron-H MTP cache geometry is incompatible".into(),
                ));
            }
        }
        Ok(())
    }
}

impl<B: Backend> ArchitectureDecodeState<B> for NemotronHDecodeState<B> {
    /// Returns the number of independently cached sequence rows.
    fn batch_size(&self) -> usize {
        self.tensors.batch_size()
    }

    /// Returns the preallocated logical token capacity per row.
    fn capacity(&self) -> usize {
        self.tensors.capacity()
    }

    /// Borrows committed semantic-token lengths for all rows.
    fn lengths(&self) -> &[usize] {
        self.tensors.lengths()
    }

    /// Clears logical cursors and every KV/recurrent tensor.
    fn reset(&mut self) -> Result<()> {
        self.tensors.reset().map_err(Into::into)
    }

    /// Reorders or duplicates every cache representation atomically.
    fn reorder(&mut self, indices: &[usize]) -> Result<()> {
        self.tensors.reorder(indices).map_err(Into::into)
    }

    /// Applies only cache-representation-safe logical truncations.
    ///
    /// The shifted MTP cursor follows the target: it rewinds to at most
    /// `target - 1` and never advances.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        let Some(current_mtp) = self.tensors.mtp_lengths() else {
            return self.tensors.truncate(lengths).map_err(Into::into);
        };
        if lengths.len() != current_mtp.len() {
            return Err(
                TensorCacheError::Metadata(DecodeStateError::SequenceCountMismatch {
                    expected: current_mtp.len(),
                    actual: lengths.len(),
                })
                .into(),
            );
        }
        let mtp_lengths = mtp_lengths_after_truncate(lengths, current_mtp);
        self.tensors
            .truncate_prefixes(lengths, &mtp_lengths)
            .map_err(Into::into)
    }

    /// Returns the device shared by all cache tensors.
    fn device(&self) -> &B::Device {
        self.tensors.device()
    }

    /// Returns an independent state that shares its cache tensors until either side writes.
    fn fork(&self) -> Result<Self> {
        Ok(Self {
            tensors: self.tensors.fork()?,
            kv_spec: self.kv_spec,
            recurrent_spec: self.recurrent_spec,
            mtp_kv_spec: self.mtp_kv_spec,
            staging_capacity: self.staging_capacity,
        })
    }

    /// Replaces rows by rows, or prompt prefixes of rows, of another state of this model.
    fn copy_rows(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()> {
        self.tensors
            .copy_rows(&source.tensors, copies)
            .map_err(Into::into)
    }

    /// Reports the reference's two time-step rules: only chunked Mamba-2 scans clamp `dt`.
    ///
    /// See [`TimeStepClamp`](crate::mamba2::TimeStepClamp). Without a Mamba-2
    /// block both paths are plain attention and agree.
    fn decode_matches_prefill(&self) -> bool {
        self.recurrent_spec.is_none()
    }

    /// Restores a state saved from the same model identity and geometry.
    fn load(&mut self, path: &Path, identity: &str) -> Result<()> {
        self.tensors.load(path, identity).map_err(Into::into)
    }

    forward_session_operations!(tensors);
}

impl<B: Backend> CausalLanguageModel<B> for NemotronHForCausalLm<B> {
    /// Validated heterogeneous backbone and optional MTP configuration.
    type Config = super::super::NemotronHConfig;
    /// External state for attention, recurrence, convolution, and shifted MTP.
    type State = NemotronHDecodeState<B>;

    /// Runs the differentiable cache-free graph.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        NemotronHForCausalLm::forward(self, input, options)
    }

    /// Allocates compact cache groups for only attention and Mamba blocks.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        NemotronHDecodeState::new(self, config, batch_size, device)
    }

    /// Evaluates and atomically appends an initial semantic prompt.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_with_decode_state(input, state, options, StatefulPhase::Prefill)
    }

    /// Evaluates and atomically appends one or more continuation tokens.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_with_decode_state(
            CausalLmInput {
                token_ids: input.token_ids,
                token_mask: input.token_mask,
                position_ids: input.position_ids,
            },
            state,
            options,
            StatefulPhase::Decode,
        )
    }
}

#[cfg(test)]
thread_local! {
    /// Number of cached backbone passes run on this thread (test instrumentation).
    ///
    /// Speculative tests read it to prove that verification costs exactly
    /// one target pass per cycle.
    pub(super) static CACHED_PASSES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Compact result of one cached backbone pass.
pub(super) struct CachedPass<B: Backend> {
    /// Final normalized states `[B, N, hidden]`; padded slots are unspecified.
    pub(super) hidden: Tensor<B, 3>,
    /// Requested embedding, post-block, and final states, compact `[B, N, hidden]`.
    pub(super) hidden_states: Vec<Tensor<B, 3>>,
    /// What the caller asked for about the routers, in MoE block order.
    pub(super) routers: Vec<RouterDiagnostics<B>>,
}

impl<B: Backend> HookedCausalLanguageModel<B> for NemotronHForCausalLm<B> {
    /// Runs [`CausalLanguageModel::prefill`] as one hook pass.
    fn prefill_with_hooks(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        self.hooked_forward(input, state, options, StatefulPhase::Prefill, hooks)
    }

    /// Runs [`CausalLanguageModel::decode`] as one hook pass.
    fn decode_with_hooks(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        self.hooked_forward(input.into(), state, options, StatefulPhase::Decode, hooks)
    }
}

impl<B: Backend> NemotronHForCausalLm<B> {
    /// Evaluates a stateful call in one batched pass and atomically publishes its cache writes.
    ///
    /// `options.attentions` captures the pattern of every attention block over the cache
    /// positions of the longest row.
    fn forward_with_decode_state(
        &self,
        input: CausalLmInput<B>,
        state: &mut NemotronHDecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
    ) -> Result<CausalLmOutput<B>> {
        if !options.attentions {
            let rows = self.check_call(&input, state, options, phase)?;
            return self.append_rows(input, &rows, state, options, &mut Hooks::new());
        }
        let patterns = self.model.attention_patterns()?;
        let rows = self.check_call(&input, state, options, phase)?;
        if rows.is_inactive() {
            let device = state.tensors.device();
            let mut output = self.inactive_output(&rows, options, device)?;
            output.attentions = self.inactive_attentions(&rows, &state.tensors);
            return Ok(output);
        }
        with_attention_patterns(patterns, options, |options, hooks| {
            self.append_rows(input, &rows, state, options, hooks)
        })
    }

    /// Evaluates one stateful call as a pass of `hooks`.
    ///
    /// The pass belongs to the sequence that `hooks` is processing, if any, and is a
    /// scope of its own otherwise. The columns of a call in which no row has a token
    /// count as skipped.
    ///
    /// # Errors
    ///
    /// Returns the errors of the plain call, hook registration errors, a capability
    /// error for `options.attentions`, and callback errors; all leave the state as it was.
    fn hooked_forward(
        &self,
        input: CausalLmInput<B>,
        state: &mut NemotronHDecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        hooks.discard_results();
        reject_nested_attentions(options)?;
        let rows = self.check_call(&input, state, options, phase)?;
        self.append_rows(input, &rows, state, options, hooks)
    }

    /// Validates one call against the model, the state, and the options.
    fn check_call(
        &self,
        input: &CausalLmInput<B>,
        state: &NemotronHDecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
    ) -> Result<StatefulRows> {
        state.validate_for_model(self)?;
        let rows = prepare_stateful_input(self, input, state, phase)?;
        validate_logits_selection(&options.logits, rows.sequence)?;
        Ok(rows)
    }

    /// Appends validated rows to the cache in one pass of `hooks` and publishes the step.
    fn append_rows(
        &self,
        input: CausalLmInput<B>,
        rows: &StatefulRows,
        state: &mut NemotronHDecodeState<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let device = state.tensors.device().clone();
        if rows.is_inactive() {
            // Every row is finished: no model work and no cache change.
            hooks.skip_columns(rows.sequence)?;
            return self.inactive_output(rows, options, &device);
        }
        let batch = CompactBatch::new(&rows.valid_indices, rows.sequence, &device)?;
        let tokens = batch.compact_tokens(input.token_ids)?;
        let lengths = state.tensors.working_lengths().to_vec();
        let (output, step) = hooks.run_pass(
            || self.activation_points(),
            || batch.pass_layout(&rows.valid_indices, &lengths),
            |hooks| {
                let (pass, step) =
                    self.cached_pass(tokens, &batch, &mut state.tensors, options, hooks)?;
                Ok((self.stateful_output(pass, &batch, rows, options)?, step))
            },
        )?;
        state.tensors.publish_step(step)?;
        Ok(output)
    }

    /// Evaluates batch-one `tokens` after the working cursor in one pass and records them.
    ///
    /// This is the speculative verifier's target pass: inside a transaction
    /// the tokens are staged with per-token recurrent snapshots, so any
    /// accepted prefix can be committed. Returns F32 logits `[n, vocabulary]`
    /// after every token and the final normalized hidden states `[1, n, hidden]`.
    ///
    /// # Errors
    ///
    /// Returns shape errors for an empty or out-of-vocabulary token list or a
    /// batch other than one, a configuration error beyond
    /// `max_position_embeddings`, and the cache errors of the pass.
    pub(super) fn verify_tokens(
        &self,
        tokens: &[u32],
        state: &mut NemotronHDecodeState<B>,
    ) -> Result<(Tensor<B, 2>, Tensor<B, 3>)> {
        state.validate_for_model(self)?;
        let vocabulary = self.config().vocab_size;
        if state.tensors.batch_size() != 1
            || tokens.is_empty()
            || tokens.iter().any(|&token| token as usize >= vocabulary)
        {
            return Err(Error::shape(
                INPUT_NAMES.token_ids,
                format!("a non-empty batch-one row of token values in 0..{vocabulary}"),
                format!(
                    "{} tokens for batch {}",
                    tokens.len(),
                    state.tensors.batch_size()
                ),
            ));
        }
        let start = state.tensors.working_lengths()[0];
        if exceeds_limit(
            &[start],
            &[tokens.len()],
            self.config().max_position_embeddings,
        ) {
            return Err(Error::configuration(
                "nemotron_h.position",
                "cached length exceeds max_position_embeddings",
            ));
        }
        let device = state.tensors.device().clone();
        let batch = CompactBatch::new(&[(0..tokens.len()).collect()], tokens.len(), &device)?;
        let values = tokens.iter().map(|&token| i64::from(token)).collect();
        let token_ids = Tensor::from_data(TensorData::new(values, [1, tokens.len()]), &device);
        let (pass, step) = self.cached_pass(
            token_ids,
            &batch,
            &mut state.tensors,
            &ForwardOptions::default(),
            &mut Hooks::new(),
        )?;
        let logits = self
            .project_logits(pass.hidden.clone())?
            .squeeze_dim::<2>(0);
        state.tensors.publish_step(step)?;
        Ok((logits, pass.hidden))
    }

    /// Runs the backbone over a compact batch and records its cache writes in one step.
    ///
    /// Emits [`Self::activation_points`] and keeps what `options` name beside the final
    /// states. The returned step is not yet published: callers publish it once every
    /// fallible output computation has succeeded. Attention keys are already
    /// written ahead into unreachable slots (see the module documentation).
    pub(super) fn cached_pass(
        &self,
        tokens: Tensor<B, 2, Int>,
        batch: &CompactBatch<B>,
        tensors: &mut TensorDecodeState<B>,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<(CachedPass<B>, TensorStepWrites<B>)> {
        #[cfg(test)]
        CACHED_PASSES.with(|passes| passes.set(passes.get() + 1));
        let model = &self.model;
        let mut mixers = CachedMixers::new(model, tensors, batch, options)?;
        let hidden = model.embed_tokens.forward(tokens);
        let mut hidden = hooks.apply(Stack::Decoder.embedding(), hidden)?;
        let mut hidden_states = Vec::with_capacity(if options.hidden_states {
            model.layers.len() + 2
        } else {
            0
        });
        if options.hidden_states {
            hidden_states.push(hidden.clone());
        }
        for (index, block) in model.layers.iter().enumerate() {
            hidden = block.run(hidden, index, &mut mixers, hooks)?;
            if options.hidden_states {
                hidden_states.push(hidden.clone());
            }
        }
        let (step, routers) = mixers.finish()?;
        hidden = normalize_final(&model.norm, hidden, hooks)?;
        if options.hidden_states {
            hidden_states.push(hidden.clone());
        }
        Ok((
            CachedPass {
                hidden,
                hidden_states,
                routers,
            },
            step,
        ))
    }

    /// Scatters a compact pass back to the caller's rectangular layout and projects logits.
    fn stateful_output(
        &self,
        pass: CachedPass<B>,
        batch: &CompactBatch<B>,
        prepared: &StatefulRows,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        let needs_rectangular =
            options.hidden_states || !matches!(options.logits, LogitsSelection::Last);
        let rectangular = needs_rectangular
            .then(|| batch.to_rectangular(pass.hidden.clone()))
            .transpose()?;
        let selected = match &rectangular {
            Some(hidden) if !matches!(options.logits, LogitsSelection::Last) => {
                select_hidden_with_last_columns(
                    hidden.clone(),
                    prepared.last_columns(),
                    &options.logits,
                )?
            }
            _ => batch.last_tokens(pass.hidden)?,
        };
        let logits = self.project_logits(selected)?;
        let hidden_states = pass
            .hidden_states
            .into_iter()
            .map(|hidden| batch.to_rectangular(hidden))
            .collect::<Result<Vec<_>>>()?;
        Ok(CausalLmOutput {
            logits,
            final_hidden_state: rectangular.filter(|_| options.hidden_states),
            hidden_states,
            attentions: Vec::new(),
            routers: pass.routers,
            load_balancing_loss: None,
        })
    }

    /// Builds the zero output of a call whose every row is inactive.
    ///
    /// Inactive rows produce exact zeros for logits and every requested
    /// diagnostic; their load-balancing loss over zero valid tokens is zero.
    fn inactive_output(
        &self,
        prepared: &StatefulRows,
        options: &ForwardOptions,
        device: &B::Device,
    ) -> Result<CausalLmOutput<B>> {
        let config = self.config();
        let dtype = self.model.embed_tokens.weight.val().dtype();
        let hidden = Tensor::<B, 3>::zeros(
            [prepared.batch, prepared.sequence, config.hidden_size],
            (device, dtype),
        );
        let selected = select_hidden_with_last_columns(
            hidden.clone(),
            prepared.last_columns(),
            &options.logits,
        )?;
        let logits = self.project_logits(selected)?;
        let blocks = if options.hidden_states {
            self.model.layers.len() + 2
        } else {
            0
        };
        let mut routers = RouterLog::new(options, &self.model.layers);
        for index in 0..self.model.layers.len() {
            let shape = [prepared.batch, prepared.sequence, config.n_routed_experts];
            routers.record(
                index,
                || Ok(Tensor::zeros(shape, (device, DType::F32))),
                || Ok(Tensor::zeros([1], (device, DType::F32))),
            )?;
        }
        Ok(CausalLmOutput {
            logits,
            final_hidden_state: options.hidden_states.then(|| hidden.clone()),
            hidden_states: vec![hidden; blocks],
            attentions: Vec::new(),
            routers: routers.into_diagnostics(),
            load_balancing_loss: None,
        })
    }

    /// Returns the zero attention probabilities of a call in which no row appends a token.
    ///
    /// Every attention block gets `[batch, head, token, position]`, as in any other call,
    /// over the cache positions of the longest row.
    fn inactive_attentions(
        &self,
        rows: &StatefulRows,
        tensors: &TensorDecodeState<B>,
    ) -> Vec<Tensor<B, 4>> {
        let positions = tensors.working_lengths().iter().copied().max().unwrap_or(0);
        let dtype = self.model.embed_tokens.weight.val().dtype();
        let blocks = self.model.layers.iter();
        blocks
            .filter_map(|block| block.attention.as_ref())
            .map(|attention| {
                let shape = [rows.batch, attention.query_heads, rows.sequence, positions];
                let dtype = attention.precision_mode.matrix_dtype(dtype);
                operations::zeros(shape, (tensors.device(), dtype))
            })
            .collect()
    }
}

/// How the Mamba-2 blocks of one pass evolve and record their state.
enum MambaPass {
    /// Run every row in its reference mode and record the state after its last token.
    ///
    /// Rows without a token keep their state.
    Terminal(
        /// Tokens and kernel of every row.
        Vec<Mamba2Row>,
    ),
    /// Run the reference update once per token and record the state after each of them, so
    /// that any accepted prefix of a proposal can be committed.
    Snapshots,
}

impl MambaPass {
    /// Plans a pass that appends `counts` tokens to rows that hold `baselines` tokens.
    ///
    /// `staged` says whether the pass runs inside a transaction.
    ///
    /// # Errors
    ///
    /// Returns a cache error for a proposal of several tokens to a row without history.
    fn new(counts: &[usize], baselines: &[usize], staged: bool) -> Result<Self> {
        if staged {
            let policy = transactional_mamba(counts, baselines).map_err(|row| {
                Error::Cache(format!(
                    "Nemotron-H row {row} must be prefilled before a multi-token speculative step"
                ))
            })?;
            if policy == TransactionalMamba::Snapshots {
                return Ok(Self::Snapshots);
            }
        }
        let rows = counts.iter().zip(baselines);
        let row = |(&tokens, &baseline)| Mamba2Row {
            tokens,
            mode: match mamba_step(tokens, baseline) {
                MambaStep::Recurrent => NemotronMamba2Mode::Recurrent,
                MambaStep::Chunked => NemotronMamba2Mode::ChunkedPrefill,
            },
        };
        Ok(Self::Terminal(rows.map(row).collect()))
    }
}

/// What the attention blocks of one pass share.
struct AttentionPass<B: Backend> {
    /// Batched read of every key through this pass.
    keys: KvBatchReadPlan<B>,
    /// Absolute query positions `[B, N]`, with a row's last repeated at its padding.
    ///
    /// `None` if the rows have equal histories and no padding, and no window applies. Their
    /// keys are then `[0, W + N)`, and causality is the bottom-right rule.
    queries: Option<Tensor<B, 2, Int>>,
    /// Sliding window that can exclude a key in this pass, if any.
    window: Option<NonZeroUsize>,
}

/// The mixers of a cached pass, whose rows continue from their history in a decode state.
///
/// Blocks run over the compact batch and record what they add to the caches. Nothing is
/// published here: [`Self::finish`] hands the records to the caller.
struct CachedMixers<'a, B: Backend> {
    /// Compact layout of the pass.
    batch: &'a CompactBatch<B>,
    /// Tensors of the decode state; only this pass writes them.
    tensors: &'a mut TensorDecodeState<B>,
    /// Records of the pass.
    writes: TensorStepWrites<B>,
    /// Which cache every block keeps its history in.
    kinds: Vec<CacheKind>,
    /// The layer of every block in its cache.
    slots: Vec<usize>,
    /// Working length `W_b` of every row before the pass.
    baselines: Vec<usize>,
    /// How Mamba-2 blocks evolve and record their state.
    mamba: MambaPass,
    /// What attention blocks share; `None` in a model without one.
    attention: Option<AttentionPass<B>>,
    /// Whether each block has run its mixer, and so has recorded what it adds.
    recorded: Vec<bool>,
    /// What the caller wants to know about the routers.
    routers: RouterLog<B>,
}

impl<'a, B: Backend> CachedMixers<'a, B> {
    /// Starts a pass of `model` that appends `batch` to `tensors`.
    ///
    /// # Errors
    ///
    /// Returns a cache error for another number of rows than `tensors` has, and the errors
    /// of [`MambaPass::new`].
    fn new(
        model: &NemotronHModel<B>,
        tensors: &'a mut TensorDecodeState<B>,
        batch: &'a CompactBatch<B>,
        options: &ForwardOptions,
    ) -> Result<Self> {
        let counts = batch.counts();
        let baselines = tensors.working_lengths().to_vec();
        let mamba = MambaPass::new(counts, &baselines, tensors.has_active_transaction())?;
        let writes = tensors.step(counts)?;
        // Attention and Mamba-2 blocks address separate compact caches.
        let kinds = model.cache_kinds();
        let caches = plan_cache_slots(&kinds);
        let attention = if caches.attention > 0 {
            // A window wider than every row's history can exclude nothing. Only
            // the experiment's explicit window applies; the reference ignores the
            // serialized `sliding_window`.
            let longest = longest_end(&baselines, counts);
            let window = active_window(model.config.attention_window, longest);
            let window = window.and_then(NonZeroUsize::new);
            let uniform = batch.plan().is_dense() && all_equal(&baselines) && window.is_none();
            let queries = (!uniform).then(|| batch.query_positions(&baselines));
            Some(AttentionPass {
                keys: tensors.kv_read_plan_through(&writes, KV_GROUP)?,
                queries: queries.transpose()?,
                window,
            })
        } else {
            None
        };
        Ok(Self {
            batch,
            tensors,
            writes,
            recorded: vec![false; kinds.len()],
            kinds,
            slots: caches.slots,
            baselines,
            mamba,
            attention,
            routers: RouterLog::new(options, &model.layers),
        })
    }

    /// Reads the state that every row's recurrence continues from.
    fn recurrent_state(&self, layer: usize) -> Result<NemotronMamba2State<B>> {
        let bank = self.tensors.main().recurrent(RECURRENT_GROUP)?;
        let read = bank.read_working_batch(layer)?;
        Ok(NemotronMamba2State {
            recurrent: read.matrix().clone(),
            convolution: read.convolution().clone(),
        })
    }

    /// Records the state after the last token of every row.
    fn record_state(&mut self, layer: usize, state: NemotronMamba2State<B>) {
        self.writes.push_recurrent_batch(
            RECURRENT_GROUP,
            layer,
            state.recurrent,
            state.convolution,
        );
    }

    /// Records the state after each token of every row.
    ///
    /// Row `b`'s tokens are slots `0..n_b`, so its snapshots are too.
    fn record_snapshots(&mut self, layer: usize, snapshots: &Mamba2Snapshots<B>) {
        for (row, &count) in self.batch.counts().iter().enumerate() {
            if count == 0 {
                continue;
            }
            let (matrices, convolutions) = (&snapshots.recurrent, &snapshots.convolution);
            self.writes.push_recurrent_row_snapshots(
                RECURRENT_GROUP,
                layer,
                row,
                matrices.clone().narrow(0, row, 1).narrow(1, 0, count),
                convolutions.clone().narrow(0, row, 1).narrow(1, 0, count),
            );
        }
    }

    /// Returns the records of all blocks, publishable as one step, and the routers' answers.
    ///
    /// Every layer of a decode state holds the same tokens. A block whose mixer an added
    /// layer replaced has recorded none, so this records zero keys and values for it, which
    /// nothing reads, or a recurrent state that its tokens left as it was. A decode state of
    /// an extended model works only with the same replacements.
    ///
    /// # Errors
    ///
    /// Returns cache errors for a state without the group of such a block.
    fn finish(mut self) -> Result<(TensorStepWrites<B>, Vec<RouterDiagnostics<B>>)> {
        let (rows, slots) = (self.baselines.len(), self.batch.width());
        for index in 0..self.kinds.len() {
            if self.recorded[index] {
                continue;
            }
            let layer = self.slots[index];
            match (self.kinds[index], &self.mamba) {
                (CacheKind::Attention, _) => {
                    let spec = self.tensors.main().native_kv(KV_GROUP)?.spec();
                    let shape = [rows, spec.key_value_heads(), slots, spec.head_dimension()];
                    let zeros = Tensor::zeros(shape, (self.tensors.device(), spec.dtype()));
                    self.writes
                        .push_kv_batch(KV_GROUP, layer, zeros.clone(), zeros);
                }
                (CacheKind::Recurrent, MambaPass::Terminal(_)) => {
                    let state = self.recurrent_state(layer)?;
                    self.record_state(layer, state);
                }
                (CacheKind::Recurrent, MambaPass::Snapshots) => {
                    let repeated = unchanged_snapshots(self.recurrent_state(layer)?, slots);
                    self.record_snapshots(layer, &repeated);
                }
                (CacheKind::Stateless, _) => {}
            }
        }
        Ok((self.writes, self.routers.into_diagnostics()))
    }
}

impl<B: Backend> Mixers<B> for CachedMixers<'_, B> {
    /// Continues every row's recurrence and records its new state.
    fn recur(
        &mut self,
        index: usize,
        mamba: &NemotronMamba2<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let (layer, points) = (self.slots[index], Layer::decoder(index).recurrence());
        let state = self.recurrent_state(layer)?;
        let mixed = match &self.mamba {
            MambaPass::Terminal(rows) => {
                let (mixed, next) =
                    mamba.forward_rows_with_hooks(input, rows, &state, points, hooks)?;
                self.record_state(layer, next);
                mixed
            }
            MambaPass::Snapshots => {
                let counts = self.batch.counts();
                let (mixed, snapshots) = mamba
                    .forward_rows_with_snapshots_and_hooks(input, counts, &state, points, hooks)?;
                self.record_snapshots(layer, &snapshots);
                mixed
            }
        };
        self.recorded[index] = true;
        Ok(mixed)
    }

    /// Writes the pass's keys and values ahead and attends over every row's history.
    ///
    /// Keys and values `[B, kv_heads, N, head_dim]` land in slots `[W_b, W_b + n_b)` of the
    /// full cache; attention then reads the zero-copy view `[0, max_b(W_b + n_b))`. Invalid
    /// slots (beyond a row's end) are excluded and their values zeroed, so stale bytes can
    /// never reach a row.
    ///
    /// Hooks see queries, keys, and values of the pass's own tokens before the cache is
    /// written, so later passes read an edited key or value.
    fn attend(
        &mut self,
        index: usize,
        attention: &GroupedQueryAttention<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let (layer, points) = (self.slots[index], Layer::decoder(index).self_attention());
        let shared = self
            .attention
            .as_ref()
            .ok_or_else(|| Error::Cache("Nemotron-H attention block has no KV read plan".into()))?;
        let mut projection = attention
            .project_self_with_hooks(input, points, hooks)?
            .with_hooks(points, hooks)?;
        self.tensors.write_kv_ahead(
            &mut self.writes,
            KV_GROUP,
            layer,
            projection.key.clone(),
            projection.value.clone(),
        )?;
        let tensors = &*self.tensors;
        let read = tensors.read_kv_through(&self.writes, KV_GROUP, layer, &shared.keys)?;
        let complete = read
            .retained_positions()
            .iter()
            .zip(self.baselines.iter().zip(self.batch.counts()))
            .all(|(retained, (&baseline, &count))| {
                // An idle row has no query, so the read leaves its history out.
                count == 0 || *retained == (0..baseline + count)
            });
        if !complete {
            return Err(Error::Cache(
                "Nemotron-H full attention cache unexpectedly evicted history".into(),
            ));
        }
        let segment = read
            .materialize()
            .ok_or_else(|| Error::Cache("Nemotron-H attention read returned no keys".into()))?;
        projection.key = segment.keys().clone();
        projection.value = segment.masked_values();
        let heads = attention.query_heads;
        let mask = match &shared.queries {
            Some(queries) => Some(segment.exclusion_mask(queries, heads, shared.window)?),
            None => None,
        };
        let causal = mask.is_none();
        // Full storage is chronological: slot `k` holds position `k` where it holds a key.
        let keys = || {
            let positions = segment.key_positions().clone();
            Ok(KeyAxis::chronological(
                positions,
                segment.key_valid().cloned(),
            ))
        };
        let mixed = hooks.with_keys(keys, |hooks| {
            attention.attend_cached_with_hooks(projection, mask, None, causal, points, hooks)
        })?;
        self.recorded[index] = true;
        Ok(mixed)
    }

    /// Routes the packed tokens, so that padding never reaches a router or an expert.
    fn route(
        &mut self,
        index: usize,
        moe: &NemotronHMoe<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let (batch, layer) = (self.batch, Layer::decoder(index));
        let (mixed, routed) = moe.forward_packed(input, batch, layer, hooks)?;
        let logits = &routed.router_logits;
        let kept = moe.experts_per_token;
        self.routers.record(
            index,
            || batch.to_rectangular(batch.unpack(logits.clone())?),
            || nemotron_load_balancing_loss(logits.clone().unsqueeze(), kept, None),
        )?;
        Ok(mixed)
    }
}

/// Repeats a state for each of `tokens` tokens, none of which changed it.
fn unchanged_snapshots<B: Backend>(
    state: NemotronMamba2State<B>,
    tokens: usize,
) -> Mamba2Snapshots<B> {
    let [batch, heads, rows, columns] = state.recurrent.dims();
    let [_, channels, width] = state.convolution.dims();
    Mamba2Snapshots {
        recurrent: insert_axis::<B, 4, 5, _>(state.recurrent, 1)
            .expand([batch, tokens, heads, rows, columns]),
        convolution: insert_axis::<B, 3, 4, _>(state.convolution, 1)
            .expand([batch, tokens, channels, width]),
    }
}

/// Validates devices, shapes, semantic tokens, and capacity before model work.
///
/// The shared preparation reads the mask, token IDs, and explicit positions in
/// one transfer against the working cursors (speculative transactions append
/// beyond committed lengths); this wrapper adds the model-device check and
/// Nemotron-H's bound of every appended length by `max_position_embeddings`.
pub(super) fn prepare_stateful_input<B: Backend>(
    model: &NemotronHForCausalLm<B>,
    input: &CausalLmInput<B>,
    state: &NemotronHDecodeState<B>,
    phase: StatefulPhase,
) -> Result<StatefulRows> {
    ensure_same_device(
        "nemotron_h.model",
        &model.model.embed_tokens.weight.lazy_device(),
        state.tensors.device(),
        DECODE_STATE,
    )?;
    let rows = prepare_stateful_rows(
        input,
        state.tensors.device(),
        state.tensors.working_lengths(),
        state.tensors.capacity(),
        &StatefulContract {
            names: INPUT_NAMES,
            owner: DECODE_STATE,
            vocabulary: model.config().vocab_size,
            position_limit: Some(model.config().max_position_embeddings),
            empty_rows: phase.empty_rows(),
        },
    )?;
    if exceeds_limit(
        state.tensors.working_lengths(),
        &rows.token_counts,
        model.config().max_position_embeddings,
    ) {
        return Err(Error::configuration(
            "nemotron_h.position",
            "cached length exceeds max_position_embeddings",
        ));
    }
    Ok(rows)
}

/// Derives compact cache geometry from model weights and schedule counts.
///
/// Speculative states stage attention proposals (target and MTP) in place:
/// full storage never evicts, so proposals can live at their final slots and
/// attention keeps its zero-copy write-ahead view inside transactions.
fn cache_specs<B: Backend>(
    model: &NemotronHForCausalLm<B>,
    staging_capacity: usize,
) -> Result<(
    Option<NativeKvCacheSpec>,
    Option<RecurrentStateSpec>,
    Option<NativeKvCacheSpec>,
)> {
    // The same plan numbers the blocks inside each cache (see `cached_pass`).
    let caches = plan_cache_slots(&model.model.cache_kinds());
    let attention_layers = caches.attention;
    let mamba_layers = caches.recurrent;
    let dtype = model.model.embed_tokens.weight.val().dtype();
    let staged = |spec: NativeKvCacheSpec| {
        let spec = spec.with_staging_capacity(staging_capacity);
        if staging_capacity > 0 {
            spec.with_in_place_staging()
        } else {
            spec
        }
    };
    let kv = (attention_layers > 0)
        .then(|| {
            NativeKvCacheSpec::new(
                attention_layers,
                model.config().num_key_value_heads,
                model.config().head_dim,
                KvCacheStorage::Full,
                dtype,
            )
            .map(staged)
        })
        .transpose()?;
    let recurrent = (mamba_layers > 0)
        .then(|| {
            let state_dtype = mamba_state_dtype(&model.config().mamba_ssm_cache_dtype)?;
            RecurrentStateSpec::new_with_dtypes(
                mamba_layers,
                model.config().mamba_num_heads,
                model.config().mamba_head_dim,
                model.config().ssm_state_size,
                convolution_channels(
                    model.config().mamba_num_heads,
                    model.config().mamba_head_dim,
                    model.config().n_groups,
                    model.config().ssm_state_size,
                )
                .ok_or_else(|| {
                    Error::configuration(
                        "nemotron_h.cache",
                        "convolution channel count overflows usize",
                    )
                })?,
                model.config().conv_kernel - 1,
                state_dtype,
                dtype,
            )
            .map(|spec| spec.with_staging_capacity(staging_capacity))
            .map_err(Error::from)
        })
        .transpose()?;
    let mtp = (staging_capacity > 0)
        .then_some(model.next_token_head.as_ref())
        .flatten()
        .map(|_| {
            NativeKvCacheSpec::new(
                1,
                model.config().num_key_value_heads,
                model.config().head_dim,
                KvCacheStorage::Full,
                dtype,
            )
            .map(staged)
        })
        .transpose()?;
    Ok((kv, recurrent, mtp))
}

/// Converts NVIDIA's serialized recurrent-cache dtype into Burn's runtime dtype.
fn mamba_state_dtype(name: &str) -> Result<DType> {
    match name {
        "float32" => Ok(DType::F32),
        "float16" => Ok(DType::F16),
        "bfloat16" => Ok(DType::BF16),
        _ => Err(Error::configuration(
            "nemotron_h.mamba_ssm_cache_dtype",
            format!("unsupported recurrent cache dtype {name:?}"),
        )),
    }
}

#[cfg(test)]
#[path = "decode_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "hooked_decode_tests.rs"]
mod hooked_decode_tests;
