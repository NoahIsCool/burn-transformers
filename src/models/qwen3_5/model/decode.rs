//! Cache-aware Qwen3.5/Qwen3.8 causal inference, one batched pass per call.
//!
//! Qwen's hybrid schedule has two physically different histories. A full-attention
//! layer retains every native key/value head, whereas a DeltaNet layer retains only
//! its terminal association matrix and the last `kernel - 1` convolution inputs.
//! [`Qwen3_5DecodeState`] maps model-layer indices monotonically into one cache group
//! of each kind, keeping runtime state outside Burn's parameter [`burn::module::Module`] graph.
//!
//! # Batched execution
//!
//! Every prefill or decode call runs the whole batch through each layer once.
//! The rectangular input is first arranged in the compact right-padded layout
//! of [`CompactBatch`]: row `b`'s `n_b` valid tokens occupy slots `0..n_b`,
//! slot `i` is cache position `W_b + i`, and padding consumes neither a cache
//! position, a rotary position, nor convolution history. Then, per layer:
//!
//! * full attention writes the new rotated keys and values straight into
//!   their cache slots ([`TensorDecodeState::write_kv_ahead`]) and attends over
//!   one zero-copy view of `[0, W_b + n_b)`. A batch whose rows share one
//!   cursor and token count uses the backend's bottom-right causal path with no
//!   mask; any other batch uses one `[B, 1, N, K]` exclusion plane built from
//!   cache positions and shared by every layer;
//! * DeltaNet reads every row's state at once, runs the masked chunked
//!   prefill or the recurrence over the batch, and records the new batch state.
//!
//! All writes belong to one [`TensorStepWrites`], published only after the
//! vocabulary projection succeeds; a failed call leaves every length and every
//! readable cache position unchanged (slots beyond the lengths may hold the
//! abandoned write-ahead tokens, which nothing can read).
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
//! # Speculative transactions
//!
//! Inside a transaction the step stages proposals instead of committing them.
//! Full-attention groups stage in place, so keys still attend through one
//! view. A DeltaNet recurrence cannot be rewound, so a multi-token step keeps
//! the state after every token ([`GatedDeltaNet::forward_with_snapshots`]) and
//! a later prefix commit selects the snapshot at the accepted boundary.
//!
//! [`GatedDeltaNet::forward_with_snapshots`]: crate::delta_net::GatedDeltaNet::forward_with_snapshots

use std::path::Path;

use burn::tensor::{DType, Int, Tensor, backend::Backend};

use crate::{
    CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput, Error, ForwardOptions, Result,
    architecture::{DecodeState as ArchitectureDecodeState, HookedCausalLanguageModel},
    attention::GroupedQueryAttention,
    cache::{
        CacheConfig, DecodeStateError, KvCacheStorage, NativeKvCacheSpec, RecurrentStateSpec,
        RowCopy, TensorCacheError, TensorCacheMark, TensorDecodeState, TensorStepWrites,
    },
    delta_net::{DeltaNetMode, GatedDeltaNet, GatedDeltaNetSnapshots, GatedDeltaNetState},
    intervention::{Hooks, Layer, Stack},
    layout::insert_axis,
    models::shared::{
        DeferredChecks, EmptyRows, StatefulContract, StatefulRows, ensure_same_device,
        hooked::normalize_final,
        implicit_position_ids,
        patterns::{reject_nested_attentions, with_attention_patterns},
        prepare_stateful_rows, select_hidden_with_last_columns,
        session::forward_session_operations,
        validate_logits_selection,
    },
    operations,
};

use super::{
    INPUT_NAMES, Qwen3_5ForCausalLm, Qwen3_5MtpPrediction, Qwen3_5TextModel,
    batch::{
        CachedAttention, CompactBatch, ensure_cacheable_rotary_context, uncacheable_rotary_context,
    },
    block::Mixers,
};
use crate::models::qwen3_5::{
    Qwen3_5LayerType, Qwen3_5TextConfig,
    plan::{
        self, AppendFault, StagingFault, append_end, call_rotary_context, first_context_above,
        first_staging_overflow, first_token_at_or_above, shifted_mtp_lengths, staging_requirement,
    },
};

/// Single native-KV group within either the target or MTP cache bank.
const NATIVE_KV_GROUP: usize = 0;
/// Single recurrent group containing all target DeltaNet layer states.
const RECURRENT_GROUP: usize = 0;
/// Owner named when an input tensor is on another device than the cache.
const DECODE_STATE: &str = "Qwen decode state";

/// Public stateful operation whose empty-row semantics differ intentionally.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StatefulPhase {
    /// Every prompt row must contain at least one token.
    Prefill,
    /// Finished rows may contribute zero new tokens while peers continue.
    Decode,
}

impl StatefulPhase {
    /// Returns the DeltaNet kernel appropriate for this operation.
    const fn delta_mode(self) -> DeltaNetMode {
        match self {
            Self::Prefill => DeltaNetMode::ChunkedPrefill,
            Self::Decode => DeltaNetMode::Recurrent,
        }
    }

    /// Returns the phase's policy for rows without a valid token.
    const fn empty_rows(self) -> EmptyRows {
        match self {
            Self::Prefill => EmptyRows::Reject,
            Self::Decode => EmptyRows::Permit,
        }
    }
}

/// Physical cache slot used by one layer in the Qwen hybrid schedule.
///
/// Slot numbers are dense within each cache family. For example, the schedule
/// `[DeltaNet, DeltaNet, Full, DeltaNet, Full]` maps to
/// `[DeltaNet(0), DeltaNet(1), Full(0), DeltaNet(2), Full(1)]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Qwen3_5LayerCache {
    /// Layer slot in the single recurrent DeltaNet cache group.
    DeltaNet(
        /// Dense layer slot in the recurrent group.
        usize,
    ),
    /// Layer slot in the single native-KV full-attention cache group.
    FullAttention(
        /// Dense layer slot in the native-KV group.
        usize,
    ),
}

impl Qwen3_5LayerCache {
    /// Returns the dense layer index inside the selected cache group.
    #[must_use]
    pub const fn group_layer(self) -> usize {
        match self {
            Self::DeltaNet(layer) | Self::FullAttention(layer) => layer,
        }
    }

    /// Returns the Qwen mixer family represented by this slot.
    #[must_use]
    pub const fn layer_type(self) -> Qwen3_5LayerType {
        match self {
            Self::DeltaNet(_) => Qwen3_5LayerType::LinearAttention,
            Self::FullAttention(_) => Qwen3_5LayerType::FullAttention,
        }
    }
}

/// Immutable cache geometry associated with one Qwen model instance.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Qwen3_5CacheLayout {
    /// Model-layer order mapped to dense slots within each physical cache family.
    schedule: Vec<Qwen3_5LayerCache>,
    /// Native-head geometry, present when a target layer uses full attention.
    native_kv: Option<NativeKvCacheSpec>,
    /// DeltaNet matrix and convolution geometry, present for recurrent layers.
    recurrent: Option<RecurrentStateSpec>,
    /// Separate native-KV geometry for the optional MTP prediction layers.
    mtp_native_kv: Option<NativeKvCacheSpec>,
    /// Maximum speculative suffix length retained before commit or rollback.
    staging_capacity: usize,
}

/// Qwen-specific external inference state backed by shared Burn tensor caches.
///
/// Exactly one native-KV group is allocated when the schedule contains full
/// attention, and exactly one recurrent group is allocated when it contains
/// DeltaNet. The wrapper owns only immutable layer mapping plus the generic
/// [`TensorDecodeState`]; model weights and session history never share a record.
#[derive(Debug)]
pub struct Qwen3_5DecodeState<B: Backend> {
    /// Shared physical tensors, logical cursors, and optional speculative transaction.
    tensors: TensorDecodeState<B>,
    /// Immutable family-to-cache mapping used to reject incompatible models.
    layout: Qwen3_5CacheLayout,
}

impl<B: Backend> Qwen3_5DecodeState<B> {
    /// Allocates a state whose topology exactly matches `model`, without speculative staging.
    ///
    /// Full-attention storage deliberately remains full even when `config`
    /// contains a sliding-window hint: Qwen labels these layers global and
    /// evicting their old keys would change the architecture's function.
    fn new(
        model: &Qwen3_5ForCausalLm<B>,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self> {
        Self::new_with_staging(model, config, batch_size, 0, device)
    }

    /// Allocates target and MTP banks with an equal bounded proposal suffix.
    fn new_with_staging(
        model: &Qwen3_5ForCausalLm<B>,
        config: CacheConfig,
        batch_size: usize,
        staging_capacity: usize,
        device: &B::Device,
    ) -> Result<Self> {
        if config.capacity() > model.config().max_position_embeddings {
            return Err(Error::configuration(
                "qwen3_5.decode_state.capacity",
                format!(
                    "{} exceeds max_position_embeddings {}",
                    config.capacity(),
                    model.config().max_position_embeddings
                ),
            ));
        }
        if config.capacity() > i32::MAX as usize {
            return Err(Error::configuration(
                "qwen3_5.decode_state.capacity",
                "must fit Burn's portable signed position-index range",
            ));
        }
        let layout = cache_layout(model, staging_capacity)?;
        let mut tensors = TensorDecodeState::new(config, batch_size, device)?;
        if let Some(spec) = layout.native_kv {
            let group = tensors.main_mut().add_native_kv(spec)?;
            if group != NATIVE_KV_GROUP {
                return Err(Error::Cache(format!(
                    "Qwen native-KV group index must be {NATIVE_KV_GROUP}, found {group}"
                )));
            }
        }
        if let Some(spec) = layout.recurrent {
            let group = tensors.main_mut().add_recurrent(spec)?;
            if group != RECURRENT_GROUP {
                return Err(Error::Cache(format!(
                    "Qwen recurrent group index must be {RECURRENT_GROUP}, found {group}"
                )));
            }
        }
        if let Some(spec) = layout.mtp_native_kv {
            let group = tensors.enable_mtp()?.add_native_kv(spec)?;
            if group != NATIVE_KV_GROUP {
                return Err(Error::Cache(format!(
                    "Qwen MTP native-KV group index must be {NATIVE_KV_GROUP}, found {group}"
                )));
            }
        }
        Ok(Self { tensors, layout })
    }

    /// Borrows the generic tensor state for cache inspection.
    #[must_use]
    pub const fn tensor_state(&self) -> &TensorDecodeState<B> {
        &self.tensors
    }

    /// Returns one model layer's deterministic physical-cache mapping.
    #[must_use]
    pub fn layer_cache(&self, model_layer: usize) -> Option<Qwen3_5LayerCache> {
        self.layout.schedule.get(model_layer).copied()
    }

    /// Returns the number of full-attention layers sharing the native-KV group.
    #[must_use]
    pub fn full_attention_layer_count(&self) -> usize {
        self.layout.native_kv.map_or(0, NativeKvCacheSpec::layers)
    }

    /// Returns the number of DeltaNet layers sharing the recurrent group.
    #[must_use]
    pub fn delta_net_layer_count(&self) -> usize {
        self.layout.recurrent.map_or(0, RecurrentStateSpec::layers)
    }

    /// Returns the number of independently cached full-attention MTP layers.
    #[must_use]
    pub fn mtp_layer_count(&self) -> usize {
        self.layout
            .mtp_native_kv
            .map_or(0, NativeKvCacheSpec::layers)
    }

    /// Returns the configured per-row speculative suffix capacity.
    #[must_use]
    pub const fn staging_capacity(&self) -> usize {
        self.layout.staging_capacity
    }

    /// Begins an atomic target-plus-MTP proposal suffix.
    pub fn mark(&mut self) -> Result<TensorCacheMark> {
        self.tensors.begin_transaction().map_err(Into::into)
    }

    /// Atomically retains independent prefixes from the target and shifted MTP suffixes.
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

    /// Discards all target and MTP tensors staged since `mark`.
    pub fn rollback(&mut self, mark: TensorCacheMark) -> Result<()> {
        self.tensors.rollback(mark).map_err(Into::into)
    }

    /// Verifies that cached geometry and layer ordering belong to `model`.
    pub(super) fn validate_for_model(&self, model: &Qwen3_5ForCausalLm<B>) -> Result<()> {
        let expected = cache_layout(model, self.layout.staging_capacity)?;
        if self.layout != expected {
            return Err(Error::Cache(
                "Qwen decode state was created for an incompatible model layout".into(),
            ));
        }
        let bank = self.tensors.main();
        let expected_native_groups = usize::from(expected.native_kv.is_some());
        let expected_recurrent_groups = usize::from(expected.recurrent.is_some());
        if bank.native_kv_count() != expected_native_groups
            || bank.recurrent_count() != expected_recurrent_groups
        {
            return Err(Error::Cache(
                "Qwen decode state cache-group count no longer matches its layout".into(),
            ));
        }
        if let Some(spec) = expected.native_kv
            && bank.native_kv(NATIVE_KV_GROUP)?.spec() != spec
        {
            return Err(Error::Cache(
                "Qwen native-KV cache geometry differs from the model".into(),
            ));
        }
        if let Some(spec) = expected.recurrent
            && bank.recurrent(RECURRENT_GROUP)?.spec() != spec
        {
            return Err(Error::Cache(
                "Qwen recurrent cache geometry differs from the model".into(),
            ));
        }
        match (expected.mtp_native_kv, self.tensors.mtp()) {
            (None, None) => {}
            (Some(spec), Some(bank))
                if bank.native_kv_count() == 1
                    && bank.recurrent_count() == 0
                    && bank.native_kv(NATIVE_KV_GROUP)?.spec() == spec => {}
            _ => {
                return Err(Error::Cache(
                    "Qwen MTP cache geometry differs from the model".into(),
                ));
            }
        }
        Ok(())
    }
}

impl<B: Backend> ArchitectureDecodeState<B> for Qwen3_5DecodeState<B> {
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

    /// Truncates target history and bounds shifted MTP history by `target_length - 1`.
    ///
    /// Shared cache validation rejects unavailable recurrent snapshots or an
    /// invalid row count before any prefix is committed.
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
        // Verified: row `b` keeps exactly `min(mtp_b, target_b - 1)` entries.
        let mtp_lengths = shifted_mtp_lengths(lengths, current_mtp);
        self.tensors
            .truncate_prefixes(lengths, &mtp_lengths)
            .map_err(Into::into)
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

    /// Returns `true`: single tokens and chunks evaluate one DeltaNet recurrence.
    fn decode_matches_prefill(&self) -> bool {
        true
    }

    /// Restores a state saved from the same model identity and geometry.
    fn load(&mut self, path: &Path, identity: &str) -> Result<()> {
        self.tensors.load(path, identity).map_err(Into::into)
    }

    forward_session_operations!(tensors);
}

impl<B: Backend> CausalLanguageModel<B> for Qwen3_5ForCausalLm<B> {
    /// Hybrid topology used to allocate and validate inference state.
    type Config = Qwen3_5TextConfig;
    /// External target and optional MTP cache state for one inference session.
    type State = Qwen3_5DecodeState<B>;

    /// Delegates to the stateless family graph without allocating or mutating decode history.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        Qwen3_5ForCausalLm::forward(self, input, options)
    }

    /// Allocates external Qwen hybrid cache groups after validating model/device geometry.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        Qwen3_5DecodeState::new(self, config, batch_size, device)
    }

    /// Evaluates prompt rows with at least one valid token and commits all cache writes together.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_with_decode_state(input, state, options, StatefulPhase::Prefill)
    }

    /// Appends valid tokens while fully masked rows retain their state and return zero outputs.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_with_decode_state(input.into(), state, options, StatefulPhase::Decode)
    }
}

impl<B: Backend> HookedCausalLanguageModel<B> for Qwen3_5ForCausalLm<B> {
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

impl<B: Backend> Qwen3_5ForCausalLm<B> {
    /// Allocates the batch-one transactional state required by MTP speculation.
    ///
    /// A cycle verifies the target lead token plus up to `K` drafts in one
    /// pass, staging `K + 1` target tokens, and re-runs the MTP layer over the
    /// accepted pairs, staging at most `K + 1` MTP tokens. Both banks use
    /// independent logical cursors and an atomic prefix commit.
    pub fn new_speculative_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        max_draft_tokens: usize,
        device: &B::Device,
    ) -> Result<Qwen3_5DecodeState<B>> {
        if batch_size != 1 {
            return Err(Error::Generation(format!(
                "Qwen MTP speculative decoding supports batch size one, found {batch_size}"
            )));
        }
        if max_draft_tokens == 0 {
            return Err(Error::Generation(
                "Qwen MTP max_draft_tokens must be greater than zero".into(),
            ));
        }
        if self.mtp.is_none() {
            return Err(Error::Generation(
                "Qwen model has no configured MTP prediction layer".into(),
            ));
        }
        if self.mtp.as_ref().is_some_and(|mtp| mtp.layers.len() != 1) {
            return Err(Error::BackendCapability(
                "cached Qwen MTP currently supports the released single-layer auxiliary graph"
                    .into(),
            ));
        }
        // Verified: the staging capacity is exactly `K + 1` and fits the cache.
        let staging = match staging_requirement(max_draft_tokens, config.capacity()) {
            Ok(staging) => staging,
            Err(StagingFault::Overflow) => {
                return Err(Error::Generation(
                    "Qwen MTP staging capacity overflows usize".into(),
                ));
            }
            Err(StagingFault::ExceedsAvailable { required }) => {
                return Err(Error::Generation(format!(
                    "Qwen MTP needs staging capacity {required}, exceeding cache capacity {}",
                    config.capacity()
                )));
            }
        };
        Qwen3_5DecodeState::new_with_staging(self, config, batch_size, staging, device)
    }

    /// Evaluates shifted MTP inputs against its independent incremental KV cache.
    ///
    /// Pair `j` combines `next_token_ids[0, j] = x_(t+1)` with the hidden state
    /// `h_t` that preceded it (see [`Self::forward_mtp`]); all pairs of one call
    /// append consecutively to the MTP cache, inside or outside a transaction.
    /// Prefill passes the shifted prompt pairs; speculative verification passes
    /// the accepted target pairs; drafting passes one pair per step whose
    /// hidden state is the previous MTP output, as the released runtime does.
    /// `step` selects the MTP layer `step mod mtp_num_hidden_layers`.
    /// Hooks and added layers do not run here.
    pub fn forward_mtp_cached(
        &self,
        next_token_ids: Tensor<B, 2, Int>,
        target_or_mtp_hidden: Tensor<B, 3>,
        position_ids: Option<Tensor<B, 2, Int>>,
        step: usize,
        state: &mut Qwen3_5DecodeState<B>,
    ) -> Result<Qwen3_5MtpPrediction<B>> {
        self.forward_mtp_cached_inner(
            next_token_ids,
            target_or_mtp_hidden,
            position_ids,
            step,
            state,
            false,
        )
    }

    /// Runs [`Self::forward_mtp_cached`] on host token IDs with implicit positions.
    ///
    /// The speculative decoder already holds its tokens on the host, so they
    /// are range-checked there and the call needs no device-to-host readback
    /// at all (the public entry point must read device token IDs back once).
    pub(super) fn forward_mtp_host_tokens(
        &self,
        tokens: &[u32],
        target_or_mtp_hidden: Tensor<B, 3>,
        step: usize,
        state: &mut Qwen3_5DecodeState<B>,
    ) -> Result<Qwen3_5MtpPrediction<B>> {
        let vocabulary = self.config().vocab_size;
        if let Some(index) = first_token_at_or_above(tokens, vocabulary) {
            return Err(Error::shape(
                INPUT_NAMES.token_ids,
                format!("token values in 0..{vocabulary}"),
                tokens[index].to_string(),
            ));
        }
        let values = tokens.iter().copied().map(i64::from).collect::<Vec<_>>();
        let ids = Tensor::from_data(
            burn::tensor::TensorData::new(values, [1, tokens.len()]),
            state.tensors.device(),
        );
        self.forward_mtp_cached_inner(ids, target_or_mtp_hidden, None, step, state, true)
    }

    /// Shared body of the cached MTP entry points.
    ///
    /// `host_validated` skips the device range check of token IDs that the
    /// caller already checked on the host.
    fn forward_mtp_cached_inner(
        &self,
        next_token_ids: Tensor<B, 2, Int>,
        target_or_mtp_hidden: Tensor<B, 3>,
        position_ids: Option<Tensor<B, 2, Int>>,
        step: usize,
        state: &mut Qwen3_5DecodeState<B>,
        host_validated: bool,
    ) -> Result<Qwen3_5MtpPrediction<B>> {
        state.validate_for_model(self)?;
        let mtp = self.mtp.as_ref().ok_or_else(|| {
            Error::Generation("Qwen model has no configured MTP prediction layer".into())
        })?;
        let [batch, sequence] = next_token_ids.dims();
        if batch != 1 || batch != state.tensors.batch_size() || sequence == 0 {
            return Err(Error::shape(
                "qwen.mtp.next_token_ids",
                "[1, nonzero_sequence] matching a batch-one decode state",
                format!("[{batch}, {sequence}]"),
            ));
        }
        let device = state.tensors.device().clone();
        ensure_same_device(
            "qwen.mtp.next_token_ids",
            &next_token_ids.device(),
            &device,
            DECODE_STATE,
        )?;
        ensure_same_device(
            "qwen.mtp.hidden_state",
            &target_or_mtp_hidden.device(),
            &device,
            DECODE_STATE,
        )?;
        let baseline = state
            .tensors
            .mtp_working_lengths()
            .and_then(|lengths| lengths.first().copied())
            .ok_or_else(|| Error::Cache("Qwen MTP working metadata is not enabled".into()))?;
        // Verified: the MTP cache end `baseline + sequence`, within capacity.
        let end = match append_end(baseline, sequence, state.tensors.capacity()) {
            Ok(end) => end,
            Err(AppendFault::Overflow) => {
                return Err(Error::Generation(
                    "Qwen MTP logical position overflows usize".into(),
                ));
            }
            Err(AppendFault::ExceedsCapacity { requested }) => {
                return Err(
                    TensorCacheError::Metadata(DecodeStateError::CapacityExceeded {
                        sequence: 0,
                        requested,
                        capacity: state.tensors.capacity(),
                    })
                    .into(),
                );
            }
        };
        // Tokens and explicit positions share one readback; implicit positions
        // `baseline..end` need none because their extent is known on the host,
        // and host-validated tokens none at all.
        let mut checks = DeferredChecks::new();
        if !host_validated {
            checks.values_below(
                &next_token_ids,
                self.config().vocab_size,
                INPUT_NAMES.token_ids,
                "token",
            );
        }
        let (positions, explicit_range) = match position_ids {
            Some(positions) => {
                if positions.dims() != [1, sequence] {
                    return Err(Error::shape(
                        "qwen.mtp.position_ids",
                        format!("[1, {sequence}]"),
                        format!("{:?}", positions.dims()),
                    ));
                }
                ensure_same_device(
                    "qwen.mtp.position_ids",
                    &positions.device(),
                    &device,
                    DECODE_STATE,
                )?;
                let range = checks.values_below(
                    &positions,
                    self.config().max_position_embeddings,
                    INPUT_NAMES.position_ids,
                    "position",
                );
                (positions, Some(range))
            }
            None => (
                implicit_position_ids(baseline, sequence, &device, INPUT_NAMES.position_ids)?,
                None,
            ),
        };
        let readout = checks.run("qwen.mtp")?;
        let evaluated_context = match explicit_range {
            Some(range) => readout.context(range, INPUT_NAMES.position_ids)?,
            None => end,
        };
        ensure_cacheable_rotary_context(self.model.rope, evaluated_context, "Qwen")?;
        // One call writes one MTP layer, so a step covers the whole MTP group
        // only for the released single-layer graph.
        if mtp.layers.len() != 1 {
            return Err(Error::BackendCapability(
                "cached Qwen MTP currently supports the released single-layer auxiliary graph"
                    .into(),
            ));
        }
        let layer_index = step % mtp.layers.len();
        let layout = CompactBatch::new(&[(0..sequence).collect()], sequence, &[baseline], &device)?;
        let embedding = self.model.embed_tokens.forward(next_token_ids);
        let hidden = mtp.fuse(embedding, target_or_mtp_hidden)?;
        let writes = state.tensors.mtp_step(&[sequence])?;
        let attention = CachedAttention::new(
            self.model.rope,
            evaluated_context,
            positions,
            hidden.dtype(),
            &state.tensors,
            &writes,
            NATIVE_KV_GROUP,
        )?;
        let schedule = [Qwen3_5LayerCache::FullAttention(layer_index)];
        let mut mixers = CachedMixers {
            layout: &layout,
            tensors: &mut state.tensors,
            writes,
            schedule: &schedule,
            attention: Some(attention),
            delta: DeltaStep::Terminal(DeltaNetMode::Recurrent),
            recorded: vec![false],
        };
        // Without hooks, nobody sees that the head runs its block as number zero.
        let hidden = mtp.layers[layer_index].run(hidden, 0, &mut mixers, &mut Hooks::new())?;
        let writes = mixers.finish()?;
        let hidden = mtp.norm.forward(hidden);
        let logits = self.project_hidden(hidden.clone())?;
        state.tensors.publish_step(writes)?;
        Ok(Qwen3_5MtpPrediction {
            logits,
            hidden_state: hidden,
        })
    }

    /// Aligns a fresh MTP cache with an already-prefilled target prompt.
    ///
    /// For prompt tokens `x_0..x_(L-1)` and target states `h_0..h_(L-1)`, the
    /// auxiliary cache receives exactly the shifted `L-1` pairs
    /// `(x_(i+1), h_i)`. Therefore its committed cursor is one behind the target
    /// cursor at every speculative-cycle boundary. Hooks and added layers do not run here.
    pub fn prefill_mtp_cache(
        &self,
        prompt_token_ids: Tensor<B, 2, Int>,
        target_final_hidden_states: Tensor<B, 3>,
        state: &mut Qwen3_5DecodeState<B>,
    ) -> Result<()> {
        state.validate_for_model(self)?;
        if state.tensors.has_active_transaction() {
            return Err(TensorCacheError::TransactionActive {
                operation: "prefill Qwen MTP cache",
            }
            .into());
        }
        let [batch, sequence] = prompt_token_ids.dims();
        if batch != 1
            || sequence == 0
            || target_final_hidden_states.dims() != [1, sequence, self.config().hidden_size]
        {
            return Err(Error::shape(
                "qwen.mtp.prefill",
                format!(
                    "token IDs [1, L] and target hidden states [1, L, {}] for L > 0",
                    self.config().hidden_size
                ),
                format!(
                    "tokens={:?}, hidden={:?}",
                    prompt_token_ids.dims(),
                    target_final_hidden_states.dims()
                ),
            ));
        }
        if state.tensors.lengths() != [sequence] {
            return Err(Error::Cache(format!(
                "Qwen target cache length must equal MTP prefill prompt length {sequence}, found {:?}",
                state.tensors.lengths()
            )));
        }
        if state.tensors.mtp_lengths() != Some([0].as_slice()) {
            return Err(Error::Cache(
                "Qwen MTP prefill requires a fresh auxiliary cache".into(),
            ));
        }
        if sequence == 1 {
            return Ok(());
        }
        let shifted_tokens = prompt_token_ids.narrow(1, 1, sequence - 1);
        let shifted_hidden = target_final_hidden_states.narrow(1, 0, sequence - 1);
        self.forward_mtp_cached(shifted_tokens, shifted_hidden, None, 0, state)?;
        Ok(())
    }

    /// Evaluates a rectangular prompt/decode segment and appends only valid tokens.
    ///
    /// If row `b` has working length `W_b`, its `i`th valid implicit position
    /// is `W_b + i` and its full-attention query can see keys `j <= W_b + i`.
    /// Padded positions and every position of a row without valid tokens
    /// return zeros and leave that row's cache untouched. `options.attentions`
    /// captures the pattern of every full-attention block over the cache
    /// positions of the longest row.
    fn forward_with_decode_state(
        &self,
        input: CausalLmInput<B>,
        state: &mut Qwen3_5DecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
    ) -> Result<CausalLmOutput<B>> {
        if !options.attentions {
            return self.cached_forward(input, state, options, phase, false);
        }
        let patterns = self.model.attention_patterns()?;
        let rows = self.check_call(&input, state, options, phase)?;
        if rows.is_inactive() {
            let device = state.tensors.device();
            let mut output = self.inactive_output(&rows, options, options.hidden_states, device)?;
            output.attentions = self.inactive_attentions(&rows, &state.tensors);
            return Ok(output);
        }
        with_attention_patterns(patterns, options, |options, hooks| {
            self.append_rows(&input, &rows, state, CachedCall::new(options, phase), hooks)
        })
    }

    /// Evaluates one cached call as a pass of `hooks`.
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
        state: &mut Qwen3_5DecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        hooks.discard_results();
        reject_nested_attentions(options)?;
        let rows = self.check_call(&input, state, options, phase)?;
        self.append_rows(&input, &rows, state, CachedCall::new(options, phase), hooks)
    }

    /// Runs one batched cached call; `keep_final_hidden` also returns the final states.
    ///
    /// `final_hidden_state` is filled when either `options.hidden_states` or
    /// `keep_final_hidden` is set; speculative verification uses the latter to
    /// read every verified position's state without the per-layer trace. Hooks do
    /// not run here, and `options.attentions` is ignored.
    pub(super) fn cached_forward(
        &self,
        input: CausalLmInput<B>,
        state: &mut Qwen3_5DecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
        keep_final_hidden: bool,
    ) -> Result<CausalLmOutput<B>> {
        let rows = self.check_call(&input, state, options, phase)?;
        let call = CachedCall {
            keep_final: options.hidden_states || keep_final_hidden,
            ..CachedCall::new(options, phase)
        };
        self.append_rows(&input, &rows, state, call, &mut Hooks::new())
    }

    /// Validates one call against the model, the state, and the options.
    fn check_call(
        &self,
        input: &CausalLmInput<B>,
        state: &Qwen3_5DecodeState<B>,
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
        input: &CausalLmInput<B>,
        rows: &StatefulRows,
        state: &mut Qwen3_5DecodeState<B>,
        call: CachedCall<'_>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let device = state.tensors.device().clone();
        if rows.is_inactive() {
            // Every row is finished: an exact no-op with zero outputs.
            hooks.skip_columns(rows.sequence)?;
            return self.inactive_output(rows, call.options, call.keep_final, &device);
        }
        ensure_staging_room(
            &state.tensors,
            &rows.token_counts,
            state.layout.staging_capacity,
        )?;
        let input = CompactInput::new(input, rows, state.tensors.working_lengths(), &device)?;
        let layout = &input.layout;
        let (output, writes) = hooks.run_pass(
            || self.activation_points(),
            || layout.pass_layout(&rows.valid_indices, &device),
            |hooks| {
                let pass = self.model.run_cached(&input, state, call, hooks)?;
                let selected = layout.select(
                    pass.hidden.clone(),
                    &call.options.logits,
                    rows.last_columns(),
                )?;
                let output = CausalLmOutput {
                    logits: self.project_hidden(selected)?,
                    final_hidden_state: call.keep_final.then(|| layout.restore(pass.hidden)),
                    hidden_states: pass
                        .hidden_states
                        .into_iter()
                        .map(|hidden| layout.restore(hidden))
                        .collect(),
                    attentions: Vec::new(),
                    routers: Vec::new(),
                    load_balancing_loss: None,
                };
                Ok((output, pass.writes))
            },
        )?;
        state.tensors.publish_step(writes)?;
        Ok(output)
    }

    /// Returns the zero outputs of a call in which no row appends a token.
    ///
    /// No layer is evaluated and no cache changes. Qwen's vocabulary
    /// projections have no bias, so zero hidden states give exact zero logits.
    fn inactive_output(
        &self,
        rows: &StatefulRows,
        options: &ForwardOptions,
        keep_final: bool,
        device: &B::Device,
    ) -> Result<CausalLmOutput<B>> {
        let zeros = Tensor::<B, 3>::zeros(
            [rows.batch, rows.sequence, self.config().hidden_size],
            (device, self.model.embed_tokens.weight.val().dtype()),
        );
        let selected =
            select_hidden_with_last_columns(zeros.clone(), rows.last_columns(), &options.logits)?;
        let hidden_states = if options.hidden_states {
            vec![zeros.clone(); self.model.layers.len() + 2]
        } else {
            Vec::new()
        };
        Ok(CausalLmOutput {
            logits: self.project_hidden(selected)?,
            final_hidden_state: keep_final.then_some(zeros),
            hidden_states,
            attentions: Vec::new(),
            routers: Vec::new(),
            load_balancing_loss: None,
        })
    }

    /// Returns the zero attention probabilities of a call in which no row appends a token.
    ///
    /// Every full-attention block gets `[batch, head, token, position]`, as in any other
    /// call, over the cache positions of the longest row.
    fn inactive_attentions(
        &self,
        rows: &StatefulRows,
        tensors: &TensorDecodeState<B>,
    ) -> Vec<Tensor<B, 4>> {
        let positions = tensors.working_lengths().iter().copied().max().unwrap_or(0);
        let dtype = self.model.embed_tokens.weight.val().dtype();
        let blocks = self.model.layers.iter();
        blocks
            .filter(|block| block.layer_type == Qwen3_5LayerType::FullAttention)
            .filter_map(|block| block.self_attn.as_ref())
            .map(|attention| {
                let shape = [rows.batch, attention.query_heads, rows.sequence, positions];
                let dtype = attention.precision_mode.matrix_dtype(dtype);
                operations::zeros(shape, (tensors.device(), dtype))
            })
            .collect()
    }
}

/// What one cached call was asked for.
#[derive(Debug, Clone, Copy)]
struct CachedCall<'o> {
    /// Options of the caller.
    options: &'o ForwardOptions,
    /// Prefill or decode.
    phase: StatefulPhase,
    /// Whether to return the final hidden states.
    keep_final: bool,
}

impl<'o> CachedCall<'o> {
    /// Asks for what `options` name.
    const fn new(options: &'o ForwardOptions, phase: StatefulPhase) -> Self {
        Self {
            options,
            phase,
            keep_final: options.hidden_states,
        }
    }
}

/// The input of one cached call, arranged as a compact block.
struct CompactInput<B: Backend> {
    /// Which slot holds which of the caller's columns.
    layout: CompactBatch<B>,
    /// Token IDs `[B, N]`.
    tokens: Tensor<B, 2, Int>,
    /// Rotary positions `[B, N]`: the caller's, or else the cache positions.
    positions: Tensor<B, 2, Int>,
    /// Largest rotary context that a row of the call evaluates.
    context: usize,
}

impl<B: Backend> CompactInput<B> {
    /// Arranges the validated `rows` of `input`, which append to `lengths` cached tokens.
    fn new(
        input: &CausalLmInput<B>,
        rows: &StatefulRows,
        lengths: &[usize],
        device: &B::Device,
    ) -> Result<Self> {
        let layout = CompactBatch::new(&rows.valid_indices, rows.sequence, lengths, device)?;
        // Padding slots are evaluated (and discarded), so they carry token 0
        // and position 0 instead of the caller's arbitrary sentinels.
        let tokens = layout.compact(&input.token_ids, 0);
        let positions = match &input.position_ids {
            Some(positions) => layout.compact(positions, 0),
            None => layout.cache_positions().clone(),
        };
        // Every active context is within the cacheable range, where rotary
        // frequencies do not depend on the context, so the largest serves all
        // rows (verified: the maximum active context, or one).
        let context = call_rotary_context(&rows.token_counts, &rows.evaluated_contexts);
        Ok(Self {
            layout,
            tokens,
            positions,
            context,
        })
    }
}

/// Compact outputs and unpublished cache writes of one batched pass.
struct CachedPass<B: Backend> {
    /// Final-normalized compact hidden states `[B, N, hidden]`.
    hidden: Tensor<B, 3>,
    /// Embedding, every block output, and the normalized output, when requested.
    hidden_states: Vec<Tensor<B, 3>>,
    /// Every layer's cache update, published by the caller after projection.
    writes: TensorStepWrites<B>,
}

impl<B: Backend> Qwen3_5TextModel<B> {
    /// Runs every block once over the compact `input` and records its cache writes.
    ///
    /// Emits [`Self::activation_points`]. Nothing is published here.
    fn run_cached(
        &self,
        input: &CompactInput<B>,
        state: &mut Qwen3_5DecodeState<B>,
        call: CachedCall<'_>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CachedPass<B>> {
        let Qwen3_5DecodeState { tensors, layout } = state;
        let schedule = layout.schedule.as_slice();
        if schedule.len() != self.layers.len() {
            return Err(Error::Cache(format!(
                "Qwen cache schedule has {} entries for {} model layers",
                schedule.len(),
                self.layers.len()
            )));
        }
        let hidden = self.embed_tokens.forward(input.tokens.clone());
        let mut hidden = hooks.apply(Stack::Decoder.embedding(), hidden)?;
        let mut mixers = CachedMixers::new(tensors, schedule, &input.layout, call.phase)?;
        if schedule
            .iter()
            .any(|slot| matches!(slot, Qwen3_5LayerCache::FullAttention(_)))
        {
            mixers.attention = Some(CachedAttention::new(
                self.rope,
                input.context,
                input.positions.clone(),
                hidden.dtype(),
                mixers.tensors,
                &mixers.writes,
                NATIVE_KV_GROUP,
            )?);
        }
        let retain = call.options.hidden_states;
        let mut hidden_states = Vec::new();
        for (index, block) in self.layers.iter().enumerate() {
            if retain {
                hidden_states.push(hidden.clone());
            }
            hidden = block.run(hidden, index, &mut mixers, hooks)?;
        }
        if retain {
            hidden_states.push(hidden.clone());
        }
        let writes = mixers.finish()?;
        let hidden = normalize_final(&self.norm, hidden, hooks)?;
        if retain {
            hidden_states.push(hidden.clone());
        }
        Ok(CachedPass {
            hidden,
            hidden_states,
            writes,
        })
    }
}

/// How a DeltaNet layer evolves and records its recurrent state in one step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeltaStep {
    /// Run the given kernel and record every row's terminal state.
    Terminal(
        /// Kernel that evolves the state: chunked prefill or token-by-token recurrence.
        DeltaNetMode,
    ),
    /// Run the recurrence and record every row's state after each token.
    Snapshots,
}

/// The mixers of a cached pass, whose rows continue from their history in a decode state.
///
/// Blocks run over the compact batch and record what they add to the cache. Nothing is
/// published here: [`Self::finish`] hands the records to the caller.
struct CachedMixers<'a, B: Backend> {
    /// Compact layout of the pass.
    layout: &'a CompactBatch<B>,
    /// Tensors of the decode state; only this pass writes them.
    tensors: &'a mut TensorDecodeState<B>,
    /// Records of the pass.
    writes: TensorStepWrites<B>,
    /// Cache slot of every block.
    schedule: &'a [Qwen3_5LayerCache],
    /// What the full-attention blocks share; `None` in a pass without one.
    attention: Option<CachedAttention<B>>,
    /// How DeltaNet blocks evolve and record their state.
    delta: DeltaStep,
    /// Whether each block has run its mixer, and so has recorded what it adds.
    recorded: Vec<bool>,
}

impl<'a, B: Backend> CachedMixers<'a, B> {
    /// Starts a pass that appends the compact `layout` to `tensors`, still without attention.
    ///
    /// # Errors
    ///
    /// Returns a cache error for another number of rows than `tensors` has.
    fn new(
        tensors: &'a mut TensorDecodeState<B>,
        schedule: &'a [Qwen3_5LayerCache],
        layout: &'a CompactBatch<B>,
        phase: StatefulPhase,
    ) -> Result<Self> {
        // A recurrence cannot be rewound, so a staged multi-token step keeps
        // the state after every token for a later prefix commit.
        let several = layout.counts().iter().any(|&count| count > 1);
        let delta = if tensors.has_active_transaction() && several {
            DeltaStep::Snapshots
        } else {
            DeltaStep::Terminal(phase.delta_mode())
        };
        Ok(Self {
            layout,
            writes: tensors.step(layout.counts())?,
            tensors,
            schedule,
            attention: None,
            delta,
            recorded: vec![false; schedule.len()],
        })
    }

    /// Returns the cache layer of block `index`, whose mixer has the given type.
    ///
    /// # Errors
    ///
    /// Returns a cache error for a block without a slot or with one of the other type.
    fn cache_layer(&self, index: usize, mixer: Qwen3_5LayerType) -> Result<usize> {
        let slot = self.schedule.get(index).copied().ok_or_else(|| {
            Error::Cache(format!("Qwen cache schedule has no slot for layer {index}"))
        })?;
        if slot.layer_type() != mixer {
            return Err(Error::Cache(format!(
                "Qwen layer type {mixer:?} was mapped to incompatible cache slot {slot:?}"
            )));
        }
        Ok(slot.group_layer())
    }

    /// Reads the state that every row's recurrence continues from.
    fn recurrent_state(&self, cache_layer: usize) -> Result<GatedDeltaNetState<B>> {
        let bank = self.tensors.main().recurrent(RECURRENT_GROUP)?;
        let read = bank.read_working_batch(cache_layer)?;
        Ok(GatedDeltaNetState {
            convolution: read.convolution().clone(),
            recurrent: read.matrix().clone(),
        })
    }

    /// Records the state after the last token of every row.
    fn record_state(&mut self, cache_layer: usize, state: GatedDeltaNetState<B>) {
        self.writes.push_recurrent_batch(
            RECURRENT_GROUP,
            cache_layer,
            state.recurrent,
            state.convolution,
        );
    }

    /// Records the state after each token of every row.
    ///
    /// Row `b`'s tokens are slots `0..n_b`, so its snapshots are too.
    fn record_snapshots(&mut self, cache_layer: usize, snapshots: &GatedDeltaNetSnapshots<B>) {
        for (row, &count) in self.layout.counts().iter().enumerate() {
            if count == 0 {
                continue;
            }
            let (matrices, convolutions) = (&snapshots.recurrent, &snapshots.convolution);
            self.writes.push_recurrent_row_snapshots(
                RECURRENT_GROUP,
                cache_layer,
                row,
                matrices.clone().narrow(0, row, 1).narrow(1, 0, count),
                convolutions.clone().narrow(0, row, 1).narrow(1, 0, count),
            );
        }
    }

    /// Returns the records of all blocks, publishable as one step.
    ///
    /// Every layer of a decode state holds the same tokens. A block whose mixer an added
    /// layer replaced has recorded none, so this records zero keys and values for it, which
    /// nothing reads, or a recurrent state that its tokens left as it was. A decode state of
    /// an extended model works only with the same replacements.
    ///
    /// # Errors
    ///
    /// Returns cache errors for a state without the group of such a block.
    fn finish(mut self) -> Result<TensorStepWrites<B>> {
        let [batch, slots] = self.layout.cache_positions().dims();
        for (index, slot) in self.schedule.iter().enumerate() {
            if self.recorded[index] {
                continue;
            }
            match *slot {
                Qwen3_5LayerCache::FullAttention(layer) => {
                    let spec = self.tensors.main().native_kv(NATIVE_KV_GROUP)?.spec();
                    let shape = [batch, spec.key_value_heads(), slots, spec.head_dimension()];
                    let zeros = Tensor::zeros(shape, (self.tensors.device(), spec.dtype()));
                    self.writes
                        .push_kv_batch(NATIVE_KV_GROUP, layer, zeros.clone(), zeros);
                }
                Qwen3_5LayerCache::DeltaNet(layer) => {
                    let state = self.recurrent_state(layer)?;
                    match self.delta {
                        DeltaStep::Terminal(_) => self.record_state(layer, state),
                        DeltaStep::Snapshots => {
                            let repeated = unchanged_snapshots(state, slots);
                            self.record_snapshots(layer, &repeated);
                        }
                    }
                }
            }
        }
        Ok(self.writes)
    }
}

impl<B: Backend> Mixers<B> for CachedMixers<'_, B> {
    /// Continues every row's recurrence and records its new state.
    ///
    /// Padding slots are masked, so they neither update the matrix nor enter
    /// the convolution history, and inactive rows keep their state.
    fn recur(
        &mut self,
        index: usize,
        mixer: &GatedDeltaNet<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let cache_layer = self.cache_layer(index, Qwen3_5LayerType::LinearAttention)?;
        let points = Layer::decoder(index).recurrence();
        let mut state = self.recurrent_state(cache_layer)?;
        let mask = self.layout.token_mask();
        let mask = mask.as_ref();
        let mixed = match self.delta {
            DeltaStep::Terminal(mode) => {
                let mixed = mixer
                    .forward_with_state_and_hooks(input, mask, &mut state, mode, points, hooks)?;
                self.record_state(cache_layer, state);
                mixed
            }
            DeltaStep::Snapshots => {
                let (mixed, snapshots) = mixer
                    .forward_with_snapshots_and_hooks(input, mask, &mut state, points, hooks)?;
                self.record_snapshots(cache_layer, &snapshots);
                mixed
            }
        };
        self.recorded[index] = true;
        Ok(mixed)
    }

    /// Attends over every row's cached keys and its own, which this writes into the cache.
    fn attend(
        &mut self,
        index: usize,
        attention: &GroupedQueryAttention<B>,
        input: Tensor<B, 3>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let cache_layer = self.cache_layer(index, Qwen3_5LayerType::FullAttention)?;
        let shared = self.attention.as_mut().ok_or_else(|| {
            Error::Cache("Qwen full-attention layer has no cached attention step".into())
        })?;
        let mixed = shared.attend_with_hooks(
            attention,
            input,
            cache_layer,
            self.layout,
            self.tensors,
            &mut self.writes,
            Layer::decoder(index).self_attention(),
            hooks,
        )?;
        self.recorded[index] = true;
        Ok(mixed)
    }
}

/// Repeats a state for each of `tokens` tokens, none of which changed it.
fn unchanged_snapshots<B: Backend>(
    state: GatedDeltaNetState<B>,
    tokens: usize,
) -> GatedDeltaNetSnapshots<B> {
    let [batch, heads, rows, columns] = state.recurrent.dims();
    let [_, channels, width] = state.convolution.dims();
    GatedDeltaNetSnapshots {
        recurrent: insert_axis::<B, 4, 5, _>(state.recurrent, 1)
            .expand([batch, tokens, heads, rows, columns]),
        convolution: insert_axis::<B, 3, 4, _>(state.convolution, 1)
            .expand([batch, tokens, channels, width]),
    }
}

/// Builds the model-layer mapping and homogeneous cache specifications.
///
/// Full-attention groups stage speculative proposals in place: full storage
/// never evicts, so a proposal can sit in its final slot and every layer reads
/// history plus proposals through one view. Only the DeltaNet group allocates
/// separate per-token snapshot buffers.
///
/// # Errors
///
/// Returns [`Error::BackendCapability`] for a model whose blocks do not share the family's
/// geometry. That includes a full-attention block with a rotary configuration of its own in
/// [`Qwen3_5TextModel::layer_rope`]: a cached pass rotates the queries and keys of all blocks
/// with one table, that of [`Qwen3_5TextModel::rope`].
fn cache_layout<B: Backend>(
    model: &Qwen3_5ForCausalLm<B>,
    staging_capacity: usize,
) -> Result<Qwen3_5CacheLayout> {
    if !model.model.supports_family_cache {
        return Err(Error::BackendCapability(
            "editable Qwen recipe backbones use stateless execution; cached family decoding requires Qwen3_5ForCausalLm::init with an unchanged family configuration".into(),
        ));
    }
    let backbone = &model.model;
    let ropes = (0..backbone.layers.len()).map(|index| backbone.layer_rope.get(index));
    let shares_rope = backbone.layers.iter().zip(ropes).all(|(block, rope)| {
        block.layer_type != Qwen3_5LayerType::FullAttention || rope == Some(&backbone.rope)
    });
    if !shares_rope {
        return Err(Error::BackendCapability(
            "cached Qwen passes rotate every block with `rope`, but `layer_rope` has something else for one of them; use stateless passes".into(),
        ));
    }
    let layer_types: Vec<Qwen3_5LayerType> = model
        .model
        .layers
        .iter()
        .map(|layer| layer.layer_type)
        .collect();
    let (schedule, full_layers, delta_layers) = cache_schedule(&layer_types);
    let activation_dtype = model.model.embed_tokens.weight.val().dtype();
    let attention_spec = |layers: usize| {
        NativeKvCacheSpec::new(
            layers,
            model.config().num_key_value_heads,
            model.config().head_dim,
            KvCacheStorage::Full,
            activation_dtype,
        )
        .map(|spec| {
            spec.with_staging_capacity(staging_capacity)
                .with_in_place_staging()
        })
    };
    let native_kv = (full_layers > 0)
        .then(|| attention_spec(full_layers))
        .transpose()?;
    let recurrent = if delta_layers == 0 {
        None
    } else {
        let delta = model
            .model
            .layers
            .iter()
            .find_map(|layer| layer.linear_attn.as_ref())
            .ok_or_else(|| {
                Error::Checkpoint("Qwen schedule contains DeltaNet without a module".into())
            })?;
        let config = delta.config();
        let convolution_width = config.convolution_kernel.checked_sub(1).ok_or_else(|| {
            Error::configuration(
                "qwen3_5.linear_conv_kernel_dim",
                "cannot derive causal-convolution history width",
            )
        })?;
        if convolution_width == 0 {
            return Err(Error::configuration(
                "qwen3_5.linear_conv_kernel_dim",
                "stateful decoding currently requires a kernel of at least two",
            ));
        }
        Some(
            RecurrentStateSpec::new_with_dtypes(
                delta_layers,
                config.value_heads,
                config.key_head_dim,
                config.value_head_dim,
                config.convolution_channels()?,
                convolution_width,
                DType::F32,
                activation_dtype,
            )?
            .with_staging_capacity(staging_capacity),
        )
    };
    let mtp_native_kv = model
        .mtp
        .as_ref()
        .map(|mtp| attention_spec(mtp.layers.len()))
        .transpose()?;
    Ok(Qwen3_5CacheLayout {
        schedule,
        native_kv,
        recurrent,
        mtp_native_kv,
        staging_capacity,
    })
}

/// Maps each layer to a dense slot of its cache family, in schedule order.
///
/// Returns the schedule and the full-attention and DeltaNet layer counts.
/// The `k`th DeltaNet layer gets recurrent slot `k` and the `k`th
/// full-attention layer native-KV slot `k`, so each family's slots are exactly
/// `0..count` (the integer core, [`plan::cache_slots`], is verified in
/// `verus/qwen.rs`, including that the counts are exactly the family sizes).
fn cache_schedule(layer_types: &[Qwen3_5LayerType]) -> (Vec<Qwen3_5LayerCache>, usize, usize) {
    let full_attention = layer_types
        .iter()
        .map(|layer_type| *layer_type == Qwen3_5LayerType::FullAttention)
        .collect::<Vec<_>>();
    let slots = plan::cache_slots(&full_attention);
    let schedule = full_attention
        .iter()
        .zip(slots.slots)
        .map(|(&full, slot)| {
            if full {
                Qwen3_5LayerCache::FullAttention(slot)
            } else {
                Qwen3_5LayerCache::DeltaNet(slot)
            }
        })
        .collect();
    (schedule, slots.full, slots.recurrent)
}

/// Rejects a transactional call that would stage more tokens than a row can hold.
///
/// Inside a transaction row `b` already stages `W_b - C_b` proposal tokens
/// and the call adds `n_b`. Publication would reject an overflow too, but only
/// after every layer ran and, for DeltaNet, kept one state per token; checking
/// here fails before any model work. Outside a transaction nothing is staged.
fn ensure_staging_room<B: Backend>(
    tensors: &TensorDecodeState<B>,
    token_counts: &[usize],
    staging_capacity: usize,
) -> Result<()> {
    if !tensors.has_active_transaction() {
        return Ok(());
    }
    // Verified: the first row whose saturating request `(W_b - C_b) + n_b`
    // exceeds the capacity; the cache ledger keeps `C_b <= W_b`.
    if let Some((_, requested)) = first_staging_overflow(
        tensors.lengths(),
        tensors.working_lengths(),
        token_counts,
        staging_capacity,
    ) {
        return Err(TensorCacheError::StagingCapacityExceeded {
            requested,
            capacity: staging_capacity,
        }
        .into());
    }
    Ok(())
}

/// Validates devices, shapes, positions, masks, and all capacity transitions.
///
/// The shared preparation reads the mask, token IDs, and explicit positions in
/// one transfer against the working cursors (speculative transactions append
/// beyond committed lengths); this wrapper adds the model-device and
/// context-dependent RoPE guards.
fn prepare_stateful_input<B: Backend>(
    model: &Qwen3_5ForCausalLm<B>,
    input: &CausalLmInput<B>,
    state: &Qwen3_5DecodeState<B>,
    phase: StatefulPhase,
) -> Result<StatefulRows> {
    ensure_same_device(
        "qwen.model",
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
    // Verified in `verus/qwen.rs`: the context of the first active row
    // (in row order) that passes the cached-context limit.
    if let Some(limit) = model.model.rope.scaling().cached_context_limit()
        && let Some(context) =
            first_context_above(&rows.token_counts, &rows.evaluated_contexts, limit)
    {
        return Err(uncacheable_rotary_context("Qwen", context, limit));
    }
    Ok(rows)
}

#[cfg(test)]
#[path = "decode_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "per_row_tests.rs"]
mod per_row_tests;

#[cfg(test)]
#[path = "hooked_decode_tests.rs"]
mod hooked_decode_tests;
