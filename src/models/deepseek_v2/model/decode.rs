//! External compressed-latent cache and batched stateful DeepSeek execution.
//!
//! # Storage
//!
//! The decode state is a shared [`TensorDecodeState`](crate::cache::TensorDecodeState) with one single-plane
//! latent group ([`NativeKvCacheSpec::latent`](crate::cache::NativeKvCacheSpec::latent)): every layer stores
//! `[batch, 1, capacity, kv_rank + rope_width]`, the normalized KV latent
//! followed by the already rotated single-head positional key. A token
//! therefore costs `kv_rank + rope_width` scalars per layer instead of
//! `num_heads * (qk_width + value_width)`. Lengths, reorder, truncate, reset,
//! and speculative transactions (in-place staging, so proposals cost no extra
//! memory) come from the shared state.
//!
//! # Batched execution
//!
//! A call packs every row's valid tokens into one `[B, T]` block
//! (`T = max_b n_b`, a `BlockLayout`), runs each layer once for the
//! whole batch, and scatters results back to the rectangular `[B, S]` layout
//! with exact zeros at padding and for rows without tokens. Fully valid
//! inputs (unmasked prefill, one-token decode of every row) need no packing.
//! Token IDs and explicit positions are validated only at valid columns, so
//! packing overwrites padding entries with token and position zero
//! (`BlockLayout::compact_inert`) before the embedding and rotary tables.
//! Each layer writes its new latents ahead into slots `[L_b, L_b + n_b)` and
//! attends over one zero-copy slot-ordered view `[0, E)`,
//! `E = max_b (L_b + n_b)`; keys beyond a row's end are invalid and masked,
//! and their stale bytes are zeroed before use so a non-finite leftover cannot
//! poison attention. Multi-token calls use the bounded reference (unabsorbed)
//! equations; one-token decode uses absorbed MLA.
//!
//! # Hooks
//!
//! Every call can run as one pass of a [`Hooks`] collection
//! ([`HookedCausalLanguageModel`](crate::HookedCausalLanguageModel)). Its layout
//! names the input column of every entry of the packed block, so actions address
//! the caller's columns, and attention matrices run over the cache positions of
//! the longest row.
//!
//! Actions at the projections run before a layer stores its tokens, so the
//! cache holds what they return and later tokens see it. An edited latent is
//! stored as it is. An edited key or value, or a head that reads another state,
//! has no latent; the `expanded` module describes what the state holds then.
//! Such a layer uses the reference equations. Captures alone change nothing
//! about the kernels, except that scores and patterns need the plane they
//! consist of.
//!
//! # Rows as sessions
//!
//! Copied rows take their edited keys and values along (the `session` module). A state that
//! holds some cannot be saved to a file.
//!
//! # Atomicity
//!
//! Every input, capacity, and cursor check runs before any model work. The
//! step's cache writes are published together, after logits, requested
//! diagnostics, and all hooks succeed, with [`TensorDecodeState::publish_step`](crate::cache::TensorDecodeState::publish_step). A later
//! failure leaves every length and every readable cache position unchanged;
//! only slots beyond a row's length may hold the abandoned latents, which no
//! read can reach and the next write overwrites (logical atomicity).

mod session;

use core::ops::Range;
use std::path::Path;

use burn::tensor::{DType, Int, Tensor, backend::Backend};

use crate::{
    CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput, Error, ForwardOptions, Result,
    architecture::{DecodeState as ArchitectureDecodeState, HookedCausalLanguageModel, TokenMask},
    attention::{AttentionExecutionPolicy, AttentionPrecisionMode},
    cache::{
        CacheConfig, KvBatchReadPlan, KvBatchSegment, KvCacheStorage, NativeKvCacheSpec, RowCopy,
        TensorCacheError, TensorCacheMark, TensorDecodeState, TensorStepWrites, TransactionalCache,
    },
    intervention::{AttentionPoints, Hooks, KeyAxis},
    layout,
    mla::{EmittedProjection, ExpandedKeys, MlaHeadChanges},
    models::{
        llama::model::graph::attention_patterns,
        shared::{
            EmptyRows, StatefulContract, StatefulRows,
            block::BlockLayout,
            block_plan::{first_uncacheable_context, rotary_contexts},
            ensure_same_device,
            patterns::{reject_nested_attentions, with_attention_patterns},
            prepare_stateful_rows, select_hidden_with_last_columns,
            session::forward_session_queries,
            validate_logits_selection,
        },
    },
    operations,
    position::{RotaryAngles, RotaryFrequencies, rotary_angles_from_frequencies},
};

use super::{
    BackboneOutput, DeepseekV2ForCausalLm, LayerKeys, MlaHistory, MlaProjection,
    MultiLatentAttention, PositionalVisibility, ROUTER_DTYPE, Routes,
    expanded::{ExpandedKeyStore, ExpandedStep},
    input_names,
};
use crate::models::deepseek_v2::plan::{LatentBytes, LatentFault, latent_cache_bytes};

/// Owner named when an input tensor is on another device than the cache.
const DECODE_STATE: &str = "DeepSeek decode state";

/// Index of the single latent group in the main cache bank.
const LATENT_GROUP: usize = 0;

/// MLA kernel selected by the most recent successful stateful operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlaExecutionPath {
    /// Expanded per-head content keys and values, used for prefill/chunking.
    ReferenceUnabsorbed,
    /// Compressed-cache associative factorization, used for one-token decode.
    ///
    /// A layer with an edited key or value in its cache uses the reference equations
    /// instead.
    AbsorbedDecode,
}

/// Stateful phase whose inactive-row and MLA-path policies differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatefulPhase {
    /// Requires every row to contribute tokens and uses expanded-key/value attention.
    Prefill,
    /// Allows inactive rows and selects absorbed MLA for single-token steps.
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

    /// Chooses absorbed math only for the latency-critical one-token decode case.
    const fn execution_path(self, sequence: usize) -> MlaExecutionPath {
        if matches!(self, Self::Decode) && sequence == 1 {
            MlaExecutionPath::AbsorbedDecode
        } else {
            MlaExecutionPath::ReferenceUnabsorbed
        }
    }
}

/// DeepSeek external decode state: one compressed latent group per model.
#[derive(Debug)]
pub struct DeepseekV2DecodeState<B: Backend> {
    /// Shared tensor bank, logical lengths, and transaction ledger.
    tensors: TensorDecodeState<B>,
    /// Cached normalized-latent width.
    kv_rank: usize,
    /// Cached shared positional-key width.
    rope_width: usize,
    /// Verified total and per-token byte counts of the latent planes.
    bytes: LatentBytes,
    /// Keys and values of the layers in which an action edited some.
    expanded: ExpandedKeyStore<B>,
    /// Kernel selected by the most recent successful stateful operation.
    last_path: Option<MlaExecutionPath>,
}

impl<B: Backend> DeepseekV2DecodeState<B> {
    /// Allocates one `[batch, 1, capacity, kv_rank + rope_width]` latent per MLA layer.
    ///
    /// MLA keeps the full history, so a cache-level sliding window is ignored
    /// exactly as every other family ignores it: the architecture, not the
    /// [`CacheConfig`], decides what each layer retains.
    fn new(
        model: &DeepseekV2ForCausalLm<B>,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self> {
        let field = |part: &str| format!("{}.decode_state{part}", model.config().family());
        let limit = model.config().max_position_embeddings;
        if config.capacity() > limit {
            return Err(Error::configuration(
                field(".capacity"),
                format!(
                    "{} exceeds max_position_embeddings {limit}",
                    config.capacity()
                ),
            ));
        }
        if config.capacity() > i32::MAX as usize {
            return Err(Error::configuration(
                field(".capacity"),
                "must fit Burn's portable signed position-index range",
            ));
        }
        let kv_rank = model.config().kv_lora_rank;
        let rope_width = model.config().qk_rope_head_dim;
        let width = kv_rank
            .checked_add(rope_width)
            .ok_or_else(|| Error::configuration(field(""), "cache width overflows usize"))?;
        let dtype = model.model.embed_tokens.weight.val().dtype();
        if !dtype.is_float() || !B::supports_dtype(device, dtype) {
            return Err(Error::BackendCapability(format!(
                "backend cannot allocate DeepSeek MLA cache dtype {dtype:?}"
            )));
        }
        let layers = model.model.layers.len();
        // The planes allocated below have the same `layers`, `width`, and `dtype`.
        let bytes = latent_bytes(
            batch_size,
            config.capacity(),
            width,
            layers,
            dtype,
            model.config().family(),
        )?;
        // In-place staging writes speculative proposals into the full-history
        // slots beyond each committed length: transactions cost no memory.
        let spec = NativeKvCacheSpec::latent(layers, width, KvCacheStorage::Full, dtype)?
            .with_staging_capacity(config.capacity())
            .with_in_place_staging();
        let mut tensors = TensorDecodeState::new(config, batch_size, device)?;
        let group = tensors.main_mut().add_native_kv(spec)?;
        debug_assert_eq!(group, LATENT_GROUP);
        Ok(Self {
            tensors,
            kv_rank,
            rope_width,
            bytes,
            expanded: ExpandedKeyStore::new(model.config(), config, batch_size, dtype),
            last_path: None,
        })
    }

    /// Borrows the shared tensor state for memory, transaction, and cache diagnostics.
    #[must_use]
    pub const fn tensor_state(&self) -> &TensorDecodeState<B> {
        &self.tensors
    }

    /// Returns normalized-latent plus rotary-key scalars per layer/token.
    #[must_use]
    pub const fn scalars_per_layer_token(&self) -> usize {
        self.kv_rank + self.rope_width
    }

    /// Returns exact physical bytes allocated by all cache tensors.
    ///
    /// This is `batch * capacity * bytes_per_token`. The verified allocation preflight
    /// computed it for the latents and for every layer that
    /// [holds its keys and values](Self::expanded_layers).
    #[must_use]
    pub fn allocated_bytes(&self) -> usize {
        let expanded = self.expanded.bytes().map(|bytes| bytes.total);
        expanded.fold(self.bytes.total, usize::saturating_add)
    }

    /// Returns bytes needed for one additional logical token across all layers.
    ///
    /// This is `(kv_rank + rope_width) * layers * scalar_bytes`, and
    /// `heads * (key + value) * scalar_bytes` more for every layer that
    /// [holds its keys and values](Self::expanded_layers).
    #[must_use]
    pub fn bytes_per_token(&self) -> usize {
        let expanded = self.expanded.bytes().map(|bytes| bytes.per_token);
        expanded.fold(self.bytes.per_token, usize::saturating_add)
    }

    /// Lists the layers that hold the keys and values of every head beside the latents.
    ///
    /// An action edited a key, a value, or the state that a single head reads, and no latent
    /// describes the result. Such a layer takes the memory of an ordinary KV cache and
    /// decodes with the reference equations. The state remembers the calls with such an edit
    /// and not the edited tokens: the layer returns to its latents when a reset, a
    /// truncation, a rollback, or a new order of the rows leaves no token of these calls.
    pub fn expanded_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.expanded.held()
    }

    /// Returns the MLA path selected by the most recent successful call.
    ///
    /// It is [`MlaExecutionPath::AbsorbedDecode`] if every layer used the absorbed
    /// equations.
    #[must_use]
    pub const fn last_execution_path(&self) -> Option<MlaExecutionPath> {
        self.last_path
    }

    /// Returns lengths including any tokens staged by an active transaction.
    #[must_use]
    pub fn working_lengths(&self) -> &[usize] {
        self.tensors.working_lengths()
    }

    /// Returns one complete layer `[batch, capacity, kv_rank + rope_width]` for diagnostics.
    ///
    /// Slots at or beyond a row's length are unspecified: zeros, truncated
    /// tokens, or abandoned speculative and failed-step latents.
    ///
    /// # Errors
    ///
    /// Returns a cache error for an out-of-range layer.
    pub fn layer_storage(&self, layer: usize) -> Result<Tensor<B, 3>> {
        let plane = self
            .tensors
            .main()
            .native_kv(LATENT_GROUP)?
            .keys(layer)?
            .clone();
        let [batch, _, capacity, width] = plane.dims();
        Ok(layout::reshape(plane, [batch, capacity, width]))
    }

    /// Returns the latent group's validated specification.
    fn spec(&self) -> NativeKvCacheSpec {
        self.tensors
            .main()
            .native_kv(LATENT_GROUP)
            .map(|cache| cache.spec())
            .expect("a DeepSeek decode state always owns its latent group")
    }

    /// Checks that state geometry, dtype, and device belong to a model.
    fn validate_for_model(&self, model: &DeepseekV2ForCausalLm<B>) -> Result<()> {
        let spec = self.spec();
        let weight = model.model.embed_tokens.weight.val();
        if spec.layers() != model.model.layers.len()
            || self.kv_rank != model.config().kv_lora_rank
            || self.rope_width != model.config().qk_rope_head_dim
            || !self.expanded.fits(model.config())
            || spec.dtype() != weight.dtype()
            || *self.tensors.device() != weight.device()
        {
            return Err(Error::Cache(
                "DeepSeek decode state is incompatible with the model".into(),
            ));
        }
        Ok(())
    }

    /// Publishes a pass: its latents, the layers it expanded, and its kernel.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`TensorDecodeState::publish_step`]; nothing is published then.
    fn publish(&mut self, step: StepWrites<B>) -> Result<()> {
        self.tensors.publish_step(step.latents)?;
        self.expanded.publish(step.expanded);
        self.last_path = Some(step.path);
        Ok(())
    }
}

/// Returns the size of `layers` planes `[batch, capacity, width]` that can be allocated.
///
/// Verified: one plane's elements fit `i32::MAX`, the bytes of all of them fit `usize`, and
/// the result is their exact total and, because a state always holds a row and a slot, the
/// exact bytes per token.
///
/// # Errors
///
/// Returns a configuration error, at the decode state of `family`, for extents beyond one of
/// these limits.
pub(super) fn latent_bytes(
    batch: usize,
    capacity: usize,
    width: usize,
    layers: usize,
    dtype: DType,
    family: &str,
) -> Result<LatentBytes> {
    latent_cache_bytes(batch, capacity, width, layers, dtype.size()).map_err(|fault| {
        let reason = match fault {
            LatentFault::LayerTooLarge => {
                "one layer cache exceeds the portable signed tensor-index limit"
            }
            LatentFault::BytesOverflow => "cache byte count overflows usize",
        };
        Error::configuration(format!("{family}.decode_state"), reason)
    })
}

impl<B: Backend> ArchitectureDecodeState<B> for DeepseekV2DecodeState<B> {
    /// Returns the immutable rectangular batch size.
    fn batch_size(&self) -> usize {
        self.tensors.batch_size()
    }

    /// Returns the preallocated token capacity of every batch row.
    fn capacity(&self) -> usize {
        self.tensors.capacity()
    }

    /// Returns committed semantic lengths for all rows.
    fn lengths(&self) -> &[usize] {
        self.tensors.lengths()
    }

    /// Clears logical lengths and every physical cache element.
    fn reset(&mut self) -> Result<()> {
        self.tensors.reset()?;
        self.expanded.retain(self.tensors.working_lengths());
        self.last_path = None;
        Ok(())
    }

    /// Reorders or duplicates rows while preserving each row's committed prefix.
    fn reorder(&mut self, indices: &[usize]) -> Result<()> {
        self.tensors.reorder(indices)?;
        self.expanded.reorder(indices, self.tensors.device());
        self.expanded.retain(self.tensors.working_lengths());
        Ok(())
    }

    /// Shortens rows; the full-history latents of the kept prefix are unchanged.
    fn truncate(&mut self, requested: &[usize]) -> Result<()> {
        self.tensors.truncate(requested)?;
        self.expanded.retain(self.tensors.working_lengths());
        self.last_path = None;
        Ok(())
    }

    /// Returns the backend device that owns all cache tensors.
    fn device(&self) -> &B::Device {
        self.tensors.device()
    }

    /// Returns an independent state that shares its cache tensors until either side writes.
    fn fork(&self) -> Result<Self> {
        Ok(Self {
            tensors: self.tensors.fork()?,
            kv_rank: self.kv_rank,
            rope_width: self.rope_width,
            bytes: self.bytes,
            expanded: self.expanded.fork(),
            last_path: self.last_path,
        })
    }

    /// Replaces rows by rows, or prompt prefixes of rows, of another state of this model.
    ///
    /// Edited keys and values travel with their rows.
    fn copy_rows(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()> {
        self.copy_edited_rows(Some(source), copies)
    }

    /// Copies rows or prefixes of rows, with their edited keys and values, within this state.
    fn copy_rows_within(&mut self, copies: &[RowCopy]) -> Result<()> {
        self.copy_edited_rows(None, copies)
    }

    /// Empties rows and forgets their edits.
    fn clear_rows(&mut self, rows: &[usize]) -> Result<()> {
        self.tensors.clear_rows(rows)?;
        self.expanded.retain(self.tensors.working_lengths());
        Ok(())
    }

    /// Narrows or widens the rows that model calls see.
    fn focus_rows(&mut self, rows: Range<usize>) -> Result<()> {
        self.focus_edited_rows(rows)
    }

    /// Returns `true`: a step evaluates the formulas of the prompt path on the same caches.
    fn decode_matches_prefill(&self) -> bool {
        true
    }

    /// Saves the latents, which hold everything unless a key or value is edited.
    ///
    /// # Errors
    ///
    /// Returns a cache error for a state that holds an edited key or value, and the errors of
    /// [`TensorDecodeState::save`].
    fn save(&self, path: &Path, identity: &str) -> Result<()> {
        self.save_latents(path, identity)
    }

    /// Restores a state saved from the same model identity and geometry.
    fn load(&mut self, path: &Path, identity: &str) -> Result<()> {
        self.tensors.load(path, identity)?;
        self.expanded.clear();
        self.last_path = None;
        Ok(())
    }

    forward_session_queries!(tensors);
}

impl<B: Backend> TransactionalCache for DeepseekV2DecodeState<B> {
    /// Single-use checkpoint of the committed lengths.
    type Mark = TensorCacheMark;
    /// Transaction and staging errors of the shared tensor state.
    type Error = TensorCacheError;

    /// Begins a speculative transaction; prefill and decode then stage proposals.
    fn mark(&mut self) -> core::result::Result<Self::Mark, Self::Error> {
        self.tensors.begin_transaction()
    }

    /// Commits the first `accepted_tokens` proposals of every row.
    fn commit_prefix(
        &mut self,
        mark: Self::Mark,
        accepted_tokens: usize,
    ) -> core::result::Result<(), Self::Error> {
        self.tensors.commit_uniform_prefix(mark, accepted_tokens)?;
        self.expanded.retain(self.tensors.working_lengths());
        Ok(())
    }

    /// Discards every proposal; committed latents are untouched.
    fn rollback(&mut self, mark: Self::Mark) -> core::result::Result<(), Self::Error> {
        self.tensors.rollback(mark)?;
        self.expanded.retain(self.tensors.working_lengths());
        Ok(())
    }
}

impl<B: Backend> CausalLanguageModel<B> for DeepseekV2ForCausalLm<B> {
    /// Validated family configuration associated with the causal-model interface.
    type Config = super::super::DeepseekV2Config;
    /// External per-layer compressed latents, rotary keys, and sequence metadata.
    type State = DeepseekV2DecodeState<B>;

    /// Executes the cache-free reference graph.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        DeepseekV2ForCausalLm::forward(self, input, options)
    }

    /// Preallocates one compressed MLA cache tensor for every decoder layer.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        DeepseekV2DecodeState::new(self, config, batch_size, device)
    }

    /// Writes a prompt with the bounded reference prefill equations.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached(input, state, options, StatefulPhase::Prefill)
    }

    /// Advances active rows, using absorbed MLA for a single-token step.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached(input.into(), state, options, StatefulPhase::Decode)
    }
}

impl<B: Backend> HookedCausalLanguageModel<B> for DeepseekV2ForCausalLm<B> {
    /// Runs [`CausalLanguageModel::prefill`] as one hook pass.
    fn prefill_with_hooks(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        self.forward_cached_with_hooks(input, state, options, StatefulPhase::Prefill, hooks)
    }

    /// Runs [`CausalLanguageModel::decode`] as one hook pass.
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

/// What a pass writes into the decode state, unreachable until it is published.
struct StepWrites<B: Backend> {
    /// Latents and rotary keys of every layer.
    latents: TensorStepWrites<B>,
    /// Keys and values of the expanded layers.
    expanded: ExpandedStep<B>,
    /// Equations that the layers used.
    path: MlaExecutionPath,
}

/// Keys of a cached pass: the latents in the decode state and those of the pass itself.
///
/// Every layer writes the latents of its tokens ahead, into slots that no read reaches
/// before the pass is published, and then attends to one view of all its slots.
struct CachedKeys<'s, B: Backend> {
    /// The state being extended; only this pass writes it.
    state: &'s mut DeepseekV2DecodeState<B>,
    /// The pending writes of the pass.
    step: StepWrites<B>,
    /// Read plan of the latents, through the writes of the pass.
    plan: KvBatchReadPlan<B>,
    /// Packing of the pass's tokens.
    layout: &'s BlockLayout<B>,
    /// Rotary tables of the packed tokens.
    angles: RotaryAngles<B>,
    /// Which keys the packed queries see; every layer has the same slots.
    visibility: Option<PositionalVisibility<B>>,
    /// Bound on the score planes of the reference equations.
    policy: AttentionExecutionPolicy,
    /// Equations that the phase of the call selects.
    path: MlaExecutionPath,
    /// Whether every layer has attended, and so stored its tokens.
    attended: Vec<bool>,
}

impl<'s, B: Backend> CachedKeys<'s, B> {
    /// Starts a pass that appends the tokens of `rows`, packed as `layout`.
    ///
    /// # Errors
    ///
    /// Returns the errors of the cache.
    fn new(
        state: &'s mut DeepseekV2DecodeState<B>,
        rows: &StatefulRows,
        layout: &'s BlockLayout<B>,
        angles: RotaryAngles<B>,
        policy: AttentionExecutionPolicy,
        path: MlaExecutionPath,
    ) -> Result<Self> {
        let counts = &rows.token_counts;
        let latents = state.tensors.step(counts)?;
        Ok(Self {
            plan: state.tensors.kv_read_plan_through(&latents, LATENT_GROUP)?,
            step: StepWrites {
                expanded: ExpandedStep::new(state.working_lengths(), counts, layout.block())?,
                latents,
                path,
            },
            layout,
            angles,
            visibility: None,
            policy,
            path,
            attended: vec![false; state.spec().layers()],
            state,
        })
    }

    /// Stores what one layer keeps of its tokens and reads that of all its tokens.
    ///
    /// `latents` is `[batch, block, rank]` and `rotary` holds the rotated shared keys. A
    /// token takes `[normalized latent | rotated shared key]`. The read has the slots
    /// `[0, E)` with `E = max_b (L_b + n_b)`.
    ///
    /// # Errors
    ///
    /// Returns the errors of the cache.
    fn record(
        &mut self,
        layer: usize,
        latents: Tensor<B, 3>,
        rotary: Tensor<B, 4>,
    ) -> Result<KvBatchSegment<B>> {
        let [batch, block, _] = latents.dims();
        let rotary = layout::reshape(rotary, [batch, block, self.state.rope_width]);
        let latent = Tensor::cat(vec![latents, rotary], 2);
        let (tensors, step) = (&mut self.state.tensors, &mut self.step.latents);
        tensors.write_latent_ahead(step, LATENT_GROUP, layer, latent)?;
        self.attended[layer] = true;
        tensors
            .read_kv_through(step, LATENT_GROUP, layer, &self.plan)?
            .materialize()
            .ok_or_else(|| Error::Cache("DeepSeek step read no cached keys".into()))
    }

    /// Splits a read into latents `[batch, key, rank]` and rotary keys `[batch, 1, key, rotary]`.
    ///
    /// Slots without a token may hold stale bytes; they are zeroed so that `0 * NaN`
    /// cannot occur.
    fn compressed(segment: &KvBatchSegment<B>, rank: usize) -> (Tensor<B, 3>, Tensor<B, 4>) {
        let plane = segment.masked_values();
        let [batch, _, keys, width] = plane.dims();
        let latents = plane.clone().narrow(3, 0, rank);
        let rotary = plane.narrow(3, rank, width - rank);
        (layout::reshape(latents, [batch, keys, rank]), rotary)
    }

    /// Stores the keys and values of one layer's tokens and returns those of all its tokens.
    ///
    /// The first time, the latents in `segment` give those of the earlier tokens.
    ///
    /// # Errors
    ///
    /// Returns the errors of the expansion and of the cache.
    fn expand(
        &mut self,
        layer: usize,
        attention: &MultiLatentAttention<B>,
        emitted: &EmittedProjection<B>,
        segment: &KvBatchSegment<B>,
    ) -> Result<ExpandedKeys<B>> {
        let projection = &emitted.projection;
        let fresh = match &emitted.expanded {
            Some(expanded) => expanded.clone(),
            None => attention.expand_keys(
                projection.normalized_latent.clone(),
                projection.rotated_key.clone(),
                &projection.head_changes,
            )?,
        };
        let rank = self.state.kv_rank;
        let past = |tokens| {
            let (latents, rotary) = Self::compressed(segment, rank);
            attention.expand_keys(
                latents.narrow(1, 0, tokens),
                rotary.narrow(2, 0, tokens),
                &MlaHeadChanges::default(),
            )
        };
        let step = &mut self.step.expanded;
        if emitted.is_changed {
            step.mark_edited(layer);
        }
        self.state
            .expanded
            .append(step, layer, fresh, past, segment)
    }

    /// Ends the pass and returns what it writes.
    ///
    /// All layers of a state hold the same tokens. A layer whose attention an added layer
    /// replaces has no latents, so the pass stores zeros for it. Nothing reads them: a
    /// decode state of an extended model works only with the same replacements. Such a
    /// layer has no keys and values either, because only its own attention expands them.
    ///
    /// # Errors
    ///
    /// Returns the errors of the cache.
    fn finish(mut self) -> Result<StepWrites<B>> {
        let [batch, block] = [self.state.tensors.batch_size(), self.layout.block()];
        let device = self.state.tensors.device().clone();
        let place = (&device, self.state.spec().dtype());
        for layer in 0..self.attended.len() {
            if !self.attended[layer] {
                debug_assert!(!self.state.expanded.holds(layer));
                let latents = Tensor::zeros([batch, block, self.state.kv_rank], place);
                let rotary = Tensor::zeros([batch, 1, block, self.state.rope_width], place);
                self.record(layer, latents, rotary)?;
            }
        }
        Ok(self.step)
    }
}

impl<B: Backend> LayerKeys<B> for CachedKeys<'_, B> {
    /// Returns the tables of the packed tokens.
    fn angles(&self) -> &RotaryAngles<B> {
        &self.angles
    }

    /// Returns `None`: the layout of the pass describes its padding.
    fn token_mask(&self) -> Option<&TokenMask<B>> {
        None
    }

    /// Attends to the cached tokens and those of the pass.
    ///
    /// The actions at the projections run first, on the tokens of the pass, and the cache
    /// stores what they return. A layer that holds its keys and values, or edits some now,
    /// uses the reference equations, and every other one those of the phase.
    fn attend(
        &mut self,
        layer: usize,
        attention: &MultiLatentAttention<B>,
        projection: MlaProjection<B>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let emitted = attention.emit_projection(projection, points, hooks)?;
        let projection = &emitted.projection;
        let segment = self.record(
            layer,
            projection.normalized_latent.clone(),
            projection.rotated_key.clone(),
        )?;
        let history = if emitted.is_changed || self.state.expanded.holds(layer) {
            self.step.path = MlaExecutionPath::ReferenceUnabsorbed;
            MlaHistory::Expanded(self.expand(layer, attention, &emitted, &segment)?)
        } else {
            let (latents, rotary) = Self::compressed(&segment, self.state.kv_rank);
            MlaHistory::Latents { latents, rotary }
        };
        let layout = self.layout;
        let visibility = self
            .visibility
            .get_or_insert_with(|| layout.visibility(&segment, true));
        let axis = || {
            let valid = segment.key_valid().cloned();
            Ok(KeyAxis::chronological(
                segment.key_positions().clone(),
                valid,
            ))
        };
        let (policy, path) = (self.policy, self.path);
        let output = hooks.with_keys(axis, |hooks| match history {
            MlaHistory::Latents { latents, rotary } if path == MlaExecutionPath::AbsorbedDecode => {
                let [batch, heads, queries, _] = projection.query_content.dims();
                let keys = latents.dims()[1];
                let excluded = visibility.exclusion(batch, heads, 0..queries, 0..keys);
                let excluded = Some(excluded);
                attention.mix_absorbed(projection, latents, rotary, excluded, points, hooks)
            }
            history => {
                attention.mix_unabsorbed(projection, history, visibility, policy, points, hooks)
            }
        })?;
        // An action can make a key infinite, and the entries without a token then hold no
        // number. No action can repair them, and the router refuses such a state.
        Ok(match hooks.has_work() {
            true => layout.zero_padding(output),
            false => output,
        })
    }
}

impl<B: Backend> DeepseekV2ForCausalLm<B> {
    /// Evaluates a masked rectangular segment against the cache in one batched pass.
    ///
    /// `options.attentions` captures the pattern of every layer over the cache positions of
    /// the longest row.
    ///
    /// # Errors
    ///
    /// Returns input, cache, and model errors, which leave the state untouched.
    fn forward_cached(
        &self,
        input: CausalLmInput<B>,
        state: &mut DeepseekV2DecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
    ) -> Result<CausalLmOutput<B>> {
        let rows = self.check_call(&input, state, options, phase)?;
        if !options.attentions {
            let mut hooks = Hooks::new();
            return self.append_rows(&input, &rows, state, options, phase, &mut hooks);
        }
        let layers = self.model.layers.len();
        if rows.is_inactive() {
            let mut output = self.inactive_output(&input, &rows, options)?;
            let positions = state.working_lengths().iter().copied().max().unwrap_or(0);
            let heads = self.config().num_attention_heads;
            let shape = [rows.batch, heads, rows.sequence, positions];
            let dtype = AttentionPrecisionMode::BackendDefault.matrix_dtype(state.spec().dtype());
            let place = (state.tensors.device(), dtype);
            output.attentions = vec![operations::zeros(shape, place); layers];
            return Ok(output);
        }
        with_attention_patterns(attention_patterns(layers), options, |options, hooks| {
            self.append_rows(&input, &rows, state, options, phase, hooks)
        })
    }

    /// Runs [`Self::forward_cached`] as one pass of the caller's hooks.
    ///
    /// The pass belongs to the sequence that `hooks` is processing, if any, and is a scope
    /// of its own otherwise. A decode call in which no row has a token computes nothing:
    /// its columns count as skipped.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::forward_cached`], those of the registration and of the
    /// actions, and a capability error for `options.attentions`. All of them leave the
    /// state untouched.
    fn forward_cached_with_hooks(
        &self,
        input: CausalLmInput<B>,
        state: &mut DeepseekV2DecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        hooks.discard_results();
        reject_nested_attentions(options)?;
        let rows = self.check_call(&input, state, options, phase)?;
        self.append_rows(&input, &rows, state, options, phase, hooks)
    }

    /// Validates one call against the model, the state, and the options.
    fn check_call(
        &self,
        input: &CausalLmInput<B>,
        state: &DeepseekV2DecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
    ) -> Result<StatefulRows> {
        state.validate_for_model(self)?;
        let rows = prepare_stateful_input(self, input, state, phase)?;
        validate_logits_selection(&options.logits, rows.sequence)?;
        Ok(rows)
    }

    /// Appends validated rows to the cache in one hook pass and publishes it.
    ///
    /// # Errors
    ///
    /// Returns model, cache, and hook errors; nothing is published then.
    fn append_rows(
        &self,
        input: &CausalLmInput<B>,
        rows: &StatefulRows,
        state: &mut DeepseekV2DecodeState<B>,
        options: &ForwardOptions,
        phase: StatefulPhase,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        let device = input.token_ids.device();
        let lengths = state.working_lengths().to_vec();
        let Some(layout) = BlockLayout::<B>::new(rows, &lengths, &device)? else {
            // Every row is finished: nothing to evaluate or append.
            hooks.skip_columns(rows.sequence)?;
            return self.inactive_output(input, rows, options);
        };
        let (output, step) = hooks.run_pass(
            || self.activation_points(),
            || layout.pass_layout(rows, &lengths, &device),
            |hooks| {
                // Masked columns are never validated, so padding entries receive the
                // valid token 0 and position 0 instead of whatever sentinel they hold.
                let tokens = layout.compact_inert(input.token_ids.clone(), 0);
                let positions = match &input.position_ids {
                    Some(position_ids) => layout.compact_inert(position_ids.clone(), 0),
                    None => layout.implicit_positions(),
                };
                let angles = self.cached_rotary_tables(positions, rows)?;
                let path = phase.execution_path(rows.sequence);
                let policy = self.model.execution_policy;
                let mut keys = CachedKeys::new(state, rows, &layout, angles, policy, path)?;
                let states = self.model.run(tokens, &mut keys, options, hooks)?;
                let step = keys.finish()?;
                let output = self.finish_cached(states.scattered(&layout), input, rows, options)?;
                Ok((output, step))
            },
        )?;
        state.publish(step)?;
        Ok(output)
    }

    /// Selects the requested columns and builds the output of a cached call.
    fn finish_cached(
        &self,
        states: BackboneOutput<B>,
        input: &CausalLmInput<B>,
        rows: &StatefulRows,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        let hidden = states.hidden.clone();
        let selected =
            select_hidden_with_last_columns(hidden, rows.last_columns(), &options.logits)?;
        self.finish(states, selected, input.token_mask.as_ref(), options)
    }

    /// Builds the exact-zero output of a decode step in which every row is finished.
    ///
    /// Router placeholders use the router's F32 dtype, matching active steps.
    fn inactive_output(
        &self,
        input: &CausalLmInput<B>,
        rows: &StatefulRows,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        let device = input.token_ids.device();
        let [batch, sequence] = [rows.batch, rows.sequence];
        let config = self.config();
        let layers = &self.model.layers;
        let dtype = self.model.embed_tokens.weight.val().dtype();
        let hidden = Tensor::zeros([batch, sequence, config.hidden_size], (&device, dtype));
        let mut states = BackboneOutput {
            block_states: Vec::new(),
            routers: Vec::new(),
            hidden: hidden.clone(),
        };
        if options.hidden_states {
            states.block_states = vec![hidden; layers.len() + 1];
        }
        if options.router_logits || options.auxiliary_losses {
            let scores = [batch, sequence, config.n_routed_experts];
            let experts = [batch, sequence, config.num_experts_per_tok];
            // Filled for layers with experts alone: without any there is no score to fill, and
            // CUDA cannot fill a tensor without elements (`operations::zeros`).
            let sparse = layers.iter().filter(|layer| layer.sparse_mlp.is_some());
            let routes = sparse.map(|_| {
                Some(Routes {
                    logits: Tensor::zeros(scores, (&device, ROUTER_DTYPE)),
                    experts: Tensor::zeros(experts, &device),
                })
            });
            states.routers = routes.collect();
        }
        self.finish_cached(states, input, rows, options)
    }

    /// Builds the block's rotary tables, per row only where frequencies differ.
    ///
    /// Static scalings use one table for every row. Context-dependent scalings
    /// (dynamic NTK, LongRoPE) evaluate each row at its own context, as an
    /// independent batch-one call would, and concatenate the tables over rows.
    fn cached_rotary_tables(
        &self,
        positions: Tensor<B, 2, Int>,
        prepared: &StatefulRows,
    ) -> Result<RotaryAngles<B>> {
        // Verified: the first active context (at least one), whether every
        // active row shares it, and each row's own context.
        let contexts = rotary_contexts(&prepared.token_counts, &prepared.evaluated_contexts);
        if !self.model.rope.scaling().is_context_dependent() || contexts.uniform {
            return self.model.rotary_tables(positions, contexts.first);
        }
        let dtype = self.model.embed_tokens.weight.val().dtype();
        let [batch, block] = positions.dims();
        let mut cosine = Vec::with_capacity(batch);
        let mut sine = Vec::with_capacity(batch);
        let mut rotary_dimension = 0;
        for (row, &context) in contexts.rows.iter().enumerate() {
            let frequencies = RotaryFrequencies::new(self.model.rope, context)?;
            let angles = rotary_angles_from_frequencies(
                &frequencies,
                positions.clone().slice([row..row + 1, 0..block]),
            )?
            .to_dtype(dtype);
            rotary_dimension = angles.rotary_dimension;
            cosine.push(angles.cosine);
            sine.push(angles.sine);
        }
        Ok(RotaryAngles {
            cosine: Tensor::cat(cosine, 0),
            sine: Tensor::cat(sine, 0),
            rotary_dimension,
        })
    }
}

impl<B: Backend> BackboneOutput<B> {
    /// Moves everything from the packed block to the caller's columns.
    ///
    /// Padding, and every column of a row without a token, reads exact zeros.
    fn scattered(self, layout: &BlockLayout<B>) -> Self {
        let restore = |block| layout.scatter(block);
        let routers = self.routers.into_iter();
        Self {
            hidden: restore(self.hidden),
            block_states: self.block_states.into_iter().map(restore).collect(),
            routers: routers
                .map(|routes| {
                    routes.map(|routes| Routes {
                        logits: layout.scatter(routes.logits),
                        experts: layout.scatter(routes.experts),
                    })
                })
                .collect(),
        }
    }
}

/// Validates devices, shapes, masks, positions, and capacity before model work.
///
/// Rows append at their *working* lengths, so prefill and decode inside a
/// speculative transaction stage proposals after the earlier ones. The shared
/// preparation reads the mask, token IDs, and explicit positions in one
/// transfer; this wrapper adds the cached-rotary guard, which applies only
/// once rotated keys are already cached.
fn prepare_stateful_input<B: Backend>(
    model: &DeepseekV2ForCausalLm<B>,
    input: &CausalLmInput<B>,
    state: &DeepseekV2DecodeState<B>,
    phase: StatefulPhase,
) -> Result<StatefulRows> {
    ensure_same_device(
        &format!("{}.model", model.config().family()),
        &model.model.embed_tokens.weight.lazy_device(),
        state.tensors.device(),
        DECODE_STATE,
    )?;
    let baselines = state.working_lengths();
    let rows = prepare_stateful_rows(
        input,
        state.tensors.device(),
        baselines,
        state.tensors.capacity(),
        &StatefulContract {
            names: input_names(model.config()),
            owner: DECODE_STATE,
            vocabulary: model.config().vocab_size,
            position_limit: Some(model.config().max_position_embeddings),
            empty_rows: phase.empty_rows(),
        },
    )?;
    // Cached rotary keys were rotated with the frequencies of the context at
    // the time they were written. Context-dependent scalings (dynamic NTK,
    // and LongRoPE's short/long factor switch) change those frequencies
    // beyond `RopeScaling::cached_context_limit`, so extending a non-empty
    // cache past it would mix incompatible rotations; static scalings never
    // invalidate keys, and a fresh prefill has no rotated keys yet. Verified:
    // the first active row with cached keys whose context passes the limit.
    let limits = [model.model.rope.scaling().cached_context_limit()];
    if let Some((context, limit)) = first_uncacheable_context(
        baselines,
        &rows.token_counts,
        &rows.evaluated_contexts,
        &limits,
    ) {
        return Err(uncacheable_rotary_context(context, limit));
    }
    Ok(rows)
}

/// Reports a rotary context that would invalidate keys already in the cache.
///
/// Extending a non-empty cache from `limit` to `context` would mix the
/// rotations of two frequency sets; re-rotating cached keys is unsupported.
fn uncacheable_rotary_context(context: usize, limit: usize) -> Error {
    Error::BackendCapability(format!(
        "DeepSeek cached decoding at context {context} exceeds the {limit}-token limit of its \
         context-dependent rotary scaling, which would require re-rotating cached keys"
    ))
}

#[cfg(test)]
#[path = "decode_tests.rs"]
/// Batched-versus-per-row and cached-versus-stateless parity, lifecycle, and atomicity.
mod tests;

#[cfg(test)]
#[path = "hooked_decode_tests.rs"]
/// Hooks and added layers in cached passes, against passes over complete texts.
mod hooked_tests;
