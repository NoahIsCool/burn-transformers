//! Traits implemented by concrete causal and encoder-decoder architectures.
//!
//! [`CausalLanguageModel`] and [`Seq2SeqLanguageModel`] cover inference:
//! stateless forward passes and external decode state. Further traits
//! cover experiments, so generic code can inspect and edit any family:
//!
//! - [`HookedModel`]: discover activation points and run a complete forward
//!   pass inside one [`Hooks`] scope.
//! - [`HookedCausalLanguageModel`]: the same for cached prefill and decode
//!   passes, which is what generation with hooks runs.
//! - [`StagedModel`]: run a stack in explicit stages, embedding, block ranges,
//!   and final normalization, exchanging [`HiddenState`] values between them.
//!
//! [`ExtendedModel`](crate::extension::ExtendedModel) builds on the same traits: it
//! adds layers of your own to any [`HookedModel`] and takes its place in stateless and
//! staged passes. It decodes with a cache when the model is a
//! [`HookedCausalLanguageModel`], but does not implement [`Seq2SeqLanguageModel`] yet.
//!
//! Families implement them by delegating to their inherent methods of the same
//! names, which keep working unchanged. Inherent methods take precedence in
//! method-call syntax, so `model.activation_points()` on a concrete type still
//! returns that family's own type, while generic code bounded by these traits
//! sees the uniform signatures below.
//!
//! The automatic enums dispatch to the selected family:
//! [`crate::models::AutoCausalLm`] implements all three traits and
//! [`crate::models::AutoSeq2SeqLm`] implements [`HookedModel`]. A
//! [`crate::LoadedModel`] forwards [`HookedModel`] and [`StagedModel`] to its
//! model, so one generic experiment function runs unchanged on a concrete
//! family, an automatic enum, or a checkpoint loaded from disk. Cached passes
//! need the model itself, [`crate::LoadedModel::model`], and a family whose
//! cached passes support hooks; see
//! [`crate::models::AutoCausalConfig::supports_cached_hooks`].

use core::ops::Range;
use std::path::Path;

use burn::{
    module::Module,
    tensor::{Int, Tensor, backend::Backend},
};

use super::constraints::{GroupReorder, group_reorder};
use crate::{
    Result,
    architecture::types::*,
    cache::{CacheConfig, RowCopy},
    experiment::HiddenState,
    intervention::{AddedLayer, Component, Hooks, Layer, PointInfo, Stack},
};

/// Configuration behavior shared by every supported architecture family.
pub trait ArchitectureConfig: Clone + core::fmt::Debug + Send + Sync {
    /// Checkpoint `model_type` values accepted by this configuration.
    const MODEL_TYPES: &'static [&'static str];

    /// Validates all cross-field tensor and topology invariants.
    fn validate(&self) -> Result<()>;
}

/// Lifecycle operations required of an external autoregressive decode state.
///
/// Concrete payloads differ: attention keeps keys and values, MLA keeps latent
/// vectors, and recurrent mixers keep matrix-valued state. The common contract
/// deliberately exposes lifecycle rather than pretending those payloads are
/// interchangeable.
///
/// # Rows as separate sessions
///
/// Whole-batch generation needs only the required methods. The provided
/// methods from [`fork`](Self::fork) on treat every row as a session of its
/// own: a serving engine empties a finished row and gives it to the next
/// request while the other rows go on, starts a request from a prompt prefix
/// that another row already holds, and saves a conversation to disk. Their
/// defaults return an error that names the operation, so a state without them
/// is never silently wrong. Every state of this crate implements all of them,
/// except that a T5 state cannot narrow its focus, because its encoder output
/// belongs to the whole batch.
///
/// Row operations are exact and atomic: a copied row reads bit for bit like a
/// row that received the same tokens itself, and a failed call changes
/// nothing. They are described in detail at
/// [`TensorDecodeState`](crate::cache::TensorDecodeState).
pub trait DecodeState<B: Backend>: Send + core::fmt::Debug {
    /// Returns the number of independent sequences represented by the state.
    fn batch_size(&self) -> usize;

    /// Returns the maximum logical sequence length the state can represent.
    fn capacity(&self) -> usize;

    /// Returns each sequence's number of committed tokens.
    fn lengths(&self) -> &[usize];

    /// Clears every cached tensor and logical sequence length for reuse.
    fn reset(&mut self) -> Result<()>;

    /// Reorders or duplicates batch rows according to source indices.
    fn reorder(&mut self, indices: &[usize]) -> Result<()>;

    /// Reorders rows when every index stays inside its own group of rows.
    ///
    /// Rows are grouped consecutively, `group_size` at a time: row `d` belongs
    /// to group `d / group_size`, and every `indices[d]` must lie in the same
    /// group. Beam search uses this for the beams of one source. Callers also
    /// promise that the rows of a group share identical *immutable* state,
    /// such as one source's encoder output and its projected cross-attention
    /// keys and values, so an implementation may leave such state in place
    /// instead of gathering it; mutable history is reordered as by
    /// [`Self::reorder`].
    ///
    /// The default checks the grouping with a Verus-verified core, which also
    /// proves that a group-preserving reorder of a full batch reads only
    /// in-bounds rows, and delegates to [`Self::reorder`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Cache`] when `group_size` is zero or does not
    /// divide the batch, or when an index leaves its group; otherwise the
    /// errors of [`Self::reorder`]. Nothing changes on error.
    fn reorder_within_groups(&mut self, indices: &[usize], group_size: usize) -> Result<()> {
        let batch = self.batch_size();
        match group_reorder(indices, group_size, batch) {
            GroupReorder::InvalidGroupSize => Err(crate::Error::Cache(format!(
                "group-preserving reorder needs a group size dividing batch {batch}, found {group_size}"
            ))),
            GroupReorder::LeavesGroup { row } => Err(crate::Error::Cache(format!(
                "reorder index {} for row {row} leaves its group of {group_size} rows",
                indices[row]
            ))),
            GroupReorder::Preserved => self.reorder(indices),
        }
    }

    /// Rolls each sequence back to a previously computed logical length.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()>;

    /// Returns the device on which state tensors reside.
    fn device(&self) -> &B::Device;

    /// Returns an independent copy of the state.
    ///
    /// The copy shares its tensors with this state until either side writes,
    /// and no write of one side is ever visible in the other.
    ///
    /// # Errors
    ///
    /// Returns an error while a transaction is active or the focus is narrowed.
    fn fork(&self) -> Result<Self>
    where
        Self: Sized,
    {
        Err(unsupported("be forked"))
    }

    /// Replaces rows of this state by rows, or prompt prefixes of rows, of `source`.
    ///
    /// Both states belong to the same model; batch size and capacity may
    /// differ. All copies act at once.
    ///
    /// # Errors
    ///
    /// Returns an error for rows that do not exist or are named twice as a
    /// destination, tokens that `source` no longer holds or this state cannot
    /// hold, and states of different models.
    fn copy_rows(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()>
    where
        Self: Sized,
    {
        let _ = (source, copies);
        Err(unsupported("copy rows from another state"))
    }

    /// Replaces rows by other rows, or prompt prefixes of rows, of this state.
    ///
    /// All copies act at once. Copying a prefix of a row onto itself shortens
    /// just that row.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::copy_rows`].
    fn copy_rows_within(&mut self, copies: &[RowCopy]) -> Result<()> {
        let _ = copies;
        Err(unsupported("copy rows"))
    }

    /// Empties the named rows without touching any other row.
    ///
    /// # Errors
    ///
    /// Returns an error for a row that does not exist.
    fn clear_rows(&mut self, rows: &[usize]) -> Result<()> {
        let _ = rows;
        Err(unsupported("clear single rows"))
    }

    /// Returns how many leading tokens of `row`, at most `limit`, a copy can keep.
    ///
    /// The answer is `min(limit, length)` when the state still represents that
    /// prefix, and zero when it represents only the whole row (a wrapped
    /// sliding ring, a recurrent state).
    ///
    /// # Errors
    ///
    /// Returns an error for a row that does not exist.
    fn reusable_prefix(&self, row: usize, limit: usize) -> Result<usize> {
        let _ = (row, limit);
        Err(unsupported("tell which prefixes of a row can be copied"))
    }

    /// Returns whether every row can give back every prefix, however long it becomes.
    ///
    /// Full key-value caches can: [`Self::reusable_prefix`] is then always
    /// `min(limit, length)`. Sliding windows and recurrent states forget, so a
    /// prefix that is needed later must be copied while a row still has it.
    /// The default is `false`, which at worst leads to needless copies.
    fn keeps_every_prefix(&self) -> bool {
        false
    }

    /// Returns whether decoding tokens one by one leaves the state that prefilling them leaves.
    ///
    /// Families answer `true` when both paths evaluate one formula, so that
    /// the two agree up to rounding. A new prompt that begins with another
    /// row's *generated* tokens can then continue on a copy of that row.
    /// Nemotron-H answers `false`, because its reference code limits the
    /// Mamba-2 time step only in chunked scans. So does the default, which at
    /// worst leads to needless computation.
    fn decode_matches_prefill(&self) -> bool {
        false
    }

    /// Returns the number of allocated rows, whatever the focus.
    fn allocated_rows(&self) -> usize {
        self.batch_size()
    }

    /// Returns the allocated rows that model calls currently see.
    fn focused_rows(&self) -> Range<usize> {
        0..self.batch_size()
    }

    /// Makes later model calls see only the allocated rows `rows`, numbered from zero.
    ///
    /// [`Self::batch_size`] and [`Self::lengths`] then describe those rows, and
    /// a model call takes a batch of exactly that size. No tensor is copied.
    /// Operations on other rows need all of them focused again:
    /// `state.focus_rows(0..state.allocated_rows())`. A state that implements
    /// this also implements [`Self::allocated_rows`] and
    /// [`Self::focused_rows`], whose defaults know no focus.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty range and for one beyond the allocated rows.
    fn focus_rows(&mut self, rows: Range<usize>) -> Result<()> {
        let _ = rows;
        Err(unsupported("focus some of its rows"))
    }

    /// Saves the used part of every row to a SafeTensors file at `path`.
    ///
    /// `identity` names the model and checkpoint revision, and is compared
    /// when the file is loaded. The file contains what the model derived from
    /// the tokens, so it is as confidential as the text itself. It gets the
    /// permissions of any new file, even where it replaces one with stricter
    /// permissions.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be written, while a transaction
    /// is active, and when the focus is narrowed. An existing file survives a
    /// failed save.
    fn save(&self, path: &Path, identity: &str) -> Result<()> {
        let _ = (path, identity);
        Err(unsupported("be saved"))
    }

    /// Replaces this state by the one saved at `path`.
    ///
    /// The file is untrusted input: it must have been saved with the same
    /// `identity` from a state of the same batch size, capacity, and layout.
    /// To move rows into a state of another size, load into an equal state
    /// and use [`Self::copy_rows`].
    ///
    /// # Errors
    ///
    /// Returns an error, and changes nothing, for a damaged file, another
    /// identity, or another geometry.
    fn load(&mut self, path: &Path, identity: &str) -> Result<()> {
        let _ = (path, identity);
        Err(unsupported("be loaded from a file"))
    }
}

/// Error of a session operation that a decode state does not implement.
fn unsupported(operation: &str) -> crate::Error {
    crate::Error::Cache(format!("this decode state cannot {operation}"))
}

/// Backend-generic interface for decoder-only language models.
pub trait CausalLanguageModel<B: Backend>: Module<B> {
    /// Validated architecture configuration used to construct this model type.
    type Config: ArchitectureConfig;
    /// Architecture-specific external cache state.
    type State: DecodeState<B>;

    /// Evaluates a stateless, differentiable causal language-model forward pass.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>>;

    /// Allocates external decode state for a known batch and capacity policy.
    ///
    /// `batch_size` must equal `config.sequence_count()`; every implementation
    /// rejects a mismatch with an error before allocating anything. Prefer
    /// [`Self::new_decode_state_for`], which takes the batch from `config`.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State>;

    /// Allocates external decode state for `config.sequence_count()` sequences.
    ///
    /// The batch comes from the cache geometry itself, so it cannot disagree
    /// with it: `model.new_decode_state_for(CacheConfig::new(batch, capacity)?, &device)`.
    /// Equivalent to [`Self::new_decode_state`] with that batch.
    fn new_decode_state_for(&self, config: CacheConfig, device: &B::Device) -> Result<Self::State> {
        self.new_decode_state(config, config.sequence_count(), device)
    }

    /// Processes a prompt and initializes or extends its decode state.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>>;

    /// Processes one or more continuation tokens against existing state.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>>;
}

/// Backend-generic interface for encoder-decoder language models such as T5.
pub trait Seq2SeqLanguageModel<B: Backend>: Module<B> {
    /// Validated architecture configuration used to construct this model type.
    type Config: ArchitectureConfig;
    /// Decoder self-attention and projected cross-attention cache state.
    type State: DecodeState<B>;

    /// Encodes source tokens using bidirectional attention.
    fn encode(
        &self,
        source: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<EncoderOutput<B>>;

    /// Evaluates the complete stateless encoder-decoder graph.
    fn forward(&self, input: Seq2SeqInput<B>, options: &ForwardOptions)
    -> Result<Seq2SeqOutput<B>>;

    /// Allocates decoder state for a known batch and target capacity.
    ///
    /// `batch_size` must equal `config.sequence_count()`; every implementation
    /// rejects a mismatch with an error before allocating anything. Prefer
    /// [`Self::new_decode_state_for`], which takes the batch from `config`.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State>;

    /// Allocates decoder state for `config.sequence_count()` target sequences.
    ///
    /// The batch comes from the cache geometry itself, so it cannot disagree
    /// with it. Equivalent to [`Self::new_decode_state`] with that batch.
    fn new_decode_state_for(&self, config: CacheConfig, device: &B::Device) -> Result<Self::State> {
        self.new_decode_state(config, config.sequence_count(), device)
    }

    /// Projects encoder output and processes an initial decoder prompt.
    fn prefill_decoder(
        &self,
        encoder: &EncoderOutput<B>,
        decoder: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<Seq2SeqOutput<B>>;

    /// Extends the decoder sequence using self- and cross-attention state.
    fn decode(
        &self,
        encoder: &EncoderOutput<B>,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<Seq2SeqOutput<B>>;
}

/// A model whose complete stateless forward pass can run inside a hook scope.
///
/// Generic experiments use it to capture or edit activations without knowing
/// the family. For example, a TransformerLens-style activation cache:
///
/// ```
/// use burn::tensor::backend::Backend;
/// use transformers::{
///     ForwardOptions,
///     architecture::HookedModel,
///     intervention::{DynamicActivation, Hooks, PointInfo},
/// };
///
/// fn run_with_cache<B: Backend, M: HookedModel<B>>(
///     model: &M,
///     input: M::Input,
/// ) -> transformers::Result<(M::Output, Vec<(PointInfo, DynamicActivation<B>)>)> {
///     let mut hooks = Hooks::new();
///     let handles = model
///         .activation_points()?
///         .into_iter()
///         .map(|point| hooks.capture_dynamic(point))
///         .collect::<Vec<_>>();
///     let output = model.forward_with_hooks(input, &ForwardOptions::default(), &mut hooks)?;
///     let cache = handles
///         .iter()
///         .map(|handle| Ok((handle.point().clone(), hooks.get_dynamic(handle)?)))
///         .collect::<transformers::Result<_>>()?;
///     Ok((output, cache))
/// }
/// ```
pub trait HookedModel<B: Backend> {
    /// Complete model input, such as [`CausalLmInput`] or [`Seq2SeqInput`].
    type Input;
    /// Complete model output, such as [`CausalLmOutput`] or [`Seq2SeqOutput`].
    type Output;

    /// Every activation point the forward pass emits, in emission order.
    ///
    /// The points of a layer that a consumer [wrapped](crate::extension::ExtendedModel::wrap)
    /// around a computation make one exception. They follow all points of the
    /// computation, also those that the layer emits before it runs the computation.
    ///
    /// Returns a capability error when the model, or the variant behind an
    /// automatic loader, does not support hooks.
    fn activation_points(&self) -> Result<Vec<PointInfo>>;

    /// Every computation that a layer of your own can replace or wrap, in execution order.
    ///
    /// Give one to [`ExtendedModel::replace`](crate::extension::ExtendedModel::replace)
    /// or [`ExtendedModel::wrap`](crate::extension::ExtendedModel::wrap). The
    /// forward pass runs each of them through [`Hooks::around`]. Empty for a
    /// model that offers none; layers can still be inserted after its points.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::activation_points`].
    fn components(&self) -> Result<Vec<Component>> {
        Ok(Vec::new())
    }

    /// Every layer that consumers added to the model, in the order of their numbers.
    ///
    /// Empty for a model as its authors built it. An
    /// [`ExtendedModel`](crate::extension::ExtendedModel) lists its own layers after
    /// those of the model it extends, so that all of them have different addresses.
    fn added_layers(&self) -> Vec<AddedLayer> {
        Vec::new()
    }

    /// Runs the complete stateless forward pass in its own hook scope.
    ///
    /// Registered actions must name points from [`Self::activation_points`];
    /// edits change the returned output.
    fn forward_with_hooks(
        &self,
        input: Self::Input,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Self::Output>;
}

/// A model input that says which of its tokens are padding, and where the others stand.
///
/// Implemented by the crate's inputs. Implement it for the input type of your own
/// [`HookedModel`] to let consumers add layers to that model: a layer that
/// combines tokens has to skip the padding.
pub trait MaskedInput<B: Backend> {
    /// Returns the validity of the tokens that `stack` reads, or `None` when all are valid.
    fn token_mask(&self, stack: Stack) -> Option<&TokenMask<B>>;

    /// Returns the `[batch, token]` positions that the caller gave the tokens of `stack`.
    ///
    /// `None`, the default, says that the caller left the numbering to the model.
    fn position_ids(&self, stack: Stack) -> Option<&Tensor<B, 2, Int>> {
        let _ = stack;
        None
    }
}

impl<B: Backend> MaskedInput<B> for CausalLmInput<B> {
    /// Returns the mask of the only token sequence, whichever stack reads it.
    fn token_mask(&self, _stack: Stack) -> Option<&TokenMask<B>> {
        self.token_mask.as_ref()
    }

    /// Returns the positions of the only token sequence, whichever stack reads it.
    fn position_ids(&self, _stack: Stack) -> Option<&Tensor<B, 2, Int>> {
        self.position_ids.as_ref()
    }
}

impl<B: Backend> MaskedInput<B> for Seq2SeqInput<B> {
    /// Returns the mask of the source or of the target tokens.
    fn token_mask(&self, stack: Stack) -> Option<&TokenMask<B>> {
        match stack {
            Stack::Encoder => self.encoder.token_mask.as_ref(),
            Stack::Decoder => self.decoder.token_mask.as_ref(),
        }
    }

    /// Returns the positions of the source or of the target tokens.
    fn position_ids(&self, stack: Stack) -> Option<&Tensor<B, 2, Int>> {
        match stack {
            Stack::Encoder => self.encoder.position_ids.as_ref(),
            Stack::Decoder => self.decoder.position_ids.as_ref(),
        }
    }
}

/// A causal model whose cached passes run hooks.
///
/// [`generate_causal_with_hooks`](crate::generation::generate_causal_with_hooks)
/// drives these methods for a complete generation. Call them directly to run one
/// pass, or inside [`Hooks::run_passes`] for your own decoding loop.
///
/// A cached pass emits the points of [`Self::cached_activation_points`]. Tokens
/// are addressed by the pass's input columns and attention keys by cache
/// position, whatever the cache layout (see [`Hooks::run_pass`]). Queries, keys,
/// and values hold the pass's own tokens and are emitted before the cache is
/// written: an edited key or value stays in the cache, so every later token
/// attends to it. Hooks finish before the state is published, and a failing
/// action leaves the state as it was.
///
/// ```
/// use burn::tensor::{Int, Tensor, backend::Backend};
/// use transformers::{
///     CausalLmInput, ForwardOptions, Result, architecture::HookedCausalLanguageModel,
///     cache::CacheConfig, intervention::{Hooks, Layer},
/// };
///
/// /// Fills a cache with `prompt` whose residual stream after layer `layer` is ablated.
/// fn ablated_prompt<B: Backend, M: HookedCausalLanguageModel<B>>(
///     model: &M,
///     prompt: Tensor<B, 2, Int>,
///     cache: CacheConfig,
///     layer: usize,
/// ) -> Result<M::State> {
///     let mut state = model.new_decode_state_for(cache, &prompt.device())?;
///     let mut hooks = Hooks::new();
///     hooks.edit(Layer::decoder(layer).residual_post(), |hidden| hidden.zeros_like());
///     let input = CausalLmInput::new(prompt);
///     model.prefill_with_hooks(input, &mut state, &ForwardOptions::default(), &mut hooks)?;
///     Ok(state)
/// }
/// ```
pub trait HookedCausalLanguageModel<B: Backend>:
    CausalLanguageModel<B> + HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>>
{
    /// Every activation point a cached pass emits, in the order of
    /// [`HookedModel::activation_points`].
    ///
    /// The points of the stateless pass unless a family documents a difference.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`HookedModel::activation_points`].
    fn cached_activation_points(&self) -> Result<Vec<PointInfo>> {
        HookedModel::activation_points(self)
    }

    /// Runs [`CausalLanguageModel::prefill`] as one pass of `hooks`.
    ///
    /// # Errors
    ///
    /// Returns the errors of the plain call, hook registration errors before
    /// computation, and [`crate::Error::Intervention`] for failing actions.
    /// [`ForwardOptions::attentions`] is refused with
    /// [`crate::Error::BackendCapability`]: capture the attention pattern instead.
    fn prefill_with_hooks(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>>;

    /// Runs [`CausalLanguageModel::decode`] as one pass of `hooks`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::prefill_with_hooks`], and an error when
    /// actions are registered but no row has a token, unless the pass belongs
    /// to a sequence, where its columns count as skipped.
    fn decode_with_hooks(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>>;
}

/// A transformer stack that can be executed in explicit, resumable stages.
///
/// `embed` produces a raw [`HiddenState`] before layer zero, `run_layers`
/// advances it through a contiguous block range starting at
/// `state.next_layer`, and `normalize` applies the final normalization once.
/// Each `*_with_hooks` call is its own hook scope containing only that stage's
/// points; use one [`Hooks`] collection per stage. The provided methods run a
/// stage without hooks or the whole stack:
///
/// ```
/// use burn::tensor::backend::Backend;
/// use transformers::{CausalLmInput, architecture::StagedModel, intervention::Hooks};
///
/// /// Replaces the residual stream entering `layer` with a donor state.
/// fn patch_residual<B: Backend, M: StagedModel<B>>(
///     model: &M,
///     input: CausalLmInput<B>,
///     donor: burn::tensor::Tensor<B, 3>,
///     layer: usize,
/// ) -> transformers::Result<burn::tensor::Tensor<B, 3>> {
///     let state = model.embed(input)?;
///     let mut state = model.run_layers(state, 0..layer)?;
///     state.hidden = donor;
///     let state = model.run_layers(state, layer..model.num_layers())?;
///     Ok(model.normalize(state)?.hidden)
/// }
/// ```
pub trait StagedModel<B: Backend> {
    /// Number of blocks in the staged stack.
    fn num_layers(&self) -> usize;

    /// Stack whose [`Layer`] addresses the staged blocks emit.
    fn stack(&self) -> Stack;

    /// Embeds tokens into a raw state before layer zero, emitting the embedding point.
    fn embed_with_hooks(
        &self,
        input: CausalLmInput<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>>;

    /// Runs blocks `range`, which must start at `state.next_layer`, in one hook scope.
    fn run_layers_with_hooks(
        &self,
        state: HiddenState<B>,
        range: Range<usize>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>>;

    /// Applies the final normalization once, emitting the final-norm point.
    ///
    /// The state may have passed all blocks or only a prefix of them. The second is what
    /// a logit lens reads: the model's prediction if it stopped there.
    fn normalize_with_hooks(
        &self,
        state: HiddenState<B>,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<HiddenState<B>>;

    /// Address of block `index` in this stack.
    fn layer(&self, index: usize) -> Layer {
        self.stack().layer(index)
    }

    /// Embeds tokens without hooks.
    fn embed(&self, input: CausalLmInput<B>) -> Result<HiddenState<B>> {
        self.embed_with_hooks(input, &mut Hooks::new())
    }

    /// Runs a block range without hooks.
    fn run_layers(&self, state: HiddenState<B>, range: Range<usize>) -> Result<HiddenState<B>> {
        self.run_layers_with_hooks(state, range, &mut Hooks::new())
    }

    /// Applies the final normalization without hooks.
    fn normalize(&self, state: HiddenState<B>) -> Result<HiddenState<B>> {
        self.normalize_with_hooks(state, &mut Hooks::new())
    }

    /// Runs the whole stack: embedding, every block, and the final normalization.
    fn run_stack(&self, input: CausalLmInput<B>) -> Result<HiddenState<B>> {
        let state = self.embed(input)?;
        let state = self.run_layers(state, 0..self.num_layers())?;
        self.normalize(state)
    }
}

#[cfg(all(test, feature = "flex"))]
#[path = "traits_tests.rs"]
mod tests;
