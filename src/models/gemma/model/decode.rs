//! Batched cached prefill and decode of Gemma models.
//!
//! Gemma runs the dense-decoder engine's cache step unchanged (see the Llama
//! family's `model::decode` documentation for the step itself): every call
//! validates its rows with one device-to-host read, runs one model pass over
//! the whole `[batch, Q]` block of new tokens, and publishes the step
//! atomically. Global layers live in one full-storage group written ahead
//! and read through a per-step plan; sliding layers whose window is below
//! the cache capacity share one ring group of `sliding_window` slots, so a
//! Gemma 3 4B cache of capacity `C > 1024` stores 29 of its 34 layers in
//! rings of 1024 positions instead of `C`. Masks always use cache positions;
//! rotary tables use the explicit `position_ids` when given, per layer type.
//!
//! [`GemmaDecodeState`] wraps the engine's state type so a Llama-family
//! state can never be passed to a Gemma model (or vice versa) by type, and a
//! state allocated for another Gemma geometry is rejected at run time.

use core::ops::Range;
use std::path::Path;

use burn::tensor::backend::Backend;

use crate::{
    CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput, ForwardOptions, Result,
    architecture::{DecodeState, HookedCausalLanguageModel},
    cache::{CacheConfig, RowCopy, TensorDecodeState},
    intervention::Hooks,
    models::llama::{
        LlamaDecodeState,
        model::engine::{self, Phase},
    },
};

use super::{GemmaConfig, GemmaForCausalLm};

/// External KV state of a Gemma model: full storage for global layers, a ring for sliding ones.
#[derive(Debug)]
pub struct GemmaDecodeState<B: Backend> {
    /// The dense-decoder engine's cache groups, lengths, and clean-tail flag.
    inner: LlamaDecodeState<B>,
}

impl<B: Backend> GemmaDecodeState<B> {
    /// Borrows the generic cache state for diagnostics and lifecycle integration.
    #[must_use]
    pub const fn tensor_state(&self) -> &TensorDecodeState<B> {
        self.inner.tensor_state()
    }

    /// Returns how many layers live in a sliding ring rather than full storage.
    #[must_use]
    pub fn ring_layers(&self) -> usize {
        self.inner.ring_layers()
    }
}

impl<B: Backend> DecodeState<B> for GemmaDecodeState<B> {
    /// Returns the number of rows.
    fn batch_size(&self) -> usize {
        self.inner.batch_size()
    }

    /// Returns the logical capacity per row.
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Returns each row's committed token count.
    fn lengths(&self) -> &[usize] {
        self.inner.lengths()
    }

    /// Clears every row and zeroes every cache group.
    fn reset(&mut self) -> Result<()> {
        self.inner.reset()
    }

    /// Reorders or duplicates rows across every group atomically.
    fn reorder(&mut self, indices: &[usize]) -> Result<()> {
        self.inner.reorder(indices)
    }

    /// Rolls rows back to shorter lengths (ring groups only within their window).
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        self.inner.truncate(lengths)
    }

    /// Returns the device holding the cache.
    fn device(&self) -> &B::Device {
        self.inner.device()
    }

    /// Returns an independent state that shares its cache tensors until either side writes.
    fn fork(&self) -> Result<Self> {
        Ok(Self {
            inner: self.inner.fork()?,
        })
    }

    /// Replaces rows by rows, or prompt prefixes of rows, of another state of this model.
    fn copy_rows(&mut self, source: &Self, copies: &[RowCopy]) -> Result<()> {
        self.inner.copy_rows(&source.inner, copies)
    }

    /// Copies rows or prefixes of rows within the state.
    fn copy_rows_within(&mut self, copies: &[RowCopy]) -> Result<()> {
        self.inner.copy_rows_within(copies)
    }

    /// Empties rows without touching the others.
    fn clear_rows(&mut self, rows: &[usize]) -> Result<()> {
        self.inner.clear_rows(rows)
    }

    /// Asks every cache group how much of a row's prefix it still holds.
    fn reusable_prefix(&self, row: usize, limit: usize) -> Result<usize> {
        self.inner.reusable_prefix(row, limit)
    }

    /// Returns whether no layer has a sliding window that forgets.
    fn keeps_every_prefix(&self) -> bool {
        self.inner.keeps_every_prefix()
    }

    /// Asks the shared decoder's state.
    fn decode_matches_prefill(&self) -> bool {
        self.inner.decode_matches_prefill()
    }

    /// Returns the number of allocated rows.
    fn allocated_rows(&self) -> usize {
        self.inner.allocated_rows()
    }

    /// Returns the rows that model calls see.
    fn focused_rows(&self) -> Range<usize> {
        self.inner.focused_rows()
    }

    /// Narrows or widens the rows that model calls see.
    fn focus_rows(&mut self, rows: Range<usize>) -> Result<()> {
        self.inner.focus_rows(rows)
    }

    /// Saves the used part of every row.
    fn save(&self, path: &Path, identity: &str) -> Result<()> {
        self.inner.save(path, identity)
    }

    /// Restores a state saved from the same model identity and geometry.
    fn load(&mut self, path: &Path, identity: &str) -> Result<()> {
        self.inner.load(path, identity)
    }
}

impl<B: Backend> CausalLanguageModel<B> for GemmaForCausalLm<B> {
    /// The serialized checkpoint configuration.
    type Config = GemmaConfig;
    /// External KV state.
    type State = GemmaDecodeState<B>;

    /// Delegates to the stateless forward pass.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        GemmaForCausalLm::forward(self, input, options)
    }

    /// Allocates full and sliding-ring KV groups for `batch_size` rows.
    ///
    /// The capacity may not exceed `max_position_embeddings`.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        Ok(GemmaDecodeState {
            inner: LlamaDecodeState::for_graph(self, config, batch_size, device)?,
        })
    }

    /// Appends prompt rows (each with at least one valid token) in one batched step.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        engine::forward_cached(self, input, &mut state.inner, options, Phase::Prefill)
    }

    /// Appends continuation tokens in one batched step; fully masked rows are no-ops.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        engine::forward_cached(self, input.into(), &mut state.inner, options, Phase::Decode)
    }
}

impl<B: Backend> HookedCausalLanguageModel<B> for GemmaForCausalLm<B> {
    /// Runs [`CausalLanguageModel::prefill`] as one hook pass.
    fn prefill_with_hooks(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        engine::forward_cached_with_hooks(
            self,
            input,
            &mut state.inner,
            options,
            Phase::Prefill,
            hooks,
        )
    }

    /// Runs [`CausalLanguageModel::decode`] as one hook pass.
    fn decode_with_hooks(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<CausalLmOutput<B>> {
        engine::forward_cached_with_hooks(
            self,
            input.into(),
            &mut state.inner,
            options,
            Phase::Decode,
            hooks,
        )
    }
}

#[cfg(test)]
#[path = "decode_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "hooked_decode_tests.rs"]
mod hooked_tests;
