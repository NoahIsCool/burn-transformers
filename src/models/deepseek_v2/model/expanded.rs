//! Keys and values of the layers whose latents no longer describe them.
//!
//! The cache of latent attention stores one latent and one rotary key per token, from which
//! every head derives its key and its value. An action that edits a key, a value, or what a
//! single head reads has no latent to store (see [`crate::mla`]). From the first pass with
//! such an edit on, the decode state therefore also holds the keys and values themselves,
//! for that layer alone:
//!
//! 1. that pass expands the latents of the tokens that the layer already holds,
//! 2. it and every later pass append the keys and values of their own tokens, and
//! 3. attention reads them instead of the latents, in the reference equations.
//!
//! The latents are written in any case, so a layer can return to them.
//!
//! # How long a layer stays expanded
//!
//! Every row remembers a slot before which no key or value is edited, or that none is at
//! all ([`crate::models::deepseek_v2::plan`] proves the bookkeeping). All tokens of a pass
//! with such an edit count as edited, because an action does not report which of them it
//! changed. A reset, a truncation, the rollback of a speculative step, or a new order of the
//! rows can remove the last of these tokens. The latents then describe every token again,
//! and the expansion is released.
//!
//! # Layout, memory, and atomicity
//!
//! A layer has one plane `[batch, capacity, H (d_k + d_v)]` with the keys of all heads, each
//! followed by its value. That is what a cache of ordinary attention would hold: for
//! DeepSeek-V2-Lite 5,120 numbers per token instead of the 576 of a latent. Slots are
//! positions as in the latent cache, and the lengths of the decode state count for both, so
//! this module keeps none. A pass writes only slots beyond the lengths, which no read
//! reaches. What else it changes (the layers it expanded and the rows it edited) waits in an
//! [`ExpandedStep`](expanded::ExpandedStep) until the pass is published.

use burn::tensor::{DType, Int, Tensor, TensorData, backend::Backend};

use super::decode::latent_bytes;
use crate::{
    Result,
    cache::{
        CacheConfig, KvBatchAppend, KvBatchSegment, KvCacheStorage, NativeKvCache,
        NativeKvCacheSpec,
    },
    layout,
    mla::ExpandedKeys,
    models::deepseek_v2::{
        DeepseekV2Config,
        plan::{LatentBytes, first_edited_after, first_edited_within},
    },
};

/// Extents of the keys and values of one token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HeadShape {
    /// Attention heads `H`.
    heads: usize,
    /// Channels `d_k` of a key, content and rotary ones.
    key: usize,
    /// Channels `d_v` of a value.
    value: usize,
}

impl HeadShape {
    /// Returns the extents of a model.
    fn of(config: &DeepseekV2Config) -> Self {
        Self {
            heads: config.num_attention_heads,
            key: config.qk_head_dim(),
            value: config.v_head_dim,
        }
    }

    /// Returns the numbers that a layer holds per token, `H (d_k + d_v)`.
    const fn width(self) -> usize {
        self.heads * (self.key + self.value)
    }
}

/// Keys and values of one layer.
#[derive(Debug)]
struct ExpandedLayer<B: Backend> {
    /// Extents of the keys and values.
    shape: HeadShape,
    /// One plane `[batch, 1, capacity, width]`, whose slots are positions.
    cache: NativeKvCache<B>,
    /// Size of the plane.
    bytes: LatentBytes,
    /// Lower bound of the edited slots of every row, `None` for a row without any.
    first_edited: Vec<Option<usize>>,
}

impl<B: Backend> ExpandedLayer<B> {
    /// Writes keys and values `[batch, head, block, ·]` into the slots of `placement`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`NativeKvCache::write_latent_batch`].
    fn write(&mut self, placement: &KvBatchAppend, tokens: ExpandedKeys<B>) -> Result<()> {
        let plane = Tensor::cat(vec![tokens.keys, tokens.values], 3);
        self.cache
            .write_latent_batch(0, placement, layout::join_heads(plane))?;
        Ok(())
    }

    /// Reads the keys and values of the slots that `latents` covers.
    ///
    /// Slots without a token may hold stale bytes. They are zeroed, as those of `latents`
    /// are before they are used.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`NativeKvCache::keys`].
    fn read(&self, latents: &KvBatchSegment<B>) -> Result<ExpandedKeys<B>> {
        let [batch, _, slots, _] = latents.keys().dims();
        let HeadShape { heads, key, value } = self.shape;
        let plane = self.cache.keys(0)?.clone().narrow(2, 0, slots);
        let positions = latents.key_positions().clone();
        let valid = latents.key_valid().cloned();
        let plane = KvBatchSegment::from_parts(plane.clone(), plane, positions, valid);
        let plane = layout::reshape(plane.masked_values(), [batch, slots, self.shape.width()]);
        let plane = layout::split_heads(plane, heads);
        Ok(ExpandedKeys {
            keys: plane.clone().narrow(3, 0, key),
            values: plane.narrow(3, key, value),
        })
    }
}

/// What a pass changes beside the slots of its tokens; see [`ExpandedKeyStore::publish`].
#[derive(Debug)]
pub(super) struct ExpandedStep<B: Backend> {
    /// Slots of the tokens of the pass, the same as in the latent cache.
    placement: KvBatchAppend,
    /// Layers that the pass expanded.
    opened: Vec<(usize, ExpandedLayer<B>)>,
    /// Layers in which an action may have changed a key or value of the pass.
    edited: Vec<usize>,
}

impl<B: Backend> ExpandedStep<B> {
    /// Describes a pass that appends `counts[b]` tokens to row `b` from slot `starts[b]` on.
    ///
    /// They are the first entries of the row in a packed block of `block` columns.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KvBatchAppend::right_padded`].
    pub(super) fn new(starts: &[usize], counts: &[usize], block: usize) -> Result<Self> {
        Ok(Self {
            placement: KvBatchAppend::right_padded(starts, counts, block)?,
            opened: Vec::new(),
            edited: Vec::new(),
        })
    }

    /// Records that an action may have changed a key or value of `layer`.
    pub(super) fn mark_edited(&mut self, layer: usize) {
        self.edited.push(layer);
    }
}

/// Expansions of a decode state, at most one per layer.
#[derive(Debug)]
pub(super) struct ExpandedKeyStore<B: Backend> {
    /// The layers that hold their keys and values.
    layers: Vec<Option<ExpandedLayer<B>>>,
    /// Extents of the keys and values.
    shape: HeadShape,
    /// Capacity of the decode state.
    config: CacheConfig,
    /// Rows of the decode state.
    batch: usize,
    /// Dtype of the latents, keys, and values.
    dtype: DType,
    /// Name of the model's generation in errors.
    family: &'static str,
}

impl<B: Backend> ExpandedKeyStore<B> {
    /// Starts without an expansion for a state with `batch` rows.
    pub(super) fn new(
        model: &DeepseekV2Config,
        config: CacheConfig,
        batch: usize,
        dtype: DType,
    ) -> Self {
        Self {
            layers: (0..model.num_hidden_layers).map(|_| None).collect(),
            shape: HeadShape::of(model),
            config,
            batch,
            dtype,
            family: model.family(),
        }
    }

    /// Whether the keys and values of a model have the extents of this state.
    pub(super) fn fits(&self, model: &DeepseekV2Config) -> bool {
        self.shape == HeadShape::of(model)
    }

    /// Whether `layer` holds its keys and values.
    pub(super) fn holds(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Option::is_some)
    }

    /// Lists the layers that hold their keys and values, in order.
    pub(super) fn held(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.layers.len()).filter(|&layer| self.holds(layer))
    }

    /// Returns the size of all expansions.
    pub(super) fn bytes(&self) -> impl Iterator<Item = LatentBytes> + '_ {
        self.layers.iter().flatten().map(|layer| layer.bytes)
    }

    /// Stores the keys and values of a pass and returns those of all tokens of `layer`.
    ///
    /// `fresh` are those of the packed block, `[batch, head, block, ·]`. A layer that is not
    /// expanded yet takes `past(n)` first, the keys and values of its first `n` slots.
    /// `latents` is the read of the pass from the latent cache. The result covers the same
    /// slots and is zero in those without a token.
    ///
    /// # Errors
    ///
    /// Returns the errors of `past`, a configuration error for an expansion whose size
    /// cannot be represented, and those of the cache.
    pub(super) fn append(
        &mut self,
        step: &mut ExpandedStep<B>,
        layer: usize,
        fresh: ExpandedKeys<B>,
        past: impl FnOnce(usize) -> Result<ExpandedKeys<B>>,
        latents: &KvBatchSegment<B>,
    ) -> Result<ExpandedKeys<B>> {
        if let Some(Some(held)) = self.layers.get_mut(layer) {
            held.write(&step.placement, fresh)?;
            return held.read(latents);
        }
        let mut opened = self.open(&latents.keys().device())?;
        let lengths = step.placement.starts();
        let earlier = lengths.iter().copied().max().unwrap_or(0);
        if earlier > 0 {
            let placement = KvBatchAppend::right_padded(&vec![0; self.batch], lengths, earlier)?;
            opened.write(&placement, past(earlier)?)?;
        }
        opened.write(&step.placement, fresh)?;
        let expanded = opened.read(latents)?;
        step.opened.push((layer, opened));
        Ok(expanded)
    }

    /// Allocates the plane of one layer.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a size that cannot be represented, and the errors
    /// of the allocation.
    fn open(&self, device: &B::Device) -> Result<ExpandedLayer<B>> {
        let width = self.shape.width();
        let bytes = latent_bytes(
            self.batch,
            self.config.capacity(),
            width,
            1,
            self.dtype,
            self.family,
        )?;
        let spec = NativeKvCacheSpec::latent(1, width, KvCacheStorage::Full, self.dtype)?;
        Ok(ExpandedLayer {
            shape: self.shape,
            cache: NativeKvCache::new(self.config, self.batch, spec, device)?,
            bytes,
            first_edited: vec![None; self.batch],
        })
    }

    /// Keeps what a pass changed, once its tokens count.
    pub(super) fn publish(&mut self, step: ExpandedStep<B>) {
        for (layer, opened) in step.opened {
            self.layers[layer] = Some(opened);
        }
        let (starts, counts) = (step.placement.starts(), step.placement.counts());
        for layer in step.edited {
            let Some(layer) = &mut self.layers[layer] else {
                continue;
            };
            for ((first, &start), &count) in layer.first_edited.iter_mut().zip(starts).zip(counts) {
                *first = first_edited_after(*first, start, count);
            }
        }
    }

    /// Releases the layers without an edited key or value among the tokens that are left.
    ///
    /// Row `b` holds `lengths[b]` tokens. Later ones no longer exist, and new ones take
    /// their slots.
    pub(super) fn retain(&mut self, lengths: &[usize]) {
        for slot in &mut self.layers {
            let Some(layer) = slot else { continue };
            for (first, &length) in layer.first_edited.iter_mut().zip(lengths) {
                *first = first_edited_within(*first, length);
            }
            if layer.first_edited.iter().all(Option::is_none) {
                *slot = None;
            }
        }
    }

    /// Gives row `b` what row `rows[b]` holds; `rows` name rows of the state.
    pub(super) fn reorder(&mut self, rows: &[usize], device: &B::Device) {
        if self.held().next().is_none() {
            return;
        }
        let selection = rows.iter().map(|&row| row as i64).collect::<Vec<_>>();
        let selection =
            Tensor::<B, 1, Int>::from_data(TensorData::new(selection, [rows.len()]), device);
        for layer in self.layers.iter_mut().flatten() {
            layer.cache.reorder_rows(&selection);
            layer.first_edited = rows.iter().map(|&row| layer.first_edited[row]).collect();
        }
    }
}

#[cfg(test)]
#[path = "expanded_tests.rs"]
/// Edited keys and values through every operation on a decode state.
mod tests;
