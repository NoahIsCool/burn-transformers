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
//! This happens row by row. A pass reads nothing of a row to which it appends no token,
//! so it leaves the row's tokens unexpanded; the first later pass that appends one expands
//! them. The same holds for a row that another state gives to an expanded layer without
//! keys and values of its own. The `rows` module moves edited keys together with their
//! rows; clearing or replacing a row removes them.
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
//! reaches, and slots of rows that are not expanded yet, which no read reaches either. What
//! else it changes (the layers it expanded and what they hold of each row) waits in an
//! [`ExpandedStep`](expanded::ExpandedStep) until the pass is published.

mod rows;

use core::ops::Range;

use burn::tensor::{DType, Int, Tensor, TensorData, backend::Backend};

use super::decode::latent_bytes;
use crate::{
    Result,
    cache::{
        CacheConfig, KvBatchAppend, KvBatchSegment, KvCacheStorage, NativeKvCache,
        NativeKvCacheSpec, RowFocus,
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

/// What an expanded layer holds of one row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowKeys {
    /// Nothing that can be read. The latents describe every token of the row, and the next
    /// pass that appends one expands them.
    Latents,
    /// The keys and values of all its tokens.
    Held {
        /// Lower bound of the edited slots, `None` without any.
        first_edited: Option<usize>,
    },
}

impl RowKeys {
    /// Returns a lower bound of the edited slots, `None` without any.
    const fn first_edited(self) -> Option<usize> {
        match self {
            Self::Latents => None,
            Self::Held { first_edited } => first_edited,
        }
    }

    /// Describes the first `length` tokens of the row.
    fn within(self, length: usize) -> Self {
        match self {
            Self::Latents => Self::Latents,
            Self::Held { first_edited } => Self::Held {
                first_edited: first_edited_within(first_edited, length),
            },
        }
    }

    /// Describes the row after a pass that stored `count` tokens from slot `start` on.
    ///
    /// The pass has expanded the earlier ones if they were not. `is_edited` says whether an
    /// action may have changed a key or value of the new ones.
    fn after(self, start: usize, count: usize, is_edited: bool) -> Self {
        let first = self.first_edited();
        Self::Held {
            first_edited: match is_edited {
                true => first_edited_after(first, start, count),
                false => first,
            },
        }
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
    /// What the plane holds of every row.
    rows: Vec<RowKeys>,
}

impl<B: Backend> ExpandedLayer<B> {
    /// Stores the tokens of a pass and returns the keys and values of all its tokens.
    ///
    /// `rows` are the rows of the pass; [`ExpandedKeyStore::append`] describes the rest.
    ///
    /// # Errors
    ///
    /// Returns the errors of `past` and of the cache.
    fn append(
        &mut self,
        placement: &KvBatchAppend,
        rows: Range<usize>,
        fresh: ExpandedKeys<B>,
        past: impl FnOnce(usize) -> Result<ExpandedKeys<B>>,
        latents: &KvBatchSegment<B>,
    ) -> Result<ExpandedKeys<B>> {
        let earlier = self.rows[rows.clone()]
            .iter()
            .zip(placement.starts().iter().zip(placement.counts()))
            .map(|(row, (&start, &count))| match row {
                // The read of a pass leaves out rows without a new token.
                RowKeys::Latents if count > 0 => start,
                _ => 0,
            })
            .collect::<Vec<_>>();
        let longest = earlier.iter().copied().max().unwrap_or(0);
        if longest > 0 {
            let all = KvBatchAppend::right_padded(&vec![0; earlier.len()], &earlier, longest)?;
            self.write(&all, past(longest)?)?;
        }
        self.write(placement, fresh)?;
        self.read(rows, latents)
    }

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

    /// Reads the keys and values of `rows` in the slots that `latents` covers.
    ///
    /// Slots without a token may hold stale bytes. They are zeroed, as those of `latents`
    /// are before they are used.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`NativeKvCache::keys`].
    fn read(&self, rows: Range<usize>, latents: &KvBatchSegment<B>) -> Result<ExpandedKeys<B>> {
        let [batch, _, slots, _] = latents.keys().dims();
        let HeadShape { heads, key, value } = self.shape;
        let width = self.shape.width();
        let plane = self.cache.keys(0)?.clone();
        let plane = plane.slice([rows, 0..1, 0..slots, 0..width]);
        let positions = latents.key_positions().clone();
        let valid = latents.key_valid().cloned();
        let plane = KvBatchSegment::from_parts(plane.clone(), plane, positions, valid);
        let plane = layout::reshape(plane.masked_values(), [batch, slots, width]);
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
    /// Expanded layers that stored the tokens of the pass.
    stored: Vec<usize>,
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
            stored: Vec::new(),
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
    /// Rows of the decode state, and those that its passes see.
    focus: RowFocus,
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
            focus: RowFocus::all(batch),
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
    /// `fresh` are those of the packed block, `[batch, head, block, ·]`. Rows of the pass
    /// that are not expanded yet take `past(n)` first, the keys and values of the first `n`
    /// slots. `latents` is the read of the pass from the latent cache. The result covers the
    /// same rows and slots and is zero in those without a token.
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
        let rows = self.focus.range();
        let expanded = if let Some(Some(held)) = self.layers.get_mut(layer) {
            held.append(&step.placement, rows, fresh, past, latents)?
        } else {
            let mut opened = self.open(&latents.keys().device())?;
            let expanded = opened.append(&step.placement, rows, fresh, past, latents)?;
            step.opened.push((layer, opened));
            expanded
        };
        step.stored.push(layer);
        Ok(expanded)
    }

    /// Allocates the plane of one layer, in which no row is expanded yet.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a size that cannot be represented, and the errors
    /// of the allocation.
    fn open(&self, device: &B::Device) -> Result<ExpandedLayer<B>> {
        let width = self.shape.width();
        let batch = self.focus.total();
        let bytes = latent_bytes(
            batch,
            self.config.capacity(),
            width,
            1,
            self.dtype,
            self.family,
        )?;
        let spec = NativeKvCacheSpec::latent(1, width, KvCacheStorage::Full, self.dtype)?;
        let mut cache = NativeKvCache::new(self.config, batch, spec, device)?;
        cache.set_focus(self.focus);
        Ok(ExpandedLayer {
            shape: self.shape,
            cache,
            bytes,
            rows: vec![RowKeys::Latents; batch],
        })
    }

    /// Keeps what a pass changed, once its tokens count.
    pub(super) fn publish(&mut self, step: ExpandedStep<B>) {
        for (layer, opened) in step.opened {
            self.layers[layer] = Some(opened);
        }
        let (starts, counts) = (step.placement.starts(), step.placement.counts());
        for layer in step.stored {
            let is_edited = step.edited.contains(&layer);
            let Some(layer) = &mut self.layers[layer] else {
                continue;
            };
            let rows = layer.rows[self.focus.range()].iter_mut();
            for (row, (&start, &count)) in rows.zip(starts.iter().zip(counts)) {
                if count > 0 {
                    *row = row.after(start, count, is_edited);
                }
            }
        }
    }

    /// Releases the layers without an edited key or value among the tokens that are left.
    ///
    /// Row `b` holds `lengths[b]` tokens. Later ones no longer exist, and new ones take
    /// their slots.
    pub(super) fn retain(&mut self, lengths: &[usize]) {
        for layer in self.layers.iter_mut().flatten() {
            for (row, &length) in layer.rows.iter_mut().zip(lengths) {
                *row = row.within(length);
            }
        }
        self.release();
    }

    /// Releases the layers without an edited key or value.
    fn release(&mut self) {
        for slot in &mut self.layers {
            let is_edited = |layer: &ExpandedLayer<B>| {
                let mut rows = layer.rows.iter();
                rows.any(|row| row.first_edited().is_some())
            };
            if !slot.as_ref().is_some_and(is_edited) {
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
            layer.rows = rows.iter().map(|&row| layer.rows[row]).collect();
        }
    }
}

#[cfg(test)]
#[path = "expanded_tests.rs"]
/// Edited keys and values through every operation on a decode state.
mod tests;
