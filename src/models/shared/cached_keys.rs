//! Keys and values of one batched cached step, for the decoders of [`super::routed_decoder`].
//!
//! # Storage
//!
//! The layers of a decoder store their keys and values in at most two native-KV groups
//! of one [`TensorDecodeState`], laid out `[batch, K, time, h]`:
//!
//! * a **full** group keeps every token. Its layers see their whole history, or the part
//!   of it inside the group's sliding window;
//! * a **ring** group keeps the last `W` tokens of layers that slide over `W` keys.
//!
//! [`CacheLayout`] says where each layer lives; the family plans it.
//!
//! # One step
//!
//! [`CachedKeys`] appends the compact block of a call ([`CompactBatch`]: slot `i` of row
//! `b` holds the row's `i`-th new token) to every layer in turn:
//!
//! 1. the query, key, and value points show the step's own tokens, *before* anything is
//!    stored, so that an edited key or value is what every later token attends to;
//! 2. a full layer writes its new keys and values *ahead*, into the slots behind the
//!    committed ones, and reads one view of all keys through a plan built once per step. A ring
//!    layer reads its history, appends the step's keys, and records them;
//! 3. one exclusion plane per group applies causality `j <= p`, the window `p - W < j`,
//!    and key validity. When all rows have the same length and no slot is padding, a full
//!    group without a window needs only the backend's bottom-right causality;
//! 4. attention emits the scores, the pattern, and what follows. The hook engine learns
//!    which cache position every key slot holds.
//!
//! Nothing is published here: [`CachedKeys::finish`] hands the pending writes to the
//! caller, which publishes them once the whole pass has succeeded.
//!
//! # Values that no query may see
//!
//! An excluded key has probability zero, which is harmless unless its value is not finite
//! (`0 · NaN = NaN`). A truncation leaves the values of dropped tokens in their slots, in a
//! ring too, and a step that failed leaves its own behind the tokens of a full group. These
//! values are zeroed before attention reads them. A state that knows its full group to hold
//! zeros there passes `clean_tail` and saves the masked copy. Values of tokens that the
//! cache still holds are never zeroed: an infinite one spoils the result of every query, in
//! front of a window as in a complete pass.
//!
//! A padding slot may see no key at all. Backends disagree about a softmax over nothing,
//! so the output of such slots is zeroed. Learned sinks give every query some probability
//! mass, so with them it stays as it is in a pass without hooks. In a pass with hooks it
//! is zeroed all the same: actions can make values infinite and then repair what the
//! tokens read from them, but no action reaches padding, and a router refuses it.

use core::num::NonZeroUsize;

use burn::tensor::{Bool, Int, Tensor, backend::Backend};

use crate::{
    CausalLmInput, Error, Result, TokenMask,
    attention::{AttentionProjection, GroupedQueryAttention},
    cache::{
        CacheConfig, KvBatchReadPlan, KvBatchSegment, KvLayerPair, NativeKvCacheSpec, StepBank,
        TensorDecodeState, TensorStepWrites,
    },
    intervention::{AttentionPoints, Hooks, KeyAxis, PassLayout},
    models::qwen3_5::model::batch::CompactBatch,
    operations,
    position::RotaryAngles,
};

use super::{routed_decoder::LayerKeys, rows::StatefulRows};

// Storage.

/// Where one layer's keys and values live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheSlot {
    /// The layer lives in the full-storage group.
    Full(
        /// Layer index inside the group.
        usize,
    ),
    /// The layer lives in the sliding-ring group.
    Ring(
        /// Layer index inside the group.
        usize,
    ),
}

/// One native-KV group: its index in the bank, its specification, and its layers' reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CacheGroup {
    /// Group index in the main bank.
    pub(crate) index: usize,
    /// Allocated geometry.
    pub(crate) spec: NativeKvCacheSpec,
    /// Keys that a query sees, itself included, or `None` for its whole history.
    pub(crate) window: Option<NonZeroUsize>,
}

/// The cache groups of a decoder and the slot of every layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CacheLayout {
    /// Slot of every decoder layer, in model order.
    pub(crate) slots: Vec<CacheSlot>,
    /// Full-storage group, when any layer uses it.
    pub(crate) full: Option<CacheGroup>,
    /// Sliding-ring group, when any layer uses it.
    pub(crate) ring: Option<CacheGroup>,
}

impl CacheLayout {
    /// Allocates the groups of this layout in a fresh decode state of `batch_size` rows.
    ///
    /// # Errors
    ///
    /// Returns allocation errors, and a cache error for groups that are not numbered in
    /// the order full, ring.
    pub(crate) fn allocate<B: Backend>(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &B::Device,
    ) -> Result<TensorDecodeState<B>> {
        let mut tensors = TensorDecodeState::new(config, batch_size, device)?;
        for group in [self.full, self.ring].into_iter().flatten() {
            let index = tensors.main_mut().add_native_kv(group.spec)?;
            if index != group.index {
                return Err(Error::Cache(format!(
                    "the native-KV group index must be {}, found {index}",
                    group.index
                )));
            }
        }
        Ok(tensors)
    }

    /// Returns whether `tensors` holds exactly the groups of this layout.
    pub(crate) fn is_held_by<B: Backend>(&self, tensors: &TensorDecodeState<B>) -> bool {
        let groups = [self.full, self.ring].into_iter().flatten();
        let bank = tensors.main();
        groups.clone().count() == bank.native_kv_count()
            && groups.into_iter().all(|group| {
                bank.native_kv(group.index)
                    .is_ok_and(|cache| cache.spec() == group.spec)
            })
    }

    /// Pairs the storage of every decoder layer in `source` with its storage here.
    ///
    /// Both layouts describe one model, but capacities may differ, and a
    /// sliding layer lives in the ring group only when its window is below
    /// the capacity.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cache`] when the layouts have different layer counts.
    pub(crate) fn fed_by(&self, source: &Self) -> Result<Vec<KvLayerPair>> {
        let own = self.locations();
        let other = source.locations();
        if own.len() != other.len() {
            return Err(Error::Cache(format!(
                "cannot copy rows from a decode state of {} layers into one of {}",
                other.len(),
                own.len()
            )));
        }
        Ok(other
            .into_iter()
            .zip(own)
            .map(|(source, destination)| KvLayerPair {
                source,
                destination,
            })
            .collect())
    }

    /// Returns the `(group, layer)` indices of every decoder layer, in model order.
    fn locations(&self) -> Vec<(usize, usize)> {
        let index = |group: Option<CacheGroup>| group.map_or(0, |group| group.index);
        self.slots
            .iter()
            .map(|slot| match *slot {
                CacheSlot::Full(layer) => (index(self.full), layer),
                CacheSlot::Ring(layer) => (index(self.ring), layer),
            })
            .collect()
    }

    /// Returns where layer `layer` lives: its group, its index there, and whether that is a ring.
    fn locate(&self, layer: usize) -> Option<(CacheGroup, usize, bool)> {
        match *self.slots.get(layer)? {
            CacheSlot::Full(slot) => Some((self.full?, slot, false)),
            CacheSlot::Ring(slot) => Some((self.ring?, slot, true)),
        }
    }
}

// The pass.

/// One validated call, laid out as a compact block.
pub(crate) struct CompactCall<B: Backend> {
    /// Which slot holds which of the caller's columns.
    pub(crate) batch: CompactBatch<B>,
    /// Token IDs `[batch, slot]`.
    pub(crate) tokens: Tensor<B, 2, Int>,
    /// Rotary positions `[batch, slot]`: the caller's, or else the cache positions.
    pub(crate) positions: Tensor<B, 2, Int>,
}

impl<B: Backend> CompactCall<B> {
    /// Lays out `input`, whose rows append to `lengths` cached tokens.
    ///
    /// Padding slots are evaluated and discarded, so they hold token 0 at position 0
    /// instead of the caller's arbitrary values.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`CompactBatch::new`].
    pub(crate) fn new(
        input: &CausalLmInput<B>,
        rows: &StatefulRows,
        lengths: &[usize],
    ) -> Result<Self> {
        let device = input.token_ids.device();
        let batch = CompactBatch::new(&rows.valid_indices, rows.sequence, lengths, &device)?;
        let positions = match &input.position_ids {
            Some(positions) => batch.compact(positions, 0),
            None => batch.cache_positions().clone(),
        };
        Ok(Self {
            tokens: batch.compact(&input.token_ids, 0),
            positions,
            batch,
        })
    }
}

/// Tells the hook engine which input column every slot of a [`CompactBatch`] holds.
///
/// `lengths` are the tokens that every row has in the cache before the pass.
///
/// # Errors
///
/// Returns the errors of [`PassLayout::compacted`].
pub(crate) fn pass_layout<B: Backend>(
    rows: &StatefulRows,
    lengths: &[usize],
    device: &B::Device,
) -> Result<PassLayout<B>> {
    let slots = compact_slots(&rows.valid_indices);
    PassLayout::compacted(rows.sequence, slots, lengths, device)
}

/// Lists the input column of every slot of a compact block, row by row.
///
/// Slot `i` of row `b` holds the column `valid_columns[b][i]`. Rows with fewer tokens than
/// the longest one end in slots without a column.
fn compact_slots(valid_columns: &[Vec<usize>]) -> Vec<Option<usize>> {
    let width = valid_columns.iter().map(Vec::len).max().unwrap_or(0);
    valid_columns
        .iter()
        .flat_map(|columns| (0..width).map(|slot| columns.get(slot).copied()))
        .collect()
}

/// What the layers of one group share during a step.
struct StepGroup<B: Backend> {
    /// Read of the full group through the step's own tokens, or of the ring's history.
    plan: KvBatchReadPlan<B>,
    /// Exclusions `[batch, H, slot, key]` (`true` = excluded), built by the group's first layer.
    mask: Option<Tensor<B, 4, Bool>>,
}

/// Keys of one batched step: cache groups, per-step plans, and shared masks.
pub(crate) struct CachedKeys<'s, B: Backend> {
    /// The state being extended; only this step writes it.
    tensors: &'s mut TensorDecodeState<B>,
    /// The step's pending writes.
    step: TensorStepWrites<B>,
    /// Layer-to-group assignment.
    layout: &'s CacheLayout,
    /// The step's compact block: slot validity and cache positions.
    batch: &'s CompactBatch<B>,
    /// Rotary tables of the block.
    angles: RotaryAngles<B>,
    /// Whether the full group is known to hold zeros behind every row's tokens.
    clean_tail: bool,
    /// Shared read and exclusions of the full group.
    full: Option<StepGroup<B>>,
    /// Shared read and exclusions of the ring group.
    ring: Option<StepGroup<B>>,
    /// Whether each decoder layer has attended, and so recorded its keys and values.
    attended: Vec<bool>,
}

impl<'s, B: Backend> CachedKeys<'s, B> {
    /// Starts a step that appends the compact `batch` to `tensors`.
    ///
    /// From the first write-ahead until publication a failure abandons bytes behind the
    /// rows' tokens, so a caller that tracks `clean_tail` clears its own flag for the
    /// duration of the step.
    ///
    /// # Errors
    ///
    /// Returns the errors of planning the step and its reads.
    pub(crate) fn new(
        tensors: &'s mut TensorDecodeState<B>,
        layout: &'s CacheLayout,
        batch: &'s CompactBatch<B>,
        angles: RotaryAngles<B>,
        clean_tail: bool,
    ) -> Result<Self> {
        let step = tensors.step(batch.counts())?;
        let full = layout
            .full
            .map(|group| tensors.kv_read_plan_through(&step, group.index))
            .transpose()?;
        let ring = layout
            .ring
            .map(|group| tensors.kv_read_plan(StepBank::Main, group.index))
            .transpose()?;
        let shared = |plan| StepGroup { plan, mask: None };
        Ok(Self {
            tensors,
            step,
            layout,
            batch,
            angles,
            clean_tail,
            full: full.map(shared),
            ring: ring.map(shared),
            attended: vec![false; layout.slots.len()],
        })
    }

    /// Returns every key that queries of a layer may see, storing the step's own.
    ///
    /// # Errors
    ///
    /// Returns cache errors.
    fn segment(
        &mut self,
        group: CacheGroup,
        slot: usize,
        ring: bool,
        projection: &AttentionProjection<B>,
    ) -> Result<KvBatchSegment<B>> {
        let (key, value) = (projection.key.clone(), projection.value.clone());
        let shared = if ring { &self.ring } else { &self.full };
        let plan = shared.as_ref().map(|shared| &shared.plan);
        let missing = || Error::Cache("a cached step read no keys".into());
        let plan = plan.ok_or_else(missing)?;
        if !ring {
            self.tensors
                .write_kv_ahead(&mut self.step, group.index, slot, key, value)?;
            return self
                .tensors
                .read_kv_through(&self.step, group.index, slot, plan)?
                .materialize()
                .ok_or_else(missing);
        }
        let history = self
            .tensors
            .main()
            .native_kv(group.index)?
            .read_batch(slot, plan)?;
        let fresh = self
            .tensors
            .step_token_segment(&self.step, key.clone(), value.clone())?;
        self.step.push_kv_batch(group.index, slot, key, value);
        history
            .with_segment(fresh)?
            .materialize()
            .ok_or_else(missing)
    }

    /// Returns the exclusions of a group and whether the attention call adds causality.
    ///
    /// A full-storage read is chronological. When every key is valid and the batch is
    /// uniform (one shared length, no padding slot), bottom-right causality alone is exact
    /// for a group without a window. Otherwise the group's first layer builds a plane
    /// that its other layers reuse.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`KvBatchSegment::exclusion_mask`].
    fn visibility(
        &mut self,
        group: CacheGroup,
        ring: bool,
        heads: usize,
        segment: &KvBatchSegment<B>,
    ) -> Result<(Option<Tensor<B, 4, Bool>>, bool)> {
        let whole = !ring && group.window.is_none();
        if whole && self.batch.is_uniform() && segment.key_valid().is_none() {
            return Ok((None, true));
        }
        let shared = if ring { &mut self.ring } else { &mut self.full };
        let known = shared.as_mut().map(|shared| &mut shared.mask);
        if let Some(Some(mask)) = &known {
            return Ok((Some(mask.clone()), false));
        }
        let mask = segment.exclusion_mask(self.batch.cache_positions(), heads, group.window)?;
        if let Some(known) = known {
            *known = Some(mask.clone());
        }
        Ok((Some(mask), false))
    }

    /// Ends the borrow of the state and returns the step's writes.
    ///
    /// Every layer of a state holds the same tokens. A layer whose attention an added
    /// layer replaced has no keys or values, so the step records zeros for it, which
    /// nothing reads: a decode state of an extended model works only with the same
    /// replacements.
    pub(crate) fn finish(mut self) -> TensorStepWrites<B> {
        let [batch, slots] = self.batch.cache_positions().dims();
        let device = self.batch.cache_positions().device();
        for layer in (0..self.attended.len()).filter(|&layer| !self.attended[layer]) {
            let Some((group, slot, _)) = self.layout.locate(layer) else {
                continue;
            };
            let spec = group.spec;
            let shape = [batch, spec.key_value_heads(), slots, spec.head_dimension()];
            let zeros = operations::zeros(shape, (&device, spec.dtype()));
            self.step
                .push_kv_batch(group.index, slot, zeros.clone(), zeros);
        }
        self.step
    }
}

impl<B: Backend> LayerKeys<B> for CachedKeys<'_, B> {
    /// Returns the block's rotary tables.
    fn angles(&self) -> &RotaryAngles<B> {
        &self.angles
    }

    /// Returns nothing, because [`pass_layout`] already names the padding slots.
    fn token_mask(&self) -> Option<&TokenMask<B>> {
        None
    }

    /// Attends over the layer's cached history and the step's own keys.
    ///
    /// Query, key, and value actions run first, on the step's own tokens, so the cache
    /// stores what they return.
    fn attend(
        &mut self,
        layer: usize,
        attention: &GroupedQueryAttention<B>,
        projection: AttentionProjection<B>,
        points: AttentionPoints,
        hooks: &mut Hooks<'_, B>,
    ) -> Result<Tensor<B, 3>> {
        let mut projection = projection.with_hooks(points, hooks)?;
        let (group, slot, ring) = self.layout.locate(layer).ok_or_else(|| {
            Error::Cache(format!("the decode state has no slot for layer {layer}"))
        })?;
        let segment = self.segment(group, slot, ring, &projection)?;
        self.attended[layer] = true;
        let (mask, causal) = self.visibility(group, ring, attention.query_heads, &segment)?;
        projection.key = segment.keys().clone();
        projection.value = if ring || !self.clean_tail {
            segment.masked_values()
        } else {
            segment.values().clone()
        };
        let output = hooks.with_keys(
            || Ok(key_axis(&segment, ring)),
            |hooks| {
                attention.attend_cached_with_hooks(projection, mask, None, causal, points, hooks)
            },
        )?;
        Ok(if attention.sinks.is_none() || hooks.has_work() {
            self.batch.zero_padding(output)
        } else {
            output
        })
    }
}

/// Names the cache position of every key slot for the hook engine.
///
/// A full read is chronological: slot `k` holds position `k` of every row that has one. A
/// ring returns its slots in storage order.
fn key_axis<B: Backend>(segment: &KvBatchSegment<B>, ring: bool) -> KeyAxis<B> {
    let positions = segment.key_positions().clone();
    let valid = segment.key_valid().cloned();
    if ring {
        KeyAxis::stored(positions, valid)
    } else {
        KeyAxis::chronological(positions, valid)
    }
}

#[cfg(test)]
#[path = "cached_keys_tests.rs"]
mod tests;
