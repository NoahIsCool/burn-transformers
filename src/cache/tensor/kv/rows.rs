//! Row-level lifecycle of a KV group: fork, copy, clear, and focus.
//!
//! All index decisions come from the pure planners in `row_copy.rs`. One
//! [`KvRowPlan`] describes a row copy for every layer of a group, because all
//! layers share the storage mode, the widths, and the row lengths; applying
//! it moves the planned time slots `[1, heads, slots, dim]` of each plane and
//! cannot fail.
//!
//! # Sharing and copies
//!
//! Burn tensors are reference-counted handles. A [fork](NativeKvCache::fork)
//! therefore clones handles, not data: both groups read the same buffers
//! until one of them writes, and that write first copies the plane it
//! touches, because backends update a buffer in place only when nobody else
//! holds it. `operations::assign_region` keeps that rule for the in-place
//! writes of inference Flex.
//!
//! The same rule decides how a group copies between its *own* rows. A slice
//! of a plane is a view that keeps the plane shared, so writing while such a
//! view is alive would copy the whole plane, all rows and all capacity. Such
//! copies first [detach](detached) the slots they read into tensors of their
//! own and only then write, so their cost is the copied slots alone, and every
//! read happens before every write.

use burn::tensor::{Tensor, backend::Backend};

use crate::cache::identity::IdentityToken;
use crate::cache::tensor::focus::RowFocus;
use crate::cache::tensor::row_copy::{
    ResolvedCopy, RowStorage, SlotCopy, SlotCopyViolation, plan_slot_copies, stale_slots,
};
use crate::operations;

use super::{
    KvCacheStorage, KvLayer, NativeKvCache, NativeKvCacheSpec, NonZeroUsize, Range,
    TensorCacheError, TensorCacheResult, segment_error,
};

/// Planned time slots of one row copy, valid for every layer of a group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KvRowPlan {
    /// Allocated source row.
    source: usize,
    /// Allocated destination row.
    destination: usize,
    /// Slot runs to copy, in chronological order.
    slots: Vec<SlotCopy>,
    /// Destination slots that held older tokens and are zeroed.
    stale: Vec<Range<usize>>,
}

/// One slot run read from a source layer, ready to be written.
struct SlotValues<B: Backend> {
    /// Allocated destination row.
    row: usize,
    /// First destination of the run.
    destination: Range<usize>,
    /// Second destination in a mirrored ring.
    mirror: Option<Range<usize>>,
    /// The run's values `[1, heads, slots, dim]`, one tensor per plane.
    planes: Vec<Tensor<B, 4>>,
}

impl<B: Backend> NativeKvCache<B> {
    /// Returns an independent group that shares this group's buffers until either writes.
    ///
    /// The copy has its own identity, so read plans of one group are never
    /// accepted by the other. The owning state forks only outside a
    /// transaction, where the staging buffers hold no reachable proposal.
    pub(crate) fn fork(&self) -> Self {
        debug_assert!(!self.staging_active);
        Self {
            config: self.config,
            spec: self.spec,
            device: self.device.clone(),
            layers: self
                .layers
                .iter()
                .map(|layer| KvLayer {
                    planes: layer.planes.clone(),
                    staged: layer.staged.clone(),
                })
                .collect(),
            staged_lengths: self.staged_lengths.clone(),
            staging_active: false,
            committed_time_slots: self.committed_time_slots,
            window: self.window,
            staging_baseline: None,
            identity: IdentityToken::new(),
            staging_epoch: 0,
            focus: self.focus,
        }
    }

    /// Lets reads and writes address only the focused rows from now on.
    ///
    /// The group takes a new identity, because an outstanding read plan
    /// describes the previously focused rows.
    pub(crate) fn set_focus(&mut self, focus: RowFocus) {
        debug_assert_eq!(focus.total(), self.config.sequence_count());
        debug_assert!(!self.staging_active);
        self.focus = focus;
        self.identity = IdentityToken::new();
    }

    /// Returns the ring width of this group, or `None` for full storage.
    pub(crate) fn ring_width(&self) -> Option<usize> {
        self.window.map(NonZeroUsize::get)
    }

    /// Describes where this group keeps a row's positions.
    pub(crate) fn row_storage(&self) -> RowStorage {
        RowStorage {
            storage: self.spec.storage(),
            window: self.ring_width(),
        }
    }

    /// Checks that rows of `source` have the shape and type of this group's rows.
    ///
    /// Storage mode, width, capacity, batch size, and staging may differ: they
    /// decide where a token is stored, not what is stored for it.
    pub(crate) fn check_row_source(&self, source: &Self) -> Result<(), &'static str> {
        let (own, other) = (self.spec, source.spec);
        if own.is_latent() != other.is_latent() {
            Err("one state stores latents and the other keys and values")
        } else if own.key_value_heads() != other.key_value_heads() {
            Err("the numbers of key/value heads differ")
        } else if own.head_dimension() != other.head_dimension() {
            Err("the head widths differ")
        } else if own.dtype() != other.dtype() {
            Err("the dtypes differ")
        } else if self.device != source.device {
            Err("the devices differ")
        } else {
            Ok(())
        }
    }

    /// Plans the slots of every row copy from `source` into this group.
    ///
    /// # Errors
    ///
    /// Returns an error when a source ring has evicted a position that this
    /// group has to store.
    pub(crate) fn plan_row_copies(
        &self,
        source: &Self,
        copies: &[ResolvedCopy],
    ) -> TensorCacheResult<Vec<KvRowPlan>> {
        copies
            .iter()
            .map(|copy| {
                let slots = plan_slot_copies(
                    source.row_storage(),
                    copy.source_length,
                    self.row_storage(),
                    copy.tokens,
                )
                .map_err(|violation| match violation {
                    SlotCopyViolation::Evicted { needed, stored } => {
                        TensorCacheError::RowPrefixEvicted {
                            row: copy.source,
                            requested: copy.tokens,
                            length: copy.source_length,
                            needed,
                            stored,
                        }
                    }
                    SlotCopyViolation::Segment(violation) => segment_error(
                        self.spec.storage(),
                        0,
                        copy.tokens,
                        self.config.capacity(),
                        violation,
                    ),
                })?;
                Ok(KvRowPlan {
                    source: copy.source,
                    destination: copy.destination,
                    slots,
                    stale: self.stale_ranges(copy.replaced_length, copy.tokens),
                })
            })
            .collect()
    }

    /// Applies planned copies from one layer of another group to one layer of this group.
    pub(crate) fn copy_layer_rows(
        &mut self,
        layer: usize,
        source: &Self,
        source_layer: usize,
        plans: &[KvRowPlan],
    ) {
        let values = read_slots(&source.layers[source_layer], plans, source.spec);
        self.write_slots(layer, values, plans);
    }

    /// Applies planned copies between rows of this group, layer by layer.
    ///
    /// Every row is read before any is written, so the copies act at once: a
    /// chain `a -> b, b -> c` moves the old `b` to `c`. A row copied onto
    /// itself keeps its slots where they are and only loses the stale ones.
    pub(crate) fn copy_rows_within(&mut self, plans: &[KvRowPlan]) {
        let moved: Vec<KvRowPlan> = plans
            .iter()
            .filter(|plan| plan.source != plan.destination)
            .cloned()
            .collect();
        for layer in 0..self.layers.len() {
            let mut values = read_slots(&self.layers[layer], &moved, self.spec);
            for value in &mut values {
                for plane in &mut value.planes {
                    plane.inplace(detached);
                }
            }
            self.write_slots(layer, values, plans);
        }
    }

    /// Zeroes the slots that a row of `length` tokens uses, in every layer.
    pub(crate) fn clear_row(&mut self, row: usize, length: usize) {
        let used = self.stale_ranges(length, 0);
        for layer in &mut self.layers {
            zero_slots(layer, row, &used, self.spec);
        }
    }

    /// Writes slot values into one layer and zeroes the plans' stale slots.
    fn write_slots(&mut self, layer: usize, values: Vec<SlotValues<B>>, plans: &[KvRowPlan]) {
        let spec = self.spec;
        let layer = &mut self.layers[layer];
        for value in values {
            for destination in core::iter::once(value.destination).chain(value.mirror) {
                for (plane, slots) in layer.planes.iter_mut().zip(&value.planes) {
                    operations::assign_region(
                        plane,
                        slot_region(value.row, destination.clone(), spec),
                        slots.clone(),
                    );
                }
            }
        }
        for plan in plans {
            zero_slots(layer, plan.destination, &plan.stale, spec);
        }
    }

    /// Lists the slot ranges that `replaced` tokens used and `tokens` tokens do not.
    fn stale_ranges(&self, replaced: usize, tokens: usize) -> Vec<Range<usize>> {
        let window = self.ring_width();
        let stale = stale_slots(replaced, tokens, window);
        if stale.is_empty() {
            return Vec::new();
        }
        match (self.spec.storage(), window) {
            // The second half of a mirrored ring repeats the first `W` slots later.
            (KvCacheStorage::MirroredSlidingRing, Some(width)) => {
                let mirror = stale.start + width..stale.end + width;
                vec![stale, mirror]
            }
            _ => vec![stale],
        }
    }
}

/// Copies a view into a tensor of its own, so the viewed allocation is no longer shared.
///
/// The result has the view's shape, dtype, and values. See the module
/// documentation for why copies inside one state need it.
pub(crate) fn detached<B: Backend, const D: usize>(view: Tensor<B, D>) -> Tensor<B, D> {
    let shape = view.dims();
    let mut copy = Tensor::zeros(shape, (&view.device(), view.dtype()));
    operations::assign_region(&mut copy, shape.map(|extent| 0..extent), view);
    copy
}

/// Returns the region of one row's time slots in a `[batch, heads, time, dim]` plane.
fn slot_region(row: usize, slots: Range<usize>, spec: NativeKvCacheSpec) -> [Range<usize>; 4] {
    [
        row..row + 1,
        0..spec.key_value_heads(),
        slots,
        0..spec.head_dimension(),
    ]
}

/// Slices every planned source slot run out of one layer.
fn read_slots<B: Backend>(
    layer: &KvLayer<B>,
    plans: &[KvRowPlan],
    spec: NativeKvCacheSpec,
) -> Vec<SlotValues<B>> {
    plans
        .iter()
        .flat_map(|plan| {
            plan.slots.iter().map(|slots| SlotValues {
                row: plan.destination,
                destination: slots.destination.clone(),
                mirror: slots.mirror.clone(),
                planes: layer
                    .planes
                    .iter()
                    .map(|plane| {
                        plane
                            .clone()
                            .slice(slot_region(plan.source, slots.source.clone(), spec))
                    })
                    .collect(),
            })
        })
        .collect()
}

/// Zeroes slot ranges of one row in every plane of a layer.
fn zero_slots<B: Backend>(
    layer: &mut KvLayer<B>,
    row: usize,
    slots: &[Range<usize>],
    spec: NativeKvCacheSpec,
) {
    for slots in slots {
        for plane in &mut layer.planes {
            operations::zero_region(plane, slot_region(row, slots.clone(), spec));
        }
    }
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
