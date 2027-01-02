//! Rows of expanded layers as sessions: fork, copy, and focus.
//!
//! A row that moves takes the edited keys and values among its tokens along. Rows without
//! one need no copy of theirs, because their latents describe every token, but a row that
//! holds them keeps them: copying slots is cheaper than expanding latents again.
//!
//! A copy can therefore change which layers are expanded. It expands a layer of the
//! receiving state when an edited key arrives there, and releases one when the last edited
//! key of the layer was replaced. A row that arrives without keys and values in an expanded
//! layer is expanded by the next pass that appends to it.
//!
//! Copies are planned before the shared latent cache changes, so an error leaves the
//! decode state as it was.

use burn::tensor::backend::Backend;

use super::{ExpandedKeyStore, ExpandedLayer, RowKeys};
use crate::{
    Error, Result,
    cache::{KvRowPlan, ResolvedCopy, RowFocus},
};

/// What a copy of rows changes in one layer.
#[derive(Debug)]
pub(in super::super) struct ExpandedCopy<B: Backend> {
    /// Index of the decoder layer.
    layer: usize,
    /// The plane of a layer that had none.
    opened: Option<ExpandedLayer<B>>,
    /// Slots of the copied rows that hold their keys and values.
    slots: Vec<KvRowPlan>,
    /// What the plane holds of every row afterwards.
    rows: Vec<RowKeys>,
}

impl<B: Backend> ExpandedLayer<B> {
    /// Returns an independent layer that shares the plane until either side writes.
    fn fork(&self) -> Self {
        Self {
            shape: self.shape,
            cache: self.cache.fork(),
            bytes: self.bytes,
            rows: self.rows.clone(),
        }
    }
}

impl<B: Backend> ExpandedKeyStore<B> {
    /// Returns independent expansions that share their planes until either side writes.
    pub(in super::super) fn fork(&self) -> Self {
        let layers = self.layers.iter();
        Self {
            layers: layers
                .map(|layer| layer.as_ref().map(ExpandedLayer::fork))
                .collect(),
            shape: self.shape,
            config: self.config,
            focus: self.focus,
            dtype: self.dtype,
            family: self.family,
        }
    }

    /// Makes later passes see only the rows of `focus`, as the latent cache does.
    pub(in super::super) fn set_focus(&mut self, focus: RowFocus) {
        self.focus = focus;
        for layer in self.layers.iter_mut().flatten() {
            layer.cache.set_focus(focus);
        }
    }

    /// Drops every expansion.
    pub(in super::super) fn clear(&mut self) {
        self.layers.iter_mut().for_each(|layer| *layer = None);
    }

    /// Plans what `copies` change, whose rows come from `source`, or from here without one.
    ///
    /// # Errors
    ///
    /// Returns a cache error for a source with other heads, and the errors of allocating the
    /// plane of a layer that receives its first edited key.
    pub(in super::super) fn plan_copies(
        &self,
        source: Option<&Self>,
        copies: &[ResolvedCopy],
        device: &B::Device,
    ) -> Result<Vec<ExpandedCopy<B>>> {
        let source = source.unwrap_or(self);
        if self.shape != source.shape || self.layers.len() != source.layers.len() {
            return Err(Error::Cache(
                "DeepSeek rows can only be copied between states of models with the same heads"
                    .into(),
            ));
        }
        let mut planned = Vec::new();
        for (layer, (own, from)) in self.layers.iter().zip(&source.layers).enumerate() {
            let arriving = |copy: &ResolvedCopy| match from {
                Some(from) => from.rows[copy.source].within(copy.tokens),
                None => RowKeys::Latents,
            };
            let is_edited = |copy| arriving(copy).first_edited().is_some();
            let opened = match own {
                None if !copies.iter().any(is_edited) => continue,
                None => Some(self.open(device)?),
                Some(_) => None,
            };
            let Some(target) = own.as_ref().or(opened.as_ref()) else {
                continue;
            };
            let held = copies
                .iter()
                .filter(|&copy| arriving(copy) != RowKeys::Latents);
            let held = held.copied().collect::<Vec<_>>();
            let slots = match from {
                Some(from) => target.cache.plan_row_copies(&from.cache, &held)?,
                None => Vec::new(),
            };
            let mut rows = target.rows.clone();
            for copy in copies {
                rows[copy.destination] = arriving(copy);
            }
            planned.push(ExpandedCopy {
                layer,
                opened,
                slots,
                rows,
            });
        }
        Ok(planned)
    }

    /// Copies what [`Self::plan_copies`] planned for the same `source`; nothing can fail.
    pub(in super::super) fn apply_copies(
        &mut self,
        source: Option<&Self>,
        planned: Vec<ExpandedCopy<B>>,
    ) {
        for copy in planned {
            let slot = &mut self.layers[copy.layer];
            if copy.opened.is_some() {
                *slot = copy.opened;
            }
            let Some(target) = slot else { continue };
            match source.map(|source| &source.layers[copy.layer]) {
                None => target.cache.copy_rows_within(&copy.slots),
                Some(Some(from)) => {
                    target.cache.copy_layer_rows(0, &from.cache, 0, &copy.slots);
                }
                Some(None) => {}
            }
            target.rows = copy.rows;
        }
        self.release();
    }
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
