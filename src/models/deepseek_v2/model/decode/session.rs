//! Rows of a DeepSeek decode state as sessions, with the keys and values that actions edited.
//!
//! The latents move as in every family. The layers that hold their keys and values beside
//! them ([`super::super::expanded`]) move those of the same rows.

use core::ops::Range;
use std::path::Path;

use burn::tensor::backend::Backend;

use super::DeepseekV2DecodeState;
use crate::{
    Error, Result,
    cache::{RowCopy, RowFocus, resolve_copies},
};

impl<B: Backend> DeepseekV2DecodeState<B> {
    /// Copies rows of `source`, or of this state without one, together with their edits.
    ///
    /// # Errors
    ///
    /// Returns the errors of the shared tensor state and of planning the copies of expanded
    /// layers; nothing changes then.
    pub(super) fn copy_edited_rows(
        &mut self,
        source: Option<&Self>,
        copies: &[RowCopy],
    ) -> Result<()> {
        let from = source.unwrap_or(self);
        let is_expanded = |state: &Self| state.expanded.held().next().is_some();
        // The shared state below reports a narrowed focus.
        let is_whole = |state: &Self| state.tensors.batch_size() == state.tensors.allocated_rows();
        let edits = source.map(|source| &source.expanded);
        let mut planned = Vec::new();
        if (is_expanded(self) || is_expanded(from)) && is_whole(self) && is_whole(from) {
            let (own, other) = (self.tensors.lengths(), from.tensors.lengths());
            let resolved = resolve_copies(copies, other, own, self.tensors.capacity())?;
            let device = self.tensors.device();
            planned = self.expanded.plan_copies(edits, &resolved, device)?;
        }
        match source {
            Some(source) => self.tensors.copy_rows(&source.tensors, copies)?,
            None => self.tensors.copy_rows_within(copies)?,
        }
        self.expanded.apply_copies(edits, planned);
        Ok(())
    }

    /// Lets later model calls see only `rows`, in the latents and in the expanded layers.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`focus_rows`](crate::cache::TensorDecodeState::focus_rows).
    pub(super) fn focus_edited_rows(&mut self, rows: Range<usize>) -> Result<()> {
        let focus = RowFocus::narrow(self.tensors.allocated_rows(), &rows);
        self.tensors.focus_rows(rows)?;
        if let Some(focus) = focus {
            self.expanded.set_focus(focus);
        }
        Ok(())
    }

    /// Saves the latents to `path`, unless they do not describe every token.
    ///
    /// # Errors
    ///
    /// Returns a cache error when a layer holds edited keys or values, which a state file
    /// has no place for, and the errors of [`save`](crate::cache::TensorDecodeState::save).
    pub(super) fn save_latents(&self, path: &Path, identity: &str) -> Result<()> {
        if let Some(layer) = self.expanded.held().next() {
            return Err(Error::Cache(format!(
                "layer {layer} of the DeepSeek decode state holds keys or values that an action \
                 edited, and a state file stores only latents"
            )));
        }
        self.tensors.save(path, identity).map_err(Into::into)
    }
}
