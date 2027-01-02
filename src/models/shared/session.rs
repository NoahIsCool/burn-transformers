//! Session operations that every family's decode state forwards unchanged.
//!
//! A family wrapper adds its own bookkeeping to the shared
//! [`TensorDecodeState`](crate::cache::TensorDecodeState): a clean-tail flag,
//! a layer layout, an encoder binding. Operations that build a wrapper or can
//! touch that bookkeeping (`fork`, `copy_rows`, `load`) are written in each
//! family. The ones here concern only the shared tensors, so one macro
//! forwards them for every family.

/// Implements the [`DecodeState`](crate::DecodeState) session methods whose whole effect is that
/// of the wrapper's `TensorDecodeState` field.
///
/// The argument names the field. Expand it inside the family's
/// `impl DecodeState` block.
macro_rules! forward_session_operations {
    ($tensors:ident) => {
        $crate::models::shared::session::forward_session_queries!($tensors);

        /// Copies rows or prefixes of rows within the shared tensor state.
        fn copy_rows_within(&mut self, copies: &[$crate::cache::RowCopy]) -> $crate::Result<()> {
            self.$tensors.copy_rows_within(copies).map_err(Into::into)
        }

        /// Empties rows of the shared tensor state.
        fn clear_rows(&mut self, rows: &[usize]) -> $crate::Result<()> {
            self.$tensors.clear_rows(rows).map_err(Into::into)
        }

        /// Narrows or widens the rows that model calls see.
        fn focus_rows(&mut self, rows: ::core::ops::Range<usize>) -> $crate::Result<()> {
            self.$tensors.focus_rows(rows).map_err(Into::into)
        }

        /// Saves the shared tensor state, which holds everything a session needs.
        fn save(&self, path: &::std::path::Path, identity: &str) -> $crate::Result<()> {
            self.$tensors.save(path, identity).map_err(Into::into)
        }
    };
}

/// Implements those of the methods that change nothing.
///
/// [`forward_session_operations`] includes them. A family that keeps more than its shared
/// tensors for a row expands only these and writes the others itself.
macro_rules! forward_session_queries {
    ($tensors:ident) => {
        /// Asks every cache group how much of a row's prefix it still holds.
        fn reusable_prefix(&self, row: usize, limit: usize) -> $crate::Result<usize> {
            self.$tensors
                .reusable_prefix(row, limit)
                .map_err(Into::into)
        }

        /// Returns whether every cache group keeps all that a row was given.
        fn keeps_every_prefix(&self) -> bool {
            self.$tensors.keeps_every_prefix()
        }

        /// Returns the number of allocated rows.
        fn allocated_rows(&self) -> usize {
            self.$tensors.allocated_rows()
        }

        /// Returns the rows that model calls see.
        fn focused_rows(&self) -> ::core::ops::Range<usize> {
            self.$tensors.focused_rows()
        }
    };
}

pub(crate) use {forward_session_operations, forward_session_queries};
