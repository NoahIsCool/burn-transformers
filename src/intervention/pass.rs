//! Cached passes: one address for tokens and keys, however execution stores them.
//!
//! In a stateless pass every activation has the layout of the input: token `i` of
//! row `b` is column `i`. A cached pass stores less and stores it differently:
//!
//! - **Tokens.** Padding never enters the cache, so a model may compact the `S`
//!   input columns of a ragged batch into fewer *slots* before running its blocks.
//! - **Keys.** Attention reads cached keys in storage order. A sliding-window
//!   layer keeps only its window, in a ring whose slots are reused.
//!
//! Hooks must not depend on either. They always address
//!
//! ```text
//! token, query   the input column of the pass (one pass), or of the whole
//!                sequence (a generation, see below)
//! key            the cache position, oldest first (one pass), or the column that
//!                holds the token (a generation)
//! ```
//!
//! A model declares its layout once per pass with [`PassLayout`] and once per
//! attention call with [`KeyAxis`]; the hook engine then converts only the
//! activations that an action requests:
//!
//! ```text
//! expose   v[b, c, …] = Σ_s [valid(b, s) ∧ column(b, s) = c] · x[b, s, …]
//! restore  x'[b, s, …] = v'[b, column(b, s), …]   if valid(b, s),  else x[b, s, …]
//! ```
//!
//! Every column holds at most one slot, so `expose` copies values and never adds
//! two of them; columns without a slot (padding, evicted keys) read zero, and an
//! edit there has nowhere to go: `restore` cannot revive padding. When slots and
//! columns coincide no conversion happens at all.
//!
//! # Several passes over one sequence
//!
//! [`SequencePlan`] describes a generation: a prompt, processed in one or more
//! passes, and then one pass per generated token. Its columns are the prompt's
//! columns followed by the generated tokens, the same for every row. Within
//! [`Hooks::run_passes`](super::Hooks::run_passes) each pass applies the part of
//! every selection it holds, and a capture finally holds what one stateless pass
//! over the whole text would have captured.

use core::ops::Range;

use burn::tensor::{Bool, IndexingUpdateOp, Int, Tensor, TensorData, backend::Backend};

use super::window::key_column_table;
use crate::{Error, Result};

/// Where a callback's activation lies in the sequence it belongs to.
///
/// Callbacks registered with [`Hooks::edit_at`](super::Hooks::edit_at) and its
/// relatives receive it, so an experiment can treat tokens of a generation
/// differently although each callback sees one pass at a time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site {
    /// Zero-based number of the model pass within the scope; a stateless pass is number zero.
    pub pass: usize,
    /// Columns covered by the callback's tensor along its token (or query) axis.
    ///
    /// Relative to the sequence in [`Hooks::run_passes`](super::Hooks::run_passes)
    /// and to the pass's own input otherwise. A point without such an axis
    /// reports the columns of a cached pass, and an empty range in a stateless one.
    pub columns: Range<usize>,
}

/// How execution stores the token axis of one cached pass.
///
/// Models build one per pass and hand it to
/// [`Hooks::run_pass`](super::Hooks::run_pass). `columns` is the pass's input
/// width `S`; `context` is the largest number of cache positions any row has
/// after the pass, the extent of the addressed key axis.
#[derive(Clone, Debug)]
pub struct PassLayout<B: Backend> {
    /// Input columns `S` of the pass.
    pub(super) columns: usize,
    /// Cache positions `max_b (L_b + n_b)` after the pass.
    pub(super) context: usize,
    /// Column of every execution slot, or `None` when slot `i` is column `i`.
    pub(super) tokens: Option<AxisView<B>>,
    /// Whether the pass reads a fixed source instead of the sequence.
    source: bool,
}

impl<B: Backend> PassLayout<B> {
    /// Describes a pass whose slot `i` is input column `i` in every row.
    #[must_use]
    pub const fn dense(columns: usize, context: usize) -> Self {
        Self {
            columns,
            context,
            tokens: None,
            source: false,
        }
    }

    /// Describes a pass that keeps every input column but skips some of its tokens.
    ///
    /// `valid` is `[batch, columns]` with `true` for a token. Skipped tokens
    /// read zero and ignore edits.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] when `valid` does not have `columns` columns.
    pub fn masked(columns: usize, context: usize, valid: Tensor<B, 2, Bool>) -> Result<Self> {
        Ok(Self {
            columns,
            context,
            tokens: Some(AxisView::masked(valid, columns)?),
            source: false,
        })
    }

    /// Describes a pass that compacted its input columns into fewer slots.
    ///
    /// `slot_columns` is `[batch, slots]` and names each slot's input column;
    /// `slot_valid` marks the slots that hold a token (`true`), with `None` for
    /// all of them. Every valid slot of a row must name another column below
    /// `columns`; entries of invalid slots are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] when the two tensors differ in shape or are empty.
    pub fn compacted(
        columns: usize,
        context: usize,
        slot_columns: Tensor<B, 2, Int>,
        slot_valid: Option<Tensor<B, 2, Bool>>,
    ) -> Result<Self> {
        Ok(Self {
            columns,
            context,
            tokens: Some(AxisView::new(slot_columns, slot_valid, columns)?),
            source: false,
        })
    }

    /// Describes a pass over a fixed source, such as an encoder's input.
    ///
    /// Its tokens are source columns in every scope: they do not count as
    /// columns of a generated sequence, and every action sees all of them.
    #[must_use]
    pub const fn source() -> Self {
        Self {
            columns: 0,
            context: 0,
            tokens: None,
            source: true,
        }
    }

    /// Returns the number of sequence columns the pass processes.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Whether the pass reads a fixed source instead of the sequence.
    pub(super) const fn is_source(&self) -> bool {
        self.source
    }
}

/// Which keys one attention call reads, in storage order.
///
/// Models declare it around every attention of a cached pass with
/// [`Hooks::with_keys`](super::Hooks::with_keys), so that hooks can address the
/// key axis of scores and patterns by position instead of by cache slot.
#[derive(Clone, Debug)]
pub struct KeyAxis<B: Backend>(Keys<B>);

/// Storage of the keys behind a [`KeyAxis`].
#[derive(Clone, Debug)]
enum Keys<B: Backend> {
    /// Slot `k` holds cache position `k` in every row, for every position.
    Dense,
    /// The keys belong to a fixed source, as in cross attention.
    Source,
    /// Every slot names its cache position.
    Stored {
        /// `[batch, keys]` cache position of every key slot; arbitrary where invalid.
        positions: Tensor<B, 2, Int>,
        /// `[batch, keys]` slots that hold a key, or `None` when all do.
        valid: Option<Tensor<B, 2, Bool>>,
        /// Whether slot `k` holds cache position `k` in every row where it is valid.
        chronological: bool,
    },
}

impl<B: Backend> KeyAxis<B> {
    /// Slot `k` holds cache position `k` of every row and no slot is empty.
    #[must_use]
    pub const fn dense() -> Self {
        Self(Keys::Dense)
    }

    /// The keys belong to a fixed source instead of the processed sequence, as in cross attention.
    #[must_use]
    pub const fn source() -> Self {
        Self(Keys::Source)
    }

    /// Keys in arbitrary storage order, such as a sliding ring.
    ///
    /// `positions` and `valid` are `[batch, keys]`; positions of invalid slots
    /// are ignored.
    #[must_use]
    pub const fn stored(positions: Tensor<B, 2, Int>, valid: Option<Tensor<B, 2, Bool>>) -> Self {
        Self(Keys::Stored {
            positions,
            valid,
            chronological: false,
        })
    }

    /// Keys whose slot `k` holds cache position `k` wherever it is valid.
    #[must_use]
    pub const fn chronological(
        positions: Tensor<B, 2, Int>,
        valid: Option<Tensor<B, 2, Bool>>,
    ) -> Self {
        Self(Keys::Stored {
            positions,
            valid,
            chronological: true,
        })
    }

    /// Whether the keys belong to a fixed source.
    pub(super) const fn is_source(&self) -> bool {
        matches!(self.0, Keys::Source)
    }

    /// Returns the conversion of `slots` key slots to addressed keys, or `None` when they agree.
    ///
    /// `extent` is the addressed key axis. `columns` maps cache positions to
    /// sequence columns (`[batch, positions]`) for a padded prompt; without it a
    /// key's address is its cache position.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] when dense keys do not fill the addressed axis,
    /// or when positions and validity disagree in shape.
    pub(super) fn view(
        &self,
        slots: usize,
        extent: usize,
        columns: Option<&Tensor<B, 2, Int>>,
    ) -> Result<Option<AxisView<B>>> {
        let (positions, valid, chronological) = match &self.0 {
            Keys::Source => return Ok(None),
            Keys::Dense if slots == extent && columns.is_none() => return Ok(None),
            Keys::Dense => {
                return Err(Error::shape(
                    "hooks.pass.keys",
                    format!("{extent} dense keys of an unpadded sequence"),
                    format!("{slots} keys"),
                ));
            }
            Keys::Stored {
                positions,
                valid,
                chronological,
            } => (positions, valid, *chronological),
        };
        if chronological && slots == extent && columns.is_none() {
            return valid
                .clone()
                .map(|valid| AxisView::masked(valid, extent))
                .transpose();
        }
        // Positions of invalid slots are arbitrary; give them an address in range.
        let positions = match valid {
            Some(valid) => positions.clone().mask_fill(valid.clone().bool_not(), 0),
            None => positions.clone(),
        };
        let coordinates = match columns {
            Some(columns) => columns.clone().gather(1, positions),
            None => positions,
        };
        AxisView::new(coordinates, valid.clone(), extent).map(Some)
    }
}

/// One sequence that several passes process from left to right.
///
/// The first pass starts at column zero with an empty cache, and every pass
/// continues where the previous one ended.
#[derive(Clone, Debug)]
pub struct SequencePlan<B: Backend> {
    /// Largest number of columns the passes may process together.
    pub(super) columns: usize,
    /// `[batch, columns]` column of every cache position, or `None` when they coincide.
    pub(super) key_columns: Option<Tensor<B, 2, Int>>,
}

impl<B: Backend> SequencePlan<B> {
    /// Plans at most `columns` columns whose rows contain no padding.
    #[must_use]
    pub const fn new(columns: usize) -> Self {
        Self {
            columns,
            key_columns: None,
        }
    }

    /// Plans at most `columns` columns that start with a padded prompt.
    ///
    /// `valid` is the prompt's row-major `[batch, prompt]` mask (`true` is a
    /// token). Attention points then address the keys by column although the
    /// cache omits the padding. Every later column holds one token of each row
    /// that is still active.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] when the mask does not have `batch * prompt`
    /// entries or the plan is shorter than the prompt, and
    /// [`Error::Configuration`] for columns beyond Burn's signed index range.
    pub fn with_prompt(
        columns: usize,
        valid: &[bool],
        batch: usize,
        prompt: usize,
        device: &B::Device,
    ) -> Result<Self> {
        if batch.checked_mul(prompt) != Some(valid.len()) || columns < prompt || prompt == 0 {
            return Err(Error::shape(
                "hooks.sequence.prompt",
                format!("a [{batch}, {prompt}] mask and at least {prompt} columns"),
                format!("{} mask entries and {columns} columns", valid.len()),
            ));
        }
        let key_columns = key_column_table(valid, batch, prompt, columns)
            .map(|table| {
                let table = table
                    .into_iter()
                    .map(i64::try_from)
                    .collect::<core::result::Result<Vec<_>, _>>()
                    .map_err(|_| {
                        Error::configuration("hooks.sequence.columns", "a column exceeds i64")
                    })?;
                Ok::<_, Error>(Tensor::from_data(
                    TensorData::new(table, [batch, columns]),
                    device,
                ))
            })
            .transpose()?;
        Ok(Self {
            columns,
            key_columns,
        })
    }
}

/// Where the slots of one execution axis lie on the axis that hooks address.
#[derive(Clone, Debug)]
pub(super) struct AxisView<B: Backend> {
    /// `[batch, slots]` address of every slot, ignored where invalid; `None` when slot `i` is address `i`.
    coordinates: Option<Tensor<B, 2, Int>>,
    /// `[batch, slots]` slots that hold an entry, or `None` when all do.
    valid: Option<Tensor<B, 2, Bool>>,
    /// Extent of the addressed axis.
    extent: usize,
}

impl<B: Backend> AxisView<B> {
    /// Checks that addresses and validity describe the same `[batch, slots]` grid.
    fn new(
        coordinates: Tensor<B, 2, Int>,
        valid: Option<Tensor<B, 2, Bool>>,
        extent: usize,
    ) -> Result<Self> {
        let grid = coordinates.dims();
        if grid.contains(&0) || extent == 0 {
            return Err(Error::shape(
                "hooks.pass.layout",
                "a non-empty [batch, slots] grid and extent",
                format!("{grid:?} over {extent}"),
            ));
        }
        if let Some(valid) = &valid
            && valid.dims() != grid
        {
            return Err(Error::shape(
                "hooks.pass.layout",
                format!("validity shaped {grid:?}"),
                format!("{:?}", valid.dims()),
            ));
        }
        Ok(Self {
            coordinates: Some(coordinates),
            valid,
            extent,
        })
    }

    /// Describes slots that already lie at their address, of which some hold nothing.
    fn masked(valid: Tensor<B, 2, Bool>, extent: usize) -> Result<Self> {
        let grid = valid.dims();
        if grid.contains(&0) || grid[1] != extent {
            return Err(Error::shape(
                "hooks.pass.layout",
                format!("a non-empty [batch, {extent}] validity mask"),
                format!("{grid:?}"),
            ));
        }
        Ok(Self {
            coordinates: None,
            valid: Some(valid),
            extent,
        })
    }

    /// Returns the extent of the addressed axis.
    pub(super) const fn extent(&self) -> usize {
        self.extent
    }

    /// Reads `tensor` by address along `dim`; addresses without a slot read zero.
    ///
    /// `batch` is the dimension that indexes rows. The result keeps the dtype
    /// and device, and gradients flow back to the valid slots.
    pub(super) fn expose<const D: usize>(
        &self,
        tensor: Tensor<B, D>,
        batch: usize,
        dim: usize,
    ) -> Result<Tensor<B, D>> {
        let shape = tensor.dims();
        let invalid = self.invalid(shape, batch, dim)?;
        // An invalid slot must contribute zero, not the stale value it holds.
        let tensor = match &invalid {
            Some(invalid) => tensor.mask_fill(invalid.clone(), 0.0),
            None => tensor,
        };
        let Some(coordinates) = &self.coordinates else {
            return Ok(tensor);
        };
        let index = spread(coordinates.clone(), shape, batch, dim)?;
        let index = match invalid {
            Some(invalid) => index.mask_fill(invalid, 0),
            None => index,
        };
        let mut addressed = shape;
        addressed[dim] = self.extent;
        let empty = Tensor::zeros(addressed, (&tensor.device(), tensor.dtype()));
        Ok(empty.scatter(dim, index, tensor, IndexingUpdateOp::Add))
    }

    /// Writes addressed values back to their slots along `dim`.
    ///
    /// Invalid slots keep the value they have in `original`.
    pub(super) fn restore<const D: usize>(
        &self,
        addressed: Tensor<B, D>,
        original: Tensor<B, D>,
        batch: usize,
        dim: usize,
    ) -> Result<Tensor<B, D>> {
        let shape = original.dims();
        let invalid = self.invalid(shape, batch, dim)?;
        let slots = match &self.coordinates {
            Some(coordinates) => {
                let index = spread(coordinates.clone(), shape, batch, dim)?;
                let index = match &invalid {
                    Some(invalid) => index.mask_fill(invalid.clone(), 0),
                    None => index,
                };
                addressed.gather(dim, index)
            }
            None => addressed,
        };
        Ok(match invalid {
            Some(invalid) => slots.mask_where(invalid, original),
            None => slots,
        })
    }

    /// Broadcasts the slots that hold nothing over an activation of `shape`.
    fn invalid<const D: usize>(
        &self,
        shape: [usize; D],
        batch: usize,
        dim: usize,
    ) -> Result<Option<Tensor<B, D, Bool>>> {
        self.valid
            .clone()
            .map(|valid| Ok(spread(valid.int(), shape, batch, dim)?.equal_elem(0)))
            .transpose()
    }
}

/// Broadcasts a `[batch, slots]` grid over `shape`, whose axes `batch` and `dim` it indexes.
fn spread<B: Backend, const D: usize>(
    grid: Tensor<B, 2, Int>,
    shape: [usize; D],
    batch: usize,
    dim: usize,
) -> Result<Tensor<B, D, Int>> {
    let [rows, slots] = grid.dims();
    if batch >= D || dim >= D || batch == dim || shape[batch] != rows || shape[dim] != slots {
        return Err(Error::shape(
            "hooks.pass.layout",
            format!("{rows} rows and {slots} slots"),
            format!("activation {shape:?} with rows on axis {batch} and slots on axis {dim}"),
        ));
    }
    let mut broadcast = [1; D];
    broadcast[batch] = rows;
    broadcast[dim] = slots;
    let grid = if batch < dim {
        grid.reshape(broadcast)
    } else {
        grid.transpose().reshape(broadcast)
    };
    Ok(grid.expand(shape))
}

#[cfg(test)]
#[path = "pass_tests.rs"]
mod tests;
