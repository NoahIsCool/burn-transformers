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
//! The layout is host data. It also says how many tokens every row had in the
//! cache before the pass, which lets a [`SequencePlan`](super::SequencePlan)
//! check that its passes follow each other.

use core::{cell::OnceCell, ops::Range};

use burn::tensor::{Bool, IndexingUpdateOp, Int, Tensor, TensorData, backend::Backend};

use super::window::{misplaced_slot, occupied_slots};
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
/// [`Hooks::run_pass`](super::Hooks::run_pass). Every constructor takes
/// `lengths`, the number of tokens each row has in the cache *before* the pass.
///
/// ```
/// use burn::backend::Flex;
/// use transformers::intervention::PassLayout;
///
/// // Row 0 reads `[pad, a]` and row 1 reads `[b, c]` after four cached tokens each;
/// // the model compacted row 0's token into the first slot.
/// let slots = vec![Some(1), None, Some(0), Some(1)];
/// let layout = PassLayout::<Flex>::compacted(2, slots, &[4, 4], &Default::default())?;
/// assert_eq!(layout.columns(), 2);
/// # Ok::<(), transformers::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct PassLayout<B: Backend> {
    /// Input columns `S` of the pass.
    columns: usize,
    /// Tokens `L_b` that every row has in the cache before the pass.
    lengths: Vec<usize>,
    /// Execution slots, or `None` when slot `i` holds the token of column `i` in every row.
    slots: Option<Slots<B>>,
}

/// Execution slots of a pass that skips or moves input columns.
#[derive(Clone, Debug)]
struct Slots<B: Backend> {
    /// Row-major `[batch, per_row]` input column of every slot; `None` holds no token.
    columns: Vec<Option<usize>>,
    /// Slots of each row.
    per_row: usize,
    /// Whether every occupied slot `i` holds column `i`, so that nothing moves.
    in_place: bool,
    /// Device of the activations.
    device: B::Device,
    /// The same slots as tensors, uploaded when an action first needs them.
    view: OnceCell<AxisView<B>>,
}

impl<B: Backend> PassLayout<B> {
    /// Describes a pass whose slot `i` holds a token of input column `i` in every row.
    #[must_use]
    pub fn dense(columns: usize, lengths: &[usize]) -> Self {
        Self {
            columns,
            lengths: lengths.to_vec(),
            slots: None,
        }
    }

    /// Describes a pass that keeps every input column but skips some of its tokens.
    ///
    /// `valid` is the row-major `[batch, columns]` mask with `true` for a token.
    /// Skipped tokens read zero and ignore edits.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] when `valid` is empty or not rectangular.
    pub fn masked(valid: &[bool], lengths: &[usize], device: &B::Device) -> Result<Self> {
        let columns = valid.len() / lengths.len().max(1);
        let slots = valid
            .iter()
            .enumerate()
            .map(|(slot, &valid)| valid.then(|| slot % columns.max(1)))
            .collect();
        Self::compacted(columns, slots, lengths, device)
    }

    /// Describes a pass that compacted its input columns into fewer slots.
    ///
    /// `slots` is row-major `[batch, slots]` and names each slot's input column,
    /// or `None` for a slot without a token. The tokens of a row keep their
    /// order: they enter the cache in slot order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] when `slots` is empty or not rectangular, and
    /// [`Error::Configuration`] when a row's columns are not strictly
    /// increasing or reach beyond `columns`.
    pub fn compacted(
        columns: usize,
        slots: Vec<Option<usize>>,
        lengths: &[usize],
        device: &B::Device,
    ) -> Result<Self> {
        let batch = lengths.len();
        if batch == 0 || slots.is_empty() || !slots.len().is_multiple_of(batch) || columns == 0 {
            return Err(Error::shape(
                "hooks.pass.layout",
                format!("a non-empty [{batch}, slots] grid over at least one column"),
                format!("{} slots over {columns} columns", slots.len()),
            ));
        }
        let per_row = slots.len() / batch;
        for (row, slots) in slots.chunks(per_row).enumerate() {
            if let Some(slot) = misplaced_slot(slots, columns) {
                return Err(Error::configuration(
                    "hooks.pass.layout",
                    format!(
                        "slot {slot} of row {row} names column {:?}; the tokens of a row need strictly increasing columns below {columns}",
                        slots[slot]
                    ),
                ));
            }
        }
        let in_place = per_row == columns
            && slots
                .iter()
                .enumerate()
                .all(|(slot, column)| column.is_none_or(|column| column == slot % per_row));
        let dense = in_place && slots.iter().all(Option::is_some);
        Ok(Self {
            columns,
            lengths: lengths.to_vec(),
            slots: (!dense).then(|| Slots {
                columns: slots,
                per_row,
                in_place,
                device: device.clone(),
                view: OnceCell::new(),
            }),
        })
    }

    /// Returns the number of input columns the pass processes.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Returns the number of tokens every row has in the cache before the pass.
    pub(super) fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// Returns the slots of one row, or `None` when they are its columns.
    pub(super) fn row_slots(&self, row: usize) -> Option<&[Option<usize>]> {
        self.slots
            .as_ref()
            .map(|slots| &slots.columns[row * slots.per_row..(row + 1) * slots.per_row])
    }

    /// Returns the number of slots that every row has, with or without a token.
    pub(super) fn slots_per_row(&self) -> usize {
        self.slots
            .as_ref()
            .map_or(self.columns, |slots| slots.per_row)
    }

    /// Returns the number of rows.
    pub(super) fn rows(&self) -> usize {
        self.lengths.len()
    }

    /// Returns the number of tokens that the pass adds to every row.
    pub(super) fn new_tokens(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.rows()).map(|row| self.row_slots(row).map_or(self.columns, occupied_slots))
    }

    /// Returns the number of tokens every row has in the cache after the pass.
    fn lengths_after(&self) -> impl Iterator<Item = usize> + '_ {
        let after = self.lengths.iter().zip(self.new_tokens());
        after.map(|(cached, new)| cached + new)
    }

    /// Returns the largest number of tokens any row has in the cache after the pass.
    ///
    /// It is the extent of the key axis that actions address in a single pass.
    pub(super) fn context(&self) -> usize {
        self.lengths_after().max().unwrap_or(0)
    }

    /// Returns which `[batch, slot]` entries hold a token, or `None` when all do.
    pub(super) fn occupied(&self) -> Option<Tensor<B, 2, Bool>> {
        self.tokens()?.valid.clone()
    }

    /// Moves a value of every `[batch, column]` token to the slot that holds the token.
    ///
    /// The slots without a token get some value of their row.
    pub(super) fn to_slots(&self, columns: Tensor<B, 2, Int>) -> Tensor<B, 2, Int> {
        match self.tokens().and_then(|view| view.coordinates.clone()) {
            Some(coordinates) => columns.gather(1, coordinates),
            None => columns,
        }
    }

    /// Returns the conversion of slots to columns, or `None` when they agree.
    pub(super) fn tokens(&self) -> Option<&AxisView<B>> {
        self.slots.as_ref().map(|slots| {
            slots.view.get_or_init(|| {
                let grid = [self.lengths.len(), slots.per_row];
                let coordinates = (!slots.in_place).then(|| {
                    let columns = slots.columns.iter();
                    let columns = columns.map(|column| column.unwrap_or(0) as i64);
                    let columns = columns.collect::<Vec<_>>();
                    Tensor::from_data(TensorData::new(columns, grid), &slots.device)
                });
                let occupied = slots.columns.iter().map(Option::is_some);
                let occupied = occupied.collect::<Vec<_>>();
                let valid = occupied
                    .contains(&false)
                    .then(|| Tensor::from_data(TensorData::new(occupied, grid), &slots.device));
                AxisView {
                    coordinates,
                    valid,
                    extent: self.columns,
                }
            })
        })
    }
}

/// Which keys one attention call reads, in storage order.
///
/// Models declare it around every attention of a cached pass with
/// [`Hooks::with_keys`](super::Hooks::with_keys), so that hooks can address the
/// key axis of scores and patterns by position instead of by cache slot. The
/// *cache position* of a token is the number of tokens before it in its row,
/// without padding: what most models use as position IDs.
#[derive(Clone, Debug)]
pub struct KeyAxis<B: Backend>(
    /// How the keys are stored.
    Keys<B>,
);

/// Storage of the keys behind a [`KeyAxis`].
#[derive(Clone, Debug)]
enum Keys<B: Backend> {
    /// Slot `k` holds cache position `k` in every row, for every position.
    Dense,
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
    ///
    /// Every row must then have as many cached tokens as there are slots, which
    /// is checked. A cache that keeps the slots of padding is [`Self::stored`].
    #[must_use]
    pub const fn dense() -> Self {
        Self(Keys::Dense)
    }

    /// Keys in arbitrary storage order, such as a sliding ring.
    ///
    /// `positions` and `valid` are `[batch, keys]`; positions of invalid slots
    /// are ignored. A valid slot must name a position that its row has cached.
    /// The engine relies on it, because checking would read the device back.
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

    /// Checks dense keys against the tokens that every row has cached after the pass.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] when a row has more or fewer tokens than `slots`,
    /// so that some slot would be empty or hold another position.
    pub(super) fn check(&self, slots: usize, layout: &PassLayout<B>) -> Result<()> {
        if !matches!(self.0, Keys::Dense) {
            return Ok(());
        }
        let mut lengths = layout.lengths_after().enumerate();
        match lengths.find(|(_, length)| *length != slots) {
            Some((row, length)) => Err(Error::shape(
                "hooks.pass.keys",
                format!("{length} dense keys, one per cached token of row {row}"),
                format!("{slots} keys"),
            )),
            None => Ok(()),
        }
    }

    /// Returns the conversion of key slots to addressed keys, or `None` when they agree.
    ///
    /// `extent` is the addressed key axis. `columns` maps cache positions to
    /// sequence columns (`[batch, positions]`) where they differ; without it a
    /// key's address is its cache position.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] when positions and validity disagree in shape.
    pub(super) fn view(
        &self,
        [rows, slots]: [usize; 2],
        extent: usize,
        columns: Option<&Tensor<B, 2, Int>>,
        device: &B::Device,
    ) -> Result<Option<AxisView<B>>> {
        let (positions, valid, chronological) = match &self.0 {
            Keys::Dense => {
                // Slot `k` is position `k`, which `check` has confirmed for every row.
                let coordinates = match columns {
                    Some(columns) => columns.clone().slice([0..rows, 0..slots]),
                    None if slots == extent => return Ok(None),
                    None => Tensor::arange(0..slots as i64, device)
                        .unsqueeze::<2>()
                        .expand([rows, slots]),
                };
                return AxisView::new(coordinates, None, extent).map(Some);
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
