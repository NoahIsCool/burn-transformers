//! Rows as independent sessions: fork, copy, clear, reuse, and focus.
//!
//! A decode state is a table of sessions: row `b` holds one sequence, its
//! length `L_b`, and what every layer cached for it. The operations here move
//! whole sessions or prompt prefixes between rows without running the model:
//!
//! | operation | effect on the destination rows |
//! | --- | --- |
//! | [`fork`](TensorDecodeState::fork) | a second state with the same rows |
//! | [`copy_rows`](TensorDecodeState::copy_rows) | first `n` tokens of rows of another state |
//! | [`copy_rows_within`](TensorDecodeState::copy_rows_within) | the same, from rows of this state |
//! | [`clear_rows`](TensorDecodeState::clear_rows) | empty |
//! | [`focus_rows`](TensorDecodeState::focus_rows) | none; later steps see only these rows |
//!
//! # Contract
//!
//! *Exactness.* After a copy, reading a destination row gives bit for bit what
//! reading a fresh row would give after the same tokens: the retained slots
//! are copied, never recomputed. Slots that the row used before and no longer
//! needs are zeroed, so a full-storage row whose slots beyond its length were
//! zero keeps that property.
//!
//! *Atomicity.* Row indices, lengths, geometry, and retention are checked for
//! every group of both banks before the first tensor is written. On error
//! neither state changes.
//!
//! *What can be copied.* Full storage can give up any prefix of a row. A
//! sliding ring that has wrapped, and a recurrent terminal state, only
//! represent the whole row (see `row_copy.rs`);
//! [`reusable_prefix`](TensorDecodeState::reusable_prefix) answers in advance.
//!
//! None of these operations runs inside a speculative transaction, and all
//! but the focus itself need every row to be focused.

use core::ops::Range;

use burn::tensor::backend::Backend;

use crate::cache::SequenceLengths;
use crate::cache::tensor::focus::RowFocus;
use crate::cache::tensor::kv::KvRowPlan;
use crate::cache::tensor::plan::first_index_out_of_range;
use crate::cache::tensor::recurrent::RecurrentRowPlan;
use crate::cache::tensor::row_copy::{
    ResolvedCopy, RowCopy, RowCopyViolation, lengths_after_copies, resolve_row_copies,
    reusable_prefix_length,
};

use super::{
    NativeKvCache, RecurrentStateCache, StepVersions, TensorCacheBank, TensorCacheError,
    TensorCacheResult, TensorDecodeState,
};

/// One source layer feeding one destination layer of a row copy.
///
/// States of one model with equal capacity group their layers alike, and
/// layer `(group, layer)` feeds the layer of the same indices. A family whose
/// grouping depends on the capacity (a sliding layer whose window covers the
/// whole capacity is stored like a global one) pairs the storage of each
/// model layer explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvLayerPair {
    /// `(group, layer)` in the source bank.
    pub(crate) source: (usize, usize),
    /// `(group, layer)` in the destination bank.
    pub(crate) destination: (usize, usize),
}

impl<B: Backend> TensorDecodeState<B> {
    /// Returns an independent copy of this state.
    ///
    /// The copy shares the tensor buffers of this state, so it costs no
    /// tensor data until one side writes; that write first copies the tensor
    /// it touches, and is never visible in the other state. Steps and read
    /// plans of one state are rejected by the other.
    ///
    /// # Errors
    ///
    /// Returns an error while a transaction is active or only some rows are
    /// focused.
    pub fn fork(&self) -> TensorCacheResult<Self> {
        self.ensure_whole_state("fork the state")?;
        Ok(Self {
            metadata: copy_metadata(&self.metadata)?,
            main: self.main.fork(),
            mtp: self.mtp.as_ref().map(TensorCacheBank::fork),
            mtp_metadata: self.mtp_metadata.as_ref().map(copy_metadata).transpose()?,
            device: self.device.clone(),
            versions: StepVersions::new(),
            focus: self.focus,
        })
    }

    /// Replaces rows of this state by rows, or prefixes of rows, of `source`.
    ///
    /// Both states must belong to the same model on the same device; batch
    /// size, capacity, storage mode, and staging may differ. All copies act
    /// at once, and a destination row may be named only once. The MTP bank,
    /// when enabled, travels with whole rows.
    ///
    /// This is how a finished prompt joins a running batch and how a shared
    /// prompt prefix is reused.
    ///
    /// # Errors
    ///
    /// Returns an error, and changes nothing, for an invalid or repeated row,
    /// tokens that the source does not hold or this state cannot, a prefix
    /// that a wrapped ring, recurrent state, or MTP cache no longer
    /// represents, states of different models, an active transaction, or a
    /// narrowed focus in either state.
    pub fn copy_rows(&mut self, source: &Self, copies: &[RowCopy]) -> TensorCacheResult<()> {
        let layers = matching_layers("main", &self.main, &source.main)?;
        self.copy_rows_paired(source, &layers, copies)
    }

    /// Like [`copy_rows`](Self::copy_rows) with an explicit pairing of the main bank's KV layers.
    ///
    /// # Errors
    ///
    /// Additionally returns an error when a destination layer is paired more
    /// than once or not at all.
    pub(crate) fn copy_rows_paired(
        &mut self,
        source: &Self,
        layers: &[KvLayerPair],
        copies: &[RowCopy],
    ) -> TensorCacheResult<()> {
        self.ensure_whole_state("copy rows into the state")?;
        source.ensure_whole_state("copy rows out of the state")?;
        let main = resolve_copies(
            copies,
            source.metadata.lengths(),
            self.metadata.lengths(),
            self.capacity(),
        )?;
        let main_plan = BankCopy::plan("main", &self.main, &source.main, layers, &main)?;
        let main_next = self.metadata.plan_replace(
            &lengths_after_copies(self.metadata.lengths(), &main),
            "copy rows",
        )?;
        let mtp = match (
            (&self.mtp, &self.mtp_metadata),
            (&source.mtp, &source.mtp_metadata),
        ) {
            ((Some(own), Some(lengths)), (Some(other), Some(other_lengths))) => {
                let copies = resolve_mtp(
                    &main,
                    other_lengths.lengths(),
                    lengths.lengths(),
                    self.capacity(),
                )?;
                let layers = matching_layers("MTP", own, other)?;
                let plan = BankCopy::plan("MTP", own, other, &layers, &copies)?;
                let next = lengths.plan_replace(
                    &lengths_after_copies(lengths.lengths(), &copies),
                    "copy rows",
                )?;
                Some((plan, next, other))
            }
            ((None, None), (None, None)) => None,
            _ => {
                return Err(TensorCacheError::IncompatibleRowSource {
                    bank: "MTP",
                    kind: "cache",
                    group: 0,
                    reason: "only one of the states has an MTP bank",
                });
            }
        };

        // Every recoverable check has passed; publication is infallible.
        main_plan.apply(&mut self.main, &source.main);
        self.metadata.publish(main_next);
        if let (Some((plan, next, other)), Some(bank), Some(metadata)) =
            (mtp, &mut self.mtp, &mut self.mtp_metadata)
        {
            plan.apply(bank, other);
            metadata.publish(next);
        }
        self.versions.bump_all();
        self.sync_history_locks();
        Ok(())
    }

    /// Replaces rows by other rows, or prefixes of rows, of this same state.
    ///
    /// All copies act at once: every source row is read before any row is
    /// written, so `a -> b, b -> c` moves the old row `b` to `c`. Copying a
    /// prefix of a row onto itself shortens just that row. The cost is the
    /// copied slots; the unused capacity of the rows is not touched.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`copy_rows`](Self::copy_rows), and changes
    /// nothing on error.
    pub fn copy_rows_within(&mut self, copies: &[RowCopy]) -> TensorCacheResult<()> {
        self.ensure_whole_state("copy rows within the state")?;
        let lengths = self.metadata.lengths();
        let main = resolve_copies(copies, lengths, lengths, self.capacity())?;
        let main_plan = OwnCopy::plan(&self.main, &main)?;
        let main_next = self
            .metadata
            .plan_replace(&lengths_after_copies(lengths, &main), "copy rows")?;
        let mtp = match (&self.mtp, &self.mtp_metadata) {
            (Some(bank), Some(metadata)) => {
                let lengths = metadata.lengths();
                let copies = resolve_mtp(&main, lengths, lengths, self.capacity())?;
                let plan = OwnCopy::plan(bank, &copies)?;
                let next =
                    metadata.plan_replace(&lengths_after_copies(lengths, &copies), "copy rows")?;
                Some((plan, next))
            }
            _ => None,
        };

        // Every recoverable check has passed; publication is infallible.
        main_plan.apply(&mut self.main);
        self.metadata.publish(main_next);
        if let (Some((plan, next)), Some(bank), Some(metadata)) =
            (mtp, &mut self.mtp, &mut self.mtp_metadata)
        {
            plan.apply(bank);
            metadata.publish(next);
        }
        self.versions.bump_all();
        self.sync_history_locks();
        Ok(())
    }

    /// Empties the named rows without touching any other row.
    ///
    /// The rows' lengths become zero in both banks, the slots their tokens
    /// used are zeroed, and their recurrent states return to the initial
    /// state. Naming a row twice, or an empty row, is harmless.
    ///
    /// # Errors
    ///
    /// Returns an error, and changes nothing, for a row that does not exist,
    /// an active transaction, or a narrowed focus.
    pub fn clear_rows(&mut self, rows: &[usize]) -> TensorCacheResult<()> {
        self.ensure_whole_state("clear rows")?;
        let batch_size = self.main.batch_size();
        if let Some(position) = first_index_out_of_range(rows, batch_size) {
            return Err(TensorCacheError::SequenceOutOfBounds {
                sequence: rows[position],
                batch_size,
            });
        }
        let cleared = |metadata: &SequenceLengths| {
            let old = metadata.lengths().to_vec();
            let mut lengths = old.clone();
            for &row in rows {
                lengths[row] = 0;
            }
            Ok::<_, TensorCacheError>((metadata.plan_replace(&lengths, "clear rows")?, old))
        };
        let (main_next, main_old) = cleared(&self.metadata)?;
        let mtp = self.mtp_metadata.as_ref().map(cleared).transpose()?;

        // Every recoverable check has passed; publication is infallible.
        self.main.clear_rows(&main_old, rows);
        self.metadata.publish(main_next);
        if let (Some((next, old)), Some(bank), Some(metadata)) =
            (mtp, &mut self.mtp, &mut self.mtp_metadata)
        {
            bank.clear_rows(&old, rows);
            metadata.publish(next);
        }
        self.versions.bump_all();
        self.sync_history_locks();
        Ok(())
    }

    /// Returns how many leading tokens of a row a copy can keep, at most `limit`.
    ///
    /// The answer is `min(limit, L)` for a row of `L` tokens when every group
    /// still represents that prefix, and zero otherwise. A row whose sliding
    /// rings have wrapped, whose bank holds recurrent states, or whose MTP
    /// cache holds tokens represents only itself as a whole.
    ///
    /// # Errors
    ///
    /// Returns an error for a row that does not exist.
    pub fn reusable_prefix(&self, row: usize, limit: usize) -> TensorCacheResult<usize> {
        let lengths = self.lengths();
        let Some(&length) = lengths.get(row) else {
            return Err(TensorCacheError::SequenceOutOfBounds {
                sequence: row,
                batch_size: lengths.len(),
            });
        };
        let narrowest = self
            .main
            .native_kv
            .iter()
            .filter_map(NativeKvCache::ring_width)
            .min();
        let follows_mtp = self.mtp_lengths().is_some_and(|lengths| lengths[row] > 0);
        let terminal = follows_mtp || !self.main.recurrent.is_empty();
        Ok(reusable_prefix_length(length, limit, narrowest, terminal))
    }

    /// Returns whether every row keeps every prefix of its tokens, however long it becomes.
    ///
    /// Full storage does. A sliding ring forgets the first positions once it
    /// has wrapped, and a recurrent state or an MTP cache represents a row only
    /// as a whole. While this is `true`, [`reusable_prefix`](Self::reusable_prefix)
    /// always is `min(limit, L)`.
    pub fn keeps_every_prefix(&self) -> bool {
        let rings = self
            .main
            .native_kv
            .iter()
            .any(|group| group.ring_width().is_some());
        !rings && self.main.recurrent.is_empty() && self.mtp.is_none()
    }

    /// Makes later steps see only the allocated rows `rows`, numbered from zero.
    ///
    /// Until the next call, [`batch_size`](Self::batch_size), every length
    /// accessor, and every step operation behave exactly as on a separate
    /// state that holds only these rows, but no tensor is copied. A model
    /// call then computes only those rows, which is what makes a state with
    /// many mostly idle rows affordable: one call can read a long prompt into
    /// one row while the next decodes one token for the running rows.
    ///
    /// Operations on the whole state (reset, reorder, truncate, transactions,
    /// forks, and row copies) need [`focus_all_rows`](Self::focus_all_rows)
    /// first. Outstanding steps and read plans become stale.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty range, a range beyond the allocated
    /// rows, or an active transaction.
    pub fn focus_rows(&mut self, rows: Range<usize>) -> TensorCacheResult<()> {
        self.ensure_no_transaction("focus rows")?;
        let total = self.allocated_rows();
        let focus = RowFocus::narrow(total, &rows).ok_or(TensorCacheError::InvalidFocus {
            start: rows.start,
            end: rows.end,
            rows: total,
        })?;
        self.set_focus(focus);
        Ok(())
    }

    /// Makes every allocated row visible again.
    pub fn focus_all_rows(&mut self) {
        self.set_focus(RowFocus::all(self.allocated_rows()));
    }

    /// Returns the allocated rows that steps currently see.
    #[must_use]
    pub const fn focused_rows(&self) -> Range<usize> {
        self.focus.range()
    }

    /// Returns the number of allocated rows, focused or not.
    #[must_use]
    pub const fn allocated_rows(&self) -> usize {
        self.focus.total()
    }

    /// Applies a focus to every group of both banks; an unchanged focus changes nothing.
    fn set_focus(&mut self, focus: RowFocus) {
        if focus == self.focus {
            return;
        }
        self.focus = focus;
        self.main.set_focus(focus);
        if let Some(mtp) = &mut self.mtp {
            mtp.set_focus(focus);
        }
        // Steps recorded their tokens for the rows that were focused before.
        self.versions.bump_all();
    }

    /// Rejects whole-state operations during a transaction or on some rows only.
    pub(super) fn ensure_whole_state(&self, operation: &'static str) -> TensorCacheResult<()> {
        self.ensure_no_transaction(operation)?;
        if self.focus.is_all() {
            return Ok(());
        }
        let rows = self.focus.range();
        Err(TensorCacheError::RowsFocused {
            operation,
            start: rows.start,
            end: rows.end,
            rows: self.focus.total(),
        })
    }
}

impl<B: Backend> TensorCacheBank<B> {
    /// Returns an independent bank over the same buffers; see [`TensorDecodeState::fork`].
    fn fork(&self) -> Self {
        Self {
            config: self.config,
            batch_size: self.batch_size,
            device: self.device.clone(),
            native_kv: self.native_kv.iter().map(NativeKvCache::fork).collect(),
            recurrent: self
                .recurrent
                .iter()
                .map(RecurrentStateCache::fork)
                .collect(),
            staging_active: false,
            holds_history: self.holds_history,
        }
    }

    /// Applies a row focus to every group.
    fn set_focus(&mut self, focus: RowFocus) {
        for group in &mut self.native_kv {
            group.set_focus(focus);
        }
        for group in &mut self.recurrent {
            group.set_focus(focus);
        }
    }

    /// Zeroes what the named rows stored for their `lengths` tokens.
    fn clear_rows(&mut self, lengths: &[usize], rows: &[usize]) {
        for &row in rows {
            // An empty row stored nothing.
            if lengths[row] == 0 {
                continue;
            }
            for group in &mut self.native_kv {
                group.clear_row(row, lengths[row]);
            }
            for group in &mut self.recurrent {
                group.clear_row(row);
            }
        }
    }
}

/// A validated copy of rows from another bank.
struct BankCopy {
    /// Slot plans for each distinct `(source group, destination group)`.
    plans: Vec<((usize, usize), Vec<KvRowPlan>)>,
    /// KV layer pairs with the index of their slot plans.
    layers: Vec<(KvLayerPair, usize)>,
    /// Row plans shared by every recurrent group.
    recurrent: Vec<RecurrentRowPlan>,
}

impl BankCopy {
    /// Checks both banks' geometry and plans every group's copies.
    fn plan<B: Backend>(
        bank: &'static str,
        destination: &TensorCacheBank<B>,
        source: &TensorCacheBank<B>,
        layers: &[KvLayerPair],
        copies: &[ResolvedCopy],
    ) -> TensorCacheResult<Self> {
        let incompatible = |kind, group, reason| TensorCacheError::IncompatibleRowSource {
            bank,
            kind,
            group,
            reason,
        };
        let mut fed: Vec<Vec<bool>> = destination
            .native_kv
            .iter()
            .map(|group| vec![false; group.spec().layers()])
            .collect();
        let mut plans: Vec<((usize, usize), Vec<KvRowPlan>)> = Vec::new();
        let mut planned = Vec::with_capacity(layers.len());
        for &pair in layers {
            let own = destination.native_kv(pair.destination.0)?;
            let other = source.native_kv(pair.source.0)?;
            // Bounds checks before anything is copied; the planes are not read.
            own.keys(pair.destination.1)?;
            other.keys(pair.source.1)?;
            let slot = &mut fed[pair.destination.0][pair.destination.1];
            if core::mem::replace(slot, true) {
                return Err(incompatible(
                    "native KV",
                    pair.destination.0,
                    "two source layers feed one destination layer",
                ));
            }
            let groups = (pair.source.0, pair.destination.0);
            let index = match plans.iter().position(|(known, _)| *known == groups) {
                Some(index) => index,
                None => {
                    own.check_row_source(other)
                        .map_err(|reason| incompatible("native KV", groups.1, reason))?;
                    plans.push((groups, own.plan_row_copies(other, copies)?));
                    plans.len() - 1
                }
            };
            planned.push((pair, index));
        }
        if let Some(group) = fed.iter().position(|layers| layers.contains(&false)) {
            return Err(incompatible(
                "native KV",
                group,
                "a destination layer has no source layer",
            ));
        }
        if destination.recurrent.len() != source.recurrent.len() {
            return Err(incompatible(
                "recurrent",
                destination.recurrent.len().min(source.recurrent.len()),
                "the numbers of recurrent groups differ",
            ));
        }
        for (group, (own, other)) in destination
            .recurrent
            .iter()
            .zip(&source.recurrent)
            .enumerate()
        {
            own.check_row_source(other)
                .map_err(|reason| incompatible("recurrent", group, reason))?;
        }
        Ok(Self {
            plans,
            layers: planned,
            recurrent: recurrent_plans(destination, copies)?,
        })
    }

    /// Copies the planned rows; nothing here can fail.
    fn apply<B: Backend>(self, destination: &mut TensorCacheBank<B>, source: &TensorCacheBank<B>) {
        for (pair, plan) in self.layers {
            destination.native_kv[pair.destination.0].copy_layer_rows(
                pair.destination.1,
                &source.native_kv[pair.source.0],
                pair.source.1,
                &self.plans[plan].1,
            );
        }
        for (group, other) in destination.recurrent.iter_mut().zip(&source.recurrent) {
            group.copy_rows(other, &self.recurrent);
        }
    }
}

/// A validated copy of rows inside one bank.
struct OwnCopy {
    /// Slot plans of each KV group.
    native_kv: Vec<Vec<KvRowPlan>>,
    /// Row plans shared by every recurrent group.
    recurrent: Vec<RecurrentRowPlan>,
}

impl OwnCopy {
    /// Plans every group's copies.
    fn plan<B: Backend>(
        bank: &TensorCacheBank<B>,
        copies: &[ResolvedCopy],
    ) -> TensorCacheResult<Self> {
        Ok(Self {
            native_kv: bank
                .native_kv
                .iter()
                .map(|group| group.plan_row_copies(group, copies))
                .collect::<TensorCacheResult<_>>()?,
            recurrent: recurrent_plans(bank, copies)?,
        })
    }

    /// Copies the planned rows; nothing here can fail.
    fn apply<B: Backend>(self, bank: &mut TensorCacheBank<B>) {
        for (group, plans) in bank.native_kv.iter_mut().zip(&self.native_kv) {
            group.copy_rows_within(plans);
        }
        for group in &mut bank.recurrent {
            group.copy_rows_within(&self.recurrent);
        }
    }
}

/// Plans the recurrent side of row copies; a bank without recurrent groups needs none.
fn recurrent_plans<B: Backend>(
    bank: &TensorCacheBank<B>,
    copies: &[ResolvedCopy],
) -> TensorCacheResult<Vec<RecurrentRowPlan>> {
    if bank.recurrent.is_empty() {
        Ok(Vec::new())
    } else {
        RecurrentStateCache::<B>::plan_row_copies(copies)
    }
}

/// Pairs the KV layers of two banks that group their layers alike.
fn matching_layers<B: Backend>(
    bank: &'static str,
    destination: &TensorCacheBank<B>,
    source: &TensorCacheBank<B>,
) -> TensorCacheResult<Vec<KvLayerPair>> {
    let layers = |bank: &TensorCacheBank<B>| -> Vec<usize> {
        bank.native_kv
            .iter()
            .map(|group| group.spec().layers())
            .collect()
    };
    let (own, other) = (layers(destination), layers(source));
    if own != other {
        let group = own
            .iter()
            .zip(&other)
            .position(|(own, other)| own != other)
            .unwrap_or(own.len().min(other.len()));
        return Err(TensorCacheError::IncompatibleRowSource {
            bank,
            kind: "native KV",
            group,
            reason: "the states group their attention layers differently",
        });
    }
    Ok(own
        .into_iter()
        .enumerate()
        .flat_map(|(group, layers)| {
            (0..layers).map(move |layer| KvLayerPair {
                source: (group, layer),
                destination: (group, layer),
            })
        })
        .collect())
}

/// Resolves requested copies against both states' lengths, naming the first violated rule.
///
/// # Errors
///
/// Returns the error of the first entry that names a row that does not exist
/// or is already replaced, or more tokens than its source holds or `capacity`
/// allows.
pub(crate) fn resolve_copies(
    copies: &[RowCopy],
    source_lengths: &[usize],
    destination_lengths: &[usize],
    capacity: usize,
) -> TensorCacheResult<Vec<ResolvedCopy>> {
    resolve_row_copies(copies, source_lengths, destination_lengths, capacity).map_err(|violation| {
        match violation {
            RowCopyViolation::SourceOutOfBounds { copy } => TensorCacheError::RowCopyOutOfBounds {
                copy,
                state: "source",
                row: copies[copy].source(),
                rows: source_lengths.len(),
            },
            RowCopyViolation::DestinationOutOfBounds { copy } => {
                TensorCacheError::RowCopyOutOfBounds {
                    copy,
                    state: "destination",
                    row: copies[copy].destination(),
                    rows: destination_lengths.len(),
                }
            }
            RowCopyViolation::DuplicateDestination { copy } => TensorCacheError::DuplicateRowCopy {
                copy,
                row: copies[copy].destination(),
            },
            RowCopyViolation::PrefixExceedsSource { copy } => {
                let length = source_lengths[copies[copy].source()];
                TensorCacheError::RowCopyExceedsSource {
                    copy,
                    requested: copies[copy].length().unwrap_or(length),
                    length,
                }
            }
            RowCopyViolation::ExceedsCapacity { copy, tokens } => {
                TensorCacheError::RowCopyExceedsCapacity {
                    copy,
                    tokens,
                    capacity,
                }
            }
        }
    })
}

/// Derives the MTP bank's copies from the main bank's.
///
/// The MTP stream is shifted against the main stream and its relation to a
/// main prefix is architecture-specific, so MTP rows only travel with whole
/// main rows and are emptied with empty ones.
fn resolve_mtp(
    main: &[ResolvedCopy],
    source_lengths: &[usize],
    destination_lengths: &[usize],
    capacity: usize,
) -> TensorCacheResult<Vec<ResolvedCopy>> {
    main.iter()
        .enumerate()
        .map(|(index, copy)| {
            let source_length = source_lengths[copy.source];
            let tokens = if copy.tokens == copy.source_length {
                source_length
            } else if copy.tokens == 0 || source_length == 0 {
                0
            } else {
                return Err(TensorCacheError::MtpRowPrefix {
                    row: copy.source,
                    requested: copy.tokens,
                    length: copy.source_length,
                });
            };
            if tokens > capacity {
                return Err(TensorCacheError::RowCopyExceedsCapacity {
                    copy: index,
                    tokens,
                    capacity,
                });
            }
            Ok(ResolvedCopy {
                source: copy.source,
                destination: copy.destination,
                tokens,
                source_length,
                replaced_length: destination_lengths[copy.destination],
            })
        })
        .collect()
}

/// Copies committed lengths into metadata of its own, outside any transaction.
fn copy_metadata(metadata: &SequenceLengths) -> TensorCacheResult<SequenceLengths> {
    Ok(SequenceLengths::from_lengths(
        metadata.config(),
        metadata.lengths(),
    )?)
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
