//! Integer planning of row copies, row clearing, and prefix reuse.
//!
//! Copying a row means giving a destination row the first `n` tokens of a
//! source row. Which bytes that takes is a question about integers only: how
//! many tokens each copy keeps, which of them each storage mode still holds,
//! and which time slot holds each one. This module answers those questions
//! without touching a tensor; the cache groups then copy the planned slots.
//!
//! # What a copy needs
//!
//! Let the source row hold `L` tokens, let the copy keep the first `n <= L`,
//! and let a sliding ring of width `W` hold only its row's newest
//! `min(L, W)` positions (full storage holds all of them, `W = ∞`). A
//! destination of width `W_d` stores the newest `k = min(n, W_d)` positions of
//! the prefix, `[n - k, n)`. The source still holds `[L - min(L, W_s), L)`, so
//! the copy is possible exactly when `k = 0` or
//!
//! ```text
//! n - k >= L - min(L, W_s).
//! ```
//!
//! For equal widths that is the rewind rule of `retention.rs`: everything may
//! be copied while the ring has not wrapped (`L <= W`), and afterwards only
//! the whole row (`n = L`). A recurrent terminal state cannot be rewound at
//! all, so it supports only `n = L` and `n = 0`.
//!
//! # Slots
//!
//! Position `p` lives in slot `p` of full storage and in slot `p mod W` of a
//! ring, with a second copy at `+ W` in a mirrored ring. [`plan_slot_copies`]
//! composes the verified read planner of the source group with the verified
//! write planner of the destination group, so each kept position is read from
//! the slot that holds it and written to the slot (or both slots) where the
//! destination will look for it.
//!
//! # Clean tails
//!
//! A row that already held tokens may have used slots that its new contents
//! do not cover. [`stale_slots`] lists them so they can be zeroed: afterwards
//! the row's bytes are those of a freshly reset row that received only the
//! copied tokens, and families that skip masking while "every slot beyond a
//! row's length is zero" may keep doing so.

use core::ops::Range;

use crate::cache::retention::{recurrent_rewind_is_exact, ring_rewind_is_safe};

use super::kv::{
    KvCacheStorage, SegmentViolation, committed_read_segments, direct_write_segments, visible_count,
};

/// One row copy between decode states: which row, to where, and how much of it.
///
/// The destination row afterwards holds the first [`length`](Self::length)
/// tokens of the source row, or the whole row when no length is given, and
/// nothing else. Lengths count *logical* tokens, including those a sliding
/// window has already dropped.
///
/// ```
/// use transformers::cache::RowCopy;
///
/// // A finished prompt joins row 3 of a running batch.
/// let join = RowCopy::whole(0, 3);
/// // Another request reuses only the shared 512-token system prompt.
/// let shared = RowCopy::prefix(0, 5, 512);
/// assert_eq!((join.source(), join.destination(), join.length()), (0, 3, None));
/// assert_eq!(shared.length(), Some(512));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowCopy {
    /// Row of the source state.
    source: usize,
    /// Row of the destination state.
    destination: usize,
    /// Leading tokens to keep, or `None` for all of them.
    length: Option<usize>,
}

impl RowCopy {
    /// Copies every token of row `source` to row `destination`.
    #[must_use]
    pub const fn whole(source: usize, destination: usize) -> Self {
        Self {
            source,
            destination,
            length: None,
        }
    }

    /// Copies the first `length` tokens of row `source` to row `destination`.
    ///
    /// A length of zero empties the destination row.
    #[must_use]
    pub const fn prefix(source: usize, destination: usize, length: usize) -> Self {
        Self {
            source,
            destination,
            length: Some(length),
        }
    }

    /// Returns the row read from the source state.
    #[must_use]
    pub const fn source(self) -> usize {
        self.source
    }

    /// Returns the row replaced in the destination state.
    #[must_use]
    pub const fn destination(self) -> usize {
        self.destination
    }

    /// Returns the number of leading tokens to keep, or `None` for the whole row.
    #[must_use]
    pub const fn length(self) -> Option<usize> {
        self.length
    }
}

impl From<(usize, usize)> for RowCopy {
    /// Reads a `(source, destination)` pair as a whole-row copy.
    fn from((source, destination): (usize, usize)) -> Self {
        Self::whole(source, destination)
    }
}

/// Reason a list of row copies is rejected; `copy` is its position in the list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowCopyViolation {
    /// The source row does not exist.
    SourceOutOfBounds {
        /// Offending entry.
        copy: usize,
    },
    /// The destination row does not exist.
    DestinationOutOfBounds {
        /// Offending entry.
        copy: usize,
    },
    /// An earlier entry already replaces the same destination row.
    DuplicateDestination {
        /// Offending entry.
        copy: usize,
    },
    /// The requested prefix is longer than the source row.
    PrefixExceedsSource {
        /// Offending entry.
        copy: usize,
    },
    /// The copied tokens do not fit the destination's logical capacity.
    ExceedsCapacity {
        /// Offending entry.
        copy: usize,
        /// Tokens the entry would copy.
        tokens: usize,
    },
}

/// One validated row copy with every length it depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedCopy {
    /// Row read from the source state.
    pub(crate) source: usize,
    /// Row replaced in the destination state.
    pub(crate) destination: usize,
    /// Tokens the destination row holds afterwards.
    pub(crate) tokens: usize,
    /// Tokens the source row holds.
    pub(crate) source_length: usize,
    /// Tokens the destination row held before the copy.
    pub(crate) replaced_length: usize,
}

/// Validates row copies against both states' lengths and resolves their token counts.
///
/// Entry `i` is accepted when its rows exist, no earlier entry names the same
/// destination, and `n <= L_source` and `n <= capacity` hold for its token
/// count `n` (the requested length, or the whole row). The result lists the
/// entries in order. The first violating entry is reported, and within one
/// entry the rules are checked in the order of [`RowCopyViolation`].
///
/// # Errors
///
/// Returns the first violation; see above.
pub(crate) fn resolve_row_copies(
    copies: &[RowCopy],
    source_lengths: &[usize],
    destination_lengths: &[usize],
    capacity: usize,
) -> Result<Vec<ResolvedCopy>, RowCopyViolation> {
    let mut replaced = vec![false; destination_lengths.len()];
    let mut resolved = Vec::with_capacity(copies.len());
    for (copy, request) in copies.iter().enumerate() {
        let Some(&source_length) = source_lengths.get(request.source) else {
            return Err(RowCopyViolation::SourceOutOfBounds { copy });
        };
        let Some(&replaced_length) = destination_lengths.get(request.destination) else {
            return Err(RowCopyViolation::DestinationOutOfBounds { copy });
        };
        if replaced[request.destination] {
            return Err(RowCopyViolation::DuplicateDestination { copy });
        }
        let tokens = request.length.unwrap_or(source_length);
        if tokens > source_length {
            return Err(RowCopyViolation::PrefixExceedsSource { copy });
        }
        if tokens > capacity {
            return Err(RowCopyViolation::ExceedsCapacity { copy, tokens });
        }
        replaced[request.destination] = true;
        resolved.push(ResolvedCopy {
            source: request.source,
            destination: request.destination,
            tokens,
            source_length,
            replaced_length,
        });
    }
    Ok(resolved)
}

/// Returns the destination lengths after the copies: `n` for a replaced row, else unchanged.
pub(crate) fn lengths_after_copies(
    destination_lengths: &[usize],
    copies: &[ResolvedCopy],
) -> Vec<usize> {
    let mut lengths = destination_lengths.to_vec();
    for copy in copies {
        lengths[copy.destination] = copy.tokens;
    }
    lengths
}

/// Where one cache group keeps a row's positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowStorage {
    /// Mapping from positions to time slots.
    pub(crate) storage: KvCacheStorage,
    /// Ring width; `None` exactly for full storage.
    pub(crate) window: Option<usize>,
}

/// One contiguous run of time slots to copy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlotCopy {
    /// Slots read from the source row.
    pub(crate) source: Range<usize>,
    /// Slots written in the destination row; as long as `source`.
    pub(crate) destination: Range<usize>,
    /// The second destination of a mirrored ring, `W` slots later.
    pub(crate) mirror: Option<Range<usize>>,
}

/// Reason a prefix cannot be copied between two groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotCopyViolation {
    /// The source ring has overwritten positions that the prefix must show.
    Evicted {
        /// Oldest position the destination has to store.
        needed: usize,
        /// Oldest position the source still stores.
        stored: usize,
    },
    /// A segment planner rejected the storage geometry.
    Segment(
        /// The verified planner's violation.
        SegmentViolation,
    ),
}

/// Plans the slots that give a destination row the first `tokens` tokens of a source row.
///
/// With `L = source_length`, `n = tokens <= L`, and widths `W_s` and `W_d`,
/// the copy covers the positions `[n - min(n, W_d), n)` the destination must
/// store. Every position is read from the source slot that holds it and
/// written to its destination slot, in chronological order; the runs partition
/// the interval, so nothing is copied twice. `n = 0` plans nothing.
///
/// # Errors
///
/// Returns [`SlotCopyViolation::Evicted`] exactly when the source ring no
/// longer holds the oldest needed position (see the module documentation),
/// and [`SlotCopyViolation::Segment`] for ring storage without a width.
pub(crate) fn plan_slot_copies(
    source: RowStorage,
    source_length: usize,
    destination: RowStorage,
    tokens: usize,
) -> Result<Vec<SlotCopy>, SlotCopyViolation> {
    debug_assert!(tokens <= source_length);
    let keep = visible_count(tokens, destination.window);
    if keep == 0 {
        return Ok(Vec::new());
    }
    let needed = tokens - keep;
    let stored = source_length - visible_count(source_length, source.window);
    if needed < stored {
        return Err(SlotCopyViolation::Evicted { needed, stored });
    }
    // `needed >= stored` bounds `keep` by the source window, which is the read
    // planner's precondition.
    let reads = committed_read_segments(source.storage, tokens, keep, source.window)
        .map_err(SlotCopyViolation::Segment)?;
    let mut copies = Vec::with_capacity(reads.len());
    for read in reads {
        let writes = direct_write_segments(
            destination.storage,
            read.absolute.start,
            read.absolute.len(),
            0,
            destination.window,
        )
        .map_err(SlotCopyViolation::Segment)?;
        for write in writes {
            copies.push(SlotCopy {
                source: read.physical.start + write.input.start
                    ..read.physical.start + write.input.end,
                destination: write.primary,
                mirror: write.mirror,
            });
        }
    }
    Ok(copies)
}

/// Returns the slots a row of `replaced` tokens used that a row of `tokens` tokens does not.
///
/// A row of `n` tokens uses the slots `[0, min(n, W))` (`[0, n)` under full
/// storage), so the result is `[used(tokens), used(replaced))`, or empty when
/// the new contents cover at least as many slots. In a mirrored ring the same
/// interval is also stale `W` slots later.
pub(crate) fn stale_slots(replaced: usize, tokens: usize, window: Option<usize>) -> Range<usize> {
    let used = visible_count(tokens, window);
    used..visible_count(replaced, window).max(used)
}

/// Returns how many leading tokens of a row can be kept, asking for at most `limit`.
///
/// `window` is the narrowest ring width among the state's groups and
/// `terminal` tells whether it holds a recurrent terminal state. The answer is
/// `n = min(limit, length)` when every group can still represent the prefix of
/// `n` tokens, and zero otherwise: rings that have wrapped and recurrent
/// states represent only the whole row, and there is nothing between.
pub(crate) fn reusable_prefix_length(
    length: usize,
    limit: usize,
    window: Option<usize>,
    terminal: bool,
) -> usize {
    let prefix = limit.min(length);
    let in_ring = window.is_none_or(|width| ring_rewind_is_safe(length, prefix, width));
    let in_terminal = !terminal || recurrent_rewind_is_exact(length, prefix);
    if in_ring && in_terminal { prefix } else { 0 }
}

#[cfg(test)]
#[path = "row_copy_tests.rs"]
mod tests;
