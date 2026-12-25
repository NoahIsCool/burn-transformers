//! Integer plans for joining the keys of a pass to those of the earlier tokens.
//!
//! A row of the state holds the keys of consecutive cache positions `first..end`,
//! oldest first, in consecutive slots of its tensors. A pass adds `n` tokens, which lie
//! in some slots of the pass and take the positions `end..end + n`. Under a window of
//! `W` tokens a query at position `p` sees the keys `p + 1 - W..=p`, so that nothing
//! before the window of the pass's first query is needed any more:
//!
//! ```text
//! before   first ................... end
//! after           first' ........... end ...... end + n      first' = max(first, end + 1 - W)
//! ```
//!
//! # Appending and gathering
//!
//! All rows share one axis of slots, so rows of different lengths leave some of them
//! empty. The cheapest join puts the pass behind the stored slots as it is. That works
//! while every row that gains tokens has its latest key in the last stored slot. The
//! shorter of two rows then has its empty slots in front, which cost nothing but room:
//!
//! ```text
//! stored   a b c d e        pass   f        appended   a b c d e f
//!          . . . k l               m                   . . . k l m
//! ```
//!
//! Otherwise [`Join::plan`] names the source of every slot, and all keys are copied to an
//! axis on which every row ends at the last slot. This happens
//!
//! * once after a prompt with padding behind its shorter rows,
//! * after rows went back by different numbers of tokens, or when a row goes on that had
//!   paused while others moved on, and
//! * when the axis is more than a quarter longer than the longest row. A finished row stays
//!   where it is while the others move on, so its slots are given back only then. A new
//!   axis lasts for at least a quarter of its length, so that the copies cost a constant
//!   amount per token, however long the text is.
//!
//! Everything here works on integers; the [parent module](super) moves the tensors.

use core::num::NonZeroUsize;

/// The cache positions `first..end` whose keys one row holds, and where.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Held {
    /// The oldest position with a key.
    pub(super) first: usize,
    /// The number of tokens that the row has seen, one past the latest position.
    pub(super) end: usize,
    /// The slot of the oldest key. The others follow it. Without a key it means nothing.
    pub(super) start: usize,
}

impl Held {
    /// Returns the number of keys.
    pub(super) const fn keys(self) -> usize {
        self.end - self.first
    }

    /// Returns the slot behind the latest key.
    const fn stop(self) -> usize {
        self.start + self.keys()
    }

    /// Returns the row without the keys before the position `oldest <= end`.
    fn without_older(self, oldest: usize) -> Self {
        let first = self.first.max(oldest);
        Self {
            first,
            end: self.end,
            start: self.start + (first - self.first),
        }
    }

    /// Returns the row after a pass that adds `tokens`, with its oldest key in slot `start`.
    const fn extended(self, tokens: usize, start: usize) -> Self {
        Self {
            first: self.first,
            end: self.end + tokens,
            start,
        }
    }

    /// Returns the cache position whose key lies in `slot`, or `None` for an empty slot.
    fn position_at(self, slot: usize) -> Option<usize> {
        let ordinal = slot.checked_sub(self.start)?;
        (ordinal < self.keys()).then(|| self.first + ordinal)
    }
}

/// Returns the oldest position that a query at `position` sees.
///
/// Without a window that is zero. A window of `W` tokens includes the query's own.
pub(super) const fn oldest_visible(position: usize, window: Option<NonZeroUsize>) -> usize {
    match window {
        // `position + 1 - W`, written so that no sum can overflow.
        Some(window) => position.saturating_sub(window.get() - 1),
        None => 0,
    }
}

/// Returns the row after a return to its first `length` tokens.
///
/// The next token takes the position `length`. Besides itself it sees the positions from
/// [`oldest_visible`] on, and the result is `None` when the key of one of them is gone,
/// or when the row never had `length` tokens. The first token of a row and any token
/// under a window of one see nothing but themselves, so they need no key.
pub(super) fn rewound(held: Held, length: usize, window: Option<NonZeroUsize>) -> Option<Held> {
    let oldest = oldest_visible(length, window);
    let found = oldest == length || held.first <= oldest;
    (length <= held.end && found).then_some(Held {
        first: held.first.min(length),
        end: length,
        start: held.start,
    })
}

/// How the tensors of the joined keys are put together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Assembly {
    /// The joined keys are `stored[skip..skip + kept] ++ pass`.
    Append {
        /// Stored slots in front that hold no key which a row still needs.
        skip: usize,
        /// Stored slots that stay.
        kept: usize,
    },
    /// Row-major `[batch, width]` slots of `stored ++ pass ++ [empty]`.
    Gather(
        /// Where every joined slot is read; slots without a key read the empty one.
        Vec<usize>,
    ),
}

/// The keys of every row after a pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Join {
    /// What every row holds after the pass.
    pub(super) held: Vec<Held>,
    /// Slots of the joined key axis, at most a quarter more than the longest row has keys.
    pub(super) width: usize,
    /// Where the keys come from.
    pub(super) assembly: Assembly,
}

impl Join {
    /// Plans a pass over rows that hold `held` in `stored` slots per row.
    ///
    /// `tokens` names, for every row, the slots of the pass that hold its new tokens,
    /// in order, out of `slots`. A row that a pass extends drops what the first new
    /// query cannot see. A finished row keeps the window of its latest token, so that
    /// it neither widens the joined axis nor loses the choice to go back a little.
    ///
    /// # Errors
    ///
    /// Returns the first row that no longer holds a key which its next query sees. That
    /// takes a window wider than those of the earlier passes.
    pub(super) fn plan(
        held: &[Held],
        stored: usize,
        tokens: &[Vec<usize>],
        slots: usize,
        window: Option<NonZeroUsize>,
    ) -> Result<Self, usize> {
        let mut kept = Vec::with_capacity(held.len());
        for (row, (before, tokens)) in held.iter().zip(tokens).enumerate() {
            if before.first > oldest_visible(before.end, window) {
                return Err(row);
            }
            let query = before.end.saturating_sub(usize::from(tokens.is_empty()));
            kept.push(before.without_older(oldest_visible(query, window)));
        }
        let lengths = kept.iter().zip(tokens);
        let lengths = lengths.map(|(row, tokens)| row.keys() + tokens.len());
        let longest = lengths.max().unwrap_or(0);
        Ok(Self::append(&kept, tokens, slots)
            .filter(|join| join.width <= longest + longest / 4)
            .unwrap_or_else(|| Self::gather(&kept, stored, tokens, slots, longest)))
    }

    /// Returns the join that puts the pass behind the stored slots, if every row allows it.
    ///
    /// `kept` is what the rows keep of their stored keys. The new tokens of a row must lie
    /// next to each other, directly behind its keys if it has some.
    fn append(kept: &[Held], tokens: &[Vec<usize>], slots: usize) -> Option<Self> {
        let holding = || kept.iter().filter(|row| row.keys() > 0);
        let skip = holding().map(|row| row.start).min().unwrap_or(0);
        let stop = holding().map(|row| row.stop()).max().unwrap_or(0);
        let mut held = Vec::with_capacity(kept.len());
        for (row, tokens) in kept.iter().zip(tokens) {
            let first = tokens.first().copied().unwrap_or(0);
            let adjacent = tokens.iter().copied().eq(first..first + tokens.len());
            let new = row.keys() == 0;
            let continued = new || tokens.is_empty() || (row.stop() == stop && first == 0);
            if !adjacent || !continued {
                return None;
            }
            let start = if new { stop + first } else { row.start };
            held.push(row.extended(tokens.len(), start - skip));
        }
        Some(Self {
            held,
            width: stop - skip + slots,
            assembly: Assembly::Append {
                skip,
                kept: stop - skip,
            },
        })
    }

    /// Lists the source of every slot of an axis on which each row ends at the last slot.
    fn gather(
        kept: &[Held],
        stored: usize,
        tokens: &[Vec<usize>],
        slots: usize,
        width: usize,
    ) -> Self {
        let empty = stored + slots;
        let mut held = Vec::with_capacity(kept.len());
        let mut sources = Vec::with_capacity(kept.len() * width);
        for (row, tokens) in kept.iter().zip(tokens) {
            let start = width - row.keys() - tokens.len();
            sources.extend(core::iter::repeat_n(empty, start));
            sources.extend(row.start..row.stop());
            sources.extend(tokens.iter().map(|slot| stored + slot));
            held.push(row.extended(tokens.len(), start));
        }
        Self {
            held,
            width,
            assembly: Assembly::Gather(sources),
        }
    }

    /// Returns whether a slot of some row holds no key.
    pub(super) fn has_gaps(&self) -> bool {
        self.held.iter().any(|row| row.keys() != self.width)
    }

    /// Returns whether joined slot `k` holds cache position `k` in every row with a key there.
    pub(super) fn is_chronological(&self) -> bool {
        let mut rows = self.held.iter();
        rows.all(|row| row.keys() == 0 || row.start == row.first)
    }

    /// Returns whether every query of the pass sees exactly the joined keys up to its own.
    ///
    /// The queries are then the latest keys of rows without a gap, and causality alone
    /// describes the attention. A window narrower than the joined keys would hide the
    /// oldest ones from the later queries.
    pub(super) fn is_causal(&self, window: Option<NonZeroUsize>) -> bool {
        // Only appended rows without a gap tell that the pass has none either.
        matches!(self.assembly, Assembly::Append { .. })
            && !self.has_gaps()
            && window.is_none_or(|window| self.width <= window.get())
    }

    /// Returns the row-major `[batch, width]` cache positions of the joined slots.
    ///
    /// Those of empty slots read zero and mean nothing.
    pub(super) fn key_positions(&self) -> Vec<usize> {
        let positions = self.positions().map(|position| position.unwrap_or(0));
        positions.collect()
    }

    /// Returns row-major `[batch, width]` flags of the joined slots that hold a key.
    pub(super) fn occupied(&self) -> Vec<bool> {
        self.positions()
            .map(|position| position.is_some())
            .collect()
    }

    /// Goes over the joined slots, row by row, and names the cache position of each key.
    fn positions(&self) -> impl Iterator<Item = Option<usize>> {
        let width = self.width;
        let rows = self.held.iter();
        rows.flat_map(move |row| (0..width).map(move |slot| row.position_at(slot)))
    }
}

/// Returns the row-major `[batch, slots]` cache positions of a pass's queries.
///
/// A slot without a token gets the position of its row's latest token: its result is
/// thrown away, but a query that sees no key at all has no well-defined attention.
pub(super) fn query_positions(
    before: &[Held],
    after: &[Held],
    tokens: &[Vec<usize>],
    slots: usize,
) -> Vec<usize> {
    let mut positions = Vec::with_capacity(before.len() * slots);
    for ((before, after), tokens) in before.iter().zip(after).zip(tokens) {
        let row = positions.len();
        positions.resize(row + slots, after.end.saturating_sub(1));
        for (ordinal, slot) in tokens.iter().enumerate() {
            positions[row + slot] = before.end + ordinal;
        }
    }
    positions
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
