//! Integer plans for joining the keys of a pass to those of the earlier tokens.
//!
//! A row of the state holds the keys of consecutive cache positions `first..end`,
//! oldest first, in the slots `0..end - first` of its tensors. A pass adds `n` tokens,
//! which lie in some slots of the pass and take the positions `end..end + n`. Under a
//! window of `W` tokens a query at position `p` sees the keys `p + 1 - W..=p`, so that
//! nothing before the window of the pass's first query is needed any more:
//!
//! ```text
//! before   first ................... end
//! after           first' ........... end ...... end + n      first' = max(first, end + 1 - W)
//! ```
//!
//! [`Join::plan`] says where every key of the longer rows comes from. Rows may differ
//! in length, so the joined axis is as wide as the longest one and the slots beyond a
//! row's end are empty. Everything here works on integers; the
//! [parent module](super) moves the tensors.

use core::num::NonZeroUsize;

/// The cache positions `first..end` whose keys one row holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Held {
    /// The oldest position with a key.
    pub(super) first: usize,
    /// The number of tokens that the row has seen, one past the latest position.
    pub(super) end: usize,
}

impl Held {
    /// Returns the number of keys.
    pub(super) const fn keys(self) -> usize {
        self.end - self.first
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
    })
}

/// How the tensors of the joined keys are put together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Assembly {
    /// Every row keeps the same slots, and every slot of the pass holds a token.
    ///
    /// The joined keys are `stored[skip..skip + kept] ++ pass`.
    Append {
        /// Stored slots that every row drops in front.
        skip: usize,
        /// Stored slots that every row keeps.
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
    /// Slots of the joined key axis, the most keys that any row holds.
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
        let mut joined = Vec::with_capacity(held.len());
        for (row, (before, tokens)) in held.iter().zip(tokens).enumerate() {
            if before.first > oldest_visible(before.end, window) {
                return Err(row);
            }
            let query = before.end.saturating_sub(usize::from(tokens.is_empty()));
            joined.push(Held {
                first: before.first.max(oldest_visible(query, window)),
                end: before.end + tokens.len(),
            });
        }
        let width = joined.iter().map(|row| row.keys()).max().unwrap_or(0);
        let assembly = Self::append(held, &joined, tokens, slots)
            .unwrap_or_else(|| Self::gather(held, &joined, stored, tokens, slots, width));
        Ok(Self {
            held: joined,
            width,
            assembly,
        })
    }

    /// Returns the simple assembly when all rows are alike and the pass has no gap.
    fn append(
        before: &[Held],
        after: &[Held],
        tokens: &[Vec<usize>],
        slots: usize,
    ) -> Option<Assembly> {
        let (old, new) = (before.first()?, after.first()?);
        let alike =
            before.iter().all(|row| row == old) && tokens.iter().all(|row| row.len() == slots);
        // Equal rows that gain equally many tokens also drop equally many.
        alike.then(|| Assembly::Append {
            skip: new.first - old.first,
            kept: old.end - new.first,
        })
    }

    /// Lists the source of every joined slot.
    fn gather(
        before: &[Held],
        after: &[Held],
        stored: usize,
        tokens: &[Vec<usize>],
        slots: usize,
        width: usize,
    ) -> Assembly {
        let empty = stored + slots;
        let mut sources = Vec::with_capacity(before.len() * width);
        for ((before, after), tokens) in before.iter().zip(after).zip(tokens) {
            let kept = after.first - before.first..before.keys();
            sources.extend(kept);
            sources.extend(tokens.iter().map(|slot| stored + slot));
            sources.extend(core::iter::repeat_n(empty, width - after.keys()));
        }
        Assembly::Gather(sources)
    }

    /// Returns whether a slot of some row holds no key.
    pub(super) fn has_gaps(&self) -> bool {
        self.held.iter().any(|row| row.keys() != self.width)
    }

    /// Returns whether joined slot `k` holds cache position `k` in every row with one.
    pub(super) fn is_chronological(&self) -> bool {
        self.held.iter().all(|row| row.first == 0)
    }

    /// Returns whether every query of the pass sees exactly the joined keys up to its own.
    ///
    /// The queries are then the latest keys of rows without a gap, and causality alone
    /// describes the attention. A window narrower than the joined keys would hide the
    /// oldest ones from the later queries.
    pub(super) fn is_causal(&self, window: Option<NonZeroUsize>) -> bool {
        matches!(self.assembly, Assembly::Append { .. })
            && window.is_none_or(|window| self.width <= window.get())
    }

    /// Returns the row-major `[batch, width]` cache positions of the joined slots.
    ///
    /// Those of empty slots go on counting and mean nothing.
    pub(super) fn key_positions(&self) -> Vec<usize> {
        let rows = self.held.iter();
        rows.flat_map(|row| row.first..row.first + self.width)
            .collect()
    }

    /// Returns row-major `[batch, width]` flags of the joined slots that hold a key.
    pub(super) fn occupied(&self) -> Vec<bool> {
        let rows = self.held.iter();
        rows.flat_map(|row| (0..self.width).map(|slot| slot < row.keys()))
            .collect()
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
