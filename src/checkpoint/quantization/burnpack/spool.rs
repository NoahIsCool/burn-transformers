//! Byte ranges of a session's private staging file.
//!
//! A session writes one payload after another into a private file and remembers the
//! range of each. With `C` committed bytes, one append takes three steps:
//!
//! 1. [`append_offset`] requires the file to end at `C`; the payload starts there;
//! 2. the caller writes the payload;
//! 3. [`check_append`] compares the file's new end with `C + payload`. The payload is
//!    committed when they agree. Otherwise, and after any other error, the caller
//!    truncates the file to the offset of the first step.
//!
//! Writing, measuring, and truncating the file are the operating system's; this
//! module holds the arithmetic that decides what they mean, free of I/O and crate
//! dependencies, so that Verus checks these exact bodies through
//! `verus/checkpoint.rs`.
//!
//! # Verified properties
//!
//! - A payload starts exactly at the committed length, and a file of any other
//!   length is refused with both lengths.
//! - An append is accepted exactly when the file grew by the payload's length;
//!   otherwise the reported lengths tell a file that shrank from one that grew by a
//!   different amount.
//! - Either way the file ends up holding exactly the committed bytes: after an
//!   accepted append it is longer by the payload, and after a rollback it has the
//!   length that it had before the append (`lemma_append_settles`).
//! - The ranges of the accepted appends tile the file (`lemma_commit_extends_tiling`):
//!   no two payloads share a byte, every range lies inside the file, and every byte
//!   belongs to a payload (`lemma_ranges_are_disjoint`, `lemma_byte_has_an_owner`).
//!   A lazy snapshot of one range therefore reads only bytes written for its tensor.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// A staging file length other than the one the session requires.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LengthMismatch {
    /// Required length, position, or growth in bytes.
    pub(crate) expected: u64,
    /// Observed value in bytes.
    pub(crate) actual: u64,
}

/// Returns where the next payload starts in a file that ends at `end`.
///
/// Verified: `Ok` exactly when the file holds the `committed` bytes and nothing
/// else, with the committed length as the offset; otherwise the mismatch carries
/// both lengths.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(offset =>
    ensures
        match offset {
            Ok(offset) => end == committed && offset == committed,
            Err(mismatch) => {
                &&& end != committed
                &&& mismatch.expected == committed
                &&& mismatch.actual == end
            },
        }
))]
pub(crate) fn append_offset(committed: u64, end: u64) -> Result<u64, LengthMismatch> {
    if end != committed {
        return Err(LengthMismatch {
            expected: committed,
            actual: end,
        });
    }
    Ok(end)
}

/// Checks that the bytes from `offset` to the file's new `end` are one whole payload.
///
/// Verified: `Ok` exactly when `end == offset + payload_bytes`. A file that shrank
/// below the offset reports the two positions, and a file that grew by another
/// amount reports the required and the observed growth.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(outcome =>
    ensures
        match outcome {
            Ok(()) => end == offset + payload_bytes,
            Err(mismatch) => {
                &&& end != offset + payload_bytes
                &&& end < offset ==> mismatch.expected == offset && mismatch.actual == end
                &&& end >= offset ==> mismatch.expected == payload_bytes
                    && mismatch.actual == end - offset
            },
        }
))]
pub(crate) fn check_append(
    offset: u64,
    payload_bytes: u64,
    end: u64,
) -> Result<(), LengthMismatch> {
    let Some(written) = end.checked_sub(offset) else {
        return Err(LengthMismatch {
            expected: offset,
            actual: end,
        });
    };
    if written != payload_bytes {
        return Err(LengthMismatch {
            expected: payload_bytes,
            actual: written,
        });
    }
    Ok(())
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the file length that one append leaves behind.
///
/// An accepted payload stays, so the file keeps the end it reached; everything else is
/// undone by truncating the file to the append's offset.
pub open spec fn length_after_append(offset: nat, end: nat, accepted: bool) -> nat {
    if accepted {
        end
    } else {
        offset
    }
}

/// Specification: the committed length after one append of `payload` bytes.
pub open spec fn committed_after_append(committed: nat, payload: nat, accepted: bool) -> nat {
    if accepted {
        committed + payload
    } else {
        committed
    }
}

/// However an append ends, the file holds exactly the committed bytes again.
///
/// `offset` is what [`append_offset`] returned, so it is the length before the append,
/// and `accepted` may be true only if [`check_append`] succeeded.
pub(crate) proof fn lemma_append_settles(
    committed: u64,
    offset: u64,
    payload: u64,
    end: u64,
    accepted: bool,
)
    requires
        offset == committed,
        accepted ==> end == offset + payload,
    ensures
        length_after_append(offset as nat, end as nat, accepted)
            == committed_after_append(committed as nat, payload as nat, accepted),
        !accepted ==> length_after_append(offset as nat, end as nat, accepted) == committed,
{
}

/// Specification: `ranges`, given as `(offset, length)` in commit order, tile `[0, total)`.
///
/// Every range starts where the previous one ends, the first at zero, and the last ends
/// at `total`.
pub open spec fn ranges_tile(ranges: Seq<(nat, nat)>, total: nat) -> bool
    decreases ranges.len(),
{
    if ranges.len() == 0 {
        total == 0
    } else {
        &&& ranges.last().0 + ranges.last().1 == total
        &&& ranges_tile(ranges.drop_last(), ranges.last().0)
    }
}

/// Specification: `byte` lies in the range.
pub open spec fn holds_byte(range: (nat, nat), byte: nat) -> bool {
    range.0 <= byte < range.0 + range.1
}

/// Committing an accepted append keeps the ranges a tiling of the whole file.
pub(crate) proof fn lemma_commit_extends_tiling(
    ranges: Seq<(nat, nat)>,
    committed: nat,
    payload: nat,
)
    requires
        ranges_tile(ranges, committed),
    ensures
        ranges_tile(ranges.push((committed, payload)), committed + payload),
{
    assert(ranges.push((committed, payload)).drop_last() =~= ranges);
}

/// A tiling's ranges end inside it and never overlap; later ranges lie behind earlier ones.
pub(crate) proof fn lemma_ranges_are_disjoint(ranges: Seq<(nat, nat)>, total: nat)
    requires
        ranges_tile(ranges, total),
    ensures
        forall|i: int| #![trigger ranges[i]]
            0 <= i < ranges.len() ==> ranges[i].0 + ranges[i].1 <= total,
        forall|i: int, j: int| #![trigger ranges[i], ranges[j]]
            0 <= i < j < ranges.len() ==> ranges[i].0 + ranges[i].1 <= ranges[j].0,
    decreases ranges.len(),
{
    if ranges.len() > 0 {
        let earlier = ranges.drop_last();
        lemma_ranges_are_disjoint(earlier, ranges.last().0);
        assert forall|i: int| #![trigger ranges[i]] 0 <= i < ranges.len()
            implies ranges[i].0 + ranges[i].1 <= total by {
            if i < earlier.len() {
                assert(earlier[i] == ranges[i]);
            }
        }
        assert forall|i: int, j: int| #![trigger ranges[i], ranges[j]]
            0 <= i < j < ranges.len() implies ranges[i].0 + ranges[i].1 <= ranges[j].0 by {
            assert(earlier[i] == ranges[i]);
            if j < earlier.len() {
                assert(earlier[j] == ranges[j]);
            }
        }
    }
}

/// Every byte of a tiled file belongs to exactly one range, whose index is returned.
pub(crate) proof fn lemma_byte_has_an_owner(
    ranges: Seq<(nat, nat)>,
    total: nat,
    byte: nat,
) -> (owner: int)
    requires
        ranges_tile(ranges, total),
        byte < total,
    ensures
        0 <= owner < ranges.len(),
        holds_byte(ranges[owner], byte),
        forall|other: int| #![trigger ranges[other]]
            0 <= other < ranges.len() && holds_byte(ranges[other], byte) ==> other == owner,
    decreases ranges.len(),
{
    lemma_ranges_are_disjoint(ranges, total);
    let earlier = ranges.drop_last();
    let owner = if byte >= ranges.last().0 {
        ranges.len() - 1
    } else {
        let owner = lemma_byte_has_an_owner(earlier, ranges.last().0, byte);
        assert(earlier[owner] == ranges[owner]);
        owner
    };
    assert forall|other: int| #![trigger ranges[other]]
        0 <= other < ranges.len() && holds_byte(ranges[other], byte) implies other == owner by {
        if other < owner {
            assert(ranges[other].0 + ranges[other].1 <= ranges[owner].0);
        } else if owner < other {
            assert(ranges[owner].0 + ranges[owner].1 <= ranges[other].0);
        }
    }
    owner
}

} // verus!

#[cfg(test)]
#[path = "spool_tests.rs"]
mod tests;
