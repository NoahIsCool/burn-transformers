//! How many distinct source tensors a discovered checkpoint can offer.
//!
//! The count is the number of stored tensors plus the number of aliases in the index.
//! Both lists are in memory, so their sum hardly ever leaves `usize`; still, the count
//! saturates instead of wrapping, and Verus shows through `verus/checkpoint.rs` that this
//! never changes a verdict.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the number of sources offered, limited to what `usize` can hold.
pub(super) open spec fn offer(tensors: usize, aliases: usize) -> int {
    if tensors + aliases <= usize::MAX { tensors + aliases } else { usize::MAX as int }
}

/// A requirement is met by the limited count exactly when it is met by the true sum.
///
/// When it is not met, the limited count is the true sum, so a refusal is never wrong and
/// always reports the right number.
pub(super) proof fn lemma_the_limit_never_changes_a_verdict(
    tensors: usize,
    aliases: usize,
    required: usize,
)
    ensures
        required <= offer(tensors, aliases) <==> required <= tensors + aliases,
        required > offer(tensors, aliases) ==> offer(tensors, aliases) == tensors + aliases,
{
}

} // verus!

/// Counts the sources that `tensors` stored tensors and `aliases` index aliases offer.
///
/// Verified: the sum, or `usize::MAX` if the sum is larger. Comparing any required number
/// with this count gives the same answer as comparing it with the true sum.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(offered =>
    ensures
        offered == offer(tensors, aliases),
))]
pub(super) fn offered_sources(tensors: usize, aliases: usize) -> usize {
    tensors.saturating_add(aliases)
}

#[cfg(test)]
#[path = "offer_tests.rs"]
mod tests;
