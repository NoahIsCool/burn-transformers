//! Token IDs that a T5 configuration supplies to generation.
//!
//! Configuration files hold a special token as one ID or as a list, in the
//! width of a host index, while generation works with `u32` IDs. Padding needs
//! exactly one token, and the end of a sequence at least one. Both functions
//! convert without loss or name the first reason why they cannot.
//!
//! Verus checks them in place through `verus/t5_gpt.rs` (see
//! `verus/README.md`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Why a configured token list cannot be used.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TokenFault {
    /// The list holds no token.
    Empty,
    /// The list holds more than the one token that is wanted.
    Several,
    /// This token does not fit `u32`.
    TooLarge(
        /// The configured ID.
        usize,
    ),
}

/// Returns the only token of `ids`.
///
/// Proved: the token exactly when the list holds one that fits `u32`;
/// otherwise whether it is empty, holds several, or holds one too large.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(token =>
    ensures
        match token {
            Ok(token) => ids@ == seq![token as usize],
            Err(TokenFault::Empty) => ids.len() == 0,
            Err(TokenFault::Several) => ids.len() > 1,
            Err(TokenFault::TooLarge(id)) => ids@ == seq![id] && id > u32::MAX,
        },
))]
pub(super) fn single_token(ids: &[usize]) -> Result<u32, TokenFault> {
    if ids.is_empty() {
        return Err(TokenFault::Empty);
    }
    if ids.len() > 1 {
        return Err(TokenFault::Several);
    }
    let id = ids[0];
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(ids@ =~= seq![id]);
    }
    if id > u32::MAX as usize {
        return Err(TokenFault::TooLarge(id));
    }
    Ok(id as u32)
}

/// Returns every token of `ids`, which must hold at least one.
///
/// Proved: the same IDs in the same order exactly when the list is not empty
/// and all of them fit `u32`; otherwise that it is empty, or the first ID that
/// is too large.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(tokens =>
    ensures
        match tokens {
            Ok(tokens) => {
                &&& ids.len() > 0
                &&& tokens.len() == ids.len()
                &&& forall|i: int| 0 <= i < ids.len() ==> #[trigger] tokens@[i] == ids@[i]
            },
            Err(TokenFault::Empty) => ids.len() == 0,
            Err(TokenFault::Several) => false,
            Err(TokenFault::TooLarge(id)) => exists|i: int| 0 <= i < ids.len()
                && #[trigger] ids@[i] == id && id > u32::MAX
                && forall|earlier: int| 0 <= earlier < i ==> ids@[earlier] <= u32::MAX,
        },
))]
pub(super) fn token_list(ids: &[usize]) -> Result<Vec<u32>, TokenFault> {
    if ids.is_empty() {
        return Err(TokenFault::Empty);
    }
    let mut tokens: Vec<u32> = Vec::with_capacity(ids.len());
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= ids.len(),
            tokens.len() == index,
            forall|i: int| 0 <= i < index ==> #[trigger] tokens@[i] == ids@[i],
        decreases ids.len() - index,
    ))]
    while index < ids.len() {
        let id = ids[index];
        if id > u32::MAX as usize {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert forall|earlier: int| 0 <= earlier < index implies
                    ids@[earlier] <= u32::MAX by {
                    assert(tokens@[earlier] == ids@[earlier]);
                }
                assert(ids@[index as int] == id);
            }
            return Err(TokenFault::TooLarge(id));
        }
        tokens.push(id as u32);
        index += 1;
    }
    Ok(tokens)
}

#[cfg(test)]
#[path = "tokens_tests.rs"]
/// Token conversions against checked standard conversions.
mod tests;
