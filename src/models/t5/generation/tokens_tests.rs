//! Tests for the conversion of configured token IDs.

use proptest::prelude::*;

use super::*;

/// First host index that is not a `u32` token ID.
const TOO_LARGE: usize = u32::MAX as usize + 1;

/// Generates token IDs on both sides of the `u32` boundary.
fn id() -> impl Strategy<Value = usize> {
    prop_oneof![
        3 => 0_usize..9,
        3 => u32::MAX as usize - 2..=u32::MAX as usize,
        1 => TOO_LARGE..TOO_LARGE + 3,
        1 => Just(usize::MAX),
    ]
}

proptest! {
    /// A list converts like its elements, up to the first that is too large.
    #[test]
    fn lists_convert_like_their_elements(ids in prop::collection::vec(id(), 0..6)) {
        let expected = if ids.is_empty() {
            Err(TokenFault::Empty)
        } else {
            ids.iter()
                .map(|&id| u32::try_from(id).map_err(|_| TokenFault::TooLarge(id)))
                .collect::<Result<Vec<_>, _>>()
        };
        prop_assert_eq!(token_list(&ids), expected);
    }

    /// One token is wanted: the list's length is judged before its content.
    #[test]
    fn single_tokens_need_a_list_of_one(ids in prop::collection::vec(id(), 0..4)) {
        let expected = match ids.as_slice() {
            [] => Err(TokenFault::Empty),
            [id] => u32::try_from(*id).map_err(|_| TokenFault::TooLarge(*id)),
            _ => Err(TokenFault::Several),
        };
        prop_assert_eq!(single_token(&ids), expected);
    }
}

/// `u32::MAX` is a token ID, and the next host index is not.
#[test]
fn the_token_domain_ends_at_u32_max() {
    assert_eq!(single_token(&[TOO_LARGE - 1]), Ok(u32::MAX));
    assert_eq!(
        single_token(&[TOO_LARGE]),
        Err(TokenFault::TooLarge(TOO_LARGE))
    );
    assert_eq!(token_list(&[TOO_LARGE - 1, 0]), Ok(vec![u32::MAX, 0]));
    assert_eq!(
        token_list(&[0, TOO_LARGE, usize::MAX]),
        Err(TokenFault::TooLarge(TOO_LARGE))
    );
}
