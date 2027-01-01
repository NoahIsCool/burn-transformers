//! Stack-weight tests: exact limits and saturation.

use super::*;

/// The limit itself is accepted and one byte more is not, on either side of a construct.
#[test]
fn the_limit_is_inclusive() {
    assert_eq!(entered(0, STACK_LIMIT), Some(STACK_LIMIT));
    assert_eq!(entered(1, STACK_LIMIT), None);
    assert_eq!(entered(STACK_LIMIT, 0), Some(STACK_LIMIT));
    assert_eq!(entered(STACK_LIMIT + 1, 0), None);
    assert_eq!(entered(usize::MAX, usize::MAX), None);
    let rest = STACK_LIMIT - LINK;
    assert_eq!(joined(0, rest, LINK, 0, BRACKET), Some(STACK_LIMIT));
    assert_eq!(joined(1, rest, LINK, 0, BRACKET), None);
    assert_eq!(joined(0, 0, LINK, rest, LINK), Some(STACK_LIMIT));
    assert_eq!(joined(0, 0, LINK, rest + 1, LINK), None);
    assert_eq!(joined(0, 5, 1, 2, 2), Some(6));
    assert_eq!(joined(0, usize::MAX, 1, 0, 0), None);
}

/// Token weights add up exactly and stop just past the limit instead of overflowing.
#[test]
fn token_weights_saturate_past_the_limit() {
    assert_eq!(total_weight(&[]), 0);
    assert_eq!(
        total_weight(&[BRACKET, LINK, TOKEN]),
        BRACKET + LINK + TOKEN
    );
    assert_eq!(total_weight(&[STACK_LIMIT]), STACK_LIMIT);
    assert_eq!(total_weight(&[STACK_LIMIT, 1]), STACK_LIMIT + 1);
    assert_eq!(total_weight(&[usize::MAX, usize::MAX]), STACK_LIMIT + 1);
}
