//! Executable checks of the Verus-verified execution schedule against direct definitions.

use super::*;

/// Every query row is evaluated by exactly one chunk, the one that its index divided by the size names.
#[test]
fn every_row_is_evaluated_exactly_once() {
    for rows in 1..=12usize {
        for size in 1..=13usize {
            let policy = AttentionExecutionPolicy::QueryChunked {
                max_query_tokens: size,
                max_score_elements: 1 << 20,
            };
            let plan = plan_execution(policy, 1, 1, rows, 4).unwrap();
            let ranges = plan.query_ranges().collect::<Vec<_>>();
            assert_eq!(ranges.len(), plan.chunk_count());
            for row in 0..rows {
                let owners = (0..ranges.len())
                    .filter(|&index| ranges[index].contains(&row))
                    .collect::<Vec<_>>();
                assert_eq!(owners, [row / plan.query_chunk_size()], "{plan:?}");
            }
            // The chunks are in order and end with the last row.
            let evaluated = ranges.into_iter().flatten().collect::<Vec<_>>();
            assert_eq!(evaluated, (0..rows).collect::<Vec<_>>());
            assert_eq!(plan.query_range(plan.chunk_count()), None);
            assert_eq!(plan.query_range(usize::MAX), None);
        }
    }
}

/// A plan reports the shape and the limits that it was made for.
#[test]
fn plans_record_their_request() {
    let policy = AttentionExecutionPolicy::QueryChunked {
        max_query_tokens: 4,
        max_score_elements: 30,
    };
    // One row holds 1 * 2 * 5 = 10 elements, so three rows fit the element limit.
    let plan = plan_execution(policy, 1, 2, 7, 5).unwrap();
    assert_eq!(plan.query_sequence(), 7);
    assert_eq!(plan.key_sequence_bound(), 5);
    assert_eq!(plan.query_chunk_size(), 3);
    assert_eq!(plan.chunk_count(), 3);
    assert_eq!(plan.peak_score_elements(), 30);
    assert_eq!(plan.score_element_limit(), Some(30));
    let whole = plan_execution(AttentionExecutionPolicy::Unbounded, 1, 2, 7, 5).unwrap();
    assert_eq!((whole.query_chunk_size(), whole.chunk_count()), (7, 1));
    assert_eq!(whole.peak_score_elements(), 70);
    assert_eq!(whole.score_element_limit(), None);
}

proptest::proptest! {
    /// One call is allowed exactly when its rows and its whole plane respect both limits.
    #[test]
    fn one_call_is_allowed_exactly_within_both_limits(
        batch in 0usize..4,
        heads in 0usize..4,
        rows in 0usize..9,
        keys in 0usize..9,
        max_query_tokens in 0usize..9,
        max_score_elements in 0usize..200,
    ) {
        let policy = AttentionExecutionPolicy::QueryChunked {
            max_query_tokens,
            max_score_elements,
        };
        let row = batch * heads * keys;
        let expected = if max_query_tokens == 0 {
            Err(ChunkPlanError::ZeroMaxQueryTokens)
        } else if max_score_elements == 0 {
            Err(ChunkPlanError::ZeroMaxScoreElements)
        } else if row * rows == 0 {
            Err(ChunkPlanError::EmptyAxis)
        } else if row > max_score_elements {
            Err(ChunkPlanError::RowExceedsLimit { row_elements: row, max_score_elements })
        } else {
            Ok(rows <= max_query_tokens && row * rows <= max_score_elements)
        };
        proptest::prop_assert_eq!(fits_one_call(policy, batch, heads, rows, keys), expected);
        if row * rows > 0 {
            let unbounded = AttentionExecutionPolicy::Unbounded;
            proptest::prop_assert_eq!(fits_one_call(unbounded, batch, heads, rows, keys), Ok(true));
        }
    }

    /// No planned chunk exceeds the row cap that the policy announces, or its element limit.
    #[test]
    fn planned_chunks_respect_the_announced_cap(
        rows in 1usize..40,
        keys in 1usize..9,
        max_query_tokens in 1usize..12,
        max_score_elements in 9usize..90,
    ) {
        let policy = AttentionExecutionPolicy::QueryChunked {
            max_query_tokens,
            max_score_elements,
        };
        proptest::prop_assert_eq!(policy.maximum_query_tokens(rows), rows.min(max_query_tokens));
        proptest::prop_assert_eq!(
            AttentionExecutionPolicy::Unbounded.maximum_query_tokens(rows),
            rows
        );
        let plan = plan_execution(policy, 1, 1, rows, keys).unwrap();
        for range in plan.query_ranges() {
            proptest::prop_assert!(range.len() <= policy.maximum_query_tokens(rows));
            proptest::prop_assert!(range.len() * keys <= max_score_elements);
            // The check of the concrete chunk therefore accepts it.
            proptest::prop_assert_eq!(
                fits_one_call(policy, 1, 1, range.len(), keys),
                Ok(true)
            );
        }
    }
}
