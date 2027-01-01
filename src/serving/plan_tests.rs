//! The integer decisions of continuous batching against exhaustive search.
//!
//! Every function has a definition that is easy to state and slow to
//! evaluate. The tests enumerate all small inputs and compare.

use super::*;

/// A chunk is the largest allowed count that does not strand a single token.
#[test]
fn a_prompt_chunk_never_leaves_one_token() {
    for remaining in 0..=30 {
        for limit in 0..=33 {
            let allowed = |count: usize| {
                count <= limit
                    && count <= remaining
                    && remaining - count != 1
                    && (count >= 2 || count == remaining)
            };
            let largest = (0..=remaining).rev().find(|&count| allowed(count));
            assert_eq!(
                prompt_chunk(remaining, limit),
                largest.unwrap_or(0),
                "{remaining} tokens, limit {limit}"
            );
        }
    }
}

/// With a limit of three or more, repeated chunks finish every prompt.
#[test]
fn chunks_of_at_least_three_tokens_always_advance() {
    for limit in 3..=9 {
        for total in 1..=60 {
            let mut done = 0;
            while done < total {
                let count = prompt_chunk(total - done, limit);
                assert!(count > 0, "{done} of {total}, limit {limit}");
                assert!(count >= 2 || total == 1, "{done} of {total}, limit {limit}");
                done += count;
            }
            assert_eq!(done, total);
        }
    }
    // Two tokens at a time cannot finish an odd prompt without a single one.
    assert_eq!(prompt_chunk(3, 2), 0);
}

/// Returns every valid split of the rows into calls, straight from the definition.
fn all_splits(tokens: &[usize], from: usize) -> Vec<Vec<Range<usize>>> {
    let Some(start) = (from..tokens.len()).find(|&row| tokens[row] > 0) else {
        return vec![Vec::new()];
    };
    let mut splits = Vec::new();
    for end in start + 1..=tokens.len() {
        let call = &tokens[start..end];
        let longest = call.iter().copied().max().unwrap();
        let ends_with_work = call[call.len() - 1] > 0;
        if !ends_with_work || (longest > 1 && call.contains(&0)) {
            continue;
        }
        for rest in all_splits(tokens, end) {
            splits.push(core::iter::once(start..end).chain(rest).collect());
        }
    }
    splits
}

/// The cost that the module documentation defines.
fn cost(tokens: &[usize], calls: &[Range<usize>], overhead: usize) -> usize {
    calls
        .iter()
        .map(|call| overhead + call.len() * tokens[call.clone()].iter().copied().max().unwrap())
        .sum()
}

/// Planned calls are valid, of least cost, and as documented among equals.
#[test]
fn planned_calls_are_optimal() {
    /// Tokens that a row may have to compute.
    const LENGTHS: [usize; 5] = [0, 1, 2, 5, 9];
    let mut checked = 0;
    for rows in 0..=5_u32 {
        for code in 0..LENGTHS.len().pow(rows) {
            let tokens: Vec<usize> = (0..rows)
                .map(|row| LENGTHS[code / LENGTHS.len().pow(row) % LENGTHS.len()])
                .collect();
            let splits = all_splits(&tokens, 0);
            for overhead in [0, 1, 4, 16, 1000] {
                let calls = plan_calls(&tokens, overhead);
                assert!(splits.contains(&calls), "{tokens:?}: {calls:?} is invalid");
                let least = splits
                    .iter()
                    .map(|split| cost(&tokens, split, overhead))
                    .min()
                    .unwrap();
                assert_eq!(
                    cost(&tokens, &calls, overhead),
                    least,
                    "{tokens:?} with overhead {overhead}: {calls:?}"
                );
                // Later calls first, the longest last call wins, then the
                // longest one before it, and so on.
                let preferred = splits
                    .iter()
                    .filter(|split| cost(&tokens, split, overhead) == least)
                    .min_by_key(|split| {
                        split
                            .iter()
                            .rev()
                            .map(|call| call.start)
                            .collect::<Vec<_>>()
                    })
                    .unwrap();
                assert_eq!(&calls, preferred, "{tokens:?} with overhead {overhead}");
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 5 * (1 + 5 + 25 + 125 + 625 + 3125));
}

/// Typical steps: what the cost model means in practice.
#[test]
fn calls_separate_prompts_from_single_tokens_when_that_is_cheaper() {
    let calls = |tokens: &[usize], overhead| -> Vec<(usize, usize)> {
        let calls = plan_calls(tokens, overhead);
        calls
            .into_iter()
            .map(|rows| (rows.start, rows.end))
            .collect()
    };
    // Four running requests share one call.
    assert_eq!(calls(&[1, 1, 1, 1], 16), [(0, 4)]);
    // A finished row in between is carried along.
    assert_eq!(calls(&[1, 0, 1, 1], 16), [(0, 4)]);
    // A distant pair is not worth twenty empty rows.
    let mut sparse = [0; 22];
    (sparse[0], sparse[21]) = (1, 1);
    assert_eq!(calls(&sparse, 16), [(0, 1), (21, 22)]);
    // A long prompt runs alone, a short one with the others.
    assert_eq!(calls(&[1, 512, 1, 1], 16), [(0, 1), (1, 2), (2, 4)]);
    assert_eq!(calls(&[1, 4, 1, 1], 16), [(0, 4)]);
    // A row without work can never take part in reading a prompt.
    assert_eq!(calls(&[4, 0, 4], 1000), [(0, 1), (2, 3)]);
    assert!(calls(&[0, 0], 16).is_empty());
    assert!(calls(&[], 16).is_empty());
}

/// A huge overhead cannot overflow the cost.
#[test]
fn planning_saturates_instead_of_overflowing() {
    let calls = plan_calls(&[1, usize::MAX, 3], usize::MAX);
    assert_eq!(calls.first().map(|call| call.start), Some(0));
    assert_eq!(calls.last().map(|call| call.end), Some(3));
}

/// The common prefix stops at the first difference or the shorter end.
#[test]
fn common_prefixes_are_exact() {
    assert_eq!(common_prefix(&[], &[1]), 0);
    assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 3]), 3);
    assert_eq!(common_prefix(&[1, 2, 3], &[1, 2]), 2);
    assert_eq!(common_prefix(&[1, 2, 3], &[1, 5, 3]), 1);
    assert_eq!(common_prefix(&[4, 2], &[1, 2]), 0);
}

/// Calls `check` with every table of up to three rows built from small values.
fn for_all_offers(check: impl Fn(&[RowOffer])) {
    let mut offers = Vec::new();
    // Only free rows can be branching.
    for (free, branching) in [(false, false), (true, false), (true, true)] {
        for held in 0..=3 {
            for usable in 0..=held {
                for last_used in 0..=1 {
                    offers.push(RowOffer {
                        free,
                        held,
                        usable,
                        branching,
                        last_used,
                    });
                }
            }
        }
    }
    check(&[]);
    for &first in &offers {
        check(&[first]);
        for &second in &offers {
            check(&[first, second]);
            for &third in offers.iter().step_by(3) {
                check(&[first, second, third]);
            }
        }
    }
}

/// Placement takes a free row, the best source, and loses as little as possible.
#[test]
fn placements_keep_what_is_worth_keeping() {
    for_all_offers(|offers| {
        let free: Vec<usize> = (0..offers.len()).filter(|&row| offers[row].free).collect();
        for minimum in 0..=3 {
            let Some(placement) = place(offers, minimum) else {
                assert!(free.is_empty(), "{offers:?}");
                continue;
            };
            let Placement {
                row,
                source,
                tokens,
            } = placement;
            let context = format!("{offers:?}, minimum {minimum}: {placement:?}");
            assert!(free.contains(&row), "{context}");
            let best = offers.iter().map(|offer| offer.usable).max().unwrap();
            if best < minimum.max(1) {
                assert_eq!((source, tokens), (row, 0), "{context}");
                assert_eq!(Some(row), least_valuable(offers, None), "{context}");
                continue;
            }
            assert_eq!((tokens, offers[source].usable), (best, best), "{context}");
            let continued = |row: usize| {
                let offer = offers[row];
                offer.free && !offer.branching && offer.usable == best && offer.held == best
            };
            if let Some(exact) = (0..offers.len()).find(|&row| continued(row)) {
                // Nothing is copied when a free row already is the beginning.
                assert_eq!((row, source), (exact, exact), "{context}");
            } else if row == source {
                assert_eq!(free, [row], "{context}: a free row was given up needlessly");
            } else {
                assert_eq!(Some(row), least_valuable(offers, Some(source)), "{context}");
                assert_eq!(
                    source,
                    (0..offers.len())
                        .find(|&row| offers[row].usable == best)
                        .unwrap(),
                    "{context}"
                );
            }
        }
    });
}

/// A request that has a row starts from the best of the others, or from nothing.
#[test]
fn a_placed_request_starts_from_the_best_other_row() {
    for_all_offers(|offers| {
        for row in 0..offers.len() {
            for minimum in 0..=3 {
                let best = (0..offers.len())
                    .filter(|&other| other != row && offers[other].usable >= minimum.max(1))
                    .max_by_key(|&other| (offers[other].usable, core::cmp::Reverse(other)));
                let expected = Placement {
                    row,
                    source: best.unwrap_or(row),
                    tokens: best.map_or(0, |best| offers[best].usable),
                };
                assert_eq!(
                    place_in(offers, row, minimum),
                    expected,
                    "{offers:?}, row {row}, minimum {minimum}"
                );
            }
        }
    });
}

/// Empty rows are given away first, shared beginnings last, and older rows before newer ones.
#[test]
fn the_least_valuable_row_is_empty_or_oldest() {
    for_all_offers(|offers| {
        for except in [None, Some(0), Some(2)] {
            let candidates: Vec<usize> = (0..offers.len())
                .filter(|&row| offers[row].free && Some(row) != except)
                .collect();
            let chosen = least_valuable(offers, except);
            let Some(chosen) = chosen else {
                assert!(candidates.is_empty());
                continue;
            };
            assert!(candidates.contains(&chosen));
            for &other in &candidates {
                let key = |row: usize| {
                    let offer = offers[row];
                    (offer.held > 0, offer.branching, offer.last_used, row)
                };
                assert!(
                    key(chosen) <= key(other),
                    "{offers:?}: {chosen} over {other}"
                );
            }
        }
    });
}

/// Repeated exchanges make the running rows neighbours, with as few exchanges and moved tokens as possible.
#[test]
fn gathering_takes_the_fewest_exchanges() {
    /// Token counts of rows.
    const HELD: [usize; 3] = [0, 1, 5];
    for count in 0..=6_u32 {
        for (free, held) in (0..1_u32 << count)
            .flat_map(|free| (0..3_usize.pow(count)).map(move |held| (free, held)))
        {
            let mut rows: Vec<RowOffer> = (0..count)
                .map(|row| RowOffer {
                    free: free >> row & 1 == 1,
                    held: HELD[held / 3_usize.pow(row) % 3],
                    usable: 0,
                    branching: false,
                    last_used: 0,
                })
                .collect();
            let context = format!("{rows:?}");
            let running = rows.iter().filter(|offer| !offer.free).count();
            // Exchanges, tokens to move, and start of every possible range.
            let (exchanges, tokens, start) = (0..=rows.len() - running)
                .map(|start| {
                    let misplaced: Vec<usize> = (0..rows.len())
                        .filter(|row| (start..start + running).contains(row) == rows[*row].free)
                        .map(|row| rows[row].held)
                        .collect();
                    (misplaced.len() / 2, misplaced.iter().sum::<usize>(), start)
                })
                .min()
                .unwrap();
            let mut taken = (0, 0);
            while let Some((outside, gap)) = gather(&rows) {
                assert!(!rows[outside].free && rows[gap].free, "{context}");
                taken.0 += 1;
                taken.1 += rows[outside].held + rows[gap].held;
                assert!(taken.0 <= exchanges, "{context}");
                rows.swap(outside, gap);
            }
            assert_eq!(taken, (exchanges, tokens), "{context}");
            let gathered = rows.iter().enumerate().all(|(row, offer)| {
                let inside = (start..start + running).contains(&row);
                offer.free != inside
            });
            assert!(gathered, "{context}: {rows:?}");
        }
    }
}

/// A pause is the largest one that creates no single-token piece.
#[test]
fn cut_points_never_create_single_token_pieces() {
    /// Longest prompt. Its cuts are all subsets of `0..=total`, as bit masks.
    const LONGEST: usize = 9;
    for total in 1..=LONGEST {
        for start in 0..total {
            for mask in 0_u32..1 << (total + 1) {
                let cuts: Vec<usize> = (0..=total)
                    .filter(|&cut| cut > start && mask >> cut & 1 == 1)
                    .collect();
                if mask & ((1 << (start + 1)) - 1) != 0 {
                    // Points at or before the start are never cuts.
                    continue;
                }
                for shared in 0..=total + 1 {
                    let allowed = |point: usize| {
                        point == total
                            || cuts.contains(&point)
                            || (point >= start + 2
                                && point + 1 != total
                                && !cuts.contains(&(point + 1))
                                && !cuts.contains(&(point - 1)))
                    };
                    let expected = (start + 1..=shared.min(total))
                        .rev()
                        .find(|&point| allowed(point));
                    assert_eq!(
                        cut_point(shared, start, &cuts, total),
                        expected,
                        "shared {shared}, start {start}, cuts {cuts:?}, total {total}"
                    );
                }
            }
        }
    }
}
