//! Beam bookkeeping against direct definitions, and random searches with replayed caches.

use proptest::prelude::*;

use super::*;
use crate::generation::bookkeeping::frontier_capacity;

/// Shorthand for a continuation.
fn continuation(parent_slot: usize, token_id: u32) -> Continuation {
    Continuation {
        parent_slot,
        token_id,
    }
}

/// Equal scores are ranked in the order of the flattened `[beams, vocabulary]` matrix.
#[test]
fn ties_follow_the_flattened_score_matrix() {
    let vocabulary = 4;
    let all: Vec<Continuation> = (0..3)
        .flat_map(|slot| (0..vocabulary).map(move |token| continuation(slot, token)))
        .collect();
    for (left_index, &left) in all.iter().enumerate() {
        for (right_index, &right) in all.iter().enumerate() {
            assert_eq!(tie_order(left, right), left_index.cmp(&right_index));
        }
    }
}

/// A source stops exactly at the limit, without successors, with a final pool, or by its rule.
#[test]
fn sources_stop_at_the_limit_without_successors_or_by_their_rule() {
    let flags = [false, true];
    let rules = [
        EarlyStopping::Eager,
        EarlyStopping::Heuristic,
        EarlyStopping::Never,
    ];
    for rule in rules {
        for (limit, full) in flags.into_iter().flat_map(|a| flags.map(|b| (a, b))) {
            for (heuristic, last) in flags.into_iter().flat_map(|a| flags.map(|b| (a, b))) {
                for successors in 0..3 {
                    let by_rule = (rule == EarlyStopping::Eager && full)
                        || (rule == EarlyStopping::Heuristic && heuristic);
                    assert_eq!(
                        source_stops(rule, limit, successors, full, heuristic, last),
                        limit || successors == 0 || last || by_rule,
                        "{rule:?} {limit} {successors} {full} {heuristic} {last}"
                    );
                }
            }
        }
    }
}

/// The first broken configuration rule is reported, whatever later rules say.
#[test]
fn the_first_broken_configuration_rule_is_reported() {
    let sound = (
        5_usize,
        3_usize,
        2_usize,
        2_usize,
        None,
        4_u32,
        vec![0_u32, 4],
    );
    let check = |(vocabulary, new, beams, returned, penalty, pad, eos): (
        usize,
        usize,
        usize,
        usize,
        Option<PenaltyFault>,
        u32,
        Vec<u32>,
    )| config_fault(vocabulary, new, beams, returned, penalty, pad, &eos);
    assert_eq!(check(sound.clone()), None);

    // Each step breaks one more rule, from the last one to the first.
    let mut broken = sound;
    broken.6 = vec![4, 7, 5];
    assert_eq!(
        check(broken.clone()),
        Some(ConfigFault::EosOutsideVocabulary { token_id: 7 })
    );
    broken.5 = 5;
    assert_eq!(
        check(broken.clone()),
        Some(ConfigFault::PadOutsideVocabulary)
    );
    #[cfg(target_pointer_width = "64")]
    {
        let mut wide = broken.clone();
        wide.0 = u32::MAX as usize + 1;
        assert_eq!(check(wide.clone()), None, "ids 0..=u32::MAX fit");
        wide.0 += 1;
        assert_eq!(check(wide), Some(ConfigFault::VocabularyExceedsTokenIds));
    }
    for reason in [PenaltyFault::NotFinite, PenaltyFault::NotRepresentable] {
        broken.4 = Some(reason);
        assert_eq!(check(broken.clone()), Some(ConfigFault::Penalty(reason)));
    }
    for returned in [0, 3] {
        broken.3 = returned;
        assert_eq!(check(broken.clone()), Some(ConfigFault::ReturnCount));
    }
    broken.2 = 6;
    assert_eq!(
        check(broken.clone()),
        Some(ConfigFault::BeamsExceedVocabulary)
    );
    broken.2 = 0;
    assert_eq!(check(broken.clone()), Some(ConfigFault::NoBeams));
    broken.1 = 0;
    assert_eq!(check(broken.clone()), Some(ConfigFault::NoNewTokens));
    broken.0 = 0;
    assert_eq!(check(broken), Some(ConfigFault::EmptyVocabulary));
}

/// A cache needs one row per beam and room for the prompt and all but the last new token.
#[test]
fn caches_need_a_row_per_beam_and_room_for_every_fed_back_token() {
    assert_eq!(expanded_rows(2, 3, 6, 11, &[4, 8], 4), Ok(6));
    assert_eq!(
        expanded_rows(2, 3, 6, 10, &[4, 8], 4),
        Err(CacheFault::Capacity {
            longest_prompt: 8,
            required: 11
        })
    );
    assert_eq!(
        expanded_rows(2, 3, 5, 0, &[4, 8], usize::MAX),
        Err(CacheFault::RowCount { expected: 6 }),
        "the row count is checked before the capacity"
    );
    assert_eq!(
        expanded_rows(1, 1, 1, usize::MAX, &[2], usize::MAX),
        Err(CacheFault::CapacityOverflow)
    );
    assert_eq!(
        expanded_rows(usize::MAX, 2, 0, 0, &[], 0),
        Err(CacheFault::RowsOverflow)
    );
    assert_eq!(expanded_rows(1, 2, 2, 0, &[], 1), Ok(2));
}

/// The first misshapen part of an encoder output is reported with its index.
#[test]
fn the_first_misshapen_encoder_part_is_reported() {
    let hidden = [2, 3, 4];
    let good = [2, 1, 3, 3];
    assert_eq!(
        encoder_fault(2, hidden, Some([2, 3]), &[hidden, hidden], &[good, good]),
        None
    );
    for shape in [[1, 3, 4], [2, 0, 4], [2, 3, 0]] {
        assert_eq!(
            encoder_fault(2, shape, Some([9, 9]), &[], &[]),
            Some(EncoderFault::HiddenState)
        );
    }
    for mask in [[1, 3], [2, 2]] {
        assert_eq!(
            encoder_fault(2, hidden, Some(mask), &[[0; 3]], &[]),
            Some(EncoderFault::TokenMask)
        );
    }
    for shape in [[1, 3, 4], [2, 2, 4], [2, 3, 5]] {
        assert_eq!(
            encoder_fault(2, hidden, None, &[hidden, shape, [0; 3]], &[[0; 4]]),
            Some(EncoderFault::CapturedState(1))
        );
    }
    for shape in [[1, 1, 3, 3], [2, 0, 3, 3], [2, 1, 2, 3], [2, 1, 3, 2]] {
        assert_eq!(
            encoder_fault(2, hidden, None, &[], &[good, shape, [0; 4]]),
            Some(EncoderFault::Attention(1))
        );
    }
}

/// A successor without a position is refused only if the request supplies positions.
#[test]
fn successors_need_a_position_only_when_the_request_has_positions() {
    let successor = |position| Successor {
        continuation: continuation(1, 7),
        position,
    };
    let successors = [vec![], vec![successor(Some(4)), successor(None)]];
    assert_eq!(plan_step(2, 9, true, &successors), None);
    let plan = plan_step(2, 9, false, &successors).expect("positions are not needed");
    assert_eq!(plan.parent_indices, [0, 1, 3, 3]);
    assert_eq!(plan.tokens, [9, 9, 7, 7]);
    assert_eq!(plan.valid, [false, false, true, true]);
    assert_eq!(plan.positions, None);
}

/// Ranked, pairwise different continuations of `beams` beams over `vocabulary` tokens.
fn ranked(beams: usize, vocabulary: u32) -> impl Strategy<Value = Vec<Continuation>> {
    let all: Vec<Continuation> = (0..beams)
        .flat_map(|slot| (0..vocabulary).map(move |token| continuation(slot, token)))
        .collect();
    let count = all.len();
    (Just(all).prop_shuffle(), 0..=count).prop_map(|(mut all, length)| {
        all.truncate(length);
        all
    })
}

proptest! {
    /// Finished ranks inside the beam width and the best live ranks are kept, and a full
    /// frontier fills every beam.
    #[test]
    fn full_frontiers_fill_every_beam(
        (beams, continuations) in (1_usize..5).prop_flat_map(|beams| (Just(beams), ranked(beams, 7))),
        eos in prop::collection::vec(0_u32..7, 0..4),
        at_length_limit in any::<bool>(),
    ) {
        let plan = split_ranked(&continuations, &eos, beams, at_length_limit);
        let ends = |rank: &usize| {
            at_length_limit || eos.contains(&continuations[*rank].token_id)
        };
        let finalized: Vec<usize> = (0..continuations.len().min(beams)).filter(ends).collect();
        let live: Vec<usize> = (0..continuations.len()).filter(|rank| !ends(rank)).collect();
        prop_assert_eq!(&plan.finalized, &finalized);
        prop_assert_eq!(&plan.selected, &live[..live.len().min(beams)]);
        for candidate in &continuations {
            prop_assert_eq!(
                is_end_token(candidate.token_id, &eos),
                eos.contains(&candidate.token_id)
            );
        }
        let capacity = frontier_capacity(beams, eos.len()).expect("small");
        if !at_length_limit && continuations.len() >= capacity {
            prop_assert_eq!(plan.selected.len(), beams);
        }
    }

    /// Rows are live exactly if they hold a hypothesis of an unfinished source.
    #[test]
    fn live_rows_belong_to_unfinished_sources(
        beams in 1_usize..5,
        done in prop::collection::vec(any::<bool>(), 0..5),
        flags in prop::collection::vec(any::<bool>(), 25),
    ) {
        let occupied = &flags[..done.len() * beams];
        let rows = live_rows(occupied, &done, beams);
        prop_assert_eq!(rows.len(), occupied.len());
        for (source, &stopped) in done.iter().enumerate() {
            for slot in 0..beams {
                let row = source * beams + slot;
                prop_assert_eq!(rows[row], occupied[row] && !stopped);
            }
        }
    }

    /// Through a random search every live row's cache holds its hypothesis, and idle rows rest.
    ///
    /// `picks` choose, per step and source, which live beams are continued and
    /// by which tokens; a source without a pick has stopped.
    #[test]
    fn cached_rows_hold_their_hypotheses_through_random_searches(
        beams in 1_usize..5,
        sources in 1_usize..4,
        picks in prop::collection::vec(
            prop::collection::vec(prop::collection::vec((any::<usize>(), 0_u32..50), 0..5), 3),
            1..8,
        ),
        has_positions in any::<bool>(),
    ) {
        let rows = sources * beams;
        let pad = 77;
        // As in the search: one empty hypothesis in the first slot of every source.
        let mut hypotheses: Vec<Option<Vec<i64>>> = (0..rows)
            .map(|row| row.is_multiple_of(beams).then(Vec::new))
            .collect();
        let mut cached: Vec<Vec<i64>> = vec![Vec::new(); rows];
        for picks in &picks {
            let mut next = vec![None; rows];
            let mut successors: Vec<Vec<Successor>> = vec![Vec::new(); sources];
            for source in 0..sources {
                let live: Vec<usize> = (0..beams)
                    .filter(|slot| hypotheses[source * beams + slot].is_some())
                    .collect();
                if live.is_empty() {
                    continue;
                }
                for (slot, &(parent, token)) in picks[source].iter().take(beams).enumerate() {
                    let parent_slot = live[parent % live.len()];
                    let parent = hypotheses[source * beams + parent_slot]
                        .as_ref()
                        .expect("the slot is live");
                    let position = i64::try_from(parent.len()).expect("short");
                    successors[source].push(Successor {
                        continuation: continuation(parent_slot, token),
                        position: has_positions.then_some(position),
                    });
                    let mut child = parent.clone();
                    child.push(i64::from(token));
                    next[source * beams + slot] = Some(child);
                }
            }

            let plan = plan_step(beams, pad, has_positions, &successors).expect("positions given");
            prop_assert_eq!(plan.positions.is_some(), has_positions);
            let before = cached.clone();
            for row in 0..rows {
                let parent = plan.parent_indices[row];
                prop_assert_eq!(parent / beams, row / beams, "a row left its source");
                cached[row].clone_from(&before[parent]);
                if plan.valid[row] {
                    if let Some(positions) = &plan.positions {
                        prop_assert_eq!(positions[row], i64::try_from(cached[row].len()).unwrap());
                    }
                    cached[row].push(plan.tokens[row]);
                } else {
                    prop_assert_eq!(&cached[row], &before[row]);
                    prop_assert_eq!(plan.tokens[row], i64::from(pad));
                }
                prop_assert_eq!(plan.valid[row], next[row].is_some());
                if let Some(tokens) = &next[row] {
                    prop_assert_eq!(&cached[row], tokens);
                }
            }
            hypotheses = next;
        }
    }
}
