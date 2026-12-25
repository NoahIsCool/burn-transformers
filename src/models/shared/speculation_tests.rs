//! Tests for the request rules and the bookkeeping of a speculative cycle.

use proptest::prelude::*;

use super::*;

/// A request that satisfies every rule, for a history of three tokens.
fn valid_request(history: &[u32]) -> CycleRequest<'_> {
    CycleRequest {
        history,
        prompt_length: 2,
        lead: 4,
        vocabulary: 5,
        hidden_shape: [1, 1, 8],
        hidden_size: 8,
        max_drafts: 2,
        staging: 3,
    }
}

/// Lists every rule in the documented order with whether the request breaks it.
fn rules(request: &CycleRequest<'_>) -> [(RequestFault, bool); 6] {
    let required = request.max_drafts as u128 + 1;
    [
        (
            RequestFault::PromptLength,
            request.history.get(..request.prompt_length).is_none(),
        ),
        (
            RequestFault::HistoryToken,
            request
                .history
                .iter()
                .any(|&token| token as usize >= request.vocabulary),
        ),
        (
            RequestFault::LeadToken,
            !(0..request.vocabulary).contains(&(request.lead as usize)),
        ),
        (
            RequestFault::HiddenShape,
            request.hidden_shape != [1, 1, request.hidden_size],
        ),
        (RequestFault::StagingOverflow, required > usize::MAX as u128),
        (
            RequestFault::Staging {
                required: required as usize,
            },
            required > request.staging as u128,
        ),
    ]
}

/// Checks one request against the first broken rule of [`rules`].
fn assert_first_rule(request: &CycleRequest<'_>) {
    let expected = rules(request)
        .into_iter()
        .find_map(|(fault, broken)| broken.then_some(fault))
        .map_or(Ok(request.max_drafts.wrapping_add(1)), Err);
    assert_eq!(staged_tokens(request), expected, "{request:?}");
}

proptest! {
    /// The reported fault is the first broken rule of any small request.
    #[test]
    fn first_request_fault_follows_the_documented_order(
        history in prop::collection::vec(0_u32..5, 0..4),
        prompt_length in 0_usize..5,
        lead in 0_u32..5,
        vocabulary in 0_usize..6,
        hidden_shape in [1_usize..3, 1..3, 7..9],
        max_drafts in prop_oneof![4 => 0_usize..4, 1 => Just(usize::MAX)],
        staging in 0_usize..5,
    ) {
        assert_first_rule(&CycleRequest {
            history: &history,
            prompt_length,
            lead,
            vocabulary,
            hidden_shape,
            hidden_size: 8,
            max_drafts,
            staging,
        });
    }
}

/// Each rule is reported alone, and at its boundary the request passes.
#[test]
fn every_request_rule_is_checked_at_its_boundary() {
    let history = [0, 4, 1];
    let valid = valid_request(&history);
    assert_eq!(staged_tokens(&valid), Ok(3));
    assert_eq!(
        staged_tokens(&CycleRequest {
            prompt_length: 3,
            ..valid
        }),
        Ok(3)
    );
    let faults = [
        (
            CycleRequest {
                prompt_length: 4,
                ..valid
            },
            RequestFault::PromptLength,
        ),
        (
            CycleRequest {
                history: &[0, 1, 5],
                ..valid
            },
            RequestFault::HistoryToken,
        ),
        (CycleRequest { lead: 5, ..valid }, RequestFault::LeadToken),
        (
            CycleRequest {
                hidden_shape: [2, 1, 8],
                ..valid
            },
            RequestFault::HiddenShape,
        ),
        (
            CycleRequest {
                hidden_shape: [1, 2, 8],
                ..valid
            },
            RequestFault::HiddenShape,
        ),
        (
            CycleRequest {
                hidden_shape: [1, 1, 7],
                ..valid
            },
            RequestFault::HiddenShape,
        ),
        (
            CycleRequest {
                max_drafts: usize::MAX,
                staging: usize::MAX,
                ..valid
            },
            RequestFault::StagingOverflow,
        ),
        (
            CycleRequest {
                staging: 2,
                ..valid
            },
            RequestFault::Staging { required: 3 },
        ),
    ];
    for (request, fault) in faults {
        assert_eq!(staged_tokens(&request), Err(fault), "{request:?}");
        assert_first_rule(&request);
    }
}

/// An empty history with an empty prompt is a valid request.
#[test]
fn empty_history_needs_an_empty_prompt() {
    let request = CycleRequest {
        prompt_length: 0,
        ..valid_request(&[])
    };
    assert_eq!(staged_tokens(&request), Ok(3));
    assert_eq!(
        staged_tokens(&CycleRequest {
            prompt_length: 1,
            ..request
        }),
        Err(RequestFault::PromptLength)
    );
}

/// What a cycle publishes, computed directly from all verdicts.
#[derive(Debug, PartialEq, Eq)]
struct Expected {
    /// Emitted tokens.
    token_ids: Vec<u32>,
    /// Accepted drafts.
    accepted: usize,
    /// Whether a bonus followed the last draft.
    all_accepted: bool,
    /// Whether the cycle ended the sequence.
    terminated: bool,
    /// Draft indices whose verdict was needed, in order.
    judged: Vec<usize>,
}

/// Applies the acceptance rule of the module documentation literally.
///
/// `corrections[i]` is `None` if draft `i` is accepted and else the target's
/// replacement.
fn expected_outcome(
    lead: u32,
    drafts: &[u32],
    end_tokens: &[u32],
    corrections: &[Option<u32>],
    bonus: u32,
) -> Expected {
    let rejected = corrections.iter().position(Option::is_some);
    let ended = (0..drafts.len()).find(|&index| {
        end_tokens.contains(&drafts[index]) && rejected.is_none_or(|rejected| index < rejected)
    });
    let accepted = match (ended, rejected) {
        (Some(ended), _) => ended + 1,
        (None, Some(rejected)) => rejected,
        (None, None) => drafts.len(),
    };
    let closing = match (ended, rejected) {
        (Some(_), _) => None,
        (None, Some(rejected)) => corrections[rejected],
        (None, None) => Some(bonus),
    };
    let token_ids = std::iter::once(lead)
        .chain(drafts[..accepted].iter().copied())
        .chain(closing)
        .collect::<Vec<_>>();
    Expected {
        accepted,
        all_accepted: ended.is_none() && rejected.is_none(),
        terminated: end_tokens.contains(token_ids.last().unwrap()),
        judged: (0..drafts.len().min(accepted + usize::from(ended.is_none()))).collect(),
        token_ids,
    }
}

/// Runs one cycle's bookkeeping with verdicts from `judge` and tokens from `bonus`.
fn run(
    lead: u32,
    drafts: &[u32],
    end_tokens: &[u32],
    mut judge: impl FnMut(usize) -> Option<u32>,
    mut bonus: impl FnMut() -> u32,
) -> Option<Settled> {
    let mut verification = begin_verification(lead, drafts, end_tokens);
    loop {
        match verification.step() {
            Step::Judge(index) => match judge(index) {
                None => verification.accept(),
                Some(correction) => verification.close(correction),
            },
            Step::Bonus => verification.close(bonus()),
            Step::Done => return verification.settle(),
        }
    }
}

proptest! {
    /// Any verdicts lead to the documented outcome and only needed ones are requested.
    #[test]
    fn cycle_outcome_matches_the_acceptance_rule(
        lead in 0_u32..6,
        proposals in prop::collection::vec(
            (0_u32..6, prop_oneof![3 => Just(None), 1 => (0_u32..6).prop_map(Some)]),
            1..6,
        ),
        end_tokens in prop::collection::vec(0_u32..6, 0..3),
        bonus in 0_u32..6,
    ) {
        let (drafts, corrections): (Vec<_>, Vec<_>) = proposals.into_iter().unzip();
        let expected = expected_outcome(lead, &drafts, &end_tokens, &corrections, bonus);
        let mut judged = Vec::new();
        let mut bonuses = 0;
        let settled = run(
            lead,
            &drafts,
            &end_tokens,
            |index| {
                judged.push(index);
                corrections[index]
            },
            || {
                bonuses += 1;
                bonus
            },
        )
        .unwrap();

        prop_assert_eq!(bonuses, usize::from(expected.all_accepted));
        prop_assert_eq!(settled.commit.emitted_tokens, settled.token_ids.len());
        let kept = settled.commit.target_cache_tokens;
        prop_assert_eq!(settled.commit.draft_cache_tokens, kept);
        // The caches keep every emitted token but the last, and all of them are staged.
        let staged = std::iter::once(lead).chain(drafts.iter().copied()).collect::<Vec<_>>();
        prop_assert_eq!(&settled.token_ids[..settled.token_ids.len() - 1], &staged[..kept]);
        prop_assert_eq!(
            Expected {
                token_ids: settled.token_ids,
                accepted: settled.accepted,
                all_accepted: settled.all_accepted,
                terminated: settled.terminated,
                judged,
            },
            expected
        );
    }

    /// Greedy cycles with arbitrary drafts emit the one-token-at-a-time sequence
    /// and keep both cache lengths in step with the history.
    #[test]
    fn greedy_cycles_reproduce_ordinary_decoding(
        prompt in prop::collection::vec(0_u32..7, 1..4),
        seed in any::<u64>(),
        max_drafts in 1_usize..5,
        guesses in prop::collection::vec((any::<bool>(), 0_u32..7), 1..40),
    ) {
        // A deterministic target: its choice depends on the whole prefix.
        let next = |prefix: &[u32]| {
            let mixed = prefix.iter().fold(seed, |state, &token| {
                (state ^ u64::from(token)).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(17)
            });
            (mixed % 7) as u32
        };
        let end_tokens = [6];
        let limit = 24;
        let mut reference = prompt.clone();
        while reference.len() < prompt.len() + limit {
            let token = next(&reference);
            reference.push(token);
            if end_tokens.contains(&token) {
                break;
            }
        }

        let mut guesses = guesses.into_iter().cycle();
        let mut history = prompt.clone();
        let mut lead = next(&history);
        let mut stream = vec![lead];
        let (mut target_cache, mut draft_cache) = (history.clone(), history.len() - 1);
        while !end_tokens.contains(&lead) && prompt.len() + stream.len() < reference.len() {
            // Drafts copy the target or guess, and stop after an end token.
            let mut drafts: Vec<u32> = Vec::new();
            while drafts.len() < max_drafts
                && drafts.last().is_none_or(|token| !end_tokens.contains(token))
            {
                let (copy, guess) = guesses.next().unwrap();
                let prefix = [history.as_slice(), &[lead], &drafts].concat();
                drafts.push(if copy { next(&prefix) } else { guess });
            }
            let staged = [&[lead], drafts.as_slice()].concat();
            let choice = |row: usize| next(&[history.as_slice(), &staged[..=row]].concat());
            let settled = run(
                lead,
                &drafts,
                &end_tokens,
                |index| (drafts[index] != choice(index)).then(|| choice(index)),
                || choice(drafts.len()),
            )
            .unwrap();

            target_cache.extend(&staged[..settled.commit.target_cache_tokens]);
            draft_cache += settled.commit.draft_cache_tokens;
            let (last, kept) = settled.token_ids.split_last().unwrap();
            history.extend(kept);
            stream.extend(&settled.token_ids[1..]);
            lead = *last;
            prop_assert_eq!(&target_cache, &history);
            prop_assert_eq!(draft_cache, history.len() - 1);
            prop_assert_eq!(settled.terminated, end_tokens.contains(&lead));
        }
        let decoded = [prompt.as_slice(), &stream].concat();
        let common = decoded.len().min(reference.len());
        prop_assert_eq!(&decoded[..common], &reference[..common]);
        prop_assert!(decoded.len() >= reference.len());
    }

    /// Membership equals the slice search.
    #[test]
    fn listed_tokens_are_found(
        tokens in prop::collection::vec(0_u32..4, 0..4),
        token in 0_u32..4,
    ) {
        prop_assert_eq!(is_listed(&tokens, token), tokens.contains(&token));
    }
}

/// An unfinished verification has no outcome, and neither has a cycle without drafts.
#[test]
fn unfinished_or_empty_cycles_have_no_outcome() {
    let mut verification = begin_verification(1, &[2, 3], &[9]);
    assert_eq!(verification.settle(), None);
    verification.accept();
    assert_eq!(verification.settle(), None);
    verification.accept();
    assert_eq!(verification.step(), Step::Bonus);
    assert_eq!(verification.settle(), None);
    // Accepting without a pending draft changes nothing.
    verification.accept();
    assert_eq!(verification.step(), Step::Bonus);
    verification.close(4);
    assert_eq!(verification.step(), Step::Done);
    // A closed cycle ignores further verdicts and tokens.
    verification.accept();
    verification.close(5);
    assert_eq!(verification.settle().unwrap().token_ids, [1, 2, 3, 4]);

    let mut empty = begin_verification(1, &[], &[]);
    assert_eq!(empty.step(), Step::Bonus);
    empty.close(4);
    assert_eq!(empty.settle(), None);
}

/// An accepted EOS draft is emitted but not kept, whatever follows it.
#[test]
fn accepted_end_of_sequence_is_emitted_but_not_cached() {
    let settled = run(1, &[2, 9, 3], &[9], |_| None, || unreachable!()).unwrap();
    assert_eq!(settled.token_ids, [1, 2, 9]);
    assert_eq!(settled.commit.target_cache_tokens, 2);
    assert_eq!((settled.accepted, settled.all_accepted), (2, false));
    assert!(settled.terminated);
    // The same token as a correction also ends the sequence.
    let settled = run(
        1,
        &[2, 4],
        &[9],
        |i| (i == 1).then_some(9),
        || unreachable!(),
    )
    .unwrap();
    assert_eq!(settled.token_ids, [1, 2, 9]);
    assert_eq!(settled.commit.target_cache_tokens, 2);
    assert_eq!((settled.accepted, settled.all_accepted), (1, false));
    assert!(settled.terminated);
}
