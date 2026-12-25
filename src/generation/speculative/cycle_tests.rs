//! Greedy speculative cycles against plain greedy decoding, and prompt lookup against a scan.

use proptest::prelude::*;

use super::*;
use crate::generation::bookkeeping::{SpeculativeOutcome, speculative_commit};

/// A stand-in target model: a fixed pseudo-random token below `vocabulary` for every text.
fn choice(text: &[u32], vocabulary: u32) -> u32 {
    let mixed = text.iter().fold(17_u64, |state, &token| {
        (state ^ u64::from(token)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    });
    u32::try_from((mixed >> 33) % u64::from(vocabulary)).expect("below the vocabulary")
}

/// A verdict emits the target's choice in both cases and accepts only equal tokens.
#[test]
fn greedy_verdicts_always_emit_the_target_choice() {
    for (proposal, target) in [(3, 3), (3, 4), (0, u32::MAX), (u32::MAX, u32::MAX)] {
        let verdict = Verdict::greedy(proposal, target);
        let emitted = match verdict {
            Verdict::Accepted => proposal,
            Verdict::Rejected { correction } => correction,
        };
        assert_eq!(emitted, target);
        assert_eq!(verdict == Verdict::Accepted, proposal == target);
    }
}

/// A range without an upper limit ends at once and finds the longest repeated ending.
#[test]
fn prompt_lookup_ranges_may_exceed_the_history() {
    let history = [5, 6, 7, 5, 6];
    assert_eq!(prompt_lookup_draft(&history, 1, usize::MAX, 4), [7, 5, 6]);
    assert!(prompt_lookup_draft(&history, 6, usize::MAX, 4).is_empty());
    assert!(prompt_lookup_draft(&[], 0, usize::MAX, 4).is_empty());
}

proptest! {
    /// Speculative cycles with an arbitrary drafter return the tokens of greedy decoding.
    ///
    /// The loop is the coordinators' one: verify the proposals in order, stop at
    /// the first rejection or accepted end token, and keep what the commit says.
    /// `drafts` holds, per cycle, the proposals and whether each one is replaced
    /// by the right token, so that all outcomes occur.
    #[test]
    fn greedy_cycles_return_the_greedy_continuation(
        prompt in prop::collection::vec(0_u32..4, 1..5),
        vocabulary in 2_u32..6,
        eos in 0_u32..6,
        drafts in prop::collection::vec(
            prop::collection::vec((0_u32..6, any::<bool>()), 1..5),
            1..6,
        ),
    ) {
        let mut text = prompt;
        for draft in &drafts {
            let lead = choice(&text, vocabulary);
            if lead == eos {
                break;
            }
            let mut published = vec![lead];
            let mut outcome = SpeculativeOutcome::AllAccepted;
            for (accepted, &(guess, right)) in draft.iter().enumerate() {
                let read: Vec<u32> = text.iter().chain(&published).copied().collect();
                let target = choice(&read, vocabulary);
                let proposal = if right { target } else { guess };
                match Verdict::greedy(proposal, target) {
                    Verdict::Rejected { correction } => {
                        published.push(correction);
                        outcome = SpeculativeOutcome::Rejected { accepted };
                        break;
                    }
                    Verdict::Accepted => {
                        published.push(proposal);
                        if proposal == eos {
                            outcome = SpeculativeOutcome::AcceptedEndOfSequence {
                                accepted: accepted + 1,
                            };
                            break;
                        }
                    }
                }
            }
            if outcome == SpeculativeOutcome::AllAccepted {
                let read: Vec<u32> = text.iter().chain(&published).copied().collect();
                published.push(choice(&read, vocabulary));
            }
            let commit = speculative_commit(draft.len(), outcome).expect("a possible outcome");
            prop_assert_eq!(commit.emitted_tokens, published.len());
            prop_assert_eq!(commit.target_cache_tokens + 1, published.len());

            let mut greedy = text.clone();
            for _ in 0..published.len() {
                greedy.push(choice(&greedy, vocabulary));
            }
            prop_assert_eq!(&greedy[text.len()..], &published[..]);
            text = greedy;
            if text.last() == Some(&eos) {
                break;
            }
        }
    }

    /// The draft follows the earliest occurrence of the longest repeated ending.
    #[test]
    fn prompt_lookup_matches_a_direct_scan(
        history in prop::collection::vec(0_u32..3, 0..14),
        smallest in 0_usize..4,
        largest in 0_usize..5,
        budget in 0_usize..5,
    ) {
        let length = history.len();
        let expected = (smallest.max(1)..=largest)
            .rev()
            .filter(|&size| size < length)
            .find_map(|size| {
                let ending = &history[length - size..];
                (size..length)
                    .find(|&start| &history[start - size..start] == ending)
                    .map(|start| &history[start..length.min(start + budget)])
            })
            .unwrap_or(&[]);
        prop_assert_eq!(prompt_lookup_draft(&history, smallest, largest, budget), expected);
    }
}
