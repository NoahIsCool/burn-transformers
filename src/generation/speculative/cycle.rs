//! What one speculative cycle publishes: verdicts, the greedy guarantee, and prompt lookup.
//!
//! A cycle starts from the target's own next token, the *lead*. A drafter then
//! proposes `d_1..d_K`, and one target pass over `[lead, d_1, ..., d_K]` yields
//! in row `i` the target's opinion after `lead, d_1..d_i`. Verification goes
//! through the proposals in order, keeps the accepted ones, and ends with one
//! more token of the target: the correction of the first rejected proposal, or
//! the bonus token after the last accepted one. An accepted end-of-sequence
//! token ends the cycle without a further token.
//!
//! # Verified properties
//!
//! `verus/generation.rs` proves for every target, drafter, and outcome that:
//!
//! - a greedy verdict emits the target's own choice whether it accepts or
//!   rejects ([`greedy_verdict`]);
//! - a greedy cycle therefore publishes exactly the tokens that greedy decoding
//!   without a drafter would append, and the tokens that
//!   [`super::speculative_commit`] keeps in the target cache are all of them
//!   but the last (`lemma_greedy_cycles_publish_the_greedy_tokens`);
//! - so a whole generation publishes the text of greedy decoding, however many
//!   cycles it takes and whatever each of them drafts
//!   (`lemma_greedy_generations_publish_the_greedy_tokens`);
//! - [`prompt_lookup_draft`] returns the tokens that followed the earliest
//!   earlier occurrence of the longest repeated ending of the history, and
//!   nothing exactly if no ending in the size range is repeated or the draft
//!   may hold no token.
//!
//! Not proved: that stochastic verification keeps the target distribution. That
//! rule compares floating-point probabilities; the tests of `speculative.rs`
//! check it.

use crate::generation::bookkeeping::prompt_lookup_draft_span;

#[cfg(verus_keep_ghost)]
use crate::generation::bookkeeping::{
    SpeculativeCommit, SpeculativeOutcome, cycle_commit_correct, lookup_hit, lookup_misses,
};
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Outcome of verifying one draft proposal.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The proposal is kept; verification continues with the next one.
    Accepted,
    /// The proposal is discarded and `correction` is emitted in its place.
    Rejected {
        /// Target-chosen replacement token.
        correction: u32,
    },
}

impl Verdict {
    /// Greedy verification: accept exactly when the target chose the same token.
    ///
    /// Either way the emitted token is the target's choice, so greedy
    /// speculative decoding returns the same tokens as greedy decoding.
    #[must_use]
    pub const fn greedy(proposal: u32, target_choice: u32) -> Self {
        greedy_verdict(proposal, target_choice)
    }
}

/// One cycle of a generation.
#[cfg(verus_keep_ghost)]
#[verus_verify]
pub struct Cycle {
    /// What the drafter proposed.
    pub proposals: Seq<u32>,
    /// How verification ended.
    pub outcome: SpeculativeOutcome,
    /// What `speculative_commit` returned for this end.
    pub commit: SpeculativeCommit,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Token that a verdict puts at the position of its proposal.
pub open spec fn emitted_token(proposal: u32, verdict: Verdict) -> u32 {
    match verdict {
        Verdict::Accepted => proposal,
        Verdict::Rejected { correction } => correction,
    }
}

/// The first `count` tokens that greedy decoding appends to `history`.
///
/// `choice` stands for the target model: its first-ranked token after a text.
pub open spec fn greedy_tokens(
    choice: spec_fn(Seq<u32>) -> u32,
    history: Seq<u32>,
    count: nat,
) -> Seq<u32>
    decreases count,
{
    if count == 0 {
        Seq::empty()
    } else {
        let earlier = greedy_tokens(choice, history, (count - 1) as nat);
        earlier.push(choice(history + earlier))
    }
}

/// Number of proposals that a cycle with this outcome accepted.
pub open spec fn accepted_proposals(drafted: int, outcome: SpeculativeOutcome) -> int {
    match outcome {
        SpeculativeOutcome::Rejected { accepted } => accepted as int,
        SpeculativeOutcome::AcceptedEndOfSequence { accepted } => accepted as int,
        SpeculativeOutcome::AllAccepted => drafted,
    }
}

/// The greedy rule accepted the first `accepted` proposals of a cycle.
///
/// Proposal `i` is compared with the target's choice after the lead and all
/// earlier proposals, which is what row `i` of the target's pass has read.
pub open spec fn greedily_accepted(
    choice: spec_fn(Seq<u32>) -> u32,
    history: Seq<u32>,
    proposals: Seq<u32>,
    accepted: int,
) -> bool {
    forall|i: int|
        0 <= i < accepted ==> #[trigger] proposals[i] == choice(
            history + (seq![choice(history)] + proposals.take(i)),
        )
}

/// Tokens that a greedy cycle publishes after `history`.
///
/// These are the lead, the accepted proposals, and, unless one of them ended
/// the sequence, the target's choice after them: the correction of a rejected
/// proposal (its `emitted_token`) or the bonus token.
pub open spec fn published_tokens(
    choice: spec_fn(Seq<u32>) -> u32,
    history: Seq<u32>,
    proposals: Seq<u32>,
    outcome: SpeculativeOutcome,
) -> Seq<u32> {
    let kept = seq![choice(history)] + proposals.take(
        accepted_proposals(proposals.len() as int, outcome),
    );
    match outcome {
        SpeculativeOutcome::AcceptedEndOfSequence { .. } => kept,
        _ => kept.push(choice(history + kept)),
    }
}

/// The lead and the accepted proposals are the next tokens of greedy decoding.
proof fn lemma_accepted_proposals_are_greedy(
    choice: spec_fn(Seq<u32>) -> u32,
    history: Seq<u32>,
    proposals: Seq<u32>,
    accepted: int,
)
    requires
        0 <= accepted <= proposals.len(),
        greedily_accepted(choice, history, proposals, accepted),
    ensures
        seq![choice(history)] + proposals.take(accepted) == greedy_tokens(
            choice,
            history,
            (accepted + 1) as nat,
        ),
    decreases accepted,
{
    let lead = seq![choice(history)];
    if accepted == 0 {
        assert(history + Seq::<u32>::empty() =~= history);
        assert(greedy_tokens(choice, history, 0) =~= Seq::<u32>::empty());
        assert(lead + proposals.take(0) =~= greedy_tokens(choice, history, 1));
    } else {
        let last = accepted - 1;
        lemma_accepted_proposals_are_greedy(choice, history, proposals, last);
        assert(proposals[last] == choice(history + (lead + proposals.take(last))));
        assert(lead + proposals.take(accepted) =~= (lead + proposals.take(last)).push(
            proposals[last],
        ));
    }
}

/// A greedy speculative cycle returns exactly what greedy decoding would have returned.
///
/// This holds for every drafter, so a bad draft only costs time. The tokens
/// that the commit keeps in the target cache are the published ones except the
/// last, which the next cycle feeds first.
pub proof fn lemma_greedy_cycles_publish_the_greedy_tokens(
    choice: spec_fn(Seq<u32>) -> u32,
    history: Seq<u32>,
    proposals: Seq<u32>,
    outcome: SpeculativeOutcome,
    commit: SpeculativeCommit,
)
    requires
        cycle_commit_correct(proposals.len() as int, outcome, commit),
        greedily_accepted(
            choice,
            history,
            proposals,
            accepted_proposals(proposals.len() as int, outcome),
        ),
    ensures
        published_tokens(choice, history, proposals, outcome) == greedy_tokens(
            choice,
            history,
            commit.emitted_tokens as nat,
        ),
        published_tokens(choice, history, proposals, outcome).take(
            commit.target_cache_tokens as int,
        ) == greedy_tokens(choice, history, commit.target_cache_tokens as nat),
        published_tokens(choice, history, proposals, outcome).len()
            == commit.target_cache_tokens + 1,
{
    let accepted = accepted_proposals(proposals.len() as int, outcome);
    let kept = seq![choice(history)] + proposals.take(accepted);
    let published = published_tokens(choice, history, proposals, outcome);
    lemma_accepted_proposals_are_greedy(choice, history, proposals, accepted);
    assert(published == greedy_tokens(choice, history, commit.emitted_tokens as nat));
    // Every greedy continuation extends the shorter one by one token.
    let shorter = greedy_tokens(choice, history, commit.target_cache_tokens as nat);
    assert(published == shorter.push(choice(history + shorter)));
    lemma_greedy_length(choice, history, commit.target_cache_tokens as nat);
    assert(published.take(commit.target_cache_tokens as int) =~= shorter);
}

/// Greedy decoding appends one token per step.
proof fn lemma_greedy_length(
    choice: spec_fn(Seq<u32>) -> u32,
    history: Seq<u32>,
    count: nat,
)
    ensures
        greedy_tokens(choice, history, count).len() == count,
    decreases count,
{
    if count > 0 {
        lemma_greedy_length(choice, history, (count - 1) as nat);
    }
}

/// Greedy decoding can stop after `first` tokens and go on from the longer text.
proof fn lemma_greedy_decoding_resumes(
    choice: spec_fn(Seq<u32>) -> u32,
    history: Seq<u32>,
    first: nat,
    second: nat,
)
    ensures
        greedy_tokens(choice, history, first + second) == greedy_tokens(choice, history, first)
            + greedy_tokens(choice, history + greedy_tokens(choice, history, first), second),
    decreases second,
{
    let start = greedy_tokens(choice, history, first);
    if second == 0 {
        assert(start + Seq::<u32>::empty() =~= start);
    } else {
        let earlier = (second - 1) as nat;
        let rest = greedy_tokens(choice, history + start, earlier);
        lemma_greedy_decoding_resumes(choice, history, first, earlier);
        // Both sides have read the same text, so the target chooses the same token.
        assert(history + (start + rest) =~= (history + start) + rest);
        let token = choice((history + start) + rest);
        assert((start + rest).push(token) =~= start + rest.push(token));
    }
}

/// Tokens that a generation publishes after `prompt`; every cycle reads what was published before.
pub open spec fn generated_tokens(
    choice: spec_fn(Seq<u32>) -> u32,
    prompt: Seq<u32>,
    cycles: Seq<Cycle>,
) -> Seq<u32>
    decreases cycles.len(),
{
    if cycles.len() == 0 {
        Seq::empty()
    } else {
        let earlier = generated_tokens(choice, prompt, cycles.drop_last());
        let Cycle { proposals, outcome, .. } = cycles.last();
        earlier + published_tokens(choice, prompt + earlier, proposals, outcome)
    }
}

/// Every cycle has a correct commit and verified its proposals greedily.
pub open spec fn greedily_verified(
    choice: spec_fn(Seq<u32>) -> u32,
    prompt: Seq<u32>,
    cycles: Seq<Cycle>,
) -> bool
    decreases cycles.len(),
{
    cycles.len() > 0 ==> {
        let earlier = generated_tokens(choice, prompt, cycles.drop_last());
        let Cycle { proposals, outcome, commit } = cycles.last();
        let drafted = proposals.len() as int;
        &&& greedily_verified(choice, prompt, cycles.drop_last())
        &&& cycle_commit_correct(drafted, outcome, commit)
        &&& greedily_accepted(
            choice,
            prompt + earlier,
            proposals,
            accepted_proposals(drafted, outcome),
        )
    }
}

/// A greedy speculative generation publishes the same text as greedy decoding.
///
/// Its length depends on the drafts, its tokens do not: after any number of
/// cycles they are the first tokens that greedy decoding appends to `prompt`.
pub proof fn lemma_greedy_generations_publish_the_greedy_tokens(
    choice: spec_fn(Seq<u32>) -> u32,
    prompt: Seq<u32>,
    cycles: Seq<Cycle>,
)
    requires
        greedily_verified(choice, prompt, cycles),
    ensures
        generated_tokens(choice, prompt, cycles) == greedy_tokens(
            choice,
            prompt,
            generated_tokens(choice, prompt, cycles).len(),
        ),
    decreases cycles.len(),
{
    if cycles.len() > 0 {
        let earlier = generated_tokens(choice, prompt, cycles.drop_last());
        let Cycle { proposals, outcome, commit } = cycles.last();
        let emitted = commit.emitted_tokens as nat;
        lemma_greedy_generations_publish_the_greedy_tokens(choice, prompt, cycles.drop_last());
        lemma_greedy_cycles_publish_the_greedy_tokens(
            choice,
            prompt + earlier,
            proposals,
            outcome,
            commit,
        );
        lemma_greedy_length(choice, prompt + earlier, emitted);
        lemma_greedy_decoding_resumes(choice, prompt, earlier.len(), emitted);
    }
}

} // verus!

/// Compares a proposal with the target's choice for the same position.
///
/// [`Verdict::greedy`] delegates here because Verus cannot attach a contract
/// to an associated function without a `self` receiver. Verified: the verdict
/// emits `target_choice` in both cases and accepts exactly equal tokens.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(verdict =>
    ensures
        emitted_token(proposal, verdict) == target_choice,
        verdict is Accepted <==> proposal == target_choice,
))]
const fn greedy_verdict(proposal: u32, target_choice: u32) -> Verdict {
    if proposal == target_choice {
        Verdict::Accepted
    } else {
        Verdict::Rejected {
            correction: target_choice,
        }
    }
}

/// Proposes draft tokens by prompt lookup, without any draft model.
///
/// Tries n-gram sizes from `max_ngram` down to `min_ngram`: for the first size
/// whose trailing n-gram of `history` occurred earlier, returns up to
/// `max_draft_tokens` tokens that followed the earliest such occurrence
/// (Hugging Face `prompt_lookup_num_tokens`, vLLM's `ngram` method). Returns
/// an empty slice when nothing matches. `max_ngram` may exceed the history:
/// only sizes that fit it are tried, each with one scan of `history`. Accepted
/// drafts must be verified with
/// [`super::SpeculativeVerifier::verify_deterministic`].
///
/// Verified: a nonempty draft is the slice of `history` that `lookup_hit`
/// describes for the largest size with a match, and an empty one means that no
/// size in `max(min_ngram, 1)..=max_ngram` has a match or that
/// `max_draft_tokens` is zero.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(draft =>
    ensures
        ({
            let lowest = if min_ngram == 0 { 1 } else { min_ngram as int };
            let budget = max_draft_tokens as int;
            if draft@.len() == 0 {
                forall|size: int| lowest <= size <= max_ngram
                    ==> #[trigger] lookup_misses(history@, size, budget)
            } else {
                exists|size: int, start: int| {
                    &&& lowest <= size <= max_ngram
                    &&& #[trigger] lookup_hit(history@, size, budget, start, start + draft@.len())
                    &&& draft@ == history@.subrange(start, start + draft@.len())
                    &&& forall|larger: int| size < larger <= max_ngram
                        ==> #[trigger] lookup_misses(history@, larger, budget)
                }
            }
        }),
))]
#[must_use]
pub fn prompt_lookup_draft(
    history: &[u32],
    min_ngram: usize,
    max_ngram: usize,
    max_draft_tokens: usize,
) -> &[u32] {
    match prompt_lookup_draft_span(history, min_ngram, max_ngram, max_draft_tokens) {
        Some((_size, start, end)) => {
            let draft = &history[start..end];
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(lookup_hit(
                    history@,
                    _size as int,
                    max_draft_tokens as int,
                    start as int,
                    start + draft@.len(),
                ));
            }
            draft
        }
        None => &[],
    }
}

#[cfg(test)]
#[path = "cycle_tests.rs"]
mod tests;
