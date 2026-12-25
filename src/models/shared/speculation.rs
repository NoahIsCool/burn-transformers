//! Host decisions of one batch-one speculative-decoding cycle.
//!
//! Between cycles the caller holds a *history* of `L` tokens and a *lead*
//! token `y_0` that the target chose after them. The lead is already part of
//! the output stream but in no cache: the target cache holds the history and
//! the draft cache one token less. A cycle
//!
//! 1. checks the caller's request ([`staged_tokens`]);
//! 2. drafts `y_1..y_d`, stopping after an end-of-sequence (EOS) token, and
//!    evaluates the staged tokens `y_0..y_d` in one target pass;
//! 3. judges the drafts in order ([`Verification`]). The first rejected draft
//!    `y_(a+1)` is replaced by the target's token after `y_a`; an accepted EOS
//!    ends the sequence; and if every draft is accepted without one, the
//!    target's token after `y_d` is a bonus;
//! 4. publishes the outcome ([`Verification::settle`]): the emitted tokens and
//!    the prefix of the staged tokens that both caches keep.
//!
//! The caller appends all emitted tokens but the last to its history, and the
//! last one leads the next cycle.
//!
//! This file holds only those decisions, free of Burn, floating point, and
//! crate errors. A family runs its model where [`Verification::step`] asks for
//! a verdict or a bonus token, so no distribution is read and no random number
//! drawn that the outcome does not need.
//!
//! # Verified properties
//!
//! Verus checks every function here in place through `verus/models.rs` (see
//! `verus/README.md`):
//!
//! - [`staged_tokens`] returns the first violated rule in the order prompt
//!   length, history vocabulary, lead vocabulary, hidden-state shape, and
//!   staging capacity, or the `K + 1` tokens that a cycle of up to `K` drafts
//!   stages at most;
//! - a caller that answers every request with [`Verification::accept`] or
//!   [`Verification::close`] is asked about drafts `0, 1, 2, …` in order and
//!   about none twice, never after a rejection or an accepted EOS, and for the
//!   bonus exactly when every draft was accepted without EOS;
//! - the emitted tokens are the lead, the accepted drafts in order, and the
//!   target's token if there is one. All but the last are exactly the staged
//!   tokens that both caches keep: at least the lead, at most all `d + 1`, and
//!   never a final EOS draft. No emitted token after the lead but the last is
//!   EOS;
//! - therefore (`lemma_cycles_chain`) the output stream grows by exactly the
//!   emitted tokens after the lead, so no token is emitted twice or skipped,
//!   and the target cache again holds exactly the caller's next history, the
//!   draft cache one token less;
//! - with greedy verdicts (`lemma_greedy_cycle_is_lossless`) every emitted
//!   token after the lead is the target's choice after all tokens before it,
//!   as when decoding one token at a time.
//!
//! The last point takes for granted that one pass over all staged tokens makes
//! the choices that one pass per token would make. Rounding can break this
//! where two logits almost tie, so it is not proved; the tests of both
//! families compare the two ways of decoding on small models.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

use crate::generation::speculative::{SpeculativeCommit, SpeculativeOutcome, speculative_commit};

/// Caller-supplied facts that decide whether a cycle may start.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CycleRequest<'a> {
    /// Tokens before the lead, prompt first.
    pub(crate) history: &'a [u32],
    /// Number of leading history tokens that form the prompt.
    pub(crate) prompt_length: usize,
    /// Token that the target chose after the history.
    pub(crate) lead: u32,
    /// Exclusive bound of a token ID.
    pub(crate) vocabulary: usize,
    /// Shape of the target's hidden state before the lead.
    pub(crate) hidden_shape: [usize; 3],
    /// Width of the residual stream.
    pub(crate) hidden_size: usize,
    /// Most drafts `K` that one cycle proposes.
    pub(crate) max_drafts: usize,
    /// Tokens that the decode state can stage in one transaction.
    pub(crate) staging: usize,
}

/// The first rule that a [`CycleRequest`] violates.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RequestFault {
    /// The prompt is longer than the history.
    PromptLength,
    /// A history token lies outside the vocabulary.
    HistoryToken,
    /// The lead token lies outside the vocabulary.
    LeadToken,
    /// The hidden state is not `[1, 1, hidden_size]`.
    HiddenShape,
    /// `K + 1` does not fit `usize`.
    StagingOverflow,
    /// The state stages fewer than `K + 1` tokens.
    Staging {
        /// The required `K + 1`.
        required: usize,
    },
}

/// What a cycle's verification needs next.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    /// The verdict on the draft with this zero-based index.
    Judge(
        /// Draft index; its verification distribution is target row `index`.
        usize,
    ),
    /// The target's own token after the last draft.
    Bonus,
    /// Nothing: the outcome is settled.
    Done,
}

/// Verification of one cycle's drafts, advanced one verdict at a time.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Verification<'a> {
    /// Token that starts the cycle.
    lead: u32,
    /// Proposed tokens in order.
    drafts: &'a [u32],
    /// Configured end-of-sequence tokens.
    end_tokens: &'a [u32],
    /// Number of leading drafts accepted so far.
    accepted: usize,
    /// The target's token after the accepted drafts, once it was needed.
    closing: Option<u32>,
}

/// Published outcome of one cycle.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Settled {
    /// Emitted tokens: the lead, the accepted drafts, and the target's token if any.
    pub(crate) token_ids: Vec<u32>,
    /// Number of accepted drafts, including an accepted EOS.
    pub(crate) accepted: usize,
    /// Whether every draft was accepted without EOS, so that a bonus follows.
    pub(crate) all_accepted: bool,
    /// Whether the last emitted token is an EOS token.
    pub(crate) terminated: bool,
    /// Prefix of the staged tokens that the caches keep.
    pub(crate) commit: SpeculativeCommit,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Every token is a valid index below `vocabulary`.
pub open spec fn in_vocabulary(tokens: Seq<u32>, vocabulary: int) -> bool {
    forall|i: int| 0 <= i < tokens.len() ==> #[trigger] tokens[i] < vocabulary
}

/// The first violated rule of a request, in the documented order.
pub(crate) open spec fn first_fault(request: CycleRequest<'_>) -> Option<RequestFault> {
    if request.prompt_length > request.history.len() {
        Some(RequestFault::PromptLength)
    } else if !in_vocabulary(request.history@, request.vocabulary as int) {
        Some(RequestFault::HistoryToken)
    } else if request.lead >= request.vocabulary {
        Some(RequestFault::LeadToken)
    } else if request.hidden_shape@ != seq![1usize, 1usize, request.hidden_size] {
        Some(RequestFault::HiddenShape)
    } else if request.max_drafts + 1 > usize::MAX {
        Some(RequestFault::StagingOverflow)
    } else if request.max_drafts + 1 > request.staging {
        Some(RequestFault::Staging { required: (request.max_drafts + 1) as usize })
    } else {
        None
    }
}

/// `[y_0, y_1, …, y_d]`: the tokens that a cycle appends to the target cache.
pub open spec fn staged(lead: u32, drafts: Seq<u32>) -> Seq<u32> {
    seq![lead] + drafts
}

impl<'a> Verification<'a> {
    /// The cycle's first token.
    pub closed spec fn lead(self) -> u32 {
        self.lead
    }

    /// The proposed tokens in order.
    pub closed spec fn drafts(self) -> Seq<u32> {
        self.drafts@
    }

    /// The configured end-of-sequence tokens.
    pub closed spec fn end_tokens(self) -> Seq<u32> {
        self.end_tokens@
    }

    /// Number of leading drafts accepted so far.
    pub closed spec fn accepted(self) -> usize {
        self.accepted
    }

    /// The target's token after the accepted drafts, once supplied.
    pub closed spec fn closing(self) -> Option<u32> {
        self.closing
    }

    /// The last accepted draft is an end-of-sequence token.
    pub open spec fn ended(self) -> bool {
        self.accepted() > 0 && self.end_tokens().contains(self.drafts()[self.accepted() - 1])
    }

    /// What verification needs next.
    pub(crate) open spec fn next(self) -> Step {
        if self.closing() is Some || self.ended() {
            Step::Done
        } else if self.accepted() < self.drafts().len() {
            Step::Judge(self.accepted())
        } else {
            Step::Bonus
        }
    }

    /// Holds from [`begin_verification`] on: the accepted drafts exist, only the
    /// last of them may be EOS, and nothing follows an accepted EOS.
    pub open spec fn valid(self) -> bool {
        &&& self.accepted() <= self.drafts().len()
        &&& forall|i: int| 0 <= i < self.accepted() - 1
            ==> !self.end_tokens().contains(#[trigger] self.drafts()[i])
        &&& self.closing() is Some ==> !self.ended()
    }

    /// `other` verifies the same cycle.
    pub open spec fn same_cycle(self, other: Verification<'_>) -> bool {
        &&& self.lead() == other.lead()
        &&& self.drafts() == other.drafts()
        &&& self.end_tokens() == other.end_tokens()
    }
}

/// Consecutive cycles continue one output stream and one cache.
///
/// `tokens` and `kept` are the emitted tokens and the kept prefix of a cycle
/// that followed `history` with `lead` and `drafts`; the premises are part of
/// the contract of [`Verification::settle`]. The caller's next history is
/// `history` plus all emitted tokens but the last, which leads the next cycle.
/// Then
///
/// - the output stream (history and lead) grew by exactly the emitted tokens
///   after the lead: none was emitted twice, none skipped;
/// - the next history is what the target cache holds after it staged
///   `y_0..y_d` and kept `kept` of them;
/// - the draft cache, which held one token less than the target cache and
///   also gained `kept`, again holds one token less.
pub proof fn lemma_cycles_chain(
    history: Seq<u32>,
    lead: u32,
    drafts: Seq<u32>,
    tokens: Seq<u32>,
    kept: int,
)
    requires
        1 <= kept <= drafts.len() + 1,
        tokens.len() == kept + 1,
        tokens.subrange(0, kept) == staged(lead, drafts).subrange(0, kept),
    ensures
        ({
            let next_history = history + tokens.drop_last();
            let next_lead = tokens.last();
            &&& next_history.push(next_lead) == history.push(lead) + tokens.subrange(1, kept + 1)
            &&& next_history == (history + staged(lead, drafts)).subrange(
                0,
                history.len() + kept,
            )
            &&& (history.len() - 1) + kept == next_history.len() - 1
        }),
{
    let next_history = history + tokens.drop_last();
    assert(tokens.drop_last() =~= tokens.subrange(0, kept));
    assert(tokens[0] == tokens.subrange(0, kept)[0]);
    assert(staged(lead, drafts).subrange(0, kept)[0] == lead);
    assert(next_history.push(tokens.last()) =~= history.push(lead) + tokens.subrange(1, kept + 1));
    assert(next_history =~= (history + staged(lead, drafts)).subrange(0, history.len() + kept));
}

/// Greedy verification emits what decoding one token at a time emits.
///
/// `next(prefix)` is the target's greedy choice after `prefix`, the same in
/// every pass; target row `i` of a cycle holds the choice after
/// `history, y_0, …, y_i`. A greedy verdict
/// accepts draft `y_(i+1)` exactly if it is that choice and otherwise supplies
/// the choice as the correction, and the bonus is the choice after `y_d`. The
/// premises state this for `accepted` drafts and the target's own token
/// `closing`; the shape of `tokens` is part of the contract of
/// [`Verification::settle`]. Then every emitted token after the lead is the
/// target's choice after all tokens before it.
pub proof fn lemma_greedy_cycle_is_lossless(
    next: spec_fn(Seq<u32>) -> u32,
    history: Seq<u32>,
    lead: u32,
    drafts: Seq<u32>,
    accepted: int,
    closing: Option<u32>,
    tokens: Seq<u32>,
)
    requires
        0 <= accepted <= drafts.len(),
        forall|i: int| 0 <= i < accepted ==> #[trigger] drafts[i]
            == next(history + staged(lead, drafts).subrange(0, i + 1)),
        closing matches Some(token) ==> token
            == next(history + staged(lead, drafts).subrange(0, accepted + 1)),
        tokens == staged(lead, drafts).subrange(0, accepted + 1) + (match closing {
            Some(token) => seq![token],
            None => Seq::empty(),
        }),
    ensures
        forall|i: int| 1 <= i < tokens.len() ==> #[trigger] tokens[i]
            == next(history + tokens.subrange(0, i)),
{
    assert forall|i: int| 1 <= i < tokens.len() implies #[trigger] tokens[i]
        == next(history + tokens.subrange(0, i)) by {
        assert(tokens.subrange(0, i) =~= staged(lead, drafts).subrange(0, i));
        if i <= accepted {
            assert(tokens[i] == drafts[i - 1]);
        }
    }
}

} // verus!

/// Returns whether every token is below `vocabulary`.
///
/// Proved: exactly that.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(valid =>
    ensures
        valid == in_vocabulary(tokens@, vocabulary as int),
))]
fn within_vocabulary(tokens: &[u32], vocabulary: usize) -> bool {
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= tokens.len(),
            in_vocabulary(tokens@.subrange(0, index as int), vocabulary as int),
        decreases tokens.len() - index,
    ))]
    while index < tokens.len() {
        if tokens[index] as usize >= vocabulary {
            return false;
        }
        index += 1;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(tokens@.subrange(0, index as int)
                =~= tokens@.subrange(0, index - 1).push(tokens@[index - 1]));
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(tokens@.subrange(0, index as int) =~= tokens@);
    }
    true
}

/// Returns whether `token` is one of `tokens`, such as the configured EOS tokens.
///
/// Proved: exactly that.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(listed =>
    ensures
        listed == tokens@.contains(token),
))]
pub(crate) fn is_listed(tokens: &[u32], token: u32) -> bool {
    let mut index: usize = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            index <= tokens.len(),
            forall|i: int| 0 <= i < index ==> #[trigger] tokens@[i] != token,
        decreases tokens.len() - index,
    ))]
    while index < tokens.len() {
        if tokens[index] == token {
            return true;
        }
        index += 1;
    }
    false
}

/// Checks a request and returns how many target tokens its cycle stages at most.
///
/// Proved: `Ok(K + 1)` exactly when the prompt is a prefix of the history,
/// every token is in the vocabulary, the hidden state is
/// `[1, 1, hidden_size]`, and the state can stage `K + 1` tokens; otherwise
/// the first violated rule in that order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(staged =>
    ensures
        match staged {
            Ok(staged) => {
                &&& first_fault(*request) is None
                &&& staged == request.max_drafts + 1
                &&& staged <= request.staging
            },
            Err(fault) => first_fault(*request) == Some(fault),
        },
))]
pub(crate) fn staged_tokens(request: &CycleRequest<'_>) -> Result<usize, RequestFault> {
    if request.prompt_length > request.history.len() {
        return Err(RequestFault::PromptLength);
    }
    if !within_vocabulary(request.history, request.vocabulary) {
        return Err(RequestFault::HistoryToken);
    }
    if request.lead as usize >= request.vocabulary {
        return Err(RequestFault::LeadToken);
    }
    let shape = &request.hidden_shape;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert((shape@[0] == 1 && shape@[1] == 1 && shape@[2] == request.hidden_size)
            == (shape@ =~= seq![1usize, 1usize, request.hidden_size]));
    }
    if shape[0] != 1 || shape[1] != 1 || shape[2] != request.hidden_size {
        return Err(RequestFault::HiddenShape);
    }
    let Some(required) = request.max_drafts.checked_add(1) else {
        return Err(RequestFault::StagingOverflow);
    };
    if required > request.staging {
        return Err(RequestFault::Staging { required });
    }
    Ok(required)
}

/// Starts verifying `drafts`, which follow the lead token `lead`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(verification =>
    ensures
        verification.valid(),
        verification.lead() == lead,
        verification.drafts() == drafts@,
        verification.end_tokens() == end_tokens@,
        verification.accepted() == 0,
        verification.closing() is None,
))]
pub(crate) fn begin_verification<'a>(
    lead: u32,
    drafts: &'a [u32],
    end_tokens: &'a [u32],
) -> Verification<'a> {
    Verification {
        lead,
        drafts,
        end_tokens,
        accepted: 0,
        closing: None,
    }
}

impl Verification<'_> {
    /// Returns whether the last accepted draft is an EOS token.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(ended =>
        requires
            self.valid(),
        ensures
            ended == self.ended(),
    ))]
    fn accepted_end(&self) -> bool {
        self.accepted > 0 && is_listed(self.end_tokens, self.drafts[self.accepted - 1])
    }

    /// Returns what verification needs next.
    ///
    /// Proved: the verdict on the first draft without one, unless the target's
    /// token or an accepted EOS already closed the cycle; the bonus token
    /// exactly when every draft was accepted without EOS. A bonus is never
    /// asked for after a final EOS draft, so the target need not evaluate one.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(step =>
        requires
            self.valid(),
        ensures
            step == self.next(),
            step matches Step::Judge(index) ==> index < self.drafts().len(),
            step is Bonus && self.drafts().len() > 0
                ==> !self.end_tokens().contains(self.drafts().last()),
    ))]
    pub(crate) fn step(&self) -> Step {
        if self.closing.is_some() || self.accepted_end() {
            Step::Done
        } else if self.accepted < self.drafts.len() {
            Step::Judge(self.accepted)
        } else {
            Step::Bonus
        }
    }

    /// Accepts the draft that [`Self::step`] asks about.
    ///
    /// Proved: exactly one more draft is accepted; without a pending draft
    /// nothing changes.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            final(self).same_cycle(*old(self)),
            final(self).closing() == old(self).closing(),
            final(self).accepted() == old(self).accepted()
                + if old(self).next() is Judge { 1int } else { 0int },
    ))]
    pub(crate) fn accept(&mut self) {
        if let Step::Judge(index) = self.step() {
            #[cfg(verus_keep_ghost)]
            proof! {
                // A slice has at most `usize::MAX` elements, and `index` names one.
                assert(self.drafts.len() <= usize::MAX);
            }
            self.accepted = index + 1;
        }
    }

    /// Records the target's own token after the accepted drafts.
    ///
    /// It corrects the pending draft, which is thereby rejected, or is the
    /// bonus after the last one. Proved: it is recorded exactly when
    /// [`Self::step`] asks for a verdict or the bonus, and otherwise nothing
    /// changes.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            final(self).same_cycle(*old(self)),
            final(self).accepted() == old(self).accepted(),
            final(self).closing() == if old(self).next() is Done {
                old(self).closing()
            } else {
                Some(token)
            },
    ))]
    pub(crate) fn close(&mut self, token: u32) {
        match self.step() {
            Step::Judge(_) | Step::Bonus => self.closing = Some(token),
            Step::Done => {}
        }
    }

    /// Returns the cycle's outcome once [`Self::step`] is [`Step::Done`].
    ///
    /// Proved, for `a` accepted drafts out of `d`:
    ///
    /// - the emitted tokens are the lead, the `a` accepted drafts, and the
    ///   target's token unless an accepted EOS ended the cycle;
    /// - [`speculative_commit`] keeps all of them but the last in both caches,
    ///   and those are a prefix of the staged tokens `y_0..y_d` that contains
    ///   the lead and never a final EOS draft (whose successor distribution
    ///   the target need not compute);
    /// - an EOS among the tokens after the lead can only be the last one, which
    ///   `terminated` reports.
    ///
    /// `None` means that verification is unfinished, that there was no draft,
    /// or that `d + 2` does not fit `usize`.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(settled =>
        requires
            self.valid(),
        ensures
            match settled {
                Some(settled) => {
                    let kept = settled.commit.target_cache_tokens as int;
                    let tokens = settled.token_ids@;
                    &&& self.next() is Done
                    &&& self.drafts().len() > 0
                    &&& tokens == staged(self.lead(), self.drafts()).subrange(
                        0,
                        self.accepted() + 1,
                    ) + (match self.closing() {
                        Some(token) => seq![token],
                        None => Seq::empty(),
                    })
                    &&& settled.accepted == self.accepted()
                    &&& settled.all_accepted == (self.accepted() == self.drafts().len()
                        && !self.ended())
                    &&& settled.commit.draft_cache_tokens == kept
                    &&& settled.commit.emitted_tokens == tokens.len()
                    &&& tokens.len() == kept + 1
                    &&& 1 <= kept <= self.drafts().len() + 1
                    &&& tokens.subrange(0, kept) == staged(
                        self.lead(),
                        self.drafts(),
                    ).subrange(0, kept)
                    &&& self.end_tokens().contains(self.drafts().last())
                        ==> kept <= self.drafts().len()
                    &&& settled.terminated == self.end_tokens().contains(tokens.last())
                    &&& forall|i: int| 1 <= i < kept
                        ==> !self.end_tokens().contains(#[trigger] tokens[i])
                },
                None => {
                    ||| !(self.next() is Done)
                    ||| self.drafts().len() == 0
                    ||| self.drafts().len() + 2 > usize::MAX
                },
            },
    ))]
    pub(crate) fn settle(&self) -> Option<Settled> {
        let drafted = self.drafts.len();
        let accepted = self.accepted;
        let (outcome, last) = match self.closing {
            Some(token) => {
                if accepted < drafted {
                    (SpeculativeOutcome::Rejected { accepted }, token)
                } else {
                    (SpeculativeOutcome::AllAccepted, token)
                }
            }
            None => {
                if !self.accepted_end() {
                    return None;
                }
                (
                    SpeculativeOutcome::AcceptedEndOfSequence { accepted },
                    self.drafts[accepted - 1],
                )
            }
        };
        let commit = speculative_commit(drafted, outcome)?;
        let mut token_ids: Vec<u32> = Vec::with_capacity(commit.emitted_tokens);
        token_ids.push(self.lead);
        let mut index: usize = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                index <= accepted,
                accepted == self.accepted(),
                accepted <= self.drafts.len(),
                self.drafts@ == self.drafts(),
                token_ids@ == staged(self.lead(), self.drafts()).subrange(0, index + 1),
            decreases accepted - index,
        ))]
        while index < accepted {
            token_ids.push(self.drafts[index]);
            index += 1;
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(token_ids@
                    =~= staged(self.lead(), self.drafts()).subrange(0, index + 1));
            }
        }
        if let Some(token) = self.closing {
            token_ids.push(token);
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            let kept = commit.target_cache_tokens as int;
            let all = staged(self.lead(), self.drafts());
            assert(token_ids@ =~= all.subrange(0, accepted + 1) + (match self.closing() {
                Some(token) => seq![token],
                None => Seq::empty(),
            }));
            assert(token_ids@.subrange(0, kept) =~= all.subrange(0, kept));
            assert(token_ids@.last() == last);
            assert forall|i: int| 1 <= i < kept implies
                !self.end_tokens().contains(#[trigger] token_ids@[i]) by {
                assert(token_ids@[i] == self.drafts()[i - 1]);
            }
        }
        Some(Settled {
            token_ids,
            accepted,
            all_accepted: matches!(outcome, SpeculativeOutcome::AllAccepted),
            terminated: is_listed(self.end_tokens, last),
            commit,
        })
    }
}

#[cfg(test)]
#[path = "speculation_tests.rs"]
/// Request rules and cycle outcomes against direct definitions.
mod tests;
