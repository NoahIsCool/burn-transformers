//! Which request computes what in each step, decided from token lists alone.
//!
//! The scheduler owns the queue and one record per row of the decode state.
//! It never touches a tensor: it tells the engine which rows to change
//! ([`Scheduler::next_change`]) and which tokens to compute
//! ([`Scheduler::plan`]), and the engine reports back what was computed and
//! which token was chosen.
//!
//! # Life of a request
//!
//! ```text
//! queued -> prompt -> decoding -> finished
//! ```
//!
//! Requests leave the queue in the order they arrived, as soon as fewer than
//! `slots` requests run and a row is free. A row whose request has ended is
//! free but keeps its contents, because a later prompt may begin with them.
//!
//! # Who computes in a step
//!
//! Every decoding request computes its one next token in every step, and at
//! most `prompt_tokens` prompt tokens are added. The prompts take turns: the
//! one that has gone without tokens for the longest time comes first, gets as
//! many as [`prompt_chunk`] allows, and what is left goes to the next. So
//! neither side starves. A decoding request is never skipped. And a prompt
//! that just received tokens has at most `slots - 1` prompts ahead of it;
//! each step serves at least the first of them, and a served or newly arrived
//! prompt goes behind it, so it advances again within `slots` steps, however
//! many requests arrive.
//!
//! # Reusing prompts
//!
//! The model's state after a token list is a function of that list alone, so
//! a prompt that begins like the contents of another row can start from a
//! copy of that beginning. Four cases:
//!
//! - *The tokens are there now*: the new request copies them, whether the
//!   other row is free or still running.
//! - *They will be there soon*: another request is still computing a prompt
//!   with the same beginning. The new request then follows it: it waits until
//!   the other prompt reaches the shared point, copies, and continues alone.
//!   The leader pauses exactly there ([`cut_point`]), since recurrent states
//!   can only be copied as they are. A request only ever follows an earlier
//!   one, so the earliest prompt never waits and every wait ends.
//! - *They are about to be lost*: a state that forgets (a recurrent layer, or
//!   a sliding window that drops old positions) gives back only its latest
//!   contents. When such a prompt is complete, a free row takes a copy before
//!   the first generated token enters the state.
//! - *They are lost*: a row's contents begin like the prompt, but its state is
//!   past that point. This prompt has to compute the beginning again, but two
//!   prompts that part at one point, such as the end of a system prompt, make
//!   a third one likely. So it pauses there, and a free row takes a copy. The
//!   copy is marked as [`branching`](Row::branching): requests start from it
//!   without taking its row, and it is given up later than other rows.
//!
//! A reused beginning always leaves at least two prompt tokens to compute:
//! one because the next-token scores come from the last prompt token, and one
//! more for the reason given at [`prompt_chunk`]. Contents computed with
//! another [`ModelVariant`] never match.
//!
//! # Rows that run together
//!
//! A new request takes the row whose contents are worth least, and a
//! conversation continues in the row that has it, wherever these rows are. So
//! that one model call can serve all running requests without computing idle
//! rows, running rows then change places with free ones until they are
//! neighbours ([`gather`]). An exchange keeps the contents of both rows, so
//! nothing is lost for reuse. It takes at most one exchange for each request
//! that arrives and one for each that ends.

use core::ops::Range;
use std::collections::VecDeque;

use super::{
    plan::{
        Placement, RowOffer, common_prefix, cut_point, gather, least_valuable, place, plan_calls,
        prompt_chunk,
    },
    request::{ModelVariant, RequestId},
};

/// Fixed sizes and costs of a scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limits {
    /// Rows of the decode state.
    pub(crate) rows: usize,
    /// Requests that run at the same time; at most `rows`.
    pub(crate) slots: usize,
    /// Requests that may wait beyond those that fit in free slots.
    pub(crate) queue: usize,
    /// Prompt tokens computed per step; at least three.
    pub(crate) prompt_tokens: usize,
    /// Shortest beginning worth copying from another row.
    pub(crate) minimum_reuse: usize,
    /// Cost of one model call in units of one computed token.
    pub(crate) call_overhead: usize,
    /// Whether states that contain generated tokens may be reused for prompts.
    pub(crate) reuse_generated: bool,
    /// Whether a row can give back every beginning, however long it has become.
    pub(crate) keeps_every_prefix: bool,
}

/// A token list to compute, and the form of the model that computes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Prompt {
    /// Token IDs.
    pub(crate) tokens: Vec<u32>,
    /// Form of the model.
    pub(crate) variant: ModelVariant,
}

/// Contents and use of one row of the decode state.
#[derive(Debug, Clone)]
struct Row {
    /// Tokens whose state the row holds, oldest first.
    tokens: Vec<u32>,
    /// Form of the model that computed them.
    variant: ModelVariant,
    /// How many leading tokens a new prompt may start from.
    ///
    /// All of them where [`Limits::reuse_generated`] holds, otherwise those
    /// that were computed as part of a prompt.
    trusted: usize,
    /// Whether prompts are known to continue the contents in several ways.
    ///
    /// Only a free row that keeps the state of a paused prompt has this mark.
    branching: bool,
    /// Time of the last use; zero for a row that was never used.
    last_used: u64,
    /// What the row is doing.
    phase: Phase,
}

/// What a row is doing.
#[derive(Debug, Clone)]
enum Phase {
    /// It serves no request.
    Free,
    /// It computes a prompt; the row holds the prompt's first tokens.
    Prompt(
        /// How far it has come.
        PromptPhase,
    ),
    /// It generates.
    Decoding {
        /// The request served.
        request: RequestId,
        /// The chosen token that enters the state next; `None` until chosen.
        next: Option<u32>,
        /// Whether a copy of the finished prompt is still to be considered.
        keep_prompt: bool,
    },
}

/// Progress of one prompt.
#[derive(Debug, Clone)]
struct PromptPhase {
    /// The request served.
    request: RequestId,
    /// The complete prompt.
    prompt: Prompt,
    /// Time since which the prompt has received no tokens.
    served: u64,
    /// The request whose prompt this one waits for, if any.
    follow: Option<Follow>,
    /// Where to pause because an earlier prompt went another way from there.
    branch: Option<usize>,
    /// Number of tokens at which keeping the state was last considered.
    considered: usize,
}

/// A wait for another request's prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Follow {
    /// Row of the other request.
    row: usize,
    /// The other request.
    request: RequestId,
    /// Tokens the other row must hold first.
    tokens: usize,
}

/// How a request starts its prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Start {
    /// From the state another row holds now, or from an empty row.
    Now(
        /// Row to take and tokens to start from.
        Placement,
    ),
    /// From what another request will have computed.
    Later(
        /// Row to take.
        usize,
        /// What it waits for.
        Follow,
    ),
}

/// A change of row contents that the engine must apply before computing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowChange {
    /// Empty the row.
    Clear {
        /// Row to empty.
        row: usize,
    },
    /// Replace a row by the first tokens of a row, possibly of itself.
    Copy {
        /// Row that is read.
        source: usize,
        /// Row that is replaced.
        destination: usize,
        /// Leading tokens to keep.
        tokens: usize,
    },
    /// Exchange the whole contents of two rows.
    Swap(
        /// One row.
        usize,
        /// The other row.
        usize,
    ),
}

/// The work of one step.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct StepPlan {
    /// New tokens of each row.
    pub(crate) tokens: Vec<usize>,
    /// Rows of each model call, ascending and disjoint.
    pub(crate) calls: Vec<Range<usize>>,
}

/// Queue and rows of a serving engine.
#[derive(Debug, Clone)]
pub(crate) struct Scheduler {
    /// Fixed sizes and costs.
    limits: Limits,
    /// One record per row of the decode state.
    rows: Vec<Row>,
    /// Requests without a row, oldest first.
    queue: VecDeque<(RequestId, Prompt)>,
    /// Counts uses of rows and turns of prompts, to order them in time.
    clock: u64,
}

impl Scheduler {
    /// Creates a scheduler over empty rows.
    pub(crate) fn new(limits: Limits) -> Self {
        Self {
            limits,
            rows: vec![Row::empty(); limits.rows],
            queue: VecDeque::new(),
            clock: 0,
        }
    }

    /// Returns the number of requests that have a row.
    pub(crate) fn running(&self) -> usize {
        self.rows.iter().filter(|row| !row.is_free()).count()
    }

    /// Returns the number of requests without a row.
    pub(crate) fn waiting(&self) -> usize {
        self.queue.len()
    }

    /// Returns the request that a row serves.
    pub(crate) fn request(&self, row: usize) -> Option<RequestId> {
        self.rows[row].request()
    }

    /// Returns the tokens whose state a row holds.
    pub(crate) fn tokens(&self, row: usize) -> &[u32] {
        &self.rows[row].tokens
    }

    /// Returns whether a row's request is still reading its prompt.
    pub(crate) fn is_reading_prompt(&self, row: usize) -> bool {
        matches!(self.rows[row].phase, Phase::Prompt(_))
    }

    /// Returns how many tokens every row holds.
    pub(crate) fn lengths(&self) -> impl Iterator<Item = usize> + '_ {
        self.rows.iter().map(|row| row.tokens.len())
    }

    /// Queues a non-empty prompt; `false` if the queue is full.
    ///
    /// Requests that will fit into free slots do not count against the queue
    /// limit, so a limit of zero accepts requests only while a slot is free.
    pub(crate) fn submit(&mut self, request: RequestId, prompt: Prompt) -> bool {
        let free = self.limits.slots - self.running();
        if self.queue.len() >= self.limits.queue.saturating_add(free) {
            return false;
        }
        self.queue.push_back((request, prompt));
        true
    }

    /// Removes a request; `false` if it is unknown.
    ///
    /// A row it had becomes free and keeps what was computed so far.
    pub(crate) fn remove(&mut self, request: RequestId) -> bool {
        if let Some(place) = self.queue.iter().position(|(id, _)| *id == request) {
            self.queue.remove(place);
            return true;
        }
        match self.row_of(request) {
            Some(row) => {
                self.free(row);
                true
            }
            None => false,
        }
    }

    /// Empties the queue and returns the requests that were waiting.
    pub(crate) fn abandon_queue(&mut self) -> Vec<RequestId> {
        self.queue.drain(..).map(|(request, _)| request).collect()
    }

    /// Returns the row that serves `request`.
    pub(crate) fn row_of(&self, request: RequestId) -> Option<usize> {
        self.rows
            .iter()
            .position(|row| row.request() == Some(request))
    }

    /// Ends the request of a row; the contents stay available for reuse.
    pub(crate) fn free(&mut self, row: usize) {
        self.rows[row].phase = Phase::Free;
        self.touch(row);
    }

    /// Ends the request of a row and forgets the row's contents.
    ///
    /// The engine must empty the row of the decode state as well.
    pub(crate) fn forget(&mut self, row: usize) {
        self.rows[row] = Row::empty();
    }

    /// Returns the next change the decode state needs before the step, if any.
    ///
    /// `reusable(row, limit)` must return the largest number of leading
    /// tokens, at most `limit`, that can be copied from `row` of the decode
    /// state as it is now. The engine applies each change before it asks for
    /// the next; when the answer is `None`, every request that can start has
    /// its row and [`plan`](Self::plan) may be called.
    ///
    /// Order: copies of states worth keeping, then rows whose wait has ended,
    /// then new requests, then exchanges that bring the running rows together.
    pub(crate) fn next_change(
        &mut self,
        reusable: impl Fn(usize, usize) -> usize,
    ) -> Option<RowChange> {
        for row in 0..self.rows.len() {
            if let Some(change) = self.keep_state(row) {
                return Some(change);
            }
        }
        for row in 0..self.rows.len() {
            if self.wait_has_ended(row)
                && let Some(change) = self.start_after_wait(row, &reusable)
            {
                return Some(change);
            }
        }
        while self.admissible() > 0 {
            if let Some(change) = self.admit(&reusable) {
                return Some(change);
            }
        }
        let (running, free) = gather(&self.keepsakes())?;
        self.exchange(running, free);
        Some(RowChange::Swap(running, free))
    }

    /// Chooses the tokens and the model calls of the next step.
    pub(crate) fn plan(&mut self) -> StepPlan {
        let mut tokens: Vec<usize> = self
            .rows
            .iter()
            .map(|row| usize::from(matches!(row.phase, Phase::Decoding { next: Some(_), .. })))
            .collect();
        let mut budget = self.limits.prompt_tokens;
        for row in self.prompts_in_turn() {
            let count = prompt_chunk(self.tokens_to_next_pause(row), budget);
            if count == 0 {
                break;
            }
            tokens[row] = count;
            budget -= count;
            self.clock += 1;
            if let Phase::Prompt(phase) = &mut self.rows[row].phase {
                phase.served = self.clock;
            }
        }
        let calls = plan_calls(&tokens, self.limits.call_overhead);
        StepPlan { tokens, calls }
    }

    /// Returns the next `count` tokens a row computes, as planned.
    pub(crate) fn input(&self, row: usize, count: usize) -> &[u32] {
        let row = &self.rows[row];
        match &row.phase {
            Phase::Prompt(phase) => &phase.prompt.tokens[row.tokens.len()..][..count],
            Phase::Decoding { next, .. } => &next.as_slice()[..count],
            Phase::Free => &[],
        }
    }

    /// Records that a row has computed its next `count` tokens.
    ///
    /// Returns whether the request now needs its next token chosen: always
    /// while decoding, and for a prompt once it is complete.
    pub(crate) fn computed(&mut self, row: usize, count: usize) -> bool {
        let row = &mut self.rows[row];
        match &mut row.phase {
            Phase::Prompt(phase) => {
                let done = row.tokens.len();
                row.tokens.extend(&phase.prompt.tokens[done..done + count]);
                row.trusted = row.tokens.len();
                if row.tokens.len() < phase.prompt.tokens.len() {
                    return false;
                }
                row.phase = Phase::Decoding {
                    request: phase.request,
                    next: None,
                    keep_prompt: true,
                };
                true
            }
            Phase::Decoding { next, .. } => {
                row.tokens.extend(next.take());
                if self.limits.reuse_generated {
                    row.trusted = row.tokens.len();
                }
                true
            }
            Phase::Free => false,
        }
    }

    /// Gives a decoding row the token that its request continues with.
    pub(crate) fn continue_with(&mut self, row: usize, token: u32) {
        if let Phase::Decoding { next, .. } = &mut self.rows[row].phase {
            *next = Some(token);
        }
    }

    /// Marks a row as used now.
    fn touch(&mut self, row: usize) {
        self.clock += 1;
        self.rows[row].last_used = self.clock;
    }

    /// Returns how many waiting requests can take a row now.
    fn admissible(&self) -> usize {
        let free_rows = self.rows.iter().filter(|row| row.is_free()).count();
        (self.limits.slots - self.running())
            .min(free_rows)
            .min(self.queue.len())
    }

    /// Returns the rows whose prompt may advance, longest unserved first.
    fn prompts_in_turn(&self) -> Vec<usize> {
        let mut prompts: Vec<(u64, usize)> = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(row, state)| match &state.phase {
                Phase::Prompt(phase) if phase.follow.is_none() => Some((phase.served, row)),
                _ => None,
            })
            .collect();
        prompts.sort_unstable();
        prompts.into_iter().map(|(_, row)| row).collect()
    }

    /// Returns how many tokens a prompt may compute before it must pause.
    fn tokens_to_next_pause(&self, row: usize) -> usize {
        let Phase::Prompt(phase) = &self.rows[row].phase else {
            return 0;
        };
        let done = self.rows[row].tokens.len();
        self.cuts(phase.request)
            .into_iter()
            .find(|&cut| cut > done)
            .unwrap_or(phase.prompt.tokens.len())
            - done
    }

    /// Returns the points at which the prompt of a request pauses, ascending.
    ///
    /// Followers wait at them, or its own [`branch`](PromptPhase::branch) is there.
    fn cuts(&self, request: RequestId) -> Vec<usize> {
        let mut cuts: Vec<usize> = self
            .rows
            .iter()
            .filter_map(|row| match &row.phase {
                Phase::Prompt(phase) if phase.request == request => phase.branch,
                Phase::Prompt(phase) => phase
                    .follow
                    .filter(|follow| follow.request == request)
                    .map(|follow| follow.tokens),
                _ => None,
            })
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
        cuts
    }

    /// Returns whether a row waits for a request that gives it nothing more.
    ///
    /// The wait ends when the leader has computed the shared tokens or has
    /// left its prompt early.
    fn wait_has_ended(&self, row: usize) -> bool {
        let Phase::Prompt(PromptPhase {
            follow: Some(follow),
            ..
        }) = &self.rows[row].phase
        else {
            return false;
        };
        let leader = &self.rows[follow.row];
        let computing = matches!(&leader.phase, Phase::Prompt(phase) if phase.request == follow.request)
            && leader.tokens.len() < follow.tokens;
        !computing
    }

    /// Starts the prompt of a row whose wait has ended from the best state there is.
    fn start_after_wait(
        &mut self,
        row: usize,
        reusable: &impl Fn(usize, usize) -> usize,
    ) -> Option<RowChange> {
        let Phase::Prompt(phase) = &self.rows[row].phase else {
            return None;
        };
        let (request, prompt) = (phase.request, phase.prompt.clone());
        // Requests that follow this one wait at fixed points; starting one
        // token before such a point would create a one-token piece.
        let cuts = self.cuts(request);
        let mut limit = reuse_limit(&prompt);
        let placement = loop {
            let offers = self.offers(&prompt, limit, reusable);
            let placement = place_in(&offers, row, self.limits.minimum_reuse);
            if placement.tokens > 0 && cuts.contains(&(placement.tokens + 1)) {
                limit = placement.tokens - 1;
            } else {
                break placement;
            }
        };
        self.occupy(request, prompt, placement, None)
    }

    /// Copies a state that later prompts may start from to a free row.
    ///
    /// Considered once for each such state, while its own row still has it:
    /// where a prompt pauses, because prompts are known to part there, and at
    /// the end of a prompt, before the first generated token enters the state.
    fn keep_state(&mut self, row: usize) -> Option<RowChange> {
        let tokens = self.rows[row].tokens.len();
        let paused = self.rows[row]
            .request()
            .is_some_and(|request| self.cuts(request).contains(&tokens));
        match &mut self.rows[row].phase {
            Phase::Prompt(phase) if paused && tokens > phase.considered => {
                phase.considered = tokens;
            }
            Phase::Decoding { keep_prompt, .. } if *keep_prompt => *keep_prompt = false,
            _ => return None,
        }
        if self.limits.keeps_every_prefix || tokens < self.limits.minimum_reuse {
            return None;
        }
        let held = &self.rows[row];
        if let Some(copy) = self
            .rows
            .iter()
            .position(|other| other.is_free() && other.holds_all_of(held))
        {
            self.rows[copy].branching |= paused;
            self.touch(copy);
            return None;
        }
        // The end of a prompt is usually continued once, by the next turn of
        // the conversation, so it does not replace a state that several share.
        let mut offers = self.keepsakes();
        for offer in &mut offers {
            offer.free &= paused || !offer.branching;
        }
        // A copy that the next new request would overwrite is not worth making.
        if offers.iter().filter(|offer| offer.free).count() <= self.admissible() {
            return None;
        }
        let destination = least_valuable(&offers, None)?;
        self.rows[destination] = Row {
            phase: Phase::Free,
            branching: paused,
            ..self.rows[row].clone()
        };
        self.touch(destination);
        Some(RowChange::Copy {
            source: row,
            destination,
            tokens,
        })
    }

    /// Gives the oldest waiting request a row.
    ///
    /// Requires `admissible() > 0`. Returns the change of the row's contents,
    /// if one is needed.
    fn admit(&mut self, reusable: &impl Fn(usize, usize) -> usize) -> Option<RowChange> {
        let (request, prompt) = self.queue.pop_front()?;
        let offers = self.offers(&prompt, reuse_limit(&prompt), reusable);
        match self.start(&prompt, &offers)? {
            Start::Now(placement) => self.occupy(request, prompt, placement, None),
            Start::Later(row, follow) => {
                let empty = Placement {
                    row,
                    source: row,
                    tokens: 0,
                };
                self.occupy(request, prompt, empty, Some(follow))
            }
        }
    }

    /// Chooses between starting from what exists and following another prompt.
    ///
    /// Following must save at least `minimum_reuse` tokens more. Among equal
    /// leaders the earliest request is chosen. `None` only without a free row.
    fn start(&self, prompt: &Prompt, offers: &[RowOffer]) -> Option<Start> {
        let now = place(offers, self.limits.minimum_reuse)?;
        let mut best: Option<Follow> = None;
        for (row, state) in self.rows.iter().enumerate() {
            let Phase::Prompt(phase) = &state.phase else {
                continue;
            };
            if phase.prompt.variant != prompt.variant {
                continue;
            }
            let shared = common_prefix(&prompt.tokens[..reuse_limit(prompt)], &phase.prompt.tokens);
            let start = phase
                .follow
                .map_or(state.tokens.len(), |follow| follow.tokens);
            let cuts = self.cuts(phase.request);
            let Some(tokens) = cut_point(shared, start, &cuts, phase.prompt.tokens.len()) else {
                continue;
            };
            let candidate = Follow {
                row,
                request: phase.request,
                tokens,
            };
            if best.is_none_or(|best| {
                (candidate.tokens, best.request) > (best.tokens, candidate.request)
            }) {
                best = Some(candidate);
            }
        }
        let worthwhile = now.tokens + self.limits.minimum_reuse.max(1);
        Some(match best {
            Some(follow) if follow.tokens >= worthwhile => {
                Start::Later(least_valuable(offers, None)?, follow)
            }
            _ => Start::Now(now),
        })
    }

    /// Moves the request of the row `running` to the row `free`, whose contents take its place.
    ///
    /// Requests that wait for the moved one follow it to its new row. None
    /// waits for the free row, because waits that have ended are resolved first.
    fn exchange(&mut self, running: usize, free: usize) {
        self.rows.swap(running, free);
        for row in &mut self.rows {
            if let Phase::Prompt(PromptPhase {
                follow: Some(follow),
                ..
            }) = &mut row.phase
                && follow.row == running
            {
                follow.row = free;
            }
        }
    }

    /// Returns what every row is worth without regard to any prompt.
    fn keepsakes(&self) -> Vec<RowOffer> {
        self.rows
            .iter()
            .map(|row| RowOffer {
                free: row.is_free(),
                held: row.tokens.len(),
                usable: 0,
                branching: row.branching,
                last_used: row.last_used,
            })
            .collect()
    }

    /// Returns what every row offers to a prompt that may reuse `limit` tokens.
    fn offers(
        &self,
        prompt: &Prompt,
        limit: usize,
        reusable: &impl Fn(usize, usize) -> usize,
    ) -> Vec<RowOffer> {
        let mut offers = self.keepsakes();
        for (index, (offer, row)) in offers.iter_mut().zip(&self.rows).enumerate() {
            if row.variant != prompt.variant {
                continue;
            }
            let shared = common_prefix(&prompt.tokens[..limit], row.trusted());
            if shared > 0 {
                offer.usable = reusable(index, shared);
            }
        }
        offers
    }

    /// Returns where a prompt should pause because another one went another way from there.
    ///
    /// Some row's contents must begin like the prompt for at least
    /// `minimum_reuse` tokens more than the prompt can start from, and besides
    /// the prompt's own row there must be a free one to keep the state in.
    /// Rows that keep every prefix never need this.
    fn branch(&self, request: RequestId, prompt: &Prompt, placement: Placement) -> Option<usize> {
        let mut others = self.rows.iter().enumerate();
        if self.limits.keeps_every_prefix
            || !others.any(|(row, state)| row != placement.row && state.is_free())
        {
            return None;
        }
        let beginning = &prompt.tokens[..reuse_limit(prompt)];
        let shared = self
            .rows
            .iter()
            .filter(|row| row.variant == prompt.variant)
            .map(|row| common_prefix(beginning, row.trusted()))
            .max()?;
        let start = placement.tokens;
        let cuts = self.cuts(request);
        cut_point(shared, start, &cuts, prompt.tokens.len())
            .filter(|point| point - start >= self.limits.minimum_reuse.max(1))
    }

    /// Hands a row to a request and returns the change its contents need.
    ///
    /// With `follow`, the request waits first, and the row stays empty.
    fn occupy(
        &mut self,
        request: RequestId,
        prompt: Prompt,
        placement: Placement,
        follow: Option<Follow>,
    ) -> Option<RowChange> {
        let branch = match follow {
            Some(_) => None,
            None => self.branch(request, &prompt, placement),
        };
        let Placement {
            row,
            source,
            tokens,
        } = placement;
        let held = self.rows[row].tokens.len();
        if tokens > 0 && source != row {
            self.touch(source);
        }
        self.touch(row);
        let served = self.clock;
        let state = &mut self.rows[row];
        state.tokens.clear();
        state.tokens.extend(&prompt.tokens[..tokens]);
        state.variant = prompt.variant.clone();
        state.trusted = tokens;
        state.branching = false;
        state.phase = Phase::Prompt(PromptPhase {
            request,
            prompt,
            served,
            follow,
            branch,
            considered: tokens,
        });
        if tokens == 0 {
            (held > 0).then_some(RowChange::Clear { row })
        } else if source == row && held == tokens {
            None
        } else {
            Some(RowChange::Copy {
                source,
                destination: row,
                tokens,
            })
        }
    }
}

impl Row {
    /// Returns a free row that holds nothing.
    fn empty() -> Self {
        Self {
            tokens: Vec::new(),
            variant: ModelVariant::Base,
            trusted: 0,
            branching: false,
            last_used: 0,
            phase: Phase::Free,
        }
    }

    /// Returns the leading tokens whose state a new prompt may start from.
    fn trusted(&self) -> &[u32] {
        &self.tokens[..self.trusted]
    }

    /// Returns whether a prompt may start from all contents of this row, which are those of `other`.
    fn holds_all_of(&self, other: &Self) -> bool {
        self.variant == other.variant
            && self.tokens == other.tokens
            && self.trusted == self.tokens.len()
    }

    /// Returns whether the row serves no request.
    fn is_free(&self) -> bool {
        matches!(self.phase, Phase::Free)
    }

    /// Returns the request the row serves.
    fn request(&self) -> Option<RequestId> {
        match &self.phase {
            Phase::Free => None,
            Phase::Prompt(phase) => Some(phase.request),
            Phase::Decoding { request, .. } => Some(*request),
        }
    }
}

/// Returns how many leading tokens of a prompt may come from another row.
fn reuse_limit(prompt: &Prompt) -> usize {
    prompt.tokens.len().saturating_sub(2)
}

/// Chooses the best source for a request that already has the row `row`.
///
/// The row itself holds nothing, so it is never its own source.
fn place_in(offers: &[RowOffer], row: usize, minimum: usize) -> Placement {
    let mut best = Placement {
        row,
        source: row,
        tokens: 0,
    };
    for (source, offer) in offers.iter().enumerate() {
        if source != row && offer.usable >= minimum.max(1) && offer.usable > best.tokens {
            best.source = source;
            best.tokens = offer.usable;
        }
    }
    best
}

#[cfg(test)]
#[path = "scheduler_tests.rs"]
mod tests;
