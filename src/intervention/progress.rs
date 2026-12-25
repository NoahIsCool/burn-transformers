//! The account of a scope: which pass runs, what it owes the actions, and what may be read.
//!
//! A scope is one execution that the registered actions belong to (see `engine.rs`). Its
//! passes must not overlap, each must hand every action what it computes for it, and
//! nothing may be read after a failure. [`Progress`] decides this from plain data, free of
//! Burn types, so that Verus checks these exact bodies through `verus/experiment.rs` (see
//! `verus/README.md`).
//!
//! # Definitions
//!
//! What happens to a scope is a sequence of events, its *history*:
//!
//! ```text
//! Begin        a pass begins
//! Expect(a)    the running pass computes elements that action `a` selects
//! Visit(a)     the running pass has handed action `a` its activation
//! End(ok)      the running pass ends; `ok` tells whether it counts
//! ```
//!
//! `replay` follows a history step by step and tells which ones are possible: a pass begins
//! only while none runs and none has failed, a scope that is no sequence has one pass, and a
//! pass counts only when it has visited all that it was expected to visit. [`Progress`] holds
//! what `replay` finds for the calls made so far.
//!
//! # Verified properties
//!
//! Every function does to a [`Progress`] what its event does to the history, or refuses it
//! exactly when the longer history is impossible. In every possible history:
//!
//! - Passes do not overlap: between two `Begin` lies an `End`
//!   (`lemma_passes_do_not_overlap`).
//! - A pass that counts has served every action: each `Expect(a)` between its `Begin` and its
//!   `End(true)` has a `Visit(a)` between them (`lemma_a_counted_pass_serves_every_action`).
//! - A pass that does not count is the last event (`lemma_a_failure_is_final`).
//! - Where [`Progress::is_complete`] holds, every pass has ended and counts
//!   (`lemma_every_pass_of_a_complete_scope_counts`). The engine finishes captures only
//!   there.
//! - [`Progress::finished`] is the number of passes that count
//!   (`lemma_finished_passes_are_counted`), and [`Progress::was_left_out`] finds the actions
//!   without any `Visit` (`lemma_seen_actions_were_visited`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Why no pass may begin.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// A pass is running, or the only pass of the scope has ended.
    Nested,
    /// An earlier pass failed.
    Failed,
}

/// What the passes of a scope are doing.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    /// No pass is running, and every earlier one counts.
    Ready,
    /// A pass is running.
    Running,
    /// A pass did not count, so the scope has no results.
    Failed,
}

/// What the passes of a scope did for one action.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug)]
struct Attendance {
    /// Whether the latest pass computes elements that the action selects.
    expected: bool,
    /// Whether the latest pass has handed the action its activation.
    visited: bool,
    /// Whether any pass has.
    seen: bool,
}

/// The account of one scope and of the actions that were registered when it opened.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug)]
pub(crate) struct Progress {
    /// Whether the scope holds a sequence of passes instead of a single one.
    sequence: bool,
    /// What the passes are doing.
    stage: Stage,
    /// Number of passes that count.
    finished: usize,
    /// What the passes did for each action, in the order of registration.
    actions: Vec<Attendance>,
}

/// Opens the account of a scope with `actions` registered actions.
///
/// `sequence` tells whether several passes share the scope.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(progress =>
    ensures
        progress.holds_sequence() == sequence,
        progress.registered() == actions,
        progress.follows(Seq::empty()),
))]
pub(crate) fn open_progress(actions: usize, sequence: bool) -> Progress {
    let mut attendances: Vec<Attendance> = Vec::with_capacity(actions);
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            attendances.len() <= actions,
            forall|action: int| 0 <= action < attendances.len() ==> {
                let attendance = #[trigger] attendances@[action];
                !attendance.expected && !attendance.visited && !attendance.seen
            },
        decreases actions - attendances.len(),
    ))]
    while attendances.len() < actions {
        attendances.push(Attendance {
            expected: false,
            visited: false,
            seen: false,
        });
    }
    Progress {
        sequence,
        stage: Stage::Ready,
        finished: 0,
        actions: attendances,
    }
}

impl Progress {
    /// Number of actions that were registered when the scope opened.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(actions =>
        ensures
            actions == self.registered(),
    ))]
    pub(crate) fn actions(&self) -> usize {
        self.actions.len()
    }

    /// Number of passes that count; a running pass has this number, counted from zero.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(finished =>
        ensures
            finished == self.counted(),
    ))]
    pub(crate) fn finished(&self) -> usize {
        self.finished
    }

    /// Whether a pass is running, the only time at which activations may be emitted.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(running =>
        ensures
            running == (self.doing() == Stage::Running),
    ))]
    pub(crate) fn is_running(&self) -> bool {
        matches!(self.stage, Stage::Running)
    }

    /// Whether no pass is running and every earlier one counts, so that results may be read.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(complete =>
        ensures
            complete == (self.doing() == Stage::Ready),
    ))]
    pub(crate) fn is_complete(&self) -> bool {
        matches!(self.stage, Stage::Ready)
    }

    /// Whether passes count and none of them, nor a running one, has visited `action`.
    ///
    /// Points of a fixed source, such as an encoder's, need only one pass that emits them.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(left_out =>
        ensures
            left_out == (self.counted() > 0 && action < self.registered()
                && !self.has_seen(action as int)),
    ))]
    pub(crate) fn was_left_out(&self, action: usize) -> bool {
        self.finished > 0 && action < self.actions.len() && !self.actions[action].seen
    }

    /// Returns why no further pass may begin, or `None` if one may.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(refusal =>
        ensures
            refusal == match self.doing() {
                Stage::Ready => if self.holds_sequence() || self.counted() == 0 {
                    None
                } else {
                    Some(Refusal::Nested)
                },
                Stage::Running => Some(Refusal::Nested),
                Stage::Failed => Some(Refusal::Failed),
            },
    ))]
    pub(crate) fn refusal(&self) -> Option<Refusal> {
        match self.stage {
            Stage::Ready if self.sequence || self.finished == 0 => None,
            Stage::Ready | Stage::Running => Some(Refusal::Nested),
            Stage::Failed => Some(Refusal::Failed),
        }
    }

    /// Begins a pass, or returns why it may not begin and changes nothing.
    ///
    /// The pass is expected to visit no action until [`Self::expect`] says so.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(refusal =>
        ensures
            final(self).holds_sequence() == old(self).holds_sequence(),
            final(self).registered() == old(self).registered(),
            match refusal {
                None => {
                    &&& final(self).doing() == Stage::Running
                    &&& forall|history: Seq<Event>| #[trigger] old(self).follows(history)
                        ==> final(self).follows(history.push(Event::Begin))
                },
                Some(refusal) => {
                    &&& *final(self) == *old(self)
                    &&& refusal == Refusal::Failed <==> old(self).doing() == Stage::Failed
                    &&& forall|history: Seq<Event>| #[trigger] old(self).follows(history)
                        ==> !old(self).allows(history.push(Event::Begin))
                },
            },
    ))]
    pub(crate) fn begin(&mut self) -> Option<Refusal> {
        let refusal = self.refusal();
        if refusal.is_some() {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert forall|history: Seq<Event>| #[trigger] old(self).follows(history)
                    implies !old(self).allows(history.push(Event::Begin)) by {
                    lemma_replay_step(self.sequence, self.actions.len() as int, history, Event::Begin);
                }
            }
            return refusal;
        }
        let mut action = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= action <= self.actions.len(),
                self.actions.len() == old(self).actions.len(),
                self.sequence == old(self).sequence,
                self.stage == old(self).stage,
                self.finished == old(self).finished,
                forall|other: int| 0 <= other < self.actions.len() ==> {
                    &&& (#[trigger] self.actions@[other]).seen == old(self).actions@[other].seen
                    &&& other < action
                        ==> !self.actions@[other].expected && !self.actions@[other].visited
                },
            decreases self.actions.len() - action,
        ))]
        while action < self.actions.len() {
            self.actions[action].expected = false;
            self.actions[action].visited = false;
            action += 1;
        }
        self.stage = Stage::Running;
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|history: Seq<Event>| #[trigger] old(self).follows(history)
                implies self.follows(history.push(Event::Begin)) by {
                lemma_replay_step(self.sequence, self.actions.len() as int, history, Event::Begin);
            }
        }
        None
    }

    /// Notes that the running pass computes elements that `action` selects, so that it must visit it.
    ///
    /// Nothing happens for an unknown action or while no pass is running.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(ensures
        final(self).holds_sequence() == old(self).holds_sequence(),
        final(self).registered() == old(self).registered(),
        final(self).doing() == old(self).doing(),
        if old(self).doing() == Stage::Running && action < old(self).registered() {
            forall|history: Seq<Event>| #[trigger] old(self).follows(history)
                ==> final(self).follows(history.push(Event::Expect(action as int)))
        } else {
            *final(self) == *old(self)
        },
    ))]
    pub(crate) fn expect(&mut self, action: usize) {
        if !self.is_running() || action >= self.actions.len() {
            return;
        }
        self.actions[action].expected = true;
        #[cfg(verus_keep_ghost)]
        proof! {
            let event = Event::Expect(action as int);
            assert forall|history: Seq<Event>| #[trigger] old(self).follows(history)
                implies self.follows(history.push(event)) by {
                lemma_replay_step(self.sequence, self.actions.len() as int, history, event);
            }
        }
    }

    /// Notes that the running pass has handed `action` its activation.
    ///
    /// Nothing happens for an unknown action or while no pass is running.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(ensures
        final(self).holds_sequence() == old(self).holds_sequence(),
        final(self).registered() == old(self).registered(),
        final(self).doing() == old(self).doing(),
        if old(self).doing() == Stage::Running && action < old(self).registered() {
            forall|history: Seq<Event>| #[trigger] old(self).follows(history)
                ==> final(self).follows(history.push(Event::Visit(action as int)))
        } else {
            *final(self) == *old(self)
        },
    ))]
    pub(crate) fn visit(&mut self, action: usize) {
        if !self.is_running() || action >= self.actions.len() {
            return;
        }
        self.actions[action].visited = true;
        self.actions[action].seen = true;
        #[cfg(verus_keep_ghost)]
        proof! {
            let event = Event::Visit(action as int);
            assert forall|history: Seq<Event>| #[trigger] old(self).follows(history)
                implies self.follows(history.push(event)) by {
                lemma_replay_step(self.sequence, self.actions.len() as int, history, event);
            }
        }
    }

    /// Returns the first action that the latest pass was expected to visit and did not.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(missed =>
        ensures
            match missed {
                Some(missed) => {
                    &&& missed < self.registered()
                    &&& self.misses(missed as int)
                    &&& forall|earlier: int| 0 <= earlier < missed ==> !#[trigger] self.misses(earlier)
                },
                None => forall|action: int| 0 <= action < self.registered()
                    ==> !#[trigger] self.misses(action),
            },
    ))]
    pub(crate) fn missed(&self) -> Option<usize> {
        let mut action = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                0 <= action <= self.actions.len(),
                forall|earlier: int| 0 <= earlier < action ==> !#[trigger] self.misses(earlier),
            decreases self.actions.len() - action,
        ))]
        while action < self.actions.len() {
            if self.actions[action].expected && !self.actions[action].visited {
                return Some(action);
            }
            action += 1;
        }
        None
    }

    /// Ends the running pass and returns whether it counts.
    ///
    /// It counts when it `succeeded` and has visited every action that it was expected to
    /// visit. Otherwise the scope has failed. So has one whose pass was never begun.
    #[cfg_attr(verus_keep_ghost, verus_verify)]
    #[cfg_attr(verus_keep_ghost, verus_spec(counts =>
        ensures
            final(self).holds_sequence() == old(self).holds_sequence(),
            final(self).registered() == old(self).registered(),
            counts <==> {
                &&& old(self).doing() == Stage::Running
                &&& succeeded
                &&& forall|action: int| 0 <= action < old(self).registered()
                    ==> !#[trigger] old(self).misses(action)
            },
            final(self).doing() == if counts { Stage::Ready } else { Stage::Failed },
            old(self).doing() == Stage::Running ==> forall|history: Seq<Event>|
                #[trigger] old(self).follows(history)
                    ==> final(self).follows(history.push(Event::End(counts))),
    ))]
    pub(crate) fn end(&mut self, succeeded: bool) -> bool {
        let running = self.is_running();
        let counts = running && succeeded && self.missed().is_none();
        if counts {
            self.stage = Stage::Ready;
            self.finished = self.finished.saturating_add(1);
        } else {
            self.stage = Stage::Failed;
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            if running {
                let event = Event::End(counts);
                let actions = self.actions.len() as int;
                assert forall|history: Seq<Event>| #[trigger] old(self).follows(history)
                    implies self.follows(history.push(event)) by {
                    lemma_replay_step(self.sequence, actions, history, event);
                    let account = replay(self.sequence, actions, history).unwrap();
                    if counts {
                        assert forall|action: int| #[trigger] account.expected.contains(action)
                            implies account.visited.contains(action) by {
                            lemma_accounts_name_actions(self.sequence, actions, history);
                            assert(!old(self).misses(action));
                        }
                    }
                }
            }
        }
        counts
    }
}

#[cfg(verus_keep_ghost)]
verus! {

/// Something that happens to a scope.
pub(crate) enum Event {
    /// A pass begins.
    Begin,
    /// The running pass computes elements that an action selects.
    Expect(
        /// The action's position in the order of registration.
        int,
    ),
    /// The running pass has handed an action its activation.
    Visit(
        /// The action's position in the order of registration.
        int,
    ),
    /// The running pass ends.
    End(
        /// Whether the pass counts.
        bool,
    ),
}

/// What a history leaves behind.
pub(crate) struct Account {
    /// What the passes are doing.
    pub(crate) stage: Stage,
    /// Number of passes that count.
    pub(crate) finished: nat,
    /// Actions that the latest pass was expected to visit.
    pub(crate) expected: Set<int>,
    /// Actions that the latest pass has visited.
    pub(crate) visited: Set<int>,
    /// Actions that any pass has visited.
    pub(crate) seen: Set<int>,
}

}

#[cfg(verus_keep_ghost)]
verus! {

/// The account after one more event, or `None` where the event cannot happen.
pub(crate) open spec fn next(sequence: bool, actions: int, account: Account, event: Event) -> Option<Account> {
    match (account.stage, event) {
        (Stage::Ready, Event::Begin) => if sequence || account.finished == 0 {
            Some(Account {
                stage: Stage::Running,
                expected: Set::empty(),
                visited: Set::empty(),
                ..account
            })
        } else {
            None
        },
        (Stage::Running, Event::Expect(action)) => if 0 <= action < actions {
            Some(Account { expected: account.expected.insert(action), ..account })
        } else {
            None
        },
        (Stage::Running, Event::Visit(action)) => if 0 <= action < actions {
            Some(Account {
                visited: account.visited.insert(action),
                seen: account.seen.insert(action),
                ..account
            })
        } else {
            None
        },
        (Stage::Running, Event::End(counts)) => if !counts {
            Some(Account { stage: Stage::Failed, ..account })
        } else if account.expected.subset_of(account.visited) {
            Some(Account { stage: Stage::Ready, finished: account.finished + 1, ..account })
        } else {
            None
        },
        _ => None,
    }
}

/// The account after a history, or `None` for an impossible one.
pub(crate) open spec fn replay(sequence: bool, actions: int, history: Seq<Event>) -> Option<Account>
    decreases history.len(),
{
    if history.len() == 0 {
        Some(Account {
            stage: Stage::Ready,
            finished: 0,
            expected: Set::empty(),
            visited: Set::empty(),
            seen: Set::empty(),
        })
    } else {
        match replay(sequence, actions, history.drop_last()) {
            Some(account) => next(sequence, actions, account, history.last()),
            None => None,
        }
    }
}

/// Number of passes that count in a history.
pub(crate) open spec fn counted_passes(history: Seq<Event>) -> nat
    decreases history.len(),
{
    if history.len() == 0 {
        0
    } else {
        counted_passes(history.drop_last()) + if history.last() == Event::End(true) { 1nat } else { 0nat }
    }
}

impl Progress {
    /// Whether several passes share the scope.
    pub(crate) closed spec fn holds_sequence(&self) -> bool {
        self.sequence
    }

    /// Number of actions that were registered when the scope opened.
    pub(crate) closed spec fn registered(&self) -> nat {
        self.actions@.len()
    }

    /// What the passes are doing.
    pub(crate) closed spec fn doing(&self) -> Stage {
        self.stage
    }

    /// Number of passes that count, as far as the machine integer reaches.
    pub(crate) closed spec fn counted(&self) -> usize {
        self.finished
    }

    /// Whether any pass has visited the action.
    pub(crate) closed spec fn has_seen(&self, action: int) -> bool {
        self.actions@[action].seen
    }

    /// Whether the latest pass was expected to visit the action and did not.
    pub(crate) closed spec fn misses(&self, action: int) -> bool {
        self.actions@[action].expected && !self.actions@[action].visited
    }

    /// Whether the fields hold what an account says.
    closed spec fn agrees(&self, account: Account) -> bool {
        &&& self.stage == account.stage
        &&& self.finished == if account.finished <= usize::MAX { account.finished as int } else { usize::MAX as int }
        &&& forall|action: int| 0 <= action < self.actions@.len() ==> {
            &&& (#[trigger] self.actions@[action]).expected == account.expected.contains(action)
            &&& self.actions@[action].visited == account.visited.contains(action)
            &&& self.actions@[action].seen == account.seen.contains(action)
        }
    }

    /// Whether this is the state of a scope after `history`.
    pub(crate) closed spec fn follows(&self, history: Seq<Event>) -> bool {
        match replay(self.sequence, self.actions@.len() as int, history) {
            Some(account) => self.agrees(account),
            None => false,
        }
    }

    /// Whether a scope of this kind can have such a history.
    pub(crate) closed spec fn allows(&self, history: Seq<Event>) -> bool {
        replay(self.sequence, self.actions@.len() as int, history) is Some
    }
}

/// One more event continues the account of the events before it.
proof fn lemma_replay_step(sequence: bool, actions: int, history: Seq<Event>, event: Event)
    ensures
        replay(sequence, actions, history.push(event)) == match replay(sequence, actions, history) {
            Some(account) => next(sequence, actions, account, event),
            None => None,
        },
{
    assert(history.push(event).drop_last() =~= history);
}

/// An account names only actions of its scope.
proof fn lemma_accounts_name_actions(sequence: bool, actions: int, history: Seq<Event>)
    ensures
        replay(sequence, actions, history) matches Some(account) ==> {
            &&& forall|action: int| #[trigger] account.expected.contains(action) ==> 0 <= action < actions
            &&& forall|action: int| #[trigger] account.visited.contains(action) ==> 0 <= action < actions
        },
    decreases history.len(),
{
    if history.len() > 0 {
        lemma_accounts_name_actions(sequence, actions, history.drop_last());
    }
}

/// The beginning of a possible history is possible, and its next event continues it.
proof fn lemma_beginnings_are_possible(sequence: bool, actions: int, history: Seq<Event>, length: int)
    requires
        replay(sequence, actions, history) is Some,
        0 <= length <= history.len(),
    ensures
        replay(sequence, actions, history.take(length)) is Some,
        length < history.len() ==> replay(sequence, actions, history.take(length + 1)) == next(
            sequence,
            actions,
            replay(sequence, actions, history.take(length)).unwrap(),
            history[length],
        ),
    decreases history.len() - length,
{
    if length == history.len() {
        assert(history.take(length) =~= history);
    } else {
        lemma_beginnings_are_possible(sequence, actions, history, length + 1);
        assert(history.take(length + 1) =~= history.take(length).push(history[length]));
        lemma_replay_step(sequence, actions, history.take(length), history[length]);
    }
}

/// Until its end a pass is running, and its account names what it expected and visited so far.
proof fn lemma_a_pass_runs_until_its_end(sequence: bool, actions: int, history: Seq<Event>, begin: int, now: int)
    requires
        replay(sequence, actions, history) is Some,
        0 <= begin < now <= history.len(),
        history[begin] == Event::Begin,
        forall|event: int| begin < event < now ==> !(#[trigger] history[event] is End),
    ensures
        replay(sequence, actions, history.take(now)) matches Some(account) && {
            &&& account.stage == Stage::Running
            &&& forall|action: int| #[trigger] account.expected.contains(action)
                <==> exists|event: int| begin < event < now && #[trigger] history[event] == Event::Expect(action)
            &&& forall|action: int| #[trigger] account.visited.contains(action)
                <==> exists|event: int| begin < event < now && #[trigger] history[event] == Event::Visit(action)
        },
    decreases now - begin,
{
    lemma_beginnings_are_possible(sequence, actions, history, now - 1);
    lemma_beginnings_are_possible(sequence, actions, history, now);
    if now > begin + 1 {
        lemma_a_pass_runs_until_its_end(sequence, actions, history, begin, now - 1);
        let before = replay(sequence, actions, history.take(now - 1)).unwrap();
        let account = replay(sequence, actions, history.take(now)).unwrap();
        let latest = history[now - 1];
        assert forall|action: int| #[trigger] account.expected.contains(action)
            <==> exists|event: int| begin < event < now && #[trigger] history[event] == Event::Expect(action) by {
            if before.expected.contains(action) {
                let event = choose|event: int| begin < event < now - 1 && #[trigger] history[event] == Event::Expect(action);
                assert(history[event] == Event::Expect(action));
            }
            if latest == Event::Expect(action) {
                assert(history[now - 1] == Event::Expect(action));
            }
        }
        assert forall|action: int| #[trigger] account.visited.contains(action)
            <==> exists|event: int| begin < event < now && #[trigger] history[event] == Event::Visit(action) by {
            if before.visited.contains(action) {
                let event = choose|event: int| begin < event < now - 1 && #[trigger] history[event] == Event::Visit(action);
                assert(history[event] == Event::Visit(action));
            }
            if latest == Event::Visit(action) {
                assert(history[now - 1] == Event::Visit(action));
            }
        }
    }
}

/// Between the beginnings of two passes lies an end.
pub(crate) proof fn lemma_passes_do_not_overlap(sequence: bool, actions: int, history: Seq<Event>, first: int, second: int)
    requires
        replay(sequence, actions, history) is Some,
        0 <= first < second < history.len(),
        history[first] == Event::Begin,
        history[second] == Event::Begin,
    ensures
        exists|end: int| first < end < second && #[trigger] history[end] is End,
{
    if forall|event: int| first < event < second ==> !(#[trigger] history[event] is End) {
        lemma_a_pass_runs_until_its_end(sequence, actions, history, first, second);
        lemma_beginnings_are_possible(sequence, actions, history, second);
        lemma_beginnings_are_possible(sequence, actions, history, second + 1);
    }
}

/// A pass that counts has visited every action that it was expected to visit.
pub(crate) proof fn lemma_a_counted_pass_serves_every_action(
    sequence: bool,
    actions: int,
    history: Seq<Event>,
    begin: int,
    expected: int,
    end: int,
    action: int,
)
    requires
        replay(sequence, actions, history) is Some,
        0 <= begin < expected < end < history.len(),
        history[begin] == Event::Begin,
        history[expected] == Event::Expect(action),
        history[end] == Event::End(true),
        forall|event: int| begin < event < end ==> !(#[trigger] history[event] is End),
    ensures
        exists|visit: int| begin < visit < end && #[trigger] history[visit] == Event::Visit(action),
{
    lemma_a_pass_runs_until_its_end(sequence, actions, history, begin, end);
    lemma_beginnings_are_possible(sequence, actions, history, end);
    lemma_beginnings_are_possible(sequence, actions, history, end + 1);
    let account = replay(sequence, actions, history.take(end)).unwrap();
    assert(account.expected.contains(action));
    assert(account.visited.contains(action));
}

/// Nothing follows a pass that does not count.
pub(crate) proof fn lemma_a_failure_is_final(sequence: bool, actions: int, history: Seq<Event>, end: int)
    requires
        replay(sequence, actions, history) is Some,
        0 <= end < history.len(),
        history[end] == Event::End(false),
    ensures
        end == history.len() - 1,
        replay(sequence, actions, history).unwrap().stage == Stage::Failed,
{
    lemma_beginnings_are_possible(sequence, actions, history, end);
    lemma_beginnings_are_possible(sequence, actions, history, end + 1);
    if end + 1 < history.len() {
        lemma_beginnings_are_possible(sequence, actions, history, end + 2);
    }
    assert(history.take(history.len() as int) =~= history);
}

/// Where a scope is complete, every pass that began has ended and counts.
pub(crate) proof fn lemma_every_pass_of_a_complete_scope_counts(
    sequence: bool,
    actions: int,
    history: Seq<Event>,
    begin: int,
)
    requires
        replay(sequence, actions, history) matches Some(account) && account.stage == Stage::Ready,
        0 <= begin < history.len(),
        history[begin] == Event::Begin,
    ensures
        exists|end: int| begin < end < history.len() && #[trigger] history[end] == Event::End(true),
{
    let length = history.len() as int;
    assert(history.take(length) =~= history);
    if forall|event: int| begin < event < length ==> !(#[trigger] history[event] is End) {
        lemma_a_pass_runs_until_its_end(sequence, actions, history, begin, length);
    } else {
        let end = choose|event: int| begin < event < length && #[trigger] history[event] is End;
        if history[end] == Event::End(false) {
            lemma_a_failure_is_final(sequence, actions, history, end);
        }
        assert(history[end] == Event::End(true));
    }
}

/// An account counts the passes that count.
pub(crate) proof fn lemma_finished_passes_are_counted(sequence: bool, actions: int, history: Seq<Event>)
    ensures
        replay(sequence, actions, history) matches Some(account) ==> account.finished == counted_passes(history),
    decreases history.len(),
{
    if history.len() > 0 {
        lemma_finished_passes_are_counted(sequence, actions, history.drop_last());
    }
}

/// An action was seen exactly if some pass visited it.
pub(crate) proof fn lemma_seen_actions_were_visited(sequence: bool, actions: int, history: Seq<Event>, action: int)
    requires
        replay(sequence, actions, history) is Some,
    ensures
        replay(sequence, actions, history).unwrap().seen.contains(action)
            <==> exists|visit: int| 0 <= visit < history.len() && #[trigger] history[visit] == Event::Visit(action),
    decreases history.len(),
{
    if history.len() > 0 {
        let earlier = history.drop_last();
        lemma_seen_actions_were_visited(sequence, actions, earlier, action);
        if replay(sequence, actions, earlier).unwrap().seen.contains(action) {
            let visit = choose|visit: int| 0 <= visit < earlier.len() && #[trigger] earlier[visit] == Event::Visit(action);
            assert(history[visit] == Event::Visit(action));
        }
        if history.last() == Event::Visit(action) {
            assert(history[history.len() - 1] == Event::Visit(action));
        }
        if exists|visit: int| 0 <= visit < history.len() && #[trigger] history[visit] == Event::Visit(action) {
            let visit = choose|visit: int| 0 <= visit < history.len() && #[trigger] history[visit] == Event::Visit(action);
            if visit < earlier.len() {
                assert(earlier[visit] == Event::Visit(action));
            }
        }
    }
}

} // verus!

#[cfg(test)]
#[path = "progress_tests.rs"]
mod tests;
