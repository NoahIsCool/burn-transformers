//! Tests of the account of a scope against scenarios and a history that is kept in full.

use proptest::{prelude::*, test_runner::Config as ProptestConfig};

use super::*;

/// Something that a caller asks of an account.
#[derive(Debug, Clone, Copy)]
enum Call {
    /// Begin a pass.
    Begin,
    /// Expect the pass to visit an action.
    Expect(
        /// The action's position in the order of registration.
        usize,
    ),
    /// Visit an action.
    Visit(
        /// The action's position in the order of registration.
        usize,
    ),
    /// End the pass.
    End(
        /// Whether the pass succeeded.
        bool,
    ),
}

/// The definition of an account: every accepted call, evaluated anew for each question.
struct History {
    /// Whether several passes share the scope.
    sequence: bool,
    /// Number of registered actions.
    actions: usize,
    /// The accepted calls; an end holds whether the pass counts.
    events: Vec<Call>,
}

impl History {
    /// Returns the calls since the latest pass began, without its end.
    fn latest_pass(&self) -> &[Call] {
        let begin = self
            .events
            .iter()
            .rposition(|event| matches!(event, Call::Begin));
        let pass = begin.map_or(&[][..], |begin| &self.events[begin + 1..]);
        match pass {
            [pass @ .., Call::End(_)] => pass,
            pass => pass,
        }
    }

    /// Returns what the passes are doing.
    fn stage(&self) -> Stage {
        match self.events.last() {
            None | Some(Call::End(true)) => Stage::Ready,
            Some(Call::End(false)) => Stage::Failed,
            Some(_) => Stage::Running,
        }
    }

    /// Returns the number of passes that count.
    fn finished(&self) -> usize {
        let counts = |event: &&Call| matches!(event, Call::End(true));
        self.events.iter().filter(counts).count()
    }

    /// Returns the first action that the latest pass expects and has not visited.
    fn missed(&self) -> Option<usize> {
        let pass = self.latest_pass();
        let holds = |wanted: &dyn Fn(&Call) -> bool| pass.iter().any(wanted);
        (0..self.actions).find(|action| {
            holds(&|event| matches!(event, Call::Expect(other) if other == action))
                && !holds(&|event| matches!(event, Call::Visit(other) if other == action))
        })
    }

    /// Whether some pass counts and none has visited the action.
    fn was_left_out(&self, action: usize) -> bool {
        let visits = |event: &Call| matches!(event, Call::Visit(other) if *other == action);
        self.finished() > 0 && action < self.actions && !self.events.iter().any(visits)
    }

    /// Returns why no pass may begin.
    fn refusal(&self) -> Option<Refusal> {
        match self.stage() {
            Stage::Ready if self.sequence || self.events.is_empty() => None,
            Stage::Failed => Some(Refusal::Failed),
            Stage::Ready | Stage::Running => Some(Refusal::Nested),
        }
    }

    /// Makes the call on `progress`, notes it if it is possible, and compares every answer.
    fn check(&mut self, progress: &mut Progress, call: Call) {
        let running = self.stage() == Stage::Running;
        match call {
            Call::Begin => {
                let refusal = self.refusal();
                assert_eq!(progress.begin(), refusal);
                if refusal.is_none() {
                    self.events.push(call);
                }
            }
            Call::Expect(action) => {
                progress.expect(action);
                if running && action < self.actions {
                    self.events.push(call);
                }
            }
            Call::Visit(action) => {
                progress.visit(action);
                if running && action < self.actions {
                    self.events.push(call);
                }
            }
            Call::End(succeeded) => {
                let counts = running && succeeded && self.missed().is_none();
                assert_eq!(progress.end(succeeded), counts);
                self.events.push(Call::End(counts));
            }
        }
        assert_eq!(progress.actions(), self.actions);
        assert_eq!(progress.finished(), self.finished());
        assert_eq!(progress.is_running(), self.stage() == Stage::Running);
        assert_eq!(progress.is_complete(), self.stage() == Stage::Ready);
        assert_eq!(progress.refusal(), self.refusal());
        assert_eq!(progress.missed(), self.missed());
        for action in 0..self.actions + 2 {
            assert_eq!(progress.was_left_out(action), self.was_left_out(action));
        }
    }
}

/// Returns calls on a scope of at most four actions, mostly in an order that is possible.
fn calls() -> impl Strategy<Value = Vec<Call>> {
    let call = prop_oneof![
        3 => Just(Call::Begin),
        3 => (0..5_usize).prop_map(Call::Expect),
        6 => (0..5_usize).prop_map(Call::Visit),
        3 => prop::bool::weighted(0.9).prop_map(Call::End),
    ];
    prop::collection::vec(call, 0..40)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// Any calls in any order leave the account that their full history defines.
    #[test]
    fn an_account_equals_its_history(
        sequence in any::<bool>(),
        actions in 0..4_usize,
        calls in calls(),
    ) {
        let mut progress = open_progress(actions, sequence);
        let mut history = History { sequence, actions, events: Vec::new() };
        for call in calls {
            history.check(&mut progress, call);
        }
    }
}

/// Runs one pass that expects and visits the given actions, and returns whether it counts.
fn pass(progress: &mut Progress, expected: &[usize], visited: &[usize]) -> bool {
    assert_eq!(progress.begin(), None);
    expected.iter().for_each(|&action| progress.expect(action));
    visited.iter().for_each(|&action| progress.visit(action));
    progress.end(true)
}

/// A sequence counts its passes, and an action needs to be visited only where it is expected.
#[test]
fn a_sequence_counts_the_passes_that_serve_their_actions() {
    let mut progress = open_progress(3, true);
    assert_eq!(progress.actions(), 3);
    assert!(progress.is_complete());
    assert!((0..3).all(|action| !progress.was_left_out(action)));
    assert!(pass(&mut progress, &[0], &[0]));
    assert!(pass(&mut progress, &[1], &[0, 1]));
    assert!(pass(&mut progress, &[], &[]));
    assert_eq!(progress.finished(), 3);
    assert!(progress.is_complete());
    let left_out = (0..4).filter(|&action| progress.was_left_out(action));
    assert_eq!(left_out.collect::<Vec<_>>(), [2]);
}

/// A pass that missed an action fails the scope, which then accepts nothing more.
#[test]
fn a_missed_action_fails_the_scope_for_good() {
    let mut progress = open_progress(3, true);
    assert!(pass(&mut progress, &[0, 1, 2], &[0, 1, 2]));
    assert!(!pass(&mut progress, &[2, 1, 0], &[0]));
    assert_eq!(progress.missed(), Some(1));
    assert!(!progress.is_complete() && !progress.is_running());
    assert_eq!(progress.begin(), Some(Refusal::Failed));
    progress.visit(1);
    assert_eq!(
        progress.missed(),
        Some(1),
        "a visit outside a pass is ignored"
    );
    assert_eq!(progress.finished(), 1);
}

/// A pass whose computation failed does not count, although it served every action.
#[test]
fn a_failed_computation_does_not_count() {
    let mut progress = open_progress(1, true);
    assert_eq!(progress.begin(), None);
    progress.expect(0);
    progress.visit(0);
    assert!(!progress.end(false));
    assert_eq!(progress.finished(), 0);
    assert_eq!(progress.refusal(), Some(Refusal::Failed));
}

/// No pass begins inside another one, and the outer pass is not disturbed.
#[test]
fn a_pass_does_not_begin_inside_another() {
    let mut progress = open_progress(2, true);
    assert_eq!(progress.begin(), None);
    progress.expect(1);
    assert_eq!(progress.begin(), Some(Refusal::Nested));
    assert!(progress.is_running());
    assert_eq!(progress.missed(), Some(1));
    progress.visit(1);
    assert!(progress.end(true));
}

/// A scope that is no sequence has a single pass.
#[test]
fn a_scope_without_a_sequence_has_one_pass() {
    let mut progress = open_progress(1, false);
    assert!(pass(&mut progress, &[0], &[0]));
    assert_eq!(progress.begin(), Some(Refusal::Nested));
    assert_eq!(progress.finished(), 1);
    assert!(progress.is_complete());
}

/// Ending a pass that never began fails the scope instead of counting it.
#[test]
fn a_pass_that_never_began_does_not_count() {
    let mut progress = open_progress(0, true);
    assert!(!progress.end(true));
    assert_eq!(progress.finished(), 0);
    assert_eq!(progress.begin(), Some(Refusal::Failed));
}
