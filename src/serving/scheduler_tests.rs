//! The scheduler against a simulated decode state.
//!
//! A real state is a function of the tokens it was fed. The simulation keeps
//! exactly those tokens, so "the row holds the right state" becomes list
//! equality, and the next token of a request is a hash of everything its row
//! holds. A request that was given a wrong row, a wrong prefix, or a token too
//! many therefore ends with another answer than the same request alone.

use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;

use super::*;
use crate::serving::test_support::cases_or;

/// What a simulated state can give back of a row's history.
#[derive(Debug, Clone, Copy)]
enum Memory {
    /// Every prefix, like a full key-value cache.
    Full,
    /// The same, but the state does not say so, like one with the trait's default.
    Unsaid,
    /// Only the latest contents, like a recurrent layer.
    Latest,
    /// Every prefix of a short row, and only the latest contents of a longer
    /// one, like a sliding-window ring.
    Window(
        /// Tokens up to which a row is short.
        usize,
    ),
}

impl Memory {
    /// The contract of `DecodeState::reusable_prefix` for a row of `held` tokens.
    fn reusable(self, held: usize, limit: usize) -> usize {
        let limit = limit.min(held);
        let any_prefix = match self {
            Self::Full | Self::Unsaid => true,
            Self::Latest => false,
            Self::Window(window) => held <= window,
        };
        if any_prefix || limit == held {
            limit
        } else {
            0
        }
    }
}

/// One simulated row: the variant that computed it and its tokens.
///
/// Every token carries whether it was computed as part of a prompt.
#[derive(Debug, Clone, Default, PartialEq)]
struct SimulatedRow {
    /// Form of the model that computed the tokens.
    variant: ModelVariant,
    /// Tokens and whether they were computed as prompt tokens.
    tokens: Vec<(u32, bool)>,
}

/// What the test knows about a request.
#[derive(Debug, Clone)]
struct Expected {
    /// The prompt and its variant.
    prompt: Prompt,
    /// Number of tokens after which the request ends.
    answer: usize,
    /// Tokens generated so far.
    generated: Vec<u32>,
    /// Steps since the prompt last advanced while it could.
    unserved: usize,
}

/// Token IDs of the simulation; few, so that prompts often begin alike.
const ALPHABET: u32 = 2;

/// The simulated model: the next token after a token list.
fn next_token(variant: &ModelVariant, tokens: impl Iterator<Item = u32>) -> u32 {
    let seed: u32 = match variant {
        ModelVariant::Base => 0x811c_9dc5,
        ModelVariant::Test(number) => 17 + u32::from(*number),
    };
    let hash = tokens.fold(seed, |hash, token| {
        (hash ^ (token + 1))
            .wrapping_mul(0x0100_0193)
            .rotate_left(5)
    });
    (hash >> 7) % ALPHABET
}

/// The answer of a request that runs alone.
fn alone(prompt: &Prompt, answer: usize) -> Vec<u32> {
    let mut tokens = prompt.tokens.clone();
    for _ in 0..answer {
        tokens.push(next_token(&prompt.variant, tokens.iter().copied()));
    }
    tokens.split_off(prompt.tokens.len())
}

/// A scheduler, the state it controls, and everything known about its requests.
struct Simulation {
    /// Scheduler under test.
    scheduler: Scheduler,
    /// Its sizes.
    limits: Limits,
    /// What the state's rows can give back.
    memory: Memory,
    /// The state.
    rows: Vec<SimulatedRow>,
    /// Requests that wait or run.
    requests: BTreeMap<RequestId, Expected>,
    /// Requests accepted so far.
    accepted: u64,
    /// The latest request that received a row.
    admitted: Option<RequestId>,
    /// Prompt tokens computed so far.
    prompt_tokens: usize,
    /// Prompt tokens copied so far.
    copied_tokens: usize,
    /// Requests that had a row after the latest changes.
    running: BTreeSet<RequestId>,
    /// How often a request has received a row or has left one so far.
    turnover: usize,
    /// Exchanges of rows so far.
    exchanges: usize,
    /// Steps taken.
    steps: usize,
}

impl Simulation {
    /// Creates an idle simulation; `memory` decides what the limits say about prefixes.
    fn new(limits: Limits, memory: Memory) -> Self {
        let limits = Limits {
            keeps_every_prefix: matches!(memory, Memory::Full),
            ..limits
        };
        Self {
            scheduler: Scheduler::new(limits),
            limits,
            memory,
            rows: vec![SimulatedRow::default(); limits.rows],
            requests: BTreeMap::new(),
            accepted: 0,
            admitted: None,
            prompt_tokens: 0,
            copied_tokens: 0,
            running: BTreeSet::new(),
            turnover: 0,
            exchanges: 0,
            steps: 0,
        }
    }

    /// Submits a request and checks the back-pressure rule.
    fn submit(
        &mut self,
        variant: ModelVariant,
        tokens: &[u32],
        answer: usize,
    ) -> Option<RequestId> {
        let id = RequestId(self.accepted);
        let prompt = Prompt {
            tokens: tokens.to_vec(),
            variant,
        };
        let free_slots = self.limits.slots - self.scheduler.running();
        let room = self.scheduler.waiting() < free_slots + self.limits.queue;
        assert_eq!(self.scheduler.submit(id, prompt.clone()), room);
        if !room {
            return None;
        }
        self.accepted += 1;
        self.requests.insert(
            id,
            Expected {
                prompt,
                answer,
                generated: Vec::new(),
                unserved: 0,
            },
        );
        Some(id)
    }

    /// Cancels a request.
    fn cancel(&mut self, request: RequestId) {
        let known = self.requests.remove(&request).is_some();
        assert_eq!(self.scheduler.remove(request), known);
        assert!(!self.scheduler.remove(request));
    }

    /// Ends the request of a row as a failed model call does.
    fn fail(&mut self, row: usize) {
        if let Some(request) = self.scheduler.request(row) {
            self.requests.remove(&request);
        }
        self.scheduler.forget(row);
        self.rows[row] = SimulatedRow::default();
    }

    /// Applies every row change, checking that the state allows it.
    fn change_rows(&mut self) -> Vec<RowChange> {
        let mut changes = Vec::new();
        loop {
            let held: Vec<usize> = self.rows.iter().map(|row| row.tokens.len()).collect();
            let memory = self.memory;
            let change = self
                .scheduler
                .next_change(|row, limit| memory.reusable(held[row], limit));
            match change {
                None => break,
                Some(RowChange::Clear { row }) => self.rows[row].tokens.clear(),
                Some(RowChange::Copy {
                    source,
                    destination,
                    tokens,
                }) => {
                    assert!(tokens > 0);
                    assert_eq!(memory.reusable(held[source], tokens), tokens);
                    let mut copy = self.rows[source].clone();
                    copy.tokens.truncate(tokens);
                    if !self.limits.reuse_generated {
                        assert!(copy.tokens.iter().all(|&(_, prompt)| prompt));
                    }
                    self.rows[destination] = copy;
                    if self.scheduler.is_reading_prompt(destination) {
                        self.copied_tokens += tokens;
                    }
                }
                Some(RowChange::Swap(one, other)) => {
                    let runs = |row| self.scheduler.request(row).is_some();
                    assert_ne!(runs(one), runs(other), "a needless exchange");
                    self.rows.swap(one, other);
                    self.exchanges += 1;
                }
            }
            changes.extend(change);
            assert!(changes.len() <= 3 * self.limits.rows, "endless changes");
        }
        self.check_rows();
        self.check_neighbours();
        changes
    }

    /// Running requests have neighbouring rows, after at most one exchange per arrival and end.
    fn check_neighbours(&mut self) {
        let rows: Vec<usize> = (0..self.limits.rows)
            .filter(|&row| self.scheduler.request(row).is_some())
            .collect();
        assert!(
            rows.windows(2).all(|pair| pair[1] == pair[0] + 1),
            "requests run in the rows {rows:?}"
        );
        let running = rows
            .iter()
            .filter_map(|&row| self.scheduler.request(row))
            .collect();
        self.turnover += self.running.symmetric_difference(&running).count();
        self.running = running;
        assert!(self.exchanges <= self.turnover, "too many exchanges");
    }

    /// Every row holds what the scheduler believes, and what its request needs.
    fn check_rows(&mut self) {
        for (index, row) in self.rows.iter().enumerate() {
            let tokens: Vec<u32> = row.tokens.iter().map(|&(token, _)| token).collect();
            assert_eq!(self.scheduler.tokens(index), tokens, "row {index}");
            let Some(request) = self.scheduler.request(index) else {
                continue;
            };
            if !tokens.is_empty() {
                assert_eq!(row.variant, self.requests[&request].prompt.variant);
            }
            let expected = &self.requests[&request];
            let mut whole = expected.prompt.tokens.clone();
            whole.extend(&expected.generated);
            assert!(whole.starts_with(&tokens), "row {index}");
            assert_eq!(self.scheduler.row_of(request), Some(index));
        }
        assert!(self.scheduler.running() <= self.limits.slots);
        let lengths: Vec<usize> = self.scheduler.lengths().collect();
        assert!(
            lengths.iter().eq(self
                .rows
                .iter()
                .map(|row| row.tokens.len())
                .collect::<Vec<_>>()
                .iter())
        );
    }

    /// Requests that received a row since the last call did so in arrival order.
    fn check_admissions(&mut self) {
        let mut running: Vec<RequestId> = (0..self.limits.rows)
            .filter_map(|row| self.scheduler.request(row))
            .collect();
        running.sort_unstable();
        if let Some(&latest) = running.last() {
            self.admitted = self.admitted.max(Some(latest));
        }
        for id in self.requests.keys() {
            let has_row = running.contains(id);
            assert_eq!(
                has_row,
                Some(*id) <= self.admitted,
                "{id:?} was passed over"
            );
        }
        if self.scheduler.waiting() > 0 {
            assert_eq!(self.scheduler.running(), self.limits.slots);
        }
        assert_eq!(
            self.scheduler.waiting() + self.scheduler.running(),
            self.requests.len()
        );
    }

    /// Takes one step and returns the changes and the plan.
    fn step(&mut self) -> (Vec<RowChange>, StepPlan) {
        let changes = self.change_rows();
        self.check_admissions();
        let plan = self.scheduler.plan();
        assert_eq!(plan.tokens.len(), self.limits.rows);
        assert_eq!(
            plan.calls,
            plan_calls(&plan.tokens, self.limits.call_overhead)
        );
        assert_eq!(
            plan.calls.is_empty(),
            self.requests.is_empty(),
            "no progress"
        );
        self.steps += 1;
        let mut budget = self.limits.prompt_tokens;
        for row in 0..self.limits.rows {
            let count = plan.tokens[row];
            let Some(request) = self.scheduler.request(row) else {
                assert_eq!(count, 0, "free row {row} computes");
                continue;
            };
            let reading = self.scheduler.is_reading_prompt(row);
            let expected = self.requests.get_mut(&request).unwrap();
            if reading {
                budget = budget.checked_sub(count).expect("budget exceeded");
                assert!(
                    count != 1 || expected.prompt.tokens.len() == 1,
                    "a single prompt token was computed alone"
                );
                self.prompt_tokens += count;
                let waits = matches!(
                    &self.scheduler.rows[row].phase,
                    Phase::Prompt(phase) if phase.follow.is_some()
                );
                expected.unserved = if count > 0 || waits {
                    0
                } else {
                    expected.unserved + 1
                };
                assert!(expected.unserved < self.limits.slots, "prompt starves");
            } else {
                assert_eq!(count, 1, "running request in row {row} was skipped");
            }
            if count == 0 {
                continue;
            }
            let input = self.scheduler.input(row, count).to_vec();
            assert_eq!(input.len(), count);
            let state = &mut self.rows[row];
            state.variant = expected.prompt.variant.clone();
            state
                .tokens
                .extend(input.iter().map(|&token| (token, reading)));
            let due = self.scheduler.computed(row, count);
            let done = state.tokens.len() >= expected.prompt.tokens.len();
            assert_eq!(due, done);
            if !due {
                continue;
            }
            let token = next_token(&state.variant, state.tokens.iter().map(|&(token, _)| token));
            expected.generated.push(token);
            if expected.generated.len() == expected.answer {
                assert_eq!(expected.generated, alone(&expected.prompt, expected.answer));
                self.requests.remove(&request);
                self.scheduler.free(row);
            } else {
                self.scheduler.continue_with(row, token);
            }
        }
        self.check_rows();
        (changes, plan)
    }

    /// Steps until every request has its answer.
    fn finish(&mut self) {
        let work: usize = self
            .requests
            .values()
            .map(|request| request.prompt.tokens.len() + request.answer)
            .sum();
        for _ in 0..=work {
            if self.requests.is_empty() {
                assert_eq!(self.scheduler.running() + self.scheduler.waiting(), 0);
                return;
            }
            self.step();
        }
        panic!("{} requests never finished", self.requests.len());
    }
}

/// Something that happens to the simulated engine.
#[derive(Debug, Clone)]
enum Happening {
    /// A request arrives.
    Arrival(
        /// 0 for another form of the model, else the loaded one.
        u8,
        /// Its prompt.
        Vec<u32>,
        /// Tokens to generate.
        usize,
    ),
    /// A request arrives that begins like an earlier prompt with its answer.
    Related(
        /// Selects the earlier request.
        usize,
        /// Most tokens to take over from its prompt and answer.
        usize,
        /// Tokens that follow them.
        Vec<u32>,
        /// Tokens to generate.
        usize,
    ),
    /// A known request is canceled.
    Cancel(
        /// Selects the request.
        usize,
    ),
    /// The model call of a row fails.
    Failure(
        /// Selects the row.
        usize,
    ),
    /// The engine steps.
    Steps(
        /// Number of steps.
        usize,
    ),
}

/// Generates happenings; steps and arrivals are the most frequent.
fn happening() -> impl Strategy<Value = Happening> {
    let tokens = |most| prop::collection::vec(0..ALPHABET, 1..=most);
    prop_oneof![
        3 => (0..10_u8, tokens(14), 1..=6_usize)
            .prop_map(|(variant, prompt, answer)| Happening::Arrival(variant, prompt, answer)),
        3 => (0..64_usize, 0..20_usize, tokens(6), 1..=6_usize)
            .prop_map(|(of, keep, end, answer)| Happening::Related(of, keep, end, answer)),
        1 => (0..64_usize).prop_map(Happening::Cancel),
        1 => (0..8_usize).prop_map(Happening::Failure),
        6 => (1..=4_usize).prop_map(Happening::Steps),
    ]
}

/// Generates the sizes of a scheduler and the memory of its state.
fn setting() -> impl Strategy<Value = (Limits, Memory)> {
    (
        (1..=4_usize, 0..=2_usize, 0..=3_usize, 3..=9_usize),
        (0..=5_usize, 0..=12_usize, any::<bool>()),
        prop_oneof![
            1 => Just(Memory::Full),
            1 => Just(Memory::Unsaid),
            2 => Just(Memory::Latest),
            2 => (1..=8_usize).prop_map(Memory::Window),
        ],
    )
        .prop_map(
            |(
                (slots, spare, queue, prompt_tokens),
                (minimum_reuse, call_overhead, reuse),
                memory,
            )| {
                let limits = Limits {
                    rows: slots + spare,
                    slots,
                    queue,
                    prompt_tokens,
                    minimum_reuse,
                    call_overhead,
                    reuse_generated: reuse,
                    keeps_every_prefix: false,
                };
                (limits, memory)
            },
        )
}

proptest! {
    #![proptest_config(cases_or(1500))]

    /// Whatever arrives, fails, or is canceled, every other request gets its own answer.
    #[test]
    fn every_request_gets_the_answer_it_gets_alone(
        (limits, memory) in setting(),
        happenings in prop::collection::vec(happening(), 1..=24),
    ) {
        let mut simulation = Simulation::new(limits, memory);
        let mut prompts: Vec<Prompt> = Vec::new();
        for happening in happenings {
            match happening {
                Happening::Arrival(variant, tokens, answer) => {
                    let variant = match variant {
                        0 => ModelVariant::Test(1),
                        _ => ModelVariant::Base,
                    };
                    prompts.push(Prompt { tokens: tokens.clone(), variant: variant.clone() });
                    simulation.submit(variant, &tokens, answer);
                }
                Happening::Related(of, keep, end, answer) => {
                    if prompts.is_empty() {
                        continue;
                    }
                    let Prompt { mut tokens, variant } = prompts[of % prompts.len()].clone();
                    tokens.extend(alone(&Prompt { tokens: tokens.clone(), variant: variant.clone() }, 6));
                    tokens.truncate(keep);
                    tokens.extend(end);
                    prompts.push(Prompt { tokens: tokens.clone(), variant: variant.clone() });
                    simulation.submit(variant, &tokens, answer);
                }
                Happening::Cancel(which) => {
                    let known: Vec<RequestId> = simulation.requests.keys().copied().collect();
                    if !known.is_empty() {
                        simulation.cancel(known[which % known.len()]);
                    }
                }
                Happening::Failure(row) => simulation.fail(row % limits.rows),
                Happening::Steps(steps) => {
                    for _ in 0..steps {
                        simulation.step();
                    }
                }
            }
        }
        simulation.finish();
    }
}

/// Limits for the examples below: ample budget, reuse from one token on.
fn limits(slots: usize, spare: usize) -> Limits {
    Limits {
        rows: slots + spare,
        slots,
        queue: 100,
        prompt_tokens: 100,
        minimum_reuse: 1,
        call_overhead: 4,
        reuse_generated: true,
        keeps_every_prefix: false,
    }
}

/// Requests that arrive together compute their common beginning once.
#[test]
fn a_shared_beginning_is_computed_once() {
    for memory in [Memory::Full, Memory::Latest, Memory::Window(3)] {
        let mut simulation = Simulation::new(limits(3, 0), memory);
        for end in [[1, 1, 1], [0, 1, 0], [0, 0, 0]] {
            let mut prompt = vec![1, 0, 1, 1, 0, 1, 0, 0, 1, 1];
            prompt.extend(end);
            simulation.submit(ModelVariant::Base, &prompt, 2);
        }
        let (changes, plan) = simulation.step();
        assert!(changes.is_empty());
        // The first request pauses where the others need its state.
        assert_eq!(plan.tokens, [10, 0, 0], "{memory:?}");
        let (changes, plan) = simulation.step();
        assert_eq!(changes.len(), 2, "{memory:?}");
        assert_eq!(plan.tokens[..2], [3, 3], "{memory:?}");
        simulation.finish();
        // The second and third also share `0`, but one token is less than the
        // two that a separate piece needs.
        assert_eq!(simulation.prompt_tokens, 10 + 3 * 3, "{memory:?}");
        assert_eq!(simulation.copied_tokens, 2 * 10, "{memory:?}");
    }
}

/// A prompt that begins like a finished conversation continues from its state.
#[test]
fn a_conversation_continues_from_its_last_state() {
    for memory in [Memory::Full, Memory::Latest, Memory::Window(4)] {
        let mut simulation = Simulation::new(limits(1, 0), memory);
        let first = Prompt {
            tokens: vec![1, 0, 0, 1, 1],
            variant: ModelVariant::Base,
        };
        simulation.submit(ModelVariant::Base, &first.tokens, 4);
        simulation.finish();
        let computed = simulation.prompt_tokens;
        // The next prompt contains the whole answer; its last token never
        // entered the state.
        let mut second = first.tokens.clone();
        second.extend(alone(&first, 4));
        second.extend([0, 1, 0]);
        simulation.submit(ModelVariant::Base, &second, 1);
        simulation.finish();
        assert_eq!(simulation.copied_tokens, 0, "the row is continued in place");
        assert_eq!(simulation.prompt_tokens - computed, 1 + 3, "{memory:?}");

        // Where decoded tokens leave another state, only prompts are reused.
        let mut strict = Simulation::new(
            Limits {
                reuse_generated: false,
                ..limits(1, 0)
            },
            memory,
        );
        strict.submit(ModelVariant::Base, &first.tokens, 4);
        strict.finish();
        strict.submit(ModelVariant::Base, &second, 1);
        strict.finish();
        let reused = match memory {
            Memory::Full | Memory::Unsaid => first.tokens.len(),
            Memory::Latest | Memory::Window(_) => 0,
        };
        assert_eq!(
            strict.prompt_tokens - computed,
            second.len() - reused,
            "{memory:?}"
        );
    }
}

/// A prompt whose state is about to be lost is copied to a spare row in time.
#[test]
fn a_finished_prompt_is_kept_when_its_row_will_forget_it() {
    let prompt = [1, 0, 0, 1, 1, 0];
    for (memory, spare, kept) in [
        (Memory::Latest, 1, true),
        (Memory::Window(4), 1, true),
        // The answer, not the prompt, exceeds this window.
        (Memory::Window(8), 1, true),
        (Memory::Unsaid, 1, true),
        // Nothing is lost: the row can give the prompt back at any time.
        (Memory::Full, 1, false),
        // No row to keep it in.
        (Memory::Latest, 0, false),
    ] {
        let mut simulation = Simulation::new(limits(1, spare), memory);
        simulation.submit(ModelVariant::Base, &prompt, 5);
        assert_eq!(simulation.step().0, []);
        let copy = RowChange::Copy {
            source: 0,
            destination: 1,
            tokens: 6,
        };
        let expected: &[RowChange] = if kept { &[copy] } else { &[] };
        assert_eq!(
            simulation.step().0,
            expected,
            "{memory:?}, {spare} spare rows"
        );
        // It is considered once.
        assert_eq!(simulation.step().0, []);
        simulation.finish();
        if kept {
            let mut longer = prompt.to_vec();
            longer.extend([alone_first(&prompt) ^ 1, 0, 1]);
            simulation.submit(ModelVariant::Base, &longer, 1);
            let (changes, plan) = simulation.step();
            assert_eq!(changes, [], "the kept prompt is continued in place");
            assert_eq!(plan.tokens, [0, 3], "{memory:?}");
        }
    }
}

/// Runs one request on its own and returns the prompt tokens that were computed.
fn computed_by(simulation: &mut Simulation, prompt: &[u32], answer: usize) -> usize {
    let before = simulation.prompt_tokens;
    simulation
        .submit(ModelVariant::Base, prompt, answer)
        .unwrap();
    simulation.finish();
    simulation.prompt_tokens - before
}

/// Beginning of several prompts below; every other prompt parts from it at once.
const SHARED: [u32; 8] = [1, 1, 0, 1, 0, 0, 1, 0];

/// Requests that arrive one after another share a beginning from the third one on.
///
/// The second one is the first to show where prompts part, and has to compute
/// the beginning again if the first one's state is past it.
#[test]
fn a_beginning_is_kept_once_two_prompts_have_parted() {
    for (memory, second) in [
        (Memory::Full, 3),
        (Memory::Latest, 11),
        (Memory::Window(8), 11),
        (Memory::Window(4), 11),
    ] {
        for (slots, spare) in [(1, 1), (4, 0), (2, 3)] {
            let mut simulation = Simulation::new(limits(slots, spare), memory);
            let computed: Vec<usize> = [[0, 0, 0], [1, 1, 1], [0, 1, 0], [1, 0, 1], [0, 1, 1]]
                .iter()
                .map(|end| computed_by(&mut simulation, &[&SHARED[..], end].concat(), 3))
                .collect();
            let context = format!("{memory:?}, {slots} slots, {spare} spare rows");
            assert_eq!(computed[..2], [11, second], "{context}");
            // Some ends begin alike, so that less than three tokens may be new.
            assert!(computed[2..].iter().all(|&count| count <= 3), "{context}");
        }
    }
}

/// A conversation goes on from the turn before the last if prompts are rendered anew.
///
/// Many chat templates end a prompt with something that the next turn's prompt
/// does not repeat, such as an empty block of reasoning. The state at the end
/// of the prompt is then useless, but not the one at the point where the next
/// prompt parted from it.
#[test]
fn a_conversation_continues_although_its_prompts_are_rendered_anew() {
    let mut simulation = Simulation::new(limits(4, 0), Memory::Latest);
    let (question, answer, opening) = ([1, 0, 0, 1], [0, 0, 1, 1], [1, 1]);
    let mut history = Vec::new();
    let mut computed = Vec::new();
    for _ in 0..6 {
        history.extend(question);
        // The answer begins with 0, the opening of the reasoning with 1.
        let prompt = [&history[..], &opening].concat();
        computed.push(computed_by(&mut simulation, &prompt, 2));
        history.extend(answer);
    }
    // The first two prompts are computed whole, every later one from the point
    // where the previous prompt parted from the one before it.
    let turn = question.len() + answer.len();
    assert_eq!(computed[..2], [6, 6 + turn]);
    assert_eq!(computed[2..], [2 * turn + opening.len(); 4]);
}

/// A beginning that several prompts share outlives the traces of single requests.
#[test]
fn a_shared_beginning_outlives_other_requests() {
    let mut simulation = Simulation::new(limits(3, 0), Memory::Latest);
    let with_end = |end: [u32; 3]| [&SHARED[..], &end].concat();
    computed_by(&mut simulation, &with_end([0, 0, 0]), 2);
    computed_by(&mut simulation, &with_end([1, 1, 1]), 2);
    for other in 10..20 {
        assert_eq!(computed_by(&mut simulation, &[other, 0, 1, 0], 2), 4);
    }
    // Starting from it does not use it up either.
    for end in [[0, 1, 0], [1, 0, 0]] {
        assert_eq!(computed_by(&mut simulation, &with_end(end), 2), 3);
    }
    // But it makes way for requests that would have to wait otherwise. The
    // last of these gets its row, ends first, and leaves an ordinary row.
    let kept = |row: &SimulatedRow| row.tokens.len() == SHARED.len();
    let kept = simulation.rows.iter().position(kept);
    let last = [(20, 6), (21, 6), (22, 2)]
        .map(|(other, answer)| simulation.submit(ModelVariant::Base, &[other, 0, 1, 0], answer))[2];
    simulation.step();
    assert_eq!(simulation.scheduler.running(), 3);
    assert_eq!(simulation.scheduler.row_of(last.unwrap()), kept);
    simulation.finish();
    let ordinary = |row: &SimulatedRow| row.tokens[0].0 == 22;
    let ordinary = simulation.rows.iter().position(ordinary);
    let next = simulation.submit(ModelVariant::Base, &[23, 0, 1, 0], 2);
    simulation.step();
    assert_eq!(simulation.scheduler.row_of(next.unwrap()), ordinary);
    simulation.finish();
    assert_eq!(computed_by(&mut simulation, &with_end([0, 1, 0]), 2), 11);
}

/// A prompt does not pause for a state that is not worth keeping, or that no row could keep.
#[test]
fn prompts_pause_only_for_states_that_can_be_kept() {
    let same = ModelVariant::Base;
    for (spare, minimum_reuse, variant, memory, first) in [
        (1, 8, same.clone(), Memory::Latest, 8),
        (0, 8, same.clone(), Memory::Latest, 11),
        (1, 9, same.clone(), Memory::Latest, 11),
        (1, 8, ModelVariant::Test(1), Memory::Latest, 11),
        // Nothing needs to be computed again.
        (1, 8, same, Memory::Full, 3),
    ] {
        let context = format!("{spare} spare rows, from {minimum_reuse}, {variant:?}, {memory:?}");
        let limits = Limits {
            minimum_reuse,
            ..limits(1, spare)
        };
        let mut simulation = Simulation::new(limits, memory);
        computed_by(&mut simulation, &[&SHARED[..], &[0, 0, 0]].concat(), 3);
        let prompt = [&SHARED[..], &[1, 1, 1]].concat();
        simulation.submit(variant, &prompt, 3).unwrap();
        let computed = simulation.step().1.tokens.iter().sum::<usize>();
        assert_eq!(computed, first, "{context}");
        simulation.finish();
    }
}

/// A prompt's own pause leaves no single token before a point that others wait for.
#[test]
fn own_pauses_keep_clear_of_followers() {
    let mut simulation = Simulation::new(limits(3, 2), Memory::Latest);
    let prompt = |more: usize, end| [&SHARED[..], &[1; 4][..more], &[end; 3]].concat();
    computed_by(&mut simulation, &prompt(3, 20), 2);
    for (more, end) in [(0, 30), (4, 40), (4, 50)] {
        simulation.submit(ModelVariant::Base, &prompt(more, end), 2);
    }
    // The second request follows the first to token 8, and the third one the
    // second to token 12. An earlier prompt parted from them at token 11.
    assert_eq!(simulation.step().1.tokens, [0, 0, 8, 0, 0]);
    assert_eq!(simulation.step().1.tokens, [0, 0, 3, 10 - 8, 0]);
    assert_eq!(simulation.step().1.tokens, [0, 0, 1, 12 - 10, 0]);
    simulation.finish();
}

/// Of two shared beginnings, the one used longer ago makes way for a third.
#[test]
fn shared_beginnings_compete_by_their_last_use() {
    let mut simulation = Simulation::new(limits(1, 2), Memory::Latest);
    let mut compute = |beginning: u32, end: u32| {
        let prompt = [&[beginning; 6][..], &[end; 3]].concat();
        computed_by(&mut simulation, &prompt, 2)
    };
    let requests = [
        (10, 0),
        (10, 1),
        (20, 0),
        (20, 1),
        (10, 2),
        (30, 0),
        (30, 1),
    ];
    let computed = requests.map(|(beginning, end)| compute(beginning, end));
    assert_eq!(computed, [9, 9, 9, 9, 3, 9, 9]);
    assert_eq!(compute(10, 3), 3);
    assert_eq!(compute(30, 3), 3);
    assert_eq!(compute(20, 3), 9);
}

/// A row can be copied as soon as a request has taken it over.
#[test]
fn requests_start_from_rows_that_were_just_taken() {
    let mut simulation = Simulation::new(limits(2, 0), Memory::Latest);
    assert_eq!(computed_by(&mut simulation, &SHARED, 1), 8);
    for end in [[0, 0, 0], [1, 1, 1]] {
        simulation.submit(ModelVariant::Base, &[&SHARED[..], &end].concat(), 2);
    }
    simulation.finish();
    // The first request goes on in place, the second on a copy of its row.
    assert_eq!(simulation.prompt_tokens, 8 + 3 + 3);
}

/// A row that ends with generated tokens does not replace a copy of an equal prompt.
#[test]
fn generated_ends_do_not_pass_for_prompts() {
    let limits = Limits {
        reuse_generated: false,
        ..limits(1, 2)
    };
    let mut simulation = Simulation::new(limits, Memory::Latest);
    let first = Prompt {
        tokens: vec![1, 0, 0],
        variant: ModelVariant::Base,
    };
    computed_by(&mut simulation, &first.tokens, 3);
    // Two of the three generated tokens have entered the row.
    let same = [&first.tokens[..], &alone(&first, 2)].concat();
    assert_eq!(computed_by(&mut simulation, &same, 3), 2);
    let longer = [&same[..], &[7, 8, 9]].concat();
    assert_eq!(computed_by(&mut simulation, &longer, 1), 3);

    // Nor do they show where prompts part: the next turn of a conversation
    // reads the previous answer and what follows it without a pause.
    let turn = Prompt {
        tokens: vec![5; 4],
        variant: ModelVariant::Base,
    };
    computed_by(&mut simulation, &turn.tokens, 4);
    let next = [&turn.tokens[..], &alone(&turn, 3), &[7, 8, 9]].concat();
    simulation.submit(ModelVariant::Base, &next, 1);
    assert_eq!(simulation.step().1.tokens.iter().sum::<usize>(), 3 + 3);
}

/// States where followers waited are kept for later prompts as well.
#[test]
fn a_beginning_shared_by_simultaneous_requests_is_kept() {
    let mut simulation = Simulation::new(limits(2, 1), Memory::Latest);
    for end in [[0, 0, 0], [1, 1, 1]] {
        let prompt = [&SHARED[..], &end].concat();
        simulation.submit(ModelVariant::Base, &prompt, 3).unwrap();
    }
    simulation.step();
    let (changes, _) = simulation.step();
    let copy = |destination| RowChange::Copy {
        source: 0,
        destination,
        tokens: 8,
    };
    // First the free row, then the row of the request that waited.
    assert_eq!(changes, [copy(2), copy(1)]);
    simulation.finish();
    let prompt = [&SHARED[..], &[0, 1, 0]].concat();
    assert_eq!(computed_by(&mut simulation, &prompt, 3), 3);
}

/// Computes `4 + number` prompt tokens for each number, so that every row holds one prompt.
fn fill_rows(simulation: &mut Simulation, numbers: Range<usize>) {
    for (row, number) in numbers.enumerate() {
        computed_by(simulation, &distinct(number, &[]), 1);
        assert_eq!(simulation.rows[row].tokens.len(), 4 + number);
    }
}

/// Returns `4 + number` tokens that no other number has, and the tokens in `end`.
fn distinct(number: usize, end: &[u32]) -> Vec<u32> {
    let token = 10 + u32::try_from(number).unwrap();
    [&vec![token; 4 + number][..], end].concat()
}

/// Requests that run together get neighbouring rows, and no kept state is lost.
#[test]
fn running_requests_become_neighbours() {
    // Two conversations go on in distant rows. Moving the shorter one, and
    // what is in its way, takes the least work.
    let mut simulation = Simulation::new(limits(2, 3), Memory::Latest);
    fill_rows(&mut simulation, 0..5);
    for number in [0, 4] {
        simulation.submit(ModelVariant::Base, &distinct(number, &[1, 0, 1]), 1);
    }
    let (changes, plan) = simulation.step();
    assert_eq!(changes, [RowChange::Swap(0, 3)]);
    assert_eq!(plan.tokens, [0, 0, 0, 3, 3]);
    assert!(matches!(plan.calls[..], [Range { start: 3, end: 5 }]));
    simulation.finish();
    for number in [1, 2, 3] {
        let prompt = distinct(number, &[0, 1, 0]);
        assert_eq!(computed_by(&mut simulation, &prompt, 1), 3);
    }

    // The gap that a finished request leaves is closed.
    let mut simulation = Simulation::new(limits(3, 0), Memory::Full);
    for (number, answer) in [(2, 4), (0, 2), (1, 4)] {
        simulation.submit(ModelVariant::Base, &distinct(number, &[]), answer);
    }
    assert_eq!(simulation.step().1.tokens, [6, 4, 5]);
    assert_eq!(simulation.step().1.tokens, [1, 1, 1]);
    let (changes, plan) = simulation.step();
    assert_eq!(changes, [RowChange::Swap(2, 1)]);
    assert_eq!(plan.tokens, [1, 1, 0]);
    simulation.finish();
}

/// A request that waits for another one's prompt still finds it after the other one has moved.
#[test]
fn followers_find_a_leader_that_moved() {
    let mut simulation = Simulation::new(limits(3, 1), Memory::Latest);
    fill_rows(&mut simulation, 0..4);
    simulation.submit(ModelVariant::Base, &distinct(3, &[1, 1, 1]), 3);
    for end in [[0, 0, 0], [1, 1, 1]] {
        let prompt = distinct(0, &[&SHARED[..], &end].concat());
        simulation.submit(ModelVariant::Base, &prompt, 1);
    }
    let (changes, plan) = simulation.step();
    // The follower waits in the row used longest ago, beside its leader.
    // Exchanging the leader then costs less than exchanging the first request.
    assert_eq!(
        changes,
        [RowChange::Clear { row: 1 }, RowChange::Swap(0, 2)]
    );
    assert_eq!(plan.tokens, [0, 0, 8, 3]);
    // One copy of the shared beginning is kept, and the follower starts from another.
    let (changes, plan) = simulation.step();
    let copy = |source, destination| RowChange::Copy {
        source,
        destination,
        tokens: 4 + SHARED.len(),
    };
    assert_eq!(changes, [copy(2, 0), copy(0, 1)]);
    assert_eq!(plan.tokens, [0, 3, 3, 1]);
    simulation.finish();
}

/// Returns the first token that the simulated model gives after a prompt.
fn alone_first(prompt: &[u32]) -> u32 {
    next_token(&ModelVariant::Base, prompt.iter().copied())
}

/// No copy is made that the next waiting request would overwrite at once.
#[test]
fn finished_prompts_are_not_kept_at_the_cost_of_waiting_requests() {
    let mut simulation = Simulation::new(limits(2, 0), Memory::Latest);
    simulation.submit(ModelVariant::Base, &[1, 1, 1, 1, 0, 0], 3);
    simulation.step();
    simulation.submit(ModelVariant::Base, &[0, 0, 1], 3);
    let (changes, _) = simulation.step();
    assert_eq!(changes, [], "the free row goes to the waiting request");
    assert_eq!(simulation.scheduler.running(), 2);
    simulation.finish();
}

/// Equal states are kept once: a repetition refreshes the copy instead of adding one.
#[test]
fn a_state_is_kept_only_once() {
    let mut simulation = Simulation::new(limits(1, 4), Memory::Latest);
    let prompt = [1, 0, 0, 1, 1, 0];
    for round in 0..5 {
        simulation.submit(ModelVariant::Base, &prompt, 2);
        let mut kept = Vec::new();
        while !simulation.requests.is_empty() {
            let (changes, _) = simulation.step();
            kept.extend(changes.into_iter().filter_map(|change| match change {
                RowChange::Copy {
                    destination,
                    tokens,
                    ..
                } if simulation.scheduler.request(destination).is_none() => Some(tokens),
                _ => None,
            }));
        }
        // The whole prompt, then all that an equal prompt can start from.
        let expected: &[usize] = [&[6][..], &[4], &[], &[], &[]][round];
        assert_eq!(kept, expected, "round {round}");
    }
}

/// A request whose leader is canceled continues with what the leader computed.
#[test]
fn followers_survive_their_leader() {
    for memory in [Memory::Full, Memory::Latest] {
        let mut simulation = Simulation::new(
            Limits {
                prompt_tokens: 4,
                ..limits(3, 0)
            },
            memory,
        );
        let shared = [1, 1, 0, 1, 0, 0, 1, 0, 1, 1];
        let with_end = |end: &[u32]| [&shared[..], end].concat();
        let leader = simulation
            .submit(ModelVariant::Base, &with_end(&[1, 1]), 2)
            .unwrap();
        let second = simulation
            .submit(ModelVariant::Base, &with_end(&[0, 1, 1, 1]), 2)
            .unwrap();
        simulation.submit(ModelVariant::Base, &with_end(&[0, 1, 0, 0]), 2);
        // The third follows the second one, which begins like it for longer.
        assert_eq!(simulation.step().1.tokens, [4, 0, 0]);
        simulation.cancel(leader);
        let (changes, plan) = simulation.step();
        assert_eq!(
            changes,
            [RowChange::Copy {
                source: 0,
                destination: 1,
                tokens: 4
            }]
        );
        assert_eq!(plan.tokens, [0, 4, 0]);
        simulation.cancel(second);
        simulation.finish();
        assert_eq!(simulation.prompt_tokens, 4 + 4 + (14 - 8), "{memory:?}");
    }
}

/// What a canceled leader leaves behind is not copied if it is too short.
#[test]
fn short_remains_of_a_leader_are_not_copied() {
    let limits = Limits {
        prompt_tokens: 4,
        minimum_reuse: 5,
        ..limits(2, 0)
    };
    let mut simulation = Simulation::new(limits, Memory::Full);
    let [leader, _] = [[0, 0, 0], [1, 1, 1]].map(|end| {
        let prompt = [&SHARED[..], &end].concat();
        simulation.submit(ModelVariant::Base, &prompt, 2).unwrap()
    });
    assert_eq!(simulation.step().1.tokens, [4, 0]);
    simulation.cancel(leader);
    let (changes, plan) = simulation.step();
    assert_eq!((changes, plan.tokens), (vec![], vec![0, 4]));
    simulation.finish();
}

/// States computed by another form of the model are never reused.
#[test]
fn variants_never_share_states() {
    let mut simulation = Simulation::new(limits(4, 0), Memory::Full);
    let prompt = [1, 0, 1, 1, 0, 1];
    for variant in [
        ModelVariant::Base,
        ModelVariant::Test(1),
        ModelVariant::Test(2),
        ModelVariant::Test(1),
    ] {
        simulation.submit(variant, &prompt, 2);
    }
    simulation.finish();
    assert_eq!(simulation.copied_tokens, 4, "only the equal variants share");
    let computed = simulation.prompt_tokens;
    simulation.submit(ModelVariant::Test(3), &prompt, 2);
    simulation.finish();
    assert_eq!(simulation.prompt_tokens - computed, prompt.len());

    // Equal prompts of two variants are kept side by side.
    let mut simulation = Simulation::new(limits(1, 4), Memory::Latest);
    let variants = [ModelVariant::Base, ModelVariant::Test(1)];
    for end in [&[][..], &[7, 8, 9]] {
        for variant in variants.clone() {
            simulation.submit(variant, &[&prompt[..], end].concat(), 3);
            simulation.finish();
        }
    }
    assert_eq!(simulation.prompt_tokens, 2 * (prompt.len() + 3));
}

/// Short common beginnings are not worth a copy.
#[test]
fn reuse_starts_at_the_configured_length() {
    for (minimum_reuse, computed) in [(6, 8 + 2), (7, 8 + 8), (usize::MAX, 8 + 8)] {
        let mut simulation = Simulation::new(
            Limits {
                minimum_reuse,
                ..limits(2, 0)
            },
            Memory::Full,
        );
        let prompt = [1, 0, 1, 1, 0, 1, 1, 1];
        simulation.submit(ModelVariant::Base, &prompt, 2);
        simulation.submit(ModelVariant::Base, &prompt, 2);
        simulation.finish();
        assert_eq!(
            simulation.prompt_tokens, computed,
            "minimum {minimum_reuse}"
        );
    }
}

/// Long prompts share the budget in turns while running requests never wait.
#[test]
fn prompts_take_turns_beside_running_requests() {
    let mut simulation = Simulation::new(
        Limits {
            prompt_tokens: 4,
            minimum_reuse: usize::MAX,
            ..limits(4, 0)
        },
        Memory::Full,
    );
    simulation.submit(ModelVariant::Base, &[1, 1], 20);
    simulation.step();
    for first in 0..3 {
        let prompt = vec![first % ALPHABET; 9 + first as usize];
        simulation.submit(ModelVariant::Base, &prompt, 2);
    }
    let plans: Vec<Vec<usize>> = (0..7).map(|_| simulation.step().1.tokens).collect();
    assert_eq!(
        plans,
        [
            [1, 4, 0, 0],
            [1, 0, 4, 0],
            [1, 0, 0, 4],
            // Nine tokens end with a piece of two, not of one.
            [1, 3, 0, 0],
            [1, 0, 4, 0],
            [1, 0, 0, 4],
            [1, 2, 2, 0],
        ]
    );
    simulation.finish();
}

/// The queue limit counts only requests beyond the free slots.
#[test]
fn the_queue_limit_applies_beyond_free_slots() {
    let mut simulation = Simulation::new(
        Limits {
            queue: 1,
            ..limits(2, 0)
        },
        Memory::Full,
    );
    let accepted: Vec<bool> = (0..4)
        .map(|_| simulation.submit(ModelVariant::Base, &[1], 2).is_some())
        .collect();
    assert_eq!(accepted, [true, true, true, false]);
    simulation.step();
    assert!(simulation.submit(ModelVariant::Base, &[1], 2).is_none());
    simulation.finish();
    assert_eq!(simulation.scheduler.abandon_queue(), []);
}

/// A broken engine gives up everything that still waits.
#[test]
fn an_abandoned_queue_is_empty() {
    let mut simulation = Simulation::new(limits(1, 0), Memory::Full);
    for _ in 0..3 {
        simulation.submit(ModelVariant::Base, &[1, 0], 2);
    }
    simulation.step();
    let waiting: Vec<u64> = simulation
        .scheduler
        .abandon_queue()
        .into_iter()
        .map(RequestId::get)
        .collect();
    assert_eq!(waiting, [1, 2]);
    assert_eq!(simulation.scheduler.waiting(), 0);
}

/// A request that waited never starts one token before a point others wait for.
///
/// While `waiting` waits for 18 tokens of `leader`, the answer of `talker`
/// happens to become a longer beginning of the same prompt: 19 tokens, one
/// before the pause that `last` relies on.
#[test]
fn a_late_better_source_leaves_no_single_token_piece() {
    let mut scheduler = Scheduler::new(Limits {
        prompt_tokens: 3,
        minimum_reuse: 14,
        keeps_every_prefix: true,
        ..limits(4, 0)
    });
    let submit = |scheduler: &mut Scheduler, id: u64, shared: u32, end: u32| {
        let tokens = (1..=shared).chain([end, end + 1, end + 2]).collect();
        let variant = ModelVariant::Base;
        assert!(scheduler.submit(RequestId(id), Prompt { tokens, variant }));
    };
    // Computes a step; the talker counts upwards from its prompt `1..=13`.
    let step = |scheduler: &mut Scheduler| {
        let mut changes = Vec::new();
        loop {
            let held: Vec<usize> = scheduler.lengths().collect();
            let reusable = |row: usize, limit: usize| Memory::Full.reusable(held[row], limit);
            match scheduler.next_change(reusable) {
                Some(change) => changes.push(change),
                None => break,
            }
        }
        let plan = scheduler.plan();
        for (row, &count) in plan.tokens.iter().enumerate() {
            if count > 0 && scheduler.computed(row, count) {
                let next = scheduler.tokens(row).len() as u32 + 1;
                scheduler.continue_with(row, next);
            }
        }
        (changes, plan.tokens)
    };
    submit(&mut scheduler, 0, 10, 11);
    while scheduler.is_reading_prompt(0) || scheduler.running() == 0 {
        step(&mut scheduler);
    }
    assert_eq!(scheduler.tokens(0).len(), 13);
    submit(&mut scheduler, 1, 18, 70);
    submit(&mut scheduler, 2, 20, 80);
    submit(&mut scheduler, 3, 20, 90);
    for _ in 0..6 {
        assert_eq!(step(&mut scheduler), (vec![], vec![1, 3, 0, 0]));
    }
    assert_eq!(scheduler.tokens(0), (1..=19).collect::<Vec<_>>());
    let (changes, tokens) = step(&mut scheduler);
    let copy = RowChange::Copy {
        source: 0,
        destination: 2,
        tokens: 18,
    };
    assert_eq!((changes, tokens), (vec![copy], vec![1, 3, 0, 0]));
    // Two tokens lead to the pause at 20, where the last request copies; the
    // leader has finished its prompt meanwhile.
    assert_eq!(step(&mut scheduler), (vec![], vec![1, 1, 2, 0]));
    let copy = RowChange::Copy {
        source: 0,
        destination: 3,
        tokens: 20,
    };
    assert_eq!(step(&mut scheduler).0, [copy]);
}
