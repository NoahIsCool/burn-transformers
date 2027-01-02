//! The engine against every request running alone.
//!
//! The defining property: for random arrival times, prompts, settings, slot
//! counts, chunk sizes, and cancellations, every request receives the tokens
//! that [`generate_causal`](crate::generate_causal) gives it alone. It is
//! checked on every architecture family, recurrent and sliding-window models
//! included. All raw scores are compared, too, within
//! [`TOLERANCE`]; fixtures use decisive choices only (see
//! [`test_support`](crate::serving::test_support)).

use std::collections::VecDeque;

use proptest::{prelude::*, test_runner::TestRunner};

use super::*;
use crate::{
    FinishReason,
    models::auto::tests::{tiny_auto_causal_models, tiny_modular},
    models::{custom::ModularCausalLm, shared::test_support::deterministic_parameters},
    serving::{
        device::tests::exclusively,
        test_support::{
            Alone, Faults, FaultyModel, POISON, Symptom, TOLERANCE, TestBackend, alone, cases_or,
            set_faults, settings,
        },
    },
};

/// Weights of every model.
const SEED: u64 = 147;
/// Tokens per row; every fixture supports at least 32.
const CONTEXT: usize = 28;
/// Token IDs in prompts are below this, which every vocabulary contains.
const TOKENS: u32 = 32;

/// One request of a scenario.
#[derive(Debug, Clone)]
struct Arrival {
    /// Engine steps between the previous arrival and this one.
    after: usize,
    /// Prompt tokens taken from the beginning that the scenario's prompts share.
    shared: usize,
    /// Prompt tokens of its own.
    own: usize,
    /// Seed of its own tokens.
    seed: u64,
    /// Sampling and stopping settings.
    generation: GenerationConfig,
    /// Number of generated tokens after which the caller cancels it.
    cancel: Option<usize>,
}

/// Sizes of an engine and the requests it receives.
#[derive(Debug, Clone)]
struct Scenario {
    /// The engine.
    config: EngineConfig,
    /// Seed of the shared beginning.
    beginning: u64,
    /// The requests, in order of arrival.
    arrivals: Vec<Arrival>,
}

/// Generates engine sizes from one slot to more slots than requests.
fn engine_config(vocabulary_size: usize) -> impl Strategy<Value = EngineConfig> {
    (
        (1..=5_usize, 0..=2_usize, 0..=3_usize),
        3..=16_usize,
        prop_oneof![3 => 1..=6_usize, 1 => Just(usize::MAX)],
        prop_oneof![
            Just(None),
            Just(Some(0)),
            (1..=20_usize).prop_map(Some),
            Just(Some(1000))
        ],
    )
        .prop_map(
            move |((slots, spare_rows, queue), prompt_tokens, minimum_reuse, call_overhead)| {
                EngineConfig {
                    slots,
                    spare_rows,
                    queue,
                    prompt_tokens,
                    minimum_reuse,
                    call_overhead,
                    ..EngineConfig::new(vocabulary_size, CONTEXT)
                }
            },
        )
}

/// Generates scenarios of up to seven requests.
fn scenario(vocabulary_size: usize) -> impl Strategy<Value = Scenario> {
    let arrival = (
        prop_oneof![2 => Just(0), 1 => 1..=4_usize],
        prop_oneof![1 => Just(0), 2 => 1..=12_usize],
        1..=9_usize,
        any::<u64>(),
        settings(TOKENS),
        prop_oneof![5 => Just(None), 1 => (0..=3_usize).prop_map(Some)],
    )
        .prop_map(|(after, shared, own, seed, generation, cancel)| Arrival {
            after,
            shared,
            own,
            seed,
            generation,
            cancel,
        });
    (
        engine_config(vocabulary_size),
        any::<u64>(),
        prop::collection::vec(arrival, 1..=7),
    )
        .prop_map(|(config, beginning, arrivals)| Scenario {
            config,
            beginning,
            arrivals,
        })
}

/// Returns token `index` of the stream named `seed`.
fn stream_token(seed: u64, index: usize) -> u32 {
    (crate::generation::splitmix64_uniform(seed, index as u64) * TOKENS as f32) as u32
}

/// A request with a decisive answer.
struct Fixture {
    /// Prompt.
    prompt: Vec<u32>,
    /// Arrival time, settings, and cancellation.
    arrival: Arrival,
    /// The answer it gets alone.
    alone: Alone,
}

/// Finds a prompt of the wanted shape whose answer is decisive.
fn fixture<M: CausalLanguageModel<TestBackend>>(
    model: &M,
    vocabulary_size: usize,
    beginning: u64,
    arrival: &Arrival,
) -> Option<Fixture> {
    (0..20).find_map(|attempt| {
        let shared = (0..arrival.shared).map(|index| stream_token(beginning, index));
        let own = (0..arrival.own)
            .map(|index| stream_token(arrival.seed.wrapping_add(attempt), 100 + index));
        let prompt: Vec<u32> = shared.chain(own).collect();
        let alone = alone(
            model,
            vocabulary_size,
            CONTEXT,
            &prompt,
            &arrival.generation,
        );
        alone.decisive.then(|| Fixture {
            prompt,
            arrival: arrival.clone(),
            alone,
        })
    })
}

/// What a request has received so far.
#[derive(Debug, Default)]
struct Received {
    /// Whether [`Event::Started`] arrived, and with how many reused tokens.
    started: Option<usize>,
    /// Generated tokens.
    token_ids: Vec<u32>,
    /// Their log probabilities.
    log_probabilities: Vec<f64>,
    /// Why it finished.
    finish_reason: Option<FinishReason>,
}

/// What a run covered, to prove that the property is not vacuous.
#[derive(Debug, Default, Clone, Copy)]
struct Coverage {
    /// Requests compared to their complete answer.
    requests: usize,
    /// Requests without a decisive prompt.
    skipped: usize,
    /// Model calls with more than one row.
    shared_calls: usize,
    /// Prompt tokens taken from other rows.
    reused_tokens: usize,
    /// Exchanges of rows.
    row_swaps: u64,
}

/// Runs a scenario and compares every request with its answer alone.
fn check<M: CausalLanguageModel<TestBackend>>(
    name: &str,
    model: &M,
    vocabulary_size: usize,
    scenario: &Scenario,
) -> Coverage {
    let mut coverage = Coverage::default();
    let mut pending: VecDeque<Fixture> = scenario
        .arrivals
        .iter()
        .filter_map(|arrival| fixture(model, vocabulary_size, scenario.beginning, arrival))
        .collect();
    coverage.skipped = scenario.arrivals.len() - pending.len();
    let complete = pending
        .iter()
        .all(|fixture| fixture.arrival.cancel.is_none());
    let prompt_tokens: usize = pending.iter().map(|fixture| fixture.prompt.len()).sum();
    let mut engine = Engine::new(model, scenario.config.clone(), &Default::default()).unwrap();
    let mut active: HashMap<RequestId, (Fixture, Received)> = HashMap::new();
    let mut since_arrival = 0;
    let mut generated = 0;
    let mut canceled = 0;
    loop {
        while let Some(next) = pending.front()
            && (since_arrival >= next.arrival.after || engine.is_idle())
        {
            let request = Request::new(next.prompt.clone(), next.arrival.generation.clone());
            match engine.submit(request) {
                Ok(id) => {
                    let fixture = pending.pop_front().unwrap();
                    active.insert(id, (fixture, Received::default()));
                    since_arrival = 0;
                }
                Err(SubmitError::QueueFull { waiting }) => {
                    assert_eq!(waiting, engine.waiting());
                    assert!(waiting >= scenario.config.queue);
                    break;
                }
                Err(error) => panic!("{name}: {error}"),
            }
        }
        let wanted: Vec<RequestId> = active
            .iter()
            .filter(|(_, (fixture, received))| {
                fixture
                    .arrival
                    .cancel
                    .is_some_and(|count| received.token_ids.len() >= count)
            })
            .map(|(&id, _)| id)
            .collect();
        for id in wanted {
            assert!(engine.cancel(id));
            assert!(!engine.cancel(id));
            active.remove(&id);
            canceled += 1;
        }
        if engine.is_idle() {
            assert!(active.is_empty(), "{name}: requests were lost");
            if pending.is_empty() {
                break;
            }
            continue;
        }
        since_arrival += 1;
        let mut events = Vec::new();
        let scores = engine.advance_rows(&mut events).unwrap();
        coverage.shared_calls += scores
            .calls
            .iter()
            .filter(|call| call.dims()[0] > 1)
            .count();
        for (&row, &(call, place)) in scores.due.iter().zip(&scores.places) {
            let id = engine.scheduler.request(row).unwrap();
            let (fixture, received) = &active[&id];
            let actual: Vec<f32> = scores.calls[call]
                .clone()
                .narrow(0, place, 1)
                .into_data()
                .to_vec()
                .unwrap();
            let expected = &fixture.alone.scores[received.token_ids.len()];
            for (token, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    f64::from(actual - expected).abs() <= TOLERANCE,
                    "{name}: {id:?}, step {}, score of token {token}: {actual} instead of {expected}",
                    received.token_ids.len()
                );
            }
        }
        engine.emit(scores, &mut events).unwrap();
        for event in events {
            let id = event.request();
            let (fixture, received) = active.get_mut(&id).unwrap();
            let closes = event.closes();
            match event {
                Event::Started { reused_tokens, .. } => {
                    assert!(reused_tokens + 2 <= fixture.prompt.len() || reused_tokens == 0);
                    assert_eq!(received.started.replace(reused_tokens), None);
                    coverage.reused_tokens += reused_tokens;
                }
                Event::Token {
                    step,
                    token_id,
                    log_probability,
                    finish_reason,
                    ..
                } => {
                    assert!(received.started.is_some());
                    assert_eq!(step, received.token_ids.len());
                    received.token_ids.push(token_id);
                    received.log_probabilities.push(log_probability);
                    received.finish_reason = finish_reason;
                    generated += 1;
                }
                Event::Failed { error, .. } => panic!("{name}: {id:?} failed: {error}"),
            }
            assert_eq!(closes, received.finish_reason.is_some());
            if closes {
                let (fixture, received) = active.remove(&id).unwrap();
                compare(name, &fixture, &received);
                coverage.requests += 1;
            }
        }
    }
    let statistics = engine.statistics();
    assert_eq!(statistics.generated_tokens, generated);
    assert_eq!(statistics.finished_requests, coverage.requests as u64);
    assert_eq!(statistics.canceled_requests, canceled);
    assert_eq!(statistics.failed_requests, 0);
    assert_eq!(statistics.reused_tokens, coverage.reused_tokens as u64);
    if complete {
        assert_eq!(
            statistics.prompt_tokens + statistics.reused_tokens,
            prompt_tokens as u64
        );
    }
    coverage.row_swaps = statistics.row_swaps;
    coverage
}

/// Compares a finished request with its answer alone.
fn compare(name: &str, fixture: &Fixture, received: &Received) {
    let Fixture {
        prompt,
        arrival,
        alone,
    } = fixture;
    let context = format!("{name}: prompt {prompt:?}, {:?}", arrival.generation);
    assert_eq!(received.token_ids, alone.token_ids, "{context}");
    assert_eq!(
        received.finish_reason.as_ref(),
        Some(&alone.finish_reason),
        "{context}"
    );
    // A log probability is a score minus the log-sum of all scores, each of
    // which processing may have scaled.
    let penalty = arrival.generation.repetition_penalty;
    let scale = penalty.max(1.0 / penalty) / arrival.generation.temperature.min(1.0);
    for (actual, expected) in received
        .log_probabilities
        .iter()
        .zip(&alone.log_probabilities)
    {
        assert!(
            (actual - expected).abs() <= 2.0 * TOLERANCE * scale,
            "{context}: {actual} instead of {expected}"
        );
    }
}

/// Checks random scenarios on one fixture of the registry.
fn check_random_scenarios(wanted: &str) {
    let device = Default::default();
    if wanted == "modular" {
        let spec = tiny_modular();
        let vocabulary_size = spec.vocabulary_size;
        let model = ModularCausalLm::<TestBackend>::init(spec, &device).unwrap();
        run_scenarios(
            wanted,
            &deterministic_parameters(model, SEED),
            vocabulary_size,
        );
        return;
    }
    let (_, model) = tiny_auto_causal_models(&device)
        .into_iter()
        .find(|(name, _)| *name == wanted)
        .unwrap_or_else(|| panic!("no fixture is called {wanted}"));
    let model = deterministic_parameters(model, SEED);
    let vocabulary_size = model.config().vocabulary_size();
    run_scenarios(wanted, &model, vocabulary_size);
}

/// Checks random scenarios on one model and that they covered something.
fn run_scenarios<M: CausalLanguageModel<TestBackend>>(
    name: &str,
    model: &M,
    vocabulary_size: usize,
) {
    let total = std::cell::Cell::new(Coverage::default());
    TestRunner::new(cases_or(12))
        .run(&scenario(vocabulary_size), |scenario| {
            let covered = check(name, model, vocabulary_size, &scenario);
            let mut sum = total.get();
            sum.requests += covered.requests;
            sum.skipped += covered.skipped;
            sum.shared_calls += covered.shared_calls;
            sum.reused_tokens += covered.reused_tokens;
            sum.row_swaps += covered.row_swaps;
            total.set(sum);
            Ok(())
        })
        .unwrap_or_else(|failure| panic!("{name}: {failure}"));
    let total = total.get();
    println!("{name}: {total:?}");
    assert!(total.requests > 2 * total.skipped, "{name}: {total:?}");
}

/// Declares the defining test for each fixture.
macro_rules! every_request_is_answered_as_alone {
    ($($test:ident: $name:literal),+ $(,)?) => {
        /// Fixtures that have a test below.
        const TESTED: &[&str] = &[$($name),+];

        $(
            /// Random scenarios on this fixture give every request its answer alone.
            #[test]
            fn $test() {
                check_random_scenarios($name);
            }
        )+
    };
}

every_request_is_answered_as_alone! {
    qwen3_5_answers_as_alone: "Qwen3.5",
    qwen3_moe_answers_as_alone: "Qwen3-MoE",
    deepseek_v2_answers_as_alone: "DeepSeek-V2",
    muse_glimmer_answers_as_alone: "Muse Glimmer",
    nemotron_h_answers_as_alone: "Nemotron-H",
    llama_3_answers_as_alone: "Llama 3",
    mistral_sliding_answers_as_alone: "Mistral sliding",
    smollm3_answers_as_alone: "SmolLM3",
    gemma_2_answers_as_alone: "Gemma 2",
    gemma_3_answers_as_alone: "Gemma 3 text",
    gpt_oss_answers_as_alone: "gpt-oss",
    modular_answers_as_alone: "modular",
}

/// A new registry fixture needs its line in the list above.
#[test]
fn every_fixture_is_served() {
    let mut fixtures: Vec<&str> = tiny_auto_causal_models(&Default::default())
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    fixtures.push("modular");
    assert_eq!(fixtures, TESTED);
}

/// Vocabulary of the faulty model.
const FAULTY_VOCABULARY: usize = 96;

/// Greedy settings with a token limit.
fn greedy(max_new_tokens: usize) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        ..Default::default()
    }
}

/// Returns an engine with two slots in which prompts of other lengths need other calls.
fn faulty_engine(
    model: &FaultyModel<TestBackend>,
) -> Engine<TestBackend, &FaultyModel<TestBackend>> {
    let config = EngineConfig {
        slots: 2,
        call_overhead: Some(0),
        ..EngineConfig::new(FAULTY_VOCABULARY, CONTEXT)
    };
    Engine::new(model, config, &Default::default()).unwrap()
}

/// Everything a request received.
#[derive(Debug, Default)]
struct Outcome {
    /// Generated tokens.
    token_ids: Vec<u32>,
    /// Message of the error that ended it.
    error: Option<String>,
    /// Number of closing events.
    closed: usize,
}

/// Adds an event to the outcome of its request.
fn record(outcomes: &mut HashMap<RequestId, Outcome>, event: Event) {
    let outcome = outcomes.entry(event.request()).or_default();
    assert_eq!(outcome.closed, 0, "{event:?} after the closing event");
    outcome.closed += usize::from(event.closes());
    match event {
        Event::Started { .. } => {}
        Event::Token { token_id, .. } => outcome.token_ids.push(token_id),
        Event::Failed { error, .. } => outcome.error = Some(error.to_string()),
    }
}

/// Prompt of the request that runs when a fault strikes.
const RUNNING: [u32; 3] = [1, 2, 3];
/// Prompt of the request that waits for a slot meanwhile.
const WAITING: [u32; 3] = [8, 9, 10];

/// Lets a prompt call meet `faults` while one request runs and one waits.
///
/// Returns the outcomes of the running, the poisoned, and the waiting request,
/// the failures counted, and why a later request is refused, if it is.
fn run_with_faults(faults: Faults) -> ([Outcome; 3], u64, Option<String>) {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let mut engine = faulty_engine(&model);
    let _guard = (faults.symptom == Symptom::SilentLoss).then(exclusively);
    if faults.symptom == Symptom::SilentLoss {
        // Flex has no device thread, so its watch would count nothing.
        engine.watch = DeviceWatch::start(&Default::default()).with_hook();
    }
    let mut outcomes = HashMap::new();
    let prompts = [&RUNNING[..], &[4, POISON, 5, 6, 7], &WAITING[..]];
    let mut ids = Vec::new();
    for (index, prompt) in prompts.into_iter().enumerate() {
        ids.push(
            engine
                .submit(Request::new(prompt.to_vec(), greedy(6)))
                .unwrap(),
        );
        if index == 0 {
            for event in engine.step() {
                record(&mut outcomes, event);
            }
        }
    }
    set_faults(faults);
    engine.run(|event| record(&mut outcomes, event));
    set_faults(Faults::default());
    let refusal = engine
        .submit(Request::new(vec![1], greedy(1)))
        .err()
        .map(|error| error.to_string());
    assert_eq!(engine.failure().is_some(), refusal.is_some());
    let failures = engine.statistics().failed_requests;
    let outcomes: Vec<Outcome> = ids
        .iter()
        .map(|id| outcomes.remove(id).expect("every request is answered"))
        .collect();
    (outcomes.try_into().unwrap(), failures, refusal)
}

/// The answer of a prompt alone, as [`run_with_faults`] asks for it.
fn undisturbed(prompt: &[u32]) -> Vec<u32> {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    alone(&model, FAULTY_VOCABULARY, CONTEXT, prompt, &greedy(6)).token_ids
}

/// A failed model call ends the request in it; its neighbours never notice.
#[test]
fn a_failed_call_ends_only_its_requests() {
    let (outcomes, failures, refusal) = run_with_faults(Faults {
        call: true,
        ..Default::default()
    });
    let [running, poisoned, waiting] = outcomes;
    assert_eq!(running.token_ids, undisturbed(&RUNNING));
    assert_eq!(running.error, None);
    assert!(poisoned.token_ids.is_empty());
    assert!(poisoned.error.unwrap().contains("injected fault"));
    // It took over the row that the failed call had already written to.
    assert_eq!(waiting.token_ids, undisturbed(&WAITING));
    assert_eq!(waiting.error, None);
    assert_eq!((failures, refusal), (1, None));
}

/// Scores that are no numbers end the request that they belong to, and no other.
#[test]
fn scores_that_are_no_numbers_end_only_their_request() {
    let (outcomes, failures, refusal) = run_with_faults(Faults {
        scores: true,
        ..Default::default()
    });
    let [running, poisoned, waiting] = outcomes;
    assert_eq!(running.token_ids, undisturbed(&RUNNING));
    assert!(poisoned.token_ids.is_empty());
    let error = poisoned.error.unwrap();
    assert!(error.contains("non-finite"), "{error}");
    assert_eq!(waiting.token_ids, undisturbed(&WAITING));
    assert_eq!((running.error, waiting.error), (None, None));
    assert_eq!((failures, refusal), (1, None));
}

/// A device reports failures late or not at all, so they end every running request.
#[test]
fn a_device_failure_restarts_the_engine() {
    for symptom in [Symptom::DeviceError, Symptom::SilentLoss] {
        let (outcomes, failures, refusal) = run_with_faults(Faults {
            call: true,
            symptom,
            ..Default::default()
        });
        let [running, poisoned, waiting] = outcomes;
        assert!(undisturbed(&RUNNING).starts_with(&running.token_ids));
        assert!(running.error.unwrap().contains("injected fault"));
        // No token was chosen from what the failed call left behind.
        assert!(poisoned.token_ids.is_empty(), "{symptom:?}");
        assert!(poisoned.error.unwrap().contains("injected fault"));
        assert_eq!(waiting.token_ids, undisturbed(&WAITING));
        assert_eq!((failures, refusal), (2, None), "{symptom:?}");
    }
}

/// A failed read is recognized inside the error of a hook as well.
#[test]
fn errors_tell_whether_the_device_may_have_failed() {
    let read = || Error::BackendCapability("failed to read".into());
    let point = "decoder.layers.0.output";
    for (error, expected) in [
        (read(), true),
        (Error::intervention_caused_by(point, "hook", read()), true),
        (Error::Cache("full".into()), false),
        (Error::shape("hidden", "[1, 2]", "[2, 1]"), false),
        (Error::intervention(point, "hook"), false),
        (
            Error::intervention_caused_by(point, "hook", Error::Cache("full".into())),
            false,
        ),
    ] {
        assert_eq!(may_come_from_device(&error), expected, "{error}");
    }
}

/// If a failed row cannot be emptied, all rows are given up, but not the queue.
#[test]
fn rows_that_cannot_be_emptied_restart_the_engine() {
    let (outcomes, failures, refusal) = run_with_faults(Faults {
        call: true,
        clear: true,
        ..Default::default()
    });
    let [running, poisoned, waiting] = outcomes;
    assert!(undisturbed(&RUNNING).starts_with(&running.token_ids));
    assert!(running.error.unwrap().contains("injected fault"));
    assert!(poisoned.error.unwrap().contains("injected fault"));
    assert_eq!(waiting.token_ids, undisturbed(&WAITING));
    assert_eq!((failures, refusal), (2, None));
}

/// A state that did not take in the computed tokens is noticed at once.
#[test]
fn a_call_that_computes_nothing_restarts_the_engine() {
    let (outcomes, failures, refusal) = run_with_faults(Faults {
        idle_call: true,
        ..Default::default()
    });
    let [running, poisoned, waiting] = outcomes;
    for outcome in [running, poisoned] {
        let error = outcome.error.unwrap();
        assert!(error.contains("tokens per row"), "{error}");
    }
    assert_eq!(waiting.token_ids, undisturbed(&WAITING));
    assert_eq!((failures, refusal), (2, None));
}

/// Without a working state every request fails and new ones are refused.
#[test]
fn an_engine_that_cannot_restart_refuses_requests() {
    for symptom in [Symptom::Refusal, Symptom::SilentLoss] {
        let (outcomes, failures, refusal) = run_with_faults(Faults {
            call: true,
            clear: true,
            reset: true,
            symptom,
            ..Default::default()
        });
        for outcome in outcomes {
            assert!(outcome.error.unwrap().contains("injected fault"));
        }
        assert_eq!(failures, 3);
        let refusal = refusal.unwrap();
        assert!(refusal.contains("decode state failed"), "{refusal}");
    }
}

/// A failed copy of a shared beginning gives up the rows, not the queue.
#[test]
fn a_failed_copy_restarts_the_engine() {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let mut engine = Engine::new(
        &model,
        EngineConfig {
            slots: 2,
            minimum_reuse: 2,
            ..EngineConfig::new(FAULTY_VOCABULARY, CONTEXT)
        },
        &Default::default(),
    )
    .unwrap();
    let mut outcomes = HashMap::new();
    let beginning = [1, 2, 3, 4, 5, 6];
    let first = engine
        .submit(Request::new(beginning.to_vec(), greedy(6)))
        .unwrap();
    for event in engine.step() {
        record(&mut outcomes, event);
    }
    let second = [&beginning[..], &[7, 8]].concat();
    let second = engine.submit(Request::new(second, greedy(6))).unwrap();
    let waiting = engine
        .submit(Request::new(WAITING.to_vec(), greedy(6)))
        .unwrap();
    set_faults(Faults {
        copy: true,
        ..Default::default()
    });
    engine.run(|event| record(&mut outcomes, event));
    set_faults(Faults::default());
    for id in [first, second] {
        let error = outcomes[&id].error.as_ref().unwrap();
        assert!(error.contains("injected fault"), "{error}");
    }
    assert_eq!(outcomes[&waiting].token_ids, undisturbed(&WAITING));
}

/// A state without the row operations is refused before any request arrives.
#[test]
fn states_without_row_operations_are_refused() {
    let model = FaultyModel::new();
    for faults in [
        Faults {
            clear: true,
            ..Default::default()
        },
        Faults {
            copy: true,
            ..Default::default()
        },
    ] {
        set_faults(faults);
        let config = EngineConfig::new(FAULTY_VOCABULARY, CONTEXT);
        let error = Engine::new(&model, config, &Default::default()).unwrap_err();
        assert!(error.to_string().contains("injected fault"), "{error}");
    }
    set_faults(Faults::default());
}

/// Scores of another width than configured fail requests, not the engine.
#[test]
fn a_wrong_vocabulary_size_is_reported_per_request() {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let config = EngineConfig::new(FAULTY_VOCABULARY - 1, CONTEXT);
    let mut engine = Engine::new(&model, config, &Default::default()).unwrap();
    for _ in 0..2 {
        let id = engine.submit(Request::new(vec![1, 2], greedy(2))).unwrap();
        let mut outcomes = HashMap::new();
        engine.run(|event| record(&mut outcomes, event));
        let error = outcomes[&id].error.as_ref().unwrap();
        assert!(error.contains("serving.model_logits"), "{error}");
    }
}

/// Requests are checked on arrival, and the longest possible one is served.
#[test]
fn requests_are_validated_on_arrival() {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let mut engine = faulty_engine(&model);
    let mut refused = |prompt: Vec<u32>, generation: GenerationConfig| {
        engine.submit(Request::new(prompt, generation)).unwrap_err()
    };
    let error = refused(vec![], greedy(1));
    assert!(matches!(error, SubmitError::Invalid(_)), "{error}");
    let error = refused(vec![1, FAULTY_VOCABULARY as u32], greedy(1));
    assert!(error.to_string().contains("position 1"), "{error}");
    let error = refused(vec![1], greedy(0));
    assert!(matches!(error, SubmitError::Invalid(_)), "{error}");
    let error = refused(
        vec![1],
        GenerationConfig {
            top_k: Some(FAULTY_VOCABULARY + 1),
            ..greedy(1)
        },
    );
    assert!(matches!(error, SubmitError::Invalid(_)), "{error}");
    for limit in [CONTEXT - 20 + 2, usize::MAX] {
        let error = refused(vec![1; 20], greedy(limit));
        assert!(
            matches!(
                error,
                SubmitError::TooLong { prompt: 20, max_new_tokens, context: CONTEXT }
                    if max_new_tokens == limit
            ),
            "{error}"
        );
    }
    assert!(engine.is_idle());
    // The last token never enters the state, so one more than the free places fits.
    let id = engine
        .submit(Request::new(vec![1; 20], greedy(CONTEXT - 20 + 1)))
        .unwrap();
    let mut outcomes = HashMap::new();
    engine.run(|event| record(&mut outcomes, event));
    assert_eq!(outcomes[&id].token_ids.len(), CONTEXT - 20 + 1);
    assert_eq!(outcomes[&id].error, None);
}

/// A full queue refuses requests until a slot is free again.
#[test]
fn a_full_queue_refuses_requests() {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let config = EngineConfig {
        slots: 1,
        queue: 1,
        ..EngineConfig::new(FAULTY_VOCABULARY, CONTEXT)
    };
    let mut engine = Engine::new(&model, config, &Default::default()).unwrap();
    let request = || Request::new(vec![1, 2], greedy(2));
    engine.submit(request()).unwrap();
    engine.submit(request()).unwrap();
    let error = engine.submit(request()).unwrap_err();
    assert!(
        matches!(error, SubmitError::QueueFull { waiting: 2 }),
        "{error}"
    );
    engine.step();
    assert_eq!((engine.running(), engine.waiting()), (1, 1));
    assert!(engine.submit(request()).is_err());
    engine.step();
    engine.step();
    assert!(engine.submit(request()).is_ok());
    engine.run(|_| {});
    assert_eq!(engine.statistics().finished_requests, 3);
}

/// A canceled request is silent, and its slot goes to the next one.
#[test]
fn canceling_frees_the_slot() {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let config = EngineConfig {
        slots: 1,
        ..EngineConfig::new(FAULTY_VOCABULARY, CONTEXT)
    };
    let mut engine = Engine::new(&model, config, &Default::default()).unwrap();
    let first = engine
        .submit(Request::new(RUNNING.to_vec(), greedy(20)))
        .unwrap();
    let second = engine.submit(Request::new(vec![5, 6], greedy(2))).unwrap();
    let third = engine
        .submit(Request::new(WAITING.to_vec(), greedy(6)))
        .unwrap();
    assert!(engine.step().iter().all(|event| event.request() == first));
    // One is running, the other still waits.
    assert!(engine.cancel(first));
    assert!(engine.cancel(second));
    assert!(!engine.cancel(second));
    let mut outcomes = HashMap::new();
    engine.run(|event| record(&mut outcomes, event));
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[&third].token_ids, undisturbed(&WAITING));
    let statistics = engine.statistics();
    assert_eq!(statistics.canceled_requests, 2);
    assert_eq!(statistics.finished_requests, 1);
}

/// The CPU backend reads a prompt in a call of its own, where another pads the running requests.
#[test]
fn the_cost_of_a_call_depends_on_the_backend() {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let calls = |call_overhead| {
        let config = EngineConfig {
            slots: 3,
            call_overhead,
            ..EngineConfig::new(FAULTY_VOCABULARY, CONTEXT)
        };
        let mut engine = Engine::new(&model, config, &Default::default()).unwrap();
        // The second request arrives after the first of four steps.
        engine.submit(Request::new(vec![1, 2], greedy(4))).unwrap();
        engine.step();
        engine
            .submit(Request::new(vec![3, 4, 5, 6], greedy(3)))
            .unwrap();
        engine.run(|_| {});
        let statistics = engine.statistics();
        assert_eq!(statistics.steps, 4);
        statistics.model_calls
    };
    assert_eq!(calls(None), 1 + 2 + 2);
    assert_eq!(calls(Some(0)), 1 + 2 + 2);
    assert_eq!(calls(Some(64)), 4);
    #[cfg(feature = "autodiff")]
    assert_eq!(
        usual_call_overhead::<burn::backend::Autodiff<TestBackend>>(&Default::default()),
        64
    );
}

/// Sizes that make no sense, or that the model does not support, are refused.
#[test]
fn configurations_are_validated() {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let valid = EngineConfig::new(FAULTY_VOCABULARY, CONTEXT);
    for (field, config) in [
        (
            "serving.vocabulary_size",
            EngineConfig {
                vocabulary_size: 0,
                ..valid.clone()
            },
        ),
        (
            "serving.context",
            EngineConfig {
                context: 0,
                ..valid.clone()
            },
        ),
        (
            "serving.slots",
            EngineConfig {
                slots: 0,
                ..valid.clone()
            },
        ),
        (
            "serving.prompt_tokens",
            EngineConfig {
                prompt_tokens: 2,
                ..valid.clone()
            },
        ),
        (
            "serving.spare_rows",
            EngineConfig {
                spare_rows: usize::MAX,
                ..valid.clone()
            },
        ),
        // The model has 64 positions.
        (
            "64",
            EngineConfig {
                context: 65,
                ..valid.clone()
            },
        ),
    ] {
        let error = Engine::new(&model, config, &Default::default()).unwrap_err();
        assert!(error.to_string().contains(field), "{field}: {error}");
    }
    let engine = Engine::new(&model, valid.clone(), &Default::default()).unwrap();
    assert_eq!(engine.config(), &valid);
}

/// An engine owns, shares, or borrows its model, and can move to another thread.
#[test]
fn engines_accept_any_pointer_and_can_change_threads() {
    set_faults(Faults::default());
    let config = EngineConfig::new(FAULTY_VOCABULARY, CONTEXT);
    let device = Default::default();
    let mut owning =
        Engine::<TestBackend, _>::new(Box::new(FaultyModel::new()), config.clone(), &device)
            .unwrap();
    let shared = Arc::new(FaultyModel::new());
    let mut sharing = Engine::<TestBackend, _>::new(Arc::clone(&shared), config, &device).unwrap();
    let request = || Request::new(WAITING.to_vec(), greedy(6));
    let id = owning.submit(request()).unwrap();
    assert_eq!(sharing.submit(request()).unwrap(), id);
    let mut outcomes = HashMap::new();
    owning.run(|event| record(&mut outcomes, event));
    let elsewhere = std::thread::spawn(move || {
        let mut outcomes = HashMap::new();
        sharing.run(|event| record(&mut outcomes, event));
        outcomes.remove(&id).unwrap()
    })
    .join()
    .unwrap();
    assert_eq!(outcomes[&id].token_ids, undisturbed(&WAITING));
    assert_eq!(elsewhere.token_ids, outcomes[&id].token_ids);
}

/// A repeated beginning is copied, and the copy is reported.
#[test]
fn reused_tokens_are_reported() {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let config = EngineConfig {
        minimum_reuse: 4,
        ..EngineConfig::new(FAULTY_VOCABULARY, CONTEXT)
    };
    let mut engine = Engine::new(&model, config, &Default::default()).unwrap();
    let prompt: Vec<u32> = (1..=10).collect();
    let mut reused = Vec::new();
    for _ in 0..2 {
        engine
            .submit(Request::new(prompt.clone(), greedy(2)))
            .unwrap();
        engine.run(|event| {
            if let Event::Started { reused_tokens, .. } = event {
                reused.push(reused_tokens);
            }
        });
    }
    // The last two tokens are always computed.
    assert_eq!(reused, [0, 8]);
    let statistics = engine.statistics();
    assert_eq!(
        (statistics.prompt_tokens, statistics.reused_tokens),
        (12, 8)
    );
}

/// Requests that go on in distant rows are brought together and share their calls.
#[test]
fn distant_requests_share_calls() {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let config = EngineConfig {
        slots: 2,
        spare_rows: 3,
        minimum_reuse: 4,
        call_overhead: Some(0),
        ..EngineConfig::new(FAULTY_VOCABULARY, CONTEXT)
    };
    let mut engine = Engine::new(&model, config, &Default::default()).unwrap();
    let prompt = |number: u32, end: &[u32]| -> Vec<u32> {
        (10 * number + 2..10 * number + 8)
            .chain(end.iter().copied())
            .collect()
    };
    // Five finished conversations, one in each row.
    for number in 1..=5 {
        engine
            .submit(Request::new(prompt(number, &[]), greedy(1)))
            .unwrap();
        engine.run(|_| ());
    }
    let before = engine.statistics();
    assert_eq!((before.row_swaps, before.reused_tokens), (0, 0));

    // The first and the last one go on.
    let longer = [1, 5].map(|number| prompt(number, &[71, 72, 73]));
    let ids = longer.clone().map(|prompt| {
        engine
            .submit(Request::new(prompt, greedy(6)))
            .expect("the queue has room")
    });
    let mut outcomes = HashMap::new();
    engine.run(|event| record(&mut outcomes, event));
    let after = engine.statistics();
    assert_eq!(after.row_swaps, 1);
    assert_eq!(after.reused_tokens, 2 * 6);
    assert_eq!(after.steps - before.steps, 6);
    assert_eq!(after.model_calls - before.model_calls, 6);
    for (id, prompt) in ids.iter().zip(&longer) {
        assert_eq!(outcomes[id].token_ids, undisturbed(prompt));
    }

    // The conversation that made room is still there.
    engine
        .submit(Request::new(prompt(4, &[71, 72, 73]), greedy(1)))
        .unwrap();
    engine.run(|_| ());
    assert_eq!(engine.statistics().reused_tokens, 3 * 6);
}

/// Without requests a step does nothing, and the summary shows the load.
#[test]
fn idle_engines_do_nothing() {
    set_faults(Faults::default());
    let model = FaultyModel::new();
    let mut engine = faulty_engine(&model);
    assert!(engine.is_idle());
    assert!(engine.step().is_empty());
    assert_eq!(engine.statistics(), EngineStatistics::default());
    engine.submit(Request::new(vec![1, 2], greedy(3))).unwrap();
    let summary = format!("{engine:?}");
    assert!(summary.contains("running: 0, waiting: 1"), "{summary}");
}
