//! Helpers shared by the serving tests.
//!
//! The reference of every request is the request alone: one row, the whole
//! prompt in one call, then one token per call, exactly as
//! [`generate_causal`] does it. [`alone`] checks itself against that function
//! and adds what the function does not return: the raw scores before every
//! token, and whether the choice is *decisive*.
//!
//! # Decisive choices
//!
//! In a batch the same scores come out with other rounding. If every raw
//! score is off by at most [`TOLERANCE`], a decisive choice stays the same, so
//! a fixture made of decisive choices must give identical tokens. For greedy
//! selection the best two scores must be more than two (scaled) tolerances
//! apart, the rule that `RELEASE_GATES.md` uses for real checkpoints. For
//! sampling, no truncation boundary (top-k, top-p, min-p) and no boundary of
//! the cumulative distribution next to the random draw may lie that close.

use core::{cell::Cell, ops::Range};

use burn::{
    backend::flex::FlexDevice,
    module::Module,
    tensor::{Int, Tensor, TensorData, backend::Backend},
};
use proptest::{prelude::*, test_runner::Config};

use crate::{
    CausalGenerationRequest, CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput,
    DecodeState, Error, FinishReason, ForwardOptions, GenerationConfig, GenerationTracker,
    LogitsProcessor, LogitsSelection, PenaltyScope, Result, SamplingStrategy, TokenHistory,
    cache::{CacheConfig, RowCopy},
    generate_causal,
    generation::{read_token_selection, splitmix64_uniform},
    models::{
        AutoCausalDecodeState, AutoCausalLm, auto::tests::tiny_auto_causal_models,
        shared::test_support::deterministic_parameters,
    },
    serving::device::tests::panic_on,
};

/// Backend of the serving tests.
pub(super) type TestBackend = burn::backend::Flex<f32, i32>;

/// Largest accepted difference between scores computed in a batch and alone.
///
/// The F32 tolerance of the tiny golden fixtures.
pub(super) const TOLERANCE: f64 = 1e-4;

/// Returns a property-test configuration with `cases` cases, or `PROPTEST_CASES` when set.
///
/// `Config::with_cases` would silently override the environment, so longer
/// runs could not be asked for.
pub(super) fn cases_or(cases: u32) -> Config {
    let defaults = Config::default();
    Config {
        failure_persistence: None,
        cases: match std::env::var_os("PROPTEST_CASES") {
            Some(_) => defaults.cases,
            None => cases,
        },
        ..defaults
    }
}

/// The answer of a request that runs alone.
#[derive(Debug, Clone)]
pub(super) struct Alone {
    /// Generated tokens.
    pub(super) token_ids: Vec<u32>,
    /// Log probability of each token after processing.
    pub(super) log_probabilities: Vec<f64>,
    /// Why generation ended.
    pub(super) finish_reason: FinishReason,
    /// Raw `[vocabulary]` scores before each token.
    pub(super) scores: Vec<Vec<f32>>,
    /// Whether scores off by [`TOLERANCE`] lead to the same tokens.
    pub(super) decisive: bool,
}

/// Runs a request alone, in a state of `capacity` tokens.
pub(super) fn alone<M: CausalLanguageModel<TestBackend>>(
    model: &M,
    vocabulary_size: usize,
    capacity: usize,
    prompt: &[u32],
    config: &GenerationConfig,
) -> Alone {
    let device = Default::default();
    let ids = |tokens: &[u32]| {
        let values: Vec<i64> = tokens.iter().map(|&token| i64::from(token)).collect();
        Tensor::from_data(TensorData::new(values, [1, tokens.len()]), &device)
    };
    let prompt_input = CausalLmInput::new(ids(prompt));
    let cache = CacheConfig::new(1, capacity).unwrap();
    let options = ForwardOptions {
        logits: LogitsSelection::Last,
        ..Default::default()
    };
    let untruncated = GenerationConfig {
        top_k: None,
        top_p: None,
        min_p: None,
        ..config.clone()
    };
    let processor = |config: &GenerationConfig| {
        LogitsProcessor::<TestBackend>::new(config.clone(), vocabulary_size, &device).unwrap()
    };
    let (processor, untruncated) = (processor(config), processor(&untruncated));
    let mut history =
        TokenHistory::from_token_rows(config, vocabulary_size, &[prompt], &[prompt.len()], &device)
            .unwrap();
    let mut tracker = GenerationTracker::new(config.clone(), vocabulary_size, 1).unwrap();
    let mut state = model.new_decode_state_for(cache, &device).unwrap();
    let mut answer = Alone {
        token_ids: Vec::new(),
        log_probabilities: Vec::new(),
        finish_reason: FinishReason::Length,
        scores: Vec::new(),
        decisive: true,
    };
    let mut output = model
        .prefill(prompt_input.clone(), &mut state, &options)
        .unwrap();
    loop {
        let raw = output.logits.squeeze_dim::<2>(1);
        answer.scores.push(raw.to_data().to_vec().unwrap());
        let processed = processor
            .process_with_history(raw.clone(), &history)
            .unwrap();
        let before = untruncated.process_with_history(raw, &history).unwrap();
        let host = |scores: Tensor<TestBackend, 2>| -> Vec<f64> {
            scores.into_data().iter::<f64>().collect()
        };
        let draw = splitmix64_uniform(config.seed, answer.token_ids.len() as u64);
        answer.decisive &= is_decisive(
            config,
            &host(before),
            &host(processed.clone()),
            f64::from(draw),
        );
        let selection = processor.select_with_log_probs(processed).unwrap();
        let (tokens, log_probabilities) = read_token_selection(selection, vocabulary_size).unwrap();
        answer.token_ids.push(tokens[0]);
        answer.log_probabilities.push(log_probabilities[0]);
        history.record(&tokens, &[true]).unwrap();
        if let Some(reason) = tracker.push(0, tokens[0]).unwrap() {
            answer.finish_reason = reason.clone();
            break;
        }
        let input = DecodeInput::new(ids(&tokens));
        output = model.decode(input, &mut state, &options).unwrap();
    }
    let request = CausalGenerationRequest {
        prompt: prompt_input,
        cache,
        generation: config.clone(),
        prefill_chunk_size: None,
        vocabulary_size,
    };
    let public = generate_causal(model, request).unwrap().sequences.remove(0);
    assert_eq!(public.token_ids, answer.token_ids);
    assert_eq!(public.log_probabilities, answer.log_probabilities);
    assert_eq!(public.finish_reason, answer.finish_reason);
    answer
}

/// Whether a choice survives an error of [`TOLERANCE`] in every raw score.
///
/// `scores` are processed without truncation, `kept` with it (removed scores
/// are `-inf`), and `draw` is the uniform number of the step.
fn is_decisive(config: &GenerationConfig, scores: &[f64], kept: &[f64], draw: f64) -> bool {
    // Processing multiplies a score by at most these factors.
    let penalty = config
        .repetition_penalty
        .max(1.0 / config.repetition_penalty);
    let mut ranked: Vec<f64> = scores.iter().copied().filter(|z| z.is_finite()).collect();
    ranked.sort_by(|left, right| right.total_cmp(left));
    let gap = |ranked: &[f64], count: usize| {
        ranked
            .get(count)
            .map_or(f64::INFINITY, |next| ranked[count - 1] - next)
    };
    if config.strategy == SamplingStrategy::Greedy {
        return gap(&ranked, 1) > 2.0 * TOLERANCE * penalty;
    }
    let error = 2.0 * TOLERANCE * penalty / config.temperature.min(1.0);
    if let Some(count) = config.top_k.filter(|&count| count < ranked.len()) {
        if gap(&ranked, count) <= error {
            return false;
        }
        ranked.truncate(count);
    }
    if let Some(mass) = config.top_p.filter(|&mass| mass < 1.0) {
        let probabilities = softmax(&ranked);
        let mut before = 0.0;
        let mut count = ranked.len();
        for (rank, probability) in probabilities.iter().enumerate() {
            if (before - mass).abs() <= error {
                return false;
            }
            if before >= mass {
                count = count.min(rank);
            }
            before += probability;
        }
        if gap(&ranked, count) <= error {
            return false;
        }
        ranked.truncate(count);
    }
    if let Some(ratio) = config.min_p.filter(|&ratio| ratio > 0.0) {
        let threshold = ranked[0] + ratio.ln();
        if ranked.iter().any(|z| (z - threshold).abs() <= error) {
            return false;
        }
        ranked.retain(|&z| z >= threshold);
    }
    assert_eq!(
        ranked.len(),
        kept.iter().filter(|z| z.is_finite()).count(),
        "the oracle misunderstands a truncation: {config:?}"
    );
    let mut reached = 0.0;
    softmax(kept)
        .iter()
        .take(kept.len() - 1)
        .all(|probability| {
            reached += probability;
            // The last boundary is one and removed scores add nothing to it.
            (reached - draw).abs() > error || reached >= 1.0 - 1e-12
        })
}

/// Softmax of one row, in F64; `-inf` scores have probability zero.
fn softmax(scores: &[f64]) -> Vec<f64> {
    let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|z| (z - largest).exp()).collect();
    let total: f64 = weights.iter().sum();
    weights.into_iter().map(|weight| weight / total).collect()
}

/// Generates settings of one request for a vocabulary of `vocabulary` tokens.
///
/// About half of the requests are greedy. Every control is off most of the
/// time, so that combinations of a few are common.
pub(super) fn settings(vocabulary: u32) -> impl Strategy<Value = GenerationConfig> {
    let token = move || 0..vocabulary;
    let sampling = (
        any::<bool>(),
        prop_oneof![Just(1.0), 0.6..1.6_f64],
        prop_oneof![2 => Just(None), 1 => (1..=12_usize).prop_map(Some)],
        prop_oneof![2 => Just(None), 1 => (0.3..0.95_f64).prop_map(Some)],
        prop_oneof![2 => Just(None), 1 => (0.05..0.6_f64).prop_map(Some)],
        any::<u64>(),
    );
    let penalties = (
        prop_oneof![4 => Just(1.0), 1 => 0.8..1.5_f64],
        prop_oneof![4 => Just(0.0), 1 => -0.5..1.0_f64],
        prop_oneof![4 => Just(0.0), 1 => -0.5..1.0_f64],
        any::<bool>(),
        prop_oneof![4 => Just(0), 1 => 1..=2_usize],
        prop_oneof![
            3 => Just(Default::default()),
            1 => prop::collection::btree_map(token(), -2.0..2.0_f64, 1..=3),
        ],
    );
    let stopping = (
        1..=7_usize,
        prop_oneof![4 => Just(0), 1 => 1..=3_usize],
        prop::collection::vec(token(), 0..=2),
        prop::collection::vec(prop::collection::vec(token(), 1..=2), 0..=2),
    );
    (sampling, penalties, stopping).prop_map(|(sampling, penalties, stopping)| {
        let (greedy, temperature, top_k, top_p, min_p, seed) = sampling;
        let (repetition, presence, frequency, prompt, no_repeat_ngram_size, logit_bias) = penalties;
        let (max_new_tokens, minimum, eos_token_ids, stop_sequences) = stopping;
        GenerationConfig {
            max_new_tokens,
            min_new_tokens: minimum.min(max_new_tokens),
            strategy: if greedy {
                SamplingStrategy::Greedy
            } else {
                SamplingStrategy::Sample
            },
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty: repetition,
            presence_penalty: presence,
            frequency_penalty: frequency,
            additive_penalty_scope: if prompt {
                PenaltyScope::PromptAndGenerated
            } else {
                PenaltyScope::Generated
            },
            no_repeat_ngram_size,
            logit_bias,
            seed,
            eos_token_ids,
            pad_token_id: None,
            stop_sequences,
        }
    })
}

/// Token whose presence in a model call triggers [`Faults`] of that call.
pub(super) const POISON: u32 = 31;

/// How a fault shows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Symptom {
    /// The operation refuses its input.
    #[default]
    Refusal,
    /// The operation returns an error of the device.
    DeviceError,
    /// The operation succeeds, but a device thread has panicked.
    SilentLoss,
}

/// What goes wrong in a [`FaultyModel`] or its state.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Faults {
    /// A call that contains [`POISON`] fails, after it has changed the state.
    pub(super) call: bool,
    /// A call that contains [`POISON`] returns scores but computes nothing.
    pub(super) idle_call: bool,
    /// The scores of rows that contain [`POISON`] are no numbers.
    pub(super) scores: bool,
    /// Rows cannot be emptied.
    pub(super) clear: bool,
    /// The state cannot be reset.
    pub(super) reset: bool,
    /// Rows cannot be copied.
    pub(super) copy: bool,
    /// How calls and row operations that fail show it.
    pub(super) symptom: Symptom,
}

thread_local! {
    /// Faults of the models on this test's thread.
    static FAULTS: Cell<Faults> = Cell::new(Faults::default());
}

/// Chooses what goes wrong from now on.
pub(super) fn set_faults(faults: Faults) {
    FAULTS.set(faults);
}

/// Shows the chosen [`Symptom`] if a fault is `wanted`.
fn injected(wanted: bool) -> Result<()> {
    if !wanted {
        return Ok(());
    }
    let message = "injected fault";
    match FAULTS.get().symptom {
        Symptom::Refusal => Err(Error::Cache(message.into())),
        Symptom::DeviceError => Err(Error::BackendCapability(message.into())),
        Symptom::SilentLoss => {
            panic_on("DSD-0-0", message);
            Ok(())
        }
    }
}

/// A tiny Llama model that fails on demand.
#[derive(Module, Debug)]
pub(super) struct FaultyModel<B: Backend> {
    /// The working model.
    inner: AutoCausalLm<B>,
}

impl FaultyModel<TestBackend> {
    /// Wraps the registry's tiny Llama fixture.
    pub(super) fn new() -> Self {
        let (_, model) = tiny_auto_causal_models(&Default::default())
            .into_iter()
            .find(|(name, _)| *name == "Llama 3")
            .expect("the registry fixtures contain Llama 3");
        Self {
            inner: deterministic_parameters(model, 5),
        }
    }

    /// Whether a call's tokens contain [`POISON`].
    fn is_poisoned(tokens: &Tensor<TestBackend, 2, Int>) -> bool {
        tokens
            .to_data()
            .iter::<i64>()
            .any(|token| token == i64::from(POISON))
    }
}

/// Decode state of a [`FaultyModel`].
#[derive(Debug)]
pub(super) struct FaultyState {
    /// The working state.
    inner: AutoCausalDecodeState<TestBackend>,
}

impl DecodeState<TestBackend> for FaultyState {
    /// Forwards to the working state.
    fn batch_size(&self) -> usize {
        self.inner.batch_size()
    }

    /// Forwards to the working state.
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Forwards to the working state.
    fn lengths(&self) -> &[usize] {
        self.inner.lengths()
    }

    /// Fails on demand.
    fn reset(&mut self) -> Result<()> {
        injected(FAULTS.get().reset)?;
        self.inner.reset()
    }

    /// Forwards to the working state.
    fn reorder(&mut self, indices: &[usize]) -> Result<()> {
        self.inner.reorder(indices)
    }

    /// Forwards to the working state.
    fn truncate(&mut self, lengths: &[usize]) -> Result<()> {
        self.inner.truncate(lengths)
    }

    /// Forwards to the working state.
    fn device(&self) -> &FlexDevice {
        self.inner.device()
    }

    /// Fails on demand.
    fn copy_rows_within(&mut self, copies: &[RowCopy]) -> Result<()> {
        injected(FAULTS.get().copy)?;
        self.inner.copy_rows_within(copies)
    }

    /// Fails on demand.
    fn clear_rows(&mut self, rows: &[usize]) -> Result<()> {
        injected(FAULTS.get().clear)?;
        self.inner.clear_rows(rows)
    }

    /// Forwards to the working state.
    fn reusable_prefix(&self, row: usize, limit: usize) -> Result<usize> {
        self.inner.reusable_prefix(row, limit)
    }

    /// Forwards to the working state.
    fn keeps_every_prefix(&self) -> bool {
        self.inner.keeps_every_prefix()
    }

    /// Forwards to the working state.
    fn decode_matches_prefill(&self) -> bool {
        self.inner.decode_matches_prefill()
    }

    /// Forwards to the working state.
    fn allocated_rows(&self) -> usize {
        self.inner.allocated_rows()
    }

    /// Forwards to the working state.
    fn focused_rows(&self) -> Range<usize> {
        self.inner.focused_rows()
    }

    /// Forwards to the working state.
    fn focus_rows(&mut self, rows: Range<usize>) -> Result<()> {
        self.inner.focus_rows(rows)
    }
}

impl CausalLanguageModel<TestBackend> for FaultyModel<TestBackend> {
    /// Configuration of the working model.
    type Config = <AutoCausalLm<TestBackend> as CausalLanguageModel<TestBackend>>::Config;
    /// Working state with faults.
    type State = FaultyState;

    /// Forwards to the working model.
    fn forward(
        &self,
        input: CausalLmInput<TestBackend>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<TestBackend>> {
        self.inner.forward(input, options)
    }

    /// Allocates a working state.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &FlexDevice,
    ) -> Result<FaultyState> {
        let inner = CausalLanguageModel::new_decode_state(&self.inner, config, batch_size, device)?;
        Ok(FaultyState { inner })
    }

    /// Fails, computes nothing, or returns no numbers for poisoned input on demand.
    fn prefill(
        &self,
        input: CausalLmInput<TestBackend>,
        state: &mut FaultyState,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<TestBackend>> {
        let poisoned = Self::is_poisoned(&input.token_ids);
        if poisoned && FAULTS.get().idle_call {
            return self.inner.forward(input, options);
        }
        let tokens = input.token_ids.clone();
        let mut output =
            CausalLanguageModel::prefill(&self.inner, input, &mut state.inner, options)?;
        injected(poisoned && FAULTS.get().call)?;
        if FAULTS.get().scores {
            let lost = tokens.equal_elem(POISON).any_dim(1).unsqueeze_dim::<3>(2);
            let lost = lost.expand(output.logits.dims());
            output.logits = output.logits.mask_fill(lost, f32::NAN);
        }
        Ok(output)
    }

    /// Forwards to the working model; poison enters through prompts only.
    fn decode(
        &self,
        input: DecodeInput<TestBackend>,
        state: &mut FaultyState,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<TestBackend>> {
        CausalLanguageModel::decode(&self.inner, input, &mut state.inner, options)
    }
}
