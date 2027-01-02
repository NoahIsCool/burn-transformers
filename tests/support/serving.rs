//! Requests for tests that serve a tiny model, and the engine that serves them.
//!
//! The tests of `serving_hooks.rs` and `serving_own_model.rs` give a model of
//! their own to [`serve`] and compare each answer with the one that the
//! request gets [`alone`]. [`assert_clear_choices`] makes sure that rounding
//! cannot have decided any of its tokens.

use std::collections::HashMap;

use burn::{
    backend::Flex,
    tensor::{Int, Tensor, TensorData},
};
use transformers::{
    CausalGenerationRequest, CausalLanguageModel, CausalLmInput, ForwardOptions, GenerationConfig,
    LogitsSelection, SplitMix64,
    cache::CacheConfig,
    serving::{Engine, EngineConfig, Event, Request},
};

/// Deterministic F32 CPU backend.
pub(crate) type TestBackend = Flex<f32, i32>;

/// Vocabulary size of the served models.
pub(crate) const VOCABULARY: usize = 96;

/// Requests that are served; more than the engine's slots.
pub(crate) const REQUESTS: usize = 8;

/// Tokens that one request can use.
pub(crate) const CONTEXT: usize = 24;

/// Prompt of request `index`: 1 to 9 tokens, half of them after a common beginning.
pub(crate) fn prompt(index: usize) -> Vec<u32> {
    let mut words = SplitMix64::new(index as u64);
    let shared = if index % 2 == 1 { 4 } else { 0 };
    let own = 1 + (3 * index) % 5;
    (0..shared)
        .map(|place| 5 + 17 * place)
        .chain((0..own).map(|_| 3 + (words.next_u64() % 90) as u32))
        .collect()
}

/// Token IDs as a batch of one row.
pub(crate) fn row(tokens: &[u32]) -> Tensor<TestBackend, 2, Int> {
    let ids: Vec<i32> = tokens.iter().map(|&token| token as i32).collect();
    Tensor::from_data(TensorData::new(ids, [1, tokens.len()]), &Default::default())
}

/// Requires that every token of an answer is the clear greedy choice of one stateless pass.
///
/// Its score must lead by more than twice the tolerance of the tiny models
/// (`1e-4`), so that rounding cannot have decided it.
pub(crate) fn assert_clear_choices<M>(model: &M, prompt: &[u32], answer: &[u32])
where
    M: CausalLanguageModel<TestBackend>,
{
    let text = [prompt, answer].concat();
    let input = CausalLmInput::new(row(&text));
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    };
    let output = model.forward(input, &options).unwrap();
    let scores = output.logits.into_data().to_vec::<f32>().unwrap();
    for (place, &token) in answer.iter().enumerate() {
        let start = (prompt.len() - 1 + place) * VOCABULARY;
        let scores = &scores[start..start + VOCABULARY];
        let rival = (0..VOCABULARY)
            .filter(|&other| other != token as usize)
            .map(|other| scores[other])
            .fold(f32::NEG_INFINITY, f32::max);
        let lead = scores[token as usize] - rival;
        assert!(
            lead > 2e-4,
            "token {place} after {prompt:?} leads by {lead}"
        );
    }
}

/// The same request for `generate_causal`.
pub(crate) fn alone(
    prompt: &[u32],
    generation: GenerationConfig,
) -> CausalGenerationRequest<TestBackend> {
    CausalGenerationRequest {
        prompt: CausalLmInput::new(row(prompt)),
        cache: CacheConfig::new(1, CONTEXT).unwrap(),
        generation,
        prefill_chunk_size: None,
        vocabulary_size: VOCABULARY,
    }
}

/// A request's prompt and settings, and its answer.
type Served = (Vec<u32>, GenerationConfig, Vec<u32>);

/// Serves all requests at once and returns the prompt, settings, and answer of each.
///
/// Two engines do so. For the first, model calls cost nothing, so rows with
/// different numbers of new tokens never share one. For the second they are
/// expensive, so such rows share padded calls. The answers must be the same.
pub(crate) fn serve<M>(model: &M) -> Vec<Served>
where
    M: CausalLanguageModel<TestBackend>,
{
    let (apart, calls) = serve_with(model, 0);
    let (padded, fewer_calls) = serve_with(model, 64);
    assert!(
        fewer_calls < calls,
        "no call was padded: {fewer_calls} and {calls} calls"
    );
    for ((prompt, _, apart), (_, _, padded)) in apart.iter().zip(&padded) {
        assert_eq!(apart, padded, "{prompt:?}");
    }
    padded
}

/// Serves all requests with one engine and also returns its number of model calls.
///
/// The engine must have shared model calls between requests and reused prompts.
fn serve_with<M>(model: &M, call_overhead: usize) -> (Vec<Served>, u64)
where
    M: CausalLanguageModel<TestBackend>,
{
    let mut config = EngineConfig::new(VOCABULARY, CONTEXT);
    config.slots = 3;
    config.prompt_tokens = 4;
    config.minimum_reuse = 2;
    config.call_overhead = Some(call_overhead);
    let mut engine = Engine::new(model, config, &Default::default()).unwrap();
    let mut requests = Vec::new();
    for index in 0..REQUESTS {
        let generation = GenerationConfig {
            max_new_tokens: 5 + index,
            ..GenerationConfig::default()
        };
        let request = Request::new(prompt(index), generation.clone());
        requests.push((engine.submit(request).unwrap(), prompt(index), generation));
    }
    let mut served: HashMap<_, Vec<u32>> = HashMap::new();
    while !engine.is_idle() {
        for event in engine.step() {
            match event {
                Event::Token {
                    request, token_id, ..
                } => served.entry(request).or_default().push(token_id),
                Event::Failed { request, error } => panic!("{request:?} failed: {error}"),
                _ => {}
            }
        }
    }
    let statistics = engine.statistics();
    assert!(statistics.reused_tokens > 0, "{statistics:?}");
    assert!(
        statistics.model_calls < statistics.generated_tokens,
        "no call was shared: {statistics:?}"
    );
    let answers = requests
        .into_iter()
        .map(|(id, prompt, generation)| (prompt, generation, served.remove(&id).unwrap()))
        .collect();
    (answers, statistics.model_calls)
}
