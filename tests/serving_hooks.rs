//! Serving models that were changed: with hooks, and with an adapter.
//!
//! `transformers::serving::Engine` takes any `CausalLanguageModel`, also one
//! that was written outside this crate. [`Steered`] is the wrapper that
//! `SERVING.md` shows, with a second edit: every call of it runs with hooks.
//! The engine decides which tokens share a call, and a call holds pieces of
//! prompts beside single tokens of other answers. An edit that treats every
//! token alike keeps its meaning there, and so does one that selects attention
//! keys, which are numbered by the request's own tokens. Each answer must
//! therefore equal the one that `generate_causal_with_hooks` gives to its
//! request alone. An attached adapter is part of the model's own calls, so the
//! same holds for it without a wrapper.

#![cfg(feature = "flex")]

#[path = "support/deterministic_parameters.rs"]
mod deterministic_parameters;
#[path = "support/low_rank.rs"]
mod low_rank;

use std::collections::HashMap;

use burn::{
    backend::Flex,
    module::Module,
    tensor::{Int, Tensor, TensorData, backend::Backend},
};
use deterministic_parameters::deterministic_parameters;
use low_rank::wave_adapter;
use transformers::{
    AutoCausalLm, CausalGenerationRequest, CausalLanguageModel, CausalLmInput, CausalLmOutput,
    DecodeInput, ForwardOptions, GenerationConfig, LogitsSelection, Result, SplitMix64,
    adapter::AdapterTargets,
    architecture::HookedCausalLanguageModel,
    cache::CacheConfig,
    generate_causal, generate_causal_with_hooks,
    intervention::{Hooks, Layer},
    serving::{Engine, EngineConfig, Event, Request},
};

/// Deterministic F32 CPU backend.
type TestBackend = Flex<f32, i32>;

/// Committed configuration of a tiny Llama 3.
const LLAMA: &str = include_str!("fixtures/tiny_goldens/llama3/config.json");

/// Its hidden width.
const HIDDEN: usize = 32;

/// Its vocabulary size.
const VOCABULARY: usize = 96;

/// Its weights.
const SEED: u64 = 147;

/// Requests that are served; more than the engine's slots.
const REQUESTS: usize = 8;

/// Tokens that one request can use.
const CONTEXT: usize = 24;

/// Adds a vector to the residual stream after one layer, for every token.
///
/// The attention of that layer also loses its links to the first token.
#[derive(Module, Debug)]
struct Steered<B: Backend> {
    /// The unchanged model.
    model: AutoCausalLm<B>,
    /// The layer.
    layer: usize,
    /// The vector, `[1, 1, hidden]`.
    direction: Tensor<B, 3>,
}

impl<B: Backend> Steered<B> {
    /// Creates the hooks of one call.
    fn hooks(&self) -> Hooks<'_, B> {
        let mut hooks = Hooks::new();
        let layer = Layer::decoder(self.layer);
        let links = layer.self_attention().pattern();
        hooks.edit(links.keys(..1), |links| links.zeros_like());
        hooks.edit(layer.residual_post(), |hidden| {
            hidden + self.direction.clone()
        });
        hooks
    }
}

impl<B: Backend> CausalLanguageModel<B> for Steered<B> {
    /// Configuration of the unchanged model.
    type Config = <AutoCausalLm<B> as CausalLanguageModel<B>>::Config;
    /// State of the unchanged model.
    type State = <AutoCausalLm<B> as CausalLanguageModel<B>>::State;

    /// Runs the stateless pass with the hooks.
    fn forward(
        &self,
        input: CausalLmInput<B>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.model
            .forward_with_hooks(input, options, &mut self.hooks())
    }

    /// Creates a state of the unchanged model.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch: usize,
        device: &B::Device,
    ) -> Result<Self::State> {
        self.model.new_decode_state(config, batch, device)
    }

    /// Runs the prompt with the hooks.
    fn prefill(
        &self,
        input: CausalLmInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.model
            .prefill_with_hooks(input, state, options, &mut self.hooks())
    }

    /// Runs the step with the hooks.
    fn decode(
        &self,
        input: DecodeInput<B>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<B>> {
        self.model
            .decode_with_hooks(input, state, options, &mut self.hooks())
    }
}

/// Prompt of request `index`: 1 to 9 tokens, half of them after a common beginning.
fn prompt(index: usize) -> Vec<u32> {
    let mut words = SplitMix64::new(index as u64);
    let shared = if index % 2 == 1 { 4 } else { 0 };
    let own = 1 + (3 * index) % 5;
    (0..shared)
        .map(|place| 5 + 17 * place)
        .chain((0..own).map(|_| 3 + (words.next_u64() % 90) as u32))
        .collect()
}

/// Token IDs as a batch of one row.
fn row(tokens: &[u32]) -> Tensor<TestBackend, 2, Int> {
    let ids: Vec<i32> = tokens.iter().map(|&token| token as i32).collect();
    Tensor::from_data(TensorData::new(ids, [1, tokens.len()]), &Default::default())
}

/// Requires that every token of an answer is the clear greedy choice of one stateless pass.
///
/// Its score must lead by more than twice the tolerance of the tiny models
/// (`1e-4`), so that rounding cannot have decided it.
fn assert_clear_choices<M>(model: &M, prompt: &[u32], answer: &[u32])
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

/// The tiny Llama 3.
fn plain_model() -> AutoCausalLm<TestBackend> {
    let model = AutoCausalLm::from_config_json(LLAMA, &Default::default()).unwrap();
    deterministic_parameters(model, SEED)
}

/// The same request for `generate_causal`.
fn alone(prompt: &[u32], generation: GenerationConfig) -> CausalGenerationRequest<TestBackend> {
    CausalGenerationRequest {
        prompt: CausalLmInput::new(row(prompt)),
        cache: CacheConfig::new(1, CONTEXT).unwrap(),
        generation,
        prefill_chunk_size: None,
        vocabulary_size: VOCABULARY,
    }
}

/// Serves all requests at once and returns the prompt, settings, and answer of each.
///
/// The engine must have shared model calls between requests and reused prompts.
fn serve<M>(model: &M) -> Vec<(Vec<u32>, GenerationConfig, Vec<u32>)>
where
    M: CausalLanguageModel<TestBackend>,
{
    let mut config = EngineConfig::new(VOCABULARY, CONTEXT);
    config.slots = 3;
    config.prompt_tokens = 4;
    config.minimum_reuse = 2;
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
    requests
        .into_iter()
        .map(|(id, prompt, generation)| (prompt, generation, served.remove(&id).unwrap()))
        .collect()
}

/// Every answer of a served steered model is the one that its request gets alone.
#[test]
fn a_steered_model_serves_what_it_generates_alone() {
    let model = plain_model();
    let mut words = SplitMix64::new(SEED);
    let direction: Vec<f32> = (0..HIDDEN)
        .map(|_| 0.5 - (words.next_u64() % 2) as f32)
        .collect();
    let direction = TensorData::new(direction, [1, 1, HIDDEN]);
    let steered = Steered {
        model: model.clone(),
        layer: 1,
        direction: Tensor::from_data(direction, &Default::default()),
    };
    let mut changed = 0;
    for (prompt, generation, served) in serve(&steered) {
        let request = alone(&prompt, generation);
        let plain = generate_causal(&model, request.clone()).unwrap();
        let alone = generate_causal_with_hooks(&model, request, &mut steered.hooks()).unwrap();
        assert_eq!(served, alone.sequences[0].token_ids, "{prompt:?}");
        assert_clear_choices(&steered, &prompt, &served);
        changed += usize::from(served != plain.sequences[0].token_ids);
    }
    assert!(
        changed > REQUESTS / 2,
        "the vector changed {changed} answers"
    );
}

/// Every answer of a served model with an adapter is the one that its request gets alone.
///
/// Reused prompts and rows that join late need the adapter, too, and it is in both.
#[test]
fn an_adapted_model_serves_what_it_generates_alone() {
    let model = plain_model();
    let mut adapted = model.clone();
    let layout = adapted.adapter_layout().unwrap();
    let adapter = wave_adapter("waves", &layout, 2, 0.05, 0.0, &Default::default());
    adapted.attach(&adapter).unwrap();
    let mut changed = 0;
    for (prompt, generation, served) in serve(&adapted) {
        let request = alone(&prompt, generation);
        let plain = generate_causal(&model, request.clone()).unwrap();
        let alone = generate_causal(&adapted, request).unwrap();
        assert_eq!(served, alone.sequences[0].token_ids, "{prompt:?}");
        assert_clear_choices(&adapted, &prompt, &served);
        changed += usize::from(served != plain.sequences[0].token_ids);
    }
    assert!(
        changed > REQUESTS / 2,
        "the adapter changed {changed} answers"
    );
}
