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
#[path = "support/serving.rs"]
mod serving;

use burn::{
    module::Module,
    tensor::{Tensor, TensorData, backend::Backend},
};
use deterministic_parameters::deterministic_parameters;
use low_rank::wave_adapter;
use serving::{REQUESTS, TestBackend, alone, assert_clear_choices, serve};
use transformers::{
    AutoCausalLm, CausalLanguageModel, CausalLmInput, CausalLmOutput, DecodeInput, ForwardOptions,
    Result, SplitMix64,
    adapter::AdapterTargets,
    architecture::HookedCausalLanguageModel,
    cache::CacheConfig,
    generate_causal, generate_causal_with_hooks,
    intervention::{Hooks, Layer},
};

/// Committed configuration of a tiny Llama 3.
const LLAMA: &str = include_str!("fixtures/tiny_goldens/llama3/config.json");

/// Its hidden width.
const HIDDEN: usize = 32;

/// Its weights.
const SEED: u64 = 147;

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

/// The tiny Llama 3.
fn plain_model() -> AutoCausalLm<TestBackend> {
    let model = AutoCausalLm::from_config_json(LLAMA, &Default::default()).unwrap();
    deterministic_parameters(model, SEED)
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
