//! A tiny model that fails on demand, and engines that run it.
//!
//! Only the tests have this module.

use std::time::Duration;

use burn::{
    backend::Flex,
    module::Module,
    tensor::{
        Int, Tensor,
        backend::{Backend, BackendTypes},
    },
};
use transformers::{
    AutoCausalConfig, AutoCausalLm, AutoLoadOptions, CausalLanguageModel, CausalLmInput,
    CausalLmOutput, DecodeInput, Error, ForwardOptions, GenerationConfig, Result,
    cache::CacheConfig,
    models::AutoCausalDecodeState,
    serving::{Engine, EngineConfig, Request},
};

use crate::{
    fixture,
    model::Model,
    worker::{Client, Load, Worker, spawn},
};

/// Backend of the tests.
pub type TestBackend = Flex<f32, i32>;
/// Device of the tests.
type Device = <TestBackend as BackendTypes>::Device;

/// Tokens of the fixture's vocabulary.
pub const VOCABULARY: usize = 96;
/// A prompt with this token makes its call fail.
pub const FAIL: u32 = 94;
/// A prompt with this token makes its call panic, as a lost device does.
pub const PANIC: u32 = 95;
/// A number of new tokens that takes longer than any test should.
pub const FOREVER: usize = fixture::POSITIONS - 100;

/// The fixture's model, which fails when it reads certain tokens.
#[derive(Module, Debug)]
pub struct Faulty<B: Backend> {
    /// The working model.
    inner: AutoCausalLm<B>,
}

impl Faulty<TestBackend> {
    /// Loads the fixture.
    fn load() -> Self {
        let directory = fixture::model_directory();
        let options = AutoLoadOptions::default();
        let loaded = AutoCausalLm::load_local(directory.path(), &options, &Default::default());
        Self {
            inner: loaded.unwrap().into_named_parts().model,
        }
    }

    /// Fails or panics if the call contains such a token.
    fn inspect(tokens: &Tensor<TestBackend, 2, Int>) -> Result<()> {
        let tokens: Vec<i64> = tokens.to_data().iter::<i64>().collect();
        assert!(!tokens.contains(&i64::from(PANIC)), "injected panic");
        if tokens.contains(&i64::from(FAIL)) {
            return Err(Error::Cache("injected failure".into()));
        }
        Ok(())
    }
}

impl CausalLanguageModel<TestBackend> for Faulty<TestBackend> {
    /// Configuration of the working model.
    type Config = AutoCausalConfig;
    /// State of the working model.
    type State = AutoCausalDecodeState<TestBackend>;

    /// Forwards to the working model.
    fn forward(
        &self,
        input: CausalLmInput<TestBackend>,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<TestBackend>> {
        self.inner.forward(input, options)
    }

    /// Forwards to the working model.
    fn new_decode_state(
        &self,
        config: CacheConfig,
        batch_size: usize,
        device: &Device,
    ) -> Result<Self::State> {
        self.inner.new_decode_state(config, batch_size, device)
    }

    /// Fails on demand.
    fn prefill(
        &self,
        input: CausalLmInput<TestBackend>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<TestBackend>> {
        Self::inspect(&input.token_ids)?;
        self.inner.prefill(input, state, options)
    }

    /// Fails on demand.
    fn decode(
        &self,
        input: DecodeInput<TestBackend>,
        state: &mut Self::State,
        options: &ForwardOptions,
    ) -> Result<CausalLmOutput<TestBackend>> {
        Self::inspect(&input.token_ids)?;
        self.inner.decode(input, state, options)
    }
}

/// Starts a worker with this many slots and places in the queue.
pub fn start(slots: usize, queue: usize) -> (Client, Worker) {
    let (client, worker, ()) = spawn(move || {
        let mut config = EngineConfig::new(VOCABULARY, fixture::POSITIONS);
        config.slots = slots;
        config.queue = queue;
        let engine = Engine::new(Box::new(Faulty::load()), config, &Default::default());
        Ok((engine.unwrap(), ()))
    })
    .unwrap();
    (client, worker)
}

/// Returns what the routes need to know about the faulty model.
///
/// Its answers cannot be decoded faithfully, because the tokenizer has more
/// tokens than the model, but that does not matter to failures.
pub fn model() -> Model {
    Model {
        name: "faulty".into(),
        created: 0,
        tokenizer: fixture::tokenizer(),
        defaults: GenerationConfig::default(),
        vocabulary_size: VOCABULARY,
        context: fixture::POSITIONS,
        max_new_tokens: usize::MAX,
    }
}

/// A greedy request that does not end before its limit, and never produces
/// the tokens that make the model fail.
pub fn request(prompt: &[u32], max_new_tokens: usize) -> Request {
    let generation = GenerationConfig {
        max_new_tokens,
        logit_bias: [(FAIL, -1e9), (PANIC, -1e9)].into(),
        ..Default::default()
    };
    Request::new(prompt.to_vec(), generation)
}

/// Waits until the engine's load is as described.
pub async fn wait_for(client: &Client, condition: impl Fn(&Load) -> bool) -> Load {
    crate::client::soon(async {
        loop {
            let load = client.load();
            if condition(&load) {
                return load;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
}
