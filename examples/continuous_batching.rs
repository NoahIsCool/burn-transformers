//! Answers several prompts at the same time with the serving engine.
//!
//! The program runs every prompt alone with `generate_causal`, one after the
//! other, and then all of them on one [`Engine`], which lets them share the
//! model's matrix products and the computation of their common beginning. It
//! prints both times and checks that the answers have the same tokens.
//!
//! Any decoder-only checkpoint of the registry works. Its weights are cast to
//! F32 and run on the CPU. Nothing is downloaded.
//!
//! `MODEL` is a checkpoint folder, a GGUF file, or the name of a model that is
//! already in the Hugging Face cache: `org/name`, or `org/name@revision`.
//!
//! ```text
//! cargo run --release --locked --features tokenizers --example continuous_batching -- MODEL [MAX_NEW_TOKENS] [SLOTS]
//! ```

use std::{collections::HashMap, env, error::Error as StdError, path::PathBuf, time::Instant};

use burn::{
    backend::Flex,
    tensor::{Tensor, TensorData},
};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalGenerationRequest, CausalLmInput, EncodeOptions, Error,
    GenerationConfig,
    cache::CacheConfig,
    checkpoint::{DTypePolicy, HubCache, LoadOptions, TensorDType},
    generate_causal,
    serving::{Engine, EngineConfig, Event, Request},
};

/// CPU backend with F32 activations.
type Cpu = Flex<f32, i32>;

/// Beginning that all prompts share, as a system prompt would be.
const INSTRUCTIONS: &str =
    "The following is a list of short and simple facts about the world, one per line. ";

/// How the prompts go on.
const BEGINNINGS: [&str; 8] = [
    "The capital of France is",
    "Water boils at a temperature of",
    "The largest planet of the solar system is",
    "Photosynthesis is the process by which plants",
    "The first humans landed on the Moon in",
    "The three primary colors are",
    "The opposite of hot is",
    "A triangle has",
];

/// Answers the prompts both ways and compares.
fn main() -> Result<(), Box<dyn StdError>> {
    let (model, max_new_tokens, slots) = arguments()?;
    let root = locate(&model)?;
    let device = Default::default();
    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: DTypePolicy::Cast(TensorDType::F32),
            ..LoadOptions::default()
        },
        ..AutoLoadOptions::default()
    };
    let loaded = AutoCausalLm::<Cpu>::load_local(&root, &options, &device)?;
    let tokenizer = loaded
        .tokenizer()
        .ok_or_else(|| Error::Tokenizer("the model comes without a tokenizer".into()))?;
    let vocabulary_size = loaded.model().config().vocabulary_size();
    // Greedy search, so that the answers can be compared.
    let settings = GenerationConfig {
        max_new_tokens,
        eos_token_ids: loaded.generation_defaults().eos_token_ids.clone(),
        ..GenerationConfig::default()
    };
    let mut prompts = Vec::new();
    for beginning in BEGINNINGS {
        let text = format!("{INSTRUCTIONS}{beginning}");
        let encoding = tokenizer.encode(&text, &EncodeOptions::default())?;
        prompts.extend_from_slice(encoding.token_ids());
    }
    let longest = prompts.iter().map(Vec::len).max().unwrap_or(0);
    let context = longest + max_new_tokens;

    let start = Instant::now();
    let mut alone = Vec::new();
    for prompt in &prompts {
        let ids: Vec<i64> = prompt.iter().map(|&token| i64::from(token)).collect();
        let token_ids = Tensor::from_data(TensorData::new(ids, [1, prompt.len()]), &device);
        let output = generate_causal(
            loaded.model(),
            CausalGenerationRequest {
                prompt: CausalLmInput::new(token_ids),
                cache: CacheConfig::new(1, context)?,
                generation: settings.clone(),
                prefill_chunk_size: None,
                vocabulary_size,
            },
        )?;
        alone.push(output.sequences[0].token_ids.clone());
    }
    report("one after the other", &alone, start);

    let mut config = EngineConfig::new(vocabulary_size, context);
    config.slots = slots;
    let mut engine = Engine::new(loaded.model(), config, &device)?;
    let start = Instant::now();
    let mut answers = HashMap::new();
    let mut requests = Vec::new();
    for prompt in &prompts {
        let request = engine.submit(Request::new(prompt.clone(), settings.clone()))?;
        requests.push(request);
        answers.insert(request, Vec::new());
    }
    engine.run(|event| match event {
        Event::Token {
            request, token_id, ..
        } => answers.entry(request).or_default().push(token_id),
        Event::Failed { request, error } => eprintln!("{request:?} failed: {error}"),
        _ => {}
    });
    let together: Vec<Vec<u32>> = requests
        .iter()
        .map(|request| answers.remove(request).unwrap_or_default())
        .collect();
    report(&format!("together on {slots} slots"), &together, start);
    println!("{:?}\n", engine.statistics());

    for (beginning, answer) in BEGINNINGS.iter().zip(&together) {
        println!("{beginning}{:?}", tokenizer.decode(answer, true)?);
    }
    let same = alone.iter().zip(&together).filter(|(a, b)| a == b).count();
    println!("\n{same} of {} answers have the same tokens", alone.len());
    Ok(())
}

/// Prints how long some answers took.
fn report(label: &str, answers: &[Vec<u32>], start: Instant) {
    let seconds = start.elapsed().as_secs_f64();
    let tokens: usize = answers.iter().map(Vec::len).sum();
    println!(
        "{label}: {tokens} tokens in {seconds:.2} s, {:.1} tokens/s",
        tokens as f64 / seconds
    );
}

/// Finds `MODEL`: a path, or `org/name[@revision]` in the Hugging Face cache.
fn locate(model: &str) -> transformers::Result<PathBuf> {
    let path = PathBuf::from(model);
    if path.exists() {
        return Ok(path);
    }
    let (repository, revision) = match model.split_once('@') {
        Some((repository, revision)) => (repository, Some(revision)),
        None => (model, None),
    };
    let snapshot = HubCache::from_env()?.snapshot(repository, revision)?;
    Ok(snapshot.path().to_path_buf())
}

/// Parses `MODEL [MAX_NEW_TOKENS] [SLOTS]`.
fn arguments() -> Result<(String, usize, usize), Box<dyn StdError>> {
    let usage = "usage: continuous_batching MODEL [MAX_NEW_TOKENS] [SLOTS]";
    let mut arguments = env::args().skip(1);
    let model = arguments.next().ok_or(usage)?;
    let mut number = |default| match arguments.next() {
        Some(value) => value.parse::<usize>(),
        None => Ok(default),
    };
    let (max_new_tokens, slots) = (number(48)?, number(4)?);
    if max_new_tokens == 0 || slots == 0 || arguments.next().is_some() {
        return Err(usage.into());
    }
    Ok((model, max_new_tokens, slots))
}
