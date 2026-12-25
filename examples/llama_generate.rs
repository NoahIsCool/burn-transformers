//! Loads a local Llama-family checkpoint, tokenizes a prompt, and generates text.
//!
//! Any `llama`, `mistral`, `qwen2`, `qwen3`, `smollm3`, or `olmo2` checkpoint
//! works: the automatic registry reads `config.json`, strictly loads
//! every SafeTensors weight (cast to F32 while streaming), and loads
//! `tokenizer.json`. A GGUF file contains all of these itself. Nothing is
//! downloaded. Generation uses the checkpoint's defaults with the requested
//! token budget, one batched prefill, and cached single-token decode steps on
//! the CPU.
//!
//! `MODEL` is a checkpoint folder, a GGUF file, or the name of a model that is
//! already in the Hugging Face cache: `org/name`, or `org/name@revision`.
//!
//! ```text
//! cargo run --release --locked --features tokenizers --example llama_generate -- MODEL ["PROMPT"] [MAX_NEW_TOKENS]
//! ```

use std::{env, error::Error as StdError, path::PathBuf};

use burn::backend::Flex;
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalGenerationRequest, EncodeOptions, Error,
    cache::CacheConfig,
    checkpoint::{DTypePolicy, HubCache, LoadOptions, TensorDType},
    generate_causal,
};

/// CPU backend with F32 activations.
type Cpu = Flex<f32, i32>;

/// Loads the model, generates a continuation, and prints it.
fn main() -> Result<(), Box<dyn StdError>> {
    let (model, text, max_new_tokens) = arguments()?;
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
    let prompt = tokenizer
        .encode(&text, &EncodeOptions::default())?
        .to_causal_input::<Cpu>(&device)?;
    let [batch, prompt_tokens] = prompt.token_ids.dims();

    let mut generation = loaded.generation_defaults().clone();
    generation.max_new_tokens = max_new_tokens;
    let output = generate_causal(
        loaded.model(),
        CausalGenerationRequest {
            prompt,
            cache: CacheConfig::new(batch, prompt_tokens + max_new_tokens)?,
            generation,
            prefill_chunk_size: None,
            vocabulary_size: loaded.model().config().vocabulary_size(),
        },
    )?;
    for sequence in &output.sequences {
        println!("{text}{}", tokenizer.decode(&sequence.token_ids, true)?);
    }
    Ok(())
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

/// Parses `MODEL [PROMPT] [MAX_NEW_TOKENS]`.
fn arguments() -> Result<(String, String, usize), Box<dyn StdError>> {
    let usage = "usage: llama_generate MODEL [PROMPT] [MAX_NEW_TOKENS]";
    let mut arguments = env::args().skip(1);
    let model = arguments.next().ok_or(usage)?;
    let prompt = arguments
        .next()
        .unwrap_or_else(|| "The three primary colors are".into());
    let max_new_tokens = match arguments.next() {
        Some(value) => value.parse::<usize>()?,
        None => 32,
    };
    if max_new_tokens == 0 || arguments.next().is_some() {
        return Err(usage.into());
    }
    Ok((model, prompt, max_new_tokens))
}
