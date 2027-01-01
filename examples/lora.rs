//! Runs a local checkpoint with a PEFT adapter: off, on, merged, and for one row of a batch.
//!
//! The adapter folder holds PEFT's `adapter_config.json` and `adapter_model.safetensors`.
//! The program attaches it and continues a prompt greedily
//!
//! 1. at strength zero, which gives the base model exactly;
//! 2. at strength one, `y = x W + b + s (x D) U` with the scale `s` of the file;
//! 3. with the update `s D U` merged into the weights, which is as fast as the base model
//!    but rounds differently;
//! 4. for a batch of two rows, of which only the second uses the adapter.
//!
//! For the first three it also prints the largest change of a next-token logit.
//! `lora_train.rs` makes an adapter to try. Nothing is downloaded.
//!
//! `MODEL` is a checkpoint folder or a GGUF file. The adapter names the modules of the
//! original checkpoint, and an imported GGUF file has the same names.
//!
//! ```text
//! cargo run --release --locked --features tokenizers --example lora -- MODEL ADAPTER_DIR ["PROMPT"] [MAX_NEW_TOKENS]
//! ```

use std::{env, error::Error as StdError, path::PathBuf};

use burn::{backend::Flex, tensor::Tensor};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalGenerationRequest, CausalLmInput, EncodeOptions, Error,
    ForwardOptions, GenerationConfig, LoadedModel, ModelTokenizer, Result,
    adapter::{AdapterTargets, BaseWeights, PeftAdapter, RowScales},
    cache::CacheConfig,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    generate_causal,
};

/// CPU backend with F32 activations.
type Cpu = Flex<f32, i32>;

/// Name of the attached adapter. PEFT's files do not contain one.
const ADAPTER: &str = "demo";

/// One way to run the model.
struct Run {
    /// How the adapter takes part.
    label: &'static str,
    /// Largest absolute difference of a next-token logit from the base model.
    change: f32,
    /// Greedy continuation of the prompt.
    tokens: Vec<u32>,
}

/// Loads both folders and prints every comparison.
fn main() -> std::result::Result<(), Box<dyn StdError>> {
    let arguments = Arguments::parse()?;
    let device = Default::default();
    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: DTypePolicy::Cast(TensorDType::F32),
            ..LoadOptions::default()
        },
        ..AutoLoadOptions::default()
    };
    let mut loaded = AutoCausalLm::<Cpu>::load_local(&arguments.model, &options, &device)?;
    let adapter = PeftAdapter::load(&arguments.adapter, ADAPTER, &device)?;
    // The report names every module about which the adapter's options and tensors disagree.
    println!("{}\n", adapter.attach_to(&mut loaded)?);

    let prompt = tokenizer(&loaded)?
        .encode(&arguments.prompt, &EncodeOptions::default())?
        .to_causal_input::<Cpu>(&device)?;
    let model = loaded.model_mut();
    let runs = compare(model, &prompt, arguments.max_new_tokens)?;
    let rows = by_row(model, &prompt, arguments.max_new_tokens)?;

    let text = |tokens: &[u32]| tokenizer(&loaded)?.decode(tokens, true);
    for run in runs {
        println!("{}: a logit changes by up to {}", run.label, run.change);
        println!("  {}{}\n", arguments.prompt, text(&run.tokens)?);
    }
    println!("one batch, the adapter in the second row only");
    for tokens in rows {
        println!("  {}{}", arguments.prompt, text(&tokens)?);
    }
    Ok(())
}

/// Returns the tokenizer of the checkpoint.
fn tokenizer(loaded: &LoadedModel<AutoCausalLm<Cpu>>) -> Result<&ModelTokenizer> {
    loaded
        .tokenizer()
        .ok_or_else(|| Error::Tokenizer("the model comes without a tokenizer".into()))
}

/// Runs the model without its adapter, with it, and with it merged into the weights.
fn compare(
    model: &mut AutoCausalLm<Cpu>,
    prompt: &CausalLmInput<Cpu>,
    max_new_tokens: usize,
) -> Result<Vec<Run>> {
    // At strength zero the products of the adapter are not even computed.
    model.set_scale(ADAPTER, 0.0)?;
    let base = next_token_logits(model, prompt)?;
    let run = |model: &AutoCausalLm<Cpu>, label| -> Result<Run> {
        let difference = next_token_logits(model, prompt)? - base.clone();
        let mut rows = generate(model, prompt.clone(), max_new_tokens)?;
        Ok(Run {
            label,
            change: difference.abs().max().into_scalar(),
            tokens: rows.remove(0),
        })
    };
    let mut runs = vec![run(model, "strength 0")?];
    model.set_scale(ADAPTER, 1.0)?;
    runs.push(run(model, "strength 1")?);

    // `Keep` holds the old weights, so that they can be restored exactly.
    let merged = model.merge(ADAPTER, BaseWeights::Keep)?;
    runs.push(run(model, "merged")?);
    model.unmerge(&merged)?;
    Ok(runs)
}

// ANCHOR: rows
/// Continues the prompt twice in one batch: without the adapter and with it.
///
/// A server can choose other weights before every step. They are a small vector per
/// adapter, so neither the factors nor the caches change.
fn by_row(
    model: &mut AutoCausalLm<Cpu>,
    prompt: &CausalLmInput<Cpu>,
    max_new_tokens: usize,
) -> Result<Vec<Vec<u32>>> {
    model.set_row_scales(&RowScales::one_each(&[None, Some(ADAPTER)]))?;
    let batch = CausalLmInput {
        token_ids: prompt.token_ids.clone().repeat_dim(0, 2),
        token_mask: None,
        position_ids: None,
    };
    let rows = generate(model, batch, max_new_tokens)?;
    model.clear_row_scales()?;
    Ok(rows)
}
// ANCHOR_END: rows

/// Returns the logits `[1, 1, vocabulary]` of the token after the prompt.
fn next_token_logits(
    model: &AutoCausalLm<Cpu>,
    prompt: &CausalLmInput<Cpu>,
) -> Result<Tensor<Cpu, 3>> {
    let output = model.forward(prompt.clone(), &ForwardOptions::default())?;
    Ok(output.logits)
}

/// Returns the greedy continuation of every row.
fn generate(
    model: &AutoCausalLm<Cpu>,
    prompt: CausalLmInput<Cpu>,
    max_new_tokens: usize,
) -> Result<Vec<Vec<u32>>> {
    let [batch, prompt_tokens] = prompt.token_ids.dims();
    let request = CausalGenerationRequest {
        prompt,
        cache: CacheConfig::new(batch, prompt_tokens + max_new_tokens)?,
        generation: GenerationConfig {
            max_new_tokens,
            ..GenerationConfig::default()
        },
        prefill_chunk_size: None,
        vocabulary_size: model.config().vocabulary_size(),
    };
    let output = generate_causal(model, request)?;
    Ok(output
        .sequences
        .into_iter()
        .map(|sequence| sequence.token_ids)
        .collect())
}

/// Command line of the program.
struct Arguments {
    /// Folder of the checkpoint, or a GGUF file.
    model: PathBuf,
    /// Folder of the adapter.
    adapter: PathBuf,
    /// Text to continue.
    prompt: String,
    /// Number of tokens to add.
    max_new_tokens: usize,
}

impl Arguments {
    /// Parses `MODEL ADAPTER_DIR [PROMPT] [MAX_NEW_TOKENS]`.
    fn parse() -> std::result::Result<Self, Box<dyn StdError>> {
        let usage = "usage: lora MODEL ADAPTER_DIR [PROMPT] [MAX_NEW_TOKENS]";
        let mut arguments = env::args().skip(1);
        let parsed = Self {
            model: arguments.next().ok_or(usage)?.into(),
            adapter: arguments.next().ok_or(usage)?.into(),
            prompt: arguments
                .next()
                .unwrap_or_else(|| "The capital of France is".into()),
            max_new_tokens: match arguments.next() {
                Some(value) => value.parse()?,
                None => 16,
            },
        };
        if parsed.max_new_tokens == 0 || arguments.next().is_some() {
            return Err(usage.into());
        }
        Ok(parsed)
    }
}

#[cfg(test)]
#[path = "lora/lora_tests.rs"]
mod tests;
