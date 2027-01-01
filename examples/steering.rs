//! Activation steering on a real checkpoint: add a direction, change the story.
//!
//! ```text
//! cargo run --release --locked --features tokenizers --example steering -- MODEL ["PROMPT"]
//! ```
//!
//! `MODEL` is a checkpoint folder or a GGUF file of any family that `AutoCausalLm` loads,
//! except Muse Glimmer, whose cached generation does not take hooks yet.
//! Nothing is downloaded. The steering vector is the difference of means used by
//! Rimsky et al., "Steering Llama 2 via Contrastive Activation Addition"
//! (<https://arxiv.org/abs/2312.06681>): run prompts that end happily and prompts
//! that end sadly, average the residual stream at each prompt's last token, and
//! subtract. Adding `strength * vector` to the residual stream while generating
//! pushes the continuation toward one side or the other.
//!
//! Generation uses the cache, and the edit applies to the prompt and to every new
//! token, exactly as if the whole text were run again for each token. Hidden states
//! are `[batch, token, channel]`; weights are cast to F32 for the Flex CPU backend.

use std::error::Error as StdError;

use burn::{
    backend::{Flex, flex::FlexDevice},
    tensor::{Tensor, TensorData, backend::Backend},
};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalGenerationRequest, CausalLmInput, CausalLmOutput,
    EncodeOptions, ForwardOptions, GenerationConfig, LocalTokenizer,
    architecture::{HookedCausalLanguageModel, HookedModel, StagedModel},
    cache::CacheConfig,
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    generate_causal_with_hooks,
    intervention::{Hooks, Layer},
};

/// CPU backend with F32 activations and I32 token IDs.
type Cpu = Flex<f32, i32>;

/// Contrasting prompts; the vector points from the second column to the first.
const PAIRS: [(&str, &str); 6] = [
    ("I am so happy", "I am so sad"),
    ("This is wonderful", "This is terrible"),
    ("She smiled with joy", "She cried with grief"),
    ("What a beautiful day", "What an awful day"),
    ("We love this place", "We hate this place"),
    ("The news was great", "The news was horrible"),
];
/// Prompt used when the command line names none.
const PROMPT: &str = "When I opened the letter, I felt";
/// Multiples of the vector to add; zero is the unchanged model.
///
/// Much larger multiples push activations far from anything seen in training,
/// and the text degrades into repetition.
const STRENGTHS: [f32; 3] = [-1.0, 0.0, 1.0];
/// Tokens generated for each strength.
const NEW_TOKENS: usize = 24;

/// Loads the checkpoint, builds the vector, and prints one continuation per strength.
fn main() -> Result<(), Box<dyn StdError>> {
    let mut arguments = std::env::args().skip(1);
    let root = arguments
        .next()
        .ok_or("usage: steering MODEL [\"PROMPT\"]")?;
    let prompt = arguments.next().unwrap_or_else(|| PROMPT.into());
    let device = Default::default();
    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: DTypePolicy::Cast(TensorDType::F32),
            ..LoadOptions::default()
        },
        ..AutoLoadOptions::default()
    };
    let loaded = AutoCausalLm::<Cpu>::load_local(&root, &options, &device)?;
    let model = loaded.model();
    let tokenizer = loaded
        .tokenizer()
        .ok_or("the model comes without a tokenizer")?;

    // Two thirds of the way up, a middle layer that is late enough to hold sentiment
    // and early enough for later blocks to act on it. Other layers are worth trying.
    let layer = 2 * model.num_layers() / 3;
    let vector = steering_vector(model, tokenizer, layer, &device)?;
    let prompt = encode(tokenizer, &prompt)?;
    let request = CausalGenerationRequest {
        prompt: input(&prompt, &device),
        cache: CacheConfig::new(1, prompt.len() + NEW_TOKENS)?,
        generation: GenerationConfig {
            max_new_tokens: NEW_TOKENS,
            ..GenerationConfig::default()
        },
        prefill_chunk_size: None,
        vocabulary_size: model.config().vocabulary_size(),
    };
    for strength in STRENGTHS {
        let new_ids = steer(model, request.clone(), layer, vector.clone() * strength)?;
        let text = tokenizer.decode(&[&prompt[..], &new_ids].concat(), true)?;
        println!("{strength:>+5.1}  {text:?}");
    }
    Ok(())
}

// ANCHOR: vector
/// Mean difference of last-token residuals between the prompt pairs, `[1, 1, channel]`.
fn steering_vector<M>(
    model: &M,
    tokenizer: &LocalTokenizer,
    layer: usize,
    device: &FlexDevice,
) -> Result<Tensor<Cpu, 3>, Box<dyn StdError>>
where
    M: HookedModel<Cpu, Input = CausalLmInput<Cpu>, Output = CausalLmOutput<Cpu>>,
{
    let last_residual = |text: &str| -> Result<Tensor<Cpu, 3>, Box<dyn StdError>> {
        let ids = encode(tokenizer, text)?;
        let mut hooks = Hooks::new();
        let point = Layer::decoder(layer).residual_post().token(ids.len() - 1);
        let residual = hooks.capture(point);
        model.forward_with_hooks(input(&ids, device), &ForwardOptions::default(), &mut hooks)?;
        Ok(hooks.get(&residual)?)
    };
    let mut differences = Vec::new();
    for (positive, negative) in PAIRS {
        differences.push(last_residual(positive)? - last_residual(negative)?);
    }
    Ok(Tensor::cat(differences, 0).mean_dim(0))
}
// ANCHOR_END: vector

// ANCHOR: generate
/// Generates with `change` added to the residual stream leaving block `layer`.
///
/// Returns the new tokens of the first row.
fn steer<B: Backend, M: HookedCausalLanguageModel<B>>(
    model: &M,
    request: CausalGenerationRequest<B>,
    layer: usize,
    change: Tensor<B, 3>,
) -> transformers::Result<Vec<u32>> {
    let mut hooks = Hooks::new();
    // `[1, 1, channel]` broadcasts over the prompt, then over every new token.
    hooks.edit(Layer::decoder(layer).residual_post(), move |hidden| {
        hidden + change.clone()
    });
    let output = generate_causal_with_hooks(model, request, &mut hooks)?;
    Ok(output.sequences[0].token_ids.clone())
}
// ANCHOR_END: generate

/// Token IDs of one text, with the tokenizer's own special tokens.
fn encode(tokenizer: &LocalTokenizer, text: &str) -> Result<Vec<u32>, Box<dyn StdError>> {
    Ok(tokenizer
        .encode(text, &EncodeOptions::default())?
        .token_ids()[0]
        .clone())
}

/// One unpadded sequence as a `[1, token]` model input.
fn input(ids: &[u32], device: &FlexDevice) -> CausalLmInput<Cpu> {
    let ids = ids.iter().map(|&id| id as i32).collect::<Vec<_>>();
    let shape = [1, ids.len()];
    CausalLmInput::new(Tensor::from_data(TensorData::new(ids, shape), device))
}

#[cfg(test)]
#[path = "guide/steering_tests.rs"]
mod tests;
