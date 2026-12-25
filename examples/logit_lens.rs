//! The logit lens on a real checkpoint: watch a prediction form, block by block.
//!
//! ```text
//! cargo run --release --locked --features tokenizers --example logit_lens -- MODEL ["PROMPT"]
//! ```
//!
//! `MODEL` is a checkpoint folder or a GGUF file, of any family that
//! `AutoCausalLm` loads; nothing is downloaded. For every block `L`, the lens
//! (nostalgebraist, 2020,
//! <https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens>)
//! reads the residual stream `h_L` as if no later block existed:
//! `softmax(unembed(final_norm(h_L)))` at the prompt's last token.
//!
//! The lens is written once for every family. Replacing the residual that leaves
//! the *last* block with `h_L` makes the model apply its own final normalization,
//! unembedding, and logit scaling or capping, whatever they are. Each block then
//! costs one forward pass, which is fine for a prompt.
//!
//! Hidden states are `[batch, token, channel]`. Weights are cast to F32 for the
//! Flex CPU backend. No decode cache or dropout participates.

use std::error::Error as StdError;

use burn::{
    backend::Flex,
    tensor::{activation::softmax, backend::Backend},
};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, CausalLmOutput, EncodeOptions, ForwardOptions,
    architecture::{HookedModel, StagedModel},
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    intervention::Hooks,
};

/// CPU backend with F32 activations and I32 token IDs.
type Cpu = Flex<f32, i32>;

/// Prompt used when the command line names none.
const PROMPT: &str = "The capital of France is";
/// Number of candidates printed for each block.
const CANDIDATES: usize = 4;

/// Loads the checkpoint and prints the lens table for the prompt's last token.
fn main() -> Result<(), Box<dyn StdError>> {
    let mut arguments = std::env::args().skip(1);
    let root = arguments
        .next()
        .ok_or("usage: logit_lens MODEL [\"PROMPT\"]")?;
    let prompt = arguments.next().unwrap_or_else(|| PROMPT.into());

    // ANCHOR: load
    let device = Default::default();
    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: DTypePolicy::Cast(TensorDType::F32),
            ..LoadOptions::default()
        },
        ..AutoLoadOptions::default()
    };
    let model = AutoCausalLm::<Cpu>::load_local(&root, &options, &device)?;
    let tokenizer = model
        .tokenizer()
        .ok_or("the model comes without a tokenizer")?;
    let input = tokenizer
        .encode(&prompt, &EncodeOptions::default())?
        .to_causal_input(&device)?;
    // ANCHOR_END: load

    println!("{prompt:?}\n");
    println!("{:>6}  most likely next tokens", "block");
    for (layer, candidates) in logit_lens(&model, input, CANDIDATES)?.iter().enumerate() {
        print!("{layer:>6}  ");
        for (id, probability) in candidates {
            let token = format!("{:?}", tokenizer.decode(&[*id], false)?);
            print!("{token:<14}{:>4.0}%   ", 100.0 * probability);
        }
        println!();
    }
    Ok(())
}

// ANCHOR: lens
/// A token ID with its probability.
type Candidate = (u32, f32);

/// Reads every block's residual stream through the model's own output layers.
///
/// Returns, for each block, the `count` most likely tokens
/// after the last token of a single unpadded prompt.
fn logit_lens<B, M>(
    model: &M,
    input: CausalLmInput<B>,
    count: usize,
) -> Result<Vec<Vec<Candidate>>, Box<dyn StdError>>
where
    B: Backend,
    M: HookedModel<B, Input = CausalLmInput<B>, Output = CausalLmOutput<B>> + StagedModel<B>,
{
    let options = ForwardOptions::default(); // logits for the last token only

    // 1. One run caches the residual stream leaving every block.
    let mut cache = Hooks::new();
    let residuals = (0..model.num_layers())
        .map(|layer| cache.capture(model.layer(layer).residual_post()))
        .collect::<Vec<_>>();
    model.forward_with_hooks(input.clone(), &options, &mut cache)?;

    // 2. One run per block replaces the final residual with the cached one.
    let last = model.layer(model.num_layers() - 1).residual_post();
    residuals
        .iter()
        .map(|residual| {
            let mut lens = Hooks::new();
            lens.replace(&last, cache.get(residual)?);
            let logits = model.forward_with_hooks(input.clone(), &options, &mut lens)?;
            let probabilities = softmax(logits.logits.flatten::<1>(0, 2), 0);
            let (values, ids) = probabilities.topk_with_indices(count, 0);
            let ids = ids.into_data().iter::<u32>().collect::<Vec<_>>();
            Ok(ids
                .into_iter()
                .zip(values.into_data().iter::<f32>())
                .collect())
        })
        .collect()
}
// ANCHOR_END: lens

#[cfg(test)]
#[path = "guide/logit_lens_tests.rs"]
mod tests;
