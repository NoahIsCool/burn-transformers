//! Trains a low-rank adapter in a frozen model and saves it in PEFT's format.
//!
//! The adapter adds `s (x D) U` to the query and value projections of every block. Only
//! the factors `D` and `U` are trained; gradients pass through the other weights, which
//! stay as they are. Plain Burn does the work: a loss, an optimizer, and a loop.
//!
//! ```text
//! cargo run --release --locked --features autodiff,tokenizers --example lora_train
//! cargo run --release --locked --features autodiff,tokenizers --example lora_train -- MODEL_DIR ADAPTER_DIR ["TEXT"]
//! ```
//!
//! Without arguments, a small random decoder learns a fixed row of token IDs, which only
//! shows that training works. With a local checkpoint, the adapter learns one sentence
//! by heart and is saved. Continue the sentence's beginning with `lora.rs` to see it.

use std::{env, error::Error as StdError, path::PathBuf};

use burn::{
    backend::{Autodiff, Flex},
    module::AutodiffModule,
    optim::{AdamConfig, GradientsParams, Optimizer},
    tensor::{Int, Tensor, TensorData, backend::Backend},
};
use transformers::{
    AutoCausalLm, AutoLoadOptions, CausalLmInput, EncodeOptions, Error, ForwardOptions,
    LogitsSelection, Result,
    adapter::{AdapterTargets, LoraConfig, PeftOrigin, save_peft, train_only_adapters},
    checkpoint::{DTypePolicy, LoadOptions, TensorDType},
    models::llama::{LlamaFamilyConfig, LlamaForCausalLm, LlamaVariant},
    training::cross_entropy,
};

/// CPU backend of the finished model.
type Cpu = Flex<f32, i32>;
/// The same backend with gradients.
type Ad = Autodiff<Cpu>;

/// Name of the adapter while it is attached.
const ADAPTER: &str = "sentence";
/// Step size of Adam.
const LEARNING_RATE: f64 = 2e-3;
/// Number of updates.
const STEPS: usize = 30;

/// Trains on the chosen model and saves the adapter if a folder is given.
fn main() -> std::result::Result<(), Box<dyn StdError>> {
    let mut arguments = env::args().skip(1);
    let Some(root) = arguments.next().map(PathBuf::from) else {
        let (model, losses) = train(random_model()?, &[5, 1, 9, 2, 7, 3, 8, 1, 4], 0.02)?;
        report(&model, &losses)?;
        return Ok(());
    };
    let usage = "usage: lora_train [MODEL_DIR ADAPTER_DIR [TEXT]]";
    let output = arguments.next().map(PathBuf::from).ok_or(usage)?;
    let text = arguments.next().unwrap_or_else(|| {
        "The capital of France is where the river Seine meets a great many bridges.".into()
    });
    if arguments.next().is_some() {
        return Err(usage.into());
    }

    let options = AutoLoadOptions {
        checkpoint: LoadOptions {
            dtype_policy: DTypePolicy::Cast(TensorDType::F32),
            ..LoadOptions::default()
        },
        ..AutoLoadOptions::default()
    };
    let loaded = AutoCausalLm::<Ad>::load_local(&root, &options, &Default::default())?;
    let encoded = loaded
        .tokenizer()
        .ok_or_else(|| Error::Tokenizer("the model directory has no tokenizer.json".into()))?
        .encode(&text, &EncodeOptions::default())?;
    let tokens = encoded.token_ids()[0].iter();
    let tokens: Vec<i64> = tokens.map(|&token| token.into()).collect();

    let (model, losses) = train(loaded.into_model(), &tokens, LEARNING_RATE)?;
    report(&model, &losses)?;
    // ANCHOR: save
    let origin = PeftOrigin {
        base_model: Some(root.display().to_string()),
        task_type: Some("CAUSAL_LM".into()),
    };
    save_peft(&model.adapter_set(ADAPTER)?, &output, &origin)?;
    // ANCHOR_END: save
    println!("Saved {}", output.display());
    Ok(())
}

// ANCHOR: train
/// Attaches a new adapter to a model and fits it to one row of tokens.
///
/// Returns the model without gradients, the adapter still attached, and the loss before
/// every update and after the last.
fn train(
    mut model: AutoCausalLm<Ad>,
    tokens: &[i64],
    learning_rate: f64,
) -> Result<(AutoCausalLm<Cpu>, Vec<f32>)> {
    let device = Default::default();
    Ad::seed(&device, 0);
    // D is random and U is zero, so the new adapter changes nothing yet.
    let recipe = LoraConfig::new(4, 8.0).with_modules(["q_proj", "v_proj"]);
    let adapter = recipe.init(ADAPTER, &model)?;
    model.attach(&adapter)?;
    let mut model = train_only_adapters(model, |name| name == ADAPTER)?;

    let row = TensorData::new(tokens.to_vec(), [1, tokens.len()]);
    let row = Tensor::<Ad, 2, Int>::from_data(row, &device);
    let mut optimizer = AdamConfig::new().init();
    let mut losses = Vec::with_capacity(STEPS + 1);
    for _ in 0..STEPS {
        let loss = next_token_loss(&model, &row)?;
        losses.push(loss.clone().into_scalar());
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(learning_rate, model, gradients);
    }
    losses.push(next_token_loss(&model, &row)?.into_scalar());
    Ok((model.valid(), losses))
}
// ANCHOR_END: train

/// Returns the mean cross entropy of every token given the ones before it.
fn next_token_loss<B: Backend>(
    model: &AutoCausalLm<B>,
    row: &Tensor<B, 2, Int>,
) -> Result<Tensor<B, 1>> {
    let targets = row.dims()[1] - 1;
    let input = CausalLmInput {
        token_ids: row.clone().narrow(1, 0, targets),
        token_mask: None,
        position_ids: None,
    };
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    };
    let logits = model.forward(input, &options)?.logits;
    cross_entropy(
        logits.squeeze_dim(0),
        row.clone().narrow(1, 1, targets).squeeze_dim(0),
    )
}

/// Prints the progress and what the adapter consists of.
fn report(model: &AutoCausalLm<Cpu>, losses: &[f32]) -> Result<()> {
    let set = model.adapter_set(ADAPTER)?;
    println!(
        "{} parameters in {} modules; loss {:.4} -> {:.4} in {STEPS} steps",
        set.num_params(),
        set.len(),
        losses[0],
        losses[losses.len() - 1]
    );
    Ok(())
}

/// Returns a two-layer decoder with random weights.
fn random_model() -> Result<AutoCausalLm<Ad>> {
    let config = LlamaFamilyConfig {
        vocab_size: 16,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        head_dim: 8,
        max_position_embeddings: 32,
        ..LlamaFamilyConfig::new(LlamaVariant::Llama)
    };
    let device = Default::default();
    Ad::seed(&device, 0);
    Ok(AutoCausalLm::Llama(LlamaForCausalLm::init(
        config, &device,
    )?))
}

#[cfg(test)]
#[path = "lora/lora_train_tests.rs"]
mod tests;
