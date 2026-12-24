//! Tests the induction hypothesis by changing activations and re-running the model.
//!
//! Attention scores are correlations: they show where a head looks, not whether
//! the prediction depends on it. Ablation removes a head's output and measures
//! the damage. Patching copies one activation from a second run and checks that
//! the prediction follows it.

use burn::tensor::{ElementConversion, Tensor, TensorData, backend::Backend};
use transformers::{
    CausalLmInput, ForwardOptions,
    architecture::StagedModel,
    intervention::{Hooks, Layer},
    models::custom::ModularCausalLm,
};

use crate::{
    Result,
    data::VOCABULARY,
    model::HEADS,
    training::{evaluate, held_out},
};

// ANCHOR: ablate
/// Loss on the repeats after zeroing the output of every listed `(block, head)`.
pub fn ablated_loss<B: Backend>(
    model: &ModularCausalLm<B>,
    heads: &[(usize, usize)],
    device: &B::Device,
) -> Result<f32> {
    let mut hooks = Hooks::new();
    for &(layer, head) in heads {
        let output = Layer::decoder(layer).self_attention().head_context();
        hooks.edit(output.head(head), |context| context.zeros_like());
    }
    Ok(evaluate(model, &held_out(), &mut hooks, device)?.repeats)
}
// ANCHOR_END: ablate

// ANCHOR: patch
/// Outcome of moving one residual vector between two runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Patching {
    /// Prediction for the original prompt.
    pub clean: i32,
    /// Prediction after one earlier token was replaced.
    pub corrupted: i32,
    /// Prediction for the corrupted prompt with one clean vector patched in.
    pub patched: i32,
}

/// Shows that one residual vector decides which token the model copies.
pub fn patch_copied_token<B: Backend>(
    model: &ModularCausalLm<B>,
    device: &B::Device,
) -> Result<Patching> {
    // Twelve distinct tokens, then the first four again. Token 13 stands at
    // position 3 and at the end, so the model should continue with token 14.
    let clean = (10..22).chain(10..14).collect::<Vec<i32>>();
    let copied = 4;
    let mut corrupted = clean.clone();
    corrupted[copied] = 50;

    // The residual stream entering block 1 at the position to be copied.
    let point = model.layer(1).residual_pre().token(copied);
    let mut capture = Hooks::new();
    let vector = capture.capture(&point);
    let clean = predict(model, &clean, &mut capture, device)?;

    let mut patch = Hooks::new();
    patch.replace(&point, capture.get(&vector)?); // [1, 1, channel]
    Ok(Patching {
        clean,
        corrupted: predict(model, &corrupted, &mut Hooks::new(), device)?,
        patched: predict(model, &corrupted, &mut patch, device)?,
    })
}

/// The most likely token after `prompt`.
fn predict<B: Backend>(
    model: &ModularCausalLm<B>,
    prompt: &[i32],
    hooks: &mut Hooks<'_, B>,
    device: &B::Device,
) -> Result<i32> {
    let prompt = TensorData::new(prompt.to_vec(), [1, prompt.len()]);
    let input = CausalLmInput {
        token_ids: Tensor::from_data(prompt, device),
        token_mask: None,
        position_ids: None,
    };
    // The default options return logits for the last position only.
    let output = model.forward_with_hooks(input, &ForwardOptions::default(), hooks)?;
    let next = output.logits.reshape([VOCABULARY]).argmax(0);
    Ok(next.into_scalar().elem())
}
// ANCHOR_END: patch

/// Prints the ablation table and the patching result.
pub fn run<B: Backend>(model: &ModularCausalLm<B>, device: &B::Device) -> Result<()> {
    println!("{:<18}{:>8}", "ablated", "repeats");
    let block = |layer| (0..HEADS).map(|head| (layer, head)).collect::<Vec<_>>();
    let mut ablations = vec![("nothing".to_string(), Vec::new())];
    for (layer, head) in [block(0), block(1)].concat() {
        ablations.push((format!("L{layer}H{head}"), vec![(layer, head)]));
    }
    ablations.push(("all of block 0".into(), block(0)));
    ablations.push(("all of block 1".into(), block(1)));
    for (name, heads) in ablations {
        println!("{name:<18}{:>8.2}", ablated_loss(model, &heads, device)?);
    }

    let result = patch_copied_token(model, device)?;
    println!(
        "\nprediction after the clean prompt:       {}",
        result.clean
    );
    println!(
        "prediction after the corrupted prompt:   {}",
        result.corrupted
    );
    println!(
        "corrupted prompt, one clean vector:      {}",
        result.patched
    );
    Ok(())
}
