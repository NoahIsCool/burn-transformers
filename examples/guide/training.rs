//! Next-token training with an ordinary Burn optimizer loop.
//!
//! The objective is the mean cross entropy of every next token, in nats. It
//! cannot reach zero, because the first copy of each sequence is random:
//! guessing among 64 tokens costs `ln 64 = 4.16`. Reporting the first copy and
//! the repeats separately shows when the model learns to copy.

use std::{fs, path::Path, time::Instant};

use burn::{
    module::AutodiffModule,
    optim::{AdamWConfig, GradientsParams, Optimizer},
    tensor::{
        ElementConversion, Tensor,
        backend::{AutodiffBackend, Backend},
    },
};
use transformers::{
    ForwardOptions, LogitsSelection, SplitMix64,
    intervention::Hooks,
    models::custom::ModularCausalLm,
    training::{cross_entropy, log_softmax},
};

use crate::{Result, data::RepeatedBatch, model, plot};

/// Generator seed of the held-out batch, disjoint from every training seed used here.
const HELD_OUT_SEED: u64 = 0xE7A1;

// ANCHOR: config
/// Everything that decides how the model is trained.
pub struct TrainingConfig {
    /// Number of AdamW updates.
    pub steps: usize,
    /// Sequences per update.
    pub batch_size: usize,
    /// Constant learning rate.
    pub learning_rate: f64,
    /// Seed of both the initial weights and the training sequences.
    pub seed: u64,
}

impl Default for TrainingConfig {
    /// The setting that the book's numbers and figures come from.
    fn default() -> Self {
        Self {
            steps: 500,
            batch_size: 32,
            learning_rate: 3e-3,
            seed: 1,
        }
    }
}
// ANCHOR_END: config

// ANCHOR: evaluate
/// Mean next-token loss of one batch, split by whether the token could be copied.
#[derive(Clone, Copy, Debug)]
pub struct Losses {
    /// Loss on the first copy, whose tokens are random.
    pub first_copy: f32,
    /// Loss on every later copy, whose tokens are predictable.
    pub repeats: f32,
}

/// Evaluates `model` on `batch` while `hooks` observe or change its activations.
pub fn evaluate<B: Backend>(
    model: &ModularCausalLm<B>,
    batch: &RepeatedBatch,
    hooks: &mut Hooks<'_, B>,
    device: &B::Device,
) -> Result<Losses> {
    let output = model.forward_with_hooks(batch.input(device), &every_position(), hooks)?;
    let targets = batch.targets::<B>(device).unsqueeze_dim::<3>(2);
    let losses = log_softmax(output.logits, 2)?
        .gather(2, targets)
        .squeeze_dim::<2>(2)
        .neg();
    let repeats = batch.repeats::<B>(device);
    let first = repeats.ones_like() - repeats.clone();
    let mean = |mask: Tensor<B, 2>| {
        let total = (losses.clone() * mask.clone()).sum() / mask.sum();
        total.into_scalar().elem::<f32>()
    };
    Ok(Losses {
        first_copy: mean(first),
        repeats: mean(repeats),
    })
}
// ANCHOR_END: evaluate

// ANCHOR: helpers
/// Requests logits at every position; the default returns only the last one.
pub fn every_position() -> ForwardOptions {
    ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    }
}

/// The fixed batch of 64 sequences behind every loss and head score that the guide reports.
pub fn held_out() -> RepeatedBatch {
    RepeatedBatch::sample(64, &mut SplitMix64::new(HELD_OUT_SEED))
}
// ANCHOR_END: helpers

// ANCHOR: train
/// Trains a fresh model, calling `report` with held-out losses every 50 steps.
pub fn train<B: AutodiffBackend>(
    config: &TrainingConfig,
    device: &B::Device,
    mut report: impl FnMut(usize, Losses),
) -> Result<ModularCausalLm<B>> {
    B::seed(device, config.seed);
    let mut model = model::init::<B>(model::architecture(), device)?;
    let mut optimizer = AdamWConfig::new().with_weight_decay(0.01).init();
    let mut random = SplitMix64::new(config.seed);
    let held_out = held_out();

    for step in 0..=config.steps {
        if step % 50 == 0 {
            // `valid` gives the same weights on the plain backend, without a tape.
            let losses = evaluate(&model.valid(), &held_out, &mut Hooks::new(), device)?;
            report(step, losses);
        }
        if step == config.steps {
            break;
        }
        let batch = RepeatedBatch::sample(config.batch_size, &mut random);
        let logits = model
            .forward(batch.input(device), &every_position())?
            .logits;
        let loss = cross_entropy(
            logits.flatten::<2>(0, 1),                // [batch * token, vocabulary]
            batch.targets(device).flatten::<1>(0, 1), // [batch * token]
        )?;
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(config.learning_rate, model, gradients);
    }
    Ok(model)
}
// ANCHOR_END: train

/// Trains, prints the learning curve, and saves the model with a plot of the curve.
pub fn run<B: AutodiffBackend>(
    config: &TrainingConfig,
    root: &Path,
    device: &B::Device,
) -> Result<()> {
    fs::create_dir_all(root)?;
    let started = Instant::now();
    println!("{:>5}{:>13}{:>10}", "step", "first copy", "repeats");
    let mut curve = Vec::new();
    let model = train::<B>(config, device, |step, losses| {
        println!(
            "{step:>5}{:>13.2}{:>10.2}",
            losses.first_copy, losses.repeats
        );
        curve.push((step, losses));
    })?;
    // Save the training model itself: `valid()` drops Burn 0.21's layout mappers.
    model::save(&model, root)?;
    plot::learning_curve(&curve, &root.join("learning_curve.svg"))?;
    println!(
        "trained in {:.0}s; saved to {}",
        started.elapsed().as_secs_f32(),
        root.display()
    );
    Ok(())
}
