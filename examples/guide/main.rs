//! Find induction heads in a transformer you trained yourself.
//!
//! This is the project that the book's "Basic Workflow" chapters explain
//! (`book/src/basic-workflow`), which include their code from these files. It
//! needs no download and takes under a minute on a laptop CPU:
//!
//! ```text
//! cargo run --release --locked --features autodiff --example guide
//! ```
//!
//! Run one step at a time by naming it: `-- train`, `-- inspect`,
//! `-- intervene`, `-- probe`, or `-- generate`. `train` writes its model to
//! `target/guide`, and the other steps read it from there.
//!
//! The model is a two-block attention-only transformer trained on repeated
//! random sequences. During training it suddenly learns to copy, through the
//! circuit that Olsson et al. describe in "In-context Learning and Induction
//! Heads" (<https://arxiv.org/abs/2209.11895>): a block-0 head marks every token
//! with its predecessor, and a block-1 head searches for "the position whose
//! predecessor is the current token" and copies what it finds there.
//!
//! Token IDs are `[batch, token]`, hidden states `[batch, token, channel]`, and
//! attention patterns `[batch, head, query, key]`. Everything runs in F32 on the
//! Flex CPU backend, without padding or dropout; only `generate` keeps a decode state.

mod data;
mod generate;
mod inspect;
mod intervene;
mod model;
mod plot;
mod probe;
mod training;

use std::{error::Error, path::Path};

use burn::backend::{Autodiff, Flex};

/// CPU backend with F32 activations and I32 token IDs.
type Cpu = Flex<f32, i32>;
/// Any failure of an example step, with its message.
type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Directory that holds the trained model and the figures.
const ARTIFACTS: &str = "target/guide";

// ANCHOR: main
/// Runs the steps named on the command line, or all of them in order.
fn main() -> Result<()> {
    let device = Default::default();
    let root = Path::new(ARTIFACTS);
    let mut steps = std::env::args().skip(1).collect::<Vec<_>>();
    if steps.is_empty() {
        steps = ["train", "inspect", "intervene", "probe", "generate"]
            .map(String::from)
            .to_vec();
    }
    for step in steps {
        println!("== {step} ==");
        match step.as_str() {
            "train" => {
                let config = training::TrainingConfig::default();
                training::run::<Autodiff<Cpu>>(&config, root, &device)?;
            }
            "inspect" => inspect::run(&model::load::<Cpu>(root, &device)?, root, &device)?,
            "intervene" => intervene::run(&model::load::<Cpu>(root, &device)?, &device)?,
            "generate" => generate::run(&model::load::<Cpu>(root, &device)?, &device)?,
            "probe" => probe::run::<Autodiff<Cpu>>(&model::load(root, &device)?, &device)?,
            other => return Err(format!("unknown step {other:?}").into()),
        }
        println!();
    }
    Ok(())
}
// ANCHOR_END: main

#[cfg(test)]
#[path = "guide_tests.rs"]
mod tests;
