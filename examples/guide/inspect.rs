//! Reads attention patterns out of the trained model and scores every head.
//!
//! A pattern has axes `[batch, head, query, key]`, and each of its rows sums to
//! one. A *template* of the same shape marks the keys that a hypothesis predicts
//! for each query, so the mean attention landing on the template scores how well
//! a head fits the hypothesis: 1 for a perfect fit, about `1 / query` for a head
//! that attends evenly.

use std::path::Path;

use burn::tensor::{Tensor, TensorData, backend::Backend};
use transformers::{
    architecture::StagedModel, intervention::Hooks, models::custom::ModularCausalLm,
};

use crate::{
    Result,
    data::{RepeatedBatch, TOKENS},
    plot,
    training::{evaluate, held_out},
};

// ANCHOR: capture
/// Captures the attention pattern of every block, `[batch, head, query, key]`.
pub fn attention_patterns<B: Backend>(
    model: &ModularCausalLm<B>,
    batch: &RepeatedBatch,
    device: &B::Device,
) -> Result<Vec<Tensor<B, 4>>> {
    let mut hooks = Hooks::new();
    let captures = (0..model.num_layers())
        .map(|layer| hooks.capture(model.layer(layer).self_attention().pattern()))
        .collect::<Vec<_>>();
    evaluate(model, batch, &mut hooks, device)?;
    captures
        .iter()
        .map(|capture| Ok(hooks.get(capture)?))
        .collect()
}
// ANCHOR_END: capture

// ANCHOR: scores
/// Marks one key per query: `key(query, period)`, for queries after the first copy.
fn template<B: Backend>(
    batch: &RepeatedBatch,
    key: impl Fn(usize, usize) -> usize,
    device: &B::Device,
) -> Tensor<B, 4> {
    let mut marks = vec![0.0_f32; batch.rows.len() * TOKENS * TOKENS];
    for (row, &period) in batch.periods.iter().enumerate() {
        for query in period..TOKENS {
            marks[(row * TOKENS + query) * TOKENS + key(query, period)] = 1.0;
        }
    }
    let shape = [batch.rows.len(), 1, TOKENS, TOKENS];
    Tensor::from_data(TensorData::new(marks, shape), device)
}

/// Mean attention that each head pays to the marked keys.
fn score<B: Backend>(pattern: &Tensor<B, 4>, template: &Tensor<B, 4>) -> Result<Vec<f32>> {
    let [_, heads, _, _] = pattern.dims();
    let marked = (pattern.clone() * template.clone()) // the template broadcasts over heads
        .sum_dim(0)
        .sum_dim(2)
        .sum_dim(3)
        .reshape([heads]);
    Ok((marked / template.clone().sum()).into_data().to_vec()?)
}

/// How strongly one head shows each half of the induction circuit.
#[derive(Clone, Copy, Debug)]
pub struct HeadScores {
    /// Block and head index.
    pub head: (usize, usize),
    /// Attention from each token to the one before it.
    pub previous_token: f32,
    /// Attention from each token to the one *after* its previous occurrence.
    pub induction: f32,
}

/// Scores every head of the model against both hypotheses.
pub fn head_scores<B: Backend>(
    patterns: &[Tensor<B, 4>],
    batch: &RepeatedBatch,
    device: &B::Device,
) -> Result<Vec<HeadScores>> {
    let previous = template(batch, |query, _| query - 1, device);
    let induction = template(batch, |query, period| query - period + 1, device);
    let mut scores = Vec::new();
    for (layer, pattern) in patterns.iter().enumerate() {
        let pairs = score(pattern, &previous)?
            .into_iter()
            .zip(score(pattern, &induction)?);
        for (head, (previous_token, induction)) in pairs.enumerate() {
            scores.push(HeadScores {
                head: (layer, head),
                previous_token,
                induction,
            });
        }
    }
    Ok(scores)
}
// ANCHOR_END: scores

/// Prints the catalog and the head scores, and draws one sequence's patterns.
pub fn run<B: Backend>(model: &ModularCausalLm<B>, root: &Path, device: &B::Device) -> Result<()> {
    println!("activation points:");
    // ANCHOR: catalog
    for point in model.activation_points() {
        println!("  {:<46}{:?}", point.name, point.axes);
    }
    // ANCHOR_END: catalog

    let batch = held_out();
    let patterns = attention_patterns(model, &batch, device)?;
    println!("\n{:<8}{:>15}{:>11}", "head", "previous token", "induction");
    for scores in head_scores(&patterns, &batch, device)? {
        let (layer, head) = scores.head;
        println!(
            "L{layer}H{head}{:>19.2}{:>11.2}",
            scores.previous_token, scores.induction
        );
    }

    let figure = root.join("attention_patterns.svg");
    plot::attention_patterns(&patterns, 0, batch.periods[0], &figure)?;
    println!(
        "\ndrew the patterns of one sequence in {}",
        figure.display()
    );
    Ok(())
}
