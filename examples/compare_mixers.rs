//! Swap the sequence mixer, keep everything else, and see which ones learn to copy.
//!
//! ```text
//! cargo run --release --locked --features autodiff --example compare_mixers
//! ```
//!
//! Every candidate is the same two-block model of width 64 without feed-forward
//! layers, trained from scratch with the same updates on the same repeated random
//! sequences as the `guide` example. Only `MixerSpec` changes. The table reports
//! the held-out loss on repeated tokens in nats as training proceeds: guessing
//! costs `ln 64 = 4.16`, and a model that copies approaches zero. The whole table
//! takes two to three minutes; name mixers after `--` to run only those.
//!
//! This is a small, single-seed demonstration of how to vary an architecture. It
//! does not rank the mechanisms: a different width, budget, or learning rate can
//! change the order. Token IDs are `[batch, token]`; training runs in F32 on Flex.

#[path = "guide/data.rs"]
mod data;

use std::{error::Error, time::Instant};

use burn::{
    backend::{Autodiff, Flex},
    module::{AutodiffModule, Module},
    optim::{AdamWConfig, GradientsParams, Optimizer},
    tensor::backend::Backend,
};
use data::{RepeatedBatch, TOKENS, VOCABULARY};
use transformers::{
    ForwardOptions, LogitsSelection, SplitMix64,
    architecture::{
        AttentionSpec, DecoderLayerSpec, DecoderSpec, DifferentialAttentionSpec, FeedForwardSpec,
        MixerSpec, MlaSpec, NormPlacement, NormalizationSpec, PositionEncodingSpec,
        ResidualTopology, RopeScaling, ScoreScale, SlidingWindowSpec,
    },
    attention::AttentionConnectivity,
    models::custom::ModularCausalLm,
    training::{cross_entropy, log_softmax},
};

/// CPU backend with F32 activations and I32 token IDs.
type Cpu = Flex<f32, i32>;
/// The same backend with a gradient tape.
type Train = Autodiff<Cpu>;

/// Residual width shared by every candidate.
const WIDTH: usize = 64;
/// Updates after which the held-out loss is reported; the last one ends training.
const CHECKPOINTS: [usize; 6] = [150, 300, 450, 600, 750, 900];

// ANCHOR: mixers
/// Rotary positions over all `channels` of a head.
fn rope(channels: usize) -> PositionEncodingSpec {
    PositionEncodingSpec::Rope {
        theta: 10_000.0,
        rotary_dim: channels,
        scaling: RopeScaling::None,
    }
}

/// Two-head attention with the given positions, the baseline of the comparison.
fn attention(position: PositionEncodingSpec) -> AttentionSpec {
    AttentionSpec {
        query_heads: 2,
        key_value_heads: 2,
        head_dim: 32,
        query_key_norm: false,
        output_gate: false,
        position,
    }
}

/// Every candidate mixer with the name it has on the command line.
fn mixers() -> Vec<(&'static str, MixerSpec)> {
    vec![
        ("attention", MixerSpec::Attention(attention(rope(32)))),
        (
            "no-positions",
            MixerSpec::Attention(attention(PositionEncodingSpec::None)),
        ),
        (
            "sliding-window",
            MixerSpec::SlidingAttention(SlidingWindowSpec {
                attention: attention(rope(32)),
                window: 6, // shorter than the shortest period
            }),
        ),
        (
            "latent",
            MixerSpec::Mla(MlaSpec {
                query_heads: 2,
                content_head_dim: 16,
                rotary_head_dim: 16,
                value_head_dim: 32,
                key_value_lora_rank: 32,
                query_lora_rank: None,
                position: rope(16),
                score_scale: ScoreScale::Auto,
                connectivity: AttentionConnectivity::Global,
                latent_norm_epsilon: None,
            }),
        ),
        (
            "differential",
            MixerSpec::DifferentialAttention(DifferentialAttentionSpec {
                query_heads: 2,
                key_value_heads: 2,
                head_dim: 32,
                lambda_init: 0.2,
                position: rope(32),
                connectivity: AttentionConnectivity::Global,
                bias: false,
            }),
        ),
    ]
}
// ANCHOR_END: mixers

// ANCHOR: spec
/// Two identical blocks around `mixer`; no other choice differs between candidates.
fn decoder(mixer: MixerSpec) -> DecoderSpec {
    let norm = NormalizationSpec::Rms {
        epsilon: 1e-6,
        zero_centered: false,
    };
    let block = DecoderLayerSpec {
        mixer,
        feed_forward: FeedForwardSpec::None,
        mixer_norm: norm,
        feed_forward_norm: norm,
        norm_placement: NormPlacement::Pre,
        residual: ResidualTopology::Add,
    };
    DecoderSpec {
        vocabulary_size: VOCABULARY,
        hidden_size: WIDTH,
        layers: vec![block; 2],
        final_norm: norm,
        tie_word_embeddings: false,
        max_position_embeddings: TOKENS,
        embedding_scale: None,
        final_logit_softcap: None,
    }
}
// ANCHOR_END: spec

/// Trains the requested candidates and prints one table row for each.
fn main() -> Result<(), Box<dyn Error>> {
    let requested = std::env::args().skip(1).collect::<Vec<_>>();
    let candidates = mixers();
    if let Some(unknown) = requested
        .iter()
        .find(|name| !candidates.iter().any(|(known, _)| known == name))
    {
        let known = candidates.iter().map(|(name, _)| *name).collect::<Vec<_>>();
        return Err(format!(
            "unknown mixer {unknown:?}; choose from {}",
            known.join(", ")
        )
        .into());
    }
    print!("{:<16}{:>11}", "loss at step", "parameters");
    CHECKPOINTS.iter().for_each(|step| print!("{step:>7}"));
    println!("{:>9}", "seconds");
    for (name, mixer) in candidates {
        if requested.is_empty() || requested.iter().any(|request| request == name) {
            let started = Instant::now();
            let (parameters, losses) = train(decoder(mixer), &CHECKPOINTS)?;
            print!("{name:<16}{parameters:>11}");
            losses.iter().for_each(|loss| print!("{loss:>7.2}"));
            println!("{:>9.0}", started.elapsed().as_secs_f32());
        }
    }
    Ok(())
}

// ANCHOR: train
/// Trains `spec` from scratch; returns its size and its held-out loss at each checkpoint.
fn train(spec: DecoderSpec, checkpoints: &[usize]) -> Result<(usize, Vec<f32>), Box<dyn Error>> {
    let device = Default::default();
    Train::seed(&device, 1);
    let policy = spec.scaled_init_policy(0.02);
    let mut model = ModularCausalLm::<Train>::init_with(spec, &policy, &device)?;
    let mut optimizer = AdamWConfig::new().with_weight_decay(0.01).init();
    let mut random = SplitMix64::new(1);
    let mut losses = Vec::new();
    for step in 1..=checkpoints.last().copied().unwrap_or(0) {
        let batch = RepeatedBatch::sample(32, &mut random);
        let logits = model
            .forward(batch.input(&device), &every_position())?
            .logits;
        let targets = batch.targets(&device).flatten::<1>(0, 1);
        let loss = cross_entropy(logits.flatten::<2>(0, 1), targets)?;
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(3e-3, model, gradients);
        if checkpoints.contains(&step) {
            losses.push(held_out_loss(&model.valid())?);
        }
    }
    Ok((model.num_params(), losses))
}
// ANCHOR_END: train

/// Mean loss on the repeated tokens of 64 sequences that training never sees.
fn held_out_loss(model: &ModularCausalLm<Cpu>) -> Result<f32, Box<dyn Error>> {
    let device = Default::default();
    let batch = RepeatedBatch::sample(64, &mut SplitMix64::new(0xE7A1));
    let logits = model
        .forward(batch.input(&device), &every_position())?
        .logits;
    let targets = batch.targets::<Cpu>(&device).unsqueeze_dim::<3>(2);
    let losses = log_softmax(logits, 2)?.gather(2, targets).neg();
    let repeats = batch.repeats::<Cpu>(&device);
    let loss = (losses.squeeze_dim::<2>(2) * repeats.clone()).sum() / repeats.sum();
    Ok(loss.into_scalar())
}

/// Requests logits at every position; the default returns only the last one.
fn every_position() -> ForwardOptions {
    ForwardOptions {
        logits: LogitsSelection::All,
        ..ForwardOptions::default()
    }
}

#[cfg(test)]
#[path = "guide/compare_mixers_tests.rs"]
mod tests;
