//! Reproducible low-rank adapters for every matrix of a model.
//!
//! Nothing is drawn at random, so two models on different backends, or from different files,
//! can carry the same adapter.

#![allow(
    dead_code,
    reason = "each integration-test crate includes this module and uses a subset"
)]

use burn::tensor::{Tensor, TensorData, backend::Backend};
use transformers::adapter::{AdapterFactors, AdapterLayout, AdapterSet, ExpertStack, StackAxes};

/// Uploads row-major `values` as a floating tensor of `shape`.
pub(crate) fn upload<B: Backend, const D: usize>(
    values: Vec<f32>,
    shape: [usize; D],
    device: &B::Device,
) -> Tensor<B, D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

/// Deterministic values `sin(0.731 (i + phase))` for `count` elements.
pub(crate) fn wave(count: usize, phase: f32) -> Vec<f32> {
    (0..count)
        .map(|index| ((index as f32 + phase) * 0.731).sin())
        .collect()
}

/// Builds an adapter for every module of a layout, whose factors are [`wave`] values.
///
/// `phase` tells adapters apart; within one, every module has a phase of its own.
pub(crate) fn wave_adapter<B: Backend>(
    name: &str,
    layout: &AdapterLayout,
    rank: usize,
    scale: f64,
    phase: f32,
    device: &B::Device,
) -> AdapterSet<B> {
    let mut set = AdapterSet::new(name).expect("name");
    for (index, (module, target)) in layout.modules().enumerate() {
        let phase = phase + index as f32;
        let (input, output) = (target.input(), target.output());
        let factors = match target.stack() {
            None => AdapterFactors::Matrix {
                down: upload(wave(input * rank, phase), [input, rank], device),
                up: upload(wave(rank * output, phase + 0.4), [rank, output], device),
            },
            Some(ExpertStack { experts, axes }) => {
                let (first, second) = match axes {
                    StackAxes::InputOutput => (input, output),
                    StackAxes::OutputInput => (output, input),
                };
                AdapterFactors::Stacked {
                    first: upload(
                        wave(experts * first * rank, phase),
                        [experts, first, rank],
                        device,
                    ),
                    second: upload(
                        wave(experts * rank * second, phase + 0.4),
                        [experts, rank, second],
                        device,
                    ),
                }
            }
        };
        set.insert(module, factors, scale).expect("fitting factors");
    }
    set
}
