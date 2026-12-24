//! Linear probes: what can be read off the residual stream after each block?
//!
//! A probe is a linear classifier `softmax(W h + b)` trained on frozen
//! activations `h`. If it predicts a property on held-out data, that property is
//! linearly encoded at that point. The probes here ask for the token *before*
//! the current one, which the embedding cannot know, and for the token *after*
//! it, which only a model that has already copied can know.

use burn::{
    module::AutodiffModule,
    nn::{Linear, LinearConfig},
    optim::{AdamConfig, GradientsParams, Optimizer},
    tensor::{
        ElementConversion, Int, Tensor, TensorData,
        backend::{AutodiffBackend, Backend},
    },
};
use transformers::{
    SplitMix64,
    intervention::{Hooks, Layer, Point, Stack},
    models::custom::ModularCausalLm,
    training::cross_entropy,
};

use crate::{
    Result,
    data::{RepeatedBatch, TOKENS, VOCABULARY},
    training::evaluate,
};

/// Full-batch Adam updates per probe.
const STEPS: usize = 150;

/// Every point at which the residual stream is probed, with its printed name.
pub fn points() -> [(&'static str, Point<3>); 3] {
    [
        ("embedding", Stack::Decoder.embedding()),
        ("after block 0", Layer::decoder(0).residual_post()),
        ("after block 1", Layer::decoder(1).residual_post()),
    ]
}

/// Token to read out, as an offset from the current position.
pub const TARGETS: [(&str, isize); 3] = [("previous", -1), ("current", 0), ("next", 1)];

// ANCHOR: dataset
/// Activations `[examples, channel]` at one point, for every position after the first copy.
fn activations<B: Backend>(
    model: &ModularCausalLm<B>,
    batch: &RepeatedBatch,
    point: &Point<3>,
    device: &B::Device,
) -> Result<Tensor<B, 2>> {
    let mut hooks = Hooks::new();
    let capture = hooks.capture(point);
    evaluate(model, batch, &mut hooks, device)?;
    let rows = positions(batch).map(|(row, position)| (row * TOKENS + position) as i32);
    let rows = Tensor::<B, 1, Int>::from_ints(rows.collect::<Vec<_>>().as_slice(), device);
    Ok(hooks.get(&capture)?.flatten::<2>(0, 1).select(0, rows))
}

/// The token `offset` places from each of those positions, `[examples]`.
fn labels<B: Backend>(
    batch: &RepeatedBatch,
    offset: isize,
    device: &B::Device,
) -> Tensor<B, 1, Int> {
    let ids = positions(batch)
        .map(|(row, position)| batch.rows[row][position.wrapping_add_signed(offset)])
        .collect::<Vec<_>>();
    let count = ids.len();
    Tensor::from_data(TensorData::new(ids, [count]), device)
}

/// Every `(row, position)` whose token already appeared one period earlier.
fn positions(batch: &RepeatedBatch) -> impl Iterator<Item = (usize, usize)> + '_ {
    let periods = batch.periods.iter().enumerate();
    periods.flat_map(|(row, &period)| (period..TOKENS).map(move |position| (row, position)))
}
// ANCHOR_END: dataset

// ANCHOR: probe
/// Trains one probe on `train` and returns its accuracy on `test`.
fn probe<B: AutodiffBackend>(
    train: (Tensor<B::InnerBackend, 2>, Tensor<B::InnerBackend, 1, Int>),
    test: (Tensor<B::InnerBackend, 2>, Tensor<B::InnerBackend, 1, Int>),
    device: &B::Device,
) -> Result<f32> {
    let [_, channels] = train.0.dims();
    let mut probe: Linear<B> = LinearConfig::new(channels, VOCABULARY).init(device);
    let mut optimizer = AdamConfig::new().init();
    // Frozen activations enter the tape as constants: only the probe learns.
    let (inputs, labels) = (Tensor::from_inner(train.0), Tensor::from_inner(train.1));
    for _ in 0..STEPS {
        let loss = cross_entropy(probe.forward(inputs.clone()), labels.clone())?;
        let gradients = GradientsParams::from_grads(loss.backward(), &probe);
        probe = optimizer.step(0.03, probe, gradients);
    }
    let predictions = probe.valid().forward(test.0).argmax(1).squeeze_dim::<1>(1);
    let correct = predictions.equal(test.1).float().mean();
    Ok(correct.into_scalar().elem())
}
// ANCHOR_END: probe

/// Held-out accuracy for every probed point (rows) and target (columns).
pub fn accuracies<B: AutodiffBackend>(
    model: &ModularCausalLm<B::InnerBackend>,
    device: &B::Device,
) -> Result<Vec<Vec<f32>>> {
    B::seed(device, 7);
    let mut random = SplitMix64::new(7);
    let train = RepeatedBatch::sample(192, &mut random);
    let test = RepeatedBatch::sample(64, &mut random);
    let mut table = Vec::new();
    for (_, point) in points() {
        let inputs = activations(model, &train, &point, device)?;
        let held_out = activations(model, &test, &point, device)?;
        let row = TARGETS.iter().map(|&(_, offset)| {
            probe::<B>(
                (inputs.clone(), labels(&train, offset, device)),
                (held_out.clone(), labels(&test, offset, device)),
                device,
            )
        });
        table.push(row.collect::<Result<Vec<_>>>()?);
    }
    Ok(table)
}

/// Prints how well each neighbor of a token can be read at each point.
pub fn run<B: AutodiffBackend>(
    model: &ModularCausalLm<B::InnerBackend>,
    device: &B::Device,
) -> Result<()> {
    print!("{:<16}", "probe accuracy");
    TARGETS.iter().for_each(|(name, _)| print!("{name:>10}"));
    println!();
    for ((name, _), row) in points().iter().zip(accuracies::<B>(model, device)?) {
        print!("{name:<16}");
        row.iter()
            .for_each(|accuracy| print!("{:>9.0}%", 100.0 * accuracy));
        println!();
    }
    Ok(())
}
