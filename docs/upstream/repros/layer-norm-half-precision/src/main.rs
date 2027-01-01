//! Burn 0.21's default layer normalization squares in the dtype of its input.
//!
//! `burn::nn::LayerNorm` calls `ModuleOps::layer_norm`. Its default body computes the mean, the
//! squared distances, and their mean in the dtype of the input. F16 ends at 65,504, so a channel
//! more than 255 from the mean has an infinite square: the variance is infinite, and every
//! channel of that token becomes zero. Flex and LibTorch override the operation; `burn-cubecl`
//! and `burn-autodiff` do not.
//!
//! Each backend normalizes two tokens of four channels in F32 and in F16.

use burn::{
    backend::{Autodiff, Flex},
    nn::LayerNormConfig,
    tensor::{DType, Tensor, backend::Backend},
};

/// Two tokens. The first has a channel 300 from its mean.
const TOKENS: [[f32; 4]; 2] = [[400.0, 4.0, -8.0, 1.0], [4.0, 1.0, -8.0, 2.0]];

/// Normalizes [`TOKENS`] on `B` in `dtype`.
fn normalize<B: Backend>(dtype: DType) -> Vec<f32> {
    let device = B::Device::default();
    let mut norm = LayerNormConfig::new(4).init::<B>(&device);
    norm.gamma = norm.gamma.map(|gamma| gamma.cast(dtype));
    norm.beta = norm.beta.map(|beta| beta.map(|beta| beta.cast(dtype)));
    let input = Tensor::<B, 2>::from_floats(TOKENS, &device).cast(dtype);
    let output = norm.forward(input).cast(DType::F32);
    output.into_data().to_vec().expect("F32 values")
}

/// Prints both results on `B` and returns their largest difference.
fn run<B: Backend>(name: &str) -> f32 {
    let [full, half] = [DType::F32, DType::F16].map(normalize::<B>);
    println!("{name}:");
    let mut largest = 0.0_f32;
    for (token, (full, half)) in full.chunks(4).zip(half.chunks(4)).enumerate() {
        println!("  token {token}: F32 {full:>8.4?}  F16 {half:>8.4?}");
        for (full, half) in full.iter().zip(half) {
            largest = largest.max((full - half).abs());
        }
    }
    largest
}

/// Runs every backend that was compiled in and reports the largest difference.
fn main() {
    let mut largest = run::<Flex>("flex (control)");
    largest = largest.max(run::<Autodiff<Flex>>("flex with autodiff"));
    #[cfg(feature = "metal")]
    {
        largest = largest.max(run::<burn::backend::Metal>("metal"));
    }
    #[cfg(feature = "cuda")]
    {
        largest = largest.max(run::<burn::backend::Cuda>("cuda"));
    }
    println!("largest difference {largest:.4}");
}
