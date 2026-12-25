//! Burn 0.21's CubeCL backends differentiate the exact GELU as if it were the tanh approximation.
//!
//! `activation::gelu` computes `x (1 + erf(x / sqrt(2))) / 2` on every backend. Its backward
//! pass calls `ActivationOps::gelu_backward`, whose default body is the derivative of
//! `gelu_approximate`. Flex overrides it with the exact derivative; `burn-cubecl` does not.
//!
//! Each backend prints the derivative at a few points beside the closed form
//! `Phi(x) + x exp(-x^2 / 2) / sqrt(2 pi)`, and the derivative that autodiff finds when the
//! same formula is written out with `erf`.

use burn::{
    backend::{Autodiff, Flex},
    tensor::{Tensor, activation, backend::AutodiffBackend},
};

/// Points at which the function is differentiated.
const POINTS: [f32; 7] = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];

/// Exact derivatives of the exact GELU at [`POINTS`], from a computation with 50 digits.
const EXACT: [f64; 7] = [
    -0.011_945_647_204_183_93,
    -0.085_231_801_078_196_90,
    -0.083_315_470_587_686_30,
    0.5,
    1.083_315_470_587_686_3,
    1.085_231_801_078_196_9,
    1.011_945_647_204_183_9,
];

/// Returns the derivative of `function` at [`POINTS`] on `A`.
fn derivative<A: AutodiffBackend>(function: fn(Tensor<A, 1>) -> Tensor<A, 1>) -> Vec<f32> {
    let input = Tensor::<A, 1>::from_floats(POINTS, &Default::default()).require_grad();
    let gradients = function(input.clone()).sum().backward();
    let gradient = input.grad(&gradients).expect("a gradient of the input");
    gradient.into_data().to_vec().expect("F32 values")
}

/// The formula of the exact GELU, written out.
fn composed<A: AutodiffBackend>(x: Tensor<A, 1>) -> Tensor<A, 1> {
    let erf = x.clone().div_scalar(core::f64::consts::SQRT_2).erf();
    (x * erf.add_scalar(1.0)).div_scalar(2.0)
}

/// Prints both derivatives on `A` and returns the largest error of Burn's own.
fn run<A: AutodiffBackend>(name: &str) -> f64 {
    let own = derivative::<A>(activation::gelu);
    let written_out = derivative::<A>(composed);
    let mut largest = 0.0_f64;
    println!("{name}:");
    for (index, x) in POINTS.iter().enumerate() {
        let error = f64::from(own[index]) - EXACT[index];
        let reference = f64::from(written_out[index]) - EXACT[index];
        largest = largest.max(error.abs());
        println!(
            "  x = {x:>4}: {:>11.7}, off by {error:>10.2e}; written out with erf, off by {reference:>10.2e}",
            own[index]
        );
    }
    largest
}

/// Runs every backend that was compiled in and reports the largest error.
fn main() {
    let mut largest = run::<Autodiff<Flex>>("flex (control)");
    #[cfg(feature = "metal")]
    {
        largest = largest.max(run::<Autodiff<burn::backend::Metal>>("metal"));
    }
    #[cfg(feature = "cuda")]
    {
        largest = largest.max(run::<Autodiff<burn::backend::Cuda>>("cuda"));
    }
    println!("largest error {largest:.2e}");
}
