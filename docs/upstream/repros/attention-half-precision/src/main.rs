//! Burn 0.21's composed attention forms its scores in the dtype of its input.
//!
//! `burn::tensor::module::attention` calls `ModuleOps::attention`. Its composed form
//! (`burn_backend::ops::attention::attention_fallback`) multiplies queries and keys, scales,
//! and normalizes in the dtype of the input. F16 ends at 65,504, so a larger product `q . k` is
//! infinite, and the softmax subtracts infinity from infinity. Flex has an operation of its own
//! that widens the operands. `burn-autodiff` runs the composed form, and so does `burn-cubecl`
//! unless the feature `autotune` lets it choose a fused kernel.
//!
//! Each backend evaluates one head with two queries over three keys in F32 and in F16. The
//! products of the first query are 180,000, 90,000, and 0; those of the second are below 1,000.

use burn::{
    backend::{Autodiff, Flex},
    tensor::{DType, Tensor, backend::Backend, module::attention, ops::AttentionModuleOptions},
};

/// Queries, one per row.
const QUERIES: [[f32; 4]; 2] = [[300.0, 300.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0]];
/// Keys, one per row.
const KEYS: [[f32; 4]; 3] = [
    [300.0, 300.0, 0.0, 0.0],
    [300.0, 0.0, 0.0, 299.0],
    [0.0, 0.0, 300.0, 0.0],
];
/// Values, one per key.
const VALUES: [[f32; 4]; 3] = [
    [1.0, 2.0, 3.0, 4.0],
    [-1.0, -2.0, -3.0, -4.0],
    [0.5, 0.5, 0.5, 0.5],
];

/// Evaluates the attention of [`QUERIES`] over [`KEYS`] on `B` in `dtype`.
fn attend<B: Backend>(dtype: DType) -> Vec<f32> {
    let device = B::Device::default();
    let query = Tensor::<B, 2>::from_floats(QUERIES, &device).cast(dtype);
    let key = Tensor::<B, 2>::from_floats(KEYS, &device).cast(dtype);
    let value = Tensor::<B, 2>::from_floats(VALUES, &device).cast(dtype);
    let context = attention(
        query.unsqueeze::<4>(),
        key.unsqueeze::<4>(),
        value.unsqueeze::<4>(),
        None,
        None,
        AttentionModuleOptions {
            scale: None,
            softcap: None,
            is_causal: false,
        },
    );
    context
        .cast(DType::F32)
        .into_data()
        .to_vec()
        .expect("F32 values")
}

/// Prints both results on `B` and returns whether they agree within `0.01`.
fn run<B: Backend>(name: &str) -> bool {
    let [full, half] = [DType::F32, DType::F16].map(attend::<B>);
    println!("{name}:");
    for (query, (full, half)) in full.chunks(4).zip(half.chunks(4)).enumerate() {
        println!("  query {query}: F32 {full:>8.4?}  F16 {half:>8.4?}");
    }
    full.iter()
        .zip(&half)
        .all(|(full, half)| (full - half).abs() < 0.01)
}

/// Runs every backend that was compiled in and reports which ones fail.
fn main() {
    let mut results = vec![
        ("flex (control)", run::<Flex>("flex (control)")),
        (
            "flex with autodiff",
            run::<Autodiff<Flex>>("flex with autodiff"),
        ),
    ];
    #[cfg(feature = "metal")]
    results.push(("metal", run::<burn::backend::Metal>("metal")));
    #[cfg(feature = "cuda")]
    results.push(("cuda", run::<burn::backend::Cuda>("cuda")));
    results.retain(|(_, agree)| !agree);
    let failures: Vec<&str> = results.iter().map(|(name, _)| *name).collect();
    println!("F16 is wrong on: {failures:?}");
}
