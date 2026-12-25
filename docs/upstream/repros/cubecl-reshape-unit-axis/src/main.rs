//! Burn 0.21's CubeCL backends reshape some views to the wrong elements.
//!
//! `burn-cubecl` asks `burn_std::tensor::reshape_action` whether new strides alone can express
//! a reshape. For a view that is not contiguous and gains dimensions, `split_strides` hands out
//! the old strides from the last dimension backwards. In 0.21 it starts at the last old
//! dimension even when that one has a single element. Such a dimension is never stepped along,
//! so its stride can be anything, but the next real dimension of the new shape inherits it.
//!
//! On CUDA and ROCm an ordinary matrix can be such a view after one step, because CubeCL pads the
//! rows of new tensors there: two steps that each add a dimension are enough.
//!
//! Each case runs on the GPU (Metal, or CUDA with that feature) and on Flex, whose reshape keeps
//! strides only for contiguous tensors. The last case, a view without elements, panics instead;
//! Burn 0.22 still does so.

#[cfg(feature = "cuda")]
use burn::backend::Cuda as Gpu;
use burn::backend::Flex;
#[cfg(not(feature = "cuda"))]
use burn::backend::Metal as Gpu;
use burn::tensor::{Tensor, TensorData, backend::Backend};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// A `[rows, columns]` tensor holding 1, 2, 3, ….
fn counted<B: Backend>(rows: usize, columns: usize) -> Tensor<B, 2> {
    let values: Vec<f32> = (1..=rows * columns).map(|value| value as f32).collect();
    Tensor::from_data(
        TensorData::new(values, [rows, columns]),
        &Default::default(),
    )
}

/// Reads a tensor to the host.
fn host<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().to_vec().unwrap()
}

/// Every reshape of a view with elements, by name.
fn cases<B: Backend>() -> Vec<(&'static str, Vec<f32>)> {
    // Strides [1, 3]: the last dimension has one element and stride 3.
    let column = counted::<B>(1, 3).swap_dims(0, 1);
    // Strides [0, 1]: one element repeated over two rows.
    let repeated = counted::<B>(1, 1).expand([2, 1]);
    // One time step of `[batch, time, heads]`, seen as `[batch, heads, time]`.
    let steps = counted::<B>(2, 4).reshape([2, 1, 4]).swap_dims(1, 2);
    vec![
        (
            "[1, 3] transposed, read as it is (control)",
            host(column.clone()),
        ),
        (
            "[1, 3] transposed, then unsqueeze_dim(2)",
            host(column.clone().unsqueeze_dim::<3>(2)),
        ),
        (
            "[1, 3] transposed, then unsqueeze_dim(1)",
            host(column.unsqueeze_dim::<3>(1)),
        ),
        (
            "[1, 1] expanded to [2, 1], then reshape to [2, 1, 1]",
            host(repeated.reshape([2, 1, 1])),
        ),
        (
            "[2, 1, 4] with swapped dimensions, then unsqueeze_dim(3)",
            host(steps.unsqueeze_dim::<4>(3)),
        ),
        // CUDA pads the rows of three values to four.
        (
            "[2, 3] as uploaded, then unsqueeze_dim(2)",
            host(counted::<B>(2, 3).unsqueeze_dim::<3>(2)),
        ),
        (
            "[2, 3] as uploaded, then unsqueeze_dim(2) and unsqueeze_dim(3)",
            host(
                counted::<B>(2, 3)
                    .unsqueeze_dim::<3>(2)
                    .unsqueeze_dim::<4>(3),
            ),
        ),
    ]
}

/// Whether a transposed tensor without elements can gain a dimension.
fn empty_view_gains_a_dimension<B: Backend>() -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        Tensor::<B, 2>::empty([0, 2], &Default::default())
            .swap_dims(0, 1)
            .reshape([2, 0, 3])
    }))
    .is_ok()
}

/// Runs every case on both backends and prints how many were wrong.
fn main() {
    let mut wrong = 0;
    for ((name, gpu), (_, flex)) in cases::<Gpu>().into_iter().zip(cases::<Flex>()) {
        let mark = if gpu == flex { "" } else { "   <-- wrong" };
        println!("{name}:\n  gpu   {gpu:?}{mark}\n  flex  {flex:?}");
        wrong += usize::from(gpu != flex);
    }
    std::panic::set_hook(Box::new(|_| {}));
    let (gpu, flex) = (
        empty_view_gains_a_dimension::<Gpu>(),
        empty_view_gains_a_dimension::<Flex>(),
    );
    println!("[0, 2] transposed, then reshape to [2, 0, 3]:");
    println!(
        "  gpu   {}",
        if gpu { "works" } else { "panics   <-- wrong" }
    );
    println!("  flex  {}", if flex { "works" } else { "panics" });
    println!("{} of 8 cases are wrong", wrong + usize::from(gpu != flex));
}
