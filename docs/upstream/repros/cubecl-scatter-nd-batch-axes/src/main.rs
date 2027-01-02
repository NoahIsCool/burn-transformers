//! Burn 0.21's CubeCL `scatter_nd` reads the wrong updates when they have several batch axes.
//!
//! The kernel finds the value of update `n` at `n * stride(0)` of `values`. That is
//! right only when `values` has one batch axis. For the `[batch, width]` updates of
//! `[batch, width, 2]` coordinates, `stride(0)` is a whole row, so that all but the
//! first update of a one-row tensor are read past its end.
//!
//! This program marks chosen columns of each row, as a nucleus (top-p) filter returns
//! a sorted selection to the order of the vocabulary. It runs on the backends chosen with
//! `--features cpu` (CubeCL CPU), `--features metal`, or `--features cuda`; Flex is the
//! control.

#[cfg(feature = "cpu")]
use burn::backend::Cpu;
use burn::backend::Flex;
use burn::tensor::{IndexingUpdateOp, Int, Tensor, TensorData, backend::Backend};

/// Rows of the destination.
const ROWS: usize = 2;

/// Columns of the destination, and updates per row.
const WIDTH: usize = 6;

/// The column that each update of a row goes to: a permutation of `0..WIDTH`.
const COLUMNS: [i64; ROWS * WIDTH] = [3, 1, 5, 0, 2, 4, 0, 5, 4, 3, 2, 1];

/// The value of each update.
const VALUES: [i64; ROWS * WIDTH] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

/// Scatters [`VALUES`] on `B`, prints the result, and returns the number of wrong entries.
fn run<B: Backend>(name: &str) -> usize {
    let device = Default::default();
    let ints = |data: [i64; ROWS * WIDTH]| {
        Tensor::<B, 2, Int>::from_data(TensorData::new(data.to_vec(), [ROWS, WIDTH]), &device)
    };
    let rows = Tensor::<B, 1, Int>::arange(0..ROWS as i64, &device)
        .reshape([ROWS, 1])
        .expand([ROWS, WIDTH]);
    let coordinates = Tensor::cat(
        vec![
            rows.unsqueeze_dim::<3>(2),
            ints(COLUMNS).unsqueeze_dim::<3>(2),
        ],
        2,
    );
    let actual: Vec<i64> = Tensor::<B, 2, Int>::zeros([ROWS, WIDTH], &device)
        .scatter_nd(coordinates, ints(VALUES), IndexingUpdateOp::Assign)
        .into_data()
        .iter::<i64>()
        .collect();
    let mut expected = [0; ROWS * WIDTH];
    for (update, column) in COLUMNS.iter().enumerate() {
        expected[update / WIDTH * WIDTH + *column as usize] = VALUES[update];
    }
    let wrong = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
    println!("{name}: {wrong} of {} entries are wrong", expected.len());
    println!("  actual   {actual:?}\n  expected {expected:?}");
    wrong
}

/// Runs the scatter on every enabled backend and prints how many entries were wrong.
fn main() {
    let mut wrong = run::<Flex>("flex (control)");
    #[cfg(feature = "cpu")]
    {
        wrong += run::<Cpu>("cubecl-cpu");
    }
    #[cfg(feature = "metal")]
    {
        wrong += run::<burn::backend::Metal>("metal");
    }
    #[cfg(feature = "cuda")]
    {
        wrong += run::<burn::backend::Cuda>("cuda");
    }
    println!("{wrong} wrong entries");
}
