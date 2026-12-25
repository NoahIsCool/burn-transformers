//! Burn 0.21's CUDA backend fails on tensors without elements, often at a later, unrelated read.
//!
//! CubeCL copies a tensor between the host and the GPU only if none of its strides is zero, and
//! a tensor of shape `[2, 0]` has the stride zero. It also asks the driver to launch kernels over
//! no elements, which the driver refuses. Uploads and launches return before the GPU answers, so
//! such an error waits until something is read, whatever that is.
//!
//! Every case runs in a process of its own, because one error can spoil the next case. It does
//! something with a tensor without elements, and then reads another tensor; the last two cases
//! read the tensor without elements itself. Needs a CUDA GPU.

use burn::backend::Cuda;
use burn::tensor::{Int, Tensor, TensorData};
use std::{env, process::Command};

/// The backend under test.
type B = Cuda<f32, i32>;

/// A tensor that has nothing to do with the empty ones: `[[1, 2, 3], [4, 5, 6]]`.
fn matrix() -> Tensor<B, 2> {
    Tensor::from_data([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &Default::default())
}

/// A tensor whose memory was allocated but never written.
fn empty<const D: usize>(shape: [usize; D]) -> Tensor<B, D> {
    Tensor::empty(shape, &Default::default())
}

/// Uploads a host array without elements.
fn upload(shape: [usize; 2]) -> Tensor<B, 2> {
    Tensor::from_data(
        TensorData::new(Vec::<f32>::new(), shape),
        &Default::default(),
    )
}

/// What happens in a case, and the tensor to read afterwards if it is not [`matrix`].
type Case = (&'static str, fn() -> Option<Tensor<B, 2>>);

/// Every case, by name.
const CASES: [Case; 13] = [
    ("nothing (control)", || None),
    ("Tensor::empty([2, 0]) (control)", || {
        empty([2, 0]);
        None
    }),
    ("slice to [2, 0] (control)", || {
        let _ = matrix().slice([0..2, 1..1]);
        None
    }),
    ("from_data of shape [0, 2] (control)", || {
        upload([0, 2]);
        None
    }),
    ("from_data of shape [2, 0]", || {
        upload([2, 0]);
        None
    }),
    ("Tensor::zeros([2, 0])", || {
        Tensor::<B, 2>::zeros([2, 0], &Default::default());
        None
    }),
    ("slice to [2, 0], plus one", || {
        let _ = matrix().slice([0..2, 1..1]) + 1.0;
        None
    }),
    ("select of no rows", || {
        let rows = Tensor::<B, 1, Int>::empty([0], &Default::default());
        let _ = matrix().select(0, rows);
        None
    }),
    // CUDA pads rows of three values to 16 bytes, so that this reshape has to copy as well.
    ("empty [2, 0, 3], reshape to [6, 0]", || {
        let _ = empty([2, 0, 3]).reshape([6, 0]);
        None
    }),
    ("empty [3, 0, 2], transposed, reshape to [6, 0]", || {
        let _ = empty([3, 0, 2]).swap_dims(0, 2).reshape([6, 0]);
        None
    }),
    ("empty [0, 3, 2], transposed, reshape to [0, 6]", || {
        let _ = empty([0, 3, 2]).swap_dims(1, 2).reshape([0, 6]);
        None
    }),
    ("read of a slice to [2, 0]", || {
        Some(matrix().slice([0..2, 1..1]))
    }),
    ("read of a slice to [0, 3]", || {
        Some(matrix().slice([1..1, 0..3]))
    }),
];

/// Runs the case that the argument names, or all of them, each in a new process.
fn main() {
    if let Some(number) = env::args().nth(1) {
        let (_, run) = CASES[number.parse::<usize>().expect("the number of a case")];
        match run().unwrap_or_else(matrix).try_into_data() {
            Ok(data) => println!("reads {} values", data.num_elements()),
            Err(error) => println!("ERROR {error:?}"),
        }
        return;
    }
    let program = env::current_exe().expect("the path of this program");
    for (number, (name, _)) in CASES.iter().enumerate() {
        let run = Command::new(&program).arg(number.to_string()).output();
        let run = run.expect("a process for the case");
        let text = String::from_utf8_lossy(&run.stdout);
        let cause = text
            .lines()
            .find(|line| line.contains("CUDA_ERROR") || line.contains("trides"))
            .or(text.lines().next())
            .unwrap_or("no output");
        println!("{name}: {}", cause.trim());
        if !run.status.success() {
            println!("  ended with {}", run.status);
        }
        if env::var_os("VERBOSE").is_some() {
            println!("{text}{}", String::from_utf8_lossy(&run.stderr));
        }
    }
}
