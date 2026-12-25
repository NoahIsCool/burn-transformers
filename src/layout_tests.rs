//! Tests of the layout functions on real tensors.
//!
//! The proofs in `verus/tensors.rs` hold for every shape, if Burn does what
//! `verus/assumed/burn.rs` states. These tests run the same functions on Burn, above all for
//! the tensors that a device backend keeps as views.

use burn::{
    backend::Flex,
    tensor::{Int, Tensor, TensorData, backend::Backend},
};
use proptest::prelude::*;

use super::{insert_axis, join_heads, read_block, repeat_heads, reshape, split_heads, write_block};

/// Elements before an aligned part of a larger tensor, which CubeCL keeps as a view.
const ALIGNED: usize = 128;

/// A tensor with the elements `0, 1, …` in row-major order.
fn numbered<B: Backend, const D: usize>(shape: [usize; D]) -> Tensor<B, D, Int> {
    Tensor::arange(
        0..shape.iter().product::<usize>() as i64,
        &B::Device::default(),
    )
    .reshape(shape)
}

/// The elements in row-major order.
fn elements<B: Backend, const D: usize>(tensor: Tensor<B, D, Int>) -> Vec<i64> {
    tensor
        .into_data()
        .convert::<i64>()
        .to_vec()
        .expect("integer elements")
}

/// Views with shape `[rows, 1]`, each with the elements it must have.
///
/// They are a column of a wider matrix, a transposed row, and one repeated element.
fn single_columns<B: Backend>(rows: usize) -> Vec<(Tensor<B, 2, Int>, Vec<i64>)> {
    let wide = (ALIGNED + 1) as i64;
    let rows_of = |first: i64, step: i64| (0..rows as i64).map(|row| first + step * row).collect();
    vec![
        (
            numbered::<B, 2>([rows, ALIGNED + 1]).narrow(1, ALIGNED, 1),
            rows_of(wide - 1, wide),
        ),
        (numbered::<B, 2>([1, rows]).swap_dims(0, 1), rows_of(0, 1)),
        (
            Tensor::<B, 2, Int>::from_data(
                TensorData::new(vec![7_i64], [1, 1]),
                &B::Device::default(),
            )
            .expand([rows, 1]),
            rows_of(7, 0),
        ),
    ]
}

/// Checks every function that adds dimensions on views that end in an extent of one.
fn assert_columns_keep_their_rows<B: Backend>() {
    for rows in [1, 2, 3, 5] {
        for (column, expected) in single_columns::<B>(rows) {
            let axis = |axis| insert_axis::<B, 2, 3, Int>(column.clone(), axis);
            assert_eq!(axis(0).dims(), [1, rows, 1]);
            assert_eq!(axis(1).dims(), [rows, 1, 1]);
            assert_eq!(axis(2).dims(), [rows, 1, 1]);
            for position in 0..3 {
                assert_eq!(elements(axis(position)), expected, "axis {position}");
            }
            let four = reshape(column.clone(), [rows, 1, 1, 1]);
            assert_eq!(four.dims(), [rows, 1, 1, 1]);
            assert_eq!(elements(four), expected);
        }
    }
}

/// Checks that heads of one channel, for one token of every row, are split and repeated.
fn assert_columns_become_heads<B: Backend>() {
    for rows in [1, 2, 3, 5] {
        for (column, expected) in single_columns::<B>(rows) {
            let heads = split_heads(insert_axis::<B, 2, 3, Int>(column, 2), 1);
            assert_eq!(heads.dims(), [rows, 1, 1, 1]);
            assert_eq!(elements(heads.clone()), expected);
            let repeated = repeat_heads(heads, 2);
            assert_eq!(repeated.dims(), [rows, 2, 1, 1]);
            let twice = expected.iter().flat_map(|value| [*value, *value]);
            assert_eq!(elements(repeated), twice.collect::<Vec<_>>());
        }
    }
}

/// Checks that a view that ends in an extent of one can be split and extended at once.
fn assert_columns_can_be_split<B: Backend>() {
    for (column, expected) in single_columns::<B>(4) {
        for shape in [
            [2, 2, 1],
            [2, 1, 2],
            [1, 2, 2],
            [4, 1, 1],
            [1, 4, 1],
            [1, 1, 4],
        ] {
            let split = reshape(column.clone(), shape);
            assert_eq!(split.dims(), shape);
            assert_eq!(elements(split), expected, "{shape:?}");
        }
    }
}

/// Checks that a transposed tensor gains a dimension at every place without moving an element.
fn assert_transposed_tensors_gain_an_axis<B: Backend>() {
    for stored in [[3, 1, 5], [3, 2, 5], [2, 3, 1], [1, 2, 3]] {
        for (left, right) in [(0, 1), (0, 2), (1, 2)] {
            let view = numbered::<B, 3>(stored).swap_dims(left, right);
            let expected = elements(numbered::<Flex, 3>(stored).swap_dims(left, right));
            for axis in 0..=3 {
                let extended = insert_axis::<B, 3, 4, Int>(view.clone(), axis);
                let mut shape = view.dims().to_vec();
                shape.insert(axis, 1);
                assert_eq!(extended.dims().as_slice(), shape);
                assert_eq!(
                    elements(extended),
                    expected,
                    "{stored:?}, dimensions {left} and {right} swapped, axis {axis}"
                );
            }
        }
    }
}

/// Checks the gradient that comes back through functions that remove dimensions.
///
/// The backward pass adds the dimensions again. The gradient arrives as a transposed view and as
/// a new tensor, whose rows CubeCL pads on CUDA and ROCm.
#[cfg(feature = "autodiff")]
fn assert_gradients_keep_their_order<B: Backend>() {
    use burn::backend::Autodiff;

    /// The numbers in row-major order.
    fn numbers<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Vec<f32> {
        tensor
            .into_data()
            .convert::<f32>()
            .to_vec()
            .expect("floats")
    }

    /// Compares the gradient of the loss that weighs result `i` with `i + 1` with its definition.
    fn check<B: Backend, const D: usize, const E: usize>(
        shape: [usize; D],
        function: impl Fn(Tensor<Autodiff<B>, D>) -> Tensor<Autodiff<B>, E>,
    ) {
        for exchanged in [false, true] {
            let last = if exchanged { E - 1 } else { 0 };
            let function = |tensor| function(tensor).swap_dims(0, last);
            let tensor = Tensor::zeros(shape, &Default::default()).require_grad();
            let result = function(tensor.clone());
            let weights = numbered::<Autodiff<B>, E>(result.dims()).float() + 1.0;
            let gradients = (result * weights).sum().backward();
            let gradient = tensor.grad(&gradients).expect("a gradient");
            assert_eq!(gradient.dims(), shape);
            // The function applied to `0, 1, …` names the element that every result holds.
            let mut expected = vec![0.0; shape.iter().product()];
            let sources = numbers(function(numbered::<Autodiff<B>, D>(shape).float()));
            for (index, source) in sources.into_iter().enumerate() {
                expected[source as usize] += index as f32 + 1.0;
            }
            assert_eq!(
                numbers(gradient),
                expected,
                "{shape:?} to {E} dimensions, exchanged: {exchanged}"
            );
        }
    }
    check::<B, _, _>([2, 4, 10, 1, 1], |tensor| reshape(tensor, [2, 4, 10, 1]));
    check::<B, _, _>([2, 3, 1], |tensor| reshape(tensor, [6, 1]));
    check::<B, _, _>([3, 1, 1, 2], |tensor| reshape(tensor, [3, 2, 1]));
    check::<B, _, _>([2, 5, 1], |tensor| reshape(tensor, [2, 5]));
    check::<B, _, _>([4, 1], |tensor| insert_axis::<_, 2, 3, _>(tensor, 1));
    check::<B, _, _>([3, 1, 5, 1], join_heads);
    check::<B, _, _>([3, 2, 5, 1], |tensor| repeat_heads(tensor, 3));
}

/// Runs every check above on a GPU backend.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
fn assert_views_are_reshaped<B: Backend>() {
    assert_columns_keep_their_rows::<B>();
    assert_columns_become_heads::<B>();
    assert_columns_can_be_split::<B>();
    assert_transposed_tensors_gain_an_axis::<B>();
    #[cfg(feature = "autodiff")]
    assert_gradients_keep_their_order::<B>();
}

/// Views that end in an extent of one keep their rows when dimensions are added.
#[test]
fn added_dimensions_keep_the_rows_of_a_single_column() {
    assert_columns_keep_their_rows::<Flex>();
}

/// Views that end in an extent of one can be split into heads.
#[test]
fn a_single_column_becomes_heads() {
    assert_columns_become_heads::<Flex>();
}

/// Views that end in an extent of one keep their order when their rows are split.
#[test]
fn a_single_column_can_be_split() {
    assert_columns_can_be_split::<Flex>();
}

/// Transposed tensors keep their elements when they gain a dimension.
#[test]
fn a_transposed_tensor_gains_an_axis_anywhere() {
    assert_transposed_tensors_gain_an_axis::<Flex>();
}

/// Gradients come back in the order of the elements.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_keep_their_order() {
    assert_gradients_keep_their_order::<Flex>();
}

/// Views keep their elements on Metal, where Burn's own `reshape` reads other ones.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a Metal device"]
fn metal_reshaped_views_keep_their_elements() {
    assert_views_are_reshaped::<burn::backend::Metal>();
}

/// Views keep their elements on CUDA.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_reshaped_views_keep_their_elements() {
    assert_views_are_reshaped::<burn::backend::Cuda>();
}

/// Views that end in an extent of one keep their rows on CubeCL's CPU backend.
///
/// It shares its reshape with the GPU backends, so this checks the function without a GPU. The
/// other checks need tensors that Burn copies, which this backend does wrongly
/// (`docs/upstream/15-cubecl-cpu-reshape-copy.md`).
#[cfg(feature = "cpu")]
#[test]
fn cubecl_cpu_added_dimensions_keep_the_rows_of_a_single_column() {
    assert_columns_keep_their_rows::<burn::backend::Cpu>();
}

/// An empty tensor gains a dimension as it does with Burn's own `unsqueeze_dim`.
#[test]
fn an_empty_tensor_can_gain_a_last_dimension() {
    let empty = Tensor::<Flex, 2, Int>::empty([2, 0], &Default::default());
    let burns_own = empty.clone().unsqueeze_dim::<3>(2);
    assert_eq!(burns_own.dims(), [2, 0, 1]);
    assert_eq!(insert_axis::<_, 2, 3, _>(empty, 2).dims(), burns_own.dims());
}

/// Splitting puts channel `h * width + c` at head `h`, and joining puts it back.
#[test]
fn heads_split_and_join() {
    // Two rows of three tokens with two heads of two channels.
    let hidden = numbered::<Flex, 3>([2, 3, 4]);
    let split = split_heads(hidden.clone(), 2);
    assert_eq!(split.dims(), [2, 2, 3, 2]);
    // Row 0: head 0 has channels 0 and 1 of tokens 0, 1, 2; head 1 has channels 2 and 3.
    assert_eq!(
        elements(split.clone().narrow(0, 0, 1)),
        [0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11]
    );
    assert_eq!(elements(join_heads(split)), elements(hidden));
}

/// Consecutive heads read the same shared head.
#[test]
fn shared_heads_repeat_in_groups() {
    let shared = numbered::<Flex, 4>([1, 2, 1, 2]);
    let repeated = repeat_heads(shared.clone(), 3);
    assert_eq!(repeated.dims(), [1, 6, 1, 2]);
    assert_eq!(elements(repeated), [0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3]);
    assert_eq!(elements(repeat_heads(shared.clone(), 1)), elements(shared));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// A written block reads back, and nothing else changes.
    #[test]
    fn blocks_read_back(
        shape in proptest::array::uniform3(1_usize..5),
        ends in proptest::array::uniform3((any::<prop::sample::Index>(), any::<prop::sample::Index>())),
    ) {
        let ranges: [std::ops::Range<usize>; 3] = std::array::from_fn(|dimension| {
            let (first, second) = ends[dimension];
            let (first, second) = (first.index(shape[dimension] + 1), second.index(shape[dimension] + 1));
            first.min(second)..first.max(second)
        });
        let extents = ranges.clone().map(|range| range.len());
        let tensor = numbered::<Flex, 3>(shape);
        let block = read_block(tensor.clone(), ranges.clone());
        prop_assert_eq!(block.dims(), extents);
        let changed = write_block(tensor.clone(), ranges.clone(), block.clone().add_scalar(1_000));
        prop_assert_eq!(
            elements(read_block(changed.clone(), ranges.clone())),
            elements(block.add_scalar(1_000))
        );
        let (before, after) = (elements(tensor), elements(changed));
        for (place, (before, after)) in before.iter().zip(&after).enumerate() {
            let index = [place / (shape[1] * shape[2]), place / shape[2] % shape[1], place % shape[2]];
            let inside = index.iter().zip(&ranges).all(|(entry, range)| range.contains(entry));
            prop_assert_eq!(*after, if inside { before + 1_000 } else { *before });
        }
    }
}
