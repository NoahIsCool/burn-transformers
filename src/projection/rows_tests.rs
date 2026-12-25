//! Weights per batch row: values, regrouped inputs, and refusals.

use burn::{
    backend::Flex,
    module::Param,
    nn::LinearLayout,
    tensor::{DType, Int, Tensor, TensorData},
};
use proptest::prelude::*;

use super::*;
use crate::{
    architecture::Activation,
    operations,
    projection::{
        LowRank,
        test_support::{Cast, adapter, matrix, plain},
    },
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Scaling with all weights zero needs no uploaded values and gives zeros.
#[test]
fn zero_weights_upload_nothing() {
    let weights = RowWeights::<B>::new([0.0, 0.0], 3.0, DType::F16, &Default::default()).unwrap();
    assert!(weights.products.is_none());
    let scaled = weights.scale(matrix::<B>(2, 3, 1.0));
    assert_eq!(
        scaled.into_data(),
        Tensor::<B, 2>::zeros([2, 3], &Default::default()).into_data()
    );
}

/// One number per row, the smallest intermediate of a cached step, stays in its row.
#[test]
fn single_numbers_stay_in_their_rows() {
    let device = Default::default();
    for dtype in [DType::F32, DType::F16] {
        let weights = RowWeights::<B>::new([1.0, 0.0, -2.0], 1.5, dtype, &device).unwrap();
        let inner = Tensor::<B, 4>::from_data([[[[2.0]]], [[[3.0]]], [[[4.0]]]], (&device, dtype));
        let scaled = weights.scale(inner);
        assert_eq!(scaled.dims(), [3, 1, 1, 1]);
        let numbers: Vec<f32> = scaled.into_data().iter().collect();
        assert_eq!(numbers, [3.0, 0.0, -12.0], "{dtype:?}");
    }
}

/// A list without tokens has nothing to scale and is returned as it is.
#[test]
fn an_empty_list_is_returned_unchanged() {
    let device = Default::default();
    let weights = RowWeights::<B>::new([1.0, 0.0], 3.0, DType::F32, &device).unwrap();
    let nothing = RowMap::packed(&[0, 0], &device);
    let mapped = weights.for_rows("style", &nothing).unwrap();
    let scaled = mapped.scale(Tensor::<B, 2>::empty([0, 3], &device));
    assert_eq!(scaled.dims(), [0, 3]);
}

/// Attaches two adapters and weighs them per row.
fn weighted(weights: [&[f64]; 2], dims: [usize; 2]) -> Projection<B> {
    let [input, output] = dims;
    let mut projection = plain::<B>(dims, true);
    for (index, rows) in weights.into_iter().enumerate() {
        let mut attached = adapter(
            ["first", "second"][index],
            [input, 2 + index, output],
            0.5 + index as f64,
            index as f32,
        );
        attached.strength = 1.5;
        attached.set_row_weights(rows).unwrap();
        projection.adapters.push(attached);
    }
    projection
}

/// The same projection for one row alone, with that row's weights as plain strengths.
fn alone(projection: &Projection<B>, weights: [f64; 2]) -> Projection<B> {
    let mut single = projection.clone();
    for (attached, weight) in single.adapters.iter_mut().zip(weights) {
        attached.clear_row_weights();
        attached.strength *= weight;
    }
    single
}

/// Largest absolute difference of two tensors.
fn gap<const D: usize>(left: Tensor<B, D>, right: Tensor<B, D>) -> f32 {
    (left - right).abs().max().into_scalar()
}

/// Batch `[rows, sequence, width]` with reproducible entries.
fn batch(rows: usize, sequence: usize, width: usize) -> Tensor<B, 3> {
    matrix::<B>(rows * sequence, width, 2.5).reshape([rows, sequence, width])
}

/// Every batch row is computed with its own weights, as if it were alone.
#[test]
fn rows_get_their_own_weights() {
    let weights = [[1.0, 0.0, 0.25], [0.0, -2.0, 1.0]];
    // The second case has one token per row and one feature per token.
    for (tokens, features) in [(2, 4), (1, 1)] {
        let dims = [5, features];
        let projection = weighted([&weights[0], &weights[1]], dims);
        let input = batch(3, tokens, 5);
        let output = operations::linear(input.clone(), &projection).unwrap();
        assert_eq!(output.dims(), [3, tokens, features]);
        for (row, own) in weights[0].into_iter().zip(weights[1]).enumerate() {
            let expected = operations::linear(
                input.clone().narrow(0, row, 1),
                &alone(&projection, own.into()),
            )
            .unwrap();
            assert!(gap(output.clone().narrow(0, row, 1), expected) < 1e-6);
        }
        // Weight one is not an approximation of the shared scale but the same product.
        let shared =
            operations::linear(input.clone(), &weighted([&[1.0; 3], &[1.0; 3]], dims)).unwrap();
        let uniform = operations::linear(input, &alone(&projection, [1.0, 1.0])).unwrap();
        assert_eq!(shared.into_data(), uniform.into_data());
    }
}

/// An adapter that no row uses is skipped like a disabled one.
#[test]
fn unused_adapters_cost_nothing() {
    let projection = weighted([&[0.0, 0.0], &[0.0, 1.0]], [5, 4]);
    assert!(!projection.adapters[0].is_active());
    assert!(projection.adapters[1].is_active());
    assert!(projection.is_adapted());
    let off = weighted([&[0.0, 0.0], &[0.0, 0.0]], [5, 4]);
    assert!(!off.is_adapted());
    assert!(!RowScaled::has_row_weights(&off));
    // Its weights need not even fit the batch.
    let input = batch(3, 1, 5);
    assert_eq!(
        operations::linear(input.clone(), &off).unwrap().into_data(),
        operations::linear(input, &plain::<B>([5, 4], true))
            .unwrap()
            .into_data()
    );
}

/// Inputs whose rows are unknown or do not match the weights are refused.
#[test]
fn unknown_rows_are_contextual_errors() {
    let projection = weighted([&[1.0, 0.0], &[0.0, 1.0]], [5, 4]);
    let message = |result: Result<Tensor<B, 2>>| result.unwrap_err().to_string();
    let flat = matrix::<B>(2, 5, 0.0);
    // Two tokens could be one per row or both of one row.
    let error = message(operations::linear(flat.clone(), &projection));
    assert!(
        error.contains("adapter.first.rows") && error.contains("which row a token belongs to"),
        "{error}"
    );
    let error = operations::linear(batch(3, 2, 5), &projection)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("scales for the 3 rows of this call") && error.contains("2 rows"),
        "{error}"
    );
    // A changed scale would leave the stored products stale.
    let mut stale = projection.clone();
    stale.adapters[0].strength = 2.0;
    let error = operations::linear(batch(2, 2, 5), &stale)
        .unwrap_err()
        .to_string();
    assert!(error.contains("set them again"), "{error}");
    // A dense update cannot represent the rows either.
    let error = projection.effective_weight().unwrap_err().to_string();
    assert!(error.contains("clear the row scales first"), "{error}");
    // Views know their entries, and only those.
    let device = Default::default();
    let tokens = projection
        .for_rows(&RowMap::flattened([2, 1], &device))
        .unwrap();
    assert!(operations::linear(flat, &tokens).is_ok());
    let error = operations::linear(batch(2, 1, 5), &tokens)
        .unwrap_err()
        .to_string();
    assert!(error.contains("with a batch axis"), "{error}");
    let error = projection
        .for_rows(&RowMap::flattened([3, 1], &device))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("scales for the 3 rows of this call"),
        "{error}"
    );
}

/// Weights must be finite and describe at least one row.
#[test]
fn weights_are_validated_when_they_are_set() {
    let device = Default::default();
    let new = |weights: &[f64]| RowWeights::<B>::new(weights, 1.0, DType::F32, &device);
    assert!(
        new(&[])
            .unwrap_err()
            .to_string()
            .contains("at least one row")
    );
    let error = new(&[1.0, f64::NAN]).unwrap_err().to_string();
    assert!(error.contains("row 1") && error.contains("NaN"), "{error}");
    // Finite as F64 only, or outside the narrower dtype of the activations.
    for (weight, multiplier, dtype) in [(1e30, 1e30, DType::F32), (2.0, 4e4, DType::F16)] {
        let error = RowWeights::<B>::new([0.0, weight], multiplier, dtype, &device)
            .unwrap_err()
            .to_string();
        assert!(error.contains("row 1"), "{error}");
        assert!(error.contains(&format!("overflows {dtype:?}")), "{error}");
    }
    assert_eq!(**new(&[1.0, 2.0, 3.0]).unwrap().weights(), [1.0, 2.0, 3.0]);

    // A refused list leaves the earlier one in force.
    let mut attached = adapter::<B>("style", [4, 2, 3], 1.0, 0.0);
    assert_eq!(attached.row_weights(), None);
    attached.set_row_weights(&[0.5, 0.0]).unwrap();
    assert!(attached.set_row_weights(&[f64::INFINITY]).is_err());
    assert_eq!(attached.row_weights(), Some(&[0.5, 0.0][..]));
    attached.clear_row_weights();
    assert_eq!(attached.row_weights(), None);
}

/// Weights are not rounded, so a row gets the numbers of a batch with its scale alone.
#[test]
fn weights_are_not_rounded_to_half_precision() {
    let device = Default::default();
    let weights = [0.1, 0.5, 1.0];
    for (scale, dtype) in [
        (4.0 / 3.0, DType::F32),
        (4.0 / 3.0, DType::F16),
        (4.0 / 3.0, DType::BF16),
        // Both dtypes hold these products, so nothing is converted.
        (5.0, DType::F16),
        (5.0, DType::BF16),
    ] {
        let rows = RowWeights::<B>::new(weights, scale, dtype, &device).unwrap();
        let inner = matrix::<B>(3, 64, 0.4).cast(dtype);
        let scaled = rows.scale(inner.clone());
        assert_eq!(scaled.dtype(), dtype);
        for (row, weight) in weights.into_iter().enumerate() {
            let mut alone = adapter::<B>("alone", [2, 1, 2], scale, 0.0);
            alone.strength = weight;
            assert_eq!(
                scaled.clone().narrow(0, row, 1).into_data(),
                alone.scaled(inner.clone().narrow(0, row, 1)).into_data(),
                "{scale} in {dtype:?}, row {row}"
            );
        }
    }
}

/// F32 routers use the exact products although the model runs in F16.
#[test]
fn weights_keep_full_precision_for_f32_projections() {
    let device = Default::default();
    // 0.1 differs from its nearest F16 value by 2.4e-5.
    let weights = RowWeights::<B>::new([0.1], 1.0, DType::F16, &device).unwrap();
    let one = Tensor::<B, 2>::ones([1, 1], &device);
    let exact: f32 = weights.scale(one.clone()).into_scalar();
    assert_eq!(exact, 0.1);
    let rounded = weights.scale(one.cast(DType::F16)).cast(DType::F32);
    let rounded: f32 = rounded.into_scalar();
    assert_eq!(rounded, burn::tensor::f16::from_f32(0.1).to_f32());
    assert_ne!(rounded, 0.1);
}

/// In F16, an overflow in a row that does not use the adapter leaves no trace.
#[test]
fn unused_rows_stay_finite_when_the_adapter_overflows() {
    let device = Default::default();
    let mut projection = plain::<B>([2, 3], false);
    let mut attached = LowRank::new(
        "large",
        Param::from_tensor(Tensor::from_floats([[4.0], [4.0]], &device)),
        Param::from_tensor(matrix(1, 3, 0.1)),
        1.0,
    )
    .unwrap();
    attached.set_row_weights(&[1.0, 0.0]).unwrap();
    projection.adapters.push(attached);
    let mut projection = projection.map(&mut Cast(DType::F16));
    projection.adapters[0].set_row_weights(&[1.0, 0.0]).unwrap();
    // The second row's activations are representable, but their product with D is not.
    let input = Tensor::<B, 2>::from_floats([[1.0, 2.0], [3.0e4, 3.0e4]], &device)
        .cast(DType::F16)
        .reshape([2, 1, 2]);
    let mut base = projection.clone();
    base.adapters.clear();
    let expected = operations::linear(input.clone().narrow(0, 1, 1), &base).unwrap();
    let output = operations::linear(input.clone(), &projection).unwrap();
    assert_eq!(
        output.clone().narrow(0, 1, 1).into_data(),
        expected.clone().into_data()
    );
    // The same holds for a list of tokens.
    let rows = RowMap::flattened([2, 1], &device);
    let view = projection.for_rows(&rows).unwrap();
    let tokens = operations::linear(input.reshape([2, 2]), &view).unwrap();
    assert_eq!(tokens.into_data(), output.reshape([2, 3]).into_data());
}

/// Views share lazily drawn parameters with the module they came from.
#[test]
fn views_do_not_draw_other_random_values() {
    let device = Default::default();
    let mut experts = crate::feed_forward::GatedFeedForwardConfig::new(6, 8)
        .init::<B>(&device)
        .unwrap();
    // Only one of the three lazy projections is adapted.
    let mut attached = adapter("only", [6, 2, 8], 1.0, 0.5);
    attached.set_row_weights(&[0.0, 1.0]).unwrap();
    experts.up_proj.adapters.push(attached);
    let view = row_view(&experts, Some(&RowMap::flattened([2, 1], &device))).unwrap();
    assert!(matches!(view, Cow::Owned(_)));
    for (viewed, original) in [
        (&view.gate_proj, &experts.gate_proj),
        (&view.up_proj, &experts.up_proj),
        (&view.down_proj, &experts.down_proj),
    ] {
        assert_eq!(
            viewed.weight.val().into_data(),
            original.weight.val().into_data()
        );
    }
    // Without row weights nothing is cloned.
    let plain = DenseFeedForward::<B> {
        up_proj: plain([6, 8], false),
        down_proj: plain([8, 6], false),
        activation: Activation::Gelu,
    };
    let rows = RowMap::flattened([2, 1], &device);
    assert!(matches!(
        row_view(&plain, Some(&rows)).unwrap(),
        Cow::Borrowed(_)
    ));
    assert!(flattened_rows([&plain], [2, 1], &device).is_none());
}

/// Weights survive device moves and changes between training and inference backends.
#[cfg(feature = "autodiff")]
#[test]
fn weights_follow_their_adapter_across_backends() {
    /// The test backend with gradients.
    type Train = burn::backend::Autodiff<B>;
    let device = Default::default();
    let mut training = plain::<Train>([4, 3], false);
    let mut attached = adapter::<Train>("style", [4, 2, 3], 1.0, 0.0);
    attached.set_row_weights(&[0.0, 2.0]).unwrap();
    training.adapters.push(attached);
    let training = training
        .for_rows(&RowMap::packed(&[2, 1], &device))
        .unwrap();
    let input = matrix::<Train>(3, 4, 1.0);
    let expected = operations::linear(input.clone(), &training).unwrap();

    use burn::module::{AutodiffModule, Module};
    let inference = training.valid();
    let actual = operations::linear(input.clone().inner(), &inference).unwrap();
    assert_eq!(actual.into_data(), expected.clone().into_data());
    let lifted = Projection::<Train>::from_inner(inference)
        .to_device(&device)
        .fork(&device);
    let actual = operations::linear(input, &lifted).unwrap();
    assert_eq!(actual.into_data(), expected.into_data());
}

/// Records keep the adapter but not the weights of a past batch.
#[test]
fn records_omit_row_weights() {
    use burn::module::Module;
    let projection = weighted([&[1.0, 0.0], &[0.0, 1.0]], [5, 4]);
    let restored = plain::<B>([5, 4], true).load_record(projection.clone().into_record());
    assert_eq!(restored.adapters.len(), 2);
    assert!(
        restored
            .adapters
            .iter()
            .all(|adapter| adapter.rows.is_none())
    );
    assert!(
        restored
            .adapters
            .iter()
            .all(|adapter| adapter.strength == 1.5)
    );
    let replaced = projection.clone().load_record(projection.into_record());
    assert!(
        replaced
            .adapters
            .iter()
            .all(|adapter| adapter.rows.is_none())
    );
}

/// Selecting `RowMap` entries and packing ragged rows name the right batch rows.
#[test]
fn maps_name_the_batch_row_of_every_entry() {
    let device = Default::default();
    let values = |map: &RowMap<B>| -> Vec<i64> {
        map.rows
            .clone()
            .into_data()
            .convert::<i64>()
            .to_vec()
            .unwrap()
    };
    let flattened = RowMap::<B>::flattened([3, 2], &device);
    assert_eq!(values(&flattened), [0, 0, 1, 1, 2, 2]);
    let entries = Tensor::<B, 1, Int>::from_ints([5, 0, 2], &device);
    assert_eq!(values(&flattened.select(entries)), [2, 0, 1]);
    let packed = RowMap::<B>::packed(&[2, 0, 1], &device);
    assert_eq!(values(&packed), [0, 0, 2]);
    assert_eq!((packed.batch, packed.unit), (3, RowUnit::Token));
}

/// The leading axis is a batch for three axes and a token list for two.
#[test]
fn input_rows_read_the_leading_axis() {
    let of = |shape: &[usize]| {
        let rows = InputRows::of(shape);
        (rows.count, rows.unit)
    };
    assert_eq!(of(&[2, 3, 4]), (2, RowUnit::Sequence));
    assert_eq!(of(&[2, 1, 3, 4]), (2, RowUnit::Sequence));
    assert_eq!(of(&[6, 4]), (6, RowUnit::Token));
    assert_eq!(of(&[4]), (1, RowUnit::Token));
}

/// Column-layout projections, as models use them, accept row weights too.
#[test]
fn column_layout_projections_accept_row_weights() {
    let device = Default::default();
    let mut projection = operations::init_linear::<B>(
        &burn::nn::LinearConfig::new(5, 4).with_layout(LinearLayout::Col),
        &device,
    );
    projection.weight = projection.weight.map(|_| matrix(5, 4, 0.3));
    projection.bias = Some(Param::from_tensor(Tensor::zeros([4], &device)));
    let mut attached = adapter("style", [5, 2, 4], 2.0, 0.0);
    attached.set_row_weights(&[1.0, 0.0]).unwrap();
    projection.adapters.push(attached);
    let input = batch(2, 3, 5);
    let output = operations::linear(input.clone(), &projection).unwrap();
    projection.adapters.clear();
    let base = operations::linear(input, &projection).unwrap();
    assert_eq!(
        output.clone().narrow(0, 1, 1).into_data(),
        base.clone().narrow(0, 1, 1).into_data()
    );
    assert!(gap(output.narrow(0, 0, 1), base.narrow(0, 0, 1)) > 1e-3);
}

/// Uploads a list of flattened token positions.
fn entries(positions: &[usize]) -> Tensor<B, 1, Int> {
    let values: Vec<i64> = positions.iter().map(|&position| position as i64).collect();
    Tensor::from_data(
        TensorData::new(values, [positions.len()]),
        &Default::default(),
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Any regrouping of tokens is computed like the batch it came from.
    #[test]
    fn regrouped_tokens_match_the_batch(
        rows in 1_usize..5,
        sequence in 1_usize..4,
        weights in prop::collection::vec(prop_oneof![Just(0.0), Just(1.0), -2.0_f64..2.0], 8),
        order in prop::collection::vec(0_usize..64, 1..20),
    ) {
        let device = Default::default();
        let projection = weighted([&weights[..rows], &weights[4..4 + rows]], [5, 4]);
        let input = batch(rows, sequence, 5);
        let output = operations::linear(input.clone(), &projection)
            .unwrap()
            .reshape([rows * sequence, 4]);
        let order: Vec<usize> = order.into_iter().map(|index| index % (rows * sequence)).collect();
        let picked = entries(&order);
        let map = RowMap::flattened([rows, sequence], &device).select(picked.clone());
        let view = row_view(&projection, Some(&map)).unwrap();
        let regrouped = operations::linear(
            input.reshape([rows * sequence, 5]).select(0, picked.clone()),
            view.as_ref(),
        )
        .unwrap();
        prop_assert!(gap(regrouped, output.select(0, picked)) < 1e-5);
    }
}
