//! Merging: rounding against exact sums, both ways back, refusals, parameter identity.

use burn::{
    backend::Flex,
    module::{Module, Param},
    tensor::{TensorData, f16},
};
use proptest::prelude::*;

use super::*;
use crate::{
    adapter::{
        AdapterFactors, AdapterSet, RowScales,
        test_support::{Chain, families, full_set, prompt},
    },
    checkpoint::quantization::SymmetricQuantization,
    projection::test_support::{Cast, matrix, packed, plain},
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Two chained projections with one adapter, converted to `dtype`.
fn adapted(dtype: DType) -> Chain<B> {
    let mut model = Chain::new(vec![plain([6, 5], true), plain([5, 4], false)]);
    model.dtype = dtype;
    let mut model = model.map(&mut Cast(dtype));
    let layout = model.adapter_layout().unwrap();
    model.attach(&full_set("a", &layout, 2, 0.7, 0.0)).unwrap();
    model
}

/// Entries of a matrix as F64.
fn entries(tensor: Tensor<B, 2>) -> Vec<f64> {
    tensor.into_data().iter::<f64>().collect()
}

/// Every weight of a chain, bit for bit.
fn stored(model: &Chain<B>) -> Vec<TensorData> {
    model
        .layers
        .iter()
        .map(|projection| projection.weight.val().into_data())
        .collect()
}

/// Exact `W + multiplier · D U` from the stored factors, in F64.
fn exact_sum(weight: Tensor<B, 2>, adapter: &LowRank<B>) -> Vec<f64> {
    let [input, output] = weight.dims();
    let rank = adapter.rank();
    let (down, up) = (entries(adapter.down.val()), entries(adapter.up.val()));
    let mut sum = entries(weight);
    for row in 0..input {
        for column in 0..output {
            let product: f64 = (0..rank)
                .map(|inner| down[row * rank + inner] * up[inner * output + column])
                .sum();
            sum[row * output + column] += adapter.multiplier() * product;
        }
    }
    sum
}

/// Distance between neighbouring F16 values around `value`.
fn f16_unit(value: f64) -> f64 {
    let bits = f16::from_f64(value.abs()).to_bits();
    f16::from_bits(bits + 1).to_f64() - f16::from_bits(bits).to_f64()
}

/// The merged weight is the exact sum, rounded once to the dtype of the weight.
#[test]
fn a_merged_weight_is_rounded_once() {
    let mut model = adapted(DType::F16);
    let expected: Vec<_> = model
        .layers
        .iter()
        .map(|projection| exact_sum(projection.weight.val(), &projection.adapters[0]))
        .collect();
    let twice: Vec<_> = model
        .layers
        .iter()
        .map(|projection| {
            // Rounding the update to F16 before adding it, as PEFT does on a CPU.
            let update = projection.adapters[0].delta(DType::F16);
            entries(projection.weight.val() + update)
        })
        .collect();
    let report = model.merge("a", BaseWeights::Discard).unwrap();
    assert_eq!((report.name(), report.projections()), ("a", 2));
    assert!(!report.is_exact());
    let mut improved = 0;
    for ((projection, expected), twice) in model.layers.iter().zip(expected).zip(twice) {
        assert!(projection.adapters.is_empty());
        let weight = projection.weight.val();
        assert_eq!(weight.dtype(), DType::F16);
        for ((merged, exact), twice) in entries(weight).into_iter().zip(expected).zip(twice) {
            // F32 adds an error of a few parts in 10^7 before the only rounding.
            let bound = 0.5 * f16_unit(exact) + 1e-6;
            assert!((merged - exact).abs() <= bound, "{merged} for {exact}");
            improved += usize::from((merged - exact).abs() < (twice - exact).abs());
        }
    }
    assert!(improved > 0, "rounding twice would have been as good");
}

/// Applies the projections of a chain one after the other.
fn run<const D: usize>(model: &Chain<B>, input: &Tensor<B, D>) -> Tensor<B, D> {
    model
        .layers
        .iter()
        .fold(input.clone(), |hidden, projection| {
            crate::operations::linear(hidden, projection).unwrap()
        })
}

/// F32 and F64 weights keep their dtype, and the function of the model stays the same.
#[test]
fn merging_keeps_the_function_and_the_dtype() {
    for dtype in [DType::F32, DType::F64] {
        let mut model = adapted(dtype);
        let input = matrix::<B>(3, 6, 0.4).cast(dtype);
        let attached = run(&model, &input);
        model.merge("a", BaseWeights::Discard).unwrap();
        assert_eq!(model.layers[0].weight.val().dtype(), dtype);
        let deviation = (run(&model, &input) - attached).abs().max().into_scalar();
        assert!(deviation <= 1e-5, "{dtype:?}: {deviation}");
    }
}

/// The strength counts, and an adapter that is switched off changes no bit.
#[test]
fn merging_uses_the_strength() {
    let mut model = adapted(DType::F32);
    let before = stored(&model);
    model.set_scale("a", 0.0).unwrap();
    let off = model.merge("a", BaseWeights::Discard).unwrap();
    assert_eq!(stored(&model), before);
    assert!(model.adapters().unwrap().is_empty());
    model.unmerge(&off).unwrap();
    assert_eq!(model.adapters().unwrap()[0].strength, 0.0);

    model.set_scale("a", -2.0).unwrap();
    let expected = exact_sum(model.layers[1].weight.val(), &model.layers[1].adapters[0]);
    model.merge("a", BaseWeights::Discard).unwrap();
    for (merged, exact) in entries(model.layers[1].weight.val())
        .into_iter()
        .zip(expected)
    {
        assert!((merged - exact).abs() <= 1e-6);
    }
}

/// With kept weights the way back is exact, whatever the dtype, and in reverse order.
#[test]
fn kept_weights_are_restored_bit_for_bit() {
    for dtype in [DType::F16, DType::F32] {
        let mut model = adapted(dtype);
        let layout = model.adapter_layout().unwrap();
        model.attach(&full_set("b", &layout, 1, 3.0, 5.0)).unwrap();
        model.set_scale("b", 0.5).unwrap();
        let before = stored(&model);
        let attached = model.adapters().unwrap();
        let a = model.merge("a", BaseWeights::Keep).unwrap();
        let b = model.merge("b", BaseWeights::Keep).unwrap();
        assert!(a.is_exact() && b.is_exact());
        assert_ne!(stored(&model), before);

        // The first merge is below the second one and cannot be taken out before it.
        let merged = stored(&model);
        let error = model.unmerge(&a).unwrap_err().to_string();
        assert!(error.contains("in reverse order"), "{error}");
        assert!(error.contains("layers.0"), "{error}");
        assert_eq!(stored(&model), merged);
        assert!(model.adapters().unwrap().is_empty());

        model.unmerge(&b).unwrap();
        model.unmerge(&a).unwrap();
        assert_eq!(stored(&model), before, "{dtype:?}");
        let mut restored = model.adapters().unwrap();
        restored.sort_by(|left, right| left.name.cmp(&right.name));
        assert_eq!(restored, attached);
    }
}

/// Without kept weights every entry comes back within two roundings.
#[test]
fn an_approximate_unmerge_stays_within_two_roundings() {
    let mut model = adapted(DType::F16);
    let before: Vec<_> = model
        .layers
        .iter()
        .map(|projection| entries(projection.weight.val()))
        .collect();
    let merged = model.merge("a", BaseWeights::Discard).unwrap();
    let between: Vec<_> = model
        .layers
        .iter()
        .map(|projection| entries(projection.weight.val()))
        .collect();
    model.unmerge(&merged).unwrap();
    let mut changed = 0;
    for ((projection, before), between) in model.layers.iter().zip(before).zip(between) {
        for ((after, before), between) in entries(projection.weight.val())
            .into_iter()
            .zip(before)
            .zip(between)
        {
            let bound = 0.5 * (f16_unit(between) + f16_unit(after)) + 1e-6;
            assert!((after - before).abs() <= bound, "{after} for {before}");
            changed += usize::from(after != before);
        }
    }
    assert!(changed > 0, "the documentation calls this approximate");
    assert_eq!(model.adapters().unwrap().len(), 1);
}

/// Every family computes the same before a merge and after it was undone.
#[test]
fn every_family_returns_from_a_merge() {
    for mut family in families() {
        let layout = family.targets().adapter_layout().unwrap();
        let set = full_set::<B>("a", &layout, 2, 0.5, 0.0);
        family.targets_mut().attach(&set).unwrap();
        let tokens = prompt(2, 4);
        let before = family.logits(tokens.clone()).unwrap().into_data();
        let merged = family.targets_mut().merge("a", BaseWeights::Keep).unwrap();
        family.targets_mut().unmerge(&merged).unwrap();
        let after = family.logits(tokens).unwrap().into_data();
        assert_eq!(after, before, "{}", family.name());
    }
}

/// Packed weights cannot take an update; the message says what to do instead.
#[test]
fn packed_weights_are_not_merged() {
    for scheme in [SymmetricQuantization::Q4, SymmetricQuantization::Q8] {
        let dense = plain([64, 64], false);
        let mut model = Chain::<B>::new(vec![dense, packed([64, 8], scheme, 0.3)]);
        let layout = model.adapter_layout().unwrap();
        model.attach(&full_set("a", &layout, 2, 0.7, 0.0)).unwrap();
        let before = model.layers[0].weight.val().into_data();
        let error = model.merge("a", BaseWeights::Keep).unwrap_err().to_string();
        assert!(error.contains("layers.1"), "{error}");
        assert!(error.contains("quantized again"), "{error}");
        assert!(error.contains("keep the adapter attached"), "{error}");
        // The dense matrix in front of the packed one was not touched either.
        assert_eq!(model.layers[0].weight.val().into_data(), before);
        assert_eq!(model.adapters().unwrap()[0].projections, 2);
    }
}

/// One matrix cannot serve rows with different scales.
#[test]
fn row_scales_must_be_cleared_before_a_merge() {
    let mut model = adapted(DType::F32);
    model
        .set_row_scales(&RowScales::one_each(&[Some("a"), None]))
        .unwrap();
    let before = stored(&model);
    let error = model.merge("a", BaseWeights::Discard).unwrap_err();
    assert!(
        error.to_string().contains("clear the row scales"),
        "{error}"
    );
    assert_eq!(stored(&model), before);
    model.clear_row_scales().unwrap();
    assert!(model.merge("a", BaseWeights::Discard).is_ok());
}

/// An adapter that comes out of the weights acts in every row, as it did there, although
/// another one has a scale per row by then. The next table decides about both.
#[test]
fn an_unmerged_adapter_acts_in_every_row() {
    let mut model = adapted(DType::F32);
    let layout = model.adapter_layout().unwrap();
    model.attach(&full_set("b", &layout, 1, 0.5, 5.0)).unwrap();
    let merged = model.merge("a", BaseWeights::Keep).unwrap();
    let rows = RowScales::one_each(&[Some("b"), None]);
    model.set_row_scales(&rows).unwrap();

    let input = matrix::<B>(6, 6, 0.4).reshape([2, 3, 6]);
    let before = run(&model, &input);
    model.unmerge(&merged).unwrap();
    let deviation = (run(&model, &input) - before.clone())
        .abs()
        .max()
        .into_scalar();
    assert!(deviation <= 1e-5, "{deviation}");

    model.set_row_scales(&rows).unwrap();
    let change = (run(&model, &input) - before).abs().max().into_scalar();
    assert!(change > 1e-2, "{change}");
}

/// A scale or a sum beyond the range of the numbers is found before any weight changes.
///
/// Without the checks, the product with an infinite scale fills the weights with NaN.
#[test]
fn an_overflowing_merge_changes_nothing() {
    let sum = "merging into layers.1 gives entries that are not finite";
    for (dtype, scale, strength, expected) in [
        // Finite in F32, but not after rounding to the dtype of the weight.
        (DType::F16, 1e6, 1.0, sum),
        (DType::BF16, 1.7e38, 1.0, sum),
        // The scale itself has no F32 number, or no number at all.
        (DType::F16, 1e39, 1.0, "adapter.large.scale"),
        (DType::BF16, 1e39, 1.0, "adapter.large.scale"),
        (DType::F32, 1e39, 1.0, "adapter.large.scale"),
        (DType::F32, 1.0, 1e39, "adapter.large.scale"),
        (DType::F64, 1e300, 1e300, "adapter.large.scale"),
        // The scale fits, but its product with the factors does not.
        (DType::F32, 2e38, 1.0, sum),
        (DType::F64, 1e308, 1.0, sum),
    ] {
        let mut model = adapted(dtype);
        let mut set = AdapterSet::new("large").unwrap();
        // Every entry of `D U` is two.
        for (module, [input, output], scale) in
            [("layers.0", [6, 5], 1e-3), ("layers.1", [5, 4], scale)]
        {
            let factors = AdapterFactors::Matrix {
                down: Tensor::ones([input, 2], &Default::default()),
                up: Tensor::ones([2, output], &Default::default()),
            };
            set.insert(module, factors, scale).unwrap();
        }
        model.attach(&set).unwrap();
        model.set_scale("large", strength).unwrap();
        let before = stored(&model);
        let error = model.merge("large", BaseWeights::Discard).unwrap_err();
        let error = error.to_string();
        assert!(error.contains(expected), "{dtype:?} {scale}: {error}");
        assert_eq!(stored(&model), before, "{dtype:?} {scale}");
        assert_eq!(model.adapters().unwrap().len(), 2);
    }
}

/// Unmerging is refused where it would add an adapter twice or change foreign weights.
#[test]
fn unmerging_checks_the_model_first() {
    let mut model = adapted(DType::F32);
    let layout = model.adapter_layout().unwrap();
    let set = full_set("a", &layout, 2, 0.7, 0.0);
    let merged = model.merge("a", BaseWeights::Keep).unwrap();
    let error = |model: &mut Chain<B>| {
        let before = stored(model);
        let error = model.unmerge(&merged).unwrap_err().to_string();
        assert_eq!(stored(model), before);
        error
    };

    let mut again = model.clone();
    again.attach(&set).unwrap();
    assert!(error(&mut again).contains("already attached to layers.0"));

    let mut changed = model.clone();
    let weight = changed.layers[1].weight.val() + 1.0;
    changed.layers[1].weight = Param::from_tensor(weight);
    assert!(error(&mut changed).contains("no longer the merged one"));

    let mut converted = model.clone().map(&mut Cast(DType::F16));
    assert!(error(&mut converted).contains("no longer the merged one"));

    let mut shorter = model.clone();
    shorter.layers.pop();
    assert!(error(&mut shorter).contains("no projection layers.1"));

    let mut packed_model = model.clone();
    packed_model.layers[0] = packed([64, 8], SymmetricQuantization::Q8, 0.3);
    assert!(error(&mut packed_model).contains("no longer the merged one"));

    let mut resized = Chain::<B>::new(vec![plain([6, 6], false), plain([6, 4], false)]);
    let approximate = adapted(DType::F32)
        .merge("a", BaseWeights::Discard)
        .unwrap();
    assert!(resized.unmerge(&approximate).is_err());

    model.unmerge(&merged).unwrap();
    assert_eq!(model.adapters().unwrap().len(), 1);
}

/// Only attached adapters can be merged, and each projection may have one of a name.
#[test]
fn only_unique_attached_adapters_are_merged() {
    let mut model = adapted(DType::F32);
    let error = model.merge("b", BaseWeights::Discard).unwrap_err();
    assert!(error.to_string().contains("no adapter b"), "{error}");
    let again = model.layers[1].adapters[0].clone();
    model.layers[1].adapters.push(again);
    let error = model.merge("a", BaseWeights::Discard).unwrap_err();
    assert!(error.to_string().contains("two terms"), "{error}");
}

/// The parameter keeps its id and its mapper.
#[test]
fn a_merged_parameter_keeps_its_identity() {
    use burn::nn::{LinearConfig, LinearLayout};
    let device = Default::default();
    for layout in [LinearLayout::Row, LinearLayout::Col] {
        let config = LinearConfig::new(6, 5).with_bias(false).with_layout(layout);
        let linear = config.init::<B>(&device);
        // Materialize the lazy weight so that clones below share its values.
        let _ = linear.weight.val();
        let mut model = Chain::new(vec![Projection::from(linear)]);
        let names = model.adapter_layout().unwrap();
        model.attach(&full_set("a", &names, 2, 0.7, 0.0)).unwrap();
        let id = model.layers[0].weight.id;
        let expected = model.layers[0].effective_weight().unwrap();
        model.merge("a", BaseWeights::Discard).unwrap();
        let weight = &model.layers[0].weight;
        assert_eq!(weight.id, id);
        let deviation = (weight.val() - expected).abs().max().into_scalar();
        assert!(deviation <= 1e-6, "{deviation}");
        // Saving applies the layout's mapper; the record must still be transposed.
        let saved = weight.transform_for_save().val().dims();
        let dims = if matches!(layout, LinearLayout::Col) {
            [5, 6]
        } else {
            [6, 5]
        };
        assert_eq!(saved, dims);
    }
}

#[cfg(feature = "autodiff")]
mod training {
    //! What a merge keeps on the backend that trains.

    use burn::{
        backend::Autodiff,
        nn::{LinearConfig, LinearLayout},
    };

    use super::*;

    /// Differentiable CPU backend.
    type Ad = Autodiff<B>;

    /// Merges and unmerges in both ways; `check` sees the model after every step.
    fn every_step(layer: Projection<Ad>, trainable: bool, check: impl Fn(&Projection<Ad>, &str)) {
        for kept in [BaseWeights::Keep, BaseWeights::Discard] {
            let mut model = Chain::new(vec![layer.clone()]);
            if !trainable {
                model = model.no_grad();
            }
            check(&model.layers[0], "before");
            let names = model.adapter_layout().unwrap();
            model.attach(&full_set("a", &names, 2, 0.7, 0.0)).unwrap();
            let merged = model.merge("a", kept).unwrap();
            check(&model.layers[0], "merged");
            model.unmerge(&merged).unwrap();
            check(&model.layers[0], "unmerged");
        }
    }

    /// A trained weight stays trainable, and a frozen one frozen.
    #[test]
    fn a_merged_weight_is_trained_as_before() {
        for trainable in [true, false] {
            every_step(plain([6, 5], false), trainable, |layer, step| {
                assert_eq!(layer.weight.is_require_grad(), trainable, "{step}");
                assert_eq!(layer.weight.val().is_require_grad(), trainable, "{step}");
            });
        }
    }

    /// A weight stays in the order `[output, input]` where the loader keeps it.
    #[test]
    fn a_merged_weight_keeps_its_storage_order() {
        for (layout, strides) in [(LinearLayout::Row, [5, 1]), (LinearLayout::Col, [1, 6])] {
            let config = LinearConfig::new(6, 5).with_bias(false).with_layout(layout);
            let layer = Projection::from(config.init::<Ad>(&Default::default()));
            every_step(layer, true, |layer, step| {
                let weight = layer.weight.val().inner().into_primitive().tensor();
                assert_eq!(weight.layout().strides(), strides, "{step}");
            });
        }
    }
}

proptest! {
    /// Merging adds the exact update for all shapes, ranks, scales and strengths.
    #[test]
    fn merging_adds_the_update(
        input in 1_usize..7,
        output in 1_usize..7,
        rank in 1_usize..5,
        scale in -3.0_f64..3.0,
        strength in -2.0_f64..2.0,
        salt in 0.0_f32..100.0,
    ) {
        let mut model = Chain::<B>::new(vec![plain([input, output], false)]);
        let layout = model.adapter_layout().unwrap();
        model.attach(&full_set("a", &layout, rank, scale, salt)).unwrap();
        model.set_scale("a", strength).unwrap();
        let expected = exact_sum(model.layers[0].weight.val(), &model.layers[0].adapters[0]);
        model.merge("a", BaseWeights::Discard).unwrap();
        for (merged, exact) in entries(model.layers[0].weight.val()).into_iter().zip(expected) {
            prop_assert!((merged - exact).abs() <= 1e-5 * (1.0 + exact.abs()));
        }
    }
}
