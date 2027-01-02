//! Projection tests: bit equality with Burn's `Linear` when plain, adapter arithmetic against
//! dense references, contextual errors, and the hand-written Burn module contract.

use burn::{
    backend::Flex,
    nn::{LinearConfig, LinearLayout},
    tensor::{Int, Tensor, TensorData, Tolerance},
};

#[cfg(feature = "autodiff")]
use super::test_support::packed_on_autodiff;
use super::{
    test_support::{Cast, Trace, adapter, floats, matrix, packed, plain, rounded},
    *,
};
use crate::{
    checkpoint::quantization::SymmetricQuantization,
    experiment::{ExecutionContext, HiddenTransform},
    initialization::{InitPolicy, ParameterRole},
    intervention::{Hooks, Layer},
    operations::{inference_flex_primitive, linear},
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Without adapters the result is one matrix product plus the bias, bit for bit as for `Linear`.
#[test]
fn plain_projection_is_one_matrix_product_bit_for_bit() {
    for dtype in [DType::F32, DType::F16] {
        for bias in [false, true] {
            let projection = plain::<B>([24, 10], bias).map(&mut Cast(dtype));
            let burn_module = projection.clone().into_linear().unwrap();
            for rows in [1, 7] {
                let input = matrix::<B>(rows, 24, 2.9).cast(dtype);
                let product = input.clone().matmul(projection.weight.val());
                let expected = match &projection.bias {
                    Some(bias) => product + bias.val().unsqueeze(),
                    None => product,
                }
                .into_data();
                let actual = linear(input.clone(), &projection).unwrap().into_data();
                assert_eq!(actual, expected, "{dtype:?}, bias {bias}, {rows} rows");
                assert_eq!(linear(input, &burn_module).unwrap().into_data(), expected);
            }
        }
    }
}

/// An adapter beside a packed weight adds its float term and leaves the weight packed.
#[test]
fn adapters_run_beside_a_packed_weight() {
    for scheme in [SymmetricQuantization::Q4, SymmetricQuantization::Q8] {
        let mut projection = packed([64, 8], scheme, 0.3);
        let input = matrix::<B>(3, 64, 2.9);
        let base = linear(input.clone(), &projection).unwrap();
        let direct = input.clone().matmul(projection.weight.val());
        assert_eq!(base.to_data(), direct.into_data());

        let style = adapter("style", [64, 4, 8], 0.5, 7.0);
        let term = (input.clone().matmul(style.down.val()) * 0.5).matmul(style.up.val());
        projection.adapters.push(style);
        let adapted = linear(input, &projection).unwrap();
        assert_eq!(adapted.into_data(), (base + term).into_data());
        assert!(matches!(projection.weight.val().dtype(), DType::QFloat(_)));

        let error = projection.effective_weight().unwrap_err().to_string();
        assert!(
            error.contains("style") && error.contains("packed"),
            "{error}"
        );
        projection.adapters[0].scale = 0.0;
        let weight = projection.effective_weight().unwrap();
        assert!(matches!(weight.dtype(), DType::QFloat(_)));
    }
}

/// Every adapter adds `((x D) · s) U` after the bias, in attachment order, at every input rank.
#[test]
fn adapters_add_their_products_in_attachment_order() {
    let mut projection = plain::<B>([6, 5], true);
    let input = matrix::<B>(4, 6, 2.0);
    let mut expected = linear(input.clone(), &projection).unwrap();
    projection.adapters = vec![
        adapter("half", [6, 2, 5], 0.5, 3.0),
        adapter("negative", [6, 3, 5], -1.25, 4.0),
        adapter("unit", [6, 1, 5], 1.0, 8.0),
    ];
    assert!(projection.is_adapted());
    for adapter in &projection.adapters {
        let inner = input.clone().matmul(adapter.down.val());
        let inner = if adapter.scale == 1.0 {
            inner
        } else {
            inner * adapter.scale
        };
        expected = expected + inner.matmul(adapter.up.val());
    }
    let expected = expected.into_data();
    let actual = linear(input.clone(), &projection).unwrap();
    assert_eq!(actual.to_data(), expected);

    let stacked = linear(input.clone().reshape([2, 1, 2, 6]), &projection).unwrap();
    assert_eq!(stacked.dims(), [2, 1, 2, 5]);
    assert_eq!(stacked.reshape([4, 5]).into_data(), expected);

    let row = linear(input.narrow(0, 2, 1).reshape([6]), &projection).unwrap();
    row.into_data().assert_approx_eq::<f32>(
        &actual.narrow(0, 2, 1).reshape([5]).into_data(),
        Tolerance::absolute(1e-5),
    );
}

/// In half precision an adapter's products, its scaling and its sum each round once.
///
/// How the plain map rounds is not the adapter's business, so its output is taken as it
/// is. Every matrix product here has a single term, so nothing depends on how a backend
/// adds up terms.
#[test]
fn half_precision_adapter_steps_round_once() {
    for dtype in [DType::F16, DType::BF16] {
        let mut projection = plain::<B>([1, 9], true);
        // The factor 1.2 is no half-precision number.
        let mut style = adapter("style", [1, 1, 9], 2.4, 0.7);
        style.strength = 0.5;
        projection.adapters.push(style);
        let projection = projection.map(&mut Cast(dtype));
        let input = matrix::<B>(48, 1, 2.9).cast(dtype);

        let round = |value| rounded(value, dtype);
        let [style] = &projection.adapters[..] else {
            panic!("one adapter");
        };
        let down = floats(style.down.val())[0];
        let up = floats(style.up.val());
        let plain = ProjectionRef::from(&projection).unadapted();
        let base = floats(linear(input.clone(), plain).unwrap());
        let mut expected = Vec::new();
        for (value, base) in floats(input.clone()).into_iter().zip(base.chunks(up.len())) {
            let scaled = round(round(value * down) * (2.4 * 0.5) as f32);
            let terms = up.iter().map(|up| round(scaled * up));
            expected.extend(
                base.iter()
                    .zip(terms)
                    .map(|(base, term)| round(base + term)),
            );
        }
        let output = linear(input, &projection).unwrap();
        assert_eq!(output.dtype(), dtype);
        assert_eq!(floats(output), expected, "{dtype:?}");
    }
}

/// A zero scale skips an adapter, even one that could not run, and keeps it attached.
#[test]
fn zero_scale_disables_an_adapter_without_detaching_it() {
    let reference = plain::<B>([6, 5], true);
    let input = matrix::<B>(3, 6, 2.0);
    let expected = linear(input.clone(), &reference).unwrap().into_data();
    let mut projection = reference.clone();
    // F64 factors are rejected as soon as they are evaluated.
    let mut style = adapter("style", [6, 2, 5], 2.0, 3.0);
    style.down = style.down.map(|down| down.cast(DType::F64));
    projection.adapters.push(style);
    assert!(projection.is_adapted());
    assert!(linear(input.clone(), &projection).is_err());

    projection.adapters[0].scale = 0.0;
    assert!(!projection.is_adapted());
    assert_eq!(linear(input, &projection).unwrap().into_data(), expected);
    assert_eq!(
        projection.effective_weight().unwrap().into_data(),
        reference.weight.val().into_data()
    );
    let error = projection.into_linear().unwrap_err().to_string();
    assert!(error.contains("projection.adapters") && error.contains("style"));
}

/// Factors that do not fit are reported by adapter and factor name.
#[test]
fn misfitting_adapters_are_contextual_errors() {
    /// One way to break a fitting `6 -> 2 -> 5` adapter.
    type Damage = fn(&mut LowRank<B>);
    /// Empty `[rows, columns]` factor of a rank-zero adapter.
    fn empty(rows: usize, columns: usize) -> Param<Tensor<B, 2>> {
        let data = TensorData::new(Vec::<f32>::new(), [rows, columns]);
        Param::from_tensor(Tensor::from_data(data, &Default::default()))
    }
    // The last column tells whether the effective weight fails in the same way; it
    // converts dtypes instead of rejecting them.
    let cases: [(Damage, &str, bool); 8] = [
        (
            |style| style.down = Param::from_tensor(matrix(7, 2, 0.0)),
            "shape mismatch for adapter.style.down: expected [6, nonzero_rank], found [7, 2]",
            true,
        ),
        (
            |style| (style.down, style.up) = (empty(6, 0), empty(0, 5)),
            "shape mismatch for adapter.style.down: expected [6, nonzero_rank], found [6, 0]",
            true,
        ),
        (
            |style| style.up = Param::from_tensor(matrix(3, 5, 0.0)),
            "shape mismatch for adapter.style.up: expected [2, 5], found [3, 5]",
            true,
        ),
        (
            |style| style.up = Param::from_tensor(matrix(2, 4, 0.0)),
            "shape mismatch for adapter.style.up: expected [2, 5], found [2, 4]",
            true,
        ),
        (
            |style| style.scale = f64::NAN,
            "invalid configuration at adapter.style.scale: must be finite, found NaN",
            true,
        ),
        (
            |style| style.strength = 1e39,
            "invalid configuration at adapter.style.scale: the product 5e38 with the strength overflows F32",
            true,
        ),
        (
            |style| style.down = Param::from_tensor(style.down.val().cast(DType::F64)),
            "adapter.style.down dtype F64 must match activation dtype F32",
            false,
        ),
        (
            |style| style.up = Param::from_tensor(style.up.val().cast(DType::F16)),
            "adapter.style.up dtype F16 must match activation dtype F32",
            false,
        ),
    ];
    for (damage, expected, affects_weight) in cases {
        let mut projection = plain::<B>([6, 5], false);
        let mut style = adapter("style", [6, 2, 5], 0.5, 3.0);
        damage(&mut style);
        // A fitting adapter in front must not hide the damaged one.
        projection.adapters = vec![adapter("fine", [6, 1, 5], 1.0, 1.0), style];
        let error = linear(matrix::<B>(3, 6, 2.0), &projection).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        let weight = projection.effective_weight();
        assert_eq!(weight.is_err(), affects_weight, "{expected}");
        if let Err(error) = weight {
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}

/// The effective weight is the stored buffer itself, or `W + Σ s D U` in the weight's dtype.
#[test]
fn effective_weight_is_the_stored_matrix_or_the_dense_sum() {
    /// Address of an inference Flex tensor's host buffer.
    fn address(tensor: &Tensor<B, 2>) -> usize {
        let primitive = inference_flex_primitive(tensor).expect("inference Flex tensor");
        primitive.bytes().as_ptr() as usize
    }
    let mut projection = plain::<B>([6, 5], true);
    let stored = projection.weight.val();
    assert_eq!(
        address(&projection.effective_weight().unwrap()),
        address(&stored)
    );

    let mut expected = stored;
    for (name, scale, salt) in [("half", 0.5, 3.0), ("negative", -1.25, 4.0)] {
        let adapter = adapter::<B>(name, [6, 2, 5], scale, salt);
        expected = expected + (adapter.down.val() * scale).matmul(adapter.up.val());
        projection.adapters.push(adapter);
    }
    let merged = projection.effective_weight().unwrap();
    assert_eq!(merged.into_data(), expected.clone().into_data());

    // Conversion happens before the sum, so F16 storage does not round it.
    let half = projection.map(&mut Cast(DType::F16));
    assert_eq!(half.effective_weight().unwrap().dtype(), DType::F16);
    for adapter in &half.adapters {
        let down = adapter.down.val().cast(DType::F32) * adapter.scale;
        let expected = down.matmul(adapter.up.val().cast(DType::F32));
        assert_eq!(adapter.delta(DType::F32).into_data(), expected.into_data());
    }
}

/// Dense numbers come from any stored form, and adapters are added in the asked dtype.
#[test]
fn dense_weight_converts_unpacks_and_includes_adapters() {
    /// Exact `W + s D U` in F32 from numbers that were converted first.
    fn sum(weight: Tensor<B, 2>, adapter: &LowRank<B>) -> Tensor<B, 2> {
        let wide = |factor: &Param<Tensor<B, 2>>| factor.val().cast(DType::F32);
        let down = wide(&adapter.down) * adapter.scale;
        weight.cast(DType::F32) + down.matmul(wide(&adapter.up))
    }
    let style = adapter::<B>("style", [64, 4, 8], 0.5, 7.0);
    let dense = plain([64, 8], false);
    let half = dense.clone().map(&mut Cast(DType::F16));
    let schemes = [SymmetricQuantization::Q4, SymmetricQuantization::Q8];
    let packed = schemes.map(|scheme| packed([64, 8], scheme, 0.3));
    for mut projection in [dense, half].into_iter().chain(packed) {
        let stored = projection.weight.val();
        let numbers = projection.dense_weight(DType::F32).unwrap();
        assert_eq!(numbers.to_data(), stored.clone().cast(DType::F32).to_data());
        // Packing changes a number by at most half a step of the coarser scheme.
        let truth = matrix::<B>(8, 64, 0.3).transpose();
        if matches!(stored.dtype(), DType::QFloat(_)) {
            let error = (numbers - truth).abs().max().into_scalar();
            assert!(error > 0.0 && error < 0.08, "{error}");
        }
        projection.adapters.push(style.clone());
        let adapted = projection.dense_weight(DType::F32).unwrap();
        assert_eq!(adapted.to_data(), sum(stored, &style).to_data());
        let narrow = projection.dense_weight(DType::F16).unwrap();
        assert_eq!(narrow.dtype(), DType::F16);
        let error = (narrow.cast(DType::F32) - adapted).abs().max();
        assert!(error.into_scalar() < 1e-2);

        // One matrix cannot stand for rows with different scales.
        projection.adapters[0].set_row_weights(&[1.0, 0.0]).unwrap();
        let error = projection.dense_weight(DType::F32).unwrap_err().to_string();
        assert!(error.contains("style"), "{error}");
    }
}

/// Autodiff backends cannot unpack numbers, which is an error instead of a panic.
#[cfg(feature = "autodiff")]
#[test]
fn packed_weights_are_not_unpacked_on_an_autodiff_backend() {
    let projection = packed_on_autodiff([64, 8]);
    let error = projection.dense_weight(DType::F32).unwrap_err();
    assert!(matches!(error, Error::BackendCapability(_)), "{error}");
    assert!(error.to_string().contains("inner backend"), "{error}");
}

/// Borrowed operands tell widths, bias and activation dtype, also of Burn's own module.
#[test]
fn borrowed_operands_describe_the_map() {
    // A lazy matrix in column layout has the record's shape until it is drawn.
    let lazy = LinearConfig::new(4, 3)
        .with_layout(LinearLayout::Col)
        .init::<B>(&Default::default());
    assert_eq!(lazy.weight.lazy_shape().to_vec(), [3, 4]);
    assert_eq!(ProjectionRef::from(&lazy).widths(), [4, 3]);
    let lazy = Projection::from(lazy);
    assert_eq!(lazy.widths(), [4, 3]);
    assert!(!lazy.weight.is_initialized(), "asking draws nothing");

    let half = plain::<B>([4, 3], true).map(&mut Cast(DType::F16));
    let borrowed = ProjectionRef::from(&half);
    assert_eq!(
        borrowed.bias().unwrap().into_data(),
        half.bias.as_ref().unwrap().val().into_data()
    );
    assert_eq!(borrowed.activation_dtype(), Some(DType::F16));

    // A packed matrix does not say in which dtype its products are computed.
    let mut packed = packed::<B>([64, 3], SymmetricQuantization::Q8, 0.3);
    assert!(ProjectionRef::from(&packed).bias().is_none());
    assert_eq!(ProjectionRef::from(&packed).activation_dtype(), None);
    packed.bias = half.bias;
    let borrowed = ProjectionRef::from(&packed);
    assert_eq!(borrowed.activation_dtype(), Some(DType::F16));
}

/// Conversions move lazy parameters, identities and layout mappers without touching them.
#[test]
fn conversions_keep_lazy_parameters_identities_and_mappers() {
    let device = Default::default();
    let module = LinearConfig::new(4, 3)
        .with_layout(LinearLayout::Col)
        .init::<B>(&device);
    let ids = |weight: &Param<Tensor<B, 2>>, bias: &Option<Param<Tensor<B, 1>>>| {
        (weight.id, bias.as_ref().map(|bias| bias.id))
    };
    let expected = ids(&module.weight, &module.bias);
    let projection = Projection::from(module);
    assert!(!projection.weight.is_initialized());
    assert!(!projection.is_adapted());
    assert_eq!(ids(&projection.weight, &projection.bias), expected);
    let module = projection.into_linear().unwrap();
    assert!(!module.weight.is_initialized());
    assert_eq!(ids(&module.weight, &module.bias), expected);
    // A column-layout weight is saved as [output, input].
    let record = Projection::from(module).into_record();
    assert_eq!(record.weight.lazy_shape().to_vec(), [3, 4]);
}

/// Visitors and mappers observe a plain projection exactly as Burn's `Linear`.
#[test]
fn plain_projection_looks_like_burn_linear_to_visitors() {
    for bias in [false, true] {
        let projection = plain::<B>([4, 3], bias);
        let burn_module = projection.clone().into_linear().unwrap();
        let events = Trace::visit::<B, _>(&projection);
        assert_eq!(events, Trace::visit::<B, _>(&burn_module));
        assert_eq!(Trace::map::<B, _>(projection.clone()), events);
        assert_eq!(Trace::map::<B, _>(burn_module.clone()), events);
        assert_eq!(
            Module::<B>::num_params(&projection),
            Module::<B>::num_params(&burn_module)
        );
        assert_eq!(projection.devices(), burn_module.devices());
    }
}

/// Attached adapters follow the bias as indexed `down` and `up` parameters.
#[test]
fn adapters_are_visited_after_weight_and_bias() {
    let mut projection = plain::<B>([4, 3], false);
    let base = Trace::visit::<B, _>(&projection);
    let style = adapter::<B>("style", [4, 2, 3], 0.5, 1.0);
    let expected = [
        "enter Struct:Linear.adapters".to_owned(),
        "enter Vec.0".to_owned(),
        "enter Struct:LowRank.down".to_owned(),
        format!("rank-2 parameter {}", style.down.id),
        "exit Struct:LowRank.down".to_owned(),
        "enter Struct:LowRank.up".to_owned(),
        format!("rank-2 parameter {}", style.up.id),
        "exit Struct:LowRank.up".to_owned(),
        "exit Vec.0".to_owned(),
        "exit Struct:Linear.adapters".to_owned(),
    ];
    projection.adapters.push(style);
    let events = Trace::visit::<B, _>(&projection);
    assert_eq!(events[..base.len()], base);
    assert_eq!(events[base.len()..], expected);
    assert_eq!(Module::<B>::num_params(&projection), 4 * 3 + 2 * (4 + 3));
    assert_eq!(Trace::map::<B, _>(projection), events);
}

/// Loading leaves exactly the record's adapters attached, whatever was attached before.
#[test]
fn the_record_decides_which_adapters_are_attached() {
    let base = plain::<B>([4, 3], true);
    let mut adapted = base.clone();
    adapted.adapters = vec![
        adapter("style", [4, 2, 3], 0.5, 1.0),
        adapter("tone", [4, 1, 3], -2.0, 2.0),
    ];
    let input = matrix::<B>(2, 4, 3.0);
    let expected = linear(input.clone(), &adapted).unwrap().into_data();

    let restored = base.clone().load_record(adapted.clone().into_record());
    assert_eq!(
        linear(input.clone(), &restored).unwrap().into_data(),
        expected
    );

    // A target with its own "tone" and an unrelated adapter ends up the same way.
    let mut other = base.clone();
    other.adapters = vec![
        adapter("unrelated", [4, 3, 3], 1.0, 6.0),
        adapter("tone", [4, 1, 3], 9.0, 7.0),
    ];
    let restored = other.load_record(adapted.clone().into_record());
    let names: Vec<_> = restored
        .adapters
        .iter()
        .map(|adapter| (adapter.name.as_str(), adapter.scale))
        .collect();
    assert_eq!(names, [("style", 0.5), ("tone", -2.0)]);
    assert_eq!(linear(input, &restored).unwrap().into_data(), expected);

    let detached = adapted.load_record(base.into_record());
    assert!(detached.adapters.is_empty());
}

/// A plain projection prints Burn's fields; adapters are listed by name.
#[test]
fn display_lists_dimensions_and_adapters() {
    let mut projection = plain::<B>([4, 3], true);
    assert_eq!(
        projection.to_string(),
        "Projection {d_input: 4, d_output: 3, bias: true, params: 15}"
    );
    projection.adapters = vec![
        adapter("style", [4, 2, 3], 0.5, 1.0),
        adapter("tone", [4, 1, 3], 0.0, 2.0),
    ];
    assert_eq!(
        projection.to_string(),
        "Projection {d_input: 4, d_output: 3, bias: true, \
         adapters: style (rank 2, scale 0.5), tone (rank 1, scale 0), params: 36}"
    );
    // The full listing prints every field instead of the summary.
    let settings = DisplaySettings::new().with_show_all_attributes(true);
    let full = ModuleDisplay::format(&projection, settings);
    assert!(full.contains("weight:") && full.contains("down:"), "{full}");
}

/// Initialization policies recognize a projection's weight and leave its adapters alone.
#[test]
fn initialization_policies_treat_adapters_as_other_parameters() {
    /// Module whose field name marks a residual projection.
    #[derive(Module, Debug)]
    struct Block<B: Backend> {
        /// Adapted projection back into the residual stream.
        o_proj: Projection<B>,
    }
    let mut block = Block {
        o_proj: plain::<B>([4, 3], true),
    };
    let style = adapter("style", [4, 2, 3], 0.5, 1.0);
    let factors = [style.down.val().into_data(), style.up.val().into_data()];
    block.o_proj.adapters.push(style);
    let (block, report) = InitPolicy::normal(0.02)
        .with_depth_scaling(2, ["o_proj"])
        .apply(block)
        .unwrap();
    let roles: Vec<_> = report
        .parameters
        .iter()
        .map(|parameter| (parameter.path.as_str(), parameter.role))
        .collect();
    assert_eq!(
        roles,
        [
            ("o_proj.adapters.0.down", ParameterRole::Other),
            ("o_proj.adapters.0.up", ParameterRole::Other),
            ("o_proj.bias", ParameterRole::Bias),
            ("o_proj.weight", ParameterRole::ResidualProjection),
        ]
    );
    let style = &block.o_proj.adapters[0];
    assert_eq!(
        [style.down.val().into_data(), style.up.val().into_data()],
        factors
    );
}

/// As a composition stage a projection applies its adapters too.
#[test]
fn hidden_transform_includes_adapters() {
    let mut projection = plain::<B>([4, 4], false);
    projection
        .adapters
        .push(adapter("style", [4, 2, 4], 0.5, 1.0));
    let hidden = matrix::<B>(3, 4, 2.0).reshape([1, 3, 4]);
    let positions = Tensor::<B, 2, Int>::from_ints([[0, 1, 2]], &Default::default());
    let context = ExecutionContext::new(positions, None).unwrap();
    let actual = HiddenTransform::forward(
        &projection,
        hidden.clone(),
        &context,
        Layer::decoder(0),
        &mut Hooks::new(),
    )
    .unwrap();
    assert_eq!(
        actual.into_data(),
        linear(hidden, &projection).unwrap().into_data()
    );
}

/// A frozen base passes gradients through while its factors receive the analytic ones.
#[cfg(feature = "autodiff")]
#[test]
fn factors_train_beside_a_frozen_base() {
    use burn::backend::Autodiff;
    /// Differentiable CPU backend.
    type Ad = Autodiff<B>;

    let mut projection = plain::<Ad>([4, 3], true).no_grad();
    projection
        .adapters
        .push(adapter("style", [4, 2, 3], 0.5, 1.0));
    let input = matrix::<Ad>(5, 4, 2.0).require_grad();
    let gradients = linear(input.clone(), &projection).unwrap().sum().backward();
    assert!(projection.weight.grad(&gradients).is_none());
    assert!(projection.bias.as_ref().unwrap().grad(&gradients).is_none());
    assert!(input.grad(&gradients).is_some());

    // L = Σ y gives dL/dU = s (x D)ᵀ 1 and dL/dD = s xᵀ 1 Uᵀ for all-ones 1: [5, 3].
    let style = &projection.adapters[0];
    let ones = Tensor::<B, 2>::ones([5, 3], &Default::default());
    let (down, up, input) = (
        style.down.val().inner(),
        style.up.val().inner(),
        input.inner(),
    );
    let expected_up = input.clone().matmul(down).transpose().matmul(ones.clone()) * 0.5;
    let expected_down = input.transpose().matmul(ones).matmul(up.transpose()) * 0.5;
    for (factor, expected) in [(&style.up, expected_up), (&style.down, expected_down)] {
        factor
            .grad(&gradients)
            .expect("trainable factor")
            .into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::absolute(1e-5));
    }
}

/// Validation, training and forks keep adapters and gradient policies; a move keeps the graph.
#[cfg(feature = "autodiff")]
#[test]
fn backend_and_device_changes_keep_adapters_and_gradient_policies() {
    use burn::backend::Autodiff;
    /// Differentiable CPU backend.
    type Ad = Autodiff<B>;

    /// Gradient flags of weight, bias and both factors of the first adapter.
    fn trainable<B: Backend>(projection: &Projection<B>) -> [bool; 4] {
        let style = &projection.adapters[0];
        [
            projection.weight.val().is_require_grad(),
            projection.bias.as_ref().unwrap().val().is_require_grad(),
            style.down.val().is_require_grad(),
            style.up.val().is_require_grad(),
        ]
    }
    let device = Default::default();
    let mut projection = plain::<Ad>([4, 3], true).no_grad();
    projection
        .adapters
        .push(adapter("style", [4, 2, 3], 0.5, 1.0));
    let policy = [false, false, true, true];
    assert_eq!(trainable(&projection), policy);
    let input = matrix::<Ad>(5, 4, 2.0);
    let expected = linear(input.clone(), &projection).unwrap().into_data();

    let inference: Projection<B> = projection.valid();
    let output = linear(input.clone().inner(), &inference).unwrap();
    assert_eq!(output.into_data(), expected);
    let training: Projection<Ad> = inference.train();
    for changed in [training, projection.clone().fork(&device)] {
        assert_eq!(trainable(&changed), policy);
        assert_eq!(changed.adapters[0].name, "style");
        let output = linear(input.clone(), &changed).unwrap();
        assert_eq!(output.into_data(), expected);
    }

    // As for every Burn module, a moved parameter is an operation on the original leaf:
    // gradients flow through the copy to the factors that own them.
    let moved = projection.clone().to_device(&device);
    let output = linear(input.clone(), &moved).unwrap();
    assert_eq!(output.to_data(), expected);
    let gradients = output.sum().backward();
    let style = &projection.adapters[0];
    assert!(style.down.grad(&gradients).is_some() && style.up.grad(&gradients).is_some());
    assert!(projection.weight.grad(&gradients).is_none());

    // A same-named adapter keeps its own policy; a newly attached one trains.
    let record = projection.clone().into_record();
    let restored = projection.no_grad().load_record(record.clone());
    assert_eq!(trainable(&restored), [false; 4]);
    let restored = plain::<Ad>([4, 3], true).load_record(record);
    assert_eq!(trainable(&restored), [true; 4]);
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(64))]

    /// For any geometry, `linear` equals the product with the effective weight plus the bias.
    #[test]
    fn adapted_products_equal_the_effective_weight(
        rows in 1usize..5,
        input in 1usize..9,
        output in 1usize..9,
        bias in proptest::bool::ANY,
        adapters in proptest::collection::vec((1usize..5, -3.0f64..3.0), 0..4),
    ) {
        let mut projection = plain::<B>([input, output], bias);
        for (index, &(rank, scale)) in adapters.iter().enumerate() {
            let name = format!("adapter-{index}");
            projection.adapters.push(adapter(&name, [input, rank, output], scale, index as f32));
        }
        let activations = matrix::<B>(rows, input, 2.0);
        let merged = Projection::new(
            Param::from_tensor(projection.effective_weight().unwrap()),
            projection.bias.clone(),
        );
        // Entries are at most 1, so |x| |W| + Σ |s| |x| |D| |U| bounds every sum's magnitude.
        let magnitude = adapters.iter().fold(input as f64 + 1.0, |total, &(rank, scale)| {
            total + scale.abs() * (input * rank) as f64
        });
        linear(activations.clone(), &projection)
            .unwrap()
            .into_data()
            .assert_approx_eq::<f32>(
                &linear(activations, &merged).unwrap().into_data(),
                Tolerance::absolute((magnitude * 1e-6) as f32),
            );
    }
}

/// Unpacking a weight on Metal gives the artifact's numbers, although the matrix is stored
/// transposed there, and also where F16 is the backend's own float type.
#[cfg(all(
    feature = "metal",
    not(any(feature = "rocm", feature = "attention-kernel-tracing"))
))]
#[test]
#[ignore = "requires a Metal-capable macOS host"]
fn metal_unpacks_a_transposed_packed_weight_exactly() {
    use burn::{backend::Metal, tensor::f16};

    assert_transposed_weights_unpack_exactly::<Metal<f32, i32>>();
    assert_transposed_weights_unpack_exactly::<Metal<f16, i32>>();
}

/// Checks [`Projection::dense_weight`] for packed weights that are strided views.
///
/// The weights are so small that F16 cannot hold the scales of their blocks precisely.
#[cfg(all(
    feature = "metal",
    not(any(feature = "rocm", feature = "attention-kernel-tracing"))
))]
fn assert_transposed_weights_unpack_exactly<G: Backend>() {
    use crate::checkpoint::quantization::{
        QuantizationGroupSize, WeightQuantizationConfig, quantize_tensor_data,
    };

    let [input, output] = [64, 24];
    for scheme in [SymmetricQuantization::Q8, SymmetricQuantization::Q4] {
        let quantized = quantize_tensor_data(
            &(matrix::<B>(output, input, 0.3) * 1e-3).into_data(),
            WeightQuantizationConfig {
                scheme,
                group_size: QuantizationGroupSize::new(32).expect("supported group"),
            },
        )
        .expect("reference quantization");
        let expected = Tensor::<B, 2>::from_data(
            quantized.dequantize_f32().expect("reference numbers"),
            &Default::default(),
        )
        .transpose();
        let packed = Tensor::<G, 2>::from_data(
            quantized.into_burn_qfloat_data().expect("Burn matrix"),
            &Default::default(),
        )
        .transpose();
        assert!(matches!(packed.dtype(), DType::QFloat(_)));
        let projection = Projection::new(Param::from_tensor(packed), None);
        for dtype in [DType::F32, DType::F16] {
            let dense = projection.dense_weight(dtype).unwrap();
            assert_eq!((dense.dims(), dense.dtype()), ([input, output], dtype));
            let allowed = match dtype {
                DType::F16 => Tolerance::relative(2.0_f32.powi(-10)).set_absolute(1e-7),
                _ => Tolerance::relative(1e-7),
            };
            dense
                .cast(DType::F32)
                .into_data()
                .assert_approx_eq::<f32>(&expected.to_data(), allowed);
        }
    }
}
