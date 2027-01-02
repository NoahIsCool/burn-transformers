//! Observable behavior of projected-attention interventions.

use std::iter;

use burn::{
    backend::Flex,
    tensor::{Bool, Tensor, TensorData, Tolerance},
};

use super::*;
use crate::intervention::Layer;

/// Read a fixture activation as dense F32 values for exact or tolerance-based comparisons.
fn values<const D: usize>(tensor: Tensor<Flex, D>) -> Vec<f32> {
    tensor.into_data().to_vec::<f32>().unwrap()
}

/// Build two query heads and one shared key/value head with hand-computable values.
fn projection() -> AttentionProjection<Flex> {
    let device = Default::default();
    AttentionProjection {
        query: Tensor::from_floats([[[[1., 0.], [0., 2.]], [[0., 1.], [2., 0.]]]], &device),
        key: Tensor::from_floats([[[[1., 0.], [0., 1.]]]], &device),
        value: Tensor::from_floats([[[[1., 2.], [3., 4.]]]], &device),
        gate: None,
    }
}

/// Projection shape and dtype mismatches fail before observers or structural pattern callbacks run.
#[test]
fn incompatible_projection_inputs_fail_before_observers_or_pattern_transforms() {
    use std::cell::Cell;

    use burn::module::Param;

    let device = Default::default();
    let points = Layer::decoder(0).self_attention();
    for precision in [
        AttentionPrecisionMode::BackendDefault,
        AttentionPrecisionMode::EagerFp32Softmax,
    ] {
        for field in [
            "key",
            "value",
            "gate",
            "bias",
            "mask",
            "output",
            "output_bias",
        ] {
            let mut config =
                GroupedQueryAttentionConfig::new(4, 2, 1, 2).with_precision_mode(precision);
            config.output_gate = AttentionOutputGate::Sigmoid;
            let mut module = config.init::<Flex>(&device).unwrap();
            let mut projected = projection();
            projected.gate = Some(Tensor::ones([1, 2, 4], &device));
            let mut bias = None;
            let mut mask = None;
            match field {
                "key" => projected.key = projected.key.cast(DType::F64),
                "value" => projected.value = projected.value.cast(DType::F64),
                "gate" => projected.gate = projected.gate.map(|gate| gate.cast(DType::F64)),
                "bias" => {
                    bias = Some(Tensor::<Flex, 4>::ones([1, 2, 2, 2], &device).cast(DType::F64))
                }
                "mask" => mask = Some(Tensor::zeros([1, 1, 2, 2], &device)),
                "output" => {
                    projected.query = projected.query.cast(DType::F64);
                    projected.key = projected.key.cast(DType::F64);
                    projected.value = projected.value.cast(DType::F64);
                    projected.gate = projected.gate.map(|gate| gate.cast(DType::F64));
                }
                "output_bias" => {
                    module.o_proj.bias = Some(Param::from_tensor(
                        Tensor::<Flex, 1>::ones([4], &device).cast(DType::F64),
                    ));
                }
                _ => unreachable!(),
            }
            assert!(
                module
                    .attend(projected.clone(), mask.clone(), bias.clone(), false)
                    .is_err()
            );
            let called = Cell::new(false);
            let mut hooks = Hooks::new();
            hooks.observe(points.query(), |_| called.set(true));
            if precision == AttentionPrecisionMode::EagerFp32Softmax {
                hooks.observe(points.scores(), |_| called.set(true));
            }
            let result = hooks.run(points.all(), |hooks| {
                if precision == AttentionPrecisionMode::EagerFp32Softmax {
                    module.attend_with_pattern(
                        projected,
                        mask,
                        bias,
                        false,
                        points,
                        hooks,
                        |pattern| {
                            called.set(true);
                            Ok(pattern)
                        },
                    )
                } else {
                    module.attend_with_hooks(projected, mask, bias, false, points, hooks)
                }
            });
            let error = result.unwrap_err().to_string();
            let expected_field = match field {
                "output" => "attention.output_projection".to_string(),
                "output_bias" => "attention.output_projection.bias".to_string(),
                field => format!("attention.{field}"),
            };
            assert!(error.contains(&expected_field), "{error}");
            assert!(!called.get(), "callback ran for incompatible {field}");
        }
    }
}

/// Attention observers preserve packed output weights and agree with the unobserved output.
#[test]
fn projection_preflight_preserves_quantized_output_weights() {
    use crate::checkpoint::quantization::{
        QuantizationGroupSize, SymmetricQuantization, WeightQuantizationConfig,
        quantize_tensor_data,
    };
    use burn::{module::Param, tensor::TensorData};

    let device = Default::default();
    let mut module = GroupedQueryAttentionConfig::new(4, 1, 1, 32)
        .init::<Flex>(&device)
        .unwrap();
    let packed = quantize_tensor_data(
        &TensorData::new(vec![0.5_f32; 128], [4, 32]),
        WeightQuantizationConfig {
            scheme: SymmetricQuantization::Q4,
            group_size: QuantizationGroupSize::new(32).unwrap(),
        },
    )
    .unwrap()
    .into_burn_qfloat_data()
    .unwrap();
    module.o_proj.weight = Param::from_tensor(Tensor::from_data(packed, &device).transpose());
    let projected = AttentionProjection {
        query: Tensor::ones([1, 1, 2, 32], &device),
        key: Tensor::ones([1, 1, 2, 32], &device),
        value: Tensor::ones([1, 1, 2, 32], &device),
        gate: None,
    };
    let expected = module.attend(projected.clone(), None, None, false).unwrap();
    let points = Layer::decoder(0).self_attention();
    let mut hooks = Hooks::new();
    let saved = hooks.capture(points.query());
    let actual = hooks
        .run(points.all(), |hooks| {
            module.attend_with_hooks(projected, None, None, false, points, hooks)
        })
        .unwrap();
    assert_eq!(actual.into_data(), expected.into_data());
    assert_eq!(hooks.get(&saved).unwrap().dtype(), DType::F32);
    assert!(matches!(
        module.o_proj.weight.val().dtype(),
        DType::QFloat(_)
    ));
}

/// Capturing available points leaves native and eager attention numerically unchanged under gating and masks.
#[test]
fn attention_captures_preserve_native_and_eager_outputs() {
    let device = Default::default();
    let points = Layer::decoder(0).self_attention();
    for precision in [
        AttentionPrecisionMode::BackendDefault,
        AttentionPrecisionMode::EagerFp32Softmax,
    ] {
        let mut config =
            GroupedQueryAttentionConfig::new(4, 2, 1, 2).with_precision_mode(precision);
        config.scale = Some(0.75);
        config.softcap = Some(1.5);
        config.output_gate = AttentionOutputGate::Sigmoid;
        let module = config.init::<Flex>(&device).unwrap();
        for causal in [false, true] {
            let mut projection = projection();
            projection.gate = Some(Tensor::full([1, 2, 4], 0.4, &device));
            let bias = Tensor::from_floats(
                [[[[0.1, -0.2], [0.3, 0.4]], [[-0.1, 0.2], [-0.3, -0.4]]]],
                &device,
            );
            let expected = module
                .attend(projection.clone(), None, Some(bias.clone()), causal)
                .unwrap();
            let mut hooks = Hooks::new();
            let query = hooks.capture(points.query());
            let key = hooks.capture(points.key());
            hooks.capture(points.value());
            hooks.capture(points.head_context());
            if precision == AttentionPrecisionMode::EagerFp32Softmax {
                hooks.capture(points.scores());
                hooks.capture(points.pattern());
            }
            let actual = hooks
                .run(points.all(), |hooks| {
                    module.attend_with_hooks(
                        projection.clone(),
                        None,
                        Some(bias),
                        causal,
                        points,
                        hooks,
                    )
                })
                .unwrap();
            actual
                .into_data()
                .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::rel_abs(1e-6, 1e-6));
            assert_eq!(values(hooks.get(&query).unwrap()), values(projection.query));
            assert_eq!(hooks.get(&key).unwrap().dims(), [1, 1, 2, 2]);
        }
    }
}

/// Eager attention capture preserves F16 score, pattern, and output boundaries exactly.
#[test]
fn eager_score_and_pattern_captures_preserve_reduced_precision_boundaries() {
    use burn::{module::Param, tensor::DType};
    let device = Default::default();
    let mut module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .with_precision_mode(AttentionPrecisionMode::EagerFp32Softmax)
        .init::<Flex>(&device)
        .unwrap();
    module.o_proj.weight = Param::from_tensor(module.o_proj.weight.val().cast(DType::F16));
    let points = Layer::decoder(0).self_attention();
    let mut projection = projection();
    projection.query = (projection.query * 1.731).cast(DType::F16);
    projection.key = (projection.key * 0.293).cast(DType::F16);
    projection.value = (projection.value * 0.657).cast(DType::F16);
    let expected = module
        .attend(projection.clone(), None, None, false)
        .unwrap();
    let mut hooks = Hooks::new();
    let scores = hooks.capture(points.scores());
    let pattern = hooks.capture(points.pattern());
    let actual = hooks
        .run(points.all(), |hooks| {
            module.attend_with_hooks(projection, None, None, false, points, hooks)
        })
        .unwrap();
    assert_eq!(actual.dtype(), DType::F16);
    assert_eq!(actual.into_data(), expected.into_data());
    assert_eq!(hooks.get(&scores).unwrap().dtype(), DType::F16);
    assert_eq!(hooks.get(&pattern).unwrap().dtype(), DType::F16);
}

/// In half precision hooks see F32 scores and probabilities, also beyond the F16 range.
///
/// The first channel of the queries and keys adds 160,000 to every product `q . k`, and the
/// scale halves that; the other channels hold the differences.
#[test]
fn half_precision_matrices_are_shown_in_f32() {
    use burn::module::Param;
    let device = Default::default();
    let states = |rows: [[f32; 4]; 3]| Tensor::<Flex, 2>::from_floats(rows, &device);
    let query = states([[400., 1., 0., 0.], [400., 0., 2., 0.], [400., -1., 0., 1.]]);
    let key = states([[400., 1., 0., 2.], [400., 0., 1., 0.], [400., 2., -1., 0.]]);
    let value = states([[1., -1., 0.5, 0.], [0.25, 1., -0.5, 1.], [0., 0.5, 1., -1.]]);
    let points = Layer::decoder(0).self_attention();
    for dtype in [DType::F16, DType::BF16] {
        let mut module = GroupedQueryAttentionConfig::new(4, 1, 1, 4)
            .init::<Flex>(&device)
            .unwrap();
        let identity = Tensor::<Flex, 2>::eye(4, &device);
        module.o_proj.weight = Param::from_tensor(identity.cast(dtype));
        let heads = |states: &Tensor<Flex, 2>| states.clone().cast(dtype).unsqueeze::<4>();
        let projection = || AttentionProjection {
            query: heads(&query),
            key: heads(&key),
            value: heads(&value),
            gate: None,
        };
        let (plain, fused) =
            fused_audit::count(|| module.attend(projection(), None, None, false).unwrap());
        assert_eq!(fused, 1);

        let mut hooks = Hooks::new();
        let scores = hooks.capture(points.scores());
        let pattern = hooks.capture(points.pattern());
        let (hooked, fused) = fused_audit::count(|| {
            hooks.run(module.activation_points(points), |hooks| {
                module.attend_with_hooks(projection(), None, None, false, points, hooks)
            })
        });
        assert_eq!(fused, 0, "a requested matrix needs no fused kernel");
        let hooked = hooked.unwrap();
        assert_eq!((hooked.dtype(), plain.dtype()), (dtype, dtype));

        let expected = (query.clone().matmul(key.clone().transpose()) / 2.0).unsqueeze::<4>();
        let f16_max = f32::from(burn::tensor::f16::MAX);
        assert!(expected.clone().min().into_scalar() > f16_max);
        let scores = hooks.get(&scores).unwrap();
        assert_eq!(scores.dtype(), DType::F32);
        assert_eq!(scores.into_data(), expected.clone().into_data());
        let expected = burn::tensor::activation::softmax(expected, 3);
        let pattern = hooks.get(&pattern).unwrap();
        assert_eq!(pattern.dtype(), DType::F32);
        let near = Tolerance::rel_abs(1e-6, 1e-7);
        (pattern.into_data()).assert_approx_eq::<f32>(&expected.clone().into_data(), near);

        let expected = expected
            .matmul(value.clone().unsqueeze())
            .reshape([1, 3, 4]);
        let unit = dtype.finfo().unwrap().epsilon as f32;
        for output in [plain, hooked] {
            let gap = (output.cast(DType::F32) - expected.clone()).abs().max();
            assert!(gap.into_scalar() <= unit / 2.0 + 1e-6, "{dtype:?}");
        }
    }
}

/// A selected head ablation matches explicit context slicing followed by the output projection.
#[test]
fn selected_head_edit_matches_manual_context_ablation() {
    let device = Default::default();
    let module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .init::<Flex>(&device)
        .unwrap();
    let points = Layer::encoder(1).self_attention();
    let mut clean_hooks = Hooks::new();
    let context = clean_hooks.capture(points.head_context());
    clean_hooks
        .run(points.all(), |hooks| {
            module.attend_with_hooks(projection(), None, None, false, points, hooks)
        })
        .unwrap();
    let clean_context = clean_hooks.get(&context).unwrap();
    let expected_context = clean_context.clone().slice_assign(
        [0..1, 1..2, 0..2, 0..2],
        Tensor::zeros([1, 1, 2, 2], &device),
    );
    let expected = operations::linear(
        expected_context.swap_dims(1, 2).reshape([1, 2, 4]),
        &module.o_proj,
    )
    .unwrap();
    let mut hooks = Hooks::new();
    hooks.edit(points.head_context().head(1), |head| head * 0.0);
    let untouched = hooks.capture(points.head_context().head(0));
    let actual = hooks
        .run(points.all(), |hooks| {
            module.attend_with_hooks(projection(), None, None, false, points, hooks)
        })
        .unwrap();
    assert_eq!(values(actual), values(expected));
    assert_eq!(
        values(hooks.get(&untouched).unwrap()),
        values(clean_context.narrow(1, 0, 1))
    );
}

/// Editing queries matches direct projection modification on the native attention path.
#[test]
fn query_edits_feed_native_attention_without_requiring_materialized_scores() {
    let device = Default::default();
    let module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .init::<Flex>(&device)
        .unwrap();
    let points = Layer::decoder(0).self_attention();
    let mut expected_projection = projection();
    expected_projection.query = expected_projection.query * 2.0;
    let expected = module
        .attend(expected_projection, None, None, false)
        .unwrap();
    let mut hooks = Hooks::new();
    hooks.edit(points.query(), |query| query * 2.0);
    let actual = hooks
        .run(points.all(), |hooks| {
            module.attend_with_hooks(projection(), None, None, false, points, hooks)
        })
        .unwrap();
    assert_eq!(values(actual), values(expected));
}

/// Pattern replacements cannot reactivate future keys or entirely masked query rows.
#[test]
fn pattern_edits_cannot_restore_causal_or_padding_exclusions() {
    let device = Default::default();
    let module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .with_precision_mode(AttentionPrecisionMode::EagerFp32Softmax)
        .init::<Flex>(&device)
        .unwrap();
    let points = Layer::decoder(0).self_attention();
    let mut hooks = Hooks::new();
    hooks.edit(points.pattern().head(1), |pattern| {
        Tensor::ones(pattern.dims(), &pattern.device())
    });
    let effective_pattern = hooks.capture(points.pattern());
    let context = hooks.capture(points.head_context());
    let mask = Tensor::<Flex, 4, Bool>::from_bool(
        [[
            [[false, false], [true, true]],
            [[false, false], [true, true]],
        ]]
        .into(),
        &device,
    );
    hooks
        .run(points.all(), |hooks| {
            module.attend_with_hooks(projection(), Some(mask), None, true, points, hooks)
        })
        .unwrap();
    // First query sees only the first value; the second has no allowed keys.
    assert_eq!(
        values(hooks.get(&effective_pattern).unwrap()),
        vec![1., 0., 0., 0., 1., 0., 0., 0.]
    );
    assert_eq!(
        values(hooks.get(&context).unwrap()),
        vec![1., 2., 0., 0., 1., 2., 0., 0.]
    );
}

/// Captured scores match scaled, soft-capped dot products before bias and causal exclusion.
#[test]
fn scores_are_after_scale_and_softcap_before_additive_bias() {
    let device = Default::default();
    let mut config = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .with_precision_mode(AttentionPrecisionMode::EagerFp32Softmax);
    config.scale = Some(0.5);
    config.softcap = Some(0.75);
    let module = config.init::<Flex>(&device).unwrap();
    let points = Layer::decoder(0).self_attention();
    let mut hooks = Hooks::new();
    let scores = hooks.capture(points.scores().head(0).query_token(0));
    hooks
        .run(points.all(), |hooks| {
            module.attend_with_hooks(
                projection(),
                None,
                Some(Tensor::full([1, 2, 2, 2], 3.0, &device)),
                true,
                points,
                hooks,
            )
        })
        .unwrap();
    let scores = values(hooks.get(&scores).unwrap());
    assert!((scores[0] - (0.5_f32 / 0.75).tanh() * 0.75).abs() < 1e-6);
    assert_eq!(
        scores[1], 0.0,
        "future score is visible before causal exclusion"
    );
}

/// All-negative-infinity rows produce zero probabilities and context through score edits or bias.
#[test]
fn entirely_negative_infinity_scores_have_finite_zero_pattern() {
    let device = Default::default();
    let module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .with_precision_mode(AttentionPrecisionMode::EagerFp32Softmax)
        .init::<Flex>(&device)
        .unwrap();
    let points = Layer::encoder(0).self_attention();
    for use_bias in [false, true] {
        let mut hooks = Hooks::new();
        if !use_bias {
            hooks.edit(points.scores(), |scores| {
                Tensor::full(scores.dims(), f32::NEG_INFINITY, &scores.device())
            });
        }
        let pattern = hooks.capture(points.pattern());
        let context = hooks.capture(points.head_context());
        let bias = use_bias.then(|| Tensor::full([1, 2, 2, 2], f32::NEG_INFINITY, &device));
        if use_bias {
            let ordinary = module
                .attend(projection(), None, bias.clone(), false)
                .unwrap();
            assert!(values(ordinary).into_iter().all(|value| value == 0.0));
            let mut context_only = Hooks::new();
            context_only.capture(points.head_context());
            let output = context_only
                .run(points.all(), |hooks| {
                    module.attend_with_hooks(projection(), None, bias.clone(), false, points, hooks)
                })
                .unwrap();
            assert!(values(output).into_iter().all(|value| value == 0.0));
        }
        hooks
            .run(points.all(), |hooks| {
                module.attend_with_hooks(projection(), None, bias, false, points, hooks)
            })
            .unwrap();
        assert!(
            values(hooks.get(&pattern).unwrap())
                .into_iter()
                .all(|value| value == 0.0)
        );
        assert!(
            values(hooks.get(&context).unwrap())
                .into_iter()
                .all(|value| value == 0.0)
        );
    }
}

/// A score or pattern request evaluates the eager graph for that call, whatever kernel is configured.
#[test]
fn score_requests_evaluate_the_eager_graph_for_that_call() {
    let device = Default::default();
    let native = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .init::<Flex>(&device)
        .unwrap();
    // Burn draws a parameter on its first read; both modules must share the drawn weight.
    let _drawn = native.o_proj.weight.val();
    let mut eager = native.clone();
    eager.precision_mode = AttentionPrecisionMode::EagerFp32Softmax;
    let points = Layer::decoder(0).self_attention();
    let run = |module: &GroupedQueryAttention<Flex>, edit: bool| {
        let mut hooks = Hooks::new();
        if edit {
            hooks.edit(points.scores(), |scores| scores * 3.0);
        }
        let scores = hooks.capture(points.scores());
        let pattern = hooks.capture(points.pattern());
        let output = hooks
            .run(module.activation_points(points), |hooks| {
                module.attend_with_hooks(projection(), None, None, true, points, hooks)
            })
            .unwrap();
        [
            values(output),
            values(hooks.get(&scores).unwrap()),
            values(hooks.get(&pattern).unwrap()),
        ]
    };
    assert_eq!(run(&native, false), run(&eager, false));
    let edited = run(&native, true);
    assert_eq!(edited, run(&eager, true));
    assert_ne!(edited, run(&native, false));
    assert_eq!(
        native.precision_mode,
        AttentionPrecisionMode::BackendDefault
    );
}

/// Attention with learned sinks lists and emits the probability each query gives its sink.
#[test]
fn sink_probability_is_the_mass_missing_from_the_pattern() {
    use burn::module::Param;
    let device = Default::default();
    let mut module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .with_attention_sinks(true)
        .init::<Flex>(&device)
        .unwrap();
    // One learned sink logit per head.
    module.sinks = Some(Param::from_tensor(Tensor::from_floats(
        [0.5, -0.25],
        &device,
    )));
    let points = Layer::decoder(0).self_attention();
    let catalog = module.activation_points(points);
    let place = |point: PointInfo| catalog.iter().position(|listed| *listed == point).unwrap();
    let sink = place(points.sink_probability().info());
    assert_eq!(sink, place(points.pattern().info()) + 1);
    assert_eq!(sink, place(points.head_context().info()) - 1);

    let mut hooks = Hooks::new();
    let probability = hooks.capture(points.sink_probability());
    let pattern = hooks.capture(points.pattern());
    hooks
        .run(catalog.clone(), |hooks| {
            module.attend_with_hooks(projection(), None, None, false, points, hooks)
        })
        .unwrap();
    let probability = values(hooks.get(&probability).unwrap());
    // Query [1, 0] scores keys [1, 0] and [0, 1] with [1, 0] / sqrt(2); the sink's logit is 0.5.
    let [first, second, sink] = [0.5_f32.sqrt(), 0.0, 0.5].map(f32::exp);
    assert!((probability[0] - sink / (first + second + sink)).abs() < 1e-6);
    let pattern = values(hooks.get(&pattern).unwrap());
    for (row, probability) in pattern.chunks(2).zip(probability) {
        assert!((row.iter().sum::<f32>() + probability - 1.0).abs() < 1e-6);
    }

    // The point alone is enough to materialize the graph, and it can only be observed.
    let mut hooks = Hooks::new();
    let alone = hooks.capture(points.sink_probability());
    hooks
        .run(catalog.clone(), |hooks| {
            module.attend_with_hooks(projection(), None, None, false, points, hooks)
        })
        .unwrap();
    assert_eq!(hooks.get(&alone).unwrap().dims(), [1, 2, 2]);
    let mut hooks = Hooks::new();
    hooks.edit(points.sink_probability(), |probability| probability * 0.0);
    let error = hooks
        .run(catalog, |hooks| {
            module.attend_with_hooks(projection(), None, None, false, points, hooks)
        })
        .unwrap_err();
    assert!(matches!(error, Error::Intervention { .. }), "{error}");
}

/// Structural pattern transforms run with empty hooks and appear unchanged in subsequent captures.
///
/// They need the attention matrix, so they also run in a module that is
/// configured for a fused kernel, which never forms one.
#[test]
fn structural_pattern_runs_without_hooks_and_is_visible_to_observers() {
    let device = Default::default();
    for precision in [
        AttentionPrecisionMode::BackendDefault,
        AttentionPrecisionMode::EagerFp32Softmax,
    ] {
        let module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
            .with_precision_mode(precision)
            .init::<Flex>(&device)
            .unwrap();
        let points = Layer::decoder(0).self_attention();
        let attend = |hooks: &mut Hooks<'_, Flex>| {
            let ones = |pattern| Ok(pattern * 0.0 + 1.0);
            module.attend_with_pattern(projection(), None, None, false, points, hooks, ones)
        };
        let empty_output = attend(&mut Hooks::new()).unwrap();
        let mut hooks = Hooks::new();
        let pattern = hooks.capture(points.pattern());
        let context = hooks.capture(points.head_context());
        let observed_output = hooks.run(points.all(), attend).unwrap();
        assert_eq!(values(empty_output), values(observed_output));
        assert_eq!(values(hooks.get(&pattern).unwrap()), vec![1.0; 8]);
        assert_eq!(
            values(hooks.get(&context).unwrap()),
            vec![4., 6., 4., 6., 4., 6., 4., 6.]
        );
    }
}

/// Attention with a changed pattern reads the edited queries, keys, and values.
#[test]
fn edited_projections_reach_attention_with_a_changed_pattern() {
    let module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .init::<Flex>(&Default::default())
        .unwrap();
    let points = Layer::decoder(0).self_attention();
    let attend = |projection, hooks: &mut Hooks<'_, Flex>| {
        let halved = |pattern| Ok(pattern * 0.5);
        module.attend_with_pattern(projection, None, None, false, points, hooks, halved)
    };
    let mut edited = projection();
    edited.query = edited.query * 2.0;
    edited.key = edited.key * -0.5;
    edited.value = edited.value + 1.0;
    let expected = attend(edited, &mut Hooks::new()).unwrap();
    let mut hooks = Hooks::new();
    hooks.edit(points.query(), |query| query * 2.0);
    hooks.edit(points.key(), |key| key * -0.5);
    hooks.edit(points.value(), |value| value + 1.0);
    let actual = hooks
        .run(points.all(), |hooks| attend(projection(), hooks))
        .unwrap();
    assert_eq!(values(actual), values(expected));
}

/// Hooks that need no attention matrix leave the configured kernel in place, bit for bit.
#[test]
fn hooks_away_from_the_matrix_keep_the_fused_kernel() {
    use burn::module::Param;
    let device = Default::default();
    let mut module = GroupedQueryAttentionConfig::new(64, 4, 4, 16)
        .init::<Flex>(&device)
        .unwrap();
    module.o_proj.weight = Param::from_tensor(module.o_proj.weight.val().cast(DType::F16));
    let heads = |salt: u64| {
        let draw = |index: u64| (index * 2_654_435_761 + salt * 977) % 1009;
        let values = (0..4 * 24 * 16).map(|index| draw(index) as f32 / 251.0 - 2.0);
        let values = TensorData::new(values.collect::<Vec<_>>(), [1, 4, 24, 16]);
        Tensor::<Flex, 4>::from_data(values, &device).cast(DType::F16)
    };
    let projection = || AttentionProjection {
        query: heads(1),
        key: heads(2),
        value: heads(3),
        gate: None,
    };
    let plain = module.attend(projection(), None, None, true).unwrap();
    let points = Layer::decoder(0).self_attention();
    let mut hooks = Hooks::new();
    let query = hooks.capture(points.query());
    let context = hooks.capture(points.head_context());
    let (hooked, fused) = fused_audit::count(|| {
        hooks.run(module.activation_points(points), |hooks| {
            module.attend_with_hooks(projection(), None, None, true, points, hooks)
        })
    });
    assert_eq!(fused, 1);
    let bits = |output: Tensor<Flex, 3>| values(output.cast(DType::F32));
    assert_eq!(bits(hooked.unwrap()), bits(plain));
    let query = hooks.get(&query).unwrap();
    assert_eq!(
        values(query.cast(DType::F32)),
        values(heads(1).cast(DType::F32))
    );
    assert_eq!(hooks.get(&context).unwrap().dims(), [1, 4, 24, 16]);
}

/// A cached pass that needs no attention matrix still tells hooks its shape and dtype.
///
/// Later passes must agree with them, and a column that no pass computes reads zero.
#[test]
fn cached_passes_without_a_matrix_tell_its_shape() {
    use burn::module::Param;

    use crate::intervention::{KeyAxis, PassLayout, SequencePlan};
    let device = Default::default();
    let half = DType::F16;
    let mut module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .with_attention_sinks(true)
        .init::<Flex>(&device)
        .unwrap();
    module.o_proj.weight = Param::from_tensor(module.o_proj.weight.val().cast(half));
    let sinks = Tensor::<Flex, 1>::from_floats([0.5, -0.25], &device);
    module.sinks = Some(Param::from_tensor(sinks.cast(half)));
    let points = Layer::decoder(0).self_attention();
    let mut hooks = Hooks::new();
    let captures = [1, 2].map(|column| {
        (
            hooks.capture(points.scores().token(column)),
            hooks.capture(points.pattern().token(column)),
            hooks.capture(points.sink_probability().token(column)),
        )
    });
    // Pass `column` holds one query and every key so far; the third column is padding.
    let plan = SequencePlan::new(3);
    let ran = hooks.run_passes(module.activation_points(points), plan, |hooks| {
        for column in 0..2 {
            let whole = projection();
            let step = AttentionProjection {
                query: whole.query.narrow(2, column, 1).cast(half),
                key: whole.key.narrow(2, 0, column + 1).cast(half),
                value: whole.value.narrow(2, 0, column + 1).cast(half),
                gate: None,
            };
            let layout = || Ok(PassLayout::dense(1, &[column]));
            let _output = hooks.run_pass(Vec::new, layout, |hooks| {
                assert_eq!(hooks.needs_point(points.pattern().info()), column == 1);
                let keys = || Ok(KeyAxis::dense());
                hooks.with_keys(keys, |hooks| {
                    module.attend_cached_with_hooks(step, None, None, true, points, hooks)
                })
            })?;
        }
        hooks.skip_columns(1)
    });
    ran.unwrap();
    for ((scores, pattern, sink), computed) in captures.into_iter().zip([true, false]) {
        let sink = hooks.get(&sink).unwrap();
        assert_eq!((sink.dims(), sink.dtype()), ([1, 2, 1], DType::F32));
        for matrix in [scores, pattern] {
            let matrix = hooks.get(&matrix).unwrap();
            assert_eq!((matrix.dims(), matrix.dtype()), ([1, 2, 1, 3], DType::F32));
            let matrix = values(matrix);
            assert_eq!(matrix.iter().any(|link| *link != 0.0), computed);
        }
    }
}

/// A cached pass tells the shape of every point that it leaves out, whatever else it computes.
///
/// One action asks for a point at the first token, and captures want every point at the second
/// column, which is padding that no pass computes. The layer has sinks and a gate, hence every
/// point that attention can have.
#[test]
fn left_out_points_tell_their_shape_beside_every_requested_one() {
    use crate::intervention::{KeyAxis, PassLayout, SequencePlan};
    let device = Default::default();
    let mut config = GroupedQueryAttentionConfig::new(4, 2, 1, 2).with_attention_sinks(true);
    config.output_gate = AttentionOutputGate::Sigmoid;
    let module = config.init::<Flex>(&device).unwrap();
    let points = Layer::decoder(0).self_attention();
    let later = [
        (points.scores(), [1, 2, 1, 2]),
        (points.pattern(), [1, 2, 1, 2]),
        (points.head_context(), [1, 2, 1, 2]),
        (points.output_gate(), [1, 2, 1, 2]),
        (points.head_output(), [1, 2, 1, 4]),
    ];
    // The points of one pass over the first token, in which `register`ed actions take part.
    let run = |hooks: &mut Hooks<'_, Flex>| {
        let catalog = module.activation_points(points);
        hooks.run_passes(catalog, SequencePlan::new(2), |hooks| {
            let whole = projection();
            let step = AttentionProjection {
                query: whole.query.narrow(2, 0, 1),
                key: whole.key.narrow(2, 0, 1),
                value: whole.value.narrow(2, 0, 1),
                gate: Some(Tensor::ones([1, 1, 4], &device)),
            };
            let layout = || Ok(PassLayout::dense(1, &[0]));
            let _output = hooks.run_pass(Vec::new, layout, |hooks| {
                let keys = || Ok(KeyAxis::dense());
                hooks.with_keys(keys, |hooks| {
                    module.attend_cached_with_hooks(step, None, None, true, points, hooks)
                })
            })?;
            hooks.skip_columns(1)
        })
    };
    let names = later.iter().map(|(point, _)| point.info());
    let names = names.chain([points.sink_probability().info()]);
    for requested in iter::once(None).chain(names.map(Some)) {
        let beside = requested.as_ref().map(|point| point.name.clone());
        let mut hooks = Hooks::new();
        if let Some(point) = requested {
            hooks.capture_dynamic(point);
        }
        let captures = later
            .iter()
            .map(|(point, _)| hooks.capture(point.tokens(1..)))
            .collect::<Vec<_>>();
        let sink = hooks.capture(points.sink_probability().tokens(1..));
        run(&mut hooks).unwrap();
        for ((point, shape), capture) in later.iter().zip(&captures) {
            let context = format!("{} beside {beside:?}", point.info().name);
            let padding = hooks.get(capture);
            let padding = padding.unwrap_or_else(|error| panic!("{context}: {error}"));
            assert_eq!(padding.dims(), *shape, "{context}");
            assert!(values(padding).iter().all(|value| *value == 0.0));
        }
        let sink = hooks.get(&sink);
        let sink = sink.unwrap_or_else(|error| panic!("sink beside {beside:?}: {error}"));
        assert_eq!(values(sink), [0.0; 2], "sink beside {beside:?}");
    }

    // A head that does not exist is reported although its token never comes.
    let mut hooks = Hooks::new();
    hooks.capture(points.head_context());
    hooks.capture(points.head_output().tokens(1..).head(2));
    let error = run(&mut hooks).unwrap_err().to_string();
    assert!(error.contains("outside extent 2"), "{error}");
}

/// Structural edits retain causal exclusions, reject changed shapes, and preserve identity-transform output.
#[test]
fn structural_pattern_preserves_masks_and_checks_shape() {
    let device = Default::default();
    let module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .with_precision_mode(AttentionPrecisionMode::EagerFp32Softmax)
        .init::<Flex>(&device)
        .unwrap();
    let points = Layer::decoder(0).self_attention();
    let mut hooks = Hooks::new();
    let pattern = hooks.capture(points.pattern());
    hooks
        .run(points.all(), |hooks| {
            module.attend_with_pattern(projection(), None, None, true, points, hooks, |pattern| {
                Ok(pattern * 0.0 + 1.0)
            })
        })
        .unwrap();
    assert_eq!(
        values(hooks.get(&pattern).unwrap()),
        vec![1., 0., 1., 1., 1., 0., 1., 1.]
    );
    let error = module
        .attend_with_pattern(
            projection(),
            None,
            None,
            false,
            points,
            &mut Hooks::new(),
            |pattern| Ok(pattern.narrow(1, 0, 1)),
        )
        .unwrap_err();
    assert!(error.to_string().contains("preserve pattern shape"));
    let expected = module.attend(projection(), None, None, false).unwrap();
    let actual = module
        .attend_with_pattern(
            projection(),
            None,
            None,
            false,
            points,
            &mut Hooks::new(),
            Ok,
        )
        .unwrap();
    assert_eq!(values(actual), values(expected));
}

/// Execution validity acts without observers, and a declared pattern mask materializes the pattern.
#[test]
fn point_validity_runs_without_observers_and_materializes_declared_patterns() {
    use crate::intervention::PointValidity;
    let device = Default::default();
    let module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .init::<Flex>(&device)
        .unwrap();
    let points = Layer::decoder(0).self_attention();
    let validity = PointValidity::new(
        points.query(),
        Tensor::<Flex, 4, Bool>::zeros([1, 1, 1, 1], &device),
    )
    .unwrap();
    let mut expected_projection = projection();
    expected_projection.query = expected_projection.query.zeros_like();
    let expected = module
        .attend(expected_projection, None, None, false)
        .unwrap();
    let actual = Hooks::new()
        .run_with_validity(points.all(), vec![validity], |hooks| {
            module.attend_with_hooks(projection(), None, None, false, points, hooks)
        })
        .unwrap();
    assert_eq!(values(actual), values(expected));

    let validity = || {
        PointValidity::new(
            points.pattern(),
            Tensor::<Flex, 4, Bool>::zeros([1, 1, 1, 1], &device),
        )
        .unwrap()
    };
    for precision in [
        AttentionPrecisionMode::BackendDefault,
        AttentionPrecisionMode::EagerFp32Softmax,
    ] {
        let mut module = module.clone();
        module.precision_mode = precision;
        let output = Hooks::new()
            .run_with_validity(points.all(), vec![validity()], |hooks| {
                module.attend_with_hooks(projection(), None, None, false, points, hooks)
            })
            .unwrap();
        assert_eq!(values(output), vec![0.; 8]);
    }
}

#[cfg(feature = "autodiff")]
/// Halving a materialized attention pattern halves value gradients relative to the ordinary graph.
#[test]
fn materialized_pattern_edits_preserve_value_gradients() {
    use burn::backend::Autodiff;
    /// Differentiable CPU backend used to compare ordinary and edited attention gradients.
    type Ad = Autodiff<Flex>;
    let device = Default::default();
    let module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .with_precision_mode(AttentionPrecisionMode::EagerFp32Softmax)
        .init::<Ad>(&device)
        .unwrap();
    let points = Layer::decoder(0).self_attention();
    let value = Tensor::<Ad, 4>::from_floats([[[[1., 2.], [3., 4.]]]], &device).require_grad();
    let projection = || AttentionProjection {
        query: Tensor::<Ad, 4>::zeros([1, 2, 2, 2], &device),
        key: Tensor::<Ad, 4>::zeros([1, 1, 2, 2], &device),
        value: value.clone(),
        gate: None,
    };
    let ordinary = module
        .attend(projection(), None, None, false)
        .unwrap()
        .sum()
        .backward();
    let mut hooks = Hooks::new();
    hooks.edit(points.pattern(), |pattern| pattern * 0.5);
    let modified = hooks
        .run(points.all(), |hooks| {
            module.attend_with_hooks(projection(), None, None, false, points, hooks)
        })
        .unwrap()
        .sum()
        .backward();
    let expected = value.grad(&ordinary).unwrap() * 0.5;
    value
        .grad(&modified)
        .unwrap()
        .into_data()
        .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::rel_abs(1e-6, 1e-6));
}

/// Structural transforms must succeed and keep the pattern dtype, and score edits may fail.
///
/// A failing transform is reported as `attention.pattern_transform` with the
/// callback's message; a transform that changes the pattern dtype violates
/// the documented contract even though its shape is unchanged; and an edit
/// that fails at the score point aborts the run with that point's error.
#[test]
fn pattern_transform_and_score_edit_failures_are_contextual() {
    let device = Default::default();
    let points = Layer::decoder(0).self_attention();
    let module = GroupedQueryAttentionConfig::new(4, 2, 1, 2)
        .with_precision_mode(AttentionPrecisionMode::EagerFp32Softmax)
        .init::<Flex>(&device)
        .unwrap();
    let run = |transform: fn(Tensor<Flex, 4>) -> Result<Tensor<Flex, 4>>| {
        let mut hooks = Hooks::new();
        hooks
            .run(points.all(), |hooks| {
                module.attend_with_pattern(projection(), None, None, true, points, hooks, transform)
            })
            .unwrap_err()
    };
    let failed = run(|_| Err(Error::configuration("test.transform", "refused")));
    assert!(
        matches!(&failed, Error::Configuration { field, reason }
            if field == "attention.pattern_transform"
                && reason.starts_with("structural transform failed:")
                && reason.contains("refused")),
        "{failed:?}"
    );
    let recast = run(|pattern| Ok(pattern.cast(DType::F64)));
    assert!(
        matches!(&recast, Error::Configuration { field, reason }
            if field == "attention.pattern_transform"
                && reason.contains("preserve pattern shape, dtype, and device")),
        "{recast:?}"
    );

    let mut hooks = Hooks::new();
    hooks.try_edit(points.scores(), |_| {
        Err(Error::configuration("test.scores", "refused"))
    });
    let error = hooks
        .run(points.all(), |hooks| {
            module.attend_with_hooks(projection(), None, None, true, points, hooks)
        })
        .unwrap_err();
    assert!(
        matches!(&error, Error::Intervention { point, reason, .. }
            if *point == points.scores().info().name && reason.contains("refused")),
        "{error:?}"
    );
}
