//! Activation-hook tests for semantic selections, ordered edits, capture ownership, and gradients.

use burn::{
    backend::Flex,
    tensor::{DType, Tensor},
};

use super::{Axis, Hooks, Layer, Point, Selection, Stack};
use crate::Error;

/// Deterministic F32 CPU backend used to inspect hook values exactly.
type B = Flex<f32, i32>;

/// Query and key selectors follow semantic axes even when tensor dimensions are permuted.
#[test]
fn query_and_key_point_helpers_follow_declared_axes() {
    let point = Point::custom(
        "permuted.pattern",
        [Axis::Key, Axis::Batch, Axis::Query, Axis::Head],
    );
    let mut hooks = Hooks::<B>::new();
    let query = hooks.capture(point.query_token(1));
    let key = hooks.capture(point.key_token(2));
    let input = Tensor::<B, 4>::from_data(
        burn::tensor::TensorData::new(vec![0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0], [3, 1, 2, 1]),
        &Default::default(),
    );
    hooks
        .run(vec![point.info()], |hooks| hooks.apply(point, input))
        .unwrap();
    let query = hooks.get(&query).unwrap();
    let key = hooks.get(&key).unwrap();
    assert_eq!(query.dims(), [3, 1, 1, 1]);
    assert_eq!(key.dims(), [1, 1, 2, 1]);
    assert_eq!(
        query.into_data().to_vec::<f32>().unwrap(),
        vec![1.0, 3.0, 5.0]
    );
    assert_eq!(key.into_data().to_vec::<f32>().unwrap(), vec![4.0, 5.0]);
}

/// Sizes describe the point of one model; they are not part of its address.
#[test]
fn stated_sizes_do_not_change_which_point_is_meant() {
    let point = Layer::decoder(0).self_attention().head_output().info();
    let sized = point
        .clone()
        .with_size(Axis::Head, 3)
        .with_size(Axis::Channel, 8)
        .with_size(Axis::Head, 4);
    assert_eq!(sized, point);
    assert_eq!(sized.size(Axis::Head), Some(4), "the later statement holds");
    assert_eq!(sized.size(Axis::Channel), Some(8));
    assert_eq!(sized.size(Axis::Token), None, "tokens depend on the input");
    let foreign = point.clone().with_size(Axis::Key, 2);
    assert_eq!(foreign.size(Axis::Key), None, "the point has no such axis");
    assert_eq!(point.size(Axis::Head), None);
}

/// One way of asking for an activation.
type Registration<'a> = &'a dyn Fn(&mut Hooks<'_, B>);

/// An activation that contradicts its catalog fails, whoever asks for it and however.
#[test]
fn activations_must_have_the_size_that_the_catalog_states() {
    let point = Layer::decoder(0).mlp_neurons();
    let run = |width: usize, hooks: &mut Hooks<'_, B>| {
        let listed = point.info().with_size(Axis::Channel, 3);
        hooks.run(vec![listed], |hooks| {
            hooks.apply(
                point.clone(),
                Tensor::ones([1, 2, width], &Default::default()),
            )
        })
    };
    let registrations: [Registration<'_>; 4] = [
        &|hooks| {
            hooks.capture(&point);
        },
        &|hooks| {
            hooks.capture_dynamic(point.info());
        },
        &|hooks| hooks.edit(point.channels(..2), |neurons| neurons),
        &|hooks| hooks.observe(point.token(1), drop),
    ];
    for register in registrations {
        let mut hooks = Hooks::new();
        register(&mut hooks);
        assert_eq!(run(3, &mut hooks).unwrap().dims(), [1, 2, 3]);
        let error = run(4, &mut hooks).unwrap_err();
        assert!(matches!(error, Error::Intervention { .. }), "{error:?}");
        let message = error.to_string();
        for part in [
            "decoder.layers.0.mlp.neurons",
            "states 3",
            "Channel",
            "has 4",
        ] {
            assert!(message.contains(part), "{part:?} is missing: {message}");
        }
        assert!(run(3, &mut hooks).is_ok(), "the failure is over");
    }
    let mut unused = Hooks::new();
    assert!(run(4, &mut unused).is_ok(), "nobody looks at the point");
}

/// A rank-zero point fails registration preflight before the model callback executes.
#[test]
fn zero_rank_registration_is_rejected_before_running_the_model() {
    let point = Point::<0>::custom("scalar", []);
    let mut hooks = Hooks::<B>::new();
    hooks.capture(&point);
    let mut called = false;
    let error = hooks
        .run(vec![point.info()], |_| {
            called = true;
            Ok(())
        })
        .unwrap_err();
    assert!(!called);
    assert!(
        error
            .to_string()
            .contains("activation rank must be positive")
    );
}

/// Constraint errors and invalid replacement layouts clear captures while allowing a fresh run.
#[test]
fn constraint_failures_clear_captures_and_leave_hooks_reusable() {
    let point = Layer::decoder(0).residual_post();
    for failure in 0..3 {
        let mut hooks = Hooks::<B>::new();
        let before = hooks.capture(&point);
        hooks.edit(&point, |tensor| tensor);
        let error = hooks
            .run(vec![point.info()], |hooks| {
                hooks.apply_constrained(
                    point.clone(),
                    Tensor::<B, 3>::ones([1, 2, 2], &Default::default()),
                    |tensor| match failure {
                        0 => Err(crate::Error::configuration(
                            "custom.constraint",
                            "rejected update",
                        )),
                        1 => Ok(Tensor::<B, 3>::zeros([1, 2, 3], &tensor.device())),
                        _ => Ok(tensor.cast(DType::F64)),
                    },
                )
            })
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("decoder.layers.0.residual.post"),
            "{message}"
        );
        assert!(
            message.contains(if failure == 0 {
                "activation constraint failed"
            } else {
                "activation constraint must preserve"
            }),
            "{message}"
        );
        assert!(
            hooks.get(&before).is_err(),
            "failed runs must clear earlier captures"
        );

        let output = hooks
            .run(vec![point.info()], |hooks| {
                hooks.apply(
                    point.clone(),
                    Tensor::<B, 3>::ones([1, 2, 2], &Default::default()),
                )
            })
            .unwrap();
        assert_eq!(values(output), vec![1.0; 4]);
        assert_eq!(values(hooks.get(&before).unwrap()), vec![1.0; 4]);
    }
}

/// An observer may borrow local state while captures and model values remain unchanged.
#[test]
fn borrowed_points_observe_without_changing_output() {
    let point = Layer::decoder(0).mlp_activation();
    let mut mean = None;
    let output;
    {
        let mut hooks = Hooks::<B>::new();
        hooks.observe(point.token(0), |tensor| {
            mean = Some(tensor.mean().into_scalar());
        });
        let saved = hooks.capture(&point);
        output = hooks
            .run(vec![point.info()], |hooks| {
                hooks.apply(point, Tensor::ones([1, 2, 2], &Default::default()))
            })
            .unwrap();
        assert_eq!(values(hooks.get(&saved).unwrap()), values(output.clone()));
    }
    assert_eq!(mean, Some(1.0));
    assert_eq!(values(output), vec![1.; 4]);
}

/// Adding an action during execution fails instead of evading selection validation.
#[test]
fn dynamic_registration_cannot_bypass_preflight() {
    let point = Layer::decoder(0).mlp_activation();
    let mut hooks = Hooks::<B>::new();
    let error = hooks
        .run(vec![point.info()], |hooks| {
            hooks.capture(point.token(0).token(1));
            hooks.apply(point, Tensor::ones([1, 2, 2], &Default::default()))
        })
        .unwrap_err();
    assert!(error.to_string().contains("before starting"));
}

/// A failed edit reports both the named activation and the callback's original context.
#[test]
fn callback_failure_identifies_the_selected_activation() {
    let point = Layer::encoder(4).mlp_output();
    let mut hooks = Hooks::<B>::new();
    hooks.try_edit(&point, |_| {
        Err(crate::Error::configuration("adapter", "bad projection"))
    });
    let error = hooks
        .run(vec![point.info()], |hooks| {
            hooks.apply(point, Tensor::ones([1, 1, 2], &Default::default()))
        })
        .unwrap_err();
    assert!(error.to_string().contains("encoder.layers.4.mlp.output"));
    assert!(error.to_string().contains("bad projection"));
}

/// Read rank-three fixture activations for exact selected-element assertions.
fn values(tensor: Tensor<B, 3>) -> Vec<f32> {
    tensor.into_data().to_vec::<f32>().unwrap()
}

/// Ordered captures observe a channel edit while all unselected tokens retain their values.
#[test]
fn capture_order_and_sliced_edits_preserve_unselected_tokens() {
    let point = Layer::decoder(2).mlp_activation();
    let mut hooks = Hooks::<B>::new();
    let before = hooks.capture(point.clone().token(1).channels(1..3));
    hooks.edit(point.clone().token(1).channels(1..3), |x| x * 4.0);
    let after = hooks.capture(point.clone());
    let output = hooks
        .run(vec![point.info()], |hooks| {
            hooks.apply(point, Tensor::ones([1, 3, 4], &Default::default()))
        })
        .unwrap();
    assert_eq!(values(hooks.get(&before).unwrap()), vec![1., 1.]);
    assert_eq!(
        values(output.clone()),
        vec![1., 1., 1., 1., 1., 4., 4., 1., 1., 1., 1., 1.]
    );
    assert_eq!(values(hooks.get(&after).unwrap()), values(output));
}

/// A saved clean activation replaces only the requested token in a separate input.
#[test]
fn capture_from_clean_run_can_patch_another_input() {
    let point = Layer::encoder(0).residual_post();
    let mut clean = Hooks::<B>::new();
    let saved = clean.capture(point.clone().token(0));
    clean
        .run(vec![point.info()], |hooks| {
            hooks.apply(point.clone(), Tensor::ones([1, 2, 2], &Default::default()))
        })
        .unwrap();
    let mut patch = Hooks::new();
    patch.replace(point.clone().token(1), clean.get(&saved).unwrap());
    let output = patch
        .run(vec![point.info()], |hooks| {
            hooks.apply(point, Tensor::zeros([1, 2, 2], &Default::default()))
        })
        .unwrap();
    assert_eq!(values(output), vec![0., 0., 1., 1.]);
}

/// A rank-two custom point supports channel edits whose callback borrows local variables.
#[test]
fn custom_rank_two_points_and_borrowed_callbacks_work() {
    let point = Point::custom("probe.neurons", [Axis::Batch, Axis::Channel]);
    let multiplier = 3.0;
    let mut observed = 0;
    {
        let mut hooks = Hooks::<B>::new();
        hooks.edit(point.clone().channels(0..1), |x: Tensor<B, 2>| {
            observed += 1;
            x * multiplier
        });
        let output = hooks
            .run(vec![point.info()], |hooks| {
                hooks.apply(point, Tensor::ones([2, 2], &Default::default()))
            })
            .unwrap();
        assert_eq!(
            output.into_data().to_vec::<f32>().unwrap(),
            vec![3., 1., 3., 1.]
        );
    }
    assert_eq!(observed, 1);
}

/// Unavailable points, absent axes, and duplicate axis selections fail before model execution.
#[test]
fn unavailable_and_impossible_selections_fail_before_computation() {
    let point = Layer::decoder(0).mlp_activation();
    let mut absent = Hooks::<B>::new();
    absent.capture(point.clone());
    let error = absent
        .run(Vec::new(), |_| -> crate::Result<()> {
            panic!("must validate before execution")
        })
        .unwrap_err();
    assert!(error.to_string().contains("unavailable"));
    let mut invalid = Hooks::<B>::new();
    invalid.capture(point.clone().head(0));
    assert!(
        invalid
            .run(vec![point.info()], |_| -> crate::Result<()> {
                panic!("must reject nonexistent axis")
            })
            .unwrap_err()
            .to_string()
            .contains("Head")
    );
    let mut duplicate = Hooks::<B>::new();
    duplicate.capture(point.clone().token(0).token(1));
    assert!(
        duplicate
            .run(vec![point.info()], |_| -> crate::Result<()> {
                panic!("must reject duplicate axis")
            })
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
}

/// Edits must preserve selected shape and dtype, and selection indices must fit runtime extents.
#[test]
fn replacements_validate_shape_dtype_and_bounds() {
    let point = Layer::decoder(0).residual_pre();
    let mut shape = Hooks::<B>::new();
    shape.edit(point.clone(), |x| x.narrow(2, 0, 1));
    let error = shape
        .run(vec![point.info()], |hooks| {
            hooks.apply(point.clone(), Tensor::ones([1, 2, 3], &Default::default()))
        })
        .unwrap_err();
    assert!(error.to_string().contains("preserve selected shape"));
    let mut dtype = Hooks::<B>::new();
    dtype.edit(point.clone(), |x| x.cast(DType::F64));
    assert!(
        dtype
            .run(vec![point.info()], |hooks| hooks.apply(
                point.clone(),
                Tensor::ones([1, 2, 3], &Default::default())
            ))
            .unwrap_err()
            .to_string()
            .contains("dtype")
    );
    let mut bounds = Hooks::<B>::new();
    bounds.capture(point.clone().token(2));
    assert!(
        bounds
            .run(vec![point.info()], |hooks| hooks
                .apply(point, Tensor::ones([1, 2, 3], &Default::default())))
            .unwrap_err()
            .to_string()
            .contains("outside extent")
    );
}

/// Each run replaces old captures, and failed runs invalidate even captures produced before failure.
#[test]
fn run_reuse_discards_old_and_failed_partial_captures() {
    let point = Layer::decoder(0).mlp_output();
    let mut hooks = Hooks::<B>::new();
    let saved = hooks.capture(point.clone());
    assert!(hooks.get(&saved).is_err());
    hooks
        .run(vec![point.info()], |hooks| {
            hooks.apply(point.clone(), Tensor::ones([1, 1, 1], &Default::default()))
        })
        .unwrap();
    assert_eq!(values(hooks.get(&saved).unwrap()), vec![1.]);
    hooks
        .run(vec![point.info()], |hooks| {
            hooks.apply(
                point.clone(),
                Tensor::full([1, 1, 1], 2., &Default::default()),
            )
        })
        .unwrap();
    assert_eq!(values(hooks.get(&saved).unwrap()), vec![2.]);
    let failure: crate::Result<()> = hooks.run(vec![point.info()], |hooks| {
        hooks.apply(point, Tensor::ones([1, 1, 1], &Default::default()))?;
        Err(crate::Error::configuration(
            "example",
            "intentional failure",
        ))
    });
    assert!(failure.is_err());
    assert!(hooks.get(&saved).is_err());
    assert!(Hooks::<B>::new().get(&saved).is_err());
}

/// Actions require an active execution scope and every registered point must be visited.
#[test]
fn unvisited_points_and_unscoped_execution_are_errors() {
    let point = Layer::decoder(0).mlp_activation();
    let mut hooks = Hooks::<B>::new();
    hooks.capture(point.clone());
    assert!(
        hooks
            .apply(point.clone(), Tensor::ones([1, 1, 1], &Default::default()))
            .is_err()
    );
    assert!(
        hooks
            .run(vec![point.info()], |_| Ok(()))
            .unwrap_err()
            .to_string()
            .contains("not visited")
    );
}

/// A head-and-query edit changes exactly one probability row without touching adjacent rows.
#[test]
fn attention_selection_distinguishes_head_and_query_axes() {
    let point = Layer::decoder(0).self_attention().pattern();
    let mut hooks = Hooks::<B>::new();
    hooks.edit(point.clone().head(1).query_token(0), |x| x.zeros_like());
    let output = hooks
        .run(vec![point.info()], |hooks| {
            hooks.apply(point, Tensor::ones([1, 2, 2, 3], &Default::default()))
        })
        .unwrap();
    assert_eq!(
        output.into_data().to_vec::<f32>().unwrap(),
        vec![1., 1., 1., 1., 1., 1., 0., 0., 0., 1., 1., 1.]
    );
}

#[cfg(feature = "autodiff")]
/// Slice edits scale only selected gradients; connected and detached captures obey their policies.
#[test]
fn sliced_edits_and_captures_preserve_the_requested_gradient_policy() {
    use burn::backend::Autodiff;
    /// Differentiable fixture backend for capture and sliced-edit gradient policies.
    type Ad = Autodiff<B>;
    /// Builds a scalar loss from a finished run and its output.
    type Loss<'l> = &'l dyn Fn(&Hooks<'_, Ad>, Tensor<Ad, 3>) -> Tensor<Ad, 1>;
    let point = Layer::decoder(0).mlp_activation();
    let input = Tensor::<Ad, 3>::ones([1, 2, 2], &Default::default()).require_grad();
    let mut hooks = Hooks::<Ad>::new();
    let detached = hooks.capture(point.clone());
    let connected = hooks.capture_with_grad(point.clone());
    hooks.edit(point.clone().token(1), |x| x * 3.0);
    // Burn frees a graph after its first backward pass, so every loss gets its own run.
    let mut run = |loss: Loss<'_>| {
        let output = hooks
            .run(vec![point.info()], |hooks| {
                hooks.apply(point.clone(), input.clone())
            })
            .unwrap();
        input.grad(&loss(&hooks, output).backward()).map(values)
    };
    assert_eq!(
        run(&|_, output| output.sum()),
        Some(vec![1., 1., 3., 3.]),
        "the edit scales one token"
    );
    assert_eq!(
        run(&|hooks, _| hooks.get(&connected).unwrap().sum()),
        Some(vec![1.0; 4]),
        "a connected capture precedes the edit"
    );
    assert_eq!(run(&|hooks, _| hooks.get(&detached).unwrap().sum()), None);
}

// Observers, typed failures, and catalog-driven access.

/// Observers neither invoke the point constraint nor alter values, and see edits in order.
#[test]
fn observers_skip_constraints_and_see_earlier_edits() {
    use std::cell::Cell;
    let point = Layer::decoder(0).mlp_output();
    let constraint_calls = Cell::new(0);
    let before = Cell::new(f32::NAN);
    let after = Cell::new(f32::NAN);
    let mut hooks = Hooks::<B>::new();
    hooks.observe(point.token(1), |tensor| {
        before.set(tensor.sum().into_scalar())
    });
    let output = hooks
        .run(vec![point.info()], |hooks| {
            hooks.apply_constrained(
                point.clone(),
                Tensor::<B, 3>::ones([1, 2, 2], &Default::default()),
                |tensor| {
                    constraint_calls.set(constraint_calls.get() + 1);
                    Ok(tensor)
                },
            )
        })
        .unwrap();
    assert_eq!(
        constraint_calls.get(),
        0,
        "observers must not trigger constraints"
    );
    assert_eq!(before.get(), 2.0);
    assert_eq!(values(output), vec![1.0; 4]);

    // An edit runs the constraint once; an observer after it sees the edited value.
    hooks.edit(point.token(1), |tensor| tensor * 3.0);
    hooks.observe(point.token(1), |tensor| {
        after.set(tensor.sum().into_scalar())
    });
    hooks
        .run(vec![point.info()], |hooks| {
            hooks.apply_constrained(
                point.clone(),
                Tensor::<B, 3>::ones([1, 2, 2], &Default::default()),
                |tensor| {
                    constraint_calls.set(constraint_calls.get() + 1);
                    Ok(tensor)
                },
            )
        })
        .unwrap();
    assert_eq!(constraint_calls.get(), 1);
    assert_eq!(before.get(), 2.0);
    assert_eq!(after.get(), 6.0);
}

/// Runtime hook failures are intervention errors carrying the callback's original error.
#[test]
fn runtime_failures_are_intervention_errors_with_matchable_causes() {
    let point = Layer::encoder(4).mlp_output();
    let mut hooks = Hooks::<B>::new();
    hooks.try_edit(&point, |_| {
        Err(crate::Error::shape("adapter", "[1, 1, 2]", "[1, 1, 3]"))
    });
    let error = hooks
        .run(vec![point.info()], |hooks| {
            hooks.apply(point.clone(), Tensor::ones([1, 1, 2], &Default::default()))
        })
        .unwrap_err();
    match &error {
        crate::Error::Intervention {
            point: name,
            reason,
            cause: Some(cause),
        } => {
            assert_eq!(name, "encoder.layers.4.mlp.output");
            assert!(
                reason.contains("edit callback returned an error"),
                "{reason}"
            );
            assert!(
                matches!(cause.as_ref(), crate::Error::Shape { tensor, .. } if tensor == "adapter")
            );
        }
        other => panic!("expected an intervention error, got {other:?}"),
    }

    let mut bounds = Hooks::<B>::new();
    bounds.capture(point.token(5));
    let error = bounds
        .run(vec![point.info()], |hooks| {
            hooks.apply(point.clone(), Tensor::ones([1, 2, 2], &Default::default()))
        })
        .unwrap_err();
    assert!(
        matches!(&error, crate::Error::Intervention { cause: None, reason, .. }
            if reason == "Token selection 5..6 is outside extent 2 of the emitted [1, 2, 2] activation"),
        "{error:?}"
    );

    // Registration mistakes are still configuration errors, raised before computation.
    let mut empty = Hooks::<B>::new();
    empty.capture(point.channels(1..1));
    let error = empty
        .run(vec![point.info()], |_| -> crate::Result<()> {
            panic!("must reject the empty range before execution")
        })
        .unwrap_err();
    assert!(
        matches!(&error, crate::Error::Configuration { reason, .. } if reason.contains("empty Channel selection")),
        "{error:?}"
    );
}

/// Catalog entries convert back to typed points only at their declared rank.
#[test]
fn discovered_points_convert_back_to_typed_points() {
    let pattern = Layer::decoder(2).self_attention().pattern();
    let info = pattern.info();
    assert_eq!(info.rank(), 4);
    assert_eq!(Point::<4>::try_from(info.clone()).unwrap(), pattern);
    let error = Point::<3>::try_from(info).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("decoder.layers.2.attention.pattern"),
        "{message}"
    );
    assert!(message.contains("rank 4"), "{message}");
}

/// Dynamic captures read any rank, reject foreign collections, and restore typed tensors.
#[test]
fn dynamic_captures_cover_every_rank_and_restore_typed_tensors() {
    let hidden = Layer::decoder(0).residual_post();
    let pattern = Layer::decoder(0).self_attention().pattern();
    let points = vec![hidden.info(), pattern.info()];
    let mut hooks = Hooks::<B>::new();
    let handles = points
        .iter()
        .map(|point| hooks.capture_dynamic(point.clone()))
        .collect::<Vec<_>>();
    assert!(
        hooks.get_dynamic(&handles[0]).is_err(),
        "nothing has run yet"
    );
    hooks
        .run(points, |hooks| {
            let device = Default::default();
            hooks.apply(hidden.clone(), Tensor::ones([1, 2, 3], &device))?;
            hooks.apply(pattern.clone(), Tensor::zeros([1, 2, 2, 2], &device))
        })
        .unwrap();
    let hidden_activation = hooks.get_dynamic(&handles[0]).unwrap();
    assert_eq!(handles[0].point(), &hidden.info());
    assert_eq!(hidden_activation.shape, [1, 2, 3]);
    assert!(hidden_activation.clone().into_tensor::<4>().is_err());
    assert_eq!(
        values(hidden_activation.into_tensor::<3>().unwrap()),
        vec![1.0; 6]
    );
    assert_eq!(hooks.get_dynamic(&handles[1]).unwrap().shape, [1, 2, 2, 2]);

    let other = Hooks::<B>::new();
    assert!(other.get_dynamic(&handles[0]).is_err());
}

/// Added layers are numbered from zero, as blocks are, and still none passes for a block.
#[test]
fn an_added_layer_is_no_block_of_the_model() {
    for (stack, other) in [
        (Stack::Encoder, Stack::Decoder),
        (Stack::Decoder, Stack::Encoder),
    ] {
        assert!(stack.layer(1).is_built_in(stack, 2));
        assert!(!stack.layer(2).is_built_in(stack, 2));
        assert!(!other.layer(1).is_built_in(stack, 2));
        assert!(!stack.added(1).is_built_in(stack, 2));
    }
}

/// The sink point is the mass missing from each pattern row, emitted only on request, and read-only.
#[test]
fn sink_probability_is_the_mass_missing_from_each_pattern_row() {
    let device = Default::default();
    let points = Layer::decoder(2).self_attention();
    let point = points.sink_probability();
    assert_eq!(
        point.info().name,
        "decoder.layers.2.attention.sink_probability"
    );
    assert_eq!(point.info().axes, [Axis::Batch, Axis::Head, Axis::Query]);
    assert_eq!(
        Layer::encoder(0)
            .cross_attention()
            .sink_probability()
            .info()
            .name,
        "encoder.layers.0.cross_attention.sink_probability"
    );
    assert!(!points.all().contains(&point.info()));

    // Rows summing to 0.75, 1, and 0 (fully excluded) leave 0.25, 0, and 1 for the sink.
    let pattern = || {
        Tensor::<B, 4>::from_floats(
            [[[[0.5, 0.25, 0.0], [0.2, 0.3, 0.5], [0.0, 0.0, 0.0]]]],
            &device,
        )
    };
    let catalog = vec![points.pattern().info(), point.info()];
    let mut hooks = Hooks::<B>::new();
    let sink = hooks.capture(point.clone());
    let row = hooks.capture(point.query_token(2));
    hooks
        .run(catalog.clone(), |hooks| {
            let pattern = hooks.apply(points.pattern(), pattern())?;
            hooks.apply_sink_probability(points, &pattern)
        })
        .unwrap();
    let captured = hooks.get(&sink).unwrap();
    assert_eq!(captured.dtype(), DType::F32);
    let expected = [0.25_f32, 0.0, 1.0];
    for (actual, expected) in captured
        .into_data()
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .zip(expected)
    {
        assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
    }
    assert_eq!(
        hooks
            .get(&row)
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap(),
        [1.0]
    );

    // An edit of the pattern is reflected in the derived sink mass.
    let mut edited = Hooks::<B>::new();
    let sink = edited.capture(point.clone());
    edited.edit(points.pattern().query_token(1), |row| row * 0.5);
    edited
        .run(catalog.clone(), |hooks| {
            let pattern = hooks.apply(points.pattern(), pattern())?;
            hooks.apply_sink_probability(points, &pattern)
        })
        .unwrap();
    let second = edited
        .get(&sink)
        .unwrap()
        .into_data()
        .to_vec::<f32>()
        .unwrap()[1];
    assert!((second - 0.5).abs() < 1e-6, "{second}");

    // Editing the derived point is an intervention error, not a silent no-op.
    let mut rejected = Hooks::<B>::new();
    rejected.edit(point.clone(), |sink| sink * 0.0);
    let error = rejected
        .run(catalog, |hooks| {
            let pattern = hooks.apply(points.pattern(), pattern())?;
            hooks.apply_sink_probability(points, &pattern)
        })
        .unwrap_err();
    assert!(
        matches!(&error, crate::Error::Intervention { point: name, .. } if name == &point.info().name),
        "{error:?}"
    );
    assert!(error.to_string().contains("read-only"), "{error}");

    // Without a request the helper does nothing, even outside a scope.
    let mut idle = Hooks::<B>::new();
    idle.apply_sink_probability(points, &pattern()).unwrap();
}

/// On real sink attention, the derived point equals the sink's softmax share of each row.
///
/// With per-head sink logits `s_h` and scaled scores `z_k`, the eager graph
/// normalizes `[z_1, ..., z_K, s_h]` and drops the last column, so
/// `p_sink = exp(s_h) / (exp(s_h) + sum_k exp(z_k))`.
#[test]
fn sink_probability_matches_the_sink_softmax_share() {
    use burn::{module::Param, tensor::TensorData};

    use crate::attention::{
        AttentionPrecisionMode, AttentionProjection, GroupedQueryAttentionConfig,
    };

    let device = Default::default();
    let sinks = [0.5_f32, -1.0, 2.0, 0.0];
    let mut module = GroupedQueryAttentionConfig::new(8, 4, 2, 2)
        .with_attention_sinks(true)
        .with_precision_mode(AttentionPrecisionMode::EagerFp32Softmax)
        .init::<B>(&device)
        .unwrap();
    module.sinks = Some(Param::from_tensor(Tensor::from_floats(sinks, &device)));
    let tensor = |shape: [usize; 4], seed: usize| {
        let count = shape.iter().product::<usize>();
        let values = (0..count)
            .map(|index| ((index * 5 + seed) % 11) as f32 * 0.2 - 1.0)
            .collect::<Vec<_>>();
        Tensor::<B, 4>::from_data(TensorData::new(values, shape), &device)
    };
    let projection = AttentionProjection {
        query: tensor([2, 4, 3, 2], 1),
        key: tensor([2, 2, 5, 2], 2),
        value: tensor([2, 2, 5, 2], 3),
        gate: None,
    };
    let points = Layer::decoder(0).self_attention();
    let mut hooks = Hooks::<B>::new();
    let scores = hooks.capture(points.scores());
    let pattern = hooks.capture(points.pattern());
    let catalog = vec![points.scores().info(), points.pattern().info()];
    hooks
        .run(catalog, |hooks| {
            module.attend_with_hooks(projection, None, None, false, points, hooks)
        })
        .unwrap();
    let scores = hooks
        .get(&scores)
        .unwrap()
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    let pattern = hooks.get(&pattern).unwrap();

    let mut derived = Hooks::<B>::new();
    let sink = derived.capture(points.sink_probability());
    derived
        .run(vec![points.sink_probability().info()], |hooks| {
            hooks.apply_sink_probability(points, &pattern)
        })
        .unwrap();
    let sink = derived.get(&sink).unwrap();
    assert_eq!(sink.dims(), [2, 4, 3]);
    let sink = sink.into_data().to_vec::<f32>().unwrap();
    for (row, &actual) in sink.iter().enumerate() {
        let head = (row / 3) % 4;
        let logit = f64::from(sinks[head]);
        let keys = &scores[row * 5..row * 5 + 5];
        let maximum = keys
            .iter()
            .map(|&score| f64::from(score))
            .fold(logit, f64::max);
        let denominator = (logit - maximum).exp()
            + keys
                .iter()
                .map(|&score| (f64::from(score) - maximum).exp())
                .sum::<f64>();
        let expected = (logit - maximum).exp() / denominator;
        assert!(
            (f64::from(actual) - expected).abs() < 1e-5,
            "row {row}: {actual} vs {expected}"
        );
    }
}

/// Batch-row and arbitrary-axis helpers on points and selections slice declared semantic axes.
///
/// The `[batch, token, channel] = [2, 3, 2]` activation holds `0..12` in row-major
/// order, so each capture's values identify exactly which elements it selected.
#[test]
fn batch_and_axis_helpers_select_by_semantic_axis() {
    let point = Point::custom("rows.tokens", [Axis::Batch, Axis::Token, Axis::Channel]);
    let mut hooks = Hooks::<B>::default();
    let second_row = hooks.capture(point.batch(1));
    let first_token = hooks.capture(point.slice(Axis::Token, 0..1));
    let selection = super::Selection::from(&point).batch(0).channels(1..2);
    let borrowed = hooks.capture(&selection);
    let input = Tensor::<B, 3>::from_data(
        burn::tensor::TensorData::new((0..12).map(|value| value as f32).collect(), [2, 3, 2]),
        &Default::default(),
    );
    let output = hooks
        .run(vec![point.info()], |hooks| {
            hooks.apply(point.clone(), input)
        })
        .unwrap();
    assert_eq!(
        values(output),
        (0..12).map(|value| value as f32).collect::<Vec<_>>()
    );
    let second_row = hooks.get(&second_row).unwrap();
    assert_eq!(second_row.dims(), [1, 3, 2]);
    assert_eq!(values(second_row), [6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
    let first_token = hooks.get(&first_token).unwrap();
    assert_eq!(first_token.dims(), [2, 1, 2]);
    assert_eq!(values(first_token), [0.0, 1.0, 6.0, 7.0]);
    let borrowed = hooks.get(&borrowed).unwrap();
    assert_eq!(borrowed.dims(), [1, 3, 1]);
    assert_eq!(values(borrowed), [1.0, 3.0, 5.0]);
}

/// MoE constructors on [`Layer`] name `<stack>.layers.<i>.mlp.<suffix>` with the families' axes.
///
/// Router scores end in the expert axis, IDs and weights in the slots of a
/// token, and neurons and outputs of the experts have one vector per slot;
/// routed and shared expert outputs are ordinary hidden states. The router
/// points equal the Qwen3-MoE constructors that gpt-oss also emits.
#[test]
fn moe_layer_points_have_documented_names_and_axes() {
    use super::{PointInfo, SourceAxes};

    let layer = Layer::decoder(3);
    let info = |name: &str, last: Axis| PointInfo {
        name: name.into(),
        axes: vec![Axis::Batch, Axis::Token, last],
        source: SourceAxes::None,
        sizes: Vec::new(),
    };
    assert_eq!(Axis::EXPERT, Axis::Other("expert"));
    assert_eq!(Axis::EXPERT_SLOT, Axis::Other("expert_slot"));
    assert_eq!(
        layer.router_logits().info(),
        info("decoder.layers.3.mlp.router_logits", Axis::EXPERT)
    );
    assert_eq!(
        layer.router_weights().info(),
        info("decoder.layers.3.mlp.router_weights", Axis::EXPERT_SLOT)
    );
    assert_eq!(
        layer.expert_ids().info(),
        info("decoder.layers.3.mlp.expert_ids", Axis::EXPERT_SLOT)
    );
    for (point, name) in [
        (layer.expert_neurons(), "expert_neurons"),
        (layer.expert_outputs(), "expert_outputs"),
    ] {
        let axes = [Axis::Batch, Axis::Token, Axis::EXPERT_SLOT, Axis::Channel];
        let name = format!("decoder.layers.3.mlp.{name}");
        assert_eq!(point.info(), Point::<4>::custom(name, axes).info());
        assert!(!point.info().is_read_only());
    }
    // The router alone decides which experts run.
    assert!(layer.expert_ids().info().is_read_only());
    assert_eq!(
        layer.routed_output().info(),
        info("decoder.layers.3.mlp.routed_output", Axis::Channel)
    );
    assert_eq!(
        layer.shared_output().info(),
        info("decoder.layers.3.mlp.shared_output", Axis::Channel)
    );
    assert_eq!(
        Layer::encoder(0).router_logits().info().name,
        "encoder.layers.0.mlp.router_logits"
    );
    // The deprecated Qwen3-MoE spellings name the same shared points.
    #[allow(deprecated)]
    let (legacy_logits, legacy_weights) = (
        crate::models::qwen3_moe::router_logits_point(layer),
        crate::models::qwen3_moe::router_weights_point(layer),
    );
    assert_eq!(layer.router_logits(), legacy_logits);
    assert_eq!(layer.router_weights(), legacy_weights);
}

/// Captures every MoE point a sparse model lists through the [`Layer`] constructors.
///
/// Each constructor whose point the catalog lists for `layer` is captured in
/// full, and the router logits also through an [`Axis::EXPERT`] slice of one
/// expert. Returns how many constructors the catalog listed, after checking
/// the captured `[batch, token, last]` extents against `last_extents` (router
/// logits, expert IDs, router weights, routed output, shared output).
fn capture_moe_points<M>(
    model: &M,
    input: crate::CausalLmInput<B>,
    layer: Layer,
    last_extents: [usize; 5],
) -> usize
where
    M: crate::architecture::HookedModel<
            B,
            Input = crate::CausalLmInput<B>,
            Output = crate::CausalLmOutput<B>,
        >,
{
    let catalog = model.activation_points().unwrap();
    let tokens = input.token_ids.dims()[1];
    let mut hooks = Hooks::<B>::new();
    let points = [
        layer.router_logits(),
        layer.expert_ids(),
        layer.router_weights(),
        layer.routed_output(),
        layer.shared_output(),
    ];
    let captures = points
        .iter()
        .zip(last_extents)
        .filter(|(point, _)| catalog.contains(&point.info()))
        .map(|(point, extent)| (hooks.capture(point), extent))
        .collect::<Vec<_>>();
    let one_expert = hooks.capture(layer.router_logits().slice(Axis::EXPERT, 1..2));
    model
        .forward_with_hooks(input, &crate::ForwardOptions::default(), &mut hooks)
        .unwrap();
    for (capture, extent) in &captures {
        assert_eq!(hooks.get(capture).unwrap().dims(), [1, tokens, *extent]);
    }
    assert_eq!(hooks.get(&one_expert).unwrap().dims(), [1, tokens, 1]);
    captures.len()
}

/// Qwen3-MoE, gpt-oss, and DeepSeek emit their MoE points under the shared [`Layer`] constructors.
///
/// Qwen3-MoE and gpt-oss emit router logits, expert IDs, and weights in every
/// sparse layer; DeepSeek adds the routed sum and the shared expert in its
/// sparse layer 1 and emits none of them in its dense layer 0.
#[test]
fn moe_layer_points_capture_from_every_sparse_family() {
    use crate::models::{
        deepseek_v2::{DeepseekV2ForCausalLm, model::tests_support::tiny_config as deepseek},
        gpt_oss::{GptOssConfig, GptOssForCausalLm},
        qwen3_moe::{Qwen3MoeConfig, Qwen3MoeForCausalLm},
    };

    let device = Default::default();
    let input = || crate::CausalLmInput {
        token_ids: Tensor::<B, 2, burn::tensor::Int>::from_ints([[1, 4, 2]], &device),
        token_mask: None,
        position_ids: None,
    };

    let qwen = Qwen3MoeForCausalLm::<B>::init(
        Qwen3MoeConfig {
            vocab_size: 16,
            hidden_size: 4,
            intermediate_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 2,
            max_position_embeddings: 16,
            max_window_layers: 1,
            decoder_sparse_step: 1,
            moe_intermediate_size: 3,
            num_experts: 3,
            num_experts_per_tok: 2,
            norm_topk_prob: true,
            ..Qwen3MoeConfig::default()
        },
        &device,
    )
    .unwrap();
    assert_eq!(
        capture_moe_points(&qwen, input(), Layer::decoder(0), [3, 2, 2, 4, 4]),
        3
    );

    let gpt_oss = GptOssForCausalLm::<B>::init(
        GptOssConfig {
            vocab_size: 16,
            hidden_size: 8,
            intermediate_size: 6,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            num_local_experts: 4,
            num_experts_per_tok: 2,
            sliding_window: Some(2),
            layer_types: GptOssConfig::default_layer_types(2),
            max_position_embeddings: 16,
            ..GptOssConfig::default()
        },
        &device,
    )
    .unwrap();
    for layer in [Layer::decoder(0), Layer::decoder(1)] {
        assert_eq!(
            capture_moe_points(&gpt_oss, input(), layer, [4, 2, 2, 8, 8]),
            3
        );
    }

    let deepseek = DeepseekV2ForCausalLm::<B>::init(deepseek(), &device).unwrap();
    assert_eq!(
        capture_moe_points(&deepseek, input(), Layer::decoder(1), [4, 2, 2, 8, 8]),
        5
    );
    let catalog = crate::architecture::HookedModel::activation_points(&deepseek).unwrap();
    let dense = Layer::decoder(0);
    for point in [
        dense.router_logits(),
        dense.routed_output(),
        dense.shared_output(),
    ] {
        assert!(!catalog.contains(&point.info()), "{:?}", point.info());
    }
}

/// Open ranges end with their axis, while explicit bounds at the integer limit stay invalid.
#[test]
fn only_a_missing_bound_opens_a_range() {
    let point = Layer::decoder(0).mlp_activation();
    let run = |selection: Selection<3>| {
        let mut hooks = Hooks::<B>::new();
        let saved = hooks.capture(selection);
        hooks.run(vec![point.info()], |hooks| {
            hooks.apply(point.clone(), Tensor::ones([1, 3, 4], &Default::default()))
        })?;
        Ok::<_, Error>(hooks.get(&saved)?.dims())
    };
    assert_eq!(run(point.tokens(1..)).unwrap(), [1, 2, 4]);
    assert_eq!(run(point.channels(..=1)).unwrap(), [1, 3, 2]);
    assert_eq!(run(point.slice(Axis::Channel, 3..)).unwrap(), [1, 3, 1]);
    assert_eq!(run(point.tokens(..)).unwrap(), [1, 3, 4]);
    for selection in [
        point.tokens(0..usize::MAX),
        point.tokens(0..=usize::MAX),
        point.tokens(..=usize::MAX - 1),
        point.channels(0..usize::MAX),
        point.token(usize::MAX),
        point.tokens(3..),
    ] {
        let rejected = format!("{selection:?}");
        assert!(run(selection).is_err(), "{rejected}");
    }
}
