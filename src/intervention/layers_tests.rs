//! Added layers in the engine, on a block written out by hand.
//!
//! `extension_tests.rs` runs complete models. These tests pin what a complete model
//! hides: the order of nested groups, the tokens a layer is told about, the axes that
//! padding covers, and the error for a model that reaches a place twice, never, or
//! without the engine.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use burn::backend::Flex;

use super::*;
use crate::intervention::{PassLayout, SequencePlan};

/// Deterministic F32 CPU backend.
type Cpu = Flex<f32, i32>;

/// The block under test: `y = h + 2 h`, whose feed-forward doubles its input.
const BLOCK: Layer = Layer::decoder(0);

/// A layer's computation, given as a closure.
struct Compute<F>(
    /// Maps the states of a pass to the layer's result.
    F,
);

impl<F> RunLayer<Cpu> for Compute<F>
where
    F: FnMut(Tensor<Cpu, 3>, &mut LayerStep<'_, '_, Cpu>) -> Result<Tensor<Cpu, 3>>,
{
    /// Calls the closure.
    fn run(
        &mut self,
        hidden: Tensor<Cpu, 3>,
        step: &mut LayerStep<'_, '_, Cpu>,
    ) -> Result<Tensor<Cpu, 3>> {
        (self.0)(hidden, step)
    }
}

/// Addresses the one point that every layer of these tests may emit itself.
fn latents(layer: Layer) -> Point<3> {
    layer.point("latents", [Axis::Batch, Axis::Token, Axis::Channel])
}

/// Addresses layer `index` that a consumer added to the decoder.
const fn added(index: usize) -> Layer {
    Stack::Decoder.added(index)
}

/// Binds `compute` to the address `layer` at `place`.
fn slot<F>(layer: Layer, place: Place, compute: F) -> LayerSlot<Cpu>
where
    F: FnMut(Tensor<Cpu, 3>, &mut LayerStep<'_, '_, Cpu>) -> Result<Tensor<Cpu, 3>> + 'static,
{
    let points = vec![latents(layer).info()];
    LayerSlot::new(
        AddedLayer { layer, place },
        points,
        Box::new(Compute(compute)),
    )
}

/// Builds a layer that follows the feed-forward and changes nothing.
fn identity(index: usize) -> LayerSlot<Cpu> {
    slot(added(index), after(BLOCK.mlp_output()), |hidden, _| {
        Ok(hidden)
    })
}

/// Names the place behind `point`.
fn after(point: Point<3>) -> Place {
    Place::After(point.info())
}

/// Describes a call without padding.
fn unpadded() -> CallTokens<Cpu> {
    CallTokens {
        encoder: None,
        decoder: None,
    }
}

/// Describes a call whose decoder tokens are `valid`.
fn padded(valid: Tensor<Cpu, 2, Bool>) -> CallTokens<Cpu> {
    CallTokens {
        encoder: None,
        decoder: Some(TokenMask::new(valid)),
    }
}

/// Groups the layers of a complete, unpadded call.
fn group(slots: Vec<LayerSlot<Cpu>>) -> LayerGroup<Cpu> {
    LayerGroup::new(slots, unpadded(), false)
}

/// Lists the block's points in emission order.
fn catalog() -> Vec<PointInfo> {
    let points = [
        BLOCK.residual_pre(),
        BLOCK.mlp_input(),
        BLOCK.mlp_output(),
        BLOCK.residual_post(),
    ];
    points.iter().map(Point::info).collect()
}

/// Evaluates the block with its points and its replaceable computations.
fn block(hidden: Tensor<Cpu, 3>, hooks: &mut Hooks<'_, Cpu>) -> Result<Tensor<Cpu, 3>> {
    let hidden = hooks.apply(BLOCK.residual_pre(), hidden)?;
    let output = hooks.around(BLOCK.block(), hidden, |hidden, hooks| {
        let input = hooks.apply(BLOCK.mlp_input(), hidden.clone())?;
        let output = hooks.around(BLOCK.mlp(), input, |input, _| Ok(input * 2.0))?;
        Ok(hidden + hooks.apply(BLOCK.mlp_output(), output)?)
    })?;
    hooks.apply(BLOCK.residual_post(), output)
}

/// Runs one stateless pass of the block with `layers` in place.
fn run(
    layers: LayerGroup<Cpu>,
    hidden: Tensor<Cpu, 3>,
    hooks: &mut Hooks<'_, Cpu>,
) -> Result<Tensor<Cpu, 3>> {
    hooks.with_layers(layers, |hooks| {
        hooks.run(catalog(), |hooks| block(hidden, hooks))
    })
}

/// Builds states whose entries are all one.
fn ones(shape: [usize; 3]) -> Tensor<Cpu, 3> {
    Tensor::ones(shape, &Default::default())
}

/// Builds a mask of valid tokens.
fn valid<const R: usize, const C: usize>(rows: [[bool; C]; R]) -> Tensor<Cpu, 2, Bool> {
    Tensor::from_data(rows, &Default::default())
}

/// Reads a tensor in row-major order.
fn read<const D: usize>(tensor: Tensor<Cpu, D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().to_vec().unwrap()
}

/// Reads a mask in row-major order.
fn flags<const D: usize>(mask: Tensor<Cpu, D, Bool>) -> Vec<bool> {
    tensor_bool_values(mask, "a mask of the test").unwrap()
}

/// Returns the message of a call that must have failed.
fn message<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(error) => error.to_string(),
    }
}

// Order.

/// After a point the inner model's layers run before the outer model's, each in insertion order.
#[test]
fn layers_after_a_point_run_from_the_innermost_group() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let named = |index: usize, name: &'static str| {
        let log = Rc::clone(&log);
        slot(added(index), after(BLOCK.mlp_output()), move |hidden, _| {
            log.borrow_mut().push(name);
            Ok(hidden)
        })
    };
    let inner = group(vec![named(0, "inner first"), named(1, "inner second")]);
    let outer = group(vec![named(2, "outer first"), named(3, "outer second")]);
    let output = Hooks::new().with_layers(outer, |hooks| run(inner, ones([1, 2, 2]), hooks));
    assert_eq!(read(output.unwrap()), [3.0; 4]);
    assert_eq!(
        *log.borrow(),
        ["inner first", "inner second", "outer first", "outer second"]
    );
}

/// At a component the outermost group's latest layer runs first, and the model's own part last.
#[test]
fn layers_at_a_component_run_from_the_outermost_group() {
    // Each wrapper appends its number as a digit, so the digits read from the inside out.
    let wrapper = |digit: usize| {
        slot(
            added(digit),
            Place::Wrapping(BLOCK.mlp()),
            move |hidden, step| Ok(step.original(hidden)? * 10.0 + digit as f32),
        )
    };
    let inner = group(vec![wrapper(1), wrapper(3)]);
    let outer = group(vec![wrapper(5), wrapper(7)]);
    let mut hooks = Hooks::new();
    let result = hooks.capture(BLOCK.mlp_output());
    hooks
        .with_layers(outer, |hooks| run(inner, ones([1, 1, 2]), hooks))
        .unwrap();
    assert_eq!(read(hooks.get(&result).unwrap()), [21_357.0; 2]);

    // An outer wrapper runs the inner model's replacement: 10 (5 (1 + 1)).
    let replacement = slot(added(0), Place::Replacing(BLOCK.mlp()), |hidden, _| {
        Ok(hidden * 5.0)
    });
    let wrapper = slot(added(1), Place::Wrapping(BLOCK.mlp()), |hidden, step| {
        Ok(step.original(hidden + 1.0)? * 10.0)
    });
    hooks
        .with_layers(group(vec![wrapper]), |hooks| {
            run(group(vec![replacement]), ones([1, 1, 2]), hooks)
        })
        .unwrap();
    assert_eq!(read(hooks.get(&result).unwrap()), [100.0; 2]);
}

/// Actions at a point see the model's activation, and actions at a layer's points the layer's.
#[test]
fn actions_apply_to_the_points_of_a_layer() {
    let first = slot(added(0), after(BLOCK.mlp_output()), |hidden, step| {
        Ok(step.apply(latents(step.layer()), hidden * 2.0)? + 1.0)
    });
    // The second layer follows a point inside the first one.
    let address = added(0);
    let second = slot(added(1), after(latents(address)), |hidden, _| {
        Ok(hidden + 5.0)
    });
    let mut hooks = Hooks::new();
    let before = hooks.capture(BLOCK.mlp_output());
    hooks.edit(latents(address), |latent| latent * 10.0);
    let output = hooks.capture(address.output());
    let result = run(group(vec![first, second]), ones([1, 1, 2]), &mut hooks).unwrap();
    assert_eq!(read(hooks.get(&before).unwrap()), [2.0; 2]);
    // ((2 · 2) · 10 + 5) + 1, and the block adds its input of one.
    assert_eq!(read(hooks.get(&output).unwrap()), [46.0; 2]);
    assert_eq!(read(result), [47.0; 2]);
}

// Tokens.

/// What a layer learned about the tokens of a pass.
type Tokens = (Vec<i64>, Option<Vec<bool>>, usize);

/// Runs one pass and returns the positions, the validity, and the context that a layer saw.
fn tokens_in(
    tokens: CallTokens<Cpu>,
    pass: impl FnOnce(&mut Hooks<'_, Cpu>) -> Result<Tensor<Cpu, 3>>,
) -> Tokens {
    let seen = Rc::new(Cell::new(None));
    let log = Rc::clone(&seen);
    let layer = slot(added(0), after(BLOCK.mlp_output()), move |hidden, step| {
        let context = step.context()?;
        let positions = step.positions().into_data();
        assert_eq!(context.positions.into_data(), positions);
        let positions = positions.convert::<i64>().to_vec().unwrap();
        let valid = step.valid().cloned().map(flags);
        let same = context.token_mask.map(|mask| flags(mask.into_tensor()));
        assert_eq!(same, valid, "the context carries the same mask");
        log.set(Some((positions, valid, context.evaluated_context)));
        Ok(hidden)
    });
    let layers = LayerGroup::new(vec![layer], tokens, false);
    Hooks::new().with_layers(layers, pass).unwrap();
    seen.take().expect("the layer ran")
}

/// Without a cache a row's tokens count from zero, and its padding reads zero.
#[test]
fn positions_of_a_stateless_pass_skip_padding() {
    let stateless =
        |hooks: &mut Hooks<'_, Cpu>| hooks.run(catalog(), |hooks| block(ones([2, 3, 2]), hooks));
    let all = (vec![0, 1, 2, 0, 1, 2], None, 3);
    assert_eq!(tokens_in(unpadded(), stateless), all);
    let mask = [[false, false, true], [true, false, true]];
    let some = (vec![0, 0, 0, 0, 0, 1], Some(mask.concat()), 2);
    assert_eq!(tokens_in(padded(valid(mask)), stateless), some);
}

/// A cached pass continues every row where it ended, whatever padding the caller declared.
#[test]
fn positions_of_a_cached_pass_continue_each_row() {
    let cached = |layout: PassLayout<Cpu>, slots: usize| {
        move |hooks: &mut Hooks<'_, Cpu>| {
            let hidden = ones([2, slots, 2]);
            hooks.run_pass(catalog, || Ok(layout), |hooks| block(hidden, hooks))
        }
    };
    let dense = cached(PassLayout::dense(2, &[4, 1]), 2);
    assert_eq!(
        tokens_in(unpadded(), dense),
        (vec![4, 5, 1, 2], None, 6),
        "no padding"
    );
    // Row 0 has its tokens in columns 1 and 2, and row 1 only one in column 0.
    let slots = vec![Some(1), Some(2), Some(0), None];
    let compacted = PassLayout::<Cpu>::compacted(3, slots, &[2, 5], &Default::default()).unwrap();
    assert_eq!(
        tokens_in(unpadded(), cached(compacted, 2)),
        (vec![2, 3, 5, 0], Some(vec![true, true, true, false]), 6),
        "a compacted chunk"
    );
    // The longest row has finished. One past its end would lie outside the context.
    let finished = PassLayout::<Cpu>::masked(&[false, true], &[7, 2], &Default::default()).unwrap();
    assert_eq!(
        tokens_in(unpadded(), cached(finished, 1)),
        (vec![0, 2], Some(vec![false, true]), 7),
        "a finished row"
    );
}

/// Layers of an encoder and a decoder each see the tokens of their own stack.
#[test]
fn layers_see_the_tokens_of_their_stack() {
    let tokens = CallTokens {
        encoder: Some(TokenMask::new(valid([[true, false, false]]))),
        decoder: Some(TokenMask::new(valid([[false, true]]))),
    };
    let encoder = Layer::encoder(0);
    let seen = Rc::new(RefCell::new(Vec::new()));
    let log = |layer: Layer, place: Place| {
        let seen = Rc::clone(&seen);
        slot(layer, place, move |hidden, step| {
            seen.borrow_mut().push(step.valid().unwrap().dims()[1]);
            Ok(hidden)
        })
    };
    let layers = vec![
        log(Stack::Encoder.added(0), after(encoder.mlp_output())),
        log(added(1), after(BLOCK.mlp_output())),
    ];
    let points = vec![encoder.mlp_output().info(), BLOCK.mlp_output().info()];
    let mut hooks = Hooks::<Cpu>::new();
    let source = hooks.capture(Stack::Encoder.added(0).output());
    hooks
        .with_layers(LayerGroup::new(layers, tokens, false), |hooks| {
            hooks.run(points, |hooks| {
                hooks.apply(encoder.mlp_output(), ones([1, 3, 2]))?;
                hooks.apply(BLOCK.mlp_output(), ones([1, 2, 2]))
            })
        })
        .unwrap();
    assert_eq!(*seen.borrow(), [3, 2]);
    let source = read(hooks.get(&source).unwrap());
    assert_eq!(source, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
}

/// Padding stays zero at a layer's points, whatever the layer and the actions write there.
#[test]
fn padding_of_a_layer_stays_zero() {
    let layer = slot(added(0), after(BLOCK.mlp_output()), |hidden, step| {
        Ok(step.apply(latents(step.layer()), hidden + 1.0)? + 1.0)
    });
    let address = added(0);
    let mut hooks = Hooks::new();
    hooks.edit(latents(address), |latent| latent + 1.0);
    let latent = hooks.capture(latents(address));
    hooks.edit(address.output(), |output| output + 1.0);
    let output = hooks.capture(address.output());
    let tokens = padded(valid([[false, true]]));
    run(
        LayerGroup::new(vec![layer], tokens, false),
        ones([1, 2, 1]),
        &mut hooks,
    )
    .unwrap();
    assert_eq!(read(hooks.get(&latent).unwrap()), [0.0, 4.0]);
    assert_eq!(read(hooks.get(&output).unwrap()), [0.0, 6.0]);
}

/// The mask covers the batch and token axes of a point, wherever its other axes are.
#[test]
fn padding_follows_the_axes_of_a_point() {
    use Axis::{Batch, Channel, Head, Token};
    let mask = || valid([[true, false, true], [false, true, true]]);
    let bools = |padding: Vec<u8>| padding.into_iter().map(|bit| bit == 1).collect::<Vec<_>>();
    let hidden = padding_of(mask(), &[Batch, Token, Channel], [2, 3, 2]).unwrap();
    assert_eq!(
        flags(hidden),
        bools(vec![0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0])
    );
    let heads = padding_of(mask(), &[Batch, Head, Token, Channel], [2, 2, 3, 1]).unwrap();
    assert_eq!(
        flags(heads),
        bools(vec![0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0])
    );
    // Without one entry per row and token there is nothing to mask.
    for (axes, dims) in [
        ([Batch, Head, Channel], [2, 3, 2]),
        ([Head, Token, Channel], [2, 3, 2]),
        ([Token, Batch, Channel], [3, 2, 2]),
        ([Batch, Token, Channel], [2, 4, 2]),
        ([Batch, Token, Channel], [1, 3, 2]),
    ] {
        assert!(
            padding_of(mask(), &axes, dims).is_none(),
            "{axes:?} {dims:?}"
        );
    }
}

// Precision and dispatch.

/// A layer may compute in another type; the model and the computation it wraps keep theirs.
#[test]
fn precision_is_converted_around_a_layer() {
    let wrapper = slot(added(0), Place::Wrapping(BLOCK.mlp()), |hidden, step| {
        assert_eq!(hidden.dtype(), DType::F16);
        let output = step.original(hidden.cast(DType::F32))?;
        assert_eq!(output.dtype(), DType::F32);
        Ok(output * 0.5)
    });
    let half = ones([1, 1, 2]).cast(DType::F16);
    let output = Hooks::new()
        .with_layers(group(vec![wrapper]), |hooks| {
            hooks.run(catalog(), |hooks| {
                hooks.around(BLOCK.mlp(), half, |hidden, _| {
                    assert_eq!(hidden.dtype(), DType::F16, "the original's own type");
                    Ok(hidden * 6.0)
                })
            })
        })
        .unwrap();
    assert_eq!(output.dtype(), DType::F16);
    assert_eq!(read(output), [3.0; 2]);
}

/// A kernel has to emit exactly the points that a layer reads or follows, even without an action.
#[test]
fn places_of_layers_are_needed_points() {
    let mut hooks = Hooks::<Cpu>::new();
    assert!(!hooks.has_work());
    let wrapper = slot(added(1), Place::Wrapping(BLOCK.mlp()), |hidden, step| {
        step.original(hidden)
    });
    hooks
        .with_layers(group(vec![identity(0), wrapper]), |hooks| {
            assert!(hooks.has_work() && hooks.is_empty());
            let needed = catalog()
                .into_iter()
                .filter(|point| hooks.needs_point(point.clone()))
                .collect::<Vec<_>>();
            let expected = [BLOCK.mlp_input().info(), BLOCK.mlp_output().info()];
            assert_eq!(needed, expected);
            // The wrapper reads the input; only the layer after the output changes a point.
            assert!(!hooks.is_edited(BLOCK.mlp_input().info()));
            assert!(hooks.is_edited(BLOCK.mlp_output().info()));
            hooks.run(catalog(), |hooks| block(ones([1, 2, 2]), hooks))
        })
        .unwrap();
    assert!(!hooks.has_work(), "the layers leave with their call");
}

// Models that do not serve their layers.

/// A model must reach every place once, through the engine.
#[test]
fn places_must_be_reached_exactly_once() {
    let mut hooks = Hooks::<Cpu>::new();
    let unserved = hooks.with_layers(group(vec![identity(0)]), |_| Ok(()));
    let error = message(unserved);
    assert!(
        error.contains("without running its added layers"),
        "{error}"
    );

    let wrapper = slot(added(0), Place::Wrapping(BLOCK.mlp()), |hidden, step| {
        step.original(hidden)
    });
    for (layer, missing) in [
        (identity(0), "did not emit decoder.layers.0.mlp.output"),
        (wrapper, "did not compute decoder.layers.0.mlp in"),
    ] {
        let error = message(
            hooks.with_layers(group(vec![layer]), |hooks| hooks.run(catalog(), |_| Ok(()))),
        );
        assert!(error.contains(missing), "{error}");
        assert!(error.contains("decoder.added.0"), "{error}");
    }
    // A stage of the model may lie before the place.
    let stage = LayerGroup::new(vec![identity(0)], unpadded(), true);
    let stage = hooks.with_layers(stage, |hooks| hooks.run(catalog(), |_| Ok(())));
    assert!(stage.is_ok());

    let twice = hooks.with_layers(group(vec![identity(0)]), |hooks| {
        hooks.run(catalog(), |hooks| {
            let hidden = block(ones([1, 1, 2]), hooks)?;
            block(hidden, hooks)
        })
    });
    let error = message(twice);
    assert!(error.contains("twice in one pass"), "{error}");
}

/// A layer cannot follow a value that the model derives and never reads.
#[test]
fn layers_after_a_read_only_point_are_refused() {
    /// Why the point takes no layer.
    const REASON: &str = "nothing reads the output's copy";
    let mut hooks = Hooks::<Cpu>::new();
    let refused = hooks.with_layers(group(vec![identity(0)]), |hooks| {
        hooks.run(catalog(), |hooks| {
            hooks.apply_read_only(BLOCK.mlp_output(), ones([1, 1, 2]), REASON)
        })
    });
    let error = message(refused);
    assert!(error.contains("decoder.layers.0.mlp.output"), "{error}");
    assert!(error.contains(REASON), "{error}");
}

/// An activation without one state per token cannot serve a layer of a padded call.
#[test]
fn activations_must_hold_one_state_per_token() {
    let tokens = padded(valid([[false, true, true]]));
    let layers = LayerGroup::new(vec![identity(0)], tokens, false);
    let error = message(run(layers, ones([1, 1, 2]), &mut Hooks::new()));
    assert!(error.contains("one state per token"), "{error}");
}

/// A cached call without any token serves its layers without running them.
#[test]
fn calls_without_a_token_run_no_layer() {
    let idle = || {
        let layer = slot(added(0), after(BLOCK.mlp_output()), |_, _| {
            Err(Error::Generation("a layer ran without a token".into()))
        });
        group(vec![layer])
    };
    let mut hooks = Hooks::<Cpu>::new();
    hooks
        .with_layers(idle(), |hooks| hooks.skip_columns(2))
        .unwrap();
    // Inside a sequence the columns still count, so the next pass starts at column two.
    let columns = Rc::new(RefCell::new(Vec::new()));
    let log = Rc::clone(&columns);
    hooks.observe_at(BLOCK.mlp_output(), move |_, site| {
        log.borrow_mut()
            .push((site.columns.start, site.columns.end));
    });
    hooks
        .run_passes(catalog(), SequencePlan::new(3), |hooks| {
            hooks.with_layers(idle(), |hooks| hooks.skip_columns(2))?;
            hooks.with_layers(group(vec![identity(0)]), |hooks| {
                let layout = || Ok(PassLayout::dense(1, &[0]));
                hooks.run_pass(catalog, layout, |hooks| block(ones([1, 1, 2]), hooks))
            })
        })
        .unwrap();
    assert_eq!(*columns.borrow(), [(2, 3)]);
}
