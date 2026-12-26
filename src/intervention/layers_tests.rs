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
use crate::intervention::{KeyAxis, PassLayout, SequencePlan};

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
    listing(layer, place, vec![latents(layer).info()], compute)
}

/// Binds `compute`, which emits `points`, to the address `layer` at `place`.
fn listing<F>(layer: Layer, place: Place, points: Vec<PointInfo>, compute: F) -> LayerSlot<Cpu>
where
    F: FnMut(Tensor<Cpu, 3>, &mut LayerStep<'_, '_, Cpu>) -> Result<Tensor<Cpu, 3>> + 'static,
{
    LayerSlot::new(
        AddedLayer {
            layer,
            place,
            hides_pattern: false,
        },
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

/// Describes the tokens of a stack that the model numbers itself; `mask` marks the real ones.
fn text(mask: Option<Tensor<Cpu, 2, Bool>>) -> StackTokens<Cpu> {
    StackTokens::Input {
        mask: mask.map(TokenMask::new),
        positions: None,
    }
}

/// Describes a call of a decoder over `tokens`.
fn decoder(tokens: StackTokens<Cpu>) -> CallTokens<Cpu> {
    CallTokens {
        encoder: text(None),
        decoder: tokens,
    }
}

/// Describes a call without padding.
fn unpadded() -> CallTokens<Cpu> {
    decoder(text(None))
}

/// Describes a call whose decoder tokens are `valid`.
fn padded(valid: Tensor<Cpu, 2, Bool>) -> CallTokens<Cpu> {
    decoder(text(Some(valid)))
}

/// Describes a call whose caller numbered the `[2, C]` tokens itself.
fn numbered<const C: usize>(valid: Option<[[bool; C]; 2]>, ids: [[i64; C]; 2]) -> CallTokens<Cpu> {
    let device = Default::default();
    decoder(StackTokens::Input {
        mask: valid.map(|valid| TokenMask::new(Tensor::from_data(valid, &device))),
        positions: Some(Tensor::from_data(ids, &device)),
    })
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
    counted_block(hidden, hooks, &Cell::new(0))
}

/// Evaluates [`block`] and counts in `calls` how often its feed-forward runs.
fn counted_block(
    hidden: Tensor<Cpu, 3>,
    hooks: &mut Hooks<'_, Cpu>,
    calls: &Cell<usize>,
) -> Result<Tensor<Cpu, 3>> {
    let hidden = hooks.apply(BLOCK.residual_pre(), hidden)?;
    let output = hooks.around(BLOCK.block(), hidden, |hidden, hooks| {
        let input = hooks.apply(BLOCK.mlp_input(), hidden.clone())?;
        let output = hooks.around(BLOCK.mlp(), input, |input, _| {
            calls.set(calls.get() + 1);
            Ok(input * 2.0)
        })?;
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

/// The model's own part runs once in a wrapper, and not at all when a layer replaces it.
#[test]
fn a_replaced_computation_is_never_called() {
    let calls = Cell::new(0);
    let count = |layers: Vec<LayerSlot<Cpu>>| {
        calls.set(0);
        let result = Hooks::new().with_layers(group(layers), |hooks| {
            hooks.run(catalog(), |hooks| {
                counted_block(ones([1, 1, 2]), hooks, &calls)
            })
        });
        (read(result.unwrap()), calls.get())
    };
    let replacing = |component| {
        slot(added(0), Place::Replacing(component), |hidden, _| {
            Ok(hidden * 5.0)
        })
    };
    let wrapping = |index, component| {
        slot(added(index), Place::Wrapping(component), |hidden, step| {
            step.original(hidden)
        })
    };
    // One plus twice one; the feed-forward or the whole block gives five times one instead.
    assert_eq!(count(vec![identity(0)]), (vec![3.0; 2], 1));
    assert_eq!(count(vec![wrapping(0, BLOCK.mlp())]), (vec![3.0; 2], 1));
    assert_eq!(count(vec![replacing(BLOCK.mlp())]), (vec![6.0; 2], 0));
    assert_eq!(count(vec![replacing(BLOCK.block())]), (vec![5.0; 2], 0));
    let both = vec![replacing(BLOCK.mlp()), wrapping(1, BLOCK.mlp())];
    assert_eq!(count(both), (vec![6.0; 2], 0));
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

/// A point keeps the invariant that the model promises for it after every layer, as after an edit.
#[test]
fn a_layer_keeps_the_invariant_of_its_point() {
    let point = BLOCK.mlp_output();
    let shifting = |index, by: f32| {
        slot(added(index), after(BLOCK.mlp_output()), move |hidden, _| {
            Ok(hidden + by)
        })
    };
    let layers = group(vec![shifting(0, -3.0), shifting(1, 2.0)]);
    let output = Hooks::new().with_layers(layers, |hooks| {
        hooks.run(catalog(), |hooks| {
            let rectified = |states: Tensor<Cpu, 3>| Ok(states.clamp_min(0.0));
            hooks.apply_constrained(point, ones([1, 1, 2]), rectified)
        })
    });
    // One less three is rectified to zero before the second layer adds two.
    assert_eq!(read(output.unwrap()), [2.0; 2]);
}

// Tokens.

/// What a layer learned about the tokens of a pass.
#[derive(Debug, PartialEq)]
struct Told {
    /// The place of every token in its row.
    places: Vec<i64>,
    /// The position of every token for the model.
    positions: Vec<i64>,
    /// Which slots hold a token.
    valid: Option<Vec<bool>>,
    /// How many positions the pass evaluates.
    extent: usize,
}

/// What a layer learns when the model numbers the tokens by their places.
fn told<const S: usize>(places: [i64; S], valid: Option<[bool; S]>, extent: usize) -> Told {
    Told {
        places: places.to_vec(),
        positions: places.to_vec(),
        valid: valid.map(|valid| valid.to_vec()),
        extent,
    }
}

/// Runs one pass and returns what a layer saw of its tokens.
fn tokens_in(
    tokens: CallTokens<Cpu>,
    pass: impl FnOnce(&mut Hooks<'_, Cpu>) -> Result<Tensor<Cpu, 3>>,
) -> Told {
    let integers = |tensor: Tensor<Cpu, 2, Int>| {
        let values = tensor.into_data().convert::<i64>();
        values.to_vec::<i64>().unwrap()
    };
    let seen = Rc::new(Cell::new(None));
    let log = Rc::clone(&seen);
    let layer = slot(added(0), after(BLOCK.mlp_output()), move |hidden, step| {
        let context = step.context()?;
        let positions = integers(step.position_ids());
        let same = integers(context.positions);
        assert_eq!(same, positions, "the context carries the same positions");
        let valid = step.valid().cloned().map(flags);
        let same = context.token_mask.map(|mask| flags(mask.into_tensor()));
        assert_eq!(same, valid, "the context carries the same mask");
        log.set(Some(Told {
            places: integers(step.positions()),
            positions,
            valid,
            extent: context.evaluated_context,
        }));
        Ok(hidden)
    });
    let layers = LayerGroup::new(vec![layer], tokens, false);
    Hooks::new().with_layers(layers, pass).unwrap();
    seen.take().expect("the layer ran")
}

/// Runs the block over two rows of three tokens without a cache.
fn stateless(hooks: &mut Hooks<'_, Cpu>) -> Result<Tensor<Cpu, 3>> {
    hooks.run(catalog(), |hooks| block(ones([2, 3, 2]), hooks))
}

/// Runs the block as a cached pass over two rows of `slots` slots.
fn cached(
    layout: PassLayout<Cpu>,
    slots: usize,
) -> impl FnOnce(&mut Hooks<'_, Cpu>) -> Result<Tensor<Cpu, 3>> {
    move |hooks| {
        let hidden = ones([2, slots, 2]);
        hooks.run_pass(catalog, || Ok(layout), |hooks| block(hidden, hooks))
    }
}

/// A chunk of three columns whose first row has tokens in the last two and whose second has one in the first.
fn compacted_chunk() -> PassLayout<Cpu> {
    let slots = vec![Some(1), Some(2), Some(0), None];
    PassLayout::compacted(3, slots, &[2, 5], &Default::default()).unwrap()
}

/// Without a cache a row's tokens count from zero, and its padding reads zero.
#[test]
fn positions_of_a_stateless_pass_skip_padding() {
    let all = told([0, 1, 2, 0, 1, 2], None, 3);
    assert_eq!(tokens_in(unpadded(), stateless), all);
    let mask = [[false, false, true], [true, false, true]];
    let flat = [false, false, true, true, false, true];
    let some = told([0, 0, 0, 0, 0, 1], Some(flat), 2);
    assert_eq!(tokens_in(padded(valid(mask)), stateless), some);
    // Padding has position zero, so that even a text without a token evaluates one position.
    let none = told([0; 6], Some([false; 6]), 1);
    assert_eq!(tokens_in(padded(valid([[false; 3]; 2])), stateless), none);
}

/// A cached pass continues every row where it ended, whatever padding the caller declared.
#[test]
fn positions_of_a_cached_pass_continue_each_row() {
    let dense = cached(PassLayout::dense(2, &[4, 1]), 2);
    let all = told([4, 5, 1, 2], None, 6);
    assert_eq!(tokens_in(unpadded(), dense), all, "no padding");
    let some = told([2, 3, 5, 0], Some([true, true, true, false]), 6);
    let chunk = cached(compacted_chunk(), 2);
    assert_eq!(tokens_in(unpadded(), chunk), some, "a compacted chunk");
    // The longest row has finished. One past its end would lie outside the context,
    // which spans the tokens of the pass, as it does for the models.
    let finished = PassLayout::masked(&[false, true], &[7, 2], &Default::default()).unwrap();
    let last = told([0, 2], Some([false, true]), 3);
    assert_eq!(
        tokens_in(unpadded(), cached(finished, 1)),
        last,
        "a finished row"
    );
}

/// The caller's own numbers reach a layer with every token, wherever a pass puts it.
#[test]
fn positions_of_the_caller_reach_a_layer() {
    // Without a cache. Padding reads zero, but the model evaluates its positions too.
    let mask = [[false, false, true], [true, false, true]];
    let tokens = numbered(Some(mask), [[90, 91, 5], [7, 92, 40]]);
    let expected = Told {
        positions: vec![0, 0, 5, 7, 0, 40],
        ..told(
            [0, 0, 0, 0, 0, 1],
            Some([false, false, true, true, false, true]),
            93,
        )
    };
    assert_eq!(tokens_in(tokens, stateless), expected);

    // In cached passes, whose extent covers the new tokens only.
    let dense = cached(PassLayout::dense(2, &[4, 1]), 2);
    let expected = Told {
        positions: vec![10, 11, 3, 4],
        ..told([4, 5, 1, 2], None, 12)
    };
    let tokens = numbered(None, [[10, 11], [3, 4]]);
    assert_eq!(tokens_in(tokens, dense), expected, "no padding");
    let expected = Told {
        positions: vec![10, 11, 3, 0],
        ..told([2, 3, 5, 0], Some([true, true, true, false]), 12)
    };
    let tokens = numbered(None, [[99, 10, 11], [3, 98, 97]]);
    let chunk = cached(compacted_chunk(), 2);
    assert_eq!(tokens_in(tokens, chunk), expected, "a compacted chunk");
    let masked = PassLayout::masked(&[false, true], &[7, 2], &Default::default()).unwrap();
    let expected = Told {
        positions: vec![0, 30],
        ..told([0, 2], Some([false, true]), 31)
    };
    let tokens = numbered(None, [[99], [30]]);
    let finished = cached(masked, 1);
    assert_eq!(tokens_in(tokens, finished), expected, "a finished row");

    // Numbers of other tokens are an error rather than a wrong position.
    let layer = identity(0);
    let layers = LayerGroup::new(vec![layer], numbered(None, [[1, 2], [3, 4]]), false);
    let error = message(Hooks::new().with_layers(layers, stateless));
    assert!(error.contains("one state per token"), "{error}");
}

/// A stage hands the caller's attention policies to the layers in it.
#[test]
fn policies_of_a_stage_reach_a_layer() {
    /// Returns the biases of the policies that a layer at `place` finds for its self-attention
    /// and for its cross-attention, if any.
    fn biases_at(place: Place, context: ExecutionContext<Cpu>) -> [Option<f32>; 2] {
        let seen = Rc::new(Cell::new([None; 2]));
        let log = Rc::clone(&seen);
        let layer = slot(added(0), place, move |hidden, step| {
            let bias = |policy: AttentionPolicy<Cpu>| policy.bias.map(Tensor::into_scalar);
            let context = step.context()?;
            assert_eq!(context.evaluated_context, 9, "the stage's own");
            let policy = context.attention_for(step.layer(), true);
            assert_eq!(policy.causal, policy.bias.is_none());
            let own = bias(policy);
            assert_eq!(step.attention_policy().and_then(bias), own);
            log.set([own, bias(context.cross_attention_for(step.layer()))]);
            Ok(hidden)
        });
        let tokens = decoder(StackTokens::Stage(Box::new(context)));
        run(
            LayerGroup::new(vec![layer], tokens, true),
            ones([1, 3, 1]),
            &mut Hooks::new(),
        )
        .unwrap();
        seen.take()
    }
    let policy = |bias: f32| {
        let bias = Tensor::full([1, 1, 1, 1], bias, &Default::default());
        AttentionPolicy::bidirectional().with_bias(bias)
    };
    let stage = || {
        let positions = Tensor::from_data([[3, 8, 4]], &Default::default());
        ExecutionContext::new(positions, None).unwrap()
    };
    let replaced = || Place::Replacing(BLOCK.mlp());
    let inserted = || after(BLOCK.mlp_input());
    // Without a policy both keep the default. One of the pass holds for both.
    let of_pass = || {
        let context = stage().with_attention(policy(1.0));
        context.with_cross_attention(policy(4.0))
    };
    for place in [replaced(), inserted()] {
        assert_eq!(biases_at(place.clone(), stage()), [None, None]);
        assert_eq!(biases_at(place, of_pass()), [Some(1.0), Some(4.0)]);
    }
    // One of the block holds for a layer that computes a part of the block.
    let of_block = || {
        let context = of_pass().with_layer_attention(BLOCK, policy(2.0));
        context.with_layer_cross_attention(BLOCK, policy(5.0))
    };
    assert_eq!(biases_at(replaced(), of_block()), [Some(2.0), Some(5.0)]);
    assert_eq!(biases_at(inserted(), of_block()), [Some(1.0), Some(4.0)]);
    // One of the layer's own address comes before both.
    let of_layer = || {
        let context = of_block().with_layer_attention(added(0), policy(3.0));
        context.with_layer_cross_attention(added(0), policy(6.0))
    };
    for place in [replaced(), inserted()] {
        assert_eq!(biases_at(place, of_layer()), [Some(3.0), Some(6.0)]);
    }
}

/// Layers of an encoder and a decoder each see the tokens of their own stack.
///
/// The layout of a cached pass describes the decoder's tokens, so it says nothing to a
/// layer of the encoder.
#[test]
fn layers_see_the_tokens_of_their_stack() {
    for cached in [false, true] {
        let tokens = CallTokens {
            encoder: text(Some(valid([[true, false, false]]))),
            decoder: text(Some(valid([[false, true]]))),
        };
        let encoder = Layer::encoder(0);
        let seen = Rc::new(RefCell::new(Vec::new()));
        let log = |layer: Layer, place: Place| {
            let seen = Rc::clone(&seen);
            slot(layer, place, move |hidden, step| {
                seen.borrow_mut().push(flags(step.valid().unwrap().clone()));
                Ok(hidden)
            })
        };
        let layers = vec![
            log(Stack::Encoder.added(0), after(encoder.mlp_output())),
            log(added(1), after(BLOCK.mlp_output())),
        ];
        let points = || vec![encoder.mlp_output().info(), BLOCK.mlp_output().info()];
        let pass = |hooks: &mut Hooks<'_, Cpu>| {
            hooks.apply(encoder.mlp_output(), ones([1, 3, 2]))?;
            hooks.apply(BLOCK.mlp_output(), ones([1, 2, 2]))
        };
        let mut hooks = Hooks::<Cpu>::new();
        let source = hooks.capture(Stack::Encoder.added(0).output());
        hooks
            .with_layers(LayerGroup::new(layers, tokens, false), |hooks| {
                if cached {
                    let layout = PassLayout::masked(&[false, true], &[4], &Default::default());
                    hooks.run_pass(points, || layout, pass)
                } else {
                    hooks.run(points(), pass)
                }
            })
            .unwrap();
        let texts = [vec![true, false, false], vec![false, true]];
        assert_eq!(*seen.borrow(), texts, "cached: {cached}");
        let source = read(hooks.get(&source).unwrap());
        assert_eq!(source, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    }
}

/// A wrapped computation reads zero at padding, whatever its wrapper hands on there.
///
/// An attention gives padding the weight zero, which hides no undefined state: `0 · NaN`
/// is NaN.
#[test]
fn a_wrapped_computation_reads_zero_at_padding() {
    let wrapper = slot(added(0), Place::Wrapping(BLOCK.mlp()), |hidden, step| {
        // A state of zero divided by itself is NaN.
        step.original(hidden.clone() / hidden)
    });
    let tokens = padded(valid([[false, true, true]]));
    let layers = LayerGroup::new(vec![wrapper], tokens, false);
    let hidden = Tensor::from_data([[[0.0], [2.0], [4.0]]], &Default::default());
    let seen = RefCell::new(Vec::new());
    let output = Hooks::new().with_layers(layers, |hooks| {
        hooks.run(catalog(), |hooks| {
            hooks.around(BLOCK.mlp(), hidden, |input, _| {
                *seen.borrow_mut() = read(input.clone());
                Ok(input * 2.0)
            })
        })
    });
    assert_eq!(*seen.borrow(), [0.0, 1.0, 1.0]);
    assert_eq!(read(output.unwrap()), [0.0, 2.0, 2.0]);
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

/// Lists a point of every shape that attention and measurements have, over a text of three tokens.
fn points_of_every_kind(layer: Layer) -> Vec<(PointInfo, Vec<usize>)> {
    use Axis::{Batch, Channel, Head, Key, Token};
    let own = layer.self_attention();
    vec![
        (latents(layer).info(), vec![2, 3, 2]),
        (layer.point("norm", [Batch, Token]).info(), vec![2, 3]),
        (
            layer.point("heads", [Batch, Head, Token]).info(),
            vec![2, 4, 3],
        ),
        (
            layer.point("memory", [Batch, Key, Channel]).info(),
            vec![2, 3, 2],
        ),
        (own.query().info(), vec![2, 4, 3, 2]),
        (own.key().info(), vec![2, 1, 3, 2]),
        (own.value().info(), vec![2, 1, 3, 2]),
        (own.scores().info(), vec![2, 4, 3, 3]),
        (own.pattern().info(), vec![2, 4, 3, 3]),
        (own.head_context().info(), vec![2, 4, 3, 2]),
        // Its keys are the five tokens of another text.
        (layer.cross_attention().pattern().info(), vec![2, 4, 3, 5]),
        (layer.point("total", [Batch, Channel]).info(), vec![2, 7]),
    ]
}

/// Returns a point's activation of `value` at real tokens and zero elsewhere, with its shape.
///
/// `valid` marks the real tokens of the layer's text. A cached pass addresses keys by
/// their position in the row, so that row `b` has `tokens[b]` real ones in front.
fn at_real_tokens(
    (point, shape): &(PointInfo, Vec<usize>),
    valid: [[bool; 3]; 2],
    cached: bool,
    value: f32,
) -> (Vec<usize>, Vec<f32>) {
    let tokens = valid.map(|row| row.iter().filter(|&&real| real).count());
    let own_keys = !point.name.contains("cross_attention");
    let mut shape = shape.clone();
    for (axis, extent) in point.axes.iter().zip(&mut shape) {
        if cached && own_keys && *axis == Axis::Key {
            *extent = tokens[0].max(tokens[1]);
        }
    }
    let entry = |entry: usize| {
        let mut rest = entry;
        let mut index = vec![0; shape.len()];
        for (dimension, extent) in shape.iter().enumerate().rev() {
            index[dimension] = rest % extent;
            rest /= extent;
        }
        let row = index[0];
        let real = point
            .axes
            .iter()
            .zip(&index)
            .all(|(axis, &index)| match axis {
                Axis::Token | Axis::Query => valid[row][index],
                Axis::Key if !own_keys => true,
                Axis::Key if cached => index < tokens[row],
                Axis::Key => valid[row][index],
                _ => true,
            });
        if real { value } else { 0.0 }
    };
    let entries = (0..shape.iter().product()).map(entry).collect();
    (shape, entries)
}

/// Runs a function of a point and its shape at the point's rank, which varies at run time.
macro_rules! at_rank {
    ($point:expr, $function:ident($($argument:expr),*)) => {
        match $point.axes.len() {
            2 => $function::<2>($($argument),*),
            3 => $function::<3>($($argument),*),
            _ => $function::<4>($($argument),*),
        }
    };
}

/// Emits ones at a point.
fn emit_ones<const D: usize>(
    hooks: &mut Hooks<'_, Cpu>,
    point: &PointInfo,
    shape: &[usize],
) -> Result<()> {
    let shape: [usize; D] = shape.try_into().unwrap();
    let ones = Tensor::<Cpu, D>::ones(shape, &Default::default());
    hooks.apply(Point::try_from(point.clone())?, ones).map(drop)
}

/// Registers an edit that adds one to every entry of a point.
fn add_one<const D: usize>(hooks: &mut Hooks<'_, Cpu>, point: &PointInfo) {
    let point = Point::<D>::try_from(point.clone()).unwrap();
    hooks.edit(point, |values| values + 1.0);
}

/// Whatever a layer emits reads zero at padding, and edits cannot change that.
///
/// The layer emits every point through the hooks that it would hand to a shared
/// operation, which knows nothing about padding.
#[test]
fn every_point_of_a_layer_is_zero_at_padding() {
    let real = [[true, false, true], [false, true, false]];
    let points = points_of_every_kind(added(0));
    for cached in [false, true] {
        let emitted = points.clone();
        let layer = listing(
            added(0),
            after(BLOCK.mlp_output()),
            points.iter().map(|(point, _)| point.clone()).collect(),
            move |hidden, step| {
                let keys = KeyAxis::stored(step.positions(), step.valid().cloned());
                step.hooks().with_keys(
                    || Ok(keys),
                    |hooks| {
                        emitted.iter().try_for_each(|(point, shape)| {
                            at_rank!(point, emit_ones(hooks, point, shape))
                        })
                    },
                )?;
                Ok(hidden)
            },
        );
        let mut hooks = Hooks::new();
        let mut captures = Vec::new();
        for (point, _) in &points {
            let before = hooks.capture_dynamic(point.clone());
            at_rank!(point, add_one(&mut hooks, point));
            captures.push([before, hooks.capture_dynamic(point.clone())]);
        }
        let hidden = ones([2, 3, 2]);
        if cached {
            let layout = PassLayout::masked(&real.concat(), &[0, 0], &Default::default());
            hooks
                .with_layers(group(vec![layer]), |hooks| {
                    hooks.run_pass(catalog, || layout, |hooks| block(hidden, hooks))
                })
                .unwrap();
        } else {
            let layers = LayerGroup::new(vec![layer], padded(valid(real)), false);
            run(layers, hidden, &mut hooks).unwrap();
        }
        for (point, captures) in points.iter().zip(&captures) {
            for (capture, value) in captures.iter().zip([1.0, 2.0]) {
                let activation = hooks.get_dynamic(capture).unwrap();
                let (shape, expected) = at_real_tokens(point, real, cached, value);
                let name = &point.0.name;
                assert_eq!(activation.shape, shape, "{name}, cached: {cached}");
                assert_eq!(
                    read(activation.values),
                    expected,
                    "{name}, cached: {cached}"
                );
            }
        }
    }
}

/// A layer of an encoder emits points over the encoder's text, whatever their axes.
#[test]
fn points_of_an_encoder_layer_follow_the_encoder_text() {
    let encoder = Layer::encoder(0);
    let address = Stack::Encoder.added(0);
    let pattern = address.self_attention().pattern();
    let emitted = pattern.clone();
    let layer = listing(
        address,
        after(encoder.mlp_output()),
        vec![pattern.info()],
        move |hidden, step| {
            step.apply(
                emitted.clone(),
                Tensor::ones([1, 1, 2, 2], &Default::default()),
            )?;
            Ok(hidden)
        },
    );
    let tokens = CallTokens {
        encoder: text(Some(valid([[true, false]]))),
        decoder: text(Some(valid([[false, true, true]]))),
    };
    let mut hooks = Hooks::new();
    let seen = hooks.capture(pattern);
    let points = vec![encoder.mlp_output().info()];
    hooks
        .with_layers(LayerGroup::new(vec![layer], tokens, false), |hooks| {
            hooks.run(points, |hooks| {
                hooks.apply(encoder.mlp_output(), ones([1, 2, 2]))
            })
        })
        .unwrap();
    assert_eq!(read(hooks.get(&seen).unwrap()), [1.0, 0.0, 0.0, 0.0]);
}

/// An attention inside a layer gives back the keys of the attention around it.
#[test]
fn keys_return_after_an_attention_in_a_layer() {
    let [around, inside] = [BLOCK, added(0)].map(|layer| layer.self_attention().pattern());
    let keys = |positions: Vec<i64>| {
        let positions = Tensor::<Cpu, 1, Int>::from_data(&positions[..], &Default::default());
        KeyAxis::stored(positions.unsqueeze(), None)
    };
    let emitted = inside.clone();
    let layer = listing(
        added(0),
        after(BLOCK.mlp_output()),
        vec![inside.info()],
        move |hidden, step| {
            let pattern = Tensor::ones([1, 1, 1, 1], &Default::default());
            step.hooks().with_keys(
                || Ok(keys(vec![2])),
                |hooks| hooks.apply(emitted.clone(), pattern),
            )?;
            Ok(hidden)
        },
    );
    let mut hooks = Hooks::new();
    let captures = [&around, &inside].map(|point| hooks.capture(point.clone()));
    let points = || vec![BLOCK.mlp_output().info(), around.info()];
    // The third token of a row reads a ring that holds its key before the two older ones.
    let layout = || Ok(PassLayout::dense(1, &[2]));
    hooks
        .with_layers(group(vec![layer]), |hooks| {
            hooks.run_pass(points, layout, |hooks| {
                hooks.with_keys(
                    || Ok(keys(vec![2, 0, 1])),
                    |hooks| {
                        hooks.apply(BLOCK.mlp_output(), ones([1, 1, 2]))?;
                        let pattern = [[[[0.5, 0.125, 0.375]]]];
                        let pattern = Tensor::from_data(pattern, &Default::default());
                        hooks.apply(around.clone(), pattern)
                    },
                )
            })
        })
        .unwrap();
    let [around, inside] = captures.map(|capture| read(hooks.get(&capture).unwrap()));
    assert_eq!(around, [0.125, 0.375, 0.5]);
    assert_eq!(inside, [0.0, 0.0, 1.0]);
}

/// A layer that emits a point without listing it hears of that, also when nobody reads the point.
#[test]
fn a_layer_lists_the_points_that_it_emits() {
    let address = added(0);
    let points = [
        address.point("size", [Axis::Batch, Axis::Token, Axis::Channel]),
        // The right name over other axes.
        address.point("latents", [Axis::Batch, Axis::Head, Axis::Channel]),
    ];
    let fail = |point: &Point<3>, only_shows: bool| {
        let point = point.clone();
        let layer = slot(address, after(BLOCK.mlp_output()), move |hidden, step| {
            if only_shows {
                step.observe(point.clone(), hidden.clone())?;
                Ok(hidden)
            } else {
                step.apply(point.clone(), hidden)
            }
        });
        message(run(group(vec![layer]), ones([1, 2, 1]), &mut Hooks::new()))
    };
    for only_shows in [false, true] {
        for point in &points {
            let error = fail(point, only_shows);
            for part in [
                &point.info().name,
                "decoder.added.0 does not list",
                "`activation_points`",
            ] {
                assert!(error.contains(part), "{error}");
            }
        }
        let error = fail(&address.output(), only_shows);
        assert!(error.contains("emits this point itself"), "{error}");
    }
}

/// A value that a layer only measures can be read at real tokens, but nothing can change it.
#[test]
fn a_measurement_takes_no_edits() {
    let address = added(0);
    let measuring = || {
        slot(address, after(BLOCK.mlp_output()), |hidden, step| {
            step.observe(latents(step.layer()), hidden.clone() + 1.0)?;
            Ok(hidden)
        })
    };
    let pass = |layers: Vec<LayerSlot<Cpu>>, hooks: &mut Hooks<'_, Cpu>| {
        let tokens = padded(valid([[false, true]]));
        run(
            LayerGroup::new(layers, tokens, false),
            ones([1, 2, 1]),
            hooks,
        )
    };
    let plain = read(pass(vec![measuring()], &mut Hooks::new()).unwrap());

    let observed = RefCell::new(Vec::new());
    let mut hooks = Hooks::new();
    let captured = hooks.capture(latents(address));
    hooks.observe(latents(address), |values| {
        observed.borrow_mut().push(read(values));
    });
    let output = pass(vec![measuring()], &mut hooks).unwrap();
    assert_eq!(read(output), plain);
    let captured = read(hooks.get(&captured).unwrap());
    drop(hooks);
    assert_eq!(captured, [0.0, 3.0]);
    assert_eq!(observed.into_inner(), [[0.0, 3.0]]);

    let mut hooks = Hooks::new();
    hooks.edit(latents(address), |values| values);
    let edited = message(pass(vec![measuring()], &mut hooks));
    // A layer behind the point would change nothing either.
    let behind = slot(added(1), after(latents(address)), |hidden, _| Ok(hidden));
    let followed = message(pass(vec![measuring(), behind], &mut Hooks::new()));
    for error in [edited, followed] {
        for part in ["decoder.added.0.latents", "only measures"] {
            assert!(error.contains(part), "{error}");
        }
    }
}

/// The masks of a layer's points hold only while it runs, and only for points that are read.
#[test]
fn masks_leave_with_their_layer() {
    for fails in [false, true] {
        let layer = || {
            slot(added(0), after(BLOCK.mlp_output()), move |hidden, step| {
                // Without an action the point keeps what the layer computed at padding.
                let latent = step.apply(latents(step.layer()), hidden.clone())?;
                assert_eq!(read(latent), [2.0, 2.0]);
                if fails {
                    return Err(Error::Generation("no result".into()));
                }
                Ok(hidden)
            })
        };
        let tokens = || padded(valid([[false, true]]));
        let layers = LayerGroup::new(vec![layer()], tokens(), false);
        let result = run(layers, ones([1, 2, 1]), &mut Hooks::new());
        assert_eq!(result.is_err(), fails);

        let layer = slot(added(0), after(BLOCK.mlp_output()), move |hidden, step| {
            let latent = step.apply(latents(step.layer()), hidden.clone())?;
            assert_eq!(read(latent), [0.0, 2.0]);
            if fails {
                return Err(Error::Generation("no result".into()));
            }
            Ok(hidden)
        });
        let mut hooks = Hooks::new();
        hooks.capture(latents(added(0)));
        let layers = LayerGroup::new(vec![layer], tokens(), false);
        hooks
            .with_layers(layers, |hooks| {
                hooks.run(catalog(), |hooks| {
                    let result = block(ones([1, 2, 1]), hooks);
                    assert_eq!(result.is_err(), fails);
                    assert!(hooks.validity.is_empty());
                    Ok(())
                })
            })
            .unwrap();
    }
}

/// Padding needs the batch first and one entry per token of the pass.
#[test]
fn padding_of_an_unusual_point_is_an_error_only_when_it_is_read() {
    use Axis::{Batch, Channel, Token};
    let swapped = added(0).point("swapped", [Token, Batch, Channel]);
    let short = added(0).point("short", [Batch, Token, Channel]);
    for (point, shape, reason) in [
        (swapped, [2, 1, 3], "the tokens of the batch"),
        (short, [1, 1, 3], "broadcastable"),
    ] {
        let layers = |tokens| {
            let emitted = point.clone();
            let layer = listing(
                added(0),
                after(BLOCK.mlp_output()),
                vec![point.info()],
                move |hidden, step| {
                    step.apply(emitted.clone(), ones(shape))?;
                    Ok(hidden)
                },
            );
            LayerGroup::new(vec![layer], tokens, false)
        };
        let mask = || padded(valid([[false, true]]));
        let hidden = || ones([1, 2, 1]);
        run(layers(mask()), hidden(), &mut Hooks::new()).unwrap();
        let mut hooks = Hooks::new();
        let capture = hooks.capture(point.clone());
        run(layers(unpadded()), hidden(), &mut hooks).unwrap();
        assert_eq!(hooks.get(&capture).unwrap().dims(), shape);
        let refused = message(run(layers(mask()), hidden(), &mut hooks));
        assert!(refused.contains(reason), "{refused}");
        assert!(refused.contains(&point.info().name), "{refused}");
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

/// A layer that drops an error and returns a result fails the pass with the error's words.
#[test]
fn a_layer_cannot_hide_an_error() {
    /// Runs the block, whose feed-forward cannot be computed, with `layer` in place.
    fn run_broken(layer: LayerSlot<Cpu>, hooks: &mut Hooks<'_, Cpu>) -> Result<Tensor<Cpu, 3>> {
        hooks.with_layers(group(vec![layer]), |hooks| {
            hooks.run(catalog(), |hooks| {
                let input = hooks.apply(BLOCK.mlp_input(), ones([1, 2, 1]))?;
                let output = hooks.around(BLOCK.mlp(), input, |_, _| {
                    Err(Error::Cache("the ring is torn".into()))
                })?;
                hooks.apply(BLOCK.mlp_output(), output)
            })
        })
    }
    let wrapper = slot(added(0), Place::Wrapping(BLOCK.mlp()), |hidden, step| {
        let output = step.original(hidden.clone());
        assert!(output.is_err());
        // The second error does not replace the first one.
        assert!(step.original(hidden.clone()).is_err());
        Ok(output.unwrap_or(hidden))
    });
    let failed = run_broken(wrapper, &mut Hooks::new());
    assert!(matches!(&failed, Err(Error::Intervention { .. })));
    let error = message(failed);
    for part in [
        "decoder.added.0",
        "went on after an error",
        "the ring is torn",
    ] {
        assert!(error.contains(part), "{error}");
    }

    // An error of an action at one of the layer's points is not lost either.
    let emits = slot(added(0), after(BLOCK.mlp_input()), |hidden, step| {
        let latent = step.apply(latents(step.layer()), hidden.clone());
        Ok(latent.unwrap_or(hidden))
    });
    let mut hooks = Hooks::new();
    hooks.try_edit(latents(added(0)), |_| {
        Err(Error::Generation("no such feature".into()))
    });
    let error = message(run(group(vec![emits]), ones([1, 2, 1]), &mut hooks));
    assert!(error.contains("no such feature"), "{error}");
    // The next pass starts without it.
    let steady = slot(added(0), after(BLOCK.mlp_input()), |hidden, _| Ok(hidden));
    assert!(run(group(vec![steady]), ones([1, 2, 1]), &mut Hooks::new()).is_ok());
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
    // A cached pass says itself how many rows and tokens it has.
    for shape in [[2, 1, 2], [1, 2, 2]] {
        let layout = || Ok(PassLayout::dense(2, &[0, 0]));
        let result = Hooks::new().with_layers(group(vec![identity(0)]), |hooks| {
            hooks.run_pass(catalog, layout, |hooks| block(ones(shape), hooks))
        });
        let error = message(result);
        assert!(error.contains("one state per token"), "{error}");
    }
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
    // They count for the layers alone too, where no action would notice.
    let beyond = Hooks::new().run_passes(catalog(), SequencePlan::new(3), |hooks| {
        hooks.with_layers(idle(), |hooks| hooks.skip_columns(4))
    });
    let error = message(beyond);
    assert!(error.contains("exceeds the planned 3"), "{error}");
}
