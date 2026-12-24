//! Reads and writes of single, summed, normalized, and per-head sites in a hook scope.

use super::*;
use crate::dictionary::test_support::{Cpu, assert_close, matrix, tensor, values};

/// Layer whose points the tests emit.
const LAYER: Layer = Layer::decoder(1);

/// Seeded `[1, 3, 4]` activation.
fn activation(seed: u64) -> Tensor<Cpu, 3> {
    tensor(&matrix(seed, 3, 4).concat(), [1, 3, 4], DType::F32)
}

/// Emits a block's input and attention output, returning both after the hooks ran.
fn emit(
    hooks: &mut Hooks<'_, Cpu>,
    before: Tensor<Cpu, 3>,
    attention: Tensor<Cpu, 3>,
) -> Result<(Tensor<Cpu, 3>, Tensor<Cpu, 3>)> {
    let points = vec![LAYER.residual_pre().info(), LAYER.attention_output().info()];
    hooks.run(points, |hooks| {
        let before = hooks.apply(LAYER.residual_pre(), before)?;
        let attention = hooks.apply(LAYER.attention_output(), attention)?;
        Ok((before, attention))
    })
}

/// Emits `[batch, head, token, channel]` head outputs.
fn emit_heads<B: Backend>(hooks: &mut Hooks<'_, B>, heads: Tensor<B, 4>) -> Result<Tensor<B, 4>> {
    let point = LAYER.self_attention().head_context();
    hooks.run(vec![point.info()], |hooks| hooks.apply(point, heads))
}

/// A single point is captured and replaced as it is, in registration order.
#[test]
fn single_points_pass_through() {
    let site = ActivationSite::from(LAYER.attention_output());
    assert_eq!(site.points(), [LAYER.attention_output().info()]);
    let mut hooks = Hooks::new();
    let before = site.capture(&mut hooks);
    site.try_edit(&mut hooks, |x| Ok(x * 2.0)).unwrap();
    let after = site.capture(&mut hooks);
    let source = activation(1);
    let (_, written) = emit(&mut hooks, activation(2), source.clone()).unwrap();
    assert_eq!(values(before.get(&hooks).unwrap()), values(source.clone()));
    let doubled = values(source * 2.0);
    assert_eq!(values(after.get(&hooks).unwrap()), doubled);
    assert_eq!(values(written), doubled);
}

/// A summed site reads the sum and writes the difference to its last term, on every run.
#[test]
fn sums_are_written_through_their_last_term() {
    let site = ActivationSite::residual_mid(LAYER);
    assert_eq!(site.points().len(), 2);
    let mut hooks = Hooks::new();
    let captured = site.capture(&mut hooks);
    let target = activation(3);
    let replacement = target.clone();
    site.try_edit(&mut hooks, move |_| Ok(replacement.clone()))
        .unwrap();
    for seed in [4, 6] {
        let (pre, attention) = (activation(seed), activation(seed + 1));
        let expected = pre.clone() + attention.clone();
        let (written_pre, written_attention) = emit(&mut hooks, pre.clone(), attention).unwrap();
        assert_eq!(values(captured.get(&hooks).unwrap()), values(expected));
        assert_eq!(values(written_pre.clone()), values(pre));
        // The model's own addition produces the replacement again.
        assert_close(
            &values(written_pre + written_attention),
            &values(target.clone()),
            1e-6,
        );
    }
}

/// Edits registered on an earlier term are part of the sum that a later action reads.
#[test]
fn sums_see_earlier_edits_of_their_terms() {
    let site = ActivationSite::residual_mid(LAYER);
    let mut hooks = Hooks::new();
    hooks.edit(LAYER.residual_pre(), |x| x * 0.0);
    let seen = Rc::new(RefCell::new(Vec::new()));
    let sink = Rc::clone(&seen);
    site.try_read(&mut hooks, move |x| {
        *sink.borrow_mut() = values(x);
        Ok(())
    });
    let attention = activation(8);
    let (_, unchanged) = emit(&mut hooks, activation(9), attention.clone()).unwrap();
    assert_eq!(*seen.borrow(), values(attention.clone()));
    assert_eq!(values(unchanged), values(attention));
}

/// Terms emitted in another order than declared are an error, not a wrong sum.
#[test]
fn sums_check_the_emission_order() {
    let site = ActivationSite::sum(vec![LAYER.attention_output(), LAYER.residual_pre()]).unwrap();
    let mut hooks = Hooks::new();
    site.try_read(&mut hooks, |_| Ok(()));
    let error = emit(&mut hooks, activation(1), activation(2)).unwrap_err();
    assert!(error.to_string().contains("residual.pre"), "{error}");
    assert!(ActivationSite::sum(Vec::new()).is_err());
}

/// All heads are laid out side by side, and a write returns each to its place.
#[test]
fn heads_are_joined_and_split() {
    let point = LAYER.self_attention().head_context();
    let site = ActivationSite::heads(point);
    // Value 100·batch + 10·head + token + channel/10 identifies every element.
    let element = |batch: usize, head: usize, token: usize, channel: usize| {
        (100 * batch + 10 * head + token) as f64 + channel as f64 / 10.0
    };
    let mut heads = Vec::new();
    let mut joined = Vec::new();
    for batch in 0..2 {
        for head in 0..3 {
            for token in 0..4 {
                heads.extend((0..2).map(|channel| element(batch, head, token, channel)));
            }
        }
        for token in 0..4 {
            for head in 0..3 {
                joined.extend((0..2).map(|channel| element(batch, head, token, channel)));
            }
        }
    }
    let heads = tensor::<Cpu, 4>(&heads, [2, 3, 4, 2], DType::F32);
    let mut hooks = Hooks::new();
    let captured = site.capture(&mut hooks);
    site.try_edit(&mut hooks, |x| Ok(x + 1.0)).unwrap();
    let written = emit_heads(&mut hooks, heads.clone()).unwrap();
    let read = captured.get(&hooks).unwrap();
    assert_eq!(read.dims(), [2, 4, 6]);
    assert_close(&values(read), &joined, 1e-4);
    assert_eq!(values(written), values(heads + 1.0));
}

/// Selecting one head reads and writes only that head.
#[test]
fn one_head_is_isolated() {
    let site = ActivationSite::head(LAYER.self_attention().head_context(), 1);
    let heads = tensor::<Cpu, 4>(&matrix(12, 6, 2).concat(), [1, 3, 2, 2], DType::F32);
    let mut hooks = Hooks::new();
    let captured = site.capture(&mut hooks);
    site.try_edit(&mut hooks, |x| Ok(x * 0.0)).unwrap();
    let written = values(emit_heads(&mut hooks, heads.clone()).unwrap());
    let source = values(heads);
    let read = captured.get(&hooks).unwrap();
    assert_eq!(read.dims(), [1, 2, 2]);
    assert_eq!(values(read), source[4..8]);
    assert_eq!(written[..4], source[..4]);
    assert_eq!(written[4..8], [0.0; 4]);
    assert_eq!(written[8..], source[8..]);
}

/// Reading heads leaves them as they are, and an addition reaches the site's heads only.
#[test]
fn heads_are_read_and_added_to_in_place() {
    let point = LAYER.self_attention().head_context();
    for (site, covered) in [
        (ActivationSite::heads(point.clone()), 0..3),
        (ActivationSite::head(point, 2), 2..3),
    ] {
        let heads = tensor::<Cpu, 4>(&matrix(15, 6, 2).concat(), [1, 3, 2, 2], DType::F32);
        let mut hooks = Hooks::new();
        let captured = site.capture(&mut hooks);
        let seen = Rc::new(RefCell::new(Vec::new()));
        let sink = Rc::clone(&seen);
        site.try_read(&mut hooks, move |activation| {
            *sink.borrow_mut() = values(activation);
            Ok(())
        });
        let unchanged = emit_heads(&mut hooks, heads.clone()).unwrap();
        let source = values(heads.clone());
        assert_eq!(values(unchanged), source);
        assert_eq!(*seen.borrow(), values(captured.get(&hooks).unwrap()));

        // One row per token, with the channels of the covered heads side by side.
        let added = matrix(16, 2, 2 * covered.len());
        let change = tensor(&added.concat(), [1, 2, 2 * covered.len()], DType::F32);
        let mut hooks = Hooks::new();
        site.try_change(&mut hooks, move |_| Ok(Change::Add(change.clone())))
            .unwrap();
        let written = values(emit_heads(&mut hooks, heads).unwrap());
        for (index, (written, source)) in written.into_iter().zip(source).enumerate() {
            let (head, token, channel) = (index / 4, index / 2 % 2, index % 2);
            let expected = if covered.contains(&head) {
                source + added[token][2 * (head - covered.start) + channel]
            } else {
                source
            };
            assert_close(&[written], &[expected], 1e-6);
        }
    }
}

/// A capture with gradients connects a loss on the joined heads to the heads that it covers.
#[cfg(feature = "autodiff")]
#[test]
fn captured_heads_are_differentiable() {
    let point = LAYER.self_attention().head_context();
    for (site, covered) in [
        (ActivationSite::heads(point.clone()), 0..3),
        (ActivationSite::head(point, 1), 1..2),
    ] {
        let source = matrix(17, 6, 2).concat();
        let heads = tensor::<burn::backend::Autodiff<Cpu>, 4>(&source, [1, 3, 2, 2], DType::F32)
            .require_grad();
        let mut hooks = Hooks::new();
        let captured = site.capture_with_grad(&mut hooks);
        emit_heads(&mut hooks, heads.clone()).unwrap();
        let joined = captured.get(&hooks).unwrap();
        let gradients = joined.square().sum().backward();
        // The derivative of a sum of squares is twice the value.
        let expected = source.iter().enumerate().map(|(index, value)| {
            if covered.contains(&(index / 4)) {
                2.0 * value
            } else {
                0.0
            }
        });
        assert_close(
            &values(heads.grad(&gradients).unwrap()),
            &expected.collect::<Vec<_>>(),
            1e-6,
        );
    }
}

/// Weightless normalizations follow their formulas and cannot be written.
#[test]
fn normalized_sites_are_read_only() {
    let epsilon = 0.01;
    let (pre, attention) = (matrix(13, 3, 4), matrix(14, 3, 4));
    let rms = NormalizationSpec::Rms {
        epsilon,
        zero_centered: false,
    };
    let layer = NormalizationSpec::Layer {
        epsilon,
        bias: true,
    };
    for (norm, center) in [(rms, false), (layer, true)] {
        let site = ActivationSite::residual_mid(LAYER)
            .normalized(norm)
            .unwrap();
        assert!(!site.is_writable());
        let mut hooks = Hooks::new();
        let captured = site.capture(&mut hooks);
        let upload = |rows: &Vec<Vec<f64>>| tensor(&rows.concat(), [1, 3, 4], DType::F32);
        emit(&mut hooks, upload(&pre), upload(&attention)).unwrap();
        let expected = pre
            .iter()
            .zip(&attention)
            .flat_map(|(pre, attention)| {
                let sum = pre.iter().zip(attention).map(|(a, b)| a + b);
                let sum = sum.collect::<Vec<_>>();
                let mean = if center {
                    sum.iter().sum::<f64>() / 4.0
                } else {
                    0.0
                };
                let square = sum.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 4.0;
                sum.into_iter()
                    .map(move |x| (x - mean) / (square + epsilon).sqrt())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_close(&values(captured.get(&hooks).unwrap()), &expected, 1e-6);
        let error = site.try_edit(&mut Hooks::<Cpu>::new(), Ok).unwrap_err();
        assert!(error.to_string().contains("cannot be replaced"), "{error}");
    }
    let invalid = NormalizationSpec::Rms {
        epsilon: 0.0,
        zero_centered: false,
    };
    assert!(
        ActivationSite::residual_mid(LAYER)
            .normalized(invalid)
            .is_err()
    );
}

/// A read-only site names the points that must not be changed.
#[test]
fn read_only_sites_refuse_edits() {
    let site = ActivationSite::from(LAYER.residual_pre()).read_only();
    let error = site.try_edit(&mut Hooks::<Cpu>::new(), Ok).unwrap_err();
    assert!(
        error.to_string().contains("decoder.layers.1.residual.pre"),
        "{error}"
    );
}

/// Callback errors and changed shapes fail the run and name the point.
#[test]
fn failed_edits_name_their_point() {
    let site = ActivationSite::residual_mid(LAYER);
    let mut hooks = Hooks::new();
    site.try_edit(&mut hooks, |_| {
        Err(Error::configuration("test", "a reason"))
    })
    .unwrap();
    let error = emit(&mut hooks, activation(1), activation(2)).unwrap_err();
    let text = format!("{error} {:?}", std::error::Error::source(&error));
    assert!(
        text.contains("attention.output") && text.contains("a reason"),
        "{text}"
    );

    let heads = ActivationSite::heads(LAYER.self_attention().head_context());
    let mut hooks = Hooks::new();
    heads
        .try_edit(&mut hooks, |x| Ok(x.slice([0..1, 0..1, 0..2])))
        .unwrap();
    let source = Tensor::<Cpu, 4>::ones([1, 2, 3, 2], &Default::default());
    assert!(emit_heads(&mut hooks, source).is_err());
}

/// A capture without a completed run, or read from other hooks, is an error.
#[test]
fn captures_need_their_own_completed_run() {
    let site = ActivationSite::residual_mid(LAYER);
    let mut hooks = Hooks::<Cpu>::new();
    let captured = site.capture(&mut hooks);
    assert!(captured.get(&hooks).is_err());
    emit(&mut hooks, activation(1), activation(2)).unwrap();
    captured.get(&hooks).unwrap();
    assert!(captured.get(&Hooks::<Cpu>::new()).is_err());
}

/// Reads keep the gradient graph; ordinary captures leave it and the explicit variant keeps it.
#[cfg(feature = "autodiff")]
#[test]
fn reads_stay_connected_to_the_graph() {
    use burn::backend::Autodiff;
    /// The same backend with gradients.
    type Ad = Autodiff<Cpu>;
    let site = ActivationSite::residual_mid(LAYER);
    let leaf =
        |seed| tensor::<Ad, 3>(&matrix(seed, 3, 4).concat(), [1, 3, 4], DType::F32).require_grad();
    let (pre, attention) = (leaf(1), leaf(2));
    let mut hooks = Hooks::<Ad>::new();
    let detached = site.capture(&mut hooks);
    let connected = site.capture_with_grad(&mut hooks);
    let read = Rc::new(RefCell::new(None));
    let sink = Rc::clone(&read);
    site.try_read(&mut hooks, move |x| {
        *sink.borrow_mut() = Some(x);
        Ok(())
    });
    let points = site.points();
    hooks
        .run(points, |hooks| {
            hooks.apply(LAYER.residual_pre(), pre.clone())?;
            hooks.apply(LAYER.attention_output(), attention.clone())
        })
        .unwrap();
    assert!(!detached.get(&hooks).unwrap().is_require_grad());
    for activation in [
        connected.get(&hooks).unwrap(),
        read.borrow_mut().take().unwrap(),
    ] {
        let gradients = (activation * 3.0).sum().backward();
        assert_eq!(values(pre.grad(&gradients).unwrap()), [3.0; 12]);
        assert_eq!(values(attention.grad(&gradients).unwrap()), [3.0; 12]);
    }
}
