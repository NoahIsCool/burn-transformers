//! Dictionaries attached to hand-driven scopes and to a small padded model.

use burn::tensor::DType;

use super::*;
use crate::{
    CausalLmInput, ForwardOptions, LogitsSelection,
    architecture::NormalizationSpec,
    dictionary::{
        CrossLayerTranscoderConfig, FeatureActivation, InputPolicy, SparseAutoencoderConfig,
        test_support::{
            Cpu, F32_TOLERANCE, MODEL_WIDTH, Matrix, Reference, assert_close, every_rule, matrix,
            padded_input, padding_mask, tensor, tiny_model, upload, values,
        },
    },
    intervention::{Layer, Point},
    models::custom::ModularCausalLm,
    training::cross_entropy,
};

/// Layer whose points the hand-driven scopes emit.
const LAYER: Layer = Layer::decoder(0);

/// Uploads rows as one batch of two sequences.
fn batch(rows: &Matrix, dtype: DType) -> Tensor<Cpu, 3> {
    tensor(&rows.concat(), [2, rows.len() / 2, rows[0].len()], dtype)
}

/// Emits one activation and returns it as the hooks left it.
fn emit(hooks: &mut Hooks<'_, Cpu>, activation: Tensor<Cpu, 3>) -> Result<Tensor<Cpu, 3>> {
    let point = LAYER.residual_post();
    hooks.run(vec![point.info()], |hooks| hooks.apply(point, activation))
}

/// Emits an MLP input and then an MLP output, returning the output.
fn emit_mlp(
    hooks: &mut Hooks<'_, Cpu>,
    input: Tensor<Cpu, 3>,
    output: Tensor<Cpu, 3>,
) -> Result<Tensor<Cpu, 3>> {
    let points = vec![LAYER.mlp_input().info(), LAYER.mlp_output().info()];
    hooks.run(points, |hooks| {
        hooks.apply(LAYER.mlp_input(), input)?;
        hooks.apply(LAYER.mlp_output(), output)
    })
}

/// Mask over two sequences of three tokens that excludes the second and fourth token.
fn mask() -> TokenMask<Cpu> {
    TokenMask::new(Tensor::from_data(
        [[true, false, true], [false, true, true]],
        &Default::default(),
    ))
}

/// Host flags of [`mask`].
const INCLUDED: [bool; 6] = [true, false, true, false, true, true];

/// `decode(f') − decode(f)` of the oracle after one feature was set to `value`.
fn change(reference: &Reference, token: &[f64], feature: usize, value: f64) -> Vec<f64> {
    let result = reference.token(token);
    reference.decoder[feature]
        .iter()
        .map(|direction| (value - result.features[feature]) * direction * result.scale)
        .collect()
}

/// Replacement and edits agree with the scalar equations for every rule and tokens in scope.
///
/// Excluded tokens hold NaN, which must neither change nor spread.
#[test]
fn autoencoder_actions_follow_the_equations() {
    for (seed, rule) in every_rule().into_iter().enumerate() {
        let reference = Reference::new(
            300 + 10 * seed as u64,
            [4, 8, 4],
            rule,
            InputPolicy::subtracting_decoder_bias(),
        );
        let dictionary = reference.autoencoder::<Cpu>(DType::F32);
        let mut rows = matrix(400 + seed as u64, 6, 4);
        for (row, included) in rows.iter_mut().zip(INCLUDED) {
            if !included {
                row.fill(f64::NAN);
            }
        }
        let attached =
            AttachedDictionary::new(&dictionary, LAYER.residual_post()).with_mask(mask());
        let edits = [FeatureEdit::set(2, 0.75)];

        let mut hooks = Hooks::new();
        attached.replace(&mut hooks, &edits).unwrap();
        let replaced = values(emit(&mut hooks, batch(&rows, DType::F32)).unwrap());
        let mut hooks = Hooks::new();
        attached.edit(&mut hooks, &edits).unwrap();
        let edited = values(emit(&mut hooks, batch(&rows, DType::F32)).unwrap());

        for (index, row) in rows.iter().enumerate() {
            let range = index * 4..(index + 1) * 4;
            let (replaced, edited) = (&replaced[range.clone()], &edited[range]);
            if !INCLUDED[index] {
                assert!(replaced.iter().chain(edited).all(|value| value.is_nan()));
                continue;
            }
            let change = change(&reference, row, 2, 0.75);
            let expected = reference
                .token(row)
                .reconstruction
                .iter()
                .zip(&change)
                .map(|(value, change)| value + change)
                .collect::<Vec<_>>();
            assert_close(replaced, &expected, F32_TOLERANCE);
            let expected = row
                .iter()
                .zip(&change)
                .map(|(value, change)| value + change)
                .collect::<Vec<_>>();
            assert_close(edited, &expected, F32_TOLERANCE);
        }
    }
}

/// Without edits, keeping the error term is the identity, and results keep the activation's dtype.
#[test]
fn keeping_the_error_term_changes_nothing_by_itself() {
    let reference = Reference::new(
        500,
        [4, 8, 4],
        FeatureActivation::Relu,
        InputPolicy::default(),
    );
    let dictionary = reference.autoencoder::<Cpu>(DType::F32);
    let attached = AttachedDictionary::new(&dictionary, LAYER.residual_post());
    for dtype in [DType::F16, DType::F32, DType::F64] {
        let source = batch(&matrix(501, 6, 4), dtype);
        let mut hooks = Hooks::new();
        attached.edit(&mut hooks, &[]).unwrap();
        attached.steer(&mut hooks, 1, 0.0).unwrap();
        let unchanged = emit(&mut hooks, source.clone()).unwrap();
        assert_eq!(unchanged.dtype(), dtype);
        assert_eq!(values(unchanged), values(source.clone()));

        let mut hooks = Hooks::new();
        attached.replace(&mut hooks, &[]).unwrap();
        assert_eq!(emit(&mut hooks, source).unwrap().dtype(), dtype);
    }
}

/// Steering and ablation act along one decoder direction.
#[test]
fn steering_and_ablation_move_along_one_direction() {
    let reference = Reference::new(
        510,
        [4, 8, 4],
        FeatureActivation::Relu,
        InputPolicy::default(),
    );
    let dictionary = reference.autoencoder::<Cpu>(DType::F32);
    let attached = AttachedDictionary::new(&dictionary, LAYER.residual_post());
    let rows = matrix(511, 6, 4);
    let mut steered = Hooks::new();
    attached.steer(&mut steered, 3, -2.0).unwrap();
    let mut ablated = Hooks::new();
    attached.ablate(&mut ablated, 3).unwrap();
    let steered = values(emit(&mut steered, batch(&rows, DType::F32)).unwrap());
    let ablated = values(emit(&mut ablated, batch(&rows, DType::F32)).unwrap());
    for (index, row) in rows.iter().enumerate() {
        let activation = reference.token(row).features[3];
        let expected = |strength: f64| {
            row.iter()
                .zip(&reference.decoder[3])
                .map(|(value, direction)| value + strength * direction)
                .collect::<Vec<_>>()
        };
        let range = index * 4..(index + 1) * 4;
        assert_close(&steered[range.clone()], &expected(-2.0), F32_TOLERANCE);
        assert_close(&ablated[range], &expected(-activation), F32_TOLERANCE);
    }
}

/// A dictionary of all head outputs changes every head in its own channels.
#[test]
fn head_dictionaries_change_the_heads_in_place() {
    let reference = Reference::new(
        580,
        [4, 8, 4],
        FeatureActivation::Relu,
        InputPolicy::subtracting_decoder_bias(),
    );
    let dictionary = reference.autoencoder::<Cpu>(DType::F32);
    let point = LAYER.self_attention().head_context();
    let attached = AttachedDictionary::new(&dictionary, ActivationSite::heads(point.clone()));
    // Rows of the dictionary: the two channels of head 0, then those of head 1.
    let rows = matrix(581, 6, 4);
    // Element `[batch, head, token, channel]` of the model's activation.
    let layout = |rows: &Matrix| {
        let mut heads = Vec::new();
        for sequence in rows.chunks(3) {
            for head in 0..2 {
                heads.extend(sequence.iter().flat_map(|row| &row[2 * head..2 * head + 2]));
            }
        }
        heads
    };
    // Ablation must change some tokens and leave others alone.
    let active = |feature: usize| {
        let features = rows.iter().map(|row| reference.token(row).features);
        features.filter(|values| values[feature] > 0.0).count()
    };
    let feature = (0..8).find(|feature| (1..rows.len()).contains(&active(*feature)));
    let feature = feature.expect("a feature of some tokens");
    for (edit, value) in [
        (FeatureEdit::ablate(feature), 0.0),
        (FeatureEdit::set(feature, 1.25), 1.25),
    ] {
        let mut hooks = Hooks::new();
        attached.edit(&mut hooks, &[edit]).unwrap();
        let heads = tensor::<Cpu, 4>(&layout(&rows), [2, 2, 3, 2], DType::F32);
        let points = vec![point.info()];
        let written = hooks.run(points, |hooks| hooks.apply(point.clone(), heads));
        let expected = rows
            .iter()
            .map(|row| {
                let change = change(&reference, row, feature, value);
                row.iter().zip(change).map(|(a, b)| a + b).collect()
            })
            .collect::<Matrix>();
        assert_close(&values(written.unwrap()), &layout(&expected), F32_TOLERANCE);
    }
}

/// A transcoder reads one activation and changes another, on every run of the same hooks.
#[test]
fn transcoders_connect_two_activations() {
    let reference = Reference::new(
        520,
        [4, 8, 3],
        FeatureActivation::jump_relu(),
        InputPolicy::default(),
    )
    .with_skip(521);
    let dictionary = reference.transcoder::<Cpu>(DType::F32);
    let attached = AttachedDictionary::between(&dictionary, LAYER.mlp_input(), LAYER.mlp_output());
    let mut replace = Hooks::new();
    let before = attached.capture(&mut replace);
    attached.replace(&mut replace, &[]).unwrap();
    let mut edit = Hooks::new();
    attached
        .edit(&mut edit, &[FeatureEdit::set(5, 1.5)])
        .unwrap();
    // The second run has other extents; nothing of the first may remain.
    for (seed, count) in [(530, 6), (540, 2)] {
        let (inputs, outputs) = (matrix(seed, count, 4), matrix(seed + 1, count, 3));
        let run = |hooks: &mut Hooks<'_, Cpu>| {
            let (inputs, outputs) = (batch(&inputs, DType::F32), batch(&outputs, DType::F32));
            values(emit_mlp(hooks, inputs, outputs).unwrap())
        };
        let (replaced, edited) = (run(&mut replace), run(&mut edit));
        let expected = inputs
            .iter()
            .flat_map(|row| {
                let skip = reference.skip_term(row);
                let decoded = reference.token(row).reconstruction;
                decoded.into_iter().zip(skip).map(|(a, b)| a + b)
            })
            .collect::<Vec<_>>();
        assert_close(&replaced, &expected, F32_TOLERANCE);
        let expected = inputs
            .iter()
            .zip(&outputs)
            .flat_map(|(input, output)| {
                let change = change(&reference, input, 5, 1.5);
                output
                    .iter()
                    .zip(change)
                    .map(|(a, b)| a + b)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_close(&edited, &expected, F32_TOLERANCE);

        assert_close(
            &values(before.input(&replace).unwrap()),
            &inputs.concat(),
            0.0,
        );
        assert_close(
            &values(before.target(&replace).unwrap()),
            &outputs.concat(),
            0.0,
        );
    }
}

/// Captured features and statistics cover exactly the tokens in scope.
#[test]
fn captures_report_the_tokens_in_scope() {
    let reference = Reference::new(
        550,
        [4, 8, 4],
        FeatureActivation::Relu,
        InputPolicy::default(),
    );
    let dictionary = reference.autoencoder::<Cpu>(DType::F32);
    let mut rows = matrix(551, 6, 4);
    rows[1].fill(f64::NAN);
    let attached = AttachedDictionary::new(&dictionary, LAYER.residual_post()).with_mask(mask());
    let mut hooks = Hooks::new();
    let captured = attached.capture(&mut hooks);
    assert!(captured.features(&hooks).is_err(), "nothing has run yet");
    emit(&mut hooks, batch(&rows, DType::F32)).unwrap();

    let features = captured.features(&hooks).unwrap();
    assert_eq!(features.included_tokens(), 4);
    let mut squared_error = 0.0;
    for (index, row) in rows.iter().enumerate() {
        let active = features.token(index / 3, index % 3).unwrap();
        if !INCLUDED[index] {
            assert!(active.is_empty());
            continue;
        }
        let expected = reference.token(row);
        let kept = expected.features.iter().filter(|value| **value != 0.0);
        assert_eq!(active.len(), kept.count());
        for entry in active {
            assert_close(
                &[entry.value],
                &[expected.features[entry.feature]],
                F32_TOLERANCE,
            );
        }
        squared_error += row
            .iter()
            .zip(&expected.reconstruction)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>();
    }
    let mut statistics = ReconstructionStatistics::new();
    captured.record(&hooks, &mut statistics).unwrap();
    assert_eq!(statistics.tokens(), 4);
    let measured = statistics.mean_squared_error().unwrap();
    assert!((measured - squared_error / 4.0).abs() < 1e-5, "{measured}");
}

/// Setting an activation to zero leaves tokens out of scope as they are, alone and in the third run
/// of the loss recovered.
#[test]
fn zero_keeps_excluded_tokens() {
    let dictionary = lossless(4);
    let attached = AttachedDictionary::new(&dictionary, LAYER.residual_post()).with_mask(mask());
    let rows = matrix(555, 6, 4);
    let expected = rows
        .iter()
        .zip(INCLUDED)
        .flat_map(|(row, included)| row.iter().map(move |x| if included { 0.0 } else { *x }))
        .collect::<Vec<_>>();
    let mut hooks = Hooks::new();
    attached.zero(&mut hooks).unwrap();
    let written = values(emit(&mut hooks, batch(&rows, DType::F32)).unwrap());
    assert_eq!(written, expected);

    let mut runs = Vec::new();
    let losses = attached
        .spliced_loss(|hooks| {
            runs.push(values(emit(hooks, batch(&rows, DType::F32))?));
            Ok(runs.len() as f64)
        })
        .unwrap();
    assert_eq!(
        (losses.clean, losses.spliced, losses.ablated),
        (1.0, 2.0, 3.0)
    );
    assert_eq!(runs[0], rows.concat());
    // The dictionary reconstructs everything, so only the third run differs.
    assert_close(&runs[1], &rows.concat(), F32_TOLERANCE);
    assert_eq!(runs[2], expected);
}

/// Tokens out of scope do not reach the dictionary, which would refuse NaN when it ranks features.
#[test]
fn excluded_tokens_never_reach_a_ranking_rule() {
    let rule = FeatureActivation::TopK { k: 3 };
    let reference = Reference::new(556, [4, 8, 4], rule, InputPolicy::default());
    let dictionary = reference.autoencoder::<Cpu>(DType::F32);
    let mut rows = matrix(557, 6, 4);
    rows[1].fill(f64::NAN);
    let attached = AttachedDictionary::new(&dictionary, LAYER.residual_post());
    let mut hooks = Hooks::new();
    let everything = attached.capture(&mut hooks);
    let captured = attached.with_mask(mask()).capture(&mut hooks);
    emit(&mut hooks, batch(&rows, DType::F32)).unwrap();

    let mut statistics = ReconstructionStatistics::new();
    captured.record(&hooks, &mut statistics).unwrap();
    assert_eq!(statistics.tokens(), 4);
    let included = rows.iter().zip(INCLUDED).filter(|(_, included)| *included);
    let expected = included
        .map(|(row, _)| {
            let output = reference.token(row).reconstruction;
            let error = row.iter().zip(output).map(|(x, y)| (x - y).powi(2));
            error.sum::<f64>()
        })
        .sum::<f64>();
    let measured = statistics.mean_squared_error().unwrap();
    assert!((measured - expected / 4.0).abs() < 1e-5, "{measured}");
    // Without the mask the ranking meets NaN.
    assert!(everything.record(&hooks, &mut statistics).is_err());
}

/// Problems that are known when an action is registered are reported then, and register nothing.
#[test]
fn invalid_actions_are_refused_at_registration() {
    let config = SparseAutoencoderConfig::new(4, 8, FeatureActivation::Relu);
    let dictionary = config.init::<Cpu>(&Default::default()).unwrap();
    let writable = AttachedDictionary::new(&dictionary, LAYER.residual_post());
    let mut hooks = Hooks::new();
    for edits in [
        [FeatureEdit::ablate(8)],
        [FeatureEdit::add(0, f64::NAN)],
        [FeatureEdit::scale(0, f64::INFINITY)],
    ] {
        assert!(writable.edit(&mut hooks, &edits).is_err());
        assert!(writable.replace(&mut hooks, &edits).is_err());
    }
    let read_only = ActivationSite::from(LAYER.residual_pre()).read_only();
    for attached in [
        AttachedDictionary::new(&dictionary, read_only.clone()),
        AttachedDictionary::between(&dictionary, LAYER.mlp_input(), read_only),
    ] {
        assert!(attached.edit(&mut hooks, &[]).is_err());
        assert!(attached.replace(&mut hooks, &[]).is_err());
        assert!(attached.zero(&mut hooks).is_err());
        assert!(attached.spliced_loss(|_| Ok(0.0)).is_err());
    }
    assert!(hooks.is_empty());
}

/// Problems with the running model fail the run with a reason and the point's name.
#[test]
fn unsuitable_activations_fail_the_run() {
    let config = SparseAutoencoderConfig::new(4, 8, FeatureActivation::Relu);
    let dictionary = config.init::<Cpu>(&Default::default()).unwrap();
    let text = |error: Error| format!("{error}: {:?}", std::error::Error::source(&error));

    let attached = AttachedDictionary::new(&dictionary, LAYER.residual_post());
    let mut hooks = Hooks::new();
    attached.replace(&mut hooks, &[]).unwrap();
    let error = text(emit(&mut hooks, batch(&matrix(1, 6, 5), DType::F32)).unwrap_err());
    assert!(
        error.contains("residual.post") && error.contains("dictionary.input"),
        "{error}"
    );

    // The mask belongs to another batch.
    let attached = attached.with_mask(mask());
    let mut hooks = Hooks::new();
    attached.edit(&mut hooks, &[]).unwrap();
    assert!(emit(&mut hooks, batch(&matrix(1, 4, 4), DType::F32)).is_err());

    // The target has another width than the prediction, or comes first.
    let swapped = AttachedDictionary::between(&dictionary, LAYER.mlp_output(), LAYER.mlp_input());
    let ordered = AttachedDictionary::between(&dictionary, LAYER.mlp_input(), LAYER.mlp_output());
    for (attached, width, reason) in [
        (&swapped, 4, "before the source"),
        (&ordered, 3, "dictionary.site"),
    ] {
        let mut hooks = Hooks::new();
        attached
            .edit(&mut hooks, &[FeatureEdit::add(0, 1.0)])
            .unwrap();
        let (input, output) = (matrix(1, 6, 4), matrix(2, 6, width));
        let error = emit_mlp(
            &mut hooks,
            batch(&input, DType::F32),
            batch(&output, DType::F32),
        );
        let error = text(error.unwrap_err());
        assert!(error.contains(reason), "{error}");
        let mut hooks = Hooks::new();
        attached.replace(&mut hooks, &[]).unwrap();
        assert!(
            emit_mlp(
                &mut hooks,
                batch(&input, DType::F32),
                batch(&output, DType::F32),
            )
            .is_err()
        );
    }
}

/// Runs the small padded model and returns the logits of every position.
fn logits(model: &ModularCausalLm<Cpu>, hooks: &mut Hooks<'_, Cpu>) -> Result<Tensor<Cpu, 3>> {
    let options = ForwardOptions {
        logits: LogitsSelection::All,
        ..Default::default()
    };
    Ok(model
        .forward_with_hooks(padded_input(), &options, hooks)?
        .logits)
}

/// Next-token loss of the first, unpadded sequence of the small model.
fn loss(model: &ModularCausalLm<Cpu>, hooks: &mut Hooks<'_, Cpu>) -> Result<f64> {
    let logits = logits(model, hooks)?.slice([0..1, 0..3, 0..16]);
    let targets = Tensor::from_data([1, 4, 1], &Default::default());
    let loss = cross_entropy(logits.reshape([3, 16]), targets)?;
    Ok(f64::from(loss.into_scalar()))
}

/// An autoencoder that reconstructs every activation exactly: `x = ReLU(x) − ReLU(−x)`.
fn lossless(width: usize) -> SparseAutoencoder<Cpu> {
    let signed = |rows: usize, columns: usize, entry: &dyn Fn(usize, usize) -> f64| {
        let values = (0..rows)
            .map(|row| (0..columns).map(|column| entry(row, column)).collect())
            .collect::<Matrix>();
        burn::module::Param::from_tensor(upload(&values, DType::F32))
    };
    let mut dictionary = SparseAutoencoderConfig::new(width, 2 * width, FeatureActivation::Relu)
        .with_input(InputPolicy::default())
        .init::<Cpu>(&Default::default())
        .unwrap();
    let sign = move |channel: usize, feature: usize| {
        if feature % width != channel {
            0.0
        } else if feature < width {
            1.0
        } else {
            -1.0
        }
    };
    dictionary.encoder.weight = signed(width, 2 * width, &sign);
    dictionary.decoder.weight = signed(2 * width, width, &|row, column| sign(column, row));
    dictionary
}

/// A mask keeps padded positions of a model exactly as they were; real tokens cannot tell.
#[test]
fn padding_is_left_alone_in_a_model() {
    let model = tiny_model::<Cpu>(2);
    let reference = Reference::new(
        560,
        [MODEL_WIDTH, 16, MODEL_WIDTH],
        FeatureActivation::TopK { k: 4 },
        InputPolicy::default(),
    );
    let dictionary = reference.autoencoder::<Cpu>(DType::F32);
    let bare = AttachedDictionary::new(&dictionary, Layer::decoder(0).residual_post());
    let masked = bare.clone().with_mask(padding_mask());
    // Positions 4 and 5 of the flattened batch are padding.
    let padding = 4 * MODEL_WIDTH..6 * MODEL_WIDTH;
    let mut results = Vec::new();
    for (attached, keeps_padding) in [(&bare, false), (&masked, true)] {
        let mut hooks = Hooks::new();
        let before = attached.capture(&mut hooks);
        attached.replace(&mut hooks, &[]).unwrap();
        let after = attached.capture(&mut hooks);
        let output = logits(&model, &mut hooks).unwrap();
        let before = values(before.input(&hooks).unwrap());
        let after = values(after.input(&hooks).unwrap());
        assert_eq!(
            before[padding.clone()] == after[padding.clone()],
            keeps_padding
        );
        assert_ne!(before[..MODEL_WIDTH], after[..MODEL_WIDTH]);
        results.push(values(output.slice([1..2, 2..4, 0..16])));
    }
    assert_eq!(results[0], results[1]);
    // Only the mask keeps padding out of the feature counts.
    let mut hooks = Hooks::new();
    let (bare, masked) = (bare.capture(&mut hooks), masked.capture(&mut hooks));
    logits(&model, &mut hooks).unwrap();
    assert_eq!(bare.features(&hooks).unwrap().included_tokens(), 8);
    assert_eq!(masked.features(&hooks).unwrap().included_tokens(), 6);
}

/// A lossless dictionary recovers the whole loss and an empty one recovers nothing, at every kind of site.
#[test]
fn recovered_loss_has_the_right_ends() {
    let model = tiny_model::<Cpu>(2);
    let layer = Layer::decoder(1);
    let heads = ActivationSite::heads(layer.self_attention().head_context());
    let first_head = ActivationSite::head(layer.self_attention().head_context(), 0);
    for (site, width) in [
        (ActivationSite::from(layer.residual_pre()), MODEL_WIDTH),
        (ActivationSite::residual_mid(layer), MODEL_WIDTH),
        (ActivationSite::from(layer.mlp_output()), MODEL_WIDTH),
        (heads, 8),
        (first_head, 4),
    ] {
        let dictionary = lossless(width);
        let attached = AttachedDictionary::new(&dictionary, site.clone());
        let losses = attached.spliced_loss(|hooks| loss(&model, hooks)).unwrap();
        assert_ne!(losses.clean, losses.ablated, "{site:?}");
        let recovered = losses.recovered().unwrap();
        assert!((recovered - 1.0).abs() < 1e-4, "{site:?}: {losses:?}");

        // All features stay inactive below their thresholds, and the bias is zero.
        let mut empty = SparseAutoencoderConfig::new(width, 4, FeatureActivation::Relu)
            .init::<Cpu>(&Default::default())
            .unwrap();
        empty.encoder.bias =
            burn::module::Param::from_tensor(Tensor::full([4], -1e6, &Default::default()));
        let losses = AttachedDictionary::new(&empty, site)
            .spliced_loss(|hooks| loss(&model, hooks))
            .unwrap();
        assert_eq!(losses.recovered(), Some(0.0));
    }
}

/// A cross-layer ReLU transcoder over the first `layers` MLPs with nonzero decoders and biases.
fn cross_layer(layers: usize, features: usize) -> CrossLayerTranscoder<Cpu> {
    cross_layer_with(layers, features, FeatureActivation::Relu)
}

/// [`cross_layer`] with another activation rule.
fn cross_layer_with(
    layers: usize,
    features: usize,
    activation: FeatureActivation,
) -> CrossLayerTranscoder<Cpu> {
    let mut transcoder = CrossLayerTranscoderConfig {
        width: MODEL_WIDTH,
        layers,
        features_per_layer: features,
        activation,
        skip: false,
    }
    .init::<Cpu>(&Default::default())
    .unwrap();
    for (layer, source) in transcoder.layers.iter_mut().enumerate() {
        let shape = source.decoder.lazy_shape().dims::<3>();
        let seed = 600 + layer as u64;
        source.decoder = burn::module::Param::from_tensor(tensor(
            &matrix(seed, 1, shape.iter().product()).concat(),
            shape,
            DType::F32,
        ));
        source.bias = burn::module::Param::from_tensor(tensor(
            &matrix(seed + 50, 1, MODEL_WIDTH).concat(),
            [MODEL_WIDTH],
            DType::F32,
        ));
    }
    transcoder
}

/// A transcoder reads its source as the model has it when it computes the target, in whatever
/// order the actions were registered.
///
/// Its input is what the MLP in its place reads, and a capture pairs it with the output that the
/// MLP computed from it.
#[test]
fn transcoders_read_the_final_values_of_their_source() {
    let model = tiny_model::<Cpu>(2);
    let layer = Layer::decoder(1);
    let widths = [MODEL_WIDTH, 16, MODEL_WIDTH];
    let policy = InputPolicy::default();
    let transcoder =
        Reference::new(720, widths, FeatureActivation::Relu, policy).transcoder::<Cpu>(DType::F32);
    let norm = NormalizationSpec::Rms {
        epsilon: 1e-6,
        zero_centered: false,
    };
    let mid = ActivationSite::residual_mid(layer);
    let sources = [
        ActivationSite::from(layer.mlp_input()),
        mid.clone(),
        mid.normalized(norm).unwrap(),
    ];
    for source in sources {
        let attached = AttachedDictionary::between(&transcoder, source.clone(), layer.mlp_output());
        for point in source.points() {
            let point = Point::<3>::try_from(point).unwrap();
            let run = |edited_first: bool, replaced: bool| {
                let edit_source = |hooks: &mut Hooks<'_, Cpu>| {
                    hooks.edit(point.clone(), |x| x * -2.0);
                };
                let mut hooks = Hooks::new();
                if edited_first {
                    edit_source(&mut hooks);
                }
                let captured = attached.capture(&mut hooks);
                if replaced {
                    attached.replace(&mut hooks, &[]).unwrap();
                } else {
                    attached
                        .edit(
                            &mut hooks,
                            &[FeatureEdit::scale(3, 4.0), FeatureEdit::ablate(5)],
                        )
                        .unwrap();
                }
                if !edited_first {
                    edit_source(&mut hooks);
                }
                // What the source really is, read after every action.
                let last = source.capture(&mut hooks);
                let output = values(logits(&model, &mut hooks).unwrap());
                let input = values(captured.input(&hooks).unwrap());
                assert_eq!(input, values(last.get(&hooks).unwrap()), "{source:?}");
                let mut statistics = ReconstructionStatistics::new();
                captured.record(&hooks, &mut statistics).unwrap();
                (output, input, statistics.mean_squared_error())
            };
            for replaced in [true, false] {
                assert_eq!(run(true, replaced), run(false, replaced), "{source:?}");
            }
        }
    }
}

/// A target needs its own source: the input that an earlier run left is not used again.
#[test]
fn sources_are_used_once() {
    let config = SparseAutoencoderConfig::new(4, 8, FeatureActivation::Relu);
    let dictionary = config.init::<Cpu>(&Default::default()).unwrap();
    let attached = AttachedDictionary::between(&dictionary, LAYER.mlp_input(), LAYER.mlp_output());
    let mut hooks = Hooks::new();
    attached.replace(&mut hooks, &[]).unwrap();
    let (input, output) = (matrix(725, 6, 4), matrix(726, 6, 4));
    let output = batch(&output, DType::F32);
    emit_mlp(&mut hooks, batch(&input, DType::F32), output.clone()).unwrap();
    // This run computes the target alone, although it promised both.
    let points = vec![LAYER.mlp_input().info(), LAYER.mlp_output().info()];
    let error = hooks
        .run(points, |hooks| hooks.apply(LAYER.mlp_output(), output))
        .unwrap_err()
        .to_string();
    assert!(error.contains("before the source activation"), "{error}");
}

/// A dictionary that reads the very point at which it writes reads it in order.
#[test]
fn sources_at_the_written_point_are_read_in_order() {
    let reference = Reference::new(
        730,
        [4, 8, 4],
        FeatureActivation::Relu,
        InputPolicy::default(),
    );
    let dictionary = reference.transcoder::<Cpu>(DType::F32);
    let point = LAYER.residual_post();
    let attached = AttachedDictionary::between(&dictionary, point.clone(), point.clone());
    let rows = matrix(731, 6, 4);
    let mut hooks = Hooks::new();
    let captured = attached.capture(&mut hooks);
    attached.replace(&mut hooks, &[]).unwrap();
    hooks.edit(point, |x| x + 1.0);
    let written = values(emit(&mut hooks, batch(&rows, DType::F32)).unwrap());
    let source = values(captured.input(&hooks).unwrap());
    assert_eq!(source, values(captured.target(&hooks).unwrap()));
    assert_close(&source, &rows.concat(), 0.0);
    let expected = rows.iter().flat_map(|row| {
        let output = reference.token(row).reconstruction;
        output.into_iter().map(|x| x + 1.0)
    });
    assert_close(&written, &expected.collect::<Vec<_>>(), F32_TOLERANCE);
}

/// Input and output of one MLP.
fn mlp_sites(layer: usize) -> (ActivationSite, ActivationSite) {
    let layer = Layer::decoder(layer);
    (layer.mlp_input().into(), layer.mlp_output().into())
}

/// Every cross-layer prediction follows from the inputs that the spliced model actually produced.
#[test]
fn cross_layer_predictions_feed_later_layers() {
    let model = tiny_model::<Cpu>(3);
    let transcoder = cross_layer(3, 16);
    let sites = (0..3).map(mlp_sites).collect::<Vec<_>>();
    let attached = AttachedCrossLayerTranscoder::new(&transcoder, sites.clone())
        .unwrap()
        .with_mask(padding_mask());
    assert_eq!(attached.sites(), sites);

    let mut hooks = Hooks::new();
    let original = attached.capture(&mut hooks);
    attached.replace(&mut hooks, &[]).unwrap();
    let captured = attached.capture(&mut hooks);
    let padding = 4 * MODEL_WIDTH..6 * MODEL_WIDTH;
    for _ in 0..2 {
        logits(&model, &mut hooks).unwrap();
        let inputs = captured
            .captures
            .iter()
            .map(|(source, _)| source.get(&hooks).unwrap())
            .collect::<Vec<_>>();
        let expected = transcoder.predict(&inputs).unwrap();
        for (layer, expected) in expected.into_iter().enumerate() {
            let written = values(captured.captures[layer].1.get(&hooks).unwrap());
            let before = values(original.captures[layer].1.get(&hooks).unwrap());
            let mut expected = values(expected);
            // The two padded positions keep what the model computed there.
            expected[padding.clone()].copy_from_slice(&before[padding.clone()]);
            assert_close(&written, &expected, F32_TOLERANCE);
        }
        // What was written is what the transcoder predicts, so no error remains.
        for statistics in captured.statistics(&hooks).unwrap() {
            assert_eq!(statistics.tokens(), 6);
            assert!(statistics.mean_squared_error().unwrap() < 1e-10);
        }
    }
    let features = captured.features(&hooks).unwrap();
    assert_eq!(features.len(), 3);
    assert!(
        features
            .iter()
            .all(|features| features.included_tokens() == 6)
    );
}

/// Editing one feature of a cross-layer transcoder changes its own and every later layer's output.
#[test]
fn cross_layer_edits_keep_every_error_term() {
    let model = tiny_model::<Cpu>(3);
    let transcoder = cross_layer(3, 16);
    let sites = (0..3).map(mlp_sites).collect();
    let attached = AttachedCrossLayerTranscoder::new(&transcoder, sites)
        .unwrap()
        .with_mask(padding_mask());
    let mut hooks = Hooks::new();
    let before = attached.capture(&mut hooks);
    let edits = [LayerFeatureEdit {
        layer: 1,
        edit: FeatureEdit::add(7, 3.0),
    }];
    attached.edit(&mut hooks, &edits).unwrap();
    let after = attached.capture(&mut hooks);
    logits(&model, &mut hooks).unwrap();
    for layer in 0..3 {
        let written = after.captures[layer].1.get(&hooks).unwrap();
        let original = before.captures[layer].1.get(&hooks).unwrap();
        let difference = values(written - original);
        if layer == 0 {
            assert!(difference.iter().all(|value| *value == 0.0));
            continue;
        }
        let direction = values(transcoder.decoder_direction(1, 7, layer).unwrap() * 3.0);
        for (position, difference) in difference.chunks(MODEL_WIDTH).enumerate() {
            if position == 4 || position == 5 {
                assert!(difference.iter().all(|value| *value == 0.0), "padding");
            } else {
                assert_close(difference, &direction, F32_TOLERANCE);
            }
        }
    }
    // Without edits the model is exactly itself, and the losses have the usual meaning.
    let mut hooks = Hooks::new();
    attached.edit(&mut hooks, &[]).unwrap();
    let same = values(logits(&model, &mut hooks).unwrap());
    assert_eq!(same, values(logits(&model, &mut Hooks::new()).unwrap()));
    let losses = attached.spliced_loss(|hooks| loss(&model, hooks)).unwrap();
    assert!(losses.recovered().is_some());
}

/// Every source has its final value, whenever an edit of it was registered.
#[test]
fn cross_layer_sources_have_their_final_values() {
    let model = tiny_model::<Cpu>(3);
    let transcoder = cross_layer(3, 16);
    let sites = (0..3).map(|layer| {
        let layer = Layer::decoder(layer);
        let source = ActivationSite::residual_mid(layer).read_only();
        (source, layer.mlp_output().into())
    });
    let attached = AttachedCrossLayerTranscoder::new(&transcoder, sites.collect()).unwrap();
    let edits = [LayerFeatureEdit {
        layer: 0,
        edit: FeatureEdit::scale(2, 3.0),
    }];
    let run = |edited_first: bool, replaced: bool| {
        let edit_sources = |hooks: &mut Hooks<'_, Cpu>| {
            hooks.edit(Layer::decoder(0).residual_pre(), |x| x * -2.0);
            hooks.edit(Layer::decoder(2).attention_output(), |x| x + 1.0);
        };
        let mut hooks = Hooks::new();
        if edited_first {
            edit_sources(&mut hooks);
        }
        let captured = attached.capture(&mut hooks);
        if replaced {
            attached.replace(&mut hooks, &edits).unwrap();
        } else {
            attached.edit(&mut hooks, &edits).unwrap();
        }
        if !edited_first {
            edit_sources(&mut hooks);
        }
        let output = values(logits(&model, &mut hooks).unwrap());
        let statistics = captured.statistics(&hooks).unwrap();
        let errors = statistics.iter().map(|one| one.mean_squared_error());
        (output, errors.collect::<Vec<_>>())
    };
    for replaced in [true, false] {
        assert_eq!(run(true, replaced), run(false, replaced));
    }
}

/// Excluded tokens may hold anything: no layer ranks their features, and no statistic counts them.
#[test]
fn excluded_tokens_never_reach_a_ranking_rule_of_any_layer() {
    let transcoder = cross_layer_with(2, 16, FeatureActivation::TopK { k: 3 });
    let sites = vec![mlp_sites(0), mlp_sites(1)];
    let attached = AttachedCrossLayerTranscoder::new(&transcoder, sites).unwrap();
    let run = |excluded: f64| {
        let mut hooks = Hooks::new();
        let everything = attached.capture(&mut hooks);
        let captured = attached.clone().with_mask(mask()).capture(&mut hooks);
        let layers = (0..2).map(Layer::decoder);
        let points = layers.flat_map(|layer| [layer.mlp_input(), layer.mlp_output()]);
        let points = points.collect::<Vec<_>>();
        let catalog = points.iter().map(Point::info).collect();
        let forward = |hooks: &mut Hooks<'_, Cpu>| {
            for (seed, point) in (740..).zip(points) {
                let mut rows = matrix(seed, 6, MODEL_WIDTH);
                for (row, included) in rows.iter_mut().zip(INCLUDED) {
                    if !included {
                        row.fill(excluded);
                    }
                }
                hooks.apply(point, batch(&rows, DType::F32))?;
            }
            Ok(())
        };
        hooks.run(catalog, forward).unwrap();
        let features = captured.features(&hooks).unwrap();
        let statistics = captured.statistics(&hooks).unwrap();
        let unmasked = everything.statistics(&hooks).is_ok();
        assert_eq!(everything.features(&hooks).is_ok(), unmasked);
        (features, statistics, unmasked)
    };
    let (features, statistics, unmasked) = run(0.5);
    assert!(unmasked && statistics.iter().all(|one| one.tokens() == 4));
    // Without the mask the ranking meets NaN.
    assert_eq!(run(f64::NAN), (features, statistics, false));
}

/// A cross-layer transcoder needs one writable target per layer and valid edits.
#[test]
fn cross_layer_attachments_are_checked() {
    let transcoder = cross_layer(2, 4);
    let sites = vec![mlp_sites(0), mlp_sites(1)];
    assert!(AttachedCrossLayerTranscoder::new(&transcoder, sites[..1].to_vec()).is_err());
    let attached = AttachedCrossLayerTranscoder::new(&transcoder, sites).unwrap();
    let mut hooks = Hooks::new();
    for (layer, feature) in [(2, 0), (0, 4)] {
        let edits = [LayerFeatureEdit {
            layer,
            edit: FeatureEdit::ablate(feature),
        }];
        assert!(attached.edit(&mut hooks, &edits).is_err());
        assert!(attached.replace(&mut hooks, &edits).is_err());
    }
    let (source, target) = mlp_sites(1);
    let sites = vec![mlp_sites(0), (source, target.read_only())];
    let attached = AttachedCrossLayerTranscoder::new(&transcoder, sites).unwrap();
    assert!(attached.edit(&mut hooks, &[]).is_err());
    assert!(attached.zero(&mut hooks).is_err());
    assert!(hooks.is_empty());
}

/// A consumer's own dictionary: one feature per channel, the positive part of that channel.
struct PositiveChannels;

impl ActivationDictionary<Cpu> for PositiveChannels {
    /// One per channel of the test activations.
    fn features(&self) -> usize {
        4
    }

    /// `max(x, 0)`.
    fn encode_sparse(
        &self,
        input: Tensor<Cpu, 3>,
        mask: Option<&TokenMask<Cpu>>,
    ) -> Result<SparseFeatures> {
        SparseFeatures::from_dense(input.clamp_min(0.0), mask)
    }

    /// The edited features themselves: every decoder direction is a channel.
    fn predict_edited(
        &self,
        input: Tensor<Cpu, 3>,
        edits: &[FeatureEdit],
    ) -> Result<Tensor<Cpu, 3>> {
        FeatureEdit::apply_all(edits, input.clamp_min(0.0))
    }

    /// The difference of the features.
    fn edit_effect(&self, input: Tensor<Cpu, 3>, edits: &[FeatureEdit]) -> Result<Tensor<Cpu, 3>> {
        let unedited = self.predict_edited(input.clone(), &[])?;
        Ok(self.predict_edited(input, edits)? - unedited)
    }
}

/// Other architectures are spliced through the same trait, also behind a reference to its object.
#[test]
fn custom_dictionaries_can_be_attached() {
    let dictionary: &dyn ActivationDictionary<Cpu> = &PositiveChannels;
    let attached = AttachedDictionary::new(dictionary, LAYER.residual_post());
    let mut hooks = Hooks::new();
    let captured = attached.capture(&mut hooks);
    attached.replace(&mut hooks, &[]).unwrap();
    let rows = matrix(700, 6, 4);
    let written = values(emit(&mut hooks, batch(&rows, DType::F32)).unwrap());
    let expected = rows.concat().iter().map(|x| x.max(0.0)).collect::<Vec<_>>();
    assert_eq!(written, expected);
    let mut statistics = ReconstructionStatistics::new();
    captured.record(&hooks, &mut statistics).unwrap();
    assert_eq!(statistics.tokens(), 6);
    let features = captured.features(&hooks).unwrap();
    assert_eq!(
        values(features.to_dense::<Cpu>(&Default::default())),
        expected
    );

    // Ablating feature 1 removes the positive part of channel 1, and keeps its negative part.
    let mut hooks = Hooks::new();
    attached.ablate(&mut hooks, 1).unwrap();
    let written = values(emit(&mut hooks, batch(&rows, DType::F32)).unwrap());
    let expected = rows.concat().into_iter().enumerate();
    let expected = expected.map(|(at, x)| if at % 4 == 1 { x.min(0.0) } else { x });
    assert_eq!(written, expected.collect::<Vec<_>>());
}

/// A faulty dictionary with one output channel, which tensor arithmetic would broadcast.
struct OneChannel;

impl ActivationDictionary<Cpu> for OneChannel {
    /// As many as [`PositiveChannels`] has.
    fn features(&self) -> usize {
        4
    }

    /// The features of [`PositiveChannels`].
    fn encode_sparse(
        &self,
        input: Tensor<Cpu, 3>,
        mask: Option<&TokenMask<Cpu>>,
    ) -> Result<SparseFeatures> {
        PositiveChannels.encode_sparse(input, mask)
    }

    /// The first of the four output channels.
    fn predict_edited(
        &self,
        input: Tensor<Cpu, 3>,
        edits: &[FeatureEdit],
    ) -> Result<Tensor<Cpu, 3>> {
        Ok(PositiveChannels
            .predict_edited(input, edits)?
            .narrow(2, 0, 1))
    }

    /// The change of the first channel.
    fn edit_effect(&self, input: Tensor<Cpu, 3>, edits: &[FeatureEdit]) -> Result<Tensor<Cpu, 3>> {
        Ok(PositiveChannels.edit_effect(input, edits)?.narrow(2, 0, 1))
    }
}

/// An output of another width is an error with and without a mask, and is never broadcast.
#[test]
fn outputs_of_another_width_are_refused() {
    let bare = AttachedDictionary::new(&OneChannel, LAYER.residual_post());
    let run = |hooks: &mut Hooks<'_, Cpu>| emit(hooks, batch(&matrix(710, 6, 4), DType::F32));
    let failure = |hooks: &mut Hooks<'_, Cpu>| {
        let error = run(hooks).unwrap_err();
        format!("{error}: {:?}", std::error::Error::source(&error))
    };
    for (attached, replacing) in [
        (bare.clone(), "dictionary.site"),
        (bare.with_mask(mask()), "dictionary.output"),
    ] {
        let mut hooks = Hooks::new();
        attached.replace(&mut hooks, &[]).unwrap();
        let error = failure(&mut hooks);
        assert!(error.contains(replacing), "{error}");
        let mut hooks = Hooks::new();
        attached.steer(&mut hooks, 0, 1.0).unwrap();
        let error = failure(&mut hooks);
        assert!(error.contains("dictionary.site"), "{error}");

        let mut hooks = Hooks::new();
        let captured = attached.capture(&mut hooks);
        run(&mut hooks).unwrap();
        let mut statistics = ReconstructionStatistics::new();
        let error = captured.record(&hooks, &mut statistics).unwrap_err();
        assert!(error.to_string().contains("dictionary.output"), "{error}");
        assert_eq!(statistics.tokens(), 0);
    }
}

/// Gradients pass through replaced and edited activations to whatever produced them.
#[cfg(feature = "autodiff")]
#[test]
fn spliced_dictionaries_are_differentiable() {
    use burn::backend::Autodiff;
    /// The same backend with gradients.
    type Ad = Autodiff<Cpu>;
    let reference = Reference::new(
        570,
        [4, 8, 3],
        FeatureActivation::Relu,
        InputPolicy::default(),
    );
    let dictionary = reference.transcoder::<Ad>(DType::F32);
    let attached = AttachedDictionary::between(&dictionary, LAYER.mlp_input(), LAYER.mlp_output());
    let leaf = |seed: u64, width: usize| {
        tensor::<Ad, 3>(&matrix(seed, 6, width).concat(), [2, 3, width], DType::F32).require_grad()
    };
    let points = vec![LAYER.mlp_input().info(), LAYER.mlp_output().info()];
    let run = |hooks: &mut Hooks<'_, Ad>, input: &Tensor<Ad, 3>, output: &Tensor<Ad, 3>| {
        let output = hooks
            .run(points.clone(), |hooks| {
                hooks.apply(LAYER.mlp_input(), input.clone())?;
                hooks.apply(LAYER.mlp_output(), output.clone())
            })
            .unwrap();
        output.sum().backward()
    };
    let (input, output) = (leaf(571, 4), leaf(572, 3));

    let mut hooks = Hooks::new();
    attached.replace(&mut hooks, &[]).unwrap();
    let gradients = run(&mut hooks, &input, &output);
    let direct = dictionary.predict(input.clone()).unwrap().sum().backward();
    assert_eq!(
        values(input.grad(&gradients).unwrap()),
        values(input.grad(&direct).unwrap())
    );
    let unused = output.grad(&gradients);
    assert!(unused.is_none_or(|gradient| values(gradient).iter().all(|value| *value == 0.0)));

    let mut hooks = Hooks::new();
    attached.ablate(&mut hooks, 2).unwrap();
    let gradients = run(&mut hooks, &input, &output);
    assert_eq!(values(output.grad(&gradients).unwrap()), [1.0; 18]);
    let direct = dictionary
        .edit_effect(input.clone(), &[FeatureEdit::ablate(2)])
        .unwrap()
        .sum()
        .backward();
    assert_eq!(
        values(input.grad(&gradients).unwrap()),
        values(input.grad(&direct).unwrap())
    );
    assert!(dictionary.decoder.weight.grad(&gradients).is_some());
}

/// The point type converts into a site wherever a dictionary is attached.
#[test]
fn attachments_describe_their_sites() {
    let dictionary = lossless(4);
    let point: Point<3> = LAYER.residual_post();
    let attached = AttachedDictionary::new(&dictionary, point.clone());
    assert_eq!(attached.source(), &point.clone().into());
    assert_eq!(attached.target(), attached.source());
    let between = AttachedDictionary::between(&dictionary, LAYER.mlp_input(), point.clone());
    assert_eq!(between.target(), &point.into());
}

/// The shared input helper really contains padding.
#[test]
fn the_small_model_is_padded() {
    let input: CausalLmInput<Cpu> = padded_input();
    let mask = input.token_mask.unwrap().into_tensor();
    assert_eq!(mask.int().sum().into_scalar(), 6);
}
