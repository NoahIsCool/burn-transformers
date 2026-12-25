//! Cross-layer predictions, online passes, and edits against nested sums over layers.

use burn::{
    module::Param,
    record::{BinBytesRecorder, FullPrecisionSettings, Recorder},
    tensor::{DType, TensorData},
};

use super::*;
use crate::dictionary::test_support::{
    Cpu, F32_TOLERANCE, Matrix, Reference, assert_close, matrix, tensor, upload, values,
};

/// Channels of every activation.
const WIDTH: usize = 4;
/// Features read at each layer.
const FEATURES: usize = 8;
/// Model layers.
const LAYERS: usize = 3;
/// Tokens of the test activations, as two sequences of three.
const TOKENS: usize = 6;

/// Host copy of a cross-layer transcoder.
struct CrossLayerReference {
    /// Encoder, output bias, and skip matrix of each layer.
    layers: Vec<Reference>,
    /// `D_ℓ[feature][offset · channel]` of each layer.
    decoders: Vec<Matrix>,
}

impl CrossLayerReference {
    /// Seeded parameters for one rule.
    fn new(activation: FeatureActivation, skip: bool) -> Self {
        let layers = (0..LAYERS)
            .map(|layer| {
                let seed = 100 * (layer as u64 + 1);
                let widths = [WIDTH, FEATURES, WIDTH];
                let layer = Reference::new(seed, widths, activation, InputPolicy::default());
                if skip {
                    layer.with_skip(seed + 50)
                } else {
                    layer
                }
            })
            .collect();
        let decoders = (0..LAYERS)
            .map(|layer| matrix(900 + layer as u64, FEATURES, (LAYERS - layer) * WIDTH))
            .collect();
        Self { layers, decoders }
    }

    /// Uploads the parameters.
    fn module<B: Backend>(&self) -> CrossLayerTranscoder<B> {
        let config = CrossLayerTranscoderConfig {
            width: WIDTH,
            layers: LAYERS,
            features_per_layer: FEATURES,
            activation: self.layers[0].activation,
            skip: self.layers[0].skip.is_some(),
        };
        let mut module = config.init::<B>(&B::Device::default()).unwrap();
        for (layer, source) in module.layers.iter_mut().enumerate() {
            let single = self.layers[layer].transcoder::<B>(DType::F32);
            source.encoder = single.encoder;
            source.bias = single.decoder.bias;
            source.skip = single.skip;
            let decoder = upload::<B>(&self.decoders[layer], DType::F32);
            source.decoder = Param::from_tensor(decoder.reshape([FEATURES, LAYERS - layer, WIDTH]));
        }
        module
    }

    /// Features of every layer and token after `change`.
    fn features(
        &self,
        inputs: &[Matrix],
        change: impl Fn(usize, Vec<f64>) -> Vec<f64>,
    ) -> Vec<Matrix> {
        inputs
            .iter()
            .enumerate()
            .map(|(layer, tokens)| {
                tokens
                    .iter()
                    .map(|token| change(layer, self.layers[layer].token(token).features))
                    .collect()
            })
            .collect()
    }

    /// `Σ_{ℓ ≤ m} f_ℓ D_ℓ[m − ℓ] + b_m + x_m W_skip` for every output layer `m`.
    fn predictions(&self, inputs: &[Matrix], features: &[Matrix]) -> Vec<Vec<f64>> {
        (0..LAYERS)
            .map(|target| {
                (0..TOKENS)
                    .flat_map(|token| {
                        let skip = self.layers[target].skip_term(&inputs[target][token]);
                        (0..WIDTH).map(move |channel| (token, channel, skip[channel]))
                    })
                    .map(|(token, channel, skip)| {
                        let written = (0..=target)
                            .map(|layer| {
                                features[layer][token]
                                    .iter()
                                    .zip(&self.decoders[layer])
                                    .map(|(value, row)| {
                                        value * row[(target - layer) * WIDTH + channel]
                                    })
                                    .sum::<f64>()
                            })
                            .sum::<f64>();
                        written + self.layers[target].decoder_bias[channel] + skip
                    })
                    .collect()
            })
            .collect()
    }
}

/// One activation per layer.
fn activations(seed: u64) -> Vec<Matrix> {
    (0..LAYERS as u64)
        .map(|layer| matrix(seed + layer, TOKENS, WIDTH))
        .collect()
}

/// Uploads one activation per layer as `[2, 3, 4]`.
fn upload_all(activations: &[Matrix]) -> Vec<Tensor<Cpu, 3>> {
    activations
        .iter()
        .map(|tokens| tensor(&tokens.concat(), [2, TOKENS / 2, WIDTH], DType::F32))
        .collect()
}

/// Rules that cross-layer files can hold.
fn rules() -> [FeatureActivation; 4] {
    [
        FeatureActivation::Relu,
        FeatureActivation::TopK { k: 3 },
        FeatureActivation::GroupMax { groups: 2 },
        FeatureActivation::jump_relu(),
    ]
}

/// Every output is the sum over its own and all earlier layers.
#[test]
fn predictions_match_the_triangular_sum() {
    let (inputs, targets) = (activations(60), activations(70));
    for rule in rules() {
        for skip in [false, true] {
            let reference = CrossLayerReference::new(rule, skip);
            let module = reference.module::<Cpu>();
            let features = reference.features(&inputs, |_, features| features);
            let expected = reference.predictions(&inputs, &features);
            let output = module
                .forward(&upload_all(&inputs), &upload_all(&targets), None)
                .unwrap();
            let predictions = module.predict(&upload_all(&inputs)).unwrap();
            for layer in 0..LAYERS {
                let prediction = values(output.predictions[layer].clone());
                assert_close(&prediction, &expected[layer], F32_TOLERANCE);
                assert_eq!(values(predictions[layer].clone()), prediction);
                assert_close(
                    &values(output.features[layer].clone()),
                    &features[layer].concat(),
                    F32_TOLERANCE,
                );
                let errors = targets[layer]
                    .concat()
                    .iter()
                    .zip(&expected[layer])
                    .map(|(target, prediction)| target - prediction)
                    .collect::<Vec<_>>();
                assert_close(
                    &values(output.errors[layer].clone()),
                    &errors,
                    F32_TOLERANCE,
                );
                let input = upload_all(&inputs)[layer].clone();
                assert_eq!(
                    values(module.encode(layer, input.clone()).unwrap()),
                    values(output.features[layer].clone())
                );
                let sparse = module.encode_sparse(layer, input, None).unwrap();
                assert_eq!(
                    values(sparse.to_dense::<Cpu>(&Default::default())),
                    values(output.features[layer].clone())
                );
            }
        }
    }
}

/// Edits of several layers change every later output, and the two passes agree on the change.
#[test]
fn edits_reach_every_later_layer() {
    let inputs = activations(80);
    let edits = [
        LayerFeatureEdit {
            layer: 0,
            edit: FeatureEdit::add(2, 1.5),
        },
        LayerFeatureEdit {
            layer: 1,
            edit: FeatureEdit::ablate(5),
        },
    ];
    for rule in rules() {
        let reference = CrossLayerReference::new(rule, true);
        let module = reference.module::<Cpu>();
        let clean = reference.features(&inputs, |_, features| features);
        let edited = reference.features(&inputs, |layer, mut features| {
            match layer {
                0 => features[2] += 1.5,
                1 => features[5] = 0.0,
                _ => {}
            }
            features
        });
        let before = reference.predictions(&inputs, &clean);
        let after = reference.predictions(&inputs, &edited);
        let mut complete = CrossLayerPass::new(&module, &edits, None).unwrap();
        let mut effects = CrossLayerPass::edit_effects(&module, &edits, None).unwrap();
        for (layer, input) in upload_all(&inputs).into_iter().enumerate() {
            complete.read(layer, input.clone()).unwrap();
            let prediction = complete.prediction(layer).unwrap();
            assert_close(&values(prediction), &after[layer], F32_TOLERANCE);
            effects.read(layer, input).unwrap();
            let effect = effects.effect(layer).unwrap().expect("layer 0 is edited");
            let change = after[layer]
                .iter()
                .zip(&before[layer])
                .map(|(after, before)| after - before)
                .collect::<Vec<_>>();
            assert_close(&values(effect), &change, F32_TOLERANCE);
        }
    }
}

/// Layers before the first edited one report that nothing changes.
#[test]
fn unedited_layers_have_no_effect() {
    let module = CrossLayerReference::new(FeatureActivation::Relu, false).module::<Cpu>();
    let edits = [LayerFeatureEdit {
        layer: 1,
        edit: FeatureEdit::scale(0, 2.0),
    }];
    let mut pass = CrossLayerPass::edit_effects(&module, &edits, None).unwrap();
    for (layer, input) in upload_all(&activations(81)).into_iter().enumerate() {
        pass.read(layer, input).unwrap();
        assert_eq!(pass.effect(layer).unwrap().is_some(), layer >= 1);
    }
}

/// Reading layer zero starts over, also after an incomplete pass of other extents.
#[test]
fn a_pass_restarts_at_layer_zero() {
    let module = CrossLayerReference::new(FeatureActivation::Relu, true).module::<Cpu>();
    let inputs = upload_all(&activations(82));
    let expected = module.predict(&inputs).unwrap();
    let mut pass = CrossLayerPass::new(&module, &[], None).unwrap();
    pass.read(0, inputs[0].clone().slice([0..1, 0..2, 0..WIDTH]))
        .unwrap();
    for _ in 0..2 {
        for (layer, input) in inputs.iter().enumerate() {
            pass.read(layer, input.clone()).unwrap();
            assert_eq!(
                values(pass.prediction(layer).unwrap()),
                values(expected[layer].clone())
            );
        }
    }
}

/// Reading or taking layers out of order is refused with the layer that was due.
#[test]
fn passes_enforce_layer_order() {
    let module = CrossLayerReference::new(FeatureActivation::Relu, false).module::<Cpu>();
    let inputs = upload_all(&activations(83));
    let text = |error: Error| error.to_string();
    let mut pass = CrossLayerPass::new(&module, &[], None).unwrap();
    let error = pass.read(1, inputs[1].clone()).unwrap_err();
    assert!(text(error).contains("layer 1 was read when layer 0 was due"));
    assert!(text(pass.prediction(0).unwrap_err()).contains("read the input of layer 0"));
    pass.read(0, inputs[0].clone()).unwrap();
    assert!(pass.effect(0).is_err() && pass.prediction(1).is_err());
    pass.prediction(0).unwrap();
    assert!(text(pass.prediction(0).unwrap_err()).contains("already taken"));
    let short = inputs[1].clone().slice([0..2, 0..1, 0..WIDTH]);
    assert!(text(pass.read(1, short).unwrap_err()).contains("dictionary.inputs"));
    assert!(pass.read(LAYERS, inputs[0].clone()).is_err());
    let mut effects = CrossLayerPass::edit_effects(&module, &[], None).unwrap();
    effects.read(0, inputs[0].clone()).unwrap();
    assert!(text(effects.prediction(0).unwrap_err()).contains("use `effect`"));
}

/// Excluded tokens write nothing to any layer and are zero in every result.
///
/// Their activations, here NaN, reach no rule: ranking rules would refuse to compare them.
#[test]
fn excluded_tokens_are_zero_in_every_layer() {
    let mut poisoned = activations(84);
    for layer in &mut poisoned {
        layer[3] = vec![f64::NAN; WIDTH];
    }
    let mut flags = [[true; 3]; 2];
    flags[1][0] = false;
    let mask = TokenMask::new(Tensor::from_data(
        TensorData::from(flags),
        &Default::default(),
    ));
    let clean = upload_all(&activations(84));
    let poisoned = upload_all(&poisoned);
    for rule in rules() {
        let module = CrossLayerReference::new(rule, true).module::<Cpu>();
        let expected = module.forward(&clean, &clean, None).unwrap();
        let output = module.forward(&poisoned, &poisoned, Some(&mask)).unwrap();
        for layer in 0..LAYERS {
            for (masked, clean, width) in [
                (&output.features, &expected.features, FEATURES),
                (&output.predictions, &expected.predictions, WIDTH),
                (&output.errors, &expected.errors, WIDTH),
            ] {
                let mut clean = values(clean[layer].clone());
                clean[3 * width..4 * width].fill(0.0);
                assert_eq!(values(masked[layer].clone()), clean, "{rule:?}");
            }
        }
    }
}

/// Unknown layers and features, backward writes, and wrong activation counts are refused.
#[test]
fn unsuitable_arguments_are_refused() {
    let reference = CrossLayerReference::new(FeatureActivation::Relu, false);
    let module = reference.module::<Cpu>();
    let direction = module.decoder_direction(1, 6, 2).unwrap();
    assert_close(
        &values(direction),
        &reference.decoders[1][6][WIDTH..2 * WIDTH],
        1e-7,
    );
    assert!(module.decoder_direction(2, 0, 1).is_err());
    assert!(module.decoder_direction(0, FEATURES, 1).is_err());
    assert!(module.decoder_direction(0, 0, LAYERS).is_err());
    let inputs = upload_all(&activations(85));
    assert!(module.encode(LAYERS, inputs[0].clone()).is_err());
    assert!(module.predict(&inputs[..2]).is_err());
    assert!(module.forward(&inputs, &inputs[1..], None).is_err());
    let mut targets = inputs.clone();
    targets[2] = targets[2].clone().slice([0..2, 0..2, 0..WIDTH]);
    let error = module.forward(&inputs, &targets, None).unwrap_err();
    assert!(error.to_string().contains("at layer 2"), "{error}");
    for (layer, edit) in [
        (LAYERS, FeatureEdit::ablate(0)),
        (0, FeatureEdit::ablate(FEATURES)),
    ] {
        let edits = [LayerFeatureEdit { layer, edit }];
        assert!(CrossLayerPass::new(&module, &edits, None).is_err());
    }
    let empty = CrossLayerTranscoder::<Cpu> { layers: Vec::new() };
    assert!(empty.config().is_err() && empty.predict(&[]).is_err());
}

/// A change to the parameters of one layer.
type Change = fn(&mut CrossLayerSource<Cpu>);

/// Casts one parameter to F64.
fn widen<const D: usize>(parameter: &mut Param<Tensor<Cpu, D>>) {
    *parameter = Param::from_tensor(parameter.val().cast(DType::F64));
}

/// Parameters of different dtypes are reported, within one layer and between layers.
#[test]
fn parameters_of_different_dtypes_are_reported() {
    let inputs = upload_all(&activations(86));
    let changes: [(_, Change); 5] = [
        ("dictionary.encoder.threshold", |source| {
            widen(source.encoder.threshold.as_mut().unwrap());
        }),
        ("dictionary.decoder", |source| widen(&mut source.decoder)),
        ("dictionary.bias", |source| widen(&mut source.bias)),
        ("dictionary.skip", |source| {
            widen(source.skip.as_mut().unwrap());
        }),
        ("dictionary.layers.1", |source| {
            widen(&mut source.encoder.weight);
            widen(&mut source.encoder.bias);
            widen(source.encoder.threshold.as_mut().unwrap());
            widen(&mut source.decoder);
            widen(&mut source.bias);
            widen(source.skip.as_mut().unwrap());
        }),
    ];
    let reference = CrossLayerReference::new(FeatureActivation::jump_relu(), true);
    for (name, change) in changes {
        let mut module = reference.module::<Cpu>();
        change(&mut module.layers[1]);
        let error = module.predict(&inputs).unwrap_err().to_string();
        assert!(error.contains(name), "{name}: {error}");
        // Reading one layer needs only that layer's parameters to agree.
        let alone = module.encode(1, inputs[1].clone());
        assert_eq!(alone.is_ok(), name == "dictionary.layers.1", "{name}");
    }
}

/// A change to the layers of a transcoder.
type Rearrangement = fn(&mut CrossLayerTranscoder<Cpu>);

/// Layers that were removed, added, or given another decoder by hand are reported.
#[test]
fn decoders_must_fit_the_layers() {
    let inputs = upload_all(&activations(87));
    let reference = CrossLayerReference::new(FeatureActivation::Relu, false);
    let resized: [(_, _, Rearrangement); 4] = [
        (2, "layers.0.decoder", |module| module.layers.truncate(2)),
        (4, "layers.0.decoder", |module| {
            let last = module.layers[LAYERS - 1].clone();
            module.layers.push(last);
        }),
        (3, "layers.1.decoder", |module| {
            // Vectors for other channels than those of the first layer.
            let decoder = Tensor::zeros([FEATURES, 2, WIDTH + 1], &Default::default());
            module.layers[1].decoder = Param::from_tensor(decoder);
        }),
        (3, "layers.1.decoder", |module| {
            let decoder = Tensor::zeros([FEATURES - 1, 2, WIDTH], &Default::default());
            module.layers[1].decoder = Param::from_tensor(decoder);
        }),
    ];
    for (layers, name, change) in resized {
        let mut module = reference.module::<Cpu>();
        change(&mut module);
        assert_eq!(module.layers.len(), layers);
        let mut inputs = inputs.clone();
        inputs.resize(layers, inputs[0].clone());
        let error = module.predict(&inputs).unwrap_err();
        assert!(matches!(error, Error::Shape { .. }), "{error}");
        assert!(error.to_string().contains(name), "{name}: {error}");
        let source = usize::from(name.contains('1'));
        let error = module.decoder_direction(source, 0, 1).unwrap_err();
        assert!(error.to_string().contains(name), "{name}: {error}");
        // The encoders do not depend on the decoders.
        assert!(module.encode(source, inputs[source].clone()).is_ok());
    }
    // Shortening the decoders too gives a valid transcoder of the first layers.
    let mut module = reference.module::<Cpu>();
    module.layers.truncate(2);
    for (layer, source) in module.layers.iter_mut().enumerate() {
        let decoder = source.decoder.val();
        let decoder = decoder.slice([0..FEATURES, 0..2 - layer, 0..WIDTH]);
        source.decoder = Param::from_tensor(decoder);
    }
    let complete = reference.module::<Cpu>().predict(&inputs).unwrap();
    let shortened = module.predict(&inputs[..2]).unwrap();
    for (complete, shortened) in complete.into_iter().zip(shortened) {
        assert_eq!(values(shortened), values(complete));
    }
}

/// Records hold every layer's encoder, decoder, bias, and skip matrix.
#[test]
fn records_round_trip() {
    let device = Default::default();
    let module = CrossLayerReference::new(FeatureActivation::jump_relu(), true).module::<Cpu>();
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    let bytes = recorder.record(module.clone().into_record(), ()).unwrap();
    let restored = module
        .config()
        .unwrap()
        .init::<Cpu>(&device)
        .unwrap()
        .load_record(recorder.load(bytes, &device).unwrap());
    let inputs = upload_all(&activations(86));
    for (restored, original) in restored
        .predict(&inputs)
        .unwrap()
        .into_iter()
        .zip(module.predict(&inputs).unwrap())
    {
        assert_eq!(values(restored), values(original));
    }
}

/// An early encoder receives gradients from the outputs of all later layers.
#[cfg(feature = "autodiff")]
#[test]
fn gradients_cross_layers() {
    use burn::backend::Autodiff;
    /// The same backend with gradients.
    type Ad = Autodiff<Cpu>;
    let module = CrossLayerReference::new(FeatureActivation::jump_relu(), true).module::<Ad>();
    let inputs = activations(87)
        .iter()
        .map(|tokens| tensor::<Ad, 3>(&tokens.concat(), [2, 3, WIDTH], DType::F32))
        .collect::<Vec<_>>();
    let last = module.predict(&inputs).unwrap().pop().unwrap();
    let gradients = last.square().sum().backward();
    let nonzero = |gradient: Vec<f64>| {
        assert!(gradient.iter().all(|value| value.is_finite()));
        gradient.iter().any(|value| *value != 0.0)
    };
    for (layer, source) in module.layers.iter().enumerate() {
        let weight = source.encoder.weight.val().grad(&gradients).unwrap();
        assert!(nonzero(values(weight)), "encoder {layer}");
        // Only the decoder slice that writes to the last layer is reached.
        let decoder = values(source.decoder.val().grad(&gradients).unwrap());
        let offsets = LAYERS - layer;
        for row in decoder.chunks(offsets * WIDTH) {
            assert!(
                row[..(offsets - 1) * WIDTH]
                    .iter()
                    .all(|value| *value == 0.0)
            );
        }
        assert!(nonzero(decoder), "decoder {layer}");
        let own = source.bias.val().grad(&gradients);
        let skip = source.skip.as_ref().unwrap().val().grad(&gradients);
        let is_last = layer == LAYERS - 1;
        assert_eq!(own.is_some_and(|grad| nonzero(values(grad))), is_last);
        assert_eq!(skip.is_some_and(|grad| nonzero(values(grad))), is_last);
    }
}
