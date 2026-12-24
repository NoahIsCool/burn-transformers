//! Configuration limits, serialization, and lazily initialized modules.

use super::*;
use crate::dictionary::test_support::{Cpu, assert_close, every_rule, values};

/// Counts and kernel widths outside their documented ranges are refused by name.
#[test]
fn activation_rules_check_their_parameters() {
    let refused = [
        FeatureActivation::TopK { k: 0 },
        FeatureActivation::TopK { k: 9 },
        FeatureActivation::BatchTopK { k: 0 },
        FeatureActivation::BatchTopK { k: 9 },
        FeatureActivation::GroupMax { groups: 0 },
        FeatureActivation::GroupMax { groups: 3 },
        FeatureActivation::JumpRelu { bandwidth: 0.0 },
        FeatureActivation::JumpRelu {
            bandwidth: f64::NAN,
        },
        FeatureActivation::JumpRelu {
            bandwidth: f64::INFINITY,
        },
    ];
    for activation in refused {
        let error = SparseAutoencoderConfig::new(4, 8, activation)
            .validate()
            .unwrap_err()
            .to_string();
        assert!(error.contains("dictionary.activation"), "{error}");
    }
    for activation in every_rule() {
        SparseAutoencoderConfig::new(4, 8, activation)
            .validate()
            .unwrap();
    }
}

/// Every width must be positive, and the error names the one that is not.
#[test]
fn empty_widths_are_refused_by_name() {
    let rule = FeatureActivation::Relu;
    let message = |error: Error| error.to_string();
    let autoencoder = |width, features| {
        message(
            SparseAutoencoderConfig::new(width, features, rule)
                .validate()
                .unwrap_err(),
        )
    };
    assert!(autoencoder(0, 8).contains("dictionary.width"));
    assert!(autoencoder(4, 0).contains("dictionary.features"));
    let output = TranscoderConfig::new(4, 8, rule).with_output_width(0);
    assert!(message(output.validate().unwrap_err()).contains("dictionary.output_width"));
    let layers = CrossLayerTranscoderConfig {
        width: 4,
        layers: 0,
        features_per_layer: 8,
        activation: rule,
        skip: false,
    };
    assert!(message(layers.validate().unwrap_err()).contains("dictionary.layers"));
}

/// The decoder bias can only be subtracted from an activation of its own width.
#[test]
fn decoder_bias_subtraction_needs_equal_widths() {
    let config = TranscoderConfig::new(4, 8, FeatureActivation::Relu)
        .with_input(InputPolicy::subtracting_decoder_bias());
    config.validate().unwrap();
    let error = config.with_output_width(5).validate().unwrap_err();
    assert!(
        error.to_string().contains("cannot be subtracted"),
        "{error}"
    );
}

/// The unbiased deviation of a single channel does not exist.
#[test]
fn layer_normalization_needs_two_channels() {
    let policy = InputPolicy {
        normalization: InputNormalization::LayerNorm,
        ..InputPolicy::default()
    };
    let config =
        |width| SparseAutoencoderConfig::new(width, 8, FeatureActivation::Relu).with_input(policy);
    config(2).validate().unwrap();
    assert!(config(1).validate().is_err());
}

/// Rules without a published cross-layer format are refused.
#[test]
fn cross_layer_configurations_limit_the_rules() {
    for activation in every_rule() {
        let config = CrossLayerTranscoderConfig {
            width: 4,
            layers: 2,
            features_per_layer: 8,
            activation,
            skip: false,
        };
        let refused = matches!(
            activation,
            FeatureActivation::Gated | FeatureActivation::BatchTopK { .. }
        );
        assert_eq!(config.validate().is_err(), refused, "{activation:?}");
    }
}

/// Configurations survive JSON and come back from the module they built.
#[test]
fn configurations_round_trip() {
    let device = Default::default();
    for activation in every_rule() {
        let config = SparseAutoencoderConfig::new(4, 8, activation);
        let json = serde_json::to_string(&config).unwrap();
        assert_eq!(
            serde_json::from_str::<SparseAutoencoderConfig>(&json).unwrap(),
            config
        );
        assert_eq!(config.init::<Cpu>(&device).unwrap().config(), config);
        let config = TranscoderConfig::new(4, 8, activation)
            .with_output_width(6)
            .with_skip(true);
        assert_eq!(config.init::<Cpu>(&device).unwrap().config(), config);
    }
    let config = CrossLayerTranscoderConfig {
        width: 3,
        layers: 2,
        features_per_layer: 8,
        activation: FeatureActivation::jump_relu(),
        skip: true,
    };
    let module = config.init::<Cpu>(&device).unwrap();
    assert_eq!(module.config().unwrap(), config);
}

/// Initialization allocates nothing until a parameter is read.
#[test]
fn parameters_are_created_on_first_use() {
    let module = SparseAutoencoderConfig::new(4, 8, FeatureActivation::Gated)
        .init::<Cpu>(&Default::default())
        .unwrap();
    assert_eq!((module.width(), module.features()), (4, 8));
    assert!(!module.encoder.weight.is_initialized());
    assert!(!module.decoder.weight.is_initialized());
    let _ = module.decoder.weight.val();
    assert!(module.decoder.weight.is_initialized());
    assert!(!module.encoder.weight.is_initialized());
}

/// A fresh autoencoder reads each unit decoder direction with its own encoder column.
#[test]
fn a_fresh_autoencoder_is_tied_and_unit_norm() {
    let module = SparseAutoencoderConfig::new(5, 8, FeatureActivation::Relu)
        .init::<Cpu>(&Default::default())
        .unwrap();
    assert_close(&values(module.decoder_norms()), &[1.0; 8], 1e-6);
    assert_eq!(
        values(module.encoder.weight.val().transpose()),
        values(module.decoder.weight.val())
    );
    assert_eq!(values(module.encoder.bias.val()), [0.0; 8]);
}

/// A fresh transcoder predicts zero whatever it reads.
#[test]
fn a_fresh_transcoder_predicts_zero() {
    let device = Default::default();
    let module = TranscoderConfig::new(5, 8, FeatureActivation::Relu)
        .with_output_width(3)
        .with_skip(true)
        .init::<Cpu>(&device)
        .unwrap();
    let prediction = module
        .predict(burn::tensor::Tensor::ones([1, 2, 5], &device))
        .unwrap();
    assert_eq!(values(prediction), [0.0; 6]);
}
