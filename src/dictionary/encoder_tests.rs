//! Column reads, feature rescaling, and unusable or missing parameters.

use burn::tensor::quantization::QuantScheme;

use super::*;
use crate::dictionary::{
    InputPolicy,
    test_support::{
        Cpu, F32_TOLERANCE, Reference, assert_close, every_rule, matrix, tensor, upload, values,
    },
};

/// Encoder with seeded parameters for one rule.
fn encoder(activation: FeatureActivation) -> FeatureEncoder<Cpu> {
    Reference::new(21, [4, 8, 4], activation, InputPolicy::default())
        .autoencoder(DType::F32)
        .encoder
}

/// Reading chosen features equals choosing columns of the complete result, for every rule.
#[test]
fn column_reads_equal_the_full_encoding() {
    let rows = upload::<Cpu>(&matrix(22, 5, 4), DType::F32);
    let wanted = [6, 0, 6, 3];
    for activation in every_rule() {
        let encoder = encoder(activation);
        let full = encoder.encode(rows.clone(), 0).unwrap();
        let expected = values(full.clone().into_dense(8))
            .chunks(8)
            .flat_map(|row| wanted.map(|feature| row[feature]))
            .collect::<Vec<_>>();
        let direct = encoder.encode_columns(rows.clone(), &wanted, 0).unwrap();
        assert_eq!(direct.dims(), [5, 4]);
        assert_close(&values(direct), &expected, F32_TOLERANCE);
        assert_eq!(values(full.columns(&wanted).unwrap()), expected);
    }
}

/// Rescaling multiplies each feature and leaves the gated logarithmic scale alone.
#[test]
fn scaled_features_are_multiples() {
    let rows = upload::<Cpu>(&matrix(23, 6, 4), DType::F32);
    let norms = [0.5, 1.0, 2.0, 0.25, 3.0, 1.5, 1.0, 0.75];
    for activation in [
        FeatureActivation::Relu,
        FeatureActivation::jump_relu(),
        FeatureActivation::Gated,
    ] {
        let encoder = encoder(activation);
        let encode = |encoder: &FeatureEncoder<Cpu>| {
            values(encoder.encode(rows.clone(), 0).unwrap().into_dense(8))
        };
        let expected = encode(&encoder)
            .chunks(8)
            .flat_map(|row| {
                row.iter()
                    .zip(norms)
                    .map(|(value, norm)| value * norm)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let magnitude = encoder
            .magnitude_scale
            .as_ref()
            .map(|scale| values(scale.val()));
        let scaled = encoder.scale_features(&tensor(&norms, [8], DType::F32));
        assert_close(&encode(&scaled), &expected, F32_TOLERANCE);
        assert_eq!(
            scaled.magnitude_scale.map(|scale| values(scale.val())),
            magnitude
        );
    }
}

/// A module assembled without the parameters of its rule reports which one is missing.
#[test]
fn missing_rule_parameters_are_reported() {
    let rows = upload::<Cpu>(&matrix(24, 2, 4), DType::F32);
    let mut jump = encoder(FeatureActivation::jump_relu());
    jump.threshold = None;
    let error = jump.encode(rows.clone(), 0).unwrap_err().to_string();
    assert!(error.contains("encoder.threshold"), "{error}");
    let mut gated = encoder(FeatureActivation::Gated);
    gated.magnitude_bias = None;
    for error in [
        gated.encode(rows.clone(), 0).unwrap_err(),
        gated.encode_columns(rows, &[1], 0).unwrap_err(),
    ] {
        assert!(error.to_string().contains("encoder.magnitude"), "{error}");
    }
}

/// A packed matrix is refused with its dtype before a kernel that cannot use it runs.
#[test]
fn packed_matrices_are_refused() {
    let mut encoder = encoder(FeatureActivation::Relu);
    let packed = encoder
        .weight
        .val()
        .quantize_dynamic(&QuantScheme::default());
    encoder.weight = Param::from_tensor(packed);
    let error = encoder.dtype().unwrap_err();
    assert!(matches!(error, Error::BackendCapability(_)), "{error}");
    assert!(error.to_string().contains("QFloat"), "{error}");
}

/// Encoder directions are matrix columns, returned as rows.
#[test]
fn directions_are_columns() {
    let encoder = encoder(FeatureActivation::Relu);
    let weight = values(encoder.weight.val());
    let directions = values(encoder.directions(&[7, 2]).unwrap());
    let column = |feature: usize| (0..4).map(move |row| row * 8 + feature);
    let expected = column(7)
        .chain(column(2))
        .map(|index| weight[index])
        .collect::<Vec<_>>();
    assert_eq!(directions, expected);
}
