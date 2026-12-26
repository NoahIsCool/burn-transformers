//! Deterministic tests of the FP8 harness: its oracle, its seeds, and generated inputs.

use super::*;

/// The oracle's scalars agree with values that follow from the formats.
#[test]
fn scalars_follow_their_definitions() {
    assert_eq!(code_value(0x7E), Some(448.0));
    assert_eq!(code_value(0x81), Some(-(2_f64.powi(-9))));
    assert_eq!(code_value(0x38), Some(1.0));
    assert_eq!(
        code_value(0x80).map(f64::to_bits),
        Some((-0.0_f64).to_bits())
    );
    assert_eq!([0x7F, 0xFF].map(code_value), [None; 2]);
    assert_eq!(half_value(0x3C01), 1.0 + 2_f64.powi(-10));
    assert_eq!(half_value(0x8001), -(2_f64.powi(-24)));
    assert_eq!(half_value(0xFC00), f64::NEG_INFINITY);

    let (bf16, f16) = (TensorDType::BF16, TensorDType::F16);
    // Halfway between two numbers the even one wins, below and above.
    assert_eq!(rounded(1.0 + 2_f64.powi(-8), bf16), 1.0);
    assert_eq!(
        rounded(1.0 + 3.0 * 2_f64.powi(-8), bf16),
        1.0 + 2_f64.powi(-6)
    );
    assert_eq!(rounded(3.0 * 2_f64.powi(-25), f16), 2_f64.powi(-23));
    assert_eq!(rounded(-65520.0, f16), f64::NEG_INFINITY);
    assert_eq!(rounded(65519.0, f16), 65504.0);
    assert_eq!(rounded(f64::from(f32::MAX), bf16), f64::INFINITY);
}

/// Scales keep their value in every dtype that holds it.
#[test]
fn stored_scales_have_the_drawn_value() {
    for dtype in [Dtype::F32, Dtype::BF16, Dtype::F16, Dtype::F8_E8M0] {
        for value in [0.5_f32, 2.0, 2_f32.powi(-12)] {
            let stored = Stored {
                name: "scale".into(),
                dtype,
                shape: vec![1],
                bytes: stored_scale(value.to_bits(), dtype),
            };
            assert_eq!(stored.scales().unwrap(), [f64::from(value)], "{dtype:?}");
        }
    }
}

/// Committed seeds keep their meaning: four checkpoints that load, and four that do not.
#[test]
fn committed_seeds_keep_their_meaning() {
    for seed in [
        &include_bytes!("../seeds/fp8_matrices/cut-off-blocks")[..],
        &include_bytes!("../seeds/fp8_matrices/one-scale")[..],
        &include_bytes!("../seeds/fp8_matrices/usual-blocks")[..],
        &include_bytes!("../seeds/fp8_matrices/size-in-text-config")[..],
    ] {
        assert!(exercise(seed), "{seed:?}");
    }
    for seed in [
        &include_bytes!("../seeds/fp8_matrices/nan-code")[..],
        &include_bytes!("../seeds/fp8_matrices/large-scale")[..],
        &include_bytes!("../seeds/fp8_matrices/two-names")[..],
        &include_bytes!("../seeds/fp8_matrices/contradicting-sizes")[..],
    ] {
        assert!(!exercise(seed), "{seed:?}");
    }
    exercise(&[]);
    exercise(&[255; 128]);
}

/// Pseudo-random inputs reach every outcome under every kind of block size.
#[test]
fn pseudo_random_inputs_agree_with_the_oracle() {
    let mut outcomes = BTreeMap::new();
    for input in crate::lcg_inputs(0x6670_3865, 1024, 640) {
        let accepted = exercise(&input);
        let kind = match input[0] {
            0..8 | 16..32 => "not stated",
            8..16 => "in `text_config`",
            32..64 => "null",
            64..72 => "invalid",
            _ => "stated",
        };
        *outcomes.entry((kind, accepted)).or_insert(0) += 1;
    }
    // An invalid size is always refused, and every other kind has both outcomes.
    assert_eq!(outcomes.len(), 9, "{outcomes:?}");
    assert!(!outcomes.contains_key(&("invalid", true)));
    let accepted: i32 = outcomes
        .iter()
        .filter(|((_, loaded), _)| *loaded)
        .map(|(_, n)| n)
        .sum();
    assert!(accepted > 300, "{outcomes:?}");
}
