//! Deterministic regression seeds for the dictionary-file fuzz harness.

use super::*;

/// Input that overwrites `new` at `position` in one file of a case.
fn overwrite(case: usize, file: usize, position: u16, new: &[u8]) -> Vec<u8> {
    let mut input = vec![case as u8, file as u8, 1];
    input.extend(position.to_le_bytes());
    input.extend(new);
    input
}

/// Every golden dictionary loads undamaged and reproduces its reference outputs.
///
/// Without this, a harness that builds the folders wrongly would see nothing
/// but refusals.
#[test]
fn undamaged_dictionaries_reproduce_their_reference() {
    assert!(CASES.len() >= 25);
    for (index, case) in CASES.iter().enumerate() {
        let outputs = exercise(&overwrite(index, 0, 0, &[])).unwrap();
        assert_eq!(outputs.len(), case.outputs.len());
        for (output, expected) in outputs.iter().zip(&case.outputs) {
            assert_eq!(output.len(), expected.len());
            for (value, expected) in output.iter().zip(expected) {
                // The F32 tolerance of all goldens on Flex.
                assert!((value - expected).abs() <= 1e-5, "{value} != {expected}");
            }
        }
    }
}

/// All three kinds of damage reach the loaders, and refusals are errors.
#[test]
fn damage_is_applied_as_documented() {
    for (index, _) in CASES.iter().enumerate() {
        let index = index as u8;
        assert!(exercise(&[index, 0, 0, 0, 0]).is_err(), "an empty file");
        assert!(
            exercise(&[index, 0, 2, 40, 0]).is_err(),
            "a file cut off after 40 bytes"
        );
        assert!(
            exercise(&overwrite(index.into(), 0, 0, &[0xFF; 8])).is_err(),
            "an invalid start"
        );
    }
}

/// Pseudo-random damage never panics; most of it is refused, and some accepted.
#[test]
fn pseudo_random_damage_never_panics() {
    let mut accepted = 0;
    let inputs = crate::lcg_inputs(0x5AE, 600, 9);
    for input in &inputs {
        accepted += usize::from(exercise(input).is_ok());
    }
    assert!(
        (1..inputs.len() / 2).contains(&accepted),
        "{accepted} of {} accepted",
        inputs.len()
    );
}

/// Committed seeds keep their meaning: the first four are accepted, the last two refused.
#[test]
fn committed_seeds_pass() {
    for accepted in [
        &include_bytes!("../seeds/dictionary_files/npz-intact")[..],
        &include_bytes!("../seeds/dictionary_files/saelens-config")[..],
        &include_bytes!("../seeds/dictionary_files/circuit-tracer-yaml")[..],
        &include_bytes!("../seeds/dictionary_files/cross-layer-intact")[..],
    ] {
        exercise(accepted).unwrap();
    }
    for refused in [
        &include_bytes!("../seeds/dictionary_files/npz-directory")[..],
        &include_bytes!("../seeds/dictionary_files/safetensors-header")[..],
    ] {
        assert!(exercise(refused).is_err());
    }
}
