//! Deterministic regression seeds for the GGUF import harness.

use std::collections::BTreeSet;

use super::*;

/// Every file of the fixtures loads as it is.
#[test]
fn undamaged_files_load() {
    for (index, original) in ORIGINALS.iter().enumerate() {
        let expected = if index < MODELS.len() {
            Outcome::Computed
        } else {
            Outcome::Encoded
        };
        assert_eq!(outcome(&[index as u8, 0]), expected, "{}", original.name);
    }
}

/// Without any one of its entries or tensors a model is refused or still runs.
#[test]
fn single_losses_are_harmless() {
    let model = &ORIGINALS[0].contents;
    let entries: BTreeSet<_> = (0..model.entries.len())
        .map(|index| outcome(&[0, 1, 0, 0, index as u8, 1]))
        .collect();
    // Some entries only describe the file.
    assert_eq!(entries.len(), 2);

    let dropped = |index: usize| outcome(&[0, 1, 160, 0, index as u8, 0, 0, 0]);
    let optional: Vec<_> = (model.tensors.iter().enumerate())
        .filter(|&(index, _)| dropped(index) == Outcome::Computed)
        .map(|(_, tensor)| tensor.name.as_str())
        .collect();
    // The rotary embedding is not scaled then, or the token embedding is also
    // the output layer.
    assert_eq!(optional, ["rope_freqs.weight", "output.weight"]);
}

/// Committed seeds keep their meaning.
#[test]
fn committed_seeds_pass() {
    let model = include_bytes!("../seeds/gguf_imports/model");
    assert_eq!(outcome(model), Outcome::Computed);
    let tokenizer = include_bytes!("../seeds/gguf_imports/tokenizer");
    assert_eq!(outcome(tokenizer), Outcome::Encoded);
    for seed in [
        &include_bytes!("../seeds/gguf_imports/dropped-entry")[..],
        &include_bytes!("../seeds/gguf_imports/swapped-tensors")[..],
    ] {
        assert_eq!(outcome(seed), Outcome::Refused, "{seed:?}");
    }
    exercise(&[]);
    exercise(&[255; 64]);
}

/// Pseudo-random damages lead to every outcome.
#[test]
fn pseudo_random_damages_are_handled() {
    let inputs = crate::lcg_inputs(0x696d_706f, 512, 48);
    let outcomes: BTreeSet<_> = inputs.iter().map(|input| outcome(input)).collect();
    assert_eq!(outcomes.len(), 3, "{outcomes:?}");
}
