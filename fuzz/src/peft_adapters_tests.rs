//! Deterministic regression seeds for the adapter-folder fuzz harness.

use super::*;

/// Modules 1 and 4, then the stacked experts, all in F32 without fault.
const SOUND: [u8; 16] = [2, 1, 2, 0, 1, 2, 0, 0, 1, 0, 6, 15, 0b101_0010, 0, 0, 0];

/// Returns [`SOUND`] with another fault selector.
fn with_fault(selector: u8) -> Vec<u8> {
    let mut input = SOUND.to_vec();
    input[11] = selector;
    input
}

/// The seed covers exceptions, a layer restriction and two wrapped parameters.
#[test]
fn a_sound_folder_is_accepted() {
    let mut bytes = Bytes::new(&SOUND[1..]);
    let options = Options::decode(&mut bytes);
    assert_eq!(options.rank, 2);
    assert_eq!(options.ranks, [(2, 1)]);
    assert_eq!(options.parameters.len(), 2);
    let names: Vec<String> = modules(&mut Bytes::new(&SOUND[12..]), &options, None)
        .into_iter()
        .map(|module| module.factors[0].name.clone())
        .collect();
    assert_eq!(
        names,
        [
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
            "base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight",
            "base_model.model.model.layers.0.mlp.experts.base_layer.lora_A.weight",
            "base_model.model.model.layers.0.mlp.experts.lora_A.weight",
        ]
    );
    assert!(exercise(&SOUND));
}

/// Every fault makes the same folder unacceptable.
#[test]
fn every_fault_is_refused() {
    for (selector, fault) in (0_u8..).zip(FAULTS) {
        assert!(!exercise(&with_fault(selector)), "{fault:?}");
    }
}

/// Raw options and raw names reach both outcomes.
#[test]
fn raw_modes_accept_and_refuse() {
    assert!(exercise(
        b"\0{\"peft_type\":\"LORA\",\"r\":2,\"lora_alpha\":4}"
    ));
    assert!(!exercise(
        b"\0{\"peft_type\":\"LORA\",\"r\":2,\"use_dora\":true}"
    ));
    assert!(!exercise(b"\0{\"peft_type\":\"LORA\",\"r\":2"));
    assert!(exercise(b"\x01model.layers.0.self_attn.q_proj"));
    assert!(!exercise(b"\x01"));
    assert!(!exercise(b"\x01x.base_layer"));
}

/// The rules of the patterns are those of the expressions on every name of the harness.
#[test]
fn written_rules_match_the_names_they_describe() {
    let matches = |pattern: usize| -> Vec<&str> {
        let names = MODULES.into_iter();
        names.filter(|name| PATTERNS[pattern].1(name)).collect()
    };
    assert_eq!(matches(0), [MODULES[1], MODULES[4], MODULES[5]]);
    assert_eq!(matches(1), [MODULES[1], MODULES[4]]);
    assert_eq!(matches(2), [MODULES[2], MODULES[3], MODULES[4]]);
    assert_eq!(matches(3), ["lm_head"]);
    assert_eq!(matches(4), [MODULES[2]]);
    assert!(matches(5).is_empty());
    assert_eq!(matches(6), MODULES);
}

/// Committed seeds and boundary inputs keep their meaning.
#[test]
fn committed_seeds_pass() {
    for seed in [
        &include_bytes!("../seeds/peft_adapters/stacked-experts")[..],
        &include_bytes!("../seeds/peft_adapters/raw-options")[..],
        &include_bytes!("../seeds/peft_adapters/raw-name")[..],
    ] {
        assert!(exercise(seed));
    }
    exercise(&[]);
    exercise(&[255; 128]);
}

/// Pseudo-random inputs reach acceptance and refusal often enough to mean something.
#[test]
fn pseudo_random_folders_follow_the_prediction() {
    let inputs = crate::lcg_inputs(0x7065_6674, 1024, 48);
    let accepted = inputs.iter().filter(|input| exercise(input)).count();
    assert!((256..=896).contains(&accepted), "{accepted}");
}
