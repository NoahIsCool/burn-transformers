//! Deterministic regression seeds for the decode-state file fuzz harness.

use super::*;

/// Committed seeds keep their meaning: three valid files, then damage behind a repaired prefix.
#[test]
fn committed_seeds_pass() {
    for (seed, accepted) in [
        (
            &include_bytes!("../seeds/decode_state_files/ring")[..],
            true,
        ),
        (
            &include_bytes!("../seeds/decode_state_files/latent-recurrent")[..],
            true,
        ),
        (
            &include_bytes!("../seeds/decode_state_files/other-geometry")[..],
            false,
        ),
        (
            &include_bytes!("../seeds/decode_state_files/damaged-header")[..],
            false,
        ),
    ] {
        assert_eq!(exercise(seed), accepted, "{seed:?}");
    }
    exercise(&[]);
    exercise(&[255; 128]);
}

/// Damage that keeps the file's meaning is accepted, so acceptance is not just byte equality.
#[test]
fn reformatted_headers_still_load() {
    let geometry = Geometry {
        rows: 2,
        capacity: 4,
        storage: KvCacheStorage::Full,
        window: 4,
        latent: false,
        recurrent: false,
    };
    let state = geometry.filled(&mut Bytes::new(&[3, 1]));
    let original = saved(&state);
    let header = u64::from_le_bytes(original[..8].try_into().unwrap()) as usize;
    let mut file = original.clone();
    // A space after the opening brace.
    file.insert(9, b' ');
    repair_prefix(&mut file, original.len() - 8 - header);
    let mut receiver = geometry.allocate();
    receiver
        .read_from(Cursor::new(&file), MODEL)
        .expect("equivalent header");
    assert_eq!(saved(&receiver), original);
}

/// Pseudo-random inputs reach both outcomes, with and without edits.
#[test]
fn pseudo_random_inputs_keep_the_contract() {
    let inputs = crate::lcg_inputs(0x7374_6174, 2048, 64);
    let accepted = inputs.iter().filter(|input| exercise(input)).count();
    assert!(accepted > 0 && accepted < inputs.len(), "{accepted}");
}
