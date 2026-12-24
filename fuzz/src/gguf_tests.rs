//! Tests of the writer that the GGUF harnesses share.

use super::*;

/// A file with a value of every type and two tensors.
fn sample() -> Contents {
    let one = |kind: usize| {
        let bytes = if kind == STRING as usize {
            "é".as_bytes().to_vec()
        } else {
            vec![1; SCALAR_BYTES[kind]]
        };
        (format!("one.{kind}"), Stored::One(kind as u32, bytes))
    };
    let many = |kind: usize| {
        let Stored::One(kind, bytes) = one(kind).1 else {
            unreachable!()
        };
        (format!("many.{kind}"), Stored::Many(kind, vec![bytes; 3]))
    };
    let kinds = || (0..13).filter(|&kind| kind != ARRAY as usize);
    Contents {
        alignment: DEFAULT_ALIGNMENT,
        entries: kinds().map(one).chain(kinds().map(many)).collect(),
        tensors: vec![
            Tensor {
                name: "plain".into(),
                extents: vec![3, 1],
                kind: 0,
                payload: (0..12).collect(),
            },
            Tensor {
                name: "blocks".into(),
                extents: vec![32, 2],
                kind: 2,
                payload: (0..36).collect(),
            },
        ],
    }
}

/// The library reads back what the writer has written, in both versions.
#[test]
fn files_survive_a_round_trip() {
    for version in [2, 3] {
        let written = sample().write(version);
        assert_eq!(Contents::read(&written.bytes), sample());
    }
}

/// The recorded positions are those of the numbers.
#[test]
fn the_positions_of_numbers_are_known() {
    let file = sample().write(3);
    assert_eq!(file.numbers[..3], [(4, 4), (8, 8), (16, 8)]);
    let count = |(position, width): (usize, usize)| {
        let mut bytes = [0; 8];
        bytes[..width].copy_from_slice(&file.bytes[position..position + width]);
        u64::from_le_bytes(bytes)
    };
    assert_eq!(count(file.numbers[1]), 2);
    assert_eq!(count(file.numbers[2]), sample().entries.len() as u64);
    assert_eq!(count(file.numbers[3]), "one.0".len() as u64);
}

/// The decoder understands padding and both special symbols.
#[test]
fn base64_is_decoded() {
    assert_eq!(from_base64("R0dVRg=="), b"GGUF");
    assert_eq!(from_base64("+/8="), [0xfb, 0xff]);
    assert!(from_base64("").is_empty());
}
