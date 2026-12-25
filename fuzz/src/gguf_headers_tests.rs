//! Deterministic regression seeds for the GGUF header harness.

use std::collections::BTreeSet;

use transformers::checkpoint::gguf::GgufTensorType;

use super::*;

/// A file with one entry and two tensors.
fn sample() -> Contents {
    let tensor = |name: &str, extents: &[u64], kind, bytes| Tensor {
        name: name.into(),
        extents: extents.to_vec(),
        kind,
        payload: vec![1; bytes],
    };
    Contents {
        alignment: DEFAULT_ALIGNMENT,
        entries: vec![("flags".into(), Stored::Many(7, vec![vec![1], vec![0]]))],
        tensors: vec![
            tensor("scalar", &[], 0, 4),
            tensor("blocks", &[64, 3], 2, 108),
        ],
    }
}

/// The copied table has the geometry that the library uses.
#[test]
fn the_type_table_is_complete() {
    assert_eq!(GgufTensorType::all().count(), TYPES.len());
    for (number, scalars, size) in TYPES {
        let kind = GgufTensorType::from_id(number).unwrap();
        assert_eq!((kind.block_elements(), kind.block_bytes()), (scalars, size));
    }
}

/// Both parsers accept a valid file and refuse it wherever it is cut.
#[test]
fn a_cut_file_is_refused() {
    let file = sample().write(3).bytes;
    assert!(check(&file, &ArtifactLimits::default()));
    for length in 0..file.len() {
        assert!(!check(&file[..length], &ArtifactLimits::default()));
    }
}

/// Every number of a file takes every boundary value.
#[test]
fn boundary_values_are_judged_alike() {
    let written = sample().write(3);
    let mut outcomes = BTreeSet::new();
    for &(start, width) in &written.numbers {
        for value in BOUNDARIES {
            let mut file = written.bytes.clone();
            file[start..start + width].copy_from_slice(&value.to_le_bytes()[..width]);
            outcomes.insert(check(&file, &ArtifactLimits::default()));
        }
    }
    // Some boundary values are the original ones.
    assert_eq!(outcomes.len(), 2);
}

/// A number that differs from itself does not confuse the comparison.
#[test]
fn a_nan_is_read_like_any_number() {
    let mut contents = sample();
    let nan = f32::NAN.to_le_bytes().to_vec();
    contents.entries.push(("nan".into(), Stored::One(6, nan)));
    assert!(check(&contents.write(3).bytes, &ArtifactLimits::default()));
}

/// Limits are judged alike as well, and bind exactly.
#[test]
fn limits_bind_exactly() {
    let file = sample().write(3).bytes;
    let header = reference(&file, &ArtifactLimits::default()).unwrap();
    let limits = |bytes: usize, tensors, entries, rank| ArtifactLimits {
        max_header_bytes: bytes as u64,
        max_tensors: tensors,
        max_metadata_entries: entries,
        max_rank: rank,
        ..ArtifactLimits::default()
    };
    let bytes = header.header_bytes;
    assert!(check(&file, &limits(bytes, 2, 1, 2)));
    for tight in [
        limits(bytes - 1, 2, 1, 2),
        limits(bytes, 1, 1, 2),
        limits(bytes, 2, 0, 2),
        limits(bytes, 2, 1, 1),
    ] {
        assert!(!check(&file, &tight));
    }
}

/// Dimensions with which ggml pads a shape do not count towards its rank.
#[test]
fn padding_is_not_part_of_a_shape() {
    let mut contents = sample();
    let limits = ArtifactLimits {
        max_rank: 1,
        ..ArtifactLimits::default()
    };
    for (extents, accepted) in [
        (&[96][..], true),
        (&[96, 1, 1, 1], true),
        (&[32, 3, 1, 1], false),
        (&[32, 1, 3], false),
    ] {
        contents.tensors[1].extents = extents.to_vec();
        contents.tensors[1].payload = vec![1; 54];
        let file = contents.write(3).bytes;
        assert!(check(&file, &ArtifactLimits::default()), "{extents:?}");
        assert_eq!(check(&file, &limits), accepted, "{extents:?}");
    }
}

/// Committed seeds keep their meaning.
#[test]
fn committed_seeds_pass() {
    for seed in [
        &include_bytes!("../seeds/gguf_headers/raw-empty")[..],
        &include_bytes!("../seeds/gguf_headers/written-blocks")[..],
        &include_bytes!("../seeds/gguf_headers/written-alignment")[..],
    ] {
        assert!(exercise(seed), "{seed:?}");
    }
    let damaged = include_bytes!("../seeds/gguf_headers/written-damaged");
    assert!(!exercise(damaged));
    exercise(&[]);
    exercise(&[255; 128]);
}

/// Pseudo-random inputs produce accepted and refused files.
#[test]
fn pseudo_random_inputs_agree_with_the_reference() {
    let inputs = crate::lcg_inputs(0x6767_7566, 2048, 96);
    let outcomes: BTreeSet<_> = inputs
        .iter()
        .map(|input| (input[0] >= WRITTEN, exercise(input)))
        .collect();
    // Random bytes are never a raw header.
    assert_eq!(
        outcomes.into_iter().collect::<Vec<_>>(),
        [(false, false), (true, false), (true, true)]
    );
}
