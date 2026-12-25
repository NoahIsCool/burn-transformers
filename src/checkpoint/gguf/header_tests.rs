//! Tests for the bounded GGUF header reader.

use proptest::prelude::*;

use super::{super::test_support::GgufBuilder, *};

/// Parses a complete in-memory file under the default limits.
fn read(bytes: &[u8]) -> Result<GgufHeader, GgufError> {
    GgufHeader::read(bytes, bytes.len() as u64, &ArtifactLimits::default())
}

/// Parses a file that must be refused and returns the message.
fn refusal(bytes: &[u8]) -> String {
    read(bytes).expect_err("the file is malformed").to_string()
}

/// A small valid file with every kind of entry and two padded tensors.
fn sample() -> GgufBuilder {
    GgufBuilder::new()
        .string("general.architecture", "llama")
        .u32("llama.block_count", 2)
        .f32("llama.rope.freq_base", 10_000.0)
        .bool("tokenizer.ggml.add_bos_token", true)
        .strings("tokenizer.ggml.tokens", &["a", "", "é"])
        .i32s("tokenizer.ggml.token_type", &[1, -1, 3])
        .f32s("tokenizer.ggml.scores", &[0.5, -1.0])
        .bools("llama.attention.recurrent_layers", &[true, false])
        .raw("small", 0, &[200])
        .raw("wide", 10, &u64::MAX.to_le_bytes())
        .raw("negative", 11, &(-5_i64).to_le_bytes())
        .raw("double", 12, &0.1_f64.to_le_bytes())
        .tensor_f32("first", &[3, 1], &[1.0, 2.0, 3.0])
        .tensor("second", &[2, 32], GgufTensorType::Q4_0, vec![7; 36])
}

/// Values, shapes, and positions survive a round trip in both versions.
#[test]
fn a_valid_file_is_read_exactly() {
    for version in [2, 3] {
        let mut builder = sample();
        builder.version = version;
        let bytes = builder.build();
        let header = read(&bytes).unwrap();
        assert_eq!(header.version(), version);
        assert_eq!(header.alignment(), 32);
        assert_eq!(header.file_bytes(), bytes.len() as u64);

        let metadata = header.metadata();
        assert_eq!(metadata.len(), 12);
        assert!(!metadata.is_empty());
        let value = |key: &str| metadata.get(key).unwrap();
        assert_eq!(value("general.architecture").as_str(), Some("llama"));
        assert_eq!(value("llama.block_count").as_u64(), Some(2));
        assert_eq!(value("llama.rope.freq_base").as_f64(), Some(10_000.0));
        assert_eq!(value("tokenizer.ggml.add_bos_token").as_bool(), Some(true));
        assert_eq!(value("small").as_u64(), Some(200));
        assert_eq!(value("wide").as_u64(), Some(u64::MAX));
        assert_eq!(value("wide").as_i64(), None);
        assert_eq!(value("negative").as_i64(), Some(-5));
        assert_eq!(value("negative").as_u64(), None);
        assert_eq!(value("double").as_f64(), Some(0.1));
        let tokens = value("tokenizer.ggml.tokens").as_array().unwrap();
        assert_eq!(tokens.len(), 3);
        assert_eq!(tokens.string(1), Some(&b""[..]));
        assert_eq!(tokens.string(2), Some("é".as_bytes()));
        assert_eq!(tokens.string(3), None);
        let types = value("tokenizer.ggml.token_type").as_array().unwrap();
        assert_eq!(
            types.iter().map(|v| v.as_i64()).collect::<Vec<_>>(),
            [Some(1), Some(-1), Some(3)]
        );
        assert_eq!(
            metadata.iter().next().unwrap().0,
            "general.architecture",
            "entries keep the file's order"
        );
        assert!(metadata.get("absent").is_none());

        let [first, second] = header.tensors() else {
            panic!("two tensors")
        };
        assert_eq!(
            (first.name.as_str(), &first.shape[..]),
            ("first", &[3, 1][..])
        );
        assert_eq!((first.byte_len, first.elements()), (12, 3));
        assert_eq!((second.byte_len, second.elements()), (36, 64));
        assert_eq!(first.file_offset % 32, 0);
        assert_eq!(second.file_offset, first.file_offset + 32);
        let start = second.file_offset as usize;
        assert_eq!(&bytes[start..start + 36], &[7; 36]);
    }
}

/// A file cut anywhere is refused, and only its padding may be missing.
#[test]
fn every_truncation_is_refused() {
    let bytes = sample().build();
    for length in 0..bytes.len() {
        let result = read(&bytes[..length]);
        assert!(result.is_err(), "{length} of {} bytes", bytes.len());
    }
}

/// A header whose reader ends early reports the missing part, not a panic.
#[test]
fn a_short_reader_is_truncated() {
    let bytes = sample().build();
    let error =
        GgufHeader::read(&bytes[..40], bytes.len() as u64, &ArtifactLimits::default()).unwrap_err();
    assert!(matches!(error, GgufError::Truncated { .. }), "{error}");
}

/// Only little-endian versions 2 and 3 are read.
#[test]
fn magic_version_and_byte_order_are_checked() {
    let mut builder = sample();
    let mut bytes = builder.build();
    bytes[0] = b'X';
    assert!(refusal(&bytes).contains("magic bytes"));
    for version in [0, 1, 4] {
        builder.version = version;
        assert!(refusal(&builder.build()).contains(&format!("version {version} is not supported")));
    }
    builder.version = 3_u32.swap_bytes();
    assert!(refusal(&builder.build()).contains("big-endian"));
}

/// Counts and lengths far beyond the file are refused before any allocation.
#[test]
fn absurd_counts_are_refused() {
    let bytes = sample().build();
    // Tensor count, entry count, and the first key's length.
    for (position, expected) in [
        (8, "tensor count"),
        (16, "entry count"),
        (24, "metadata key"),
    ] {
        for value in [u64::MAX, i64::MAX as u64, 1 << 40] {
            let mut forged = bytes.clone();
            forged[position..position + 8].copy_from_slice(&value.to_le_bytes());
            let message = refusal(&forged);
            assert!(message.contains(expected), "{message}");
        }
    }
    let huge_string = GgufBuilder::new().raw("k", 8, &u64::MAX.to_le_bytes());
    assert!(refusal(&huge_string.build()).contains("ends inside a metadata string"));
    for element in [0_u32, 8, 12] {
        let mut value = element.to_le_bytes().to_vec();
        value.extend_from_slice(&u64::MAX.to_le_bytes());
        let forged = GgufBuilder::new().raw("k", 9, &value);
        assert!(refusal(&forged.build()).contains("ends inside a metadata array"));
    }
}

/// The configured limits bound the header size and all counts.
#[test]
fn configured_limits_apply() {
    let bytes = sample().build();
    let mut limits = ArtifactLimits {
        max_header_bytes: 100,
        ..ArtifactLimits::default()
    };
    let parse = |limits: &ArtifactLimits| {
        GgufHeader::read(&bytes[..], bytes.len() as u64, limits)
            .unwrap_err()
            .to_string()
    };
    assert!(parse(&limits).contains("header size"));
    limits = ArtifactLimits {
        max_tensors: 1,
        ..ArtifactLimits::default()
    };
    assert!(parse(&limits).contains("tensor count 2 exceeds the limit 1"));
    limits = ArtifactLimits {
        max_metadata_entries: 3,
        ..ArtifactLimits::default()
    };
    assert!(parse(&limits).contains("metadata entry count 12 exceeds the limit 3"));
    limits = ArtifactLimits {
        max_rank: 1,
        ..ArtifactLimits::default()
    };
    assert!(parse(&limits).contains("rank 2 exceeds 1"));
}

/// Malformed metadata names the offending entry.
#[test]
fn malformed_metadata_is_refused() {
    let nested = {
        let mut value = 9_u32.to_le_bytes().to_vec();
        value.extend_from_slice(&1_u64.to_le_bytes());
        value
    };
    let truths = {
        let mut value = 7_u32.to_le_bytes().to_vec();
        value.extend_from_slice(&3_u64.to_le_bytes());
        value.extend_from_slice(&[1, 0, 3]);
        value
    };
    let cases: Vec<(GgufBuilder, &str)> = vec![
        (GgufBuilder::new().u32("", 1), "empty"),
        (GgufBuilder::new().u32("a\0b", 1), "NUL"),
        (GgufBuilder::new().u32("a", 1).u32("a", 2), "occurs twice"),
        (
            GgufBuilder::new().raw("a", 13, &[]),
            "unknown value type 13",
        ),
        (GgufBuilder::new().raw("a", 9, &nested), "arrays of arrays"),
        (
            GgufBuilder::new().raw("a", 9, &[99, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            "unknown array element type 99",
        ),
        (
            GgufBuilder::new().raw("a", 7, &[2]),
            "2 is not a truth value",
        ),
        (
            GgufBuilder::new().raw("a", 9, &truths),
            "3 is not a truth value",
        ),
        (
            GgufBuilder::new().u32("general.alignment", 24),
            "not a power of two",
        ),
        (
            GgufBuilder::new().u32("general.alignment", 0),
            "not a power of two",
        ),
        (
            GgufBuilder::new().string("general.alignment", "32"),
            "is string, expected u32",
        ),
    ];
    for (builder, expected) in cases {
        let message = refusal(&builder.build());
        assert!(message.contains(expected), "{message} / {expected}");
    }
    let mut not_utf8 = GgufBuilder::new().u32("ab", 1).build();
    not_utf8[32] = 0xFF;
    assert!(refusal(&not_utf8).contains("not UTF-8"));
}

/// Malformed tensor descriptions name the offending tensor.
#[test]
fn malformed_tensors_are_refused() {
    let forged = |change: &dyn Fn(&mut GgufBuilder)| {
        let mut builder = sample();
        change(&mut builder);
        refusal(&builder.build())
    };
    /// Turns the sample into a malformed file.
    type Change = Box<dyn Fn(&mut GgufBuilder)>;
    let cases: Vec<(Change, &str)> = vec![
        (Box::new(|b| b.tensors[0].name = "x".repeat(64)), "limit 63"),
        (Box::new(|b| b.tensors[0].name = String::new()), "empty"),
        (
            Box::new(|b| b.tensors[1].name = "first".into()),
            "occurs twice",
        ),
        (
            Box::new(|b| b.tensors[0].shape = vec![1; 5]),
            "rank 5 exceeds 4",
        ),
        (
            Box::new(|b| b.tensors[0].shape = vec![u64::MAX]),
            "is negative",
        ),
        (
            Box::new(|b| b.tensors[0].shape = vec![1 << 40, 1 << 40]),
            "overflows",
        ),
        (Box::new(|b| b.tensors[0].type_id = 4), "tensor type 4"),
        (Box::new(|b| b.tensors[0].type_id = 999), "tensor type 999"),
        (
            Box::new(|b| b.tensors[1].shape = vec![4, 16]),
            "not a whole number of q4_0 blocks",
        ),
        (
            Box::new(|b| b.tensors[1].forged_offset = Some(12)),
            "its offset is 12, but the tensors before it end at 32",
        ),
        (
            Box::new(|b| b.tensors[0].forged_offset = Some(u64::MAX)),
            "its offset is",
        ),
        (
            Box::new(|b| b.tensors[1].shape = vec![4, 32]),
            "leave the file",
        ),
    ];
    for (change, expected) in cases {
        let message = forged(&*change);
        assert!(message.contains(expected), "{message} / {expected}");
    }
}

/// A declared alignment moves the data section and every tensor.
#[test]
fn a_custom_alignment_is_honoured() {
    let mut builder = sample().u32("general.alignment", 256);
    builder.alignment = 256;
    let header = read(&builder.build()).unwrap();
    assert_eq!(header.alignment(), 256);
    let [first, second] = header.tensors() else {
        panic!("two tensors")
    };
    assert_eq!(first.file_offset % 256, 0);
    assert_eq!(second.file_offset - first.file_offset, 256);
}

/// Leading ones, which ggml uses as padding, are not part of a shape.
#[test]
fn padded_dimensions_are_removed() {
    let shapes: [(&[u64], &[u64]); 9] = [
        (&[8], &[8]),
        (&[1, 1, 1, 8], &[8]),
        (&[1, 1, 4, 2], &[4, 2]),
        (&[2, 1, 4], &[2, 1, 4]),
        (&[8, 1], &[8, 1]),
        (&[1, 1, 8, 1], &[8, 1]),
        (&[1, 0, 8], &[0, 8]),
        (&[1, 1, 1, 1], &[1]),
        (&[], &[1]),
    ];
    let mut builder = GgufBuilder::new();
    for (index, (stored, _)) in shapes.iter().enumerate() {
        let values = vec![0.5; stored.iter().product::<u64>() as usize];
        builder = builder.tensor_f32(&index.to_string(), stored, &values);
    }
    let bytes = builder.build();
    let header = read(&bytes).unwrap();
    for ((stored, expected), tensor) in shapes.iter().zip(header.tensors()) {
        assert_eq!(tensor.shape, *expected, "{stored:?}");
        assert_eq!(tensor.elements(), stored.iter().product::<u64>());
        assert_eq!(tensor.byte_len, 4 * tensor.elements());
    }

    // Padding does not count towards the largest rank.
    let limits = ArtifactLimits {
        max_rank: 1,
        ..ArtifactLimits::default()
    };
    let parse = |shape: &[u64]| {
        let bytes = GgufBuilder::new().tensor_f32("a", shape, &[0.5; 8]).build();
        GgufHeader::read(&bytes[..], bytes.len() as u64, &limits)
    };
    assert_eq!(parse(&[1, 1, 1, 8]).unwrap().tensors()[0].shape, [8]);
    let message = parse(&[1, 1, 4, 2]).unwrap_err().to_string();
    assert!(message.contains("rank 2 exceeds 1"), "{message}");
}

/// Scalars and empty tensors are legal and own the bytes they need.
#[test]
fn scalars_and_empty_tensors_are_accepted() {
    let builder = GgufBuilder::new()
        .tensor_f32("scalar", &[], &[4.0])
        .tensor("empty", &[0, 32], GgufTensorType::Q8_0, Vec::new())
        .tensor_f32("last", &[1], &[5.0]);
    let header = read(&builder.build()).unwrap();
    let lengths: Vec<_> = header.tensors().iter().map(|t| t.byte_len).collect();
    assert_eq!(lengths, [4, 0, 4]);
    assert_eq!(header.tensors()[0].elements(), 1);
    assert_eq!(header.tensors()[1].elements(), 0);
}

proptest! {
    /// Changing any bytes of a file never panics, and accepted files stay consistent.
    #[test]
    fn mutated_files_are_refused_or_consistent(
        changes in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..8),
        length in any::<prop::sample::Index>(),
        cut in any::<bool>(),
    ) {
        let mut bytes = sample().build();
        for (position, value) in changes {
            let position = position.index(bytes.len());
            bytes[position] = value;
        }
        if cut {
            bytes.truncate(length.index(bytes.len()));
        }
        if let Ok(header) = read(&bytes) {
            let mut end = header.header_bytes();
            for tensor in header.tensors() {
                prop_assert_eq!(tensor.file_offset % header.alignment(), 0);
                prop_assert!(tensor.file_offset >= end);
                end = tensor.file_offset + tensor.byte_len;
                prop_assert!(end <= bytes.len() as u64);
                prop_assert_eq!(
                    tensor.elements() / tensor.tensor_type.block_elements()
                        * tensor.tensor_type.block_bytes(),
                    tensor.byte_len
                );
            }
        }
    }

    /// Arbitrary bytes after a valid prefix never panic.
    #[test]
    fn arbitrary_headers_never_panic(body in prop::collection::vec(any::<u8>(), 0..512)) {
        let mut bytes = b"GGUF\x03\0\0\0".to_vec();
        bytes.extend_from_slice(&body);
        let _ = read(&bytes);
    }
}
