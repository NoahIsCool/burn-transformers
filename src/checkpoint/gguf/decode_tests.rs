//! Tests for the block decoders against llama.cpp's own decoder.

use proptest::prelude::*;

use super::*;

/// Decoder goldens written by `scripts/generate_gguf_block_goldens.py`.
const GOLDENS: &str = include_str!("../../../tests/fixtures/gguf_blocks.json");

/// Bit pattern that stands for every NaN in the goldens.
const CANONICAL_NAN: u32 = 0x7FC0_0000;

/// Decodes a hexadecimal string.
fn from_hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
        .collect()
}

/// Bits of a value, with one pattern for all NaNs.
fn canonical_bits(value: f32) -> u32 {
    if value.is_nan() {
        CANONICAL_NAN
    } else {
        value.to_bits()
    }
}

/// Every decoder reproduces `gguf-py` bit for bit on random blocks.
#[test]
fn random_blocks_match_the_reference_bit_for_bit() {
    let goldens: serde_json::Value = serde_json::from_str(GOLDENS).unwrap();
    let types = goldens["types"].as_object().unwrap();
    let decodable: Vec<_> = GgufTensorType::all()
        // F32 needs no decoder, so it has no golden.
        .filter(|kind| kind.decodes() && *kind != GgufTensorType::F32)
        .collect();
    assert_eq!(types.len(), decodable.len(), "every decoder has a golden");
    for kind in decodable {
        let golden = &types[kind.name()];
        let blocks = from_hex(golden["blocks"].as_str().unwrap());
        let expected = from_hex(golden["values"].as_str().unwrap());
        let decoded = kind.decode(&blocks).unwrap();
        assert_eq!(decoded.len() * 4, expected.len(), "{kind}");
        for (index, (value, expected)) in decoded.iter().zip(expected.chunks(4)).enumerate() {
            let expected = u32::from_le_bytes(expected.try_into().unwrap());
            assert_eq!(
                canonical_bits(*value),
                expected,
                "{kind} value {index}: {value}"
            );
        }
    }
}

/// F32 passes through unchanged, NaN payloads included.
#[test]
fn plain_floats_pass_through() {
    let bits = [0x7F80_0001_u32, 0x8000_0000, 0x3F80_0000];
    let bytes: Vec<u8> = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect();
    let mut output = vec![0; bytes.len()];
    assert!(decode_blocks(GgufTensorType::F32, &bytes, &mut output));
    assert_eq!(output, bytes);
}

/// A type without a decoder is refused by name, as are partial blocks.
#[test]
fn unsupported_types_and_partial_blocks_are_refused() {
    let error = GgufTensorType::IQ2_XXS.decode(&[0; 66]).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("stored as iq2_xxs"), "{message}");
    assert!(message.contains("q4_K"), "{message}");
    assert!(!decode_blocks(
        GgufTensorType::TQ1_0,
        &[0; 54],
        &mut [0; 1024]
    ));
    let error = GgufTensorType::Q4_0.decode(&[0; 19]).unwrap_err();
    assert!(error.to_string().contains("19 bytes"), "{error}");
    assert!(GgufTensorType::Q4_K.decode(&[]).unwrap().is_empty());
}

/// Splitting a tensor among threads changes nothing.
#[test]
fn parallel_decoding_equals_block_by_block_decoding() {
    for kind in [
        GgufTensorType::Q4_K,
        GgufTensorType::Q8_0,
        GgufTensorType::F16,
    ] {
        let block = kind.block_bytes() as usize;
        let blocks = PARALLEL_MIN_BYTES / block + 7;
        let input: Vec<u8> = (0..blocks * block)
            // Clear exponent bits so that no scale is infinite or NaN.
            .map(|index| (index * 31 + index / 251) as u8 & 0x3F)
            .collect();
        let scalars = 4 * kind.block_elements() as usize;
        let mut parallel = vec![0; blocks * scalars];
        assert!(decode_blocks(kind, &input, &mut parallel));
        let mut serial = vec![0; blocks * scalars];
        for (input, output) in input.chunks(block).zip(serial.chunks_mut(scalars)) {
            decode_run(kind, input, output);
        }
        assert!(parallel == serial, "{kind}");
    }
}

proptest! {
    /// Decoding a block does not depend on its neighbours.
    #[test]
    fn blocks_decode_independently(
        kind in prop::sample::select(
            GgufTensorType::all().filter(|kind| kind.decodes()).collect::<Vec<_>>()
        ),
        seed in any::<u64>(),
    ) {
        let block = kind.block_bytes() as usize;
        let input: Vec<u8> = (0..3 * block as u64)
            .map(|index| (seed.wrapping_add(index).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8)
            .collect();
        let whole: Vec<_> = kind.decode(&input).unwrap().into_iter().map(canonical_bits).collect();
        let parts: Vec<_> = input
            .chunks(block)
            .flat_map(|block| kind.decode(block).unwrap())
            .map(canonical_bits)
            .collect();
        prop_assert_eq!(whole, parts);
    }
}
