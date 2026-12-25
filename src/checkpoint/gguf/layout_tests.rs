//! Tests for the pure GGUF layout arithmetic.

use proptest::prelude::*;

use super::*;

/// Block geometry of plain F32 scalars.
const F32: BlockGeometry = BlockGeometry {
    elements: 1,
    bytes: 4,
};

/// Block geometry of Q4_0.
const Q4_0: BlockGeometry = BlockGeometry {
    elements: 32,
    bytes: 18,
};

/// Only nonzero powers of two are alignments.
#[test]
fn alignments_are_nonzero_powers_of_two() {
    for shift in 0..64 {
        assert!(is_valid_alignment(1 << shift));
    }
    for value in [0, 3, 6, 12, 33, u64::MAX] {
        assert!(!is_valid_alignment(value));
    }
}

/// Rounding stops at the first multiple and reports overflow.
#[test]
fn align_up_covers_boundaries() {
    assert_eq!(align_up(0, 32), Some(0));
    assert_eq!(align_up(1, 32), Some(32));
    assert_eq!(align_up(32, 32), Some(32));
    assert_eq!(align_up(33, 32), Some(64));
    assert_eq!(align_up(u64::MAX - 31, 32), Some(u64::MAX - 31));
    assert_eq!(align_up(u64::MAX - 30, 32), None);
    assert_eq!(align_up(5, 0), None);
}

/// Byte lengths count whole blocks and reject partial rows and overflow.
#[test]
fn tensor_bytes_counts_blocks() {
    assert_eq!(tensor_bytes(3, 6, F32), Ok(24));
    assert_eq!(tensor_bytes(64, 128, Q4_0), Ok(72));
    assert_eq!(tensor_bytes(0, 0, Q4_0), Ok(0));
    assert_eq!(
        tensor_bytes(33, 66, Q4_0),
        Err(TensorSizeError::PartialBlock)
    );
    // 2 * 16 scalars fill one block, but each row alone does not.
    assert_eq!(
        tensor_bytes(16, 32, Q4_0),
        Err(TensorSizeError::PartialBlock)
    );
    assert_eq!(
        tensor_bytes(1, u64::MAX, F32),
        Err(TensorSizeError::Overflow)
    );
    assert_eq!(
        tensor_bytes(1, i64::MAX as u64, F32),
        Err(TensorSizeError::Overflow)
    );
}

/// Intervals stay inside the file, and every overflow is caught.
#[test]
fn tensor_intervals_stay_inside_the_file() {
    assert_eq!(tensor_interval(100, 0, 28, 128), Some((100, 128)));
    assert_eq!(tensor_interval(100, 0, 29, 128), None);
    assert_eq!(tensor_interval(u64::MAX, 1, 0, u64::MAX), None);
    assert_eq!(tensor_interval(1, 1, u64::MAX, u64::MAX), None);
}

/// Split names follow llama.cpp's `%s-%05d-of-%05d.gguf` exactly.
#[test]
fn split_names_parse_exactly() {
    assert_eq!(
        parse_split_name(b"model-00002-of-00003.gguf"),
        Some(SplitName {
            prefix_bytes: 5,
            index: 1,
            count: 3
        })
    );
    for name in [
        &b"model.gguf"[..],
        b"-00001-of-00002.gguf",
        b"model-00000-of-00002.gguf",
        b"model-00003-of-00002.gguf",
        b"model-0001-of-0002.gguf",
        b"model-0000a-of-00002.gguf",
        b"model-00001-of-00002.GGUF",
        b"model_00001-of-00002.gguf",
        b"model-00001_of-00002.gguf",
        b"",
    ] {
        assert_eq!(parse_split_name(name), None, "{name:?}");
    }
}

proptest! {
    /// The rounded position is the least aligned one not below the input.
    #[test]
    fn align_up_is_least(position in any::<u64>(), shift in 0_u32..64) {
        let alignment = 1_u64 << shift;
        let expected = u128::from(position).div_ceil(u128::from(alignment)) * u128::from(alignment);
        prop_assert_eq!(align_up(position, alignment).map(u128::from), u64::try_from(expected).ok().map(u128::from));
    }

    /// Byte lengths agree with exact integer arithmetic.
    #[test]
    fn tensor_bytes_matches_wide_arithmetic(
        row in 0_u64..1 << 20,
        rows in any::<u32>(),
        elements in 1_u64..512,
        bytes in 1_u64..512,
    ) {
        let geometry = BlockGeometry { elements, bytes };
        let total = row * u64::from(rows);
        let result = tensor_bytes(row, total, geometry);
        if row % elements != 0 {
            prop_assert_eq!(result, Err(TensorSizeError::PartialBlock));
        } else {
            let wide = u128::from(total / elements) * u128::from(bytes);
            prop_assert_eq!(result.ok().map(u128::from), (wide <= i64::MAX as u128).then_some(wide));
        }
    }

    /// Formatting a part name and parsing it returns the same numbers.
    #[test]
    fn split_names_round_trip(prefix in "[a-zA-Z0-9._-]{1,20}", index in 0_u32..99_999, extra in 0_u32..99_999) {
        let count = (index + 1 + extra).min(99_999);
        let name = format!("{prefix}-{:05}-of-{count:05}.gguf", index + 1);
        prop_assert_eq!(
            parse_split_name(name.as_bytes()),
            Some(SplitName { prefix_bytes: prefix.len(), index, count })
        );
    }
}
