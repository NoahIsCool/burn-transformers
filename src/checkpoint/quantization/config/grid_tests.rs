//! Exhaustive checks of the small quantization vocabulary.

use super::super::super::packing::{reserved_code, split_nibbles};
use super::*;

/// Exactly three sizes exist, and each keeps its value in both integer widths.
#[test]
fn only_supported_group_sizes_can_be_created() {
    for value in (0..600).chain([usize::MAX - 1, usize::MAX]) {
        let size = group_size(value);
        assert_eq!(size.is_some(), [32, 64, 128].contains(&value), "{value}");
        if let Some(size) = size {
            assert_eq!(size.get(), value);
            assert_eq!(size.get_u64(), value as u64);
            assert!(size.get() <= QuantizationGroupSize::MAX);
            assert_eq!(size.get() % 8, 0);
        }
    }
    assert_eq!(DEFAULT_GROUP_SIZE.get(), 64);
}

/// The grid uses every code of its width but the reserved most negative one.
#[test]
fn the_largest_code_borders_the_reserved_one() {
    for scheme in [SymmetricQuantization::Q8, SymmetricQuantization::Q4] {
        let width = scheme.code_width();
        assert_eq!(-scheme.qmax(), reserved_code(width) + 1);
    }
    assert_eq!(SymmetricQuantization::Q8.qmax(), i8::MAX);
    // The largest nibble with a clear sign bit is the largest Q4 code.
    let largest = (0..=u8::MAX)
        .map(|byte| split_nibbles(byte).0)
        .filter(|nibble| nibble & 0b1000 == 0)
        .max();
    assert_eq!(largest, u8::try_from(SymmetricQuantization::Q4.qmax()).ok());
}

/// Every precision has its own persisted layout.
#[test]
fn packed_layouts_follow_the_code_width() {
    assert_eq!(
        packed_layout(SymmetricQuantization::Q8),
        PackedValueLayout::SignedI8TwosComplement
    );
    assert_eq!(
        packed_layout(SymmetricQuantization::Q4),
        PackedValueLayout::SignedI4TwosComplementLowNibbleFirst
    );
}
