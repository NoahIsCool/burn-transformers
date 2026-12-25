//! Checks of the manifest rules against direct definitions, field by field.

use proptest::prelude::*;

use super::*;
use crate::checkpoint::quantization::packing::CodeWidth;

/// Every supported group size.
const SIZES: [usize; 3] = [32, 64, 128];

/// Both precisions.
const SCHEMES: [SymmetricQuantization; 2] = [SymmetricQuantization::Q8, SymmetricQuantization::Q4];

/// Creates a supported group size.
fn size(value: usize) -> QuantizationGroupSize {
    QuantizationGroupSize::new(value).unwrap()
}

/// Derives the counts of a shape in 128-bit arithmetic, as the format defines them.
fn reference_counts(
    shape: &[u64],
    group: usize,
    scheme: SymmetricQuantization,
) -> Option<RecordedCounts> {
    let elements = shape.iter().try_fold(1_u64, |product, &dimension| {
        u64::try_from(u128::from(product) * u128::from(dimension)).ok()
    })?;
    let groups = elements.div_ceil(group as u64);
    Some(RecordedCounts {
        elements,
        groups,
        packed_bytes: match scheme.code_width() {
            CodeWidth::Byte => elements,
            CodeWidth::Nibble => elements.div_ceil(2),
        },
        scale_bytes: 4 * groups,
    })
}

/// Fresh counts are accepted, and each single change is reported as its own field.
#[test]
fn each_changed_count_is_named_with_the_value_the_shape_requires() {
    let shape = [3, 65];
    let scheme = SymmetricQuantization::Q4;
    let counts = canonical_counts(&shape, size(32), scheme).unwrap();
    assert_eq!(
        counts,
        RecordedCounts {
            elements: 195,
            groups: 7,
            packed_bytes: 98,
            scale_bytes: 28,
        }
    );
    let fault = |recorded, layout| metadata_fault(&shape, recorded, size(32), scheme, layout);
    let layout = packed_layout(scheme);
    assert_eq!(fault(counts, layout), None);
    assert_eq!(
        fault(counts, PackedValueLayout::SignedI8TwosComplement),
        Some(MetadataFault::Layout)
    );
    let mut wrong = counts;
    // Later fields are broken first, so each report must come from the first broken one.
    wrong.scale_bytes += 1;
    let expected = 28;
    assert_eq!(
        fault(wrong, PackedValueLayout::SignedI8TwosComplement),
        Some(MetadataFault::ScaleBytes { expected })
    );
    wrong.packed_bytes -= 1;
    assert_eq!(
        fault(wrong, layout),
        Some(MetadataFault::PackedBytes { expected: 98 })
    );
    wrong.groups += 1;
    assert_eq!(
        fault(wrong, layout),
        Some(MetadataFault::Groups { expected: 7 })
    );
    wrong.elements = 0;
    assert_eq!(
        fault(wrong, layout),
        Some(MetadataFault::Elements { expected: 195 })
    );
    assert_eq!(
        metadata_fault(&[u64::MAX, 2, 0], wrong, size(32), scheme, layout),
        Some(MetadataFault::Shape)
    );
}

/// The largest shapes still have all counts, because groups have at least 32 values.
#[test]
fn counts_exist_for_every_countable_shape() {
    for scheme in SCHEMES {
        for group in SIZES {
            for shape in [&[][..], &[0], &[u64::MAX], &[u64::MAX, 1], &[u64::MAX, 0]] {
                assert_eq!(
                    canonical_counts(shape, size(group), scheme),
                    reference_counts(shape, group, scheme),
                    "{shape:?}"
                );
            }
            assert_eq!(canonical_counts(&[u64::MAX, 2], size(group), scheme), None);
        }
    }
}

/// A matrix is stored in blocks exactly when its rows end on group boundaries.
#[test]
fn block_faults_name_the_rank_then_the_width() {
    let fault = |shape: &[usize], groups| block_fault(shape, size(64), groups);
    assert_eq!(fault(&[3, 128], 6), None);
    assert_eq!(fault(&[0, 128], 0), None);
    assert_eq!(fault(&[3, 0], 0), None);
    for shape in [&[][..], &[128], &[1, 3, 128]] {
        assert_eq!(fault(shape, 6), Some(BlockFault::Rank), "{shape:?}");
    }
    for columns in [1, 32, 63, 65, 96, 127] {
        assert_eq!(
            fault(&[3, columns], 0),
            Some(BlockFault::Columns { columns })
        );
    }
    assert_eq!(
        fault(&[3, 128], 7),
        Some(BlockFault::Scales {
            expected: 6,
            actual: 7
        })
    );
    assert_eq!(fault(&[usize::MAX, 128], 0), Some(BlockFault::Blocks));
}

/// Versions one and two each accept exactly their own combination.
#[test]
fn versions_decide_about_provenance_and_digests() {
    use DigestFault::{Missing, Unexpected};
    use FormatFault::{MissingProvenance, UnexpectedProvenance, UnknownVersion};
    let (one, two) = (
        BURNPACK_QUANTIZATION_FORMAT_VERSION_V1,
        BURNPACK_QUANTIZATION_FORMAT_VERSION_V2,
    );
    assert_eq!(format_fault(one, false), None);
    assert_eq!(format_fault(one, true), Some(UnexpectedProvenance));
    assert_eq!(format_fault(two, true), None);
    assert_eq!(format_fault(two, false), Some(MissingProvenance));
    for version in [0, 3, u32::MAX] {
        for has_provenance in [false, true] {
            assert_eq!(format_fault(version, has_provenance), Some(UnknownVersion));
        }
    }
    assert_eq!(digest_fault(one, false), None);
    assert_eq!(digest_fault(one, true), Some(Unexpected));
    assert_eq!(digest_fault(two, true), None);
    assert_eq!(digest_fault(two, false), Some(Missing));
}

proptest! {
    /// Metadata is accepted exactly when it equals the independently derived counts.
    #[test]
    fn metadata_is_accepted_exactly_when_it_follows_from_the_shape(
        shape in proptest::collection::vec(
            prop_oneof![0_u64..70, any::<u64>().prop_map(|value| value >> 33)],
            0..4,
        ),
        group in prop::sample::select(SIZES.to_vec()),
        scheme in prop::sample::select(SCHEMES.to_vec()),
        layout_scheme in prop::sample::select(SCHEMES.to_vec()),
        changes in prop::array::uniform4(prop_oneof![4 => Just(0_i64), 1 => -1_i64..2]),
    ) {
        let reference = reference_counts(&shape, group, scheme);
        prop_assert_eq!(canonical_counts(&shape, size(group), scheme), reference);
        let layout = packed_layout(layout_scheme);
        let Some(right) = reference else {
            let nothing = RecordedCounts { elements: 0, groups: 0, packed_bytes: 0, scale_bytes: 0 };
            prop_assert_eq!(
                metadata_fault(&shape, nothing, size(group), scheme, layout),
                Some(MetadataFault::Shape)
            );
            return Ok(());
        };
        let recorded = RecordedCounts {
            elements: right.elements.saturating_add_signed(changes[0]),
            groups: right.groups.saturating_add_signed(changes[1]),
            packed_bytes: right.packed_bytes.saturating_add_signed(changes[2]),
            scale_bytes: right.scale_bytes.saturating_add_signed(changes[3]),
        };
        let expected = if recorded.elements != right.elements {
            Some(MetadataFault::Elements { expected: right.elements })
        } else if recorded.groups != right.groups {
            Some(MetadataFault::Groups { expected: right.groups })
        } else if recorded.packed_bytes != right.packed_bytes {
            Some(MetadataFault::PackedBytes { expected: right.packed_bytes })
        } else if recorded.scale_bytes != right.scale_bytes {
            Some(MetadataFault::ScaleBytes { expected: right.scale_bytes })
        } else if layout_scheme != scheme {
            Some(MetadataFault::Layout)
        } else {
            None
        };
        prop_assert_eq!(
            metadata_fault(&shape, recorded, size(group), scheme, layout),
            expected
        );
    }

    /// Accepted metadata of an aligned matrix always has one scale per block.
    #[test]
    fn aligned_matrices_with_right_counts_have_no_block_fault(
        rows in 0_usize..2000,
        columns in 0_usize..700,
        group in prop::sample::select(SIZES.to_vec()),
    ) {
        let shape = [rows as u64, columns as u64];
        let counts = canonical_counts(&shape, size(group), SymmetricQuantization::Q8).unwrap();
        let fault = block_fault(&[rows, columns], size(group), counts.groups);
        let aligned = columns.is_multiple_of(group);
        prop_assert_eq!(group_aligned(&[rows, columns], size(group)), aligned);
        prop_assert!(!group_aligned(&[columns], size(group)));
        prop_assert!(!group_aligned(&[1, rows, columns], size(group)));
        let expected = (!aligned).then_some(BlockFault::Columns { columns });
        prop_assert_eq!(fault, expected);
        if aligned {
            // Whole groups also fill whole words of four Q8 or eight Q4 codes.
            prop_assert!(columns.is_multiple_of(4) && columns.is_multiple_of(8));
        }
    }
}
