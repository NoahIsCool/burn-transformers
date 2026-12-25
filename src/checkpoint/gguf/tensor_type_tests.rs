//! Tests for the ggml type table.

use super::*;

/// The table matches `GGML_QUANT_SIZES` of the pinned `gguf-py` release.
///
/// Each row is the number, the block length, and the block size.
#[test]
fn geometry_matches_the_reference_table() {
    let reference: &[(u32, u64, u64)] = &[
        (0, 1, 4),
        (1, 1, 2),
        (2, 32, 18),
        (3, 32, 20),
        (6, 32, 22),
        (7, 32, 24),
        (8, 32, 34),
        (9, 32, 36),
        (10, 256, 84),
        (11, 256, 110),
        (12, 256, 144),
        (13, 256, 176),
        (14, 256, 210),
        (15, 256, 292),
        (16, 256, 66),
        (17, 256, 74),
        (18, 256, 98),
        (19, 256, 50),
        (20, 32, 18),
        (21, 256, 110),
        (22, 256, 82),
        (23, 256, 136),
        (24, 1, 1),
        (25, 1, 2),
        (26, 1, 4),
        (27, 1, 8),
        (28, 1, 8),
        (29, 256, 56),
        (30, 1, 2),
        (34, 256, 54),
        (35, 256, 66),
        (39, 32, 17),
        (40, 64, 36),
        (41, 128, 18),
        (42, 64, 18),
        (43, 1, 1),
        (143, 128, 28),
    ];
    let table: Vec<_> = GgufTensorType::all()
        .map(|kind| (kind.id(), kind.block_elements(), kind.block_bytes()))
        .collect();
    assert_eq!(table, reference);
}

/// Numbers and names identify types uniquely, and retired numbers have none.
#[test]
fn numbers_and_names_are_unique() {
    let names: std::collections::BTreeSet<_> =
        GgufTensorType::all().map(GgufTensorType::name).collect();
    assert_eq!(names.len(), GgufTensorType::all().count());
    for kind in GgufTensorType::all() {
        assert_eq!(
            kind.constants().kind,
            kind,
            "the table follows the enumeration"
        );
        assert_eq!(GgufTensorType::from_id(kind.id()), Some(kind));
        assert_eq!(kind.to_string(), kind.name());
    }
    for retired in [4, 5, 31, 32, 33, 36, 37, 38, 44, 142, 144, u32::MAX] {
        assert_eq!(GgufTensorType::from_id(retired), None);
    }
}
