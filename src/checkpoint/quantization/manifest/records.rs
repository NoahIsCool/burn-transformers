//! Consistency of a manifest's versions and of one tensor's recorded counts.
//!
//! The manifest is JSON from an untrusted file. A tensor's entry repeats what its
//! shape already determines: with `N` the product of the dimensions and `G` the group
//! size, there are `N` elements, `⌈N / G⌉` groups, `N` packed bytes for Q8 or
//! `⌈N / 2⌉` for Q4, and four scale bytes per group. Payloads are sized and split by the
//! recorded numbers, so every one of them is checked against the shape first.
//!
//! Direct execution needs more: Burn stores one scale for each `[1, G]` block of a
//! `[rows, columns]` matrix, which are the flat groups only when `G` divides `columns`.
//!
//! The file depends only on the shared shape product, count formulas, and grid, so
//! that Verus can check it in place through `verus/checkpoint.rs`. Its caller turns
//! each fault into a contextual error.
//!
//! # Verified properties
//!
//! - [`metadata_fault`] accepts exactly the entries whose four counts and packed layout
//!   are those of the shape, and otherwise names the first field that differs, in the
//!   order elements, groups, packed bytes, scale bytes, layout. A shape whose running
//!   product leaves `u64` comes before all of them.
//! - [`canonical_counts`] derives exactly the counts that [`metadata_fault`] accepts, so
//!   freshly written metadata always passes the check. The scale length never overflows,
//!   because a group has at least 32 values.
//! - [`block_fault`] accepts exactly the matrices whose rows end on group boundaries and
//!   whose block count is the recorded group count. For metadata that passed the first
//!   check, `lemma_aligned_blocks_are_the_recorded_groups` shows that the two counts are
//!   equal, so that such a matrix can only fail on a host whose `usize` is too narrow.
//!   Its rows also fill whole `u32` words of packed codes.
//! - [`format_fault`] accepts exactly version one without provenance and version two with
//!   it, and [`digest_fault`] exactly the matching rule for each payload digest. Together
//!   they give every tensor a digest exactly when the checkpoint is bound
//!   (`lemma_digests_follow_provenance`).

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::checkpoint::layout::shape_product;
use crate::checkpoint::{
    layout::element_count,
    quantization::{
        config::{PackedValueLayout, QuantizationGroupSize, SymmetricQuantization, packed_layout},
        counts::{block_scale_count, wire_counts},
    },
};
#[cfg(verus_keep_ghost)]
use crate::{
    checkpoint::quantization::config::{layout_width, lemma_whole_groups_fill_words, width_of},
    division::ceiling,
};

/// Legacy Burnpack quantization format without checkpoint content provenance.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub const BURNPACK_QUANTIZATION_FORMAT_VERSION_V1: u32 = 1;

/// Burnpack format carrying exact SHA-256 checkpoint and load-plan provenance.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub const BURNPACK_QUANTIZATION_FORMAT_VERSION_V2: u32 = 2;

/// Counts of one packed tensor, derived from its shape or read from a manifest.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RecordedCounts {
    /// Logical scalar values.
    pub(super) elements: u64,
    /// Groups, each with one scale.
    pub(super) groups: u64,
    /// Bytes of packed codes.
    pub(super) packed_bytes: u64,
    /// Bytes of little-endian scales.
    pub(super) scale_bytes: u64,
}

/// First field of a tensor's entry that contradicts its shape.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MetadataFault {
    /// A running product of the dimensions exceeds `u64::MAX`.
    Shape,
    /// The element count differs.
    Elements {
        /// Product of the dimensions.
        expected: u64,
    },
    /// The group count differs.
    Groups {
        /// Groups of the shape.
        expected: u64,
    },
    /// The packed byte count differs.
    PackedBytes {
        /// Packed bytes of the shape.
        expected: u64,
    },
    /// The scale byte count differs.
    ScaleBytes {
        /// Scale bytes of the shape.
        expected: u64,
    },
    /// The packed layout stores another precision.
    Layout,
}

#[cfg(verus_keep_ghost)]
verus! {

/// Specification: the element count of a shape exists, as the pinned validator defines it.
pub(crate) open spec fn countable(shape: Seq<u64>) -> bool {
    forall|k: int| 0 <= k <= shape.len() ==> #[trigger] shape_product(shape, k) <= u64::MAX
}

/// Specification: the product of all dimensions.
pub(crate) open spec fn elements_of(shape: Seq<u64>) -> int {
    shape_product(shape, shape.len() as int)
}

/// Specification: the bytes of `elements` packed codes, `N` for Q8 and `⌈N / 2⌉` for Q4.
pub(crate) open spec fn packed_bytes_of(scheme: SymmetricQuantization, elements: int) -> int {
    match scheme {
        SymmetricQuantization::Q8 => elements,
        SymmetricQuantization::Q4 => ceiling(elements, 2),
    }
}

/// Specification: the counts are exactly those of the shape under the grid.
pub(super) open spec fn describes(
    counts: RecordedCounts,
    shape: Seq<u64>,
    size: int,
    scheme: SymmetricQuantization,
) -> bool {
    &&& countable(shape)
    &&& counts.elements == elements_of(shape)
    &&& counts.groups == ceiling(elements_of(shape), size)
    &&& counts.packed_bytes == packed_bytes_of(scheme, elements_of(shape))
    &&& counts.scale_bytes == 4 * ceiling(elements_of(shape), size)
}

/// Specification: the shape is a matrix whose rows end on group boundaries.
pub(crate) open spec fn rows_end_on_groups(shape: Seq<usize>, size: int) -> bool {
    shape.len() == 2 && shape[1] as int % size == 0
}

/// Specification: Burn's `[1, G]` blocks in a group-aligned matrix.
pub(crate) open spec fn blocks_of(shape: Seq<usize>, size: int) -> int {
    shape[0] * (shape[1] as int / size)
}

/// In a group-aligned matrix, the blocks are as many as the recorded groups.
pub(super) proof fn lemma_aligned_blocks_are_the_recorded_groups(
    counts: RecordedCounts,
    shape: Seq<u64>,
    host_shape: Seq<usize>,
    size: int,
    scheme: SymmetricQuantization,
)
    requires
        size > 0,
        describes(counts, shape, size, scheme),
        shape.len() == host_shape.len(),
        forall|axis: int| 0 <= axis < shape.len() ==> #[trigger] shape[axis] == host_shape[axis],
        rows_end_on_groups(host_shape, size),
    ensures
        blocks_of(host_shape, size) == counts.groups,
{
    let rows = host_shape[0] as int;
    let columns = host_shape[1] as int;
    let per_row = columns / size;
    assert(shape[0] == host_shape[0] && shape[1] == host_shape[1]);
    assert(elements_of(shape) == rows * columns) by {
        reveal_with_fuel(shape_product, 3);
    }
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(columns, size);
    assert(rows * columns == size * (rows * per_row)) by (nonlinear_arith)
        requires
            columns == size * per_row,
    ;
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(rows * per_row, size);
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(rows * per_row, size);
    assert((rows * per_row) * size == size * (rows * per_row)) by (nonlinear_arith);
}

/// Specification: a format version with or without checkpoint provenance is readable.
///
/// The versions are the numbers that artifacts store, so no constant can change unnoticed.
pub(super) open spec fn format_supported(version: u32, has_provenance: bool) -> bool {
    ||| version == 1 && !has_provenance
    ||| version == 2 && has_provenance
}

/// Specification: a payload digest is present exactly where the version has one.
pub(super) open spec fn digest_allowed(version: u32, has_digest: bool) -> bool {
    &&& version == 1 ==> !has_digest
    &&& version == 2 ==> has_digest
}

/// In an accepted manifest every payload has a digest exactly when provenance is bound.
///
/// So a reader that trusts the provenance never meets a payload without a digest, and a
/// legacy artifact never claims one. The version alone tells which of the two it is.
pub(super) proof fn lemma_digests_follow_provenance(
    version: u32,
    has_provenance: bool,
    has_digest: bool,
)
    requires
        format_supported(version, has_provenance),
        digest_allowed(version, has_digest),
    ensures
        has_digest == has_provenance,
        version == (if has_provenance { 2u32 } else { 1u32 }),
{
}

} // verus!

/// Derives the counts of a shape, or returns `None` when its element count overflows.
///
/// Verified: exactly the counts that [`metadata_fault`] accepts for the shape.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(counts =>
    ensures
        match counts {
            Some(counts) => describes(counts, shape@, group_size.values(), scheme),
            None => !countable(shape@),
        }
))]
pub(super) fn canonical_counts(
    shape: &[u64],
    group_size: QuantizationGroupSize,
    scheme: SymmetricQuantization,
) -> Option<RecordedCounts> {
    let elements = element_count(shape)?;
    let counts = wire_counts(elements, group_size.get_u64(), scheme.code_width());
    // Verified: always present, because every supported group has at least 32 values.
    let scale_bytes = counts.scale_bytes?;
    Some(RecordedCounts {
        elements,
        groups: counts.group_count,
        packed_bytes: counts.packed_value_bytes,
        scale_bytes,
    })
}

/// Returns the first field of a tensor's entry that its shape contradicts.
///
/// Verified: `None` exactly when all four counts and the packed layout are those of the
/// shape; each fault carries the value that the shape requires, and every field before it
/// was right.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        ({
            let size = group_size.values();
            let elements = elements_of(shape@);
            let groups = ceiling(elements, size);
            let packed_bytes = packed_bytes_of(scheme, elements);
            match fault {
                None => {
                    &&& describes(recorded, shape@, size, scheme)
                    &&& layout_width(layout) == width_of(scheme)
                },
                Some(MetadataFault::Shape) => !countable(shape@),
                Some(MetadataFault::Elements { expected }) => {
                    &&& countable(shape@)
                    &&& expected == elements && recorded.elements != expected
                },
                Some(MetadataFault::Groups { expected }) => {
                    &&& countable(shape@)
                    &&& recorded.elements == elements
                    &&& expected == groups && recorded.groups != expected
                },
                Some(MetadataFault::PackedBytes { expected }) => {
                    &&& countable(shape@)
                    &&& recorded.elements == elements && recorded.groups == groups
                    &&& expected == packed_bytes && recorded.packed_bytes != expected
                },
                Some(MetadataFault::ScaleBytes { expected }) => {
                    &&& countable(shape@)
                    &&& recorded.elements == elements && recorded.groups == groups
                    &&& recorded.packed_bytes == packed_bytes
                    &&& expected == 4 * groups && recorded.scale_bytes != expected
                },
                Some(MetadataFault::Layout) => {
                    &&& describes(recorded, shape@, size, scheme)
                    &&& layout_width(layout) != width_of(scheme)
                },
            }
        }),
))]
pub(super) fn metadata_fault(
    shape: &[u64],
    recorded: RecordedCounts,
    group_size: QuantizationGroupSize,
    scheme: SymmetricQuantization,
    layout: PackedValueLayout,
) -> Option<MetadataFault> {
    let Some(expected) = canonical_counts(shape, group_size, scheme) else {
        return Some(MetadataFault::Shape);
    };
    if recorded.elements != expected.elements {
        return Some(MetadataFault::Elements {
            expected: expected.elements,
        });
    }
    if recorded.groups != expected.groups {
        return Some(MetadataFault::Groups {
            expected: expected.groups,
        });
    }
    if recorded.packed_bytes != expected.packed_bytes {
        return Some(MetadataFault::PackedBytes {
            expected: expected.packed_bytes,
        });
    }
    if recorded.scale_bytes != expected.scale_bytes {
        return Some(MetadataFault::ScaleBytes {
            expected: expected.scale_bytes,
        });
    }
    // Discriminant comparison: derived `==` is not available to verified code.
    if layout as u8 != packed_layout(scheme) as u8 {
        return Some(MetadataFault::Layout);
    }
    None
}

/// First reason that a tensor's flat groups are not Burn's rectangular blocks.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockFault {
    /// The tensor is not a matrix.
    Rank,
    /// The matrix width is not a multiple of the group size.
    Columns {
        /// Width of the matrix.
        columns: usize,
    },
    /// The block count exceeds `usize::MAX`.
    Blocks,
    /// The recorded group count exceeds `usize::MAX`.
    Groups,
    /// The two counts differ.
    Scales {
        /// Blocks of the matrix.
        expected: usize,
        /// Recorded groups.
        actual: usize,
    },
}

/// Returns the first reason that a tensor cannot be Burn block-quantized storage.
///
/// Verified: `None` exactly for a matrix whose width is a multiple of the group size and
/// whose block count is the recorded group count. A row then also fills whole `u32`
/// words, of four Q8 or eight Q4 codes each, which is how Burn stores the codes.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        ({
            let size = group_size.values();
            match fault {
                None => {
                    &&& rows_end_on_groups(shape@, size)
                    &&& blocks_of(shape@, size) == groups
                    &&& groups <= usize::MAX
                    &&& shape@[1] % 4 == 0 && shape@[1] % 8 == 0
                },
                Some(BlockFault::Rank) => shape@.len() != 2,
                Some(BlockFault::Columns { columns }) => {
                    &&& shape@.len() == 2 && columns == shape@[1]
                    &&& columns as int % size != 0
                },
                Some(BlockFault::Blocks) => {
                    &&& rows_end_on_groups(shape@, size)
                    &&& blocks_of(shape@, size) > usize::MAX
                },
                Some(BlockFault::Groups) => {
                    &&& rows_end_on_groups(shape@, size)
                    &&& blocks_of(shape@, size) <= usize::MAX
                    &&& groups > usize::MAX
                },
                Some(BlockFault::Scales { expected, actual }) => {
                    &&& rows_end_on_groups(shape@, size)
                    &&& expected == blocks_of(shape@, size) && actual == groups
                    &&& expected != actual
                },
            }
        }),
))]
pub(super) fn block_fault(
    shape: &[usize],
    group_size: QuantizationGroupSize,
    groups: u64,
) -> Option<BlockFault> {
    let size = group_size.get();
    if shape.len() != 2 {
        return Some(BlockFault::Rank);
    }
    let columns = shape[1];
    if !columns.is_multiple_of(size) {
        return Some(BlockFault::Columns { columns });
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        lemma_whole_groups_fill_words(columns as int, size as int);
    }
    let Some(expected) = block_scale_count(shape[0], columns, size) else {
        return Some(BlockFault::Blocks);
    };
    if groups > usize::MAX as u64 {
        return Some(BlockFault::Groups);
    }
    let actual = groups as usize;
    if actual != expected {
        return Some(BlockFault::Scales { expected, actual });
    }
    None
}

/// Returns whether a tensor is a matrix whose rows end on group boundaries.
///
/// Verified: true exactly when [`block_fault`] reports neither of its first two faults.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(aligned =>
    ensures
        aligned == rows_end_on_groups(shape@, group_size.values()),
))]
pub(crate) fn group_aligned(shape: &[usize], group_size: QuantizationGroupSize) -> bool {
    shape.len() == 2 && shape[1].is_multiple_of(group_size.get())
}

/// Why a manifest's version and provenance do not belong together.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FormatFault {
    /// Version one claims provenance.
    UnexpectedProvenance,
    /// Version two has no provenance.
    MissingProvenance,
    /// No reader exists for the version.
    UnknownVersion,
}

/// Checks a manifest's version against the presence of checkpoint provenance.
///
/// Verified: `None` exactly for version one without and version two with provenance.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        match fault {
            None => format_supported(version, has_provenance),
            Some(FormatFault::UnexpectedProvenance) => version == 1 && has_provenance,
            Some(FormatFault::MissingProvenance) => version == 2 && !has_provenance,
            Some(FormatFault::UnknownVersion) => version != 1 && version != 2,
        }
))]
pub(super) fn format_fault(version: u32, has_provenance: bool) -> Option<FormatFault> {
    if version == BURNPACK_QUANTIZATION_FORMAT_VERSION_V1 {
        if has_provenance {
            return Some(FormatFault::UnexpectedProvenance);
        }
    } else if version == BURNPACK_QUANTIZATION_FORMAT_VERSION_V2 {
        if !has_provenance {
            return Some(FormatFault::MissingProvenance);
        }
    } else {
        return Some(FormatFault::UnknownVersion);
    }
    None
}

/// Why a tensor's payload digest does not belong to the manifest's version.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DigestFault {
    /// Version one claims a payload digest.
    Unexpected,
    /// Version two lacks a payload digest.
    Missing,
}

/// Checks the presence of a tensor's payload digest against the manifest's version.
///
/// Verified: `None` exactly when version one has none and version two has one.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        match fault {
            None => digest_allowed(version, has_digest),
            Some(DigestFault::Unexpected) => version == 1 && has_digest,
            Some(DigestFault::Missing) => version == 2 && !has_digest,
        }
))]
pub(super) fn digest_fault(version: u32, has_digest: bool) -> Option<DigestFault> {
    if version == BURNPACK_QUANTIZATION_FORMAT_VERSION_V1 && has_digest {
        Some(DigestFault::Unexpected)
    } else if version == BURNPACK_QUANTIZATION_FORMAT_VERSION_V2 && !has_digest {
        Some(DigestFault::Missing)
    } else {
        None
    }
}

#[cfg(test)]
#[path = "records_tests.rs"]
mod tests;
