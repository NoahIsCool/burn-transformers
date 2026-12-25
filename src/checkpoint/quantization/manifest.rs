//! Serializable metadata for versioned Burnpack quantization formats.
//!
//! Redundant counts are checked against the logical row-major shape: `N` values
//! occupy `N` Q8 bytes or `ceil(N / 2)` Q4 bytes, followed by `4 * ceil(N / G)`
//! bytes of F32 scales. JSON maps must have unique decoded names, because silently
//! replacing one tensor would make its payload and checkpoint identity ambiguous.
//!
//! The rules themselves live in two Verus-checked modules: [`records`] decides whether
//! counts, block geometry, versions, and digests are consistent, and [`source`] names the
//! quantizer's input formats.

mod records;
mod source;

use std::collections::BTreeMap;

use burn::tensor::DType;
use serde::{Deserialize, Serialize};

use crate::checkpoint::artifact::deserialize_unique_map;

use super::{
    BurnpackProvenance, PackedValueLayout, QuantizationError, QuantizationGroupSize,
    QuantizedGroupLayout, QuantizedPayloadLayout, Result, ScaleLayout, SymmetricQuantization,
    WeightQuantizationConfig, config::packed_layout, provenance::validate_sha256,
};
pub(super) use records::group_aligned;
pub use records::{
    BURNPACK_QUANTIZATION_FORMAT_VERSION_V1, BURNPACK_QUANTIZATION_FORMAT_VERSION_V2,
};
use records::{
    BlockFault, DigestFault, FormatFault, MetadataFault, RecordedCounts, block_fault,
    canonical_counts, digest_fault, format_fault, metadata_fault,
};
pub use source::SourceFloatDType;
pub(super) use source::{source_float_dtype, source_tensor_dtype};

/// Current architecture-aware Burnpack quantization format written after binding.
pub const BURNPACK_QUANTIZATION_FORMAT_VERSION_CURRENT: u32 =
    BURNPACK_QUANTIZATION_FORMAT_VERSION_V2;

/// Compatibility name for the original version-one wire format.
///
/// New code must select [`BURNPACK_QUANTIZATION_FORMAT_VERSION_V1`] when it
/// deliberately handles an unbound legacy artifact, or
/// [`BURNPACK_QUANTIZATION_FORMAT_VERSION_CURRENT`] when it needs the newest
/// architecture-aware format. Keeping this historical name equal to one avoids
/// silently changing the meaning of existing downstream version checks.
#[deprecated(
    since = "0.1.0",
    note = "ambiguous: equals v1 while writers emit v2; use BURNPACK_QUANTIZATION_FORMAT_VERSION_V1 or BURNPACK_QUANTIZATION_FORMAT_VERSION_CURRENT"
)]
pub const BURNPACK_QUANTIZATION_FORMAT_VERSION: u32 = BURNPACK_QUANTIZATION_FORMAT_VERSION_V1;

/// Byte order used by explicitly byte-encoded scalar fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BurnpackByteOrder {
    /// Least-significant byte is written first.
    LittleEndian,
}

/// Availability of direct backend execution for every tensor in an artifact.
///
/// The discriminator is persisted only after the writer has checked all tensor
/// layouts. Readers must still verify their selected backend/device before
/// constructing parameters: this field describes format compatibility, not the
/// hardware available to the current process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackedExecutionSupport {
    /// No native packed operator is implemented on any backend.
    Unavailable,
    /// The payload maps exactly to Burn block-QFloat and packed matmul dispatch.
    BurnQFloatMatmul,
}

impl PackedExecutionSupport {
    /// Returns whether a backend can execute this packed representation directly.
    #[must_use]
    pub const fn is_available(self) -> bool {
        matches!(self, Self::BurnQFloatMatmul)
    }

    /// Requires a format that can enter Burn's packed matmul dispatch.
    pub fn require_available(self) -> Result<()> {
        if self.is_available() {
            Ok(())
        } else {
            Err(QuantizationError::PackedExecutionUnavailable)
        }
    }
}

impl SourceFloatDType {
    /// Returns the corresponding Burn tensor dtype.
    #[must_use]
    pub const fn burn_dtype(self) -> DType {
        match self {
            Self::F16 => DType::F16,
            Self::Bf16 => DType::BF16,
            Self::F32 => DType::F32,
            Self::Flex32 => DType::Flex32,
            Self::F64 => DType::F64,
        }
    }
}

impl TryFrom<DType> for SourceFloatDType {
    /// Unsupported source representation diagnostic.
    type Error = QuantizationError;

    /// Rejects non-floating storage before a quantizer interprets source bytes.
    fn try_from(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F16 => Ok(Self::F16),
            DType::BF16 => Ok(Self::Bf16),
            DType::F32 => Ok(Self::F32),
            DType::Flex32 => Ok(Self::Flex32),
            DType::F64 => Ok(Self::F64),
            _ => Err(QuantizationError::UnsupportedInputDType { dtype }),
        }
    }
}

/// Complete, self-validating layout description for one packed tensor.
///
/// Group `g` owns flattened elements `[g * G, min((g + 1) * G, N))` and scale
/// `g`. `packed_value_bytes` is `N` for Q8 and `ceil(N / 2)` for Q4;
/// `scale_bytes` is exactly `4 * ceil(N / G)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantizedTensorMetadata {
    /// Logical row-major tensor shape.
    pub shape: Vec<u64>,
    /// Floating-point dtype of the post-transform quantizer input.
    pub source_dtype: SourceFloatDType,
    /// Symmetric quantization precision.
    pub scheme: SymmetricQuantization,
    /// Number of flattened values sharing each scale.
    pub group_size: QuantizationGroupSize,
    /// Rule used to map logical dimensions into the group stream.
    pub group_layout: QuantizedGroupLayout,
    /// Bit-level value packing rule.
    pub packed_value_layout: PackedValueLayout,
    /// Scale encoding and ordering rule.
    pub scale_layout: ScaleLayout,
    /// Ordering of packed-value and scale regions in a tensor payload.
    pub payload_layout: QuantizedPayloadLayout,
    /// Product of all logical dimensions.
    pub num_elements: u64,
    /// Number of scales and contiguous flattened groups.
    pub group_count: u64,
    /// Exact byte length of the packed-value region.
    pub packed_value_bytes: u64,
    /// Exact byte length of the scale region.
    pub scale_bytes: u64,
    /// SHA-256 over the exact packed-values-then-little-endian-scales payload.
    ///
    /// Version-one artifacts omit this field. Version two requires it for every
    /// tensor so the complete sidecar can be checked before model mutation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload_sha256: Option<String>,
}

impl QuantizedTensorMetadata {
    /// Derives canonical metadata from a source shape, dtype, and configuration.
    pub fn new(
        shape: &[usize],
        source_dtype: SourceFloatDType,
        config: WeightQuantizationConfig,
    ) -> Result<Self> {
        let mut shape_wire = Vec::new();
        shape_wire.try_reserve_exact(shape.len()).map_err(|_| {
            QuantizationError::AllocationFailed {
                context: "quantized tensor shape",
                requested: shape.len(),
            }
        })?;
        for &dimension in shape {
            shape_wire.push(
                u64::try_from(dimension)
                    .map_err(|_| QuantizationError::ShapeDimensionOverflow { dimension })?,
            );
        }

        // Verified exact counts: `⌈n / G⌉` groups, `n` or `⌈n / 2⌉` code bytes, four scale bytes per group.
        let counts = canonical_counts(&shape_wire, config.group_size, config.scheme)
            .ok_or(QuantizationError::ShapeElementOverflow)?;

        Ok(Self {
            shape: shape_wire,
            source_dtype,
            scheme: config.scheme,
            group_size: config.group_size,
            group_layout: QuantizedGroupLayout::FlatRowMajorContiguous,
            packed_value_layout: packed_layout(config.scheme),
            scale_layout: ScaleLayout::F32LittleEndianPerGroup,
            payload_layout: QuantizedPayloadLayout::PackedValuesThenScales,
            num_elements: counts.elements,
            group_count: counts.groups,
            packed_value_bytes: counts.packed_bytes,
            scale_bytes: counts.scale_bytes,
            payload_sha256: None,
        })
    }

    /// Stable report label of the installed runtime form, Burn block-QFloat.
    ///
    /// Loading records `burn-qfloat-symmetric-{q8|q4}-g{G}-block-1xg`: one scale
    /// per `[1, G]` block of an `[output, input]` matrix. Conversion records the
    /// storage form of the same payload with
    /// [`WeightQuantizationConfig::storage_label`].
    #[must_use]
    pub fn runtime_label(&self) -> String {
        format!(
            "burn-qfloat-symmetric-{}-g{}-block-1xg",
            self.scheme.label(),
            self.group_size.get()
        )
    }

    /// Validates all redundant counts and fixed layout discriminants.
    pub fn validate(&self) -> Result<()> {
        // The group, scale, and payload vocabularies each have exactly one
        // variant, so deserialization has already fixed those discriminants.
        // These irrefutable patterns turn a future variant into a compile error
        // here, forcing its validation rule to be written before it can ship.
        let QuantizedGroupLayout::FlatRowMajorContiguous = self.group_layout;
        let ScaleLayout::F32LittleEndianPerGroup = self.scale_layout;
        let QuantizedPayloadLayout::PackedValuesThenScales = self.payload_layout;
        // Verified: `None` exactly when every count and the packed layout follow from the shape.
        let fault = metadata_fault(
            &self.shape,
            self.recorded_counts(),
            self.group_size,
            self.scheme,
            self.packed_value_layout,
        );
        match fault {
            None => {}
            Some(MetadataFault::Shape) => return Err(QuantizationError::ShapeElementOverflow),
            Some(MetadataFault::Elements { expected }) => {
                return invalid_metadata(format!(
                    "num_elements {} does not match shape product {expected}",
                    self.num_elements
                ));
            }
            Some(MetadataFault::Groups { expected }) => {
                return invalid_metadata(format!(
                    "group_count {} does not match expected {expected}",
                    self.group_count
                ));
            }
            Some(MetadataFault::PackedBytes { expected }) => {
                return invalid_metadata(format!(
                    "packed_value_bytes {} does not match expected {expected}",
                    self.packed_value_bytes
                ));
            }
            Some(MetadataFault::ScaleBytes { expected }) => {
                return invalid_metadata(format!(
                    "scale_bytes {} does not match expected {expected}",
                    self.scale_bytes
                ));
            }
            Some(MetadataFault::Layout) => {
                return invalid_metadata("packed-value layout does not match scheme");
            }
        }
        if let Some(digest) = &self.payload_sha256 {
            validate_sha256(digest, "packed tensor payload")?;
        }
        Ok(())
    }

    /// Collects the redundant counts that [`Self::validate`] checks against the shape.
    fn recorded_counts(&self) -> RecordedCounts {
        RecordedCounts {
            elements: self.num_elements,
            groups: self.group_count,
            packed_bytes: self.packed_value_bytes,
            scale_bytes: self.scale_bytes,
        }
    }

    /// Converts the logical shape into host dimensions after validation.
    pub fn host_shape(&self) -> Result<Vec<usize>> {
        self.validate()?;
        let mut shape = Vec::new();
        shape.try_reserve_exact(self.shape.len()).map_err(|_| {
            QuantizationError::AllocationFailed {
                context: "host tensor shape",
                requested: self.shape.len(),
            }
        })?;
        for &dimension in &self.shape {
            shape.push(
                usize::try_from(dimension)
                    .map_err(|_| QuantizationError::PlatformDimensionOverflow { dimension })?,
            );
        }
        Ok(shape)
    }

    /// Verifies that flattened groups are also exact Burn rectangular blocks.
    ///
    /// Both supported artifact versions group the row-major stream contiguously. For a
    /// matrix `[output, input]`, that stream is representable as Burn blocks
    /// `[1, group_size]` exactly when every input row ends on a group boundary.
    /// Packed-U32 storage additionally requires the input width to contain a
    /// whole number of four Q8 or eight Q4 values.
    pub fn validate_burn_qfloat_layout(&self) -> Result<()> {
        let shape = self.host_shape()?;
        // Verified: `None` exactly for a group-aligned matrix with one scale per block. Its
        // rows then fill whole packed `u32` words too, because group sizes are multiples of
        // eight. A validated entry with whole-group rows can still fail with `Blocks`, but
        // only on a host narrower than 64 bits.
        match block_fault(&shape, self.group_size, self.group_count) {
            None => Ok(()),
            Some(BlockFault::Rank) => Err(QuantizationError::BurnQFloatIncompatible {
                reason: format!("expected a rank-two matrix, found shape {shape:?}"),
            }),
            Some(BlockFault::Columns { columns }) => {
                Err(QuantizationError::BurnQFloatIncompatible {
                    reason: format!(
                        "innermost dimension {columns} is not divisible by group size {}",
                        self.group_size.get()
                    ),
                })
            }
            Some(BlockFault::Blocks) => Err(QuantizationError::ShapeElementOverflow),
            Some(BlockFault::Groups) => Err(QuantizationError::ByteLengthOverflow {
                context: "Burn QFloat scale count conversion",
            }),
            Some(BlockFault::Scales { expected, actual }) => {
                Err(QuantizationError::ScaleCountMismatch { expected, actual })
            }
        }
    }

    /// Converts validated element, group, and packed-byte counts without truncation.
    pub(crate) fn host_counts(&self) -> Result<(usize, usize, usize)> {
        self.validate()?;
        let elements = usize::try_from(self.num_elements).map_err(|_| {
            QuantizationError::ByteLengthOverflow {
                context: "host element count conversion",
            }
        })?;
        let groups = usize::try_from(self.group_count).map_err(|_| {
            QuantizationError::ByteLengthOverflow {
                context: "host group count conversion",
            }
        })?;
        let packed = usize::try_from(self.packed_value_bytes).map_err(|_| {
            QuantizationError::ByteLengthOverflow {
                context: "host packed length conversion",
            }
        })?;
        Ok((elements, groups, packed))
    }
}

/// Deterministic manifest for all quantized tensors in a Burnpack artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BurnpackQuantizationManifest {
    /// Schema and wire-layout version.
    pub format_version: u32,
    /// Byte order used for scale payloads.
    pub byte_order: BurnpackByteOrder,
    /// Direct backend execution availability.
    pub packed_execution: PackedExecutionSupport,
    /// Exact checkpoint and architecture content binding, required by version two.
    ///
    /// Version-one artifacts omit this field and remain readable, but cannot
    /// content-bind source-payload bypass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<BurnpackProvenance>,
    /// Tensor metadata keyed by architecture-owned parameter name.
    #[serde(deserialize_with = "deserialize_unique_map")]
    pub tensors: BTreeMap<String, QuantizedTensorMetadata>,
}

impl BurnpackQuantizationManifest {
    /// Creates the legacy, provenance-free version-one manifest used by the
    /// original public API.
    ///
    /// Architecture-aware writers should use [`QuantizedBurnpackSession`](super::QuantizedBurnpackSession),
    /// whose checkpoint conversion path binds provenance and publishes v2.
    #[must_use]
    #[deprecated(
        since = "0.1.0",
        note = "implicitly creates the legacy v1 form; call new_legacy_v1, or stage through QuantizedBurnpackSession for v2"
    )]
    pub fn new() -> Self {
        Self::new_legacy_v1()
    }

    /// Creates an explicitly legacy, provenance-free version-one manifest.
    ///
    /// This constructor is intentionally named: the current writer format is v2,
    /// which cannot be valid until checkpoint provenance and every payload digest
    /// have been bound. Architecture-aware callers should use
    /// [`QuantizedBurnpackSession`](super::QuantizedBurnpackSession), which stages
    /// this legacy form privately and promotes it atomically during binding.
    #[must_use]
    pub fn new_legacy_v1() -> Self {
        Self {
            format_version: BURNPACK_QUANTIZATION_FORMAT_VERSION_V1,
            byte_order: BurnpackByteOrder::LittleEndian,
            packed_execution: PackedExecutionSupport::Unavailable,
            provenance: None,
            tensors: BTreeMap::new(),
        }
    }

    /// Promotes a legacy in-progress manifest to v2 with validated provenance.
    pub fn bind_provenance(&mut self, provenance: BurnpackProvenance) -> Result<()> {
        provenance.validate()?;
        let mut candidate = self.clone();
        candidate.format_version = BURNPACK_QUANTIZATION_FORMAT_VERSION_CURRENT;
        candidate.provenance = Some(provenance);
        candidate.validate()?;
        *self = candidate;
        Ok(())
    }

    /// Inserts one tensor, rejecting empty and duplicate architecture keys.
    pub fn insert(
        &mut self,
        name: impl Into<String>,
        metadata: QuantizedTensorMetadata,
    ) -> Result<()> {
        let name = name.into();
        if name.is_empty() {
            return Err(QuantizationError::EmptyTensorName);
        }
        metadata.validate()?;
        if self.tensors.contains_key(&name) {
            return Err(QuantizationError::DuplicateManifestTensor { name });
        }
        self.tensors.insert(name, metadata);
        Ok(())
    }

    /// Validates the schema version and every tensor's redundant layout fields.
    pub fn validate(&self) -> Result<()> {
        // Verified: provenance and payload digests exist exactly in version two.
        match format_fault(self.format_version, self.provenance.is_some()) {
            None => {}
            Some(FormatFault::UnexpectedProvenance) => {
                return Err(QuantizationError::InvalidProvenance {
                    reason: "format version one must not claim v2 provenance".into(),
                });
            }
            Some(FormatFault::MissingProvenance) => {
                return Err(QuantizationError::InvalidProvenance {
                    reason: "format version two requires checkpoint and load-plan provenance"
                        .into(),
                });
            }
            Some(FormatFault::UnknownVersion) => {
                return Err(QuantizationError::UnsupportedFormatVersion {
                    version: self.format_version,
                });
            }
        }
        if let Some(provenance) = &self.provenance {
            provenance.validate()?;
        }
        for (name, metadata) in &self.tensors {
            if name.is_empty() {
                return Err(QuantizationError::EmptyTensorName);
            }
            metadata.validate()?;
            let reason = match digest_fault(self.format_version, metadata.payload_sha256.is_some())
            {
                None => continue,
                Some(DigestFault::Unexpected) => {
                    format!("format version one tensor `{name}` must not claim a v2 payload digest")
                }
                Some(DigestFault::Missing) => {
                    format!("format version two tensor `{name}` is missing its payload SHA-256")
                }
            };
            return Err(QuantizationError::InvalidProvenance { reason });
        }
        Ok(())
    }

    /// Serializes validated metadata as deterministic pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parses JSON and validates every derived count before returning it.
    pub fn from_json(json: &str) -> Result<Self> {
        let manifest: Self = serde_json::from_str(json)?;
        manifest.validate()?;
        Ok(manifest)
    }
}

/// Backward-compatible default for callers compiled against the version-one API.
///
/// The default is intentionally equivalent to [`Self::new_legacy_v1`]. New
/// architecture-aware artifacts do not use this implementation: they become v2
/// only after a [`BurnpackProvenance`] binding validates their checkpoint, plan,
/// and payload digests.
impl Default for BurnpackQuantizationManifest {
    /// Retains the original constructor's explicit provenance-free v1 semantics.
    fn default() -> Self {
        Self::new_legacy_v1()
    }
}

/// Preserves a violated wire-format invariant as a contextual, non-panicking error.
fn invalid_metadata<T>(reason: impl Into<String>) -> Result<T> {
    Err(QuantizationError::InvalidMetadata {
        reason: reason.into(),
    })
}
