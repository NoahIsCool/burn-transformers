//! Failures specific to GGUF files.

use std::io;

use thiserror::Error;

use super::{GgufTensorType, GgufValueType};

/// Why a GGUF file could not be read or represented.
///
/// Loading wraps this error in [`crate::checkpoint::CheckpointError::Gguf`],
/// which adds the file's path.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GgufError {
    /// The input could not be read.
    #[error("cannot read {context}: {source}")]
    Read {
        /// Part of the file being read.
        context: &'static str,
        /// Operating-system error.
        #[source]
        source: io::Error,
    },
    /// The first four bytes are not `GGUF`.
    #[error("the file starts with {found:02x?} instead of the magic bytes `GGUF`")]
    NotGguf {
        /// The bytes found.
        found: [u8; 4],
    },
    /// The version number is byte-swapped, so the file was written big-endian.
    #[error("the file is big-endian; only little-endian GGUF files are supported")]
    BigEndian,
    /// The file uses a format version this crate does not read.
    #[error("GGUF version {version} is not supported (supported: 2 and 3)")]
    UnsupportedVersion {
        /// Version stored in the file.
        version: u32,
    },
    /// The file ended before the header was complete.
    #[error("the file ends inside {context}: {needed} bytes needed at position {position}")]
    Truncated {
        /// Part of the header being read.
        context: &'static str,
        /// Position of the missing bytes.
        position: u64,
        /// Bytes needed there.
        needed: u64,
    },
    /// A count or size exceeded its configured bound.
    #[error("{kind} {actual} exceeds the limit {limit}")]
    LimitExceeded {
        /// Bounded quantity.
        kind: &'static str,
        /// Value stored in the file.
        actual: u64,
        /// Configured maximum.
        limit: u64,
    },
    /// A metadata entry was malformed.
    #[error("invalid metadata entry `{key}`: {reason}")]
    InvalidMetadata {
        /// Metadata key, or its position when the key itself is invalid.
        key: String,
        /// Violated rule.
        reason: String,
    },
    /// A metadata entry that the model needs is absent.
    #[error("the metadata entry `{key}` is missing")]
    MissingMetadata {
        /// Absent key.
        key: String,
    },
    /// A metadata entry has another type than the format prescribes.
    #[error("the metadata entry `{key}` is {found}, expected {expected}")]
    MetadataType {
        /// Metadata key.
        key: String,
        /// Expected type or value range.
        expected: &'static str,
        /// Stored type.
        found: GgufValueType,
    },
    /// A tensor description was malformed.
    #[error("invalid tensor `{tensor}`: {reason}")]
    InvalidTensor {
        /// Tensor name, or its position when the name itself is invalid.
        tensor: String,
        /// Violated rule.
        reason: String,
    },
    /// A tensor uses a type that this crate cannot decode.
    #[error(
        "tensor `{tensor}` is stored as {tensor_type}, which this crate cannot decode; \
         convert the model to one of: {supported}"
    )]
    UnsupportedTensorType {
        /// Tensor name.
        tensor: String,
        /// Stored type.
        tensor_type: GgufTensorType,
        /// Names of the decodable types.
        supported: String,
    },
    /// The parts of a split model do not fit together.
    #[error("invalid split model: {reason}")]
    InvalidSplit {
        /// Violated rule.
        reason: String,
    },
    /// The model's architecture has no import rules.
    #[error("architecture `{architecture}` cannot be imported (supported: {supported})")]
    UnsupportedArchitecture {
        /// Value of `general.architecture`.
        architecture: String,
        /// Names of the importable architectures.
        supported: String,
    },
    /// The model uses a feature that the target family cannot represent.
    #[error("architecture `{architecture}`: {reason}")]
    UnsupportedFeature {
        /// Value of `general.architecture`.
        architecture: String,
        /// The feature and where the file declares it.
        reason: String,
    },
    /// The embedded tokenizer cannot be reproduced.
    #[error("the embedded tokenizer cannot be used: {reason}")]
    Tokenizer {
        /// Violated rule and the way around it.
        reason: String,
    },
}
