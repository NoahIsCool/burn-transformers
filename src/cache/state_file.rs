//! Container of saved decode states: SafeTensors with a versioned description.
//!
//! # Format
//!
//! A state file is an ordinary SafeTensors file, so any SafeTensors reader can
//! open it: an eight-byte little-endian header length `n`, `n` bytes of JSON
//! that give every tensor's name, dtype, shape, and byte range, and then the
//! tensors' bytes without gaps. What makes it a state file is one entry of the
//! header's `__metadata__` object, [`DESCRIPTION_KEY`], whose value is again a
//! JSON document:
//!
//! ```json
//! {"version": 1, "kind": "...", "identity": "...", "state": {}}
//! ```
//!
//! `kind` names the state type that wrote the file, `identity` is the caller's
//! name for the exact model, and `state` holds the kind's geometry and row
//! lengths. A change to any of their meanings raises [`STATE_FILE_VERSION`].
//! One single entry keeps the header, and so the whole file, a function of the
//! saved state alone; SafeTensors writes several entries in hash order.
//!
//! # Trust
//!
//! A reader believes nothing it has not checked. It
//!
//! 1. reads the header only if its declared length fits both the file and a
//!    limit derived from the receiving state;
//! 2. accepts one version, one kind, and one identity;
//! 3. lets the state type compare the described geometry with its own and
//!    derive from it the exact list of tensors the file must hold;
//! 4. requires exactly those names, dtypes, and shapes, with byte ranges that
//!    cover the rest of the file without gap or overlap.
//!
//! Every allocation is therefore bounded by the size of the receiving state or
//! of the file itself. The *values* cannot be checked: a file made for the
//! right model may still hold a history that nobody typed. Load only files you
//! would also trust as a prompt, and keep saved states as private as the text
//! they were computed from, which can be reconstructed from them.
//!
//! # Atomic replacement
//!
//! [`save_atomically`] writes next to the destination and renames the finished
//! file over it, so an interrupted save leaves the previous file as it was.

use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use burn::tensor::{DType, TensorData};
use safetensors::{
    Dtype,
    tensor::{Metadata, TensorInfo},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use super::TensorCacheError;

/// Version of the state-file format that this library writes and reads.
pub const STATE_FILE_VERSION: u64 = 1;

/// Metadata entry that holds the description of the saved state.
const DESCRIPTION_KEY: &str = "burn-transformers.decode-state";

/// Longest accepted model identity, in bytes.
const MAX_IDENTITY_BYTES: usize = 1024;

/// Longest header that SafeTensors readers accept.
const MAX_HEADER_BYTES: u64 = 100_000_000;

/// Bytes of the header-length prefix.
const PREFIX_BYTES: u64 = 8;

/// Result of saving or loading a decode state.
pub(crate) type StateFileResult<T> = Result<T, StateFileError>;

/// Reason a decode state could not be saved to, or loaded from, a file.
///
/// A failed load leaves the receiving state unchanged.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StateFileError {
    /// Another error, with the path of the file it concerns.
    #[error("{}: {source}", path.display())]
    AtPath {
        /// File that was being saved or loaded.
        path: PathBuf,
        /// What went wrong.
        #[source]
        source: Box<StateFileError>,
    },
    /// The operating system refused a file operation.
    #[error("cannot {operation}: {source}")]
    Io {
        /// Operation that failed.
        operation: &'static str,
        /// Error of the operating system.
        #[source]
        source: io::Error,
    },
    /// The bytes are not a well-formed state file.
    #[error("malformed decode-state file: {reason}")]
    Malformed {
        /// First violated rule.
        reason: String,
    },
    /// The file was written in another version of the format.
    #[error("the decode-state file has format version {found}, but this library reads {supported}")]
    Version {
        /// Version named by the file.
        found: u64,
        /// The one version this library reads.
        supported: u64,
    },
    /// The file belongs to another model.
    #[error("the decode-state file belongs to model {found:?}, not to {expected:?}")]
    Identity {
        /// Identity given by the caller.
        expected: String,
        /// Identity stored in the file, shortened when it is long.
        found: String,
    },
    /// The file describes a state of another shape, dtype, or cache layout.
    #[error(
        "the decode-state file does not fit this state: {field} is {found} in the file and \
         {expected} in the state"
    )]
    Geometry {
        /// Path of the first differing field of the description.
        field: String,
        /// Value of the receiving state.
        expected: String,
        /// Value in the file.
        found: String,
    },
    /// The caller's model identity is empty or too long to be stored.
    #[error("a model identity needs 1 to {limit} bytes, found {actual}")]
    InvalidIdentity {
        /// Length of the given identity in bytes.
        actual: usize,
        /// Longest accepted identity in bytes.
        limit: usize,
    },
    /// The state has more tensors than one SafeTensors header can list.
    #[error("the decode state needs a header of {actual} bytes; SafeTensors allows {limit}")]
    HeaderTooLarge {
        /// Bytes the header would need.
        actual: u64,
        /// Longest header that readers accept.
        limit: u64,
    },
    /// The state stores a tensor type that SafeTensors cannot represent.
    #[error("cannot store {dtype:?} tensors in a decode-state file")]
    UnsupportedDType {
        /// Unsupported dtype.
        dtype: DType,
    },
    /// A tensor could not be read from its device.
    #[error("cannot read tensor `{tensor}` from its device: {reason}")]
    Device {
        /// Name of the tensor in the file.
        tensor: String,
        /// Error of the backend.
        reason: String,
    },
    /// The state cannot be saved or loaded now, for example inside a transaction.
    #[error(transparent)]
    State(
        /// Rejected cache operation.
        #[from]
        TensorCacheError,
    ),
}

impl StateFileError {
    /// Builds an error about the file's contents.
    pub(crate) fn malformed(reason: impl Into<String>) -> Self {
        Self::Malformed {
            reason: reason.into(),
        }
    }

    /// Adds the path of the file that the error concerns.
    fn at(self, path: &Path) -> Self {
        Self::AtPath {
            path: path.to_owned(),
            source: Box::new(self),
        }
    }

    /// Returns the underlying error without the path that [`AtPath`](Self::AtPath) adds.
    #[must_use]
    pub fn without_path(&self) -> &Self {
        match self {
            Self::AtPath { source, .. } => source.without_path(),
            other => other,
        }
    }
}

/// Names a failed file operation; used with `map_err`.
fn io_error(operation: &'static str) -> impl Fn(io::Error) -> StateFileError {
    move |source| StateFileError::Io { operation, source }
}

/// JSON document under [`DESCRIPTION_KEY`].
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Description<S> {
    /// Format version, checked before anything else is interpreted.
    version: u64,
    /// State type that wrote the file.
    kind: String,
    /// The caller's name for the exact model.
    identity: String,
    /// Geometry and lengths as defined by the state type.
    state: S,
}

/// The part of a description that every version of the format shares.
#[derive(Debug, Deserialize)]
struct DescribedVersion {
    /// Format version.
    version: u64,
}

/// Name, type, and shape of one tensor in a state file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StoredTensor {
    /// Unique name within the file.
    name: String,
    /// Element type in Burn's terms.
    dtype: DType,
    /// Extents, outermost first.
    shape: Vec<usize>,
}

impl StoredTensor {
    /// Describes a tensor to be written or expected.
    pub(crate) const fn new(name: String, dtype: DType, shape: Vec<usize>) -> Self {
        Self { name, dtype, shape }
    }

    /// Returns the name within the file.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// Returns the number of bytes, or `None` when it does not fit `usize`.
    fn byte_len(&self) -> Option<usize> {
        self.shape
            .iter()
            .try_fold(self.dtype.size(), |bytes, &extent| {
                bytes.checked_mul(extent)
            })
    }
}

/// Returns the SafeTensors name of a dtype whose bytes both formats store alike.
///
/// Burn's `Flex32` is excluded: SafeTensors has no name for it, and calling it
/// `F32` would lose the distinction that the receiving state must check.
pub(crate) fn stored_dtype(dtype: DType) -> StateFileResult<Dtype> {
    match dtype {
        DType::F64 => Ok(Dtype::F64),
        DType::F32 => Ok(Dtype::F32),
        DType::F16 => Ok(Dtype::F16),
        DType::BF16 => Ok(Dtype::BF16),
        DType::I64 => Ok(Dtype::I64),
        DType::I32 => Ok(Dtype::I32),
        _ => Err(StateFileError::UnsupportedDType { dtype }),
    }
}

/// Converts between native and little-endian order, in place.
///
/// SafeTensors stores little-endian elements of `width` bytes; Burn holds them
/// in the host's order. The conversion is its own inverse and does nothing on
/// little-endian hosts.
fn swap_native_and_little_endian(bytes: &mut [u8], width: usize) {
    if cfg!(target_endian = "big") {
        reverse_elements(bytes, width);
    }
}

/// Reverses the bytes of every element of `width` bytes.
fn reverse_elements(bytes: &mut [u8], width: usize) {
    for element in bytes.chunks_exact_mut(width) {
        element.reverse();
    }
}

/// Bounds the header of a state with `tensors` tensors and `rows` rows in `groups` cache groups.
///
/// A tensor entry is a name of at most five short words and numbers, a dtype,
/// at most four extents, and two offsets, below 512 bytes in total. The
/// description repeats a few fields per group and one or two lengths per row;
/// its quotes are escaped once more inside the metadata string. The limits are
/// generous so that other tools may reformat the header.
pub(crate) fn header_limit(tensors: usize, rows: usize, groups: usize) -> u64 {
    let bytes = tensors
        .saturating_mul(512)
        .saturating_add(rows.saturating_mul(128))
        .saturating_add(groups.saturating_mul(4096))
        .saturating_add(1 << 16);
    u64::try_from(bytes)
        .unwrap_or(MAX_HEADER_BYTES)
        .min(MAX_HEADER_BYTES)
}

/// Checks a model identity before it is stored or compared.
fn validate_identity(identity: &str) -> StateFileResult<()> {
    if (1..=MAX_IDENTITY_BYTES).contains(&identity.len()) {
        Ok(())
    } else {
        Err(StateFileError::InvalidIdentity {
            actual: identity.len(),
            limit: MAX_IDENTITY_BYTES,
        })
    }
}

/// Writes a state file: header, then each tensor's bytes as `data` produces them.
///
/// `data(i)` returns the contents of `tensors[i]` and is called once per
/// tensor in file order, so at most one tensor is held in host memory. Wider
/// element types come first, which keeps every tensor aligned to its elements.
///
/// # Errors
///
/// Returns an error for an invalid identity, an unsupported dtype, a header
/// beyond the SafeTensors limit, a failing `data` call, or a failing writer.
/// The written prefix is then useless; see [`save_atomically`].
pub(crate) fn write_state_file<S: Serialize>(
    mut writer: impl Write,
    kind: &'static str,
    identity: &str,
    state: &S,
    tensors: &[StoredTensor],
    mut data: impl FnMut(usize) -> StateFileResult<TensorData>,
) -> StateFileResult<()> {
    validate_identity(identity)?;
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&index| core::cmp::Reverse(tensors[index].dtype.size()));
    let mut end = 0_usize;
    let mut infos = Vec::with_capacity(tensors.len());
    for &index in &order {
        let tensor = &tensors[index];
        let start = end;
        end = tensor
            .byte_len()
            .and_then(|bytes| start.checked_add(bytes))
            .ok_or_else(|| StateFileError::malformed("the tensors exceed the address space"))?;
        infos.push((
            tensor.name.clone(),
            TensorInfo {
                dtype: stored_dtype(tensor.dtype)?,
                shape: tensor.shape.clone(),
                data_offsets: (start, end),
            },
        ));
    }
    let description = to_json(&Description {
        version: STATE_FILE_VERSION,
        kind: kind.to_owned(),
        identity: identity.to_owned(),
        state,
    })?;
    let metadata = HashMap::from([(DESCRIPTION_KEY.to_owned(), description)]);
    let metadata = Metadata::new(Some(metadata), infos)
        .map_err(|error| StateFileError::malformed(format!("inconsistent tensor list: {error}")))?;
    let mut header = to_json(&metadata)?.into_bytes();
    // SafeTensors pads the header with spaces so the data starts at a multiple of eight.
    header.resize(header.len().next_multiple_of(PREFIX_BYTES as usize), b' ');
    let header_bytes = header.len() as u64;
    if header_bytes > MAX_HEADER_BYTES {
        return Err(StateFileError::HeaderTooLarge {
            actual: header_bytes,
            limit: MAX_HEADER_BYTES,
        });
    }
    let write_error = io_error("write the decode-state file");
    writer
        .write_all(&header_bytes.to_le_bytes())
        .and_then(|()| writer.write_all(&header))
        .map_err(&write_error)?;
    for index in order {
        let tensor = &tensors[index];
        let data = data(index)?;
        // The planner and the cache groups describe the same slots; a
        // difference would otherwise shift every later tensor silently.
        if data.dtype != tensor.dtype || data.shape.as_slice() != tensor.shape {
            return Err(StateFileError::Device {
                tensor: tensor.name.clone(),
                reason: format!(
                    "expected {:?} {:?}, got {:?} {:?}",
                    tensor.dtype, tensor.shape, data.dtype, data.shape
                ),
            });
        }
        if cfg!(target_endian = "big") {
            let mut bytes = data.as_bytes().to_vec();
            swap_native_and_little_endian(&mut bytes, tensor.dtype.size());
            writer.write_all(&bytes).map_err(&write_error)?;
        } else {
            writer.write_all(data.as_bytes()).map_err(&write_error)?;
        }
    }
    writer.flush().map_err(&write_error)
}

/// Serializes one of the format's own documents.
fn to_json(document: &impl Serialize) -> StateFileResult<String> {
    serde_json::to_string(document)
        .map_err(|error| StateFileError::malformed(format!("cannot describe the state: {error}")))
}

/// An opened state file whose header has been checked for `version`, `kind`, and `identity`.
#[derive(Debug)]
pub(crate) struct StateFile<R> {
    /// Source of the tensors' bytes.
    reader: R,
    /// Reader position, so that consecutive tensors need no seek.
    position: u64,
    /// Offset of the first tensor byte in the file.
    data_start: u64,
    /// Tensor names, types, shapes, and contiguous byte ranges.
    tensors: Metadata,
    /// Undecoded geometry and lengths of the state type.
    state: Value,
}

impl<R: Read + Seek> StateFile<R> {
    /// Reads and checks the header; no tensor byte is read yet.
    ///
    /// `header_limit` bounds the header (see [`header_limit`]).
    ///
    /// # Errors
    ///
    /// Returns an error for unreadable or malformed bytes, a header beyond the
    /// limit, ranges that do not cover the file exactly, and another version,
    /// kind, or identity.
    pub(crate) fn open(
        mut reader: R,
        kind: &'static str,
        identity: &str,
        header_limit: u64,
    ) -> StateFileResult<Self> {
        validate_identity(identity)?;
        let seek_error = io_error("inspect the decode-state file");
        let file_bytes = reader.seek(SeekFrom::End(0)).map_err(&seek_error)?;
        reader.rewind().map_err(&seek_error)?;
        let read_error = io_error("read the decode-state file");
        let Some(after_prefix) = file_bytes.checked_sub(PREFIX_BYTES) else {
            return Err(StateFileError::malformed(format!(
                "{file_bytes} bytes cannot hold a header length"
            )));
        };
        let mut prefix = [0_u8; PREFIX_BYTES as usize];
        reader.read_exact(&mut prefix).map_err(&read_error)?;
        let header_bytes = u64::from_le_bytes(prefix);
        if header_bytes > after_prefix || header_bytes > header_limit {
            return Err(StateFileError::malformed(format!(
                "a header of {header_bytes} bytes exceeds the {after_prefix} bytes that follow, \
                 or the limit of {header_limit} for this state"
            )));
        }
        // Both limits hold, and `header_limit` is far below `usize::MAX`.
        let mut header = vec![0_u8; header_bytes as usize];
        reader.read_exact(&mut header).map_err(&read_error)?;
        if header.first() != Some(&b'{') {
            return Err(StateFileError::malformed("the header is not a JSON object"));
        }
        // Validates that the byte ranges tile the data and match dtype and shape.
        let tensors: Metadata = serde_json::from_slice(&header)
            .map_err(|error| StateFileError::malformed(format!("invalid header: {error}")))?;
        let data_bytes = after_prefix - header_bytes;
        if tensors.data_len() as u64 != data_bytes {
            return Err(StateFileError::malformed(format!(
                "the header describes {} bytes of tensors, but {data_bytes} follow it",
                tensors.data_len()
            )));
        }
        let state = described_state(&tensors, kind, identity)?;
        let data_start = PREFIX_BYTES + header_bytes;
        Ok(Self {
            reader,
            position: data_start,
            data_start,
            tensors,
            state,
        })
    }

    /// Decodes the geometry and lengths written by the state type.
    pub(crate) fn description<S: DeserializeOwned>(&self) -> StateFileResult<S> {
        S::deserialize(&self.state)
            .map_err(|error| StateFileError::malformed(format!("invalid state: {error}")))
    }

    /// Requires that the file holds exactly the `expected` tensors.
    pub(crate) fn expect_exactly(&self, expected: &[StoredTensor]) -> StateFileResult<()> {
        for tensor in expected {
            let Some(found) = self.tensors.info(&tensor.name) else {
                return Err(StateFileError::malformed(format!(
                    "tensor `{}` is missing",
                    tensor.name
                )));
            };
            let dtype = stored_dtype(tensor.dtype)?;
            if found.dtype != dtype || found.shape != tensor.shape {
                return Err(StateFileError::malformed(format!(
                    "tensor `{}` is {:?} {:?} instead of {dtype:?} {:?}",
                    tensor.name, found.dtype, found.shape, tensor.shape
                )));
            }
        }
        // Expected names are distinct, so equal counts mean equal sets.
        let found = self.tensors.tensors().len();
        if found == expected.len() {
            Ok(())
        } else {
            Err(StateFileError::malformed(format!(
                "the file holds {found} tensors, but its description needs {}",
                expected.len()
            )))
        }
    }

    /// Reads one tensor that [`expect_exactly`](Self::expect_exactly) has accepted.
    pub(crate) fn read(&mut self, tensor: &StoredTensor) -> StateFileResult<TensorData> {
        let Some(info) = self.tensors.info(&tensor.name) else {
            return Err(StateFileError::malformed(format!(
                "tensor `{}` is missing",
                tensor.name
            )));
        };
        let (start, end) = info.data_offsets;
        // The ranges tile the data section, whose length was compared with the
        // file's, so neither the sum nor the allocation can exceed the file.
        let offset = self.data_start + start as u64;
        if self.position != offset {
            self.reader
                .seek(SeekFrom::Start(offset))
                .map_err(io_error("seek in the decode-state file"))?;
        }
        let mut bytes = vec![0_u8; end - start];
        self.reader
            .read_exact(&mut bytes)
            .map_err(io_error("read the decode-state file"))?;
        self.position = self.data_start + end as u64;
        swap_native_and_little_endian(&mut bytes, tensor.dtype.size());
        Ok(TensorData::from_bytes_vec(
            bytes,
            tensor.shape.clone(),
            tensor.dtype,
        ))
    }
}

/// Extracts the state's own description after checking version, kind, and identity.
fn described_state(
    tensors: &Metadata,
    kind: &'static str,
    identity: &str,
) -> StateFileResult<Value> {
    let Some(text) = tensors
        .metadata()
        .as_ref()
        .and_then(|metadata| metadata.get(DESCRIPTION_KEY))
    else {
        return Err(StateFileError::malformed(format!(
            "the metadata has no `{DESCRIPTION_KEY}` entry; this is not a decode-state file"
        )));
    };
    let invalid = |error| StateFileError::malformed(format!("invalid description: {error}"));
    // Another version may have other fields, so its number is read alone first.
    let DescribedVersion { version } = serde_json::from_str(text).map_err(invalid)?;
    if version != STATE_FILE_VERSION {
        return Err(StateFileError::Version {
            found: version,
            supported: STATE_FILE_VERSION,
        });
    }
    let description: Description<Value> = serde_json::from_str(text).map_err(invalid)?;
    if description.identity != identity {
        return Err(StateFileError::Identity {
            expected: identity.to_owned(),
            found: shortened(&description.identity),
        });
    }
    if description.kind != kind {
        return Err(StateFileError::Geometry {
            field: "kind".to_owned(),
            expected: format!("{kind:?}"),
            found: format!("{:?}", shortened(&description.kind)),
        });
    }
    Ok(description.state)
}

/// Shortens text from an untrusted file for an error message.
fn shortened(text: &str) -> String {
    /// Most characters that a message shows.
    const LIMIT: usize = 200;
    match text.char_indices().nth(LIMIT) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.to_owned(),
    }
}

/// Requires equal descriptions and names the first field that differs.
///
/// Comparing the serialized forms reports every present and future field by
/// its path without a hand-written list.
pub(crate) fn require_equal_geometry(
    expected: &impl Serialize,
    found: &impl Serialize,
) -> StateFileResult<()> {
    let value = |document: Result<Value, serde_json::Error>| {
        document.map_err(|error| StateFileError::malformed(format!("invalid geometry: {error}")))
    };
    let expected = value(serde_json::to_value(expected))?;
    let found = value(serde_json::to_value(found))?;
    match first_difference("", &expected, &found) {
        None => Ok(()),
        Some((field, expected, found)) => Err(StateFileError::Geometry {
            field,
            expected,
            found,
        }),
    }
}

/// Returns the path and both values of the first place where two JSON documents differ.
fn first_difference(
    path: &str,
    expected: &Value,
    found: &Value,
) -> Option<(String, String, String)> {
    let show = |value: Option<&Value>| {
        value.map_or_else(
            || "absent".to_owned(),
            |value| shortened(&value.to_string()),
        )
    };
    match (expected, found) {
        (Value::Object(expected), Value::Object(found)) => {
            expected.keys().chain(found.keys()).find_map(|key| {
                let separator = if path.is_empty() { "" } else { "." };
                let path = format!("{path}{separator}{key}");
                match (expected.get(key), found.get(key)) {
                    (Some(expected), Some(found)) => first_difference(&path, expected, found),
                    (expected, found) => Some((path, show(expected), show(found))),
                }
            })
        }
        (Value::Array(expected), Value::Array(found)) if expected.len() == found.len() => expected
            .iter()
            .zip(found)
            .enumerate()
            .find_map(|(index, (expected, found))| {
                first_difference(&format!("{path}[{index}]"), expected, found)
            }),
        (Value::Array(expected), Value::Array(found)) => Some((
            format!("the length of {path}"),
            expected.len().to_string(),
            found.len().to_string(),
        )),
        _ if expected == found => None,
        _ => Some((path.to_owned(), show(Some(expected)), show(Some(found)))),
    }
}

/// Runs `write` on a new file beside `path` and renames it to `path` when complete.
///
/// The data is flushed to the storage device before the rename, so after a
/// crash `path` names either the old file or the complete new one. On error
/// the unfinished file is removed.
///
/// # Errors
///
/// Returns an error, with the path, for a path without a file name, a failing
/// `write`, and every failing file operation.
pub(crate) fn save_atomically(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> StateFileResult<()>,
) -> StateFileResult<()> {
    /// Distinguishes simultaneous saves of one process.
    static SAVES: AtomicU64 = AtomicU64::new(0);

    let attempt = || {
        let Some(name) = path.file_name() else {
            return Err(StateFileError::Io {
                operation: "create the decode-state file",
                source: io::Error::new(io::ErrorKind::InvalidInput, "the path names no file"),
            });
        };
        let mut unfinished = std::ffi::OsString::from(".");
        unfinished.push(name);
        unfinished.push(format!(
            ".{}-{}.unfinished",
            std::process::id(),
            SAVES.fetch_add(1, Ordering::Relaxed)
        ));
        let unfinished = path.with_file_name(unfinished);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&unfinished)
            .map_err(io_error("create the decode-state file"))?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        let written = write(&mut writer)
            .and_then(|()| {
                writer
                    .into_inner()
                    .map_err(io::IntoInnerError::into_error)
                    .and_then(|file| file.sync_all())
                    .map_err(io_error("write the decode-state file"))
            })
            .and_then(|()| {
                fs::rename(&unfinished, path).map_err(io_error("replace the decode-state file"))
            });
        if written.is_err() {
            // The first error is the one to report.
            let _ = fs::remove_file(&unfinished);
        }
        written
    };
    attempt().map_err(|error| error.at(path))
}

/// Opens `path` and runs `load` on it, adding the path to every error.
pub(crate) fn load_from_path<T>(
    path: &Path,
    load: impl FnOnce(File) -> StateFileResult<T>,
) -> StateFileResult<T> {
    File::open(path)
        .map_err(io_error("open the decode-state file"))
        .and_then(load)
        .map_err(|error| error.at(path))
}

#[cfg(test)]
#[path = "state_file_tests.rs"]
mod tests;
