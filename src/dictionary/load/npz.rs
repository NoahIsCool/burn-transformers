//! NumPy archives (`.npz`) as a source of checkpoint tensors.
//!
//! [`NpzArchive`] presents the arrays of an archive as a
//! [`CheckpointManifest`], the inventory that SafeTensors discovery produces.
//! The planner therefore checks their names, shapes, and dtypes, and the
//! executor converts and transposes them, exactly as for SafeTensors.
//!
//! Opening reads only the archive's directory and the array headers. Each
//! payload is read once, on request, into one buffer of its declared size, and
//! its CRC-32 is checked before use. A compressed archive could declare
//! gigabytes in a small file, so all payloads together are limited by the
//! file's own size ([`largest_payload`]).

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

use flate2::{CrcReader, read::DeflateDecoder};

use crate::{
    Error, Result,
    checkpoint::{
        ArtifactLimits, ArtifactSource, CheckpointError, CheckpointManifest, PlannedSource,
        ShardInventory, SourceTensor, TensorInventory, TensorSource,
    },
};

use super::{
    archive::{
        LOCAL_HEADER, Member, Method, TAIL, data_start, header_length, locate_directory,
        parse_directory,
    },
    npy::{ArrayHeader, read_header},
    settings::artifact,
};

/// Largest total size of the decoded arrays in a file of `length` bytes.
///
/// DEFLATE can expand its input 1,032 times. Weights do not come close: normal
/// F32 values compress by a factor of 1.1, the same rounded to BF16 by 2.1, and
/// with nine of ten elements pruned by 12 (measured with NumPy 2.4). A
/// factor of 16 is therefore accepted, and any factor below a size that
/// harms nobody.
fn largest_payload(length: u64) -> u64 {
    /// Decoded bytes accepted from a file of any size.
    const HARMLESS: u64 = 64 << 20;
    length.saturating_mul(16).max(HARMLESS)
}

/// An open archive whose directory and array headers were checked.
#[derive(Debug)]
pub(super) struct NpzArchive {
    /// Archive file, for messages.
    path: PathBuf,
    /// Open handle, so that all reads see the file that was checked.
    file: File,
    /// Arrays by name, without the `.npy` suffix of their members.
    arrays: BTreeMap<String, StoredArray>,
    /// The same arrays as checkpoint tensors.
    manifest: CheckpointManifest,
}

/// Place and layout of one array.
#[derive(Debug)]
struct StoredArray {
    /// Directory entry.
    member: Member,
    /// First byte of the member's data in the file.
    start: u64,
    /// Element type and extents.
    header: ArrayHeader,
}

impl NpzArchive {
    /// Opens an archive and checks everything but the array contents.
    ///
    /// # Errors
    ///
    /// Returns an error for a file that is not an archive written by
    /// `numpy.savez` or `numpy.savez_compressed`, for arrays that are not
    /// little-endian floats in row-major order, and for exceeded limits.
    pub(super) fn open(path: &Path, limits: &ArtifactLimits) -> Result<Self> {
        let io = |source| Error::io(path, source);
        let refuse = |reason: &str| {
            artifact(
                path,
                format!("this is not a NumPy archive of floating-point arrays: {reason}"),
            )
        };
        // Checked before opening: opening a named pipe would wait forever.
        if !std::fs::metadata(path).map_err(io)?.is_file() {
            return Err(refuse("it is not a regular file"));
        }
        let file = File::open(path).map_err(io)?;
        let length = file.metadata().map_err(io)?.len();
        let tail = read_at(&file, length.saturating_sub(TAIL), length.min(TAIL)).map_err(io)?;
        let directory = locate_directory(&tail, length).map_err(refuse)?;
        if directory.size > limits.max_index_bytes || directory.entries > limits.max_tensors as u64
        {
            return Err(refuse("its directory exceeds the configured limits"));
        }
        let entries = read_at(&file, directory.offset, directory.size).map_err(io)?;
        let mut arrays = BTreeMap::new();
        let mut total = 0_u64;
        for member in parse_directory(&entries, directory).map_err(refuse)? {
            let Some(name) = member.name.strip_suffix(".npy").map(str::to_owned) else {
                return Err(refuse(&format!("member `{}` is not an array", member.name)));
            };
            let refuse = |reason: &str| refuse(&format!("array `{name}`: {reason}"));
            let start = read_at(&file, member.header, LOCAL_HEADER as u64).map_err(io)?;
            let header = header_length(&start)
                .filter(|header| *header as u64 <= member.limit - member.header)
                .ok_or_else(|| refuse("its header is truncated"))?;
            let header = read_at(&file, member.header, header as u64).map_err(io)?;
            let start = data_start(&header, &member).map_err(refuse)?;
            let header = read_header(decoder(&file, &member, start).map_err(io)?)
                .map_err(|error| refuse(&format!("its header cannot be read: {error}")))?
                .map_err(|reason| refuse(&reason))?;
            if header.shape.len() > limits.max_rank {
                return Err(refuse("it has too many axes"));
            }
            let payload = header.dtype.tensor_storage_bytes(&header.shape)?;
            if header.length.checked_add(payload) != Some(member.size) {
                return Err(refuse("its shape does not match its size"));
            }
            total = total.saturating_add(payload);
            arrays.insert(
                name,
                StoredArray {
                    member,
                    start,
                    header,
                },
            );
        }
        if total > largest_payload(length) {
            return Err(artifact(
                path,
                format!(
                    "the arrays of this compressed file of {length} bytes would take {total} bytes of memory. If you trust it, load it with NumPy and save them with `numpy.savez`, which does not compress"
                ),
            ));
        }
        let manifest = manifest(path, length, &arrays)?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            arrays,
            manifest,
        })
    }

    /// Inventory of the arrays.
    pub(super) const fn manifest(&self) -> &CheckpointManifest {
        &self.manifest
    }

    /// Reads, decodes, and verifies the elements of one array.
    fn read_payload(&self, array: &StoredArray) -> io::Result<Vec<u8>> {
        let corrupt = |reason| io::Error::new(io::ErrorKind::InvalidData, reason);
        let StoredArray {
            member,
            start,
            header,
        } = array;
        let mut reader = CrcReader::new(decoder(&self.file, member, *start)?);
        // The checksum covers the array header too.
        io::copy(&mut (&mut reader).take(header.length), &mut io::sink())?;
        let expected = member.size - header.length;
        let mut payload = Vec::new();
        usize::try_from(expected)
            .ok()
            .and_then(|expected| payload.try_reserve_exact(expected).ok())
            .ok_or_else(|| io::Error::from(io::ErrorKind::OutOfMemory))?;
        (&mut reader).take(expected).read_to_end(&mut payload)?;
        if payload.len() as u64 != expected || reader.read(&mut [0])? != 0 {
            return Err(corrupt("the data has another length than declared"));
        }
        if reader.crc().sum() != member.crc32 {
            return Err(corrupt("the data does not match its checksum"));
        }
        Ok(payload)
    }
}

impl TensorSource for NpzArchive {
    /// Reads one array after checking that the plan describes this archive.
    fn read_tensor(&mut self, source: &PlannedSource) -> crate::checkpoint::Result<SourceTensor> {
        let inventory = self.manifest.tensor(&source.name).map(PlannedSource::from);
        let array = self
            .arrays
            .get(&source.name)
            .filter(|_| inventory.as_ref() == Some(source))
            .ok_or_else(|| CheckpointError::PlanManifestMismatch {
                tensor: source.name.clone(),
                reason: "the plan was made for another archive".to_owned(),
            })?;
        let payload = self
            .read_payload(array)
            .map_err(|error| CheckpointError::Io {
                operation: "read NumPy array",
                path: self.path.join(&array.member.name),
                source: error,
            })?;
        SourceTensor::new(&source.name, source.shape.clone(), source.dtype, payload)
    }
}

/// Reads exactly `length` bytes at `offset`.
fn read_at(mut file: &File, offset: u64, length: u64) -> io::Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = Vec::new();
    file.take(length).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != length {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(bytes)
}

/// Decoded data of a member that starts at `start`.
fn decoder<'a>(mut file: &'a File, member: &Member, start: u64) -> io::Result<Box<dyn Read + 'a>> {
    file.seek(SeekFrom::Start(start))?;
    let encoded = file.take(member.compressed);
    Ok(match member.method {
        Method::Stored => Box::new(encoded),
        Method::Deflated => Box::new(DeflateDecoder::new(encoded)),
    })
}

/// Describes arrays as the tensors of a single shard.
///
/// Compressed arrays have no byte range of their own elements in the file.
/// The offsets are therefore those that the decoded elements would have
/// without headers, in file order, which is all that the executor needs to
/// read each array once and in order.
fn manifest(
    path: &Path,
    length: u64,
    arrays: &BTreeMap<String, StoredArray>,
) -> Result<CheckpointManifest> {
    let shard = path.file_name().map_or_else(
        || path.to_string_lossy().into_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let mut in_file_order: Vec<_> = arrays.iter().collect();
    in_file_order.sort_by_key(|(_, array)| array.start);
    let mut tensors = BTreeMap::new();
    let mut end = 0_u64;
    for (name, array) in in_file_order {
        let bytes = array.member.size - array.header.length;
        let start = end;
        end = start
            .checked_add(bytes)
            .ok_or_else(|| artifact(path, "the arrays are too large to address"))?;
        tensors.insert(
            name.clone(),
            TensorInventory {
                name: name.clone(),
                shard: shard.clone(),
                shape: array.header.shape.clone(),
                dtype: array.header.dtype,
                data_offsets: [start, end],
                byte_len: bytes,
            },
        );
    }
    Ok(CheckpointManifest {
        root: path.parent().unwrap_or(path).to_path_buf(),
        source: ArtifactSource::Single {
            relative_path: shard.clone(),
        },
        shards: vec![ShardInventory {
            relative_path: shard,
            path: path.to_path_buf(),
            file_bytes: length,
            header_bytes: 0,
            data_bytes: end,
            metadata: BTreeMap::new(),
            tensors: tensors.clone(),
        }],
        tensors,
        index_aliases: Vec::new(),
        index_alias_size_accounting: None,
        indexed_tensor_bytes: end,
        tensor_bytes: end,
        artifact_bytes: length,
        fp8_block_size: None,
    })
}

#[cfg(test)]
#[path = "npz_tests.rs"]
mod tests;
