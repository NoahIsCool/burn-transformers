//! GGUF models on disk: one file, or all parts of a split model.
//!
//! llama.cpp's splitter writes part `i` of `n` as `<name>-<i>-of-<n>.gguf`, with
//! both numbers padded to five digits and counted from one. Every part is a
//! complete GGUF file. The first one carries the model's metadata, and all of
//! them store `split.no` (counted from zero), `split.count`, and
//! `split.tensors.count`, the number of tensors in the whole model. Opening any
//! part opens the model; the declared numbers must agree with the names.
//!
//! Names are resolved with the containment rule that all checkpoint files share
//! (`checkpoint::containment`), and again when a payload is read.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

use super::{
    GgufError, GgufHeader, GgufMetadata, GgufTensor, GgufTensorType,
    header::MAGIC,
    layout::{SplitName, parse_split_name},
};
use crate::checkpoint::{
    ArtifactLimits, CheckpointError, Result,
    artifact::{open_artifact, resolve_local_file},
    containment::reopen_contained,
    runtime::reopen_error,
};

/// File name extension of GGUF files.
const EXTENSION: &str = ".gguf";

/// Part of a file name that marks the vision or audio projector of a
/// multimodal model, which llama.cpp stores next to the language model.
const PROJECTOR_MARK: &str = "mmproj";

/// Zero-based number of a part of a split model.
const SPLIT_INDEX_KEY: &str = "split.no";

/// Number of parts of a split model.
const SPLIT_COUNT_KEY: &str = "split.count";

/// Number of tensors in all parts of a split model.
const SPLIT_TENSORS_KEY: &str = "split.tensors.count";

/// Bytes from the start of a file that [`FileIdentity`] remembers: the magic,
/// the version, and the numbers of tensors and metadata entries.
const PREFIX_BYTES: usize = 24;

/// What identifies a file whose header was read when its payloads are read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FileIdentity {
    /// Name relative to the model's folder.
    pub(super) relative_path: String,
    /// Canonical path of the file.
    pub(super) path: PathBuf,
    /// Length of the file.
    pub(super) bytes: u64,
    /// First bytes of the file.
    prefix: [u8; PREFIX_BYTES],
}

impl FileIdentity {
    /// Describes the file at `path` whose validated header is `header`.
    fn new(relative_path: &str, path: PathBuf, header: &GgufHeader) -> Self {
        let mut prefix = [0; PREFIX_BYTES];
        let fields = [
            &MAGIC[..],
            &header.version().to_le_bytes(),
            &(header.tensors().len() as u64).to_le_bytes(),
            &(header.metadata().len() as u64).to_le_bytes(),
        ];
        for (byte, value) in prefix.iter_mut().zip(fields.into_iter().flatten()) {
            *byte = *value;
        }
        Self {
            relative_path: relative_path.to_owned(),
            path,
            bytes: header.file_bytes(),
            prefix,
        }
    }

    /// Opens the file again and checks that it is still the same one.
    ///
    /// The name must still lead to the same canonical path, and the length and
    /// the first bytes must be those that were read before.
    fn reopen(&self, root: &Path) -> Result<File> {
        let (mut handle, metadata) = reopen_contained(root, &self.relative_path, &self.path)
            .map_err(|fault| reopen_error(&self.path, fault))?;
        let changed = |reason: String| CheckpointError::ArtifactChanged {
            path: self.path.clone(),
            reason,
        };
        if metadata.len() != self.bytes {
            return Err(changed(format!(
                "file length is now {}, discovered {}",
                metadata.len(),
                self.bytes
            )));
        }
        let mut current = [0; PREFIX_BYTES];
        handle
            .read_exact(&mut current)
            .map_err(|error| CheckpointError::io("re-read GGUF header", &self.path, error))?;
        if current != self.prefix {
            return Err(changed("the header's version or counts differ".into()));
        }
        Ok(handle)
    }
}

/// One file of a GGUF model with its validated header.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    /// Names, length, and first bytes.
    pub(super) identity: FileIdentity,
    /// Validated header.
    header: GgufHeader,
}

impl GgufFile {
    /// Returns the file name relative to the model's folder.
    #[must_use]
    pub fn relative_path(&self) -> &str {
        &self.identity.relative_path
    }

    /// Returns the canonical path of the file that was read.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.identity.path
    }

    /// Returns the validated header.
    #[must_use]
    pub const fn header(&self) -> &GgufHeader {
        &self.header
    }
}

/// Headers of a GGUF model: one file, or all parts of a split model.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufModel {
    /// Canonical folder that contains every part.
    root: PathBuf,
    /// Files in part order.
    files: Vec<GgufFile>,
    /// File and tensor position of every tensor name.
    positions: BTreeMap<String, (usize, usize)>,
}

impl GgufModel {
    /// Reads the headers of the model that `path` names.
    ///
    /// `path` is a `.gguf` file, any part of a split model, or a folder that
    /// contains exactly one GGUF model. In a folder, files whose name contains
    /// `mmproj` (the projector of a multimodal model) do not count as models
    /// when another one is present.
    ///
    /// # Errors
    ///
    /// Returns an error when the folder holds no or several models, a part is
    /// missing or inconsistent, or a header is invalid
    /// ([`CheckpointError::Gguf`]).
    pub fn open(path: impl AsRef<Path>, limits: &ArtifactLimits) -> Result<Self> {
        let (root, relative_path) = locate(path.as_ref())?;
        Self::open_in(&root, &relative_path, limits)
    }

    /// Reads the model that contains `relative_path` in the canonical folder `root`.
    pub(crate) fn open_in(
        root: &Path,
        relative_path: &str,
        limits: &ArtifactLimits,
    ) -> Result<Self> {
        let file = open_file(root, relative_path, limits)?;
        let named = parse_split_name(relative_path.as_bytes()).filter(|split| split.count > 1);
        let declared = split_number(&file, SPLIT_COUNT_KEY)?.filter(|&count| count > 1);
        let files = match (named, declared) {
            (None, None) => vec![file],
            (Some(split), Some(_)) => open_parts(root, relative_path, split, file, limits)?,
            (None, Some(count)) => {
                return Err(split_error(
                    &file,
                    format!(
                        "the file declares {count} parts, but its name does not end in \
                         `-NNNNN-of-{count:05}.gguf`, so the other parts cannot be found"
                    ),
                ));
            }
            (Some(split), None) => {
                return Err(split_error(
                    &file,
                    format!(
                        "the name says part {} of {}, but the file declares no parts",
                        split.index + 1,
                        split.count
                    ),
                ));
            }
        };
        Self::from_files(root, files, limits)
    }

    /// Indexes the tensors of all files and checks that names are unique.
    fn from_files(root: &Path, files: Vec<GgufFile>, limits: &ArtifactLimits) -> Result<Self> {
        let mut positions = BTreeMap::new();
        for (file_index, file) in files.iter().enumerate() {
            for (tensor_index, tensor) in file.header.tensors().iter().enumerate() {
                let position = (file_index, tensor_index);
                if let Some((first, _)) = positions.insert(tensor.name.clone(), position) {
                    return Err(CheckpointError::DuplicateTensor {
                        tensor: tensor.name.clone(),
                        first_shard: files[first].relative_path().to_owned(),
                        second_shard: file.relative_path().to_owned(),
                    });
                }
            }
        }
        if positions.len() > limits.max_tensors {
            return Err(CheckpointError::LimitExceeded {
                kind: "GGUF tensor",
                actual: positions.len() as u64,
                limit: limits.max_tensors as u64,
            });
        }
        if let [first, _, ..] = &files[..]
            && let declared = split_number(first, SPLIT_TENSORS_KEY)?
            && declared != Some(positions.len() as u64)
        {
            return Err(split_error(
                first,
                format!(
                    "`{SPLIT_TENSORS_KEY}` is {}, but the parts contain {} tensors",
                    declared.map_or_else(|| "missing".into(), |count| count.to_string()),
                    positions.len()
                ),
            ));
        }
        Ok(Self {
            root: root.to_path_buf(),
            files,
            positions,
        })
    }

    /// Returns the canonical folder that contains every file of the model.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the model's files in part order.
    #[must_use]
    pub fn files(&self) -> &[GgufFile] {
        &self.files
    }

    /// Returns the model's metadata, which the first file stores.
    #[must_use]
    pub fn metadata(&self) -> &GgufMetadata {
        self.files[0].header.metadata()
    }

    /// Iterates over the tensors of all files in file order.
    pub fn tensors(&self) -> impl Iterator<Item = &GgufTensor> {
        self.files.iter().flat_map(|file| file.header.tensors())
    }

    /// Looks up a tensor by its GGUF name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.locate_tensor(name).map(|(_, tensor)| tensor)
    }

    /// Looks up a tensor together with the index of its file.
    pub(super) fn locate_tensor(&self, name: &str) -> Option<(usize, &GgufTensor)> {
        let &(file, tensor) = self.positions.get(name)?;
        Some((file, &self.files[file].header.tensors()[tensor]))
    }

    /// Reads the stored bytes of one tensor.
    ///
    /// # Errors
    ///
    /// Returns an error when the tensor does not exist or its file changed or
    /// cannot be read.
    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>> {
        let (file, tensor) =
            self.locate_tensor(name)
                .ok_or_else(|| CheckpointError::MissingMappingSource {
                    tensor: name.to_owned(),
                })?;
        let length = usize::try_from(tensor.byte_len).ok();
        let mut bytes = Vec::new();
        length
            .and_then(|length| bytes.try_reserve_exact(length).ok())
            .ok_or(CheckpointError::AllocationFailed {
                bytes: tensor.byte_len,
                context: "reading one GGUF tensor",
            })?;
        bytes.resize(tensor.byte_len as usize, 0);
        let file = &self.files[file].identity;
        PayloadReader::default().read(&self.root, file, tensor.file_offset, &mut bytes)?;
        Ok(bytes)
    }

    /// Reads one tensor and decodes it to F32, in row-major order.
    ///
    /// The values are those of the file. A converter may have permuted rows or
    /// shifted norm weights (see the import rules), which only loading undoes.
    ///
    /// # Errors
    ///
    /// Returns an error when the tensor does not exist, cannot be read, or has
    /// a type without a decoder.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let bytes = self.read_raw(name)?;
        let tensor_type = self
            .tensor(name)
            .map_or(GgufTensorType::F32, |tensor| tensor.tensor_type);
        tensor_type.decode(&bytes).map_err(|error| match error {
            GgufError::UnsupportedTensorType {
                tensor_type,
                supported,
                ..
            } => self.error(GgufError::UnsupportedTensorType {
                tensor: name.to_owned(),
                tensor_type,
                supported,
            }),
            other => self.error(other),
        })
    }

    /// Adds the path of the model's first file to an error.
    pub(crate) fn error(&self, source: GgufError) -> CheckpointError {
        gguf_error(self.files[0].path(), source)
    }
}

/// Reads payload bytes by position, keeping at most one file open.
#[derive(Default)]
pub(super) struct PayloadReader {
    /// Name and handle of the open file.
    open: Option<(String, File)>,
}

impl PayloadReader {
    /// Fills `target` from `offset` in a file below the canonical folder `root`.
    ///
    /// Returns whether the file had to be opened for that.
    pub(super) fn read(
        &mut self,
        root: &Path,
        file: &FileIdentity,
        offset: u64,
        target: &mut [u8],
    ) -> Result<bool> {
        let (handle, opened) = match &mut self.open {
            Some((name, handle)) if *name == file.relative_path => (handle, false),
            open => {
                // Drop the previous handle before opening the next one.
                *open = None;
                let handle = file.reopen(root)?;
                let (_, handle) = open.insert((file.relative_path.clone(), handle));
                (handle, true)
            }
        };
        handle
            .seek(SeekFrom::Start(offset))
            .and_then(|_| handle.read_exact(target))
            .map_err(|error| CheckpointError::io("read GGUF tensor", &file.path, error))?;
        Ok(opened)
    }
}

/// Whether a file name has the extension of GGUF files.
pub(crate) fn is_gguf_name(name: &str) -> bool {
    name.ends_with(EXTENSION)
}

/// Turns a user-supplied path into a canonical folder and a file name in it.
pub(crate) fn locate(path: &Path) -> Result<(PathBuf, String)> {
    let metadata = fs::metadata(path)
        .map_err(|error| CheckpointError::io("inspect GGUF model", path, error))?;
    if metadata.is_dir() {
        let root = canonical_folder(path)?;
        return match only_model(&root)? {
            Some(name) => Ok((root, name)),
            None => Err(CheckpointError::ArtifactNotFound { root }),
        };
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| is_gguf_name(name))
        .ok_or_else(|| CheckpointError::UnsafeRelativePath {
            path: path.display().to_string(),
            reason: "a GGUF file name must be UTF-8 and end in .gguf",
        })?;
    let folder = match path.parent() {
        Some(parent) if parent != Path::new("") => parent,
        _ => Path::new("."),
    };
    Ok((canonical_folder(folder)?, name.to_owned()))
}

/// Canonicalizes a folder with a contextual error.
fn canonical_folder(folder: &Path) -> Result<PathBuf> {
    fs::canonicalize(folder)
        .map_err(|error| CheckpointError::io("canonicalize GGUF folder", folder, error))
}

/// Returns the file name of the only GGUF model in a folder, if there is one.
///
/// All parts of a split model count as one model, named by its first part.
///
/// # Errors
///
/// Returns [`CheckpointError::AmbiguousArtifacts`] when there are several.
pub(crate) fn only_model(root: &Path) -> Result<Option<String>> {
    let entries = fs::read_dir(root)
        .map_err(|error| CheckpointError::io("list checkpoint root", root, error))?;
    let mut models = BTreeSet::new();
    let mut projectors = BTreeSet::new();
    for entry in entries {
        let entry = entry
            .map_err(|error| CheckpointError::io("read checkpoint directory entry", root, error))?;
        let Some(name) = entry.file_name().to_str().map(ToOwned::to_owned) else {
            continue;
        };
        if !is_gguf_name(&name) {
            continue;
        }
        let name = match parse_split_name(name.as_bytes()) {
            Some(split) => part_name(&name, split, 0),
            None => name,
        };
        if name.contains(PROJECTOR_MARK) {
            projectors.insert(name);
        } else {
            models.insert(name);
        }
    }
    let candidates = if models.is_empty() {
        projectors
    } else {
        models
    };
    if candidates.len() > 1 {
        return Err(CheckpointError::AmbiguousArtifacts {
            candidates: candidates.into_iter().collect(),
        });
    }
    Ok(candidates.into_iter().next())
}

/// Returns the name of part `index` of the split model that `name` belongs to.
fn part_name(name: &str, split: SplitName, index: u32) -> String {
    format!(
        "{}-{:05}-of-{:05}{EXTENSION}",
        &name[..split.prefix_bytes],
        index + 1,
        split.count
    )
}

/// Reads and validates the header of one file.
fn open_file(root: &Path, relative_path: &str, limits: &ArtifactLimits) -> Result<GgufFile> {
    if !is_gguf_name(relative_path) {
        return Err(CheckpointError::UnsafeRelativePath {
            path: relative_path.to_owned(),
            reason: "a GGUF file name must end in .gguf",
        });
    }
    let path = resolve_local_file(root, relative_path, "GGUF file")?;
    let (file, metadata) = open_artifact(&path, "open GGUF file")?;
    let header =
        GgufHeader::read(file, metadata.len(), limits).map_err(|error| gguf_error(&path, error))?;
    Ok(GgufFile {
        identity: FileIdentity::new(relative_path, path, &header),
        header,
    })
}

/// Opens every part of a split model, of which `opened` is one.
fn open_parts(
    root: &Path,
    relative_path: &str,
    split: SplitName,
    opened: GgufFile,
    limits: &ArtifactLimits,
) -> Result<Vec<GgufFile>> {
    if split.count as usize > limits.max_shards {
        return Err(CheckpointError::LimitExceeded {
            kind: "shard",
            actual: split.count.into(),
            limit: limits.max_shards as u64,
        });
    }
    let mut opened = Some(opened);
    let mut files: Vec<GgufFile> = Vec::new();
    for index in 0..split.count {
        let file = match opened.take_if(|_| index == split.index) {
            Some(file) => file,
            None => open_file(root, &part_name(relative_path, split, index), limits)?,
        };
        for (key, expected) in [
            (SPLIT_INDEX_KEY, u64::from(index)),
            (SPLIT_COUNT_KEY, u64::from(split.count)),
        ] {
            let declared = split_number(&file, key)?;
            if declared != Some(expected) {
                return Err(split_error(
                    &file,
                    format!(
                        "`{key}` is {}, but the name implies {expected}",
                        declared.map_or_else(|| "missing".into(), |value| value.to_string())
                    ),
                ));
            }
        }
        if let Some(first) = files.first() {
            check_later_part(first, &file)?;
        }
        files.push(file);
    }
    Ok(files)
}

/// Refuses metadata in a later part that the first part does not repeat.
///
/// llama.cpp reads the model's metadata from the first part only, so a
/// differing entry elsewhere would silently have no effect.
fn check_later_part(first: &GgufFile, file: &GgufFile) -> Result<()> {
    for (key, value) in file.header.metadata().iter() {
        if key != SPLIT_INDEX_KEY && first.header.metadata().get(key) != Some(value) {
            return Err(split_error(
                file,
                format!("its metadata entry `{key}` differs from the first part's"),
            ));
        }
    }
    Ok(())
}

/// Reads a non-negative integer that describes a split model.
fn split_number(file: &GgufFile, key: &str) -> Result<Option<u64>> {
    let Some(value) = file.header.metadata().get(key) else {
        return Ok(None);
    };
    match value.as_u64() {
        Some(number) => Ok(Some(number)),
        None => Err(gguf_error(
            file.path(),
            GgufError::MetadataType {
                key: key.to_owned(),
                expected: "a non-negative integer",
                found: value.value_type(),
            },
        )),
    }
}

/// Reports inconsistent parts of a split model.
fn split_error(file: &GgufFile, reason: String) -> CheckpointError {
    gguf_error(file.path(), GgufError::InvalidSplit { reason })
}

/// Adds a file's path to a GGUF error.
pub(super) fn gguf_error(path: &Path, source: GgufError) -> CheckpointError {
    CheckpointError::Gguf {
        path: path.to_path_buf(),
        source: Box::new(source),
    }
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
