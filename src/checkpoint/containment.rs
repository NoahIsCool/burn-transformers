//! Which files a model folder may make a loader read: one rule for every reader.
//!
//! A model folder is untrusted input. Its entries may be symbolic links, and a
//! link can name any file of the machine, so no loader opens a name from such
//! a folder directly: it resolves the name with [`resolve_contained`] first.
//!
//! # The rule
//!
//! Let `root` be the canonical model folder. A *location* is a canonical
//! folder plus the name of one of its entries. Resolving `name` visits the
//! location `root/name` and, as long as the visited entry is a symbolic link,
//! the location that link names. The name is accepted when **every** location
//! visited is permitted and the last one exists. A location is permitted when
//! it is
//!
//! 1. below `root`; or
//! 2. a regular file (or a link to one) directly inside
//!    `<hub>/models--<org>--<name>/blobs`, provided `root` is, or lies below,
//!    a snapshot folder `<hub>/models--<org>--<name>/snapshots/<revision>` of
//!    the **same** `models--…` folder.
//!
//! The second case is the Hugging Face cache layout: `huggingface_hub` stores
//! each file once under its content hash in `blobs` and fills a snapshot with
//! links such as `config.json -> ../../blobs/b201d1cd…`. Everything else is
//! refused: another repository's `blobs`, any absolute or relative link to
//! somewhere else, a `blobs` folder that is itself a link, and a chain of links
//! to files that leaves the permitted folders even if it later returns to them,
//! because whoever controls the outside link then chooses the file.
//!
//! Links to *folders* are followed by the operating system, and only the folder
//! that they lead to is compared. So `..` inside a link target needs no special
//! treatment, and a snapshot reached through a link (a cache moved to another
//! disk, say) works, since `root` is then the real folder. It also means that
//! links to folders may pass through other places: with `weights ->
//! /elsewhere/link` and `/elsewhere/link -> <root>/real`, the name
//! `weights/part` is accepted as `<root>/real/part`. Such a link can only
//! choose among files that the model folder may use anyway.
//!
//! # Time of check, time of use
//!
//! The result is the canonical path of a file that was not a link when it was
//! inspected. [`open_resolved`] opens that path and refuses it if the entry has
//! become a link or another file in between, or if the path no longer is
//! canonical because one of its folders has become a link. [`reopen_contained`]
//! repeats the whole rule for a file that an earlier pass resolved (weights are
//! inventoried first and read later). A link that is swapped after validation
//! therefore does not redirect a read.
//!
//! These checks look at a path several times, because the standard library
//! cannot open a file relative to a folder that is already open. They do not
//! protect a folder against a program that may write to it and exchanges the
//! same entry back and forth between two of these looks.
//!
//! # Readers
//!
//! | reader | files |
//! | --- | --- |
//! | `models::auto` | `config.json`, `generation_config.json`, the tokenizer probe |
//! | `Qwen3_5BackboneRecipe` | `config.json` |
//! | [`discover_checkpoint`](super::discover_checkpoint) | shard index, shards, pinned control files, `config.json` of a checkpoint with FP8 matrices |
//! | [`GgufModel`](super::gguf::GgufModel) | `.gguf` files, when their headers and when their payloads are read |
//! | [`LocalShardSource`](super::LocalShardSource) | every shard again, when its payloads are read |
//! | `quantization::provenance` | every shard again, when it is hashed |
//! | `LocalTokenizer` | `tokenizer.json`, its metadata files, chat templates |
//!
//! Readers of a whole file with a fixed name use [`contained_regular_file`] and
//! [`read_bounded`], which add the check of type and size.

use std::{
    fs::{self, File, Metadata},
    io::{self, Read},
    path::{Path, PathBuf},
};

use super::hub::enclosing_snapshot;
use crate::Error;

/// Links followed for one name before resolution gives up.
///
/// The operating system resolves the same chain first and enforces its own
/// limit (40 on Linux, 32 on macOS), so this bound only ends the walk when the
/// chain is being changed while it is followed.
const MAX_LINKS: usize = 64;

/// Why a name inside a model folder was not resolved.
#[derive(Debug)]
pub(crate) enum ContainmentError {
    /// The operating system could not follow the name: it is missing, loops, or is unreadable.
    Unresolved {
        /// Path whose inspection failed.
        path: PathBuf,
        /// Operating-system error; `NotFound` means that the file does not exist.
        source: io::Error,
    },
    /// The file, or a link on the way to it, lies outside the permitted folders.
    Escapes {
        /// First location that is not permitted.
        location: PathBuf,
    },
}

impl ContainmentError {
    /// Attaches the inspected path to an operating-system failure.
    fn unresolved(path: &Path, source: io::Error) -> Self {
        Self::Unresolved {
            path: path.to_path_buf(),
            source,
        }
    }

    /// Reports the failure for the file or folder `name` of a model folder.
    pub(crate) fn into_error(self, name: &str) -> Error {
        match self {
            Self::Unresolved { path, source } => Error::io(path, source),
            Self::Escapes { location } => Error::Artifact {
                path: location,
                reason: format!("{name} resolves outside the model source root"),
            },
        }
    }
}

/// The folders whose files the model folder `root` may use.
struct PermittedArea<'a> {
    /// Canonical model folder.
    root: &'a Path,
    /// `blobs` folder of the cache repository that `root` is a snapshot of.
    blobs: Option<PathBuf>,
}

impl<'a> PermittedArea<'a> {
    /// Derives the permitted folders of a canonical model folder.
    fn of(root: &'a Path) -> Self {
        Self {
            root,
            blobs: enclosing_snapshot(root).map(|snapshot| snapshot.blobs()),
        }
    }

    /// Whether `location` (a canonical folder plus one entry name) is permitted.
    fn permits(&self, location: &Path) -> bool {
        location.starts_with(self.root) || self.holds_blob(location)
    }

    /// Whether `location` is a direct entry of the repository's `blobs` folder.
    fn holds_blob(&self, location: &Path) -> bool {
        self.blobs
            .as_deref()
            .is_some_and(|blobs| location.parent() == Some(blobs))
    }
}

/// Resolves `relative` below the canonical folder `root` under the module's rule.
///
/// Returns the canonical path of the entry, which is not a link. It may be a
/// folder when it lies below `root`; callers that need a file check its type
/// and size. `relative` must be a plain relative path: names that come from a
/// checkpoint are checked lexically by the caller first.
///
/// # Errors
///
/// [`ContainmentError::Unresolved`] when the operating system cannot follow
/// the name, and [`ContainmentError::Escapes`] when a visited location is not
/// permitted.
pub(crate) fn resolve_contained(
    root: &Path,
    relative: impl AsRef<Path>,
) -> Result<PathBuf, ContainmentError> {
    let requested = root.join(relative);
    // Missing files and loops fail here, so the walk below follows a finite chain.
    let resolved = fs::canonicalize(&requested)
        .map_err(|source| ContainmentError::unresolved(&requested, source))?;
    follow(root, requested, resolved)
}

/// Visits every location on the way from `requested` to `resolved`.
///
/// `resolved` is what the operating system made of the same path before. A
/// walk that ends elsewhere met a link that was exchanged in the meantime, so
/// it is an error.
fn follow(root: &Path, requested: PathBuf, resolved: PathBuf) -> Result<PathBuf, ContainmentError> {
    let area = PermittedArea::of(root);
    let mut step = requested;
    for _ in 0..=MAX_LINKS {
        let location = locate(&step)?;
        if !area.permits(&location) {
            return Err(ContainmentError::Escapes { location });
        }
        let metadata = fs::symlink_metadata(&location)
            .map_err(|source| ContainmentError::unresolved(&location, source))?;
        if metadata.file_type().is_symlink() {
            let target = fs::read_link(&location)
                .map_err(|source| ContainmentError::unresolved(&location, source))?;
            // An absolute target replaces the folder; a relative one starts there.
            step = match location.parent() {
                Some(folder) => folder.join(target),
                None => target,
            };
            continue;
        }
        if area.holds_blob(&location) && !location.starts_with(root) && !metadata.is_file() {
            return Err(ContainmentError::Escapes { location });
        }
        // Compared after canonicalization because a case-insensitive file
        // system may spell the last component differently.
        let end = fs::canonicalize(&location)
            .map_err(|source| ContainmentError::unresolved(&location, source))?;
        if end != resolved {
            break;
        }
        return Ok(resolved);
    }
    Err(ContainmentError::unresolved(
        &step,
        io::Error::other("the link changed while it was being resolved"),
    ))
}

/// Canonicalizes the folder of `path` and keeps its last component as spelled.
///
/// The last component is the entry to inspect, so it must not be followed. A
/// path without one (`..` or a file-system root) names a folder and is
/// canonicalized whole.
fn locate(path: &Path) -> Result<PathBuf, ContainmentError> {
    let canonicalize = |folder: &Path| {
        fs::canonicalize(folder).map_err(|source| ContainmentError::unresolved(folder, source))
    };
    match (path.parent(), path.file_name()) {
        (Some(folder), Some(name)) => Ok(canonicalize(folder)?.join(name)),
        _ => canonicalize(path),
    }
}

/// Why a resolved file could not be opened as the file that was resolved.
#[derive(Debug)]
pub(crate) enum OpenFault {
    /// The entry could not be inspected without following links.
    Inspect(
        /// Operating-system error of the inspection.
        io::Error,
    ),
    /// The entry is now a link, a folder, or a special file.
    NotRegular,
    /// The operating system refused to open the file.
    Open(
        /// Operating-system error of the open call.
        io::Error,
    ),
    /// The opened handle could not be inspected.
    InspectOpened(
        /// Operating-system error of the inspection.
        io::Error,
    ),
    /// The opened handle is not a regular file.
    OpenedNotRegular,
    /// The path named another file when it was opened than when it was inspected.
    Replaced,
}

impl OpenFault {
    /// Expresses the fault as an I/O error for readers without a richer error.
    pub(crate) fn into_io(self) -> io::Error {
        match self {
            Self::Inspect(source) | Self::Open(source) | Self::InspectOpened(source) => source,
            Self::NotRegular | Self::OpenedNotRegular => {
                io::Error::other("the file is no longer a regular file")
            }
            Self::Replaced => io::Error::other("the file was replaced while it was being opened"),
        }
    }
}

/// Opens the canonical path of a resolved file, refusing a link or a replaced file.
///
/// The entry is inspected without following links, so that a link, a folder,
/// and a named pipe (whose opening would wait for a writer) are refused before
/// they are opened. The opened file must then be the inspected one.
pub(crate) fn open_resolved(path: &Path) -> Result<(File, Metadata), OpenFault> {
    let inspected = inspect(path)?;
    open_inspected(path, &inspected)
}

/// Describes the entry at `path`, which must be a regular file and no link.
fn inspect(path: &Path) -> Result<Metadata, OpenFault> {
    let entry = fs::symlink_metadata(path).map_err(OpenFault::Inspect)?;
    // A link is not a regular file, so this refuses it as well.
    if !entry.is_file() {
        return Err(OpenFault::NotRegular);
    }
    Ok(entry)
}

/// Opens the file at the canonical `path`, which must be the inspected one.
///
/// Neither the inspection nor the opening notices a folder of the path that has
/// become a link, because the operating system follows it both times. Then the
/// path is no longer canonical, which the last check finds.
fn open_inspected(path: &Path, inspected: &Metadata) -> Result<(File, Metadata), OpenFault> {
    let file = File::open(path).map_err(OpenFault::Open)?;
    let opened = file.metadata().map_err(OpenFault::InspectOpened)?;
    if !opened.is_file() {
        return Err(OpenFault::OpenedNotRegular);
    }
    let canonical = fs::canonicalize(path).is_ok_and(|now| now == path);
    if !canonical || !same_file(inspected, &opened) {
        return Err(OpenFault::Replaced);
    }
    Ok((file, opened))
}

/// Whether two metadata records describe one file: equal device and inode numbers.
///
/// A file system may give the number of a deleted file to a new one. That file
/// then counts as the old one, like a file whose contents were changed.
#[cfg(unix)]
fn same_file(inspected: &Metadata, opened: &Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    inspected.dev() == opened.dev() && inspected.ino() == opened.ino()
}

/// Platforms without stable file identities accept the opened regular file.
#[cfg(not(unix))]
fn same_file(_inspected: &Metadata, _opened: &Metadata) -> bool {
    true
}

/// Reads a resolved file whole, stopping after `maximum_bytes + 1` bytes.
///
/// A result longer than `maximum_bytes` tells the caller that the file grew
/// past its limit after the size check, without reading the rest of it.
pub(crate) fn read_resolved(path: &Path, maximum_bytes: u64) -> io::Result<Vec<u8>> {
    let (file, metadata) = open_resolved(path).map_err(OpenFault::into_io)?;
    let expected = metadata.len().min(maximum_bytes);
    let mut bytes = Vec::new();
    bytes.try_reserve(usize::try_from(expected).unwrap_or(0))?;
    file.take(maximum_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

// Whole files with a fixed name: configuration, tokenizer, and template files.

/// Resolves the file `name` of a model folder and checks its type and size.
///
/// Returns the canonical path, or `None` if the file is absent and not
/// `required`. A link that leads nowhere counts as absent, like a missing file.
/// Every reader of a whole file starts here, so that all of them refuse the
/// same links, folders, named pipes, and sizes with the same words.
///
/// # Errors
///
/// [`Error::Artifact`] names the location that is not permitted, or the file
/// that is not regular or longer than `maximum_bytes`; [`Error::Io`] reports
/// what the operating system could not resolve.
pub(crate) fn contained_regular_file(
    root: &Path,
    name: &str,
    maximum_bytes: u64,
    required: bool,
) -> crate::Result<Option<PathBuf>> {
    // One look settles the common case of an absent optional file. A link that
    // leads nowhere does exist, so resolving it decides.
    if !required && is_absent(&root.join(name)) {
        return Ok(None);
    }
    let root = fs::canonicalize(root).map_err(|source| Error::io(root, source))?;
    let path = match resolve_contained(&root, name) {
        Ok(path) => path,
        Err(ContainmentError::Unresolved { source, .. })
            if source.kind() == io::ErrorKind::NotFound && !required =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error.into_error(name)),
    };
    let metadata = fs::metadata(&path).map_err(|source| Error::io(&path, source))?;
    let reason = if !metadata.is_file() {
        format!("{name} must be a regular file")
    } else if metadata.len() > maximum_bytes {
        format!("{name} exceeds the {maximum_bytes}-byte limit")
    } else {
        return Ok(Some(path));
    };
    Err(Error::Artifact { path, reason })
}

/// Whether nothing, not even a link that leads nowhere, exists at `path`.
fn is_absent(path: &Path) -> bool {
    fs::symlink_metadata(path).is_err_and(|error| error.kind() == io::ErrorKind::NotFound)
}

/// Reads a file that [`contained_regular_file`] returned, under the same limit.
///
/// The size is checked again because the file may have grown since then.
pub(crate) fn read_bounded(path: &Path, maximum_bytes: u64) -> crate::Result<Vec<u8>> {
    let bytes = read_resolved(path, maximum_bytes).map_err(|source| Error::io(path, source))?;
    if bytes.len() as u64 > maximum_bytes {
        return Err(Error::Artifact {
            path: path.to_path_buf(),
            reason: format!("the file exceeds the {maximum_bytes}-byte limit while being read"),
        });
    }
    Ok(bytes)
}

/// Why a file inventoried by an earlier pass can no longer be used.
#[derive(Debug)]
pub(crate) enum ReopenFault {
    /// The recorded path, or the name that led to it, no longer resolves.
    Unresolved(
        /// Operating-system error of the resolution.
        io::Error,
    ),
    /// The name now leads to another path, or to one that is not permitted.
    Moved {
        /// Location that the name leads to now.
        canonical: PathBuf,
    },
    /// The path is right but the file could not be opened as inspected.
    Open(
        /// Inspection or open failure.
        OpenFault,
    ),
}

/// Repeats the containment rule for a file that was resolved earlier, then opens it.
///
/// `discovered` is the canonical path that `relative` resolved to below `root`.
/// The path must still be canonical and permitted, and the name must still lead
/// to it: a link exchanged since then is refused even when its new target would
/// be permitted, because the inventory describes the old one.
pub(crate) fn reopen_contained(
    root: &Path,
    relative: impl AsRef<Path>,
    discovered: &Path,
) -> Result<(File, Metadata), ReopenFault> {
    let canonical = fs::canonicalize(discovered).map_err(ReopenFault::Unresolved)?;
    if canonical != discovered || !PermittedArea::of(root).permits(&canonical) {
        return Err(ReopenFault::Moved { canonical });
    }
    match resolve_contained(root, relative) {
        Ok(current) if current == discovered => {}
        Ok(canonical)
        | Err(ContainmentError::Escapes {
            location: canonical,
        }) => {
            return Err(ReopenFault::Moved { canonical });
        }
        Err(ContainmentError::Unresolved { source, .. }) => {
            return Err(ReopenFault::Unresolved(source));
        }
    }
    open_resolved(discovered).map_err(ReopenFault::Open)
}

#[cfg(all(test, unix))]
#[path = "containment_tests.rs"]
mod tests;
