//! The Hugging Face cache: where it is, and what its folder names say.
//!
//! [`HubCache`] is the public locator; its documentation shows the layout.
//! [`enclosing_snapshot`] recognizes a model folder that lies inside a cache
//! snapshot, which the containment rule and the provenance record need. The
//! layout is pinned to `huggingface_hub` 1.4.1. Nothing here uses the network.

use std::{
    ffi::OsString,
    fs,
    io::{self, ErrorKind},
    path::{Path, PathBuf},
};

use super::{
    containment::read_resolved,
    lexical::{lexical_path_violation, normal_components},
};
use crate::{Error, Result};

/// Prefix of a model repository's cache folder; datasets and spaces use others.
const MODEL_FOLDER_PREFIX: &str = "models--";
/// Separator between the parts of a repository name in a cache folder name.
const FOLDER_SEPARATOR: &str = "--";
/// Folder of the content-addressed files of one repository.
const BLOBS: &str = "blobs";
/// Folder of the named references of one repository.
const REFS: &str = "refs";
/// Folder of the snapshots of one repository, one per commit.
const SNAPSHOTS: &str = "snapshots";
/// Reference used when the caller names no revision.
const DEFAULT_REFERENCE: &str = "main";
/// Largest accepted reference file; a commit hash has 40 characters.
const MAX_REFERENCE_BYTES: u64 = 256;
/// Longest accepted repository or organization name, as on the Hugging Face Hub.
const MAX_NAME_BYTES: usize = 96;
/// Cached revisions listed in an error message before it is cut short.
const LISTED_REVISIONS: usize = 4;

/// Finds models that are already in the Hugging Face cache; never downloads.
///
/// `hf download`, Transformers, vLLM, and most other tools share one cache:
///
/// ```text
/// <hub>/models--<org>--<name>/
///     blobs/<hash>                 each distinct file once
///     refs/<reference>             text file holding a commit hash
///     snapshots/<commit>/<file>    link to ../../blobs/<hash>
/// ```
///
/// A `HubCache` turns a repository name and an optional revision into the
/// snapshot folder, which every loader of this crate accepts in place:
///
/// ```no_run
/// use burn::backend::Flex;
/// use transformers::{AutoCausalLm, AutoLoadOptions, checkpoint::HubCache};
///
/// # fn main() -> transformers::Result<()> {
/// let snapshot = HubCache::from_env()?.snapshot("Qwen/Qwen3-0.6B", None)?;
/// let loaded = AutoCausalLm::<Flex>::load_local(
///     &snapshot,
///     &AutoLoadOptions::default(),
///     &Default::default(),
/// )?;
/// // The source record names the repository and the exact commit.
/// assert_eq!(loaded.source().repository(), Some("Qwen/Qwen3-0.6B"));
/// assert_eq!(loaded.source().revision(), Some(snapshot.revision()));
/// # Ok(())
/// # }
/// ```
///
/// # Where the cache is
///
/// [`HubCache::from_env`] looks at the variables that `huggingface_hub` uses,
/// in its order, and takes the first one that is set and not empty:
///
/// 1. `HF_HUB_CACHE` (or its old name `HUGGINGFACE_HUB_CACHE`): the hub folder;
/// 2. `HF_HOME`: the folder that contains `hub`;
/// 3. `XDG_CACHE_HOME`: the folder that contains `huggingface/hub`;
/// 4. otherwise `~/.cache/huggingface/hub`.
///
/// A leading `~` in the first three is the home folder. `huggingface_hub` also
/// replaces `$NAME` inside `HF_HUB_CACHE` and `HF_HOME`; a shell has normally
/// done that already, so a remaining `$` is an error here instead of a folder
/// that nobody meant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubCache {
    /// The hub folder, which holds one `models--…` folder per repository.
    root: PathBuf,
}

/// One downloaded revision of one model repository.
///
/// It converts to its folder (`AsRef<Path>`), so it can be passed wherever a
/// loader takes a model folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubSnapshot {
    /// Existing snapshot folder.
    path: PathBuf,
    /// Repository name, such as `Qwen/Qwen3-0.6B`.
    repository: String,
    /// Commit hash that names the snapshot folder.
    revision: String,
}

impl HubSnapshot {
    /// Returns the snapshot folder, which holds `config.json` and the weights.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the repository name, such as `Qwen/Qwen3-0.6B`.
    #[must_use]
    pub fn repository(&self) -> &str {
        &self.repository
    }

    /// Returns the commit hash of the snapshot.
    #[must_use]
    pub fn revision(&self) -> &str {
        &self.revision
    }
}

impl AsRef<Path> for HubSnapshot {
    /// Returns the snapshot folder.
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

impl HubCache {
    /// Finds the cache folder from the environment, as `huggingface_hub` does.
    ///
    /// The folder need not exist yet: [`Self::snapshot`] reports a missing one
    /// together with the model that was looked for.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when no variable is set and the home
    /// folder is unknown, or when a variable holds an unexpanded `$NAME`.
    pub fn from_env() -> Result<Self> {
        Self::locate(|name| std::env::var_os(name), std::env::home_dir())
    }

    /// Uses `root` as the hub folder, whatever the environment says.
    #[must_use]
    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Returns the hub folder.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Finds the snapshot of `repository` (`org/name`) at `revision`.
    ///
    /// `revision` is a branch, tag, or pull-request reference that was
    /// downloaded (`main`, `v1.0`, `refs/pr/3`) or a full commit hash; `None`
    /// means `main`. As in `huggingface_hub`, a downloaded reference wins over
    /// a snapshot of the same name. Nothing is downloaded, and nothing inside
    /// the snapshot is read: a snapshot that was only partly downloaded is
    /// reported by the loader that misses a file.
    ///
    /// # Errors
    ///
    /// Returns a configuration error for a malformed repository name or
    /// revision, and [`Error::Artifact`] naming the folder that was looked at
    /// when the repository, the reference, or the snapshot is not cached.
    pub fn snapshot(&self, repository: &str, revision: Option<&str>) -> Result<HubSnapshot> {
        if let Some(fault) = repository_fault(repository) {
            return Err(Error::configuration(
                "hub_cache.repository",
                format!("`{repository}` is not a Hugging Face model name: {fault}"),
            ));
        }
        let reference = revision.unwrap_or(DEFAULT_REFERENCE);
        if !is_plain_relative_path(reference) {
            return Err(Error::configuration(
                "hub_cache.revision",
                format!("`{reference}` is not a branch, tag, pull-request reference, or commit"),
            ));
        }
        let folder = self.root.join(repository_folder(repository));
        if !folder.is_dir() {
            return Err(Error::Artifact {
                path: folder,
                reason: format!(
                    "`{repository}` is not in this Hugging Face cache; download it \
                     (`hf download {repository}`) or point HF_HUB_CACHE at the cache that has it"
                ),
            });
        }
        let commit = match read_reference(&folder.join(REFS).join(reference))? {
            Some(commit) => commit,
            None => reference.to_owned(),
        };
        let path = folder.join(SNAPSHOTS).join(&commit);
        if commit.contains('/') || !path.is_dir() {
            return Err(Error::Artifact {
                path: folder.join(SNAPSHOTS),
                reason: missing_snapshot(&folder, repository, reference, &commit),
            });
        }
        Ok(HubSnapshot {
            path,
            repository: repository.to_owned(),
            revision: commit,
        })
    }

    /// Applies the search order to a variable lookup and a home folder.
    ///
    /// Separate from [`Self::from_env`] so that tests need not change the
    /// environment of the whole process.
    fn locate(variable: impl Fn(&str) -> Option<OsString>, home: Option<PathBuf>) -> Result<Self> {
        for (name, below) in [
            ("HF_HUB_CACHE", ""),
            ("HUGGINGFACE_HUB_CACHE", ""),
            ("HF_HOME", "hub"),
            ("XDG_CACHE_HOME", "huggingface/hub"),
        ] {
            let Some(value) = variable(name).filter(|value| !value.is_empty()) else {
                continue;
            };
            let folder = expand_home(name, PathBuf::from(value), home.as_deref())?;
            return Ok(Self::at(if below.is_empty() {
                folder
            } else {
                folder.join(below)
            }));
        }
        let home = home.filter(|home| !home.as_os_str().is_empty());
        home.map(|home| Self::at(home.join(".cache/huggingface/hub")))
            .ok_or_else(|| {
                Error::configuration(
                    "hub_cache",
                    "the home folder is unknown; set HF_HUB_CACHE or HF_HOME",
                )
            })
    }
}

/// Replaces a leading `~` component and refuses an unexpanded variable.
fn expand_home(name: &str, value: PathBuf, home: Option<&Path>) -> Result<PathBuf> {
    if value.to_string_lossy().contains('$') {
        return Err(Error::configuration(
            name,
            format!(
                "`{}` contains an unexpanded `$`; write the folder out",
                value.display()
            ),
        ));
    }
    match (value.strip_prefix("~"), home) {
        (Ok(rest), Some(home)) => Ok(home.join(rest)),
        (Ok(_), None) => Err(Error::configuration(
            name,
            "starts with `~`, but the home folder is unknown",
        )),
        (Err(_), _) => Ok(value),
    }
}

/// Reads the commit hash a reference file holds, or `None` when there is no such file.
///
/// The hash becomes a folder name, so anything but a plain single component is
/// refused.
fn read_reference(path: &Path) -> Result<Option<String>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() => {}
        // A folder of references (`refs/pr`) or a link is not a reference file.
        Ok(_) => return Ok(None),
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            return Ok(None);
        }
        Err(error) => return Err(Error::io(path, error)),
    }
    // The cache may be reached through links, like a cache on another disk. Only its real
    // location can be opened as a resolved file.
    let bytes = fs::canonicalize(path)
        .and_then(|resolved| read_resolved(&resolved, MAX_REFERENCE_BYTES))
        .map_err(|error| Error::io(path, error))?;
    let commit = std::str::from_utf8(&bytes)
        .ok()
        .map(str::trim)
        .filter(|commit| bytes.len() as u64 <= MAX_REFERENCE_BYTES && is_folder_name(commit));
    match commit {
        Some(commit) => Ok(Some(commit.to_owned())),
        None => Err(Error::Artifact {
            path: path.to_path_buf(),
            reason: "the reference file does not hold a commit hash".into(),
        }),
    }
}

/// Explains which revision is missing and which ones the cache has.
fn missing_snapshot(folder: &Path, repository: &str, reference: &str, commit: &str) -> String {
    let wanted = if reference == commit {
        format!("revision `{reference}`")
    } else {
        format!("commit {commit}, to which `{reference}` refers,")
    };
    let mut cached = cached_revisions(&folder.join(SNAPSHOTS)).unwrap_or_default();
    cached.sort_unstable();
    let total = cached.len();
    cached.truncate(LISTED_REVISIONS);
    let list = match total {
        0 => "it holds no revision of this model".to_owned(),
        total if total > cached.len() => {
            format!(
                "it holds {} and {} more",
                cached.join(", "),
                total - cached.len()
            )
        }
        _ => format!("it holds {}", cached.join(", ")),
    };
    format!(
        "{wanted} of `{repository}` is not in this cache ({list}); download it with \
         `hf download {repository} --revision {reference}`"
    )
}

/// Lists the names of the snapshot folders.
fn cached_revisions(snapshots: &Path) -> io::Result<Vec<String>> {
    let mut revisions = Vec::new();
    for entry in fs::read_dir(snapshots)? {
        let entry = entry?;
        if entry.path().is_dir()
            && let Some(name) = entry.file_name().to_str()
        {
            revisions.push(name.to_owned());
        }
    }
    Ok(revisions)
}

// Folder names of the cache layout.

/// A model folder that lies inside a snapshot of the Hugging Face cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EnclosingSnapshot {
    /// The `models--…` folder that owns the snapshot.
    repository_folder: PathBuf,
    /// Name of the snapshot folder: the commit hash.
    revision: String,
}

impl EnclosingSnapshot {
    /// Returns the folder whose files the snapshot's links may name.
    pub(crate) fn blobs(&self) -> PathBuf {
        self.repository_folder.join(BLOBS)
    }

    /// Returns the repository name and the commit that the folder names state.
    ///
    /// `None` when they do not have the form that `huggingface_hub` gives them,
    /// as in a cache folder made by hand.
    pub(crate) fn identity(&self) -> Option<(String, &str)> {
        let folder = self.repository_folder.file_name()?.to_str()?;
        let repository = repository_of_folder(folder)?;
        is_folder_name(&self.revision).then_some((repository, &self.revision))
    }
}

/// Recognizes a canonical folder that is, or lies below, a cache snapshot.
///
/// The nearest enclosing `models--…/snapshots/<revision>` decides, so a cache
/// that is itself stored inside another model folder keeps its own `blobs`.
pub(crate) fn enclosing_snapshot(folder: &Path) -> Option<EnclosingSnapshot> {
    folder.ancestors().find_map(|snapshot| {
        let revision = snapshot.file_name()?.to_str()?;
        let snapshots = snapshot.parent()?;
        let repository_folder = snapshots.parent()?;
        let is_model = repository_folder
            .file_name()?
            .to_str()?
            .starts_with(MODEL_FOLDER_PREFIX);
        (is_model && snapshots.file_name()? == SNAPSHOTS).then(|| EnclosingSnapshot {
            repository_folder: repository_folder.to_path_buf(),
            revision: revision.to_owned(),
        })
    })
}

/// Encodes a repository name as its cache folder name.
fn repository_folder(repository: &str) -> String {
    format!(
        "{MODEL_FOLDER_PREFIX}{}",
        repository.replace('/', FOLDER_SEPARATOR)
    )
}

/// Decodes a cache folder name, or `None` when it encodes no valid name.
///
/// Repository names cannot contain `--`, so the encoding is reversible.
fn repository_of_folder(folder: &str) -> Option<String> {
    let encoded = folder.strip_prefix(MODEL_FOLDER_PREFIX)?;
    let repository = encoded.replacen(FOLDER_SEPARATOR, "/", 1);
    repository_fault(&repository)
        .is_none()
        .then_some(repository)
}

/// Returns why `repository` cannot name a model on the Hugging Face Hub.
///
/// These are the rules of `huggingface_hub.utils.validate_repo_id`, restricted
/// to ASCII: one name, or an organization and a name separated by `/`; letters,
/// digits, `_`, `-`, and `.`, beginning and ending with a letter, digit, or
/// `_`; no `--` and no `..`; no `.git` suffix; at most 96 bytes per part. They
/// also make the name safe to turn into a folder name.
fn repository_fault(repository: &str) -> Option<&'static str> {
    let word = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    let mut parts = 0_usize;
    for part in repository.split('/') {
        parts += 1;
        let bytes = part.as_bytes();
        let (Some(&first), Some(&last)) = (bytes.first(), bytes.last()) else {
            return Some("a part of it is empty");
        };
        if bytes.len() > MAX_NAME_BYTES {
            return Some("a part of it is longer than 96 characters");
        }
        if !word(first) || !word(last) {
            return Some("each part begins and ends with a letter, a digit, or `_`");
        }
        if !bytes
            .iter()
            .all(|&byte| word(byte) || matches!(byte, b'-' | b'.'))
        {
            return Some("only letters, digits, `_`, `-`, and `.` are allowed");
        }
    }
    if parts > 2 {
        return Some("the form is `name` or `organization/name`");
    }
    if repository.contains("--") || repository.contains("..") {
        return Some("`--` and `..` are not allowed");
    }
    if repository.ends_with(".git") {
        return Some("it must not end with `.git`");
    }
    None
}

/// Whether `path` has only ordinary components, so joining it cannot leave a folder.
fn is_plain_relative_path(path: &str) -> bool {
    lexical_path_violation(path.as_bytes()).is_none()
        && normal_components(path.as_bytes())
        && !path.chars().any(char::is_control)
}

/// Whether `name` is one ordinary, printable folder name.
fn is_folder_name(name: &str) -> bool {
    is_plain_relative_path(name) && !name.contains('/') && !name.contains(char::is_whitespace)
}

#[cfg(test)]
#[path = "hub_tests.rs"]
mod tests;
