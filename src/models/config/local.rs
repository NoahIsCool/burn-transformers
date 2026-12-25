//! Reading the `config.json` of a local model folder.
//!
//! The file is untrusted. It is found under the containment rule that all
//! checkpoint readers share, and its size is limited before anything is parsed.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use crate::{
    Error, Result,
    checkpoint::containment::{contained_regular_file, read_bounded},
};

/// Name of the file.
const CONFIG_FILE: &str = "config.json";
/// Maximum accepted size of the file, in bytes. Published ones have a few kilobytes.
pub(crate) const MAX_CONFIG_BYTES: u64 = 16 * 1024 * 1024;

/// Reads the text of `config.json` in the folder `root`.
///
/// Returns the canonical folder as well, so that later readers use the folder
/// in which the configuration was found.
///
/// # Errors
///
/// [`Error::Io`] when the folder or the file is missing, unreadable, or not
/// UTF-8, and [`Error::Artifact`] when `root` is no folder or the file is not
/// regular, too large, or outside the folders that the model may use.
pub(crate) fn read_local_config(root: &Path) -> Result<(PathBuf, String)> {
    let root = fs::canonicalize(root).map_err(|source| Error::io(root, source))?;
    if !root.is_dir() {
        return Err(Error::Artifact {
            path: root,
            reason: "model source root must be a directory".into(),
        });
    }
    let path =
        contained_regular_file(&root, CONFIG_FILE, MAX_CONFIG_BYTES, true)?.ok_or_else(|| {
            Error::Artifact {
                path: root.join(CONFIG_FILE),
                reason: "required config.json was not resolved".into(),
            }
        })?;
    let json = String::from_utf8(read_bounded(&path, MAX_CONFIG_BYTES)?)
        .map_err(|error| Error::io(&path, io::Error::new(io::ErrorKind::InvalidData, error)))?;
    Ok((root, json))
}

#[cfg(test)]
#[path = "local_tests.rs"]
mod tests;
