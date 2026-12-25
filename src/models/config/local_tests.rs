//! Tests of reading the configuration of a local model folder.

use std::fs::File;

use tempfile::TempDir;

use super::*;

/// A temporary folder, its canonical path, and the path of its `config.json`.
fn folder() -> (TempDir, PathBuf, PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().canonicalize().unwrap();
    let config = root.join(CONFIG_FILE);
    (directory, root, config)
}

/// The text is returned with the canonical folder, whatever the folder was called.
#[test]
fn the_configuration_comes_with_its_canonical_folder() {
    let (_directory, root, config) = folder();
    fs::write(config, "{\"text\": \"\u{e9}\"}").unwrap();
    let expected = (root.clone(), "{\"text\": \"\u{e9}\"}".to_owned());
    fs::create_dir(root.join("sub")).unwrap();
    for spelling in [root.clone(), root.join("sub/..")] {
        assert_eq!(read_local_config(&spelling).unwrap(), expected);
    }
}

/// Missing entries, other kinds of entries, and other encodings are named.
#[test]
fn unusable_configurations_are_reported_with_their_path() {
    let (_directory, root, config) = folder();
    for missing in [root.join("missing"), root.clone()] {
        let expected = if missing == root { &config } else { &missing };
        assert!(matches!(read_local_config(&missing).unwrap_err(),
            Error::Io { path, source }
            if path == *expected && source.kind() == io::ErrorKind::NotFound));
    }
    fs::create_dir(&config).unwrap();
    assert!(matches!(read_local_config(&root).unwrap_err(),
        Error::Artifact { path, reason }
        if path == config && reason == "config.json must be a regular file"));
    fs::remove_dir(&config).unwrap();
    fs::write(&config, [0xff]).unwrap();
    assert!(matches!(read_local_config(&root).unwrap_err(),
        Error::Io { path, source }
        if path == config && source.kind() == io::ErrorKind::InvalidData));
    assert!(matches!(read_local_config(&config).unwrap_err(),
        Error::Artifact { path, reason }
        if path == config && reason == "model source root must be a directory"));
}

/// The size limit holds exactly.
#[test]
fn the_configuration_is_bounded() {
    let (_directory, root, config) = folder();
    let file = File::create(&config).unwrap();
    file.set_len(MAX_CONFIG_BYTES).unwrap();
    let (_, text) = read_local_config(&root).unwrap();
    assert_eq!(text.len() as u64, MAX_CONFIG_BYTES);
    file.set_len(MAX_CONFIG_BYTES + 1).unwrap();
    assert!(matches!(read_local_config(&root).unwrap_err(),
        Error::Artifact { path, reason }
        if path == config && reason == "config.json exceeds the 16777216-byte limit"));
}
