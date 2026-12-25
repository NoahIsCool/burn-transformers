//! Checks the cache search order, reference resolution, and the folder-name rules.

use std::collections::BTreeMap;

use proptest::prelude::*;
use tempfile::TempDir;

use super::*;

/// Commit of the `main` reference in the fixture cache.
const COMMIT: &str = "218ffd83d2a3c0915d824c9c413270f462f2554a";
/// Commit that only a pull-request reference names.
const PULL_COMMIT: &str = "00aa11bb22cc33dd44ee55ff66007788990011aa";

/// Applies the search order to a fixed environment.
fn locate(variables: &[(&str, &str)], home: Option<&str>) -> Result<HubCache> {
    let variables = variables
        .iter()
        .map(|(name, value)| ((*name).to_owned(), OsString::from(value)))
        .collect::<BTreeMap<_, _>>();
    HubCache::locate(|name| variables.get(name).cloned(), home.map(PathBuf::from))
}

/// Creates a hub folder with two revisions of one model and one legacy model.
fn fixture() -> (TempDir, HubCache) {
    let directory = TempDir::new().unwrap();
    let model = directory.path().join("models--org--model-1.5_B");
    for commit in [COMMIT, PULL_COMMIT] {
        fs::create_dir_all(model.join("snapshots").join(commit)).unwrap();
    }
    fs::create_dir_all(model.join("refs/refs/pr")).unwrap();
    fs::write(model.join("refs/main"), COMMIT).unwrap();
    // Tools that write the reference with a line break exist.
    fs::write(model.join("refs/refs/pr/3"), format!("{PULL_COMMIT}\n")).unwrap();
    let legacy = directory.path().join("models--gpt2");
    fs::create_dir_all(legacy.join("snapshots").join(COMMIT)).unwrap();
    let cache = HubCache::at(directory.path());
    (directory, cache)
}

/// The variables are consulted in `huggingface_hub`'s order.
#[test]
fn the_first_variable_that_is_set_names_the_cache() {
    let all = [
        ("HF_HUB_CACHE", "/a"),
        ("HUGGINGFACE_HUB_CACHE", "/b"),
        ("HF_HOME", "/c"),
        ("XDG_CACHE_HOME", "/d"),
    ];
    let expected = ["/a", "/b", "/c/hub", "/d/huggingface/hub"];
    for (skipped, expected) in expected.iter().enumerate() {
        let cache = locate(&all[skipped..], Some("/home/u")).unwrap();
        assert_eq!(cache.root(), Path::new(expected));
        // An empty value counts as unset.
        let mut emptied = all;
        for (_, value) in &mut emptied[..skipped] {
            *value = "";
        }
        assert_eq!(locate(&emptied, Some("/home/u")).unwrap(), cache);
    }
    assert_eq!(
        locate(&[], Some("/home/u")).unwrap().root(),
        Path::new("/home/u/.cache/huggingface/hub")
    );
}

/// `~` is expanded; what cannot be expanded is an error that names the variable.
#[test]
fn home_references_are_expanded_and_other_shell_syntax_is_refused() {
    let home = Some("/home/u");
    assert_eq!(
        locate(&[("HF_HOME", "~/hf")], home).unwrap().root(),
        Path::new("/home/u/hf/hub")
    );
    assert_eq!(
        locate(&[("HF_HUB_CACHE", "~")], home).unwrap().root(),
        Path::new("/home/u")
    );
    // Only a whole leading component is the home folder.
    assert_eq!(
        locate(&[("HF_HUB_CACHE", "/x/~/y")], home).unwrap().root(),
        Path::new("/x/~/y")
    );
    for (variables, home, field) in [
        (&[("HF_HOME", "~/hf")][..], None, "HF_HOME"),
        (
            &[("HF_HUB_CACHE", "$SCRATCH/hub")][..],
            home,
            "HF_HUB_CACHE",
        ),
        (&[][..], None, "hub_cache"),
        (&[][..], Some(""), "hub_cache"),
    ] {
        let error = locate(variables, home).unwrap_err();
        assert!(
            matches!(&error, Error::Configuration { field: found, .. } if found == field),
            "{error}"
        );
    }
    // The process environment is read without failing on any developer machine
    // that has a home folder or one of the variables.
    if std::env::home_dir().is_some() {
        assert!(HubCache::from_env().is_ok_and(|cache| !cache.root().as_os_str().is_empty()));
    }
}

/// A reference wins over a folder with its name, and only commits are folders.
#[test]
fn folders_do_not_stand_in_for_references() {
    let (directory, cache) = fixture();
    let snapshots = directory.path().join("models--org--model-1.5_B/snapshots");
    for name in ["main", "refs/pr/4"] {
        fs::create_dir_all(snapshots.join(name)).unwrap();
    }
    for revision in [None, Some("main")] {
        let snapshot = cache.snapshot("org/model-1.5_B", revision).unwrap();
        assert_eq!(snapshot.revision(), COMMIT);
        assert_eq!(snapshot.path(), snapshots.join(COMMIT));
    }
    let missing = cache.snapshot("org/model-1.5_B", Some("refs/pr/4"));
    assert!(matches!(missing, Err(Error::Artifact { .. })));
}

/// Branches, pull-request references, and commits lead to their snapshot.
#[test]
fn references_and_commits_resolve_to_snapshot_folders() {
    let (directory, cache) = fixture();
    let model = "org/model-1.5_B";
    for (revision, commit) in [
        (None, COMMIT),
        (Some("main"), COMMIT),
        (Some(COMMIT), COMMIT),
        (Some("refs/pr/3"), PULL_COMMIT),
        (Some(PULL_COMMIT), PULL_COMMIT),
    ] {
        let snapshot = cache.snapshot(model, revision).unwrap();
        assert_eq!(snapshot.repository(), model);
        assert_eq!(snapshot.revision(), commit);
        assert_eq!(
            snapshot.path(),
            directory
                .path()
                .join("models--org--model-1.5_B/snapshots")
                .join(commit)
        );
        let as_path: &Path = snapshot.as_ref();
        assert_eq!(as_path, snapshot.path());
        // The folder names lead back to the same identity.
        let enclosing = enclosing_snapshot(snapshot.path()).unwrap();
        assert_eq!(enclosing.identity(), Some((model.to_owned(), commit)));
    }
    // A repository without an organization, without references.
    assert!(cache.snapshot("gpt2", Some(COMMIT)).is_ok());
}

/// A cache that is reached through a link, such as one on another disk, is searched like any other.
#[cfg(unix)]
#[test]
fn a_cache_behind_a_link_is_searched() {
    let (directory, _) = fixture();
    let elsewhere = TempDir::new().unwrap();
    let link = elsewhere.path().join("hub");
    std::os::unix::fs::symlink(directory.path(), &link).unwrap();
    let snapshot = HubCache::at(&link).snapshot("org/model-1.5_B", None);
    let snapshot = snapshot.unwrap();
    assert_eq!(snapshot.revision(), COMMIT);
    let expected = link.join("models--org--model-1.5_B/snapshots").join(COMMIT);
    assert_eq!(snapshot.path(), expected);
}

/// A missing model, reference, or snapshot names the folder that was searched.
#[test]
fn missing_entries_name_the_folder_that_was_searched() {
    let (directory, cache) = fixture();
    let missing = |repository, revision| match cache.snapshot(repository, revision).unwrap_err() {
        Error::Artifact { path, reason } => (path, reason),
        other => panic!("unexpected error {other}"),
    };
    let (path, reason) = missing("org/absent", None);
    assert_eq!(path, directory.path().join("models--org--absent"));
    assert!(
        reason.contains("`org/absent` is not in this Hugging Face cache"),
        "{reason}"
    );
    assert!(reason.contains("hf download org/absent"), "{reason}");

    let snapshots = directory.path().join("models--org--model-1.5_B/snapshots");
    let (path, reason) = missing("org/model-1.5_B", Some("v2.0"));
    assert_eq!(path, snapshots);
    assert!(
        reason.starts_with("revision `v2.0` of `org/model-1.5_B`"),
        "{reason}"
    );
    assert!(
        reason.contains(&format!("it holds {PULL_COMMIT}, {COMMIT}")),
        "{reason}"
    );

    // A reference whose snapshot was deleted, and a cache with many revisions.
    fs::remove_dir(snapshots.join(COMMIT)).unwrap();
    for index in 0..6 {
        fs::create_dir(snapshots.join(format!("c{index}"))).unwrap();
    }
    let (_, reason) = missing("org/model-1.5_B", None);
    assert!(
        reason.starts_with(&format!("commit {COMMIT}, to which `main` refers,")),
        "{reason}"
    );
    assert!(reason.contains("and 3 more"), "{reason}");

    let empty = directory.path().join("models--gpt2/snapshots").join(COMMIT);
    fs::remove_dir(empty).unwrap();
    let (_, reason) = missing("gpt2", None);
    assert!(
        reason.contains("it holds no revision of this model"),
        "{reason}"
    );
}

/// A reference file is untrusted: only a plain commit name is accepted.
#[test]
fn malformed_reference_files_are_rejected() {
    let (directory, cache) = fixture();
    let reference = directory.path().join("models--org--model-1.5_B/refs/main");
    for content in [
        &b""[..],
        b"../../../models--gpt2/snapshots/x",
        b"/etc",
        b"..",
        b"a b",
        b"a/b",
        b"\xff\xfe",
        &[b'a'; 300],
    ] {
        fs::write(&reference, content).unwrap();
        let error = cache.snapshot("org/model-1.5_B", None).unwrap_err();
        assert!(
            matches!(&error, Error::Artifact { path, reason }
                if *path == reference && reason.contains("does not hold a commit hash")),
            "{error}"
        );
    }
}

/// Names that could leave the cache folder, or that the Hub cannot have, are refused.
#[test]
fn malformed_names_and_revisions_are_configuration_errors() {
    let (_directory, cache) = fixture();
    for repository in [
        "",
        "/",
        "org/",
        "/model",
        "a/b/c",
        "..",
        "org/..",
        "org/a..b",
        "org--x/model",
        "org/a--b",
        "-org/model",
        "org/model-",
        "org/.model",
        "org/mo del",
        "org/model\n",
        "org\\model",
        "org/model.git",
        "org/modèle",
    ] {
        let error = cache.snapshot(repository, None).unwrap_err();
        assert!(
            matches!(&error, Error::Configuration { field, .. } if field == "hub_cache.repository"),
            "{repository:?}: {error}"
        );
    }
    assert!(repository_fault(&format!("org/{}", "a".repeat(97))).is_some());
    assert!(repository_fault(&format!("org/{}", "a".repeat(96))).is_none());
    for revision in [
        "", "..", "../x", "/etc", "a/../b", "a\\b", "C:x", "a\0b", "a\nb",
    ] {
        let error = cache
            .snapshot("org/model-1.5_B", Some(revision))
            .unwrap_err();
        assert!(
            matches!(&error, Error::Configuration { field, .. } if field == "hub_cache.revision"),
            "{revision:?}: {error}"
        );
    }
}

/// The nearest enclosing snapshot decides, and hand-made names give no identity.
#[test]
fn enclosing_snapshots_are_recognized_by_folder_names_alone() {
    let root = Path::new("/c/hub/models--org--model/snapshots/abc");
    for folder in [root.to_path_buf(), root.join("sub/deeper")] {
        let snapshot = enclosing_snapshot(&folder).unwrap();
        assert_eq!(
            snapshot.blobs(),
            Path::new("/c/hub/models--org--model/blobs")
        );
        assert_eq!(snapshot.identity(), Some(("org/model".into(), "abc")));
    }
    let inner = root.join("cache/models--gpt2/snapshots/def");
    let snapshot = enclosing_snapshot(&inner).unwrap();
    assert_eq!(snapshot.identity(), Some(("gpt2".into(), "def")));
    for folder in [
        "/",
        "/c/hub/models--org--model",
        "/c/hub/models--org--model/snapshots",
        "/c/hub/models--org--model/blobs/abc",
        "/c/hub/datasets--org--data/snapshots/abc",
        "relative/snapshots/abc",
    ] {
        assert_eq!(enclosing_snapshot(Path::new(folder)), None, "{folder}");
    }
    for folder in [
        "/c/models--a--b--c/snapshots/abc",
        "/c/models--/snapshots/abc",
        "/c/models--org--model/snapshots/a b",
    ] {
        let snapshot = enclosing_snapshot(Path::new(folder)).unwrap();
        assert_eq!(snapshot.identity(), None, "{folder}");
    }
}

proptest! {
    /// Every valid repository name survives the folder encoding.
    #[test]
    fn valid_names_round_trip_through_the_folder_name(
        organization in proptest::option::of("[A-Za-z0-9_]([-.]?[A-Za-z0-9_]){0,12}"),
        name in "[A-Za-z0-9_]([-.]?[A-Za-z0-9_]){0,20}",
    ) {
        prop_assume!(!name.ends_with(".git"));
        let repository = match organization {
            Some(organization) => format!("{organization}/{name}"),
            None => name,
        };
        prop_assert_eq!(repository_fault(&repository), None);
        let folder = repository_folder(&repository);
        prop_assert!(is_folder_name(&folder));
        prop_assert_eq!(repository_of_folder(&folder), Some(repository));
    }

    /// Whatever the caller types, an accepted name is one harmless folder name.
    #[test]
    fn accepted_names_are_single_folder_names(repository in "[-./a-zA-Z0-9_\\\\ :]{0,24}") {
        if repository_fault(&repository).is_none() {
            prop_assert!(is_folder_name(&repository_folder(&repository)));
        }
    }
}
