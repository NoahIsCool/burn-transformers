//! Exercises the shared containment rule on real symbolic-link trees.

use std::{fs, os::unix::fs::symlink};

use proptest::prelude::*;
use tempfile::TempDir;

use super::*;

/// Commit hash used as the snapshot folder name.
const COMMIT: &str = "218ffd83d2a3c0915d824c9c413270f462f2554a";

/// A hub folder with one repository, as `huggingface_hub` lays it out.
struct Cache {
    /// Owner of the whole tree.
    _directory: TempDir,
    /// Canonical folder that holds the `models--…` folders.
    hub: PathBuf,
}

impl Cache {
    /// Creates `models--org--model` with an empty snapshot and `blobs` folder.
    fn new() -> Self {
        let directory = TempDir::new().unwrap();
        let hub = directory.path().canonicalize().unwrap().join("hub");
        let cache = Self {
            _directory: directory,
            hub,
        };
        fs::create_dir_all(cache.snapshot()).unwrap();
        fs::create_dir_all(cache.blobs()).unwrap();
        cache
    }

    /// The repository folder.
    fn repository(&self) -> PathBuf {
        self.hub.join("models--org--model")
    }

    /// The snapshot folder, which is the model root.
    fn snapshot(&self) -> PathBuf {
        self.repository().join("snapshots").join(COMMIT)
    }

    /// The content-addressed files of the repository.
    fn blobs(&self) -> PathBuf {
        self.repository().join("blobs")
    }

    /// Stores `bytes` as `blobs/<name>` and returns its path.
    fn blob(&self, name: &str, bytes: &[u8]) -> PathBuf {
        write(&self.blobs().join(name), bytes)
    }

    /// Places a link named `name` into the snapshot, with `target` spelled as given.
    fn link(&self, name: &str, target: impl AsRef<Path>) {
        let link = self.snapshot().join(name);
        fs::create_dir_all(link.parent().unwrap()).unwrap();
        symlink(target, link).unwrap();
    }

    /// Resolves `name` from the snapshot.
    fn resolve(&self, name: &str) -> Result<PathBuf, ContainmentError> {
        resolve_contained(&self.snapshot(), name)
    }

    /// Asserts that `name` is refused at `location`.
    #[track_caller]
    fn assert_escapes(&self, name: &str, location: &Path) {
        assert_escapes(self.resolve(name), location);
    }
}

/// Creates `path` with its folders and returns it.
fn write(path: &Path, bytes: &[u8]) -> PathBuf {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
    path.to_path_buf()
}

/// Asserts a refusal that names `location`.
#[track_caller]
fn assert_escapes(result: Result<PathBuf, ContainmentError>, location: &Path) {
    match result {
        Err(ContainmentError::Escapes { location: found }) => assert_eq!(found, location),
        other => panic!(
            "expected an escape at {}, found {other:?}",
            location.display()
        ),
    }
}

/// A canonical temporary folder that is no cache snapshot.
fn plain_root() -> (TempDir, PathBuf) {
    let directory = TempDir::new().unwrap();
    let root = directory.path().canonicalize().unwrap().join("model");
    fs::create_dir(&root).unwrap();
    (directory, root)
}

/// Plain files, folders, and links that stay below the root resolve.
#[test]
fn files_and_links_below_the_root_resolve() {
    let (_directory, root) = plain_root();
    let file = write(&root.join("weights/part.bin"), b"w");
    symlink("weights/part.bin", root.join("relative")).unwrap();
    symlink(&file, root.join("absolute")).unwrap();
    symlink("absolute", root.join("chain")).unwrap();
    symlink("weights", root.join("folder")).unwrap();
    for name in [
        "weights/part.bin",
        "relative",
        "absolute",
        "chain",
        "folder/part.bin",
    ] {
        assert_eq!(resolve_contained(&root, name).unwrap(), file, "{name}");
    }
    assert_eq!(
        resolve_contained(&root, "folder").unwrap(),
        root.join("weights")
    );
}

/// A snapshot resolves links into its own `blobs`, at any depth and spelling.
#[test]
fn snapshot_links_into_the_same_blobs_folder_resolve() {
    let cache = Cache::new();
    let blob = cache.blob("aa11", b"{}");
    cache.link("config.json", "../../blobs/aa11");
    cache.link("absolute.json", &blob);
    cache.link("text_encoder/config.json", "../../../blobs/aa11");
    cache.link("detour.json", "../../snapshots/../blobs/aa11");
    cache.link("twice.json", "config.json");
    // Two hashes of one file: a blob may stand for another blob.
    symlink("aa11", cache.blobs().join("bb22")).unwrap();
    cache.link("other-hash.json", "../../blobs/bb22");
    for name in [
        "config.json",
        "absolute.json",
        "text_encoder/config.json",
        "detour.json",
        "twice.json",
        "other-hash.json",
    ] {
        assert_eq!(cache.resolve(name).unwrap(), blob, "{name}");
    }
    // A model inside a subfolder of the snapshot uses the same blobs.
    assert_eq!(
        resolve_contained(&cache.snapshot().join("text_encoder"), "config.json").unwrap(),
        blob
    );
}

/// A cache that was moved behind a link works once its root is canonical.
#[test]
fn a_cache_reached_through_a_link_resolves() {
    let cache = Cache::new();
    let blob = cache.blob("aa11", b"{}");
    cache.link("config.json", "../../blobs/aa11");
    let elsewhere = TempDir::new().unwrap();
    let alias = elsewhere.path().join("hub");
    symlink(&cache.hub, &alias).unwrap();
    let root = alias
        .join("models--org--model/snapshots")
        .join(COMMIT)
        .canonicalize()
        .unwrap();
    assert_eq!(resolve_contained(&root, "config.json").unwrap(), blob);
}

/// Everything outside the snapshot and its own `blobs` is refused.
#[test]
fn snapshot_links_to_any_other_place_are_refused() {
    let cache = Cache::new();
    let repository = cache.repository();
    let own = cache.blob("aa11", b"{}");
    let foreign = write(&cache.hub.join("models--other--model/blobs/cc33"), b"{}");
    let secret = write(&cache.hub.join("secret"), b"s");
    let reference = write(&repository.join("refs/main"), COMMIT.as_bytes());
    let nested = write(&cache.blobs().join("folder/dd44"), b"{}");
    let sibling = write(&repository.join("snapshots/other/config.json"), b"{}");
    let near_miss = write(&repository.join("blobs-extra/ee55"), b"{}");

    cache.link("foreign", "../../../models--other--model/blobs/cc33");
    cache.assert_escapes("foreign", &foreign);
    cache.link("foreign-absolute", &foreign);
    cache.assert_escapes("foreign-absolute", &foreign);
    cache.link("dots", "../../blobs/../../models--other--model/blobs/cc33");
    cache.assert_escapes("dots", &foreign);
    cache.link("secret", "../../../secret");
    cache.assert_escapes("secret", &secret);
    cache.link("reference", "../../refs/main");
    cache.assert_escapes("reference", &reference);
    cache.link("nested", "../../blobs/folder/dd44");
    cache.assert_escapes("nested", &nested);
    cache.link("blob-folder", "../../blobs/folder");
    cache.assert_escapes("blob-folder", &cache.blobs().join("folder"));
    cache.link("blobs-itself", "../../blobs");
    cache.assert_escapes("blobs-itself", &cache.blobs());
    cache.link("sibling", "../other/config.json");
    cache.assert_escapes("sibling", &sibling);
    cache.link("near-miss", "../../blobs-extra/ee55");
    cache.assert_escapes("near-miss", &near_miss);
    // The rule concerns every reader alike; the folder's own blob still works.
    cache.link("config.json", "../../blobs/aa11");
    assert_eq!(cache.resolve("config.json").unwrap(), own);
}

/// A chain of links to files that leaves the permitted folders is refused even if it returns.
#[test]
fn chains_that_leave_and_return_are_refused() {
    let cache = Cache::new();
    let blob = cache.blob("aa11", b"{}");
    let outside = cache.hub.join("bridge");
    symlink(&blob, &outside).unwrap();
    cache.link("config.json", "../../../bridge");
    cache.assert_escapes("config.json", &outside);
    // The same through a blob that is a link.
    symlink("../../bridge", cache.blobs().join("ff66")).unwrap();
    cache.link("through-blob.json", "../../blobs/ff66");
    cache.assert_escapes("through-blob.json", &outside);

    let (_directory, root) = plain_root();
    let file = write(&root.join("real.json"), b"{}");
    let bridge = root.parent().unwrap().join("bridge");
    symlink(&file, &bridge).unwrap();
    symlink(&bridge, root.join("config.json")).unwrap();
    assert_escapes(resolve_contained(&root, "config.json"), &bridge);
}

/// Of a link to a folder, only the folder that it leads to matters.
///
/// The operating system follows such links, so a chain through an outside
/// folder is accepted if it ends below the root, and refused otherwise.
#[test]
fn folder_links_count_by_their_target() {
    let (_directory, root) = plain_root();
    let inside = write(&root.join("real/part.bin"), b"inside");
    let outside = root.parent().unwrap().join("outside");
    let secret = write(&outside.join("secret/part.bin"), b"outside");
    symlink(root.join("real"), outside.join("back")).unwrap();
    symlink(outside.join("back"), root.join("returns")).unwrap();
    symlink(outside.join("secret"), root.join("leaves")).unwrap();
    assert_eq!(
        resolve_contained(&root, "returns/part.bin").unwrap(),
        inside
    );
    assert_escapes(resolve_contained(&root, "leaves/part.bin"), &secret);
}

/// A `blobs` folder that is a link to another folder does not count as the repository's own.
#[test]
fn a_linked_blobs_folder_is_refused() {
    let cache = Cache::new();
    let foreign = write(&cache.hub.join("models--other--model/blobs/cc33"), b"{}");
    fs::remove_dir(cache.blobs()).unwrap();
    symlink("../models--other--model/blobs", cache.blobs()).unwrap();
    cache.link("config.json", "../../blobs/cc33");
    cache.assert_escapes("config.json", &foreign);
}

/// Only the exact cache layout opens `blobs`; look-alikes get the plain rule.
#[test]
fn folders_that_only_resemble_a_snapshot_get_no_blobs() {
    let directory = TempDir::new().unwrap();
    let hub = directory.path().canonicalize().unwrap();
    for snapshot in [
        "datasets--org--data/snapshots/rev",
        "models-org-model/snapshots/rev",
        "models--org--model/snapshot/rev",
        "models--org--model/rev",
        "models--org--model/snapshots",
    ] {
        let root = hub.join(snapshot);
        fs::create_dir_all(&root).unwrap();
        let repository = hub.join(snapshot.split('/').next().unwrap());
        let blob = write(&repository.join("blobs/aa11"), b"{}");
        let link = root.join("config.json");
        symlink(&blob, &link).unwrap();
        assert_escapes(resolve_contained(&root, "config.json"), &blob);
        fs::remove_file(link).unwrap();
    }
}

/// Missing files, dangling links, and loops keep their operating-system error.
#[test]
fn unresolvable_names_report_the_operating_system_error() {
    let cache = Cache::new();
    cache.link("dangling.json", "../../blobs/absent");
    cache.link("loop.json", "loop.json");
    for (name, missing) in [
        ("absent.json", true),
        ("dangling.json", true),
        ("loop.json", false),
    ] {
        let error = cache.resolve(name).unwrap_err();
        assert!(
            matches!(&error, ContainmentError::Unresolved { path, source }
                if *path == cache.snapshot().join(name)
                    && (source.kind() == io::ErrorKind::NotFound) == missing),
            "{name}: {error:?}"
        );
    }
}

/// A resolved path that becomes a link or a folder is not opened.
#[test]
fn a_path_replaced_after_resolution_is_not_opened() {
    let (_directory, root) = plain_root();
    let file = write(&root.join("config.json"), b"{\"a\": 1}");
    assert_eq!(read_resolved(&file, 100).unwrap(), b"{\"a\": 1}");
    // One byte past the limit proves that the file is too long.
    assert_eq!(read_resolved(&file, 3).unwrap(), b"{\"a\"");

    let secret = write(&root.parent().unwrap().join("secret"), b"s");
    fs::remove_file(&file).unwrap();
    symlink(&secret, &file).unwrap();
    assert!(matches!(open_resolved(&file), Err(OpenFault::NotRegular)));
    let error = read_resolved(&file, 100).unwrap_err();
    assert!(
        error.to_string().contains("no longer a regular file"),
        "{error}"
    );

    fs::remove_file(&file).unwrap();
    assert!(
        matches!(open_resolved(&file), Err(OpenFault::Inspect(error))
        if error.kind() == io::ErrorKind::NotFound)
    );
    fs::create_dir(&file).unwrap();
    assert!(matches!(open_resolved(&file), Err(OpenFault::NotRegular)));
}

/// A name that led to another file a moment ago is an error, not that file.
#[test]
fn a_link_exchanged_during_resolution_is_an_error() {
    let (_directory, root) = plain_root();
    let first = write(&root.join("first"), b"1");
    let second = write(&root.join("second"), b"2");
    symlink("second", root.join("name")).unwrap();
    // The operating system saw the link when it still led to the first file.
    let error = follow(&root, root.join("name"), first).unwrap_err();
    assert!(
        matches!(&error, ContainmentError::Unresolved { source, .. }
            if source.to_string().contains("changed while it was being resolved")),
        "{error:?}"
    );
    assert_eq!(
        follow(&root, root.join("name"), second.clone()).unwrap(),
        second
    );
}

/// A file that takes the place of the inspected one is not used.
#[test]
fn a_file_replaced_between_inspection_and_opening_is_refused() {
    let (_directory, root) = plain_root();
    let file = write(&root.join("config.json"), b"inspected");
    let inspected = inspect(&file).unwrap();
    assert_eq!(open_inspected(&file, &inspected).unwrap().1.len(), 9);
    // Both files exist at the same time, so their inode numbers differ.
    let other = write(&root.join("other.json"), b"other");
    fs::rename(&other, &file).unwrap();
    assert!(matches!(
        open_inspected(&file, &inspected),
        Err(OpenFault::Replaced)
    ));
    // The place of the file is taken by a link to it.
    let moved = root.join("moved.json");
    let inspected = inspect(&file).unwrap();
    fs::rename(&file, &moved).unwrap();
    symlink(&moved, &file).unwrap();
    assert!(matches!(
        open_inspected(&file, &inspected),
        Err(OpenFault::Replaced)
    ));
    fs::remove_file(&file).unwrap();
    fs::create_dir(&file).unwrap();
    assert!(matches!(
        open_inspected(&file, &inspected),
        Err(OpenFault::OpenedNotRegular)
    ));
    fs::remove_dir(&file).unwrap();
    assert!(matches!(
        open_inspected(&file, &inspected),
        Err(OpenFault::Open(_))
    ));
}

/// A folder that is exchanged for a link after resolution does not redirect a read.
#[test]
fn a_folder_replaced_after_resolution_is_not_followed() {
    let (_directory, root) = plain_root();
    let file = write(&root.join("weights/part.bin"), b"inside");
    let resolved = resolve_contained(&root, "weights/part.bin").unwrap();
    assert_eq!(resolved, file);
    let outside = root.parent().unwrap().join("outside");
    write(&outside.join("part.bin"), b"outside");
    fs::rename(root.join("weights"), root.join("old")).unwrap();
    symlink(&outside, root.join("weights")).unwrap();
    assert!(matches!(open_resolved(&resolved), Err(OpenFault::Replaced)));
    assert!(read_resolved(&resolved, 100).is_err());
}

/// Requires an artifact error at `path` and returns its reason.
#[track_caller]
fn artifact<T: std::fmt::Debug>(result: crate::Result<T>, path: &Path) -> String {
    match result {
        Err(Error::Artifact {
            path: found,
            reason,
        }) => {
            assert_eq!(found, path);
            reason
        }
        other => panic!("expected an artifact error, found {other:?}"),
    }
}

/// The size of a file is limited before and while it is read.
#[test]
fn whole_files_are_read_up_to_their_limit() {
    let (_directory, root) = plain_root();
    let file = write(&root.join("config.json"), b"{}");
    let found = contained_regular_file(&root, "config.json", 2, true).unwrap();
    assert_eq!(found.as_ref(), Some(&file));
    assert_eq!(read_bounded(&file, 2).unwrap(), b"{}");
    assert_eq!(
        artifact(contained_regular_file(&root, "config.json", 1, true), &file),
        "config.json exceeds the 1-byte limit"
    );
    // A file that grew after its size was checked.
    assert_eq!(
        artifact(read_bounded(&file, 1), &file),
        "the file exceeds the 1-byte limit while being read"
    );
    // The root itself may be reached through a link.
    let alias = root.parent().unwrap().join("alias");
    symlink(&root, &alias).unwrap();
    let found = contained_regular_file(&alias, "config.json", 2, false).unwrap();
    assert_eq!(found, Some(file));
}

/// Only regular files inside the model folder are accepted, and nothing else is opened.
#[test]
fn whole_files_must_be_regular_and_contained() {
    let (_directory, root) = plain_root();
    let outside = write(&root.parent().unwrap().join("private.json"), b"{}");
    symlink(&outside, root.join("link.json")).unwrap();
    fs::create_dir(root.join("folder.json")).unwrap();
    let pipe = root.join("pipe.json");
    let made = std::process::Command::new("mkfifo").arg(&pipe).status();
    assert!(made.unwrap().success());
    for required in [true, false] {
        let find = |name| contained_regular_file(&root, name, 100, required);
        assert_eq!(
            artifact(find("link.json"), &outside),
            "link.json resolves outside the model source root"
        );
        for name in ["folder.json", "pipe.json"] {
            assert_eq!(
                artifact(find(name), &root.join(name)),
                format!("{name} must be a regular file")
            );
        }
    }
}

/// An optional file may be absent, but not unreadable; a required one must exist.
#[test]
fn only_missing_optional_files_are_absent() {
    let (_directory, root) = plain_root();
    write(&root.join("file.json"), b"{}");
    symlink("missing.json", root.join("dangling.json")).unwrap();
    symlink("loop.json", root.join("loop.json")).unwrap();
    for (name, absent) in [
        ("missing.json", true),
        ("missing/nested.json", true),
        ("dangling.json", true),
        ("loop.json", false),
        ("file.json/nested.json", false),
    ] {
        let optional = contained_regular_file(&root, name, 100, false);
        let required = contained_regular_file(&root, name, 100, true).unwrap_err();
        assert!(
            matches!(&required, Error::Io { path, source } if *path == root.join(name)
                && (source.kind() == io::ErrorKind::NotFound) == absent),
            "{required}"
        );
        match optional {
            Ok(found) => assert!(absent && found.is_none(), "{name}"),
            Err(error) => {
                assert!(!absent, "{name}");
                assert_eq!(error.to_string(), required.to_string());
            }
        }
    }
    let nowhere = root.join("no-folder");
    let error = contained_regular_file(&nowhere, "config.json", 100, true).unwrap_err();
    assert!(matches!(error, Error::Io { path, .. } if path == nowhere));
}

/// Every open failure has an I/O spelling for readers without their own error.
#[test]
fn open_faults_convert_to_io_errors() {
    let denied = || io::Error::from(io::ErrorKind::PermissionDenied);
    for fault in [
        OpenFault::Inspect(denied()),
        OpenFault::Open(denied()),
        OpenFault::InspectOpened(denied()),
    ] {
        assert_eq!(fault.into_io().kind(), io::ErrorKind::PermissionDenied);
    }
    for (fault, text) in [
        (OpenFault::NotRegular, "no longer a regular file"),
        (OpenFault::OpenedNotRegular, "no longer a regular file"),
        (OpenFault::Replaced, "replaced while it was being opened"),
    ] {
        assert!(fault.into_io().to_string().contains(text));
    }
}

/// An inventoried file opens again only while its name leads to the same file.
#[test]
fn a_link_exchanged_after_the_inventory_is_refused() {
    let cache = Cache::new();
    let root = cache.snapshot();
    let first = cache.blob("aa11", b"first");
    let second = cache.blob("bb22", b"second");
    let name = "model.safetensors";
    cache.link(name, "../../blobs/aa11");
    let discovered = cache.resolve(name).unwrap();
    assert_eq!(discovered, first);
    let (_, metadata) = reopen_contained(&root, name, &discovered).unwrap();
    assert_eq!(metadata.len(), 5);

    // Another permitted blob is still another file than the inventory describes.
    fs::remove_file(root.join(name)).unwrap();
    cache.link(name, "../../blobs/bb22");
    assert!(
        matches!(reopen_contained(&root, name, &discovered), Err(ReopenFault::Moved { canonical })
        if canonical == second)
    );
    // A link that now leaves the cache.
    let secret = write(&cache.hub.join("secret"), b"first");
    fs::remove_file(root.join(name)).unwrap();
    cache.link(name, &secret);
    assert!(
        matches!(reopen_contained(&root, name, &discovered), Err(ReopenFault::Moved { canonical })
        if canonical == secret)
    );
    // The name disappears.
    fs::remove_file(root.join(name)).unwrap();
    assert!(
        matches!(reopen_contained(&root, name, &discovered), Err(ReopenFault::Unresolved(error))
        if error.kind() == io::ErrorKind::NotFound)
    );
    // The blob itself becomes a link, or disappears.
    cache.link(name, "../../blobs/aa11");
    fs::remove_file(&first).unwrap();
    symlink(&secret, &first).unwrap();
    assert!(
        matches!(reopen_contained(&root, name, &discovered), Err(ReopenFault::Moved { canonical })
        if canonical == secret)
    );
    fs::remove_file(&first).unwrap();
    assert!(matches!(
        reopen_contained(&root, name, &discovered),
        Err(ReopenFault::Unresolved(_))
    ));
    // A path that never belonged to this root.
    assert!(
        matches!(reopen_contained(&root, name, &secret), Err(ReopenFault::Moved { canonical })
        if canonical == secret)
    );
    // A folder in the place of the file is found by the no-follow inspection.
    fs::create_dir(root.join("folder")).unwrap();
    assert!(matches!(
        reopen_contained(&root, "folder", &root.join("folder")),
        Err(ReopenFault::Open(OpenFault::NotRegular))
    ));
}

/// Where one step of a generated link chain lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    /// Inside the snapshot.
    Snapshot,
    /// Inside a folder of the snapshot.
    Subfolder,
    /// In the repository's own `blobs`.
    Blobs,
    /// In another repository's `blobs`.
    ForeignBlobs,
    /// In the repository, but in neither permitted folder.
    Repository,
}

impl Place {
    /// Folder of this place below the hub folder.
    fn folder(self) -> String {
        match self {
            Self::Snapshot => format!("models--org--model/snapshots/{COMMIT}"),
            Self::Subfolder => format!("models--org--model/snapshots/{COMMIT}/sub"),
            Self::Blobs => "models--org--model/blobs".into(),
            Self::ForeignBlobs => "models--other--model/blobs".into(),
            Self::Repository => "models--org--model".into(),
        }
    }

    /// The rule, stated independently of the implementation.
    fn permitted(self) -> bool {
        matches!(self, Self::Snapshot | Self::Subfolder | Self::Blobs)
    }

    /// Climbs from this place to the hub folder.
    fn climb(self) -> String {
        "../".repeat(self.folder().split('/').count())
    }
}

/// Generates one place of a chain.
fn place() -> impl Strategy<Value = Place> {
    prop_oneof![
        3 => Just(Place::Snapshot),
        2 => Just(Place::Subfolder),
        4 => Just(Place::Blobs),
        1 => Just(Place::ForeignBlobs),
        1 => Just(Place::Repository),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    /// A chain of links resolves exactly when each of its steps is permitted.
    #[test]
    fn a_chain_resolves_exactly_when_every_step_is_permitted(
        steps in proptest::collection::vec((place(), any::<bool>()), 0..6),
    ) {
        let cache = Cache::new();
        for folder in [Place::Subfolder, Place::ForeignBlobs] {
            fs::create_dir_all(cache.hub.join(folder.folder())).unwrap();
        }
        // The name asked for is the first location; each step adds one link.
        let mut locations = vec![(Place::Snapshot, "step-start".to_owned())];
        for (index, (place, _)) in steps.iter().enumerate() {
            locations.push((*place, format!("step-{index}")));
        }
        let path = |(place, name): &(Place, String)| cache.hub.join(place.folder()).join(name);
        for (index, (_, absolute)) in steps.iter().enumerate() {
            let (from, to) = (&locations[index], &locations[index + 1]);
            let target = if *absolute {
                path(to)
            } else {
                PathBuf::from(format!("{}{}/{}", from.0.climb(), to.0.folder(), to.1))
            };
            symlink(target, path(from)).unwrap();
        }
        let last = path(locations.last().unwrap());
        fs::write(&last, b"payload").unwrap();

        let result = cache.resolve("step-start");
        match locations.iter().find(|(place, _)| !place.permitted()) {
            None => prop_assert_eq!(result.unwrap(), last),
            Some(first) => match result {
                Err(ContainmentError::Escapes { location }) => {
                    prop_assert_eq!(location, path(first));
                }
                other => prop_assert!(false, "accepted {other:?}"),
            },
        }
    }
}
