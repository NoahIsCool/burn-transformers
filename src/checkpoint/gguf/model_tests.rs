//! Tests for opening GGUF files and split models.

use std::fs;

use tempfile::TempDir;

use super::{super::test_support::GgufBuilder, *};

/// Default limits for all tests.
fn limits() -> ArtifactLimits {
    ArtifactLimits::default()
}

/// Opens a path that must be refused and returns the message.
fn refusal(path: &Path) -> String {
    GgufModel::open(path, &limits())
        .expect_err("the model must be refused")
        .to_string()
}

/// A folder with the given files.
fn folder(files: &[(&str, Vec<u8>)]) -> TempDir {
    let folder = tempfile::tempdir().unwrap();
    for (name, bytes) in files {
        fs::write(folder.path().join(name), bytes).unwrap();
    }
    folder
}

/// A one-tensor file whose tensor is filled with `value`.
fn single(name: &str, value: f32) -> GgufBuilder {
    GgufBuilder::new()
        .string("general.architecture", "llama")
        .tensor_f32(name, &[2, 2], &[value; 4])
}

/// Part `index` of `count` with one tensor, written like llama.cpp's splitter.
fn part(index: u16, count: u16, tensors: u32) -> GgufBuilder {
    let builder = if index == 0 {
        GgufBuilder::new().string("general.architecture", "llama")
    } else {
        GgufBuilder::new()
    };
    builder
        .raw("split.no", 2, &index.to_le_bytes())
        .raw("split.count", 2, &count.to_le_bytes())
        .raw("split.tensors.count", 5, &tensors.to_le_bytes())
        .tensor_f32(&format!("t{index}"), &[2], &[index.into(), 0.5])
}

/// A file and the folder that contains only it open the same model.
#[test]
fn a_single_file_opens_by_path_and_by_folder() {
    let folder = folder(&[
        ("model.gguf", single("a", 2.0).build()),
        ("mmproj-model.gguf", single("b", 3.0).build()),
        ("README.md", Vec::new()),
    ]);
    let by_path = GgufModel::open(folder.path().join("model.gguf"), &limits()).unwrap();
    let by_folder = GgufModel::open(folder.path(), &limits()).unwrap();
    assert_eq!(by_path, by_folder);
    assert_eq!(by_path.root(), fs::canonicalize(folder.path()).unwrap());
    assert_eq!(by_path.files()[0].relative_path(), "model.gguf");
    assert!(by_path.files()[0].path().ends_with("model.gguf"));
    assert_eq!(by_path.files()[0].header().version(), 3);
    assert_eq!(by_path.metadata().len(), 1);
    assert_eq!(by_path.tensors().count(), 1);
    assert_eq!(by_path.tensor("a").unwrap().shape, [2, 2]);
    assert!(by_path.tensor("b").is_none());
    assert_eq!(by_path.read_f32("a").unwrap(), [2.0; 4]);
    assert_eq!(by_path.read_raw("a").unwrap().len(), 16);
}

/// Any part opens the whole split model, and payloads come from their own part.
#[test]
fn any_part_opens_a_split_model() {
    let files: Vec<_> = (0..3)
        .map(|index| {
            (
                format!("m-{:05}-of-00003.gguf", index + 1),
                part(index, 3, 3).build(),
            )
        })
        .collect();
    let folder = tempfile::tempdir().unwrap();
    for (name, bytes) in &files {
        fs::write(folder.path().join(name), bytes).unwrap();
    }
    let model = GgufModel::open(folder.path(), &limits()).unwrap();
    assert_eq!(model.files().len(), 3);
    assert_eq!(
        model
            .metadata()
            .get("general.architecture")
            .unwrap()
            .as_str(),
        Some("llama")
    );
    for (name, _) in &files {
        assert_eq!(
            GgufModel::open(folder.path().join(name), &limits()).unwrap(),
            model
        );
    }
    for index in 0..3 {
        assert_eq!(
            model.read_f32(&format!("t{index}")).unwrap(),
            [index as f32, 0.5]
        );
    }
    let mut reader = PayloadReader::default();
    let mut bytes = [0; 4];
    let opened = [2, 2, 0, 1].map(|index| {
        let file = &model.files()[index];
        let offset = file.header().tensors()[0].file_offset;
        let opened = reader
            .read(model.root(), &file.identity, offset, &mut bytes)
            .unwrap();
        assert_eq!(f32::from_le_bytes(bytes), index as f32);
        opened
    });
    assert_eq!(
        opened,
        [true, false, true, true],
        "one file stays open between reads"
    );
}

/// The limit for tensors applies to a split model as a whole.
#[test]
fn parts_share_the_limit_for_tensors() {
    let folder = tempfile::tempdir().unwrap();
    for index in 0..3 {
        let path = folder
            .path()
            .join(format!("m-{:05}-of-00003.gguf", index + 1));
        fs::write(path, part(index, 3, 3).build()).unwrap();
    }
    let open = |max_tensors| {
        let limits = ArtifactLimits {
            max_tensors,
            ..limits()
        };
        GgufModel::open(folder.path(), &limits)
    };
    assert!(open(3).is_ok());
    let error = open(2).unwrap_err();
    assert!(
        matches!(
            error,
            CheckpointError::LimitExceeded {
                actual: 3,
                limit: 2,
                ..
            }
        ),
        "{error}"
    );
}

/// Every inconsistency between names, numbers, and parts is refused.
#[test]
fn inconsistent_parts_are_refused() {
    let first = "m-00001-of-00002.gguf";
    let second = "m-00002-of-00002.gguf";
    let good = [part(0, 2, 2), part(1, 2, 2)];
    /// Names and contents of the files in one folder.
    type Files = Vec<(&'static str, Vec<u8>)>;
    let cases: Vec<(Files, &str)> = vec![
        (vec![(first, good[0].build())], "canonicalize"),
        (vec![("renamed.gguf", good[0].build())], "declares 2 parts"),
        (
            vec![(first, single("a", 1.0).build()), (second, good[1].build())],
            "declares no parts",
        ),
        (
            vec![(first, part(1, 2, 2).build()), (second, good[1].build())],
            "`split.no` is 1, but the name implies 0",
        ),
        (
            vec![(first, part(0, 3, 2).build()), (second, good[1].build())],
            "`split.count` is 3, but the name implies 2",
        ),
        (
            vec![
                (first, part(0, 2, 5).build()),
                (second, part(1, 2, 5).build()),
            ],
            "`split.tensors.count` is 5, but the parts contain 2",
        ),
        (
            vec![(first, good[0].build()), (second, part(1, 2, 7).build())],
            "`split.tensors.count` differs from the first part's",
        ),
        (
            vec![
                (first, good[0].build()),
                (second, part(1, 2, 2).u32("llama.block_count", 1).build()),
            ],
            "`llama.block_count` differs from the first part's",
        ),
        (
            vec![
                (first, good[0].build()),
                (second, {
                    let mut later = part(1, 2, 2);
                    later.tensors[0].name = "t0".into();
                    later.build()
                }),
            ],
            "appears in both `m-00001-of-00002.gguf` and `m-00002-of-00002.gguf`",
        ),
        (
            vec![(
                "text.gguf",
                single("a", 1.0).string("split.count", "2").build(),
            )],
            "`split.count` is string",
        ),
    ];
    for (files, expected) in cases {
        let folder = folder(&files);
        let message = refusal(folder.path());
        assert!(message.contains(expected), "{message} / {expected}");
    }
    let many = folder(&[("m-00001-of-99999.gguf", part(0, 9, 2).build())]);
    assert!(refusal(many.path()).contains("shard count/size 99999 exceeds"));
}

/// A folder must contain exactly one model, and a file must be named `.gguf`.
#[test]
fn folders_and_names_are_checked() {
    let bytes = single("a", 1.0).build();
    let two = folder(&[("a.gguf", bytes.clone()), ("b.gguf", bytes.clone())]);
    let message = refusal(two.path());
    assert!(
        message.contains("a.gguf") && message.contains("b.gguf"),
        "{message}"
    );
    let empty = folder(&[("model.bin", bytes.clone())]);
    assert!(refusal(empty.path()).contains("no SafeTensors or GGUF checkpoint"));
    assert!(refusal(&empty.path().join("model.bin")).contains("end in .gguf"));
    assert!(refusal(&empty.path().join("absent.gguf")).contains("inspect GGUF model"));
    let projector = folder(&[("mmproj.gguf", bytes)]);
    assert!(GgufModel::open(projector.path(), &limits()).is_ok());
    let broken = folder(&[("broken.gguf", b"GGUX\x03\0\0\0".to_vec())]);
    let message = refusal(broken.path());
    assert!(
        message.contains("broken.gguf") && message.contains("magic bytes"),
        "{message}"
    );
}

/// Unknown names and undecodable types are reported with their names.
#[test]
fn reading_reports_unknown_tensors_and_types() {
    let builder = GgufBuilder::new().tensor("x", &[256], GgufTensorType::IQ1_S, vec![0; 50]);
    let folder = folder(&[("model.gguf", builder.build())]);
    let model = GgufModel::open(folder.path(), &limits()).unwrap();
    assert_eq!(model.read_raw("x").unwrap().len(), 50);
    let message = model.read_f32("x").unwrap_err().to_string();
    assert!(
        message.contains("tensor `x` is stored as iq1_s"),
        "{message}"
    );
    assert!(message.contains("model.gguf"), "{message}");
    let message = model.read_f32("y").unwrap_err().to_string();
    assert!(message.contains("`y` does not exist"), "{message}");
}

/// A file that changed after its header was read is not used.
#[test]
fn changed_files_are_refused() {
    let folder = folder(&[("model.gguf", single("a", 1.0).build())]);
    let path = folder.path().join("model.gguf");
    let model = GgufModel::open(&path, &limits()).unwrap();
    let mut bytes = fs::read(&path).unwrap();
    bytes.push(0);
    fs::write(&path, &bytes).unwrap();
    let message = model.read_raw("a").unwrap_err().to_string();
    assert!(message.contains("file length is now"), "{message}");
    bytes.pop();
    bytes[4] = 2;
    fs::write(&path, &bytes).unwrap();
    let message = model.read_raw("a").unwrap_err().to_string();
    assert!(message.contains("version or counts differ"), "{message}");
    fs::remove_file(&path).unwrap();
    assert!(model.read_raw("a").is_err());
}

/// Links are followed inside the folder and a cache snapshot, never elsewhere.
#[cfg(unix)]
#[test]
fn links_obey_the_shared_containment_rule() {
    use std::os::unix::fs::symlink;

    let elsewhere = folder(&[("model.gguf", single("a", 1.0).build())]);
    let folder = tempfile::tempdir().unwrap();
    let link = folder.path().join("model.gguf");
    symlink(elsewhere.path().join("model.gguf"), &link).unwrap();
    assert!(refusal(&link).contains("outside repository root"));

    let repository = folder.path().join("models--org--name");
    let snapshot = repository
        .join("snapshots")
        .join("0123456789abcdef0123456789abcdef01234567");
    fs::create_dir_all(&snapshot).unwrap();
    fs::create_dir(repository.join("blobs")).unwrap();
    fs::write(repository.join("blobs/abc"), single("a", 4.0).build()).unwrap();
    symlink("../../blobs/abc", snapshot.join("model.gguf")).unwrap();
    let model = GgufModel::open(snapshot.join("model.gguf"), &limits()).unwrap();
    assert_eq!(model.read_f32("a").unwrap(), [4.0; 4]);
    assert_eq!(model.files()[0].relative_path(), "model.gguf");
    assert!(model.files()[0].path().ends_with("blobs/abc"));
}
