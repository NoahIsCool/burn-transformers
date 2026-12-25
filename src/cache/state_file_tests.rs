//! Container format, strict parsing, and atomic replacement of state files.

use std::io::Cursor;

use burn::tensor::f16;
use proptest::prelude::*;
use safetensors::SafeTensors;

use super::*;

/// State type name of the synthetic files.
const KIND: &str = "test-state";
/// Model identity of the synthetic files.
const MODEL: &str = "model@revision";

/// Geometry and lengths of the synthetic state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TestState {
    /// Arbitrary geometry.
    rows: usize,
    /// Arbitrary nested geometry.
    windows: Vec<Option<usize>>,
}

/// Returns the state that every synthetic file describes.
fn state() -> TestState {
    TestState {
        rows: 2,
        windows: vec![None, Some(4)],
    }
}

/// Two tensors whose plan order is not their file order.
fn tensors() -> Vec<StoredTensor> {
    vec![
        StoredTensor::new("narrow".into(), DType::F16, vec![3]),
        StoredTensor::new("wide".into(), DType::F32, vec![2, 2]),
    ]
}

/// Contents of [`tensors`].
fn contents(index: usize) -> TensorData {
    match index {
        0 => TensorData::from([1.0, -2.0, 0.5].map(f16::from_f32)),
        _ => TensorData::from([[1.5_f32, 2.5], [3.5, -4.5]]),
    }
}

/// Serializes the synthetic state under any description.
fn written(kind: &'static str, identity: &str, tensors: &[StoredTensor]) -> Vec<u8> {
    let mut bytes = Vec::new();
    write_state_file(&mut bytes, kind, identity, &state(), tensors, |index| {
        Ok(contents(index))
    })
    .expect("write");
    bytes
}

/// Opens bytes as the synthetic state.
fn open(bytes: &[u8]) -> StateFileResult<StateFile<Cursor<&[u8]>>> {
    StateFile::open(Cursor::new(bytes), KIND, MODEL, 1 << 16)
}

/// Opens bytes and requires the synthetic state's description and tensors.
fn load(bytes: &[u8]) -> StateFileResult<Vec<TensorData>> {
    let mut file = open(bytes)?;
    require_equal_geometry(&state(), &file.description::<TestState>()?)?;
    file.expect_exactly(&tensors())?;
    tensors().iter().map(|tensor| file.read(tensor)).collect()
}

/// Rebuilds a file with an edited header; the length prefix follows the edit.
fn with_header(bytes: &[u8], edit: impl FnOnce(String) -> String) -> Vec<u8> {
    let length = u64::from_le_bytes(bytes[..8].try_into().expect("prefix")) as usize;
    let header = String::from_utf8(bytes[8..8 + length].to_vec()).expect("JSON header");
    let header = edit(header);
    let mut edited = (header.len() as u64).to_le_bytes().to_vec();
    edited.extend(header.as_bytes());
    edited.extend(&bytes[8 + length..]);
    edited
}

/// Requires a rejection whose message contains `reason`.
fn rejected(bytes: &[u8], reason: &str) {
    let message = load(bytes).expect_err(reason).to_string();
    assert!(message.contains(reason), "{message}");
}

/// The written bytes are a plain SafeTensors file with aligned tensors, and read back exactly.
#[test]
fn files_are_safetensors_and_round_trip() {
    let bytes = written(KIND, MODEL, &tensors());
    assert_eq!(load(&bytes).expect("load"), [contents(0), contents(1)]);

    // The reference implementation agrees on names, types, and bytes.
    let official = SafeTensors::deserialize(&bytes).expect("valid SafeTensors");
    let wide = official.tensor("wide").expect("tensor");
    assert_eq!(
        (wide.dtype(), wide.shape()),
        (Dtype::F32, [2, 2].as_slice())
    );
    assert_eq!(wide.data()[..4], 1.5_f32.to_le_bytes());
    let narrow = official.tensor("narrow").expect("tensor");
    assert_eq!(narrow.data(), [0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38]);
    let (header, metadata) = SafeTensors::read_metadata(&bytes).expect("header");
    assert_eq!(header % 8, 0);
    assert_eq!(metadata.info("wide").expect("tensor").data_offsets, (0, 16));
    assert_eq!(
        metadata.info("narrow").expect("tensor").data_offsets,
        (16, 22)
    );

    // The same state always gives the same bytes.
    assert_eq!(bytes, written(KIND, MODEL, &tensors()));
}

/// Every proper prefix, and every extension, is rejected.
#[test]
fn incomplete_and_overlong_files_are_rejected() {
    let bytes = written(KIND, MODEL, &tensors());
    for length in 0..bytes.len() {
        let error = load(&bytes[..length]).expect_err("truncated file");
        assert!(matches!(error, StateFileError::Malformed { .. }), "{error}");
    }
    let mut longer = bytes.clone();
    longer.push(0);
    rejected(&longer, "follow it");
}

/// A header length beyond the file or the receiving state's limit is never allocated.
#[test]
fn oversized_headers_are_rejected_before_they_are_read() {
    let mut bytes = written(KIND, MODEL, &tensors());
    let length = u64::from_le_bytes(bytes[..8].try_into().expect("prefix"));
    let limited = StateFile::open(Cursor::new(&bytes), KIND, MODEL, length - 1);
    assert!(limited.expect_err("limit").to_string().contains("limit of"));
    assert!(StateFile::open(Cursor::new(&bytes), KIND, MODEL, length).is_ok());
    bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    rejected(&bytes, "exceeds");
    // The bound leaves room for the largest plausible states and stops at the format's own limit.
    assert!(header_limit(0, 1, 1) >= 1 << 16);
    assert!(header_limit(100_000, 1_000, 4) > 100_000 * 256);
    assert_eq!(
        header_limit(usize::MAX, usize::MAX, usize::MAX),
        100_000_000
    );
}

/// Version, identity, and kind are compared in this order, each with its own error.
#[test]
fn foreign_descriptions_are_rejected_by_name() {
    let bytes = written(KIND, MODEL, &tensors());
    // A newer version may have fields that this one does not know.
    let newer = with_header(&bytes, |header| {
        header.replace(
            r#"{\"version\":1,"#,
            r#"{\"version\":2,\"compression\":\"none\","#,
        )
    });
    assert!(matches!(
        load(&newer),
        Err(StateFileError::Version {
            found: 2,
            supported: 1,
        })
    ));
    let unknown = with_header(&bytes, |header| {
        header.replace(r#"{\"version\":1,"#, r#"{\"version\":1,\"extra\":0,"#)
    });
    rejected(&unknown, "unknown field `extra`");
    let negative = with_header(&bytes, |header| {
        header.replace(r#"\"rows\":2"#, r#"\"rows\":-2"#)
    });
    rejected(&negative, "invalid state");
    let other = written(KIND, "model@another", &tensors());
    let error = load(&other).expect_err("identity");
    assert!(matches!(error, StateFileError::Identity { .. }));
    assert_eq!(
        error.to_string(),
        r#"the decode-state file belongs to model "model@another", not to "model@revision""#
    );
    let long = written(KIND, &"x".repeat(1024), &tensors());
    assert!(load(&long).expect_err("identity").to_string().len() < 400);
    rejected(
        &written("other-state", MODEL, &tensors()),
        r#"kind is "other-state" in the file and "test-state" in the state"#,
    );
    let plain = with_header(&bytes, |header| header.replace(DESCRIPTION_KEY, "format"));
    rejected(&plain, "this is not a decode-state file");
    let array = with_header(&bytes, |header| format!("[{header}]"));
    rejected(&array, "not a JSON object");
}

/// The file must hold exactly the tensors that its description implies.
#[test]
fn unexpected_tensors_are_rejected_by_name() {
    let bytes = written(KIND, MODEL, &tensors());
    let edit = |from: &str, to: &str| {
        with_header(&bytes, |header| {
            assert!(header.contains(from), "{header}");
            header.replace(from, to)
        })
    };
    rejected(&edit(r#""narrow""#, r#""other""#), "`narrow` is missing");
    rejected(
        &edit("[3]", "[1,3]"),
        "`narrow` is F16 [1, 3] instead of F16 [3]",
    );
    rejected(&edit(r#""F16""#, r#""I16""#), "`narrow` is I16");
    rejected(&edit("[3]", "[4]"), "invalid header");
    rejected(&edit("[16,22]", "[15,21]"), "invalid header");
    let mut more = tensors();
    more.push(StoredTensor::new("extra".into(), DType::F32, vec![2, 2]));
    rejected(
        &written(KIND, MODEL, &more),
        "3 tensors, but its description needs 2",
    );
}

/// Identities must be present and short enough to store.
#[test]
fn identities_have_a_length() {
    for identity in [String::new(), "x".repeat(1025)] {
        let mut bytes = Vec::new();
        let write = write_state_file(&mut bytes, KIND, &identity, &state(), &[], |_| {
            Ok(contents(0))
        });
        assert!(matches!(write, Err(StateFileError::InvalidIdentity { .. })));
        assert!(bytes.is_empty());
        let valid = written(KIND, MODEL, &[]);
        let read = StateFile::open(Cursor::new(valid), KIND, &identity, 1 << 16);
        assert!(matches!(read, Err(StateFileError::InvalidIdentity { .. })));
    }
}

/// Every dtype of a cache or a history is stored under its own name.
#[test]
fn dtypes_keep_their_names() {
    for (dtype, stored) in [
        (DType::F64, Dtype::F64),
        (DType::F32, Dtype::F32),
        (DType::F16, Dtype::F16),
        (DType::BF16, Dtype::BF16),
        (DType::I64, Dtype::I64),
        (DType::I32, Dtype::I32),
    ] {
        assert_eq!(stored_dtype(dtype).unwrap(), stored);
        assert_eq!(8 * dtype.size(), stored.bitsize(), "{dtype:?}");
    }
}

/// Only dtypes with a SafeTensors equivalent are stored, and data must match its plan.
#[test]
fn unplanned_data_is_never_written() {
    let write = |dtype, shape: &[usize]| {
        let planned = [StoredTensor::new("tensor".into(), dtype, shape.to_vec())];
        write_state_file(Vec::new(), KIND, MODEL, &state(), &planned, |_| {
            Ok(contents(1))
        })
    };
    assert!(write(DType::F32, &[2, 2]).is_ok());
    for (dtype, shape) in [(DType::F32, [4, 1]), (DType::I32, [2, 2])] {
        assert!(matches!(
            write(dtype, &shape),
            Err(StateFileError::Device { .. })
        ));
    }
    assert!(matches!(
        write(DType::Flex32, &[2, 2]),
        Err(StateFileError::UnsupportedDType {
            dtype: DType::Flex32
        })
    ));
    assert!(matches!(
        write(DType::F32, &[usize::MAX, 2]),
        Err(StateFileError::Malformed { .. })
    ));
}

/// The first differing field is reported with its path and both values.
#[test]
fn geometry_differences_are_named() {
    let difference = |found: TestState| {
        require_equal_geometry(&state(), &found)
            .expect_err("different geometry")
            .to_string()
    };
    assert!(require_equal_geometry(&state(), &state()).is_ok());
    assert!(
        difference(TestState { rows: 3, ..state() })
            .contains("rows is 3 in the file and 2 in the state")
    );
    let windows = |windows| TestState { windows, ..state() };
    assert!(
        difference(windows(vec![None, None]))
            .contains("windows[1] is null in the file and 4 in the state")
    );
    assert!(
        difference(windows(vec![None]))
            .contains("the length of windows is 1 in the file and 2 in the state")
    );
    let absent = first_difference("", &serde_json::json!({}), &serde_json::json!({"a": 1}));
    assert_eq!(absent, Some(("a".into(), "absent".into(), "1".into())));
}

/// Big-endian hosts reverse every element, whatever its width.
#[test]
fn elements_are_reversed_one_by_one() {
    let mut bytes = [1, 2, 3, 4, 5, 6, 7, 8];
    reverse_elements(&mut bytes, 2);
    assert_eq!(bytes, [2, 1, 4, 3, 6, 5, 8, 7]);
    reverse_elements(&mut bytes, 8);
    assert_eq!(bytes, [7, 8, 5, 6, 3, 4, 1, 2]);
}

/// A failed save leaves the old file, and no save leaves an unfinished one behind.
#[test]
fn saving_replaces_the_file_only_when_complete() {
    let directory = tempfile::tempdir().expect("directory");
    let path = directory.path().join("state.safetensors");
    let names = || {
        fs::read_dir(directory.path())
            .expect("directory")
            .map(|entry| entry.expect("entry").file_name())
            .collect::<Vec<_>>()
    };
    save_atomically(&path, |writer| {
        writer.write_all(b"first").map_err(io_error("write"))
    })
    .expect("save");
    let failed = save_atomically(&path, |writer| {
        writer.write_all(b"second").map_err(io_error("write"))?;
        Err(StateFileError::malformed("interrupted"))
    })
    .expect_err("failed save");
    assert_eq!(fs::read(&path).expect("old file"), b"first");
    assert_eq!(names(), ["state.safetensors"]);
    assert!(failed.to_string().starts_with(&path.display().to_string()));
    assert!(matches!(
        failed.without_path(),
        StateFileError::Malformed { .. }
    ));
    save_atomically(&path, |writer| {
        writer.write_all(b"third").map_err(io_error("write"))
    })
    .expect("replace");
    assert_eq!(fs::read(&path).expect("new file"), b"third");
    assert_eq!(names(), ["state.safetensors"]);

    for path in [
        directory.path().join("missing").join("state"),
        PathBuf::from("/"),
    ] {
        let error = save_atomically(&path, |_| Ok(())).expect_err("unusable path");
        assert!(matches!(error.without_path(), StateFileError::Io { .. }));
    }
    let missing = load_from_path(&directory.path().join("none"), |_| Ok(()));
    assert!(matches!(
        missing.expect_err("missing file").without_path(),
        StateFileError::Io { .. }
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// Damaged bytes are either rejected or still describe the same tensors; nothing panics.
    #[test]
    fn damaged_files_never_panic(
        edits in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..4),
        length in any::<prop::sample::Index>(),
        cut in any::<bool>(),
    ) {
        let mut bytes = written(KIND, MODEL, &tensors());
        for (position, value) in edits {
            let position = position.index(bytes.len());
            bytes[position] = value;
        }
        if cut {
            bytes.truncate(length.index(bytes.len()));
        }
        if let Ok(loaded) = load(&bytes) {
            prop_assert_eq!(loaded[0].shape.as_slice(), &[3]);
            prop_assert_eq!(loaded[1].shape.as_slice(), &[2, 2]);
        }
    }
}
