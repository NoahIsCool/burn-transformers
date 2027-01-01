//! Where discovery finds the block size of FP8 matrices, and which statements it refuses.

use std::fs;

use proptest::prelude::*;
use tempfile::TempDir;

use super::*;
use crate::checkpoint::{ArtifactSelection, CheckpointManifest, LoadOptions};

/// A tensor inventory with one tensor of the given dtype.
fn inventory(dtype: TensorDType) -> BTreeMap<String, TensorInventory> {
    let tensor = TensorInventory {
        name: "x".into(),
        shard: "model.safetensors".into(),
        shape: vec![2, 2],
        dtype,
        data_offsets: [0, 4],
        byte_len: 4,
    };
    BTreeMap::from([("x".into(), tensor)])
}

/// Writes `config` to `file` below the root, creating its folder.
fn write_config(root: &TempDir, file: &str, config: &str) {
    let path = root.path().join(file);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, config).unwrap();
}

/// The block size of a checkpoint with FP8 matrices whose root holds `config`.
fn read_config(config: &str) -> Result<Fp8BlockSize> {
    let root = TempDir::new().unwrap();
    write_config(&root, "config.json", config);
    fp8_block_size(
        &root.path().canonicalize().unwrap(),
        "model.safetensors",
        &inventory(TensorDType::F8_E4M3),
    )
    .map(|size| size.expect("the checkpoint stores an FP8 matrix"))
}

/// A configuration whose quantization settings contain `weight_block_size: value`.
fn stating(value: &str) -> String {
    format!(r#"{{"quantization_config":{{"quant_method":"fp8","weight_block_size":{value}}}}}"#)
}

/// The published settings and their variants are read, with the file that states them.
#[test]
fn stated_sizes_are_recorded_with_their_file() {
    // The settings of DeepSeek-V3.
    let published = r#"{"model_type":"deepseek_v3","quantization_config":{"activation_scheme":
        "dynamic","fmt":"e4m3","granularity":"block","quant_method":"fp8","weight_block_size":
        [128,128]},"rope_theta":10000}"#;
    for (config, size) in [
        (published.to_owned(), Some([128, 128])),
        (stating("[64,32]"), Some([64, 32])),
        (stating("[1,1]"), Some([1, 1])),
        (stating("[18446744073709551615, 1]"), Some([u64::MAX, 1])),
        (stating("null"), None),
    ] {
        assert_eq!(
            read_config(&config).unwrap(),
            Fp8BlockSize {
                size,
                declared_in: Some("config.json".into()),
            },
            "{config}"
        );
    }
}

/// Without the setting the blocks are 128 by 128, and the record names no file.
#[test]
fn absent_settings_mean_the_usual_size() {
    let usual = Fp8BlockSize {
        size: Some([128, 128]),
        declared_in: None,
    };
    for config in [
        "{}",
        r#"{"quantization_config":null}"#,
        r#"{"quantization_config":{}}"#,
        r#"{"quantization_config":{"quant_method":"fp8"}}"#,
        r#"{"text_config":null}"#,
        r#"{"text_config":{"quantization_config":null}}"#,
        r#"{"text_config":{"quantization_config":{"quant_method":"fp8"}}}"#,
        // The setting counts only where Transformers reads it.
        r#"{"weight_block_size":[2,2]}"#,
        r#"{"text_config":{"weight_block_size":[2,2]}}"#,
        r#"{"vision_config":{"quantization_config":{"weight_block_size":[2,2]}}}"#,
        // Another setting may be repeated or use the literal that is not JSON.
        r#"{"time_step_limit":[0.0,Infinity],"a":1,"a":2}"#,
    ] {
        assert_eq!(read_config(config).unwrap(), usual, "{config}");
    }
    let root = TempDir::new().unwrap();
    let found = fp8_block_size(
        &root.path().canonicalize().unwrap(),
        "model.safetensors",
        &inventory(TensorDType::F8_E4M3),
    );
    assert_eq!(found.unwrap(), Some(usual));
}

/// A configuration whose `text_config` states `text`, and that may state `whole` itself.
fn nested(whole: Option<&str>, text: &str) -> String {
    let text = stating(text);
    match whole {
        Some(whole) => format!(r#"{{"text_config":{text},{}"#, &stating(whole)[1..]),
        None => format!(r#"{{"text_config":{text}}}"#),
    }
}

/// The language model of a multimodal model can state the size, too.
#[test]
fn text_configurations_state_the_size_as_well() {
    for (whole, text, size) in [
        (None, "[64,32]", Some([64, 32])),
        (None, "null", None),
        (Some("[64,32]"), "[64,32]", Some([64, 32])),
        (Some("null"), "null", None),
    ] {
        let config = nested(whole, text);
        assert_eq!(
            read_config(&config).unwrap(),
            Fp8BlockSize {
                size,
                declared_in: Some("config.json".into()),
            },
            "{config}"
        );
    }
    // Settings at the top level that do not mention the size leave it to the language model.
    let config = r#"{"quantization_config":{"quant_method":"fp8"},"text_config":
        {"quantization_config":{"weight_block_size":[2,3]}}}"#;
    assert_eq!(read_config(config).unwrap().size, Some([2, 3]));
}

/// Two places that contradict each other are refused, whichever is right.
#[test]
fn contradicting_sizes_are_refused() {
    for (whole, text, message) in [
        (
            "[128,128]",
            "[128,64]",
            "`quantization_config.weight_block_size` states blocks of 128 x 128, but \
             `text_config.quantization_config.weight_block_size` states blocks of 128 x 64",
        ),
        (
            "null",
            "[2,2]",
            "`quantization_config.weight_block_size` states one scale for each matrix, but \
             `text_config.quantization_config.weight_block_size` states blocks of 2 x 2",
        ),
        (
            "[2,2]",
            "null",
            "`quantization_config.weight_block_size` states blocks of 2 x 2, but \
             `text_config.quantization_config.weight_block_size` states one scale for each matrix",
        ),
    ] {
        let error = read_config(&nested(Some(whole), text)).unwrap_err();
        assert!(error.to_string().ends_with(message), "{error}");
    }
}

/// Every other value is an error that names the setting, the file, and the value.
#[test]
fn malformed_sizes_are_refused_by_name() {
    for value in [
        "128",
        "[]",
        "[128]",
        "[128,128,128]",
        "[0,128]",
        "[128,0]",
        "[-128,128]",
        "[128.0,128]",
        "[128,1e2]",
        r#"["128","128"]"#,
        "[null,null]",
        "true",
        "{}",
        r#""128x128""#,
        "[18446744073709551616,1]",
    ] {
        let error = read_config(&stating(value)).unwrap_err();
        let CheckpointError::InvalidJson {
            kind,
            path,
            message,
        } = &error
        else {
            panic!("{value}: {error}");
        };
        assert_eq!(*kind, "model configuration");
        assert!(path.ends_with("config.json"));
        assert!(
            message.starts_with(
                "`quantization_config.weight_block_size` must be null or two positive integers, \
                 found "
            ),
            "{value}: {message}"
        );
    }
    // The setting inside `text_config` obeys the same rules, whatever the other one says.
    for whole in [None, Some("[2,2]")] {
        let error = read_config(&nested(whole, "[2]")).unwrap_err().to_string();
        let message = "`text_config.quantization_config.weight_block_size` must be null or two \
                       positive integers, found [2]";
        assert!(error.ends_with(message), "{error}");
    }
    // A long value is cut, also between characters of several bytes.
    let long = format!("\"{}\"", "ä".repeat(10_000));
    let message = read_config(&stating(&long)).unwrap_err().to_string();
    assert!(message.ends_with('ä') && message.chars().count() < 400);
}

/// A file that is no JSON object of settings, or that states a setting twice, is refused.
#[test]
fn malformed_configurations_are_refused() {
    for (config, expected) in [
        ("", "EOF while parsing"),
        (
            "[]",
            "invalid type: sequence, expected an object of settings",
        ),
        ("null", "invalid type: null"),
        (r#"{"quantization_config":[]}"#, "invalid type: sequence"),
        (
            r#"{"quantization_config":[[128,128]]}"#,
            "invalid type: sequence",
        ),
        (r#"{"quantization_config":"fp8"}"#, "invalid type"),
        (r#"{"text_config":[]}"#, "invalid type: sequence"),
        (
            r#"{"text_config":{"quantization_config":[[128,128]]}}"#,
            "invalid type: sequence",
        ),
        (r#"{"quantization_config":{}"#, "EOF while parsing"),
        (r#"{} {}"#, "trailing characters"),
    ] {
        let error = read_config(config).unwrap_err().to_string();
        assert!(
            error.contains("model configuration") && error.contains(expected),
            "{config}: {error}"
        );
    }
    for (config, repeated) in [
        (
            r#"{"quantization_config":{},"quantization_config":{}}"#,
            "quantization_config",
        ),
        (
            r#"{"quantization_config":{"weight_block_size":null,"weight_block_size":[2,2]}}"#,
            "weight_block_size",
        ),
        (r#"{"text_config":{},"text_config":{}}"#, "text_config"),
        (
            r#"{"text_config":{"quantization_config":{},"quantization_config":{}}}"#,
            "quantization_config",
        ),
    ] {
        let error = read_config(config).unwrap_err();
        assert!(
            matches!(&error, CheckpointError::DuplicateJsonKey { key, .. } if key == repeated),
            "{config}: {error}"
        );
    }
    let root = TempDir::new().unwrap();
    fs::write(root.path().join("config.json"), b"{\"a\":\"\xff\"}").unwrap();
    let error = fp8_block_size(
        &root.path().canonicalize().unwrap(),
        "model.safetensors",
        &inventory(TensorDType::F8_E4M3),
    );
    assert!(error.unwrap_err().to_string().contains("invalid utf-8"));
}

/// The file beside the artifact wins, and the root's file counts only without one.
#[test]
fn the_nearest_configuration_decides() {
    let root = TempDir::new().unwrap();
    let canonical = root.path().canonicalize().unwrap();
    let tensors = inventory(TensorDType::F8_E4M3);
    let find = |artifact: &str| {
        fp8_block_size(&canonical, artifact, &tensors)
            .unwrap()
            .unwrap()
    };
    write_config(&root, "config.json", &stating("[4,4]"));
    assert_eq!(find("text/deep/model.safetensors").size, Some([4, 4]));
    assert_eq!(
        find("text/deep/model.safetensors").declared_in.as_deref(),
        Some("config.json")
    );
    write_config(&root, "text/config.json", &stating("[2,3]"));
    // Only the artifact's own folder and the root are searched, not the folders between.
    assert_eq!(find("text/deep/model.safetensors").size, Some([4, 4]));
    let nearest = find("text/model.safetensors.index.json");
    assert_eq!(nearest.size, Some([2, 3]));
    assert_eq!(nearest.declared_in.as_deref(), Some("text/config.json"));
    // A file without the setting still decides: the root's file describes another model.
    write_config(&root, "text/config.json", "{}");
    let nearest = find("text/model.safetensors.index.json");
    assert_eq!(
        (nearest.size, nearest.declared_in),
        (Some([128, 128]), None)
    );
}

/// Checkpoints without FP8 matrices do not depend on the file, whatever it contains.
#[test]
fn other_checkpoints_do_not_read_the_configuration() {
    let root = TempDir::new().unwrap();
    write_config(&root, "config.json", "no JSON");
    let canonical = root.path().canonicalize().unwrap();
    for dtype in [
        TensorDType::BF16,
        TensorDType::U8,
        TensorDType::F8_E5M2,
        TensorDType::F8_E8M0,
    ] {
        let found = fp8_block_size(&canonical, "model.safetensors", &inventory(dtype));
        assert_eq!(found.unwrap(), None);
    }
    assert_eq!(
        fp8_block_size(&canonical, "model.safetensors", &BTreeMap::new()).unwrap(),
        None
    );
}

/// The file obeys the rules for untrusted files: size limit, regular type, containment.
#[test]
fn the_configuration_is_read_like_other_untrusted_files() {
    let root = TempDir::new().unwrap();
    let canonical = root.path().canonicalize().unwrap();
    let tensors = inventory(TensorDType::F8_E4M3);
    let read = || fp8_block_size(&canonical, "model.safetensors", &tensors);

    let file = fs::File::create(root.path().join("config.json")).unwrap();
    file.set_len(MAX_CONFIG_BYTES + 1).unwrap();
    assert!(matches!(
        read(),
        Err(CheckpointError::LimitExceeded {
            kind: "model configuration byte",
            limit: MAX_CONFIG_BYTES,
            ..
        })
    ));
    fs::remove_file(root.path().join("config.json")).unwrap();
    fs::create_dir(root.path().join("config.json")).unwrap();
    assert!(matches!(
        read(),
        Err(CheckpointError::UnsafeRelativePath { .. })
    ));
    fs::remove_dir(root.path().join("config.json")).unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let outside = TempDir::new().unwrap();
        write_config(&outside, "config.json", &stating("[2,2]"));
        let link = root.path().join("config.json");
        symlink(outside.path().join("config.json"), &link).unwrap();
        assert!(matches!(
            read(),
            Err(CheckpointError::PathEscapesRoot { .. })
        ));
        // A link that leads nowhere is an absent file.
        fs::remove_file(&link).unwrap();
        symlink(root.path().join("missing"), &link).unwrap();
        assert_eq!(read().unwrap().unwrap().declared_in, None);
    }
}

/// Discovery records the size for one file and for an index, and nothing without FP8.
#[test]
fn discovery_records_the_block_size() {
    let header = |dtype: &str| {
        let header = format!(r#"{{"x":{{"dtype":"{dtype}","shape":[2,2],"data_offsets":[0,4]}}}}"#);
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend([0; 4]);
        bytes
    };
    let root = TempDir::new().unwrap();
    write_config(&root, "config.json", &stating("[2,1]"));
    write_config(&root, "part/config.json", &stating("null"));
    fs::write(root.path().join("model.safetensors"), header("F8_E4M3")).unwrap();
    fs::write(root.path().join("plain.safetensors"), header("U8")).unwrap();
    fs::write(root.path().join("part/a.safetensors"), header("F8_E4M3")).unwrap();
    fs::write(
        root.path().join("part/model.safetensors.index.json"),
        r#"{"weight_map":{"x":"a.safetensors"}}"#,
    )
    .unwrap();
    let discover = |artifact| {
        let options = LoadOptions {
            artifact,
            ..LoadOptions::default()
        };
        CheckpointManifest::discover(root.path(), &options)
            .unwrap()
            .fp8_block_size
    };
    let single = |file: &str| ArtifactSelection::Single(file.into());
    let stated = |size, file: &str| {
        Some(Fp8BlockSize {
            size,
            declared_in: Some(file.into()),
        })
    };
    assert_eq!(
        discover(single("model.safetensors")),
        stated(Some([2, 1]), "config.json")
    );
    assert_eq!(discover(single("plain.safetensors")), None);
    assert_eq!(
        discover(ArtifactSelection::Index(
            "part/model.safetensors.index.json".into()
        )),
        stated(None, "part/config.json")
    );
}

/// The description tells which blocks are meant and who says so.
#[test]
fn descriptions_name_the_size_and_its_origin() {
    let describe = |size, declared_in: Option<&str>| {
        Fp8BlockSize {
            size,
            declared_in: declared_in.map(Into::into),
        }
        .to_string()
    };
    assert_eq!(
        describe(Some([128, 64]), Some("a/config.json")),
        "blocks of 128 x 64, stated by `a/config.json`"
    );
    assert_eq!(
        describe(None, Some("config.json")),
        "one scale for each matrix, stated by `config.json`"
    );
    assert_eq!(
        describe(Some([128, 128]), None),
        "blocks of 128 x 128, assumed because no config.json states \
         quantization_config.weight_block_size"
    );
}

proptest! {
    /// Exactly `null` and pairs of positive integers are sizes.
    #[test]
    fn sizes_are_pairs_of_positive_integers(
        numbers in proptest::collection::vec(prop_oneof![0_i128..4, any::<u64>().prop_map(i128::from), -3_i128..0], 0..4),
    ) {
        let text = format!("{numbers:?}");
        let value: Value = serde_json::from_str(&text).unwrap();
        let expected = match numbers.as_slice() {
            &[rows, columns] if rows > 0 && columns > 0 => {
                Some(Some([rows as u64, columns as u64]))
            }
            _ => None,
        };
        prop_assert_eq!(block_size(&value), expected);
    }
}
