//! Every loader accepts the tensors of published files.
//!
//! That takes no weights: [`install`](super::weights::install) checks all
//! names, shapes, and dtypes before it reads the first number. The fixture
//! `tests/fixtures/published_dictionary_weights.json` holds what the files
//! contain besides numbers, and the tests rebuild each file around it. A
//! rebuilt file has the published length, up to 19 GB, but takes hardly any
//! space, because file systems do not store the hole where the numbers were.
//! Windows would reserve the space, so these tests are for Unix.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Seek, SeekFrom, Write},
};

use serde_json::json;

use super::{
    test_support::{Folder, PublishedConfig, defaults, device, only_check, published_configs},
    *,
};
use crate::dictionary::test_support::Cpu;

/// The fixture.
#[derive(serde::Deserialize)]
struct Inventories {
    /// SafeTensors files that belong to a published configuration.
    folders: Vec<PublishedFolder>,
    /// NumPy archives.
    archives: Vec<PublishedArchive>,
}

/// Dtype and shape by tensor name.
type Tensors = BTreeMap<String, (String, Vec<u64>)>;

/// The files that one configuration describes.
#[derive(serde::Deserialize)]
struct PublishedFolder {
    /// Publisher's format, as in the fixture of configurations.
    format: String,
    /// Repository on the Hugging Face Hub.
    repository: String,
    /// Path of the configuration in the repository.
    config: String,
    /// Part of the reason for which these files must be refused.
    refused: Option<String>,
    /// Tensors of every file, by the file's path below the configuration's folder.
    files: BTreeMap<String, Tensors>,
}

/// An archive without its numbers.
#[derive(serde::Deserialize)]
struct PublishedArchive {
    /// Repository on the Hugging Face Hub.
    repository: String,
    /// Path of the archive in the repository.
    path: String,
    /// Length in bytes.
    size: u64,
    /// Offsets and hexadecimal digits of everything but the numbers.
    pieces: Vec<(u64, String)>,
}

/// Reads the fixture.
fn inventories() -> Inventories {
    let fixture = include_str!("../../../tests/fixtures/published_dictionary_weights.json");
    serde_json::from_str(fixture).unwrap()
}

/// Creates a file of `size` bytes with a hole wherever no piece is written.
fn write_sparse(path: &Path, size: u64, pieces: &[(u64, Vec<u8>)]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut file = File::create(path).unwrap();
    file.set_len(size).unwrap();
    for (offset, bytes) in pieces {
        file.seek(SeekFrom::Start(*offset)).unwrap();
        file.write_all(bytes).unwrap();
    }
}

/// Header and total length of a SafeTensors file with these tensors.
fn safetensors_header(tensors: &Tensors) -> (Vec<u8>, u64) {
    let mut end = 0;
    let header: Map<_, _> = tensors
        .iter()
        .map(|(name, (dtype, shape))| {
            let width = match dtype.as_str() {
                "F32" => 4,
                "BF16" => 2,
                other => panic!("the fixture has no width for {other}"),
            };
            let start = end;
            end += width * shape.iter().product::<u64>();
            let tensor = json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]});
            (name.clone(), tensor)
        })
        .collect();
    let mut header = Value::Object(header).to_string();
    header.extend(std::iter::repeat_n(' ', header.len().wrapping_neg() % 8));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.bytes());
    let size = bytes.len() as u64 + end;
    (bytes, size)
}

/// Checks a rebuilt folder with the loader of its format.
fn check(published: &PublishedFolder, config: &PublishedConfig, folder: &Path) -> Result<()> {
    let (format, summary) = (published.format.as_str(), &config.expected);
    let kind = if summary.contains("skip") {
        DictionaryKind::Transcoder
    } else {
        DictionaryKind::Autoencoder
    };
    // What a user has to add, because the files leave it open.
    let options = DictionaryLoadOptions {
        input_scale: summary.contains("scaled by a constant").then_some(1.0),
        center_channels: (format == "saelens").then_some(false),
        kind: (format == "sparsify").then_some(kind),
        ..defaults()
    };
    let device = device();
    let across_layers = summary.to_lowercase().starts_with("cross");
    match format {
        "saelens" => only_check(|| saelens::<Cpu>(folder, &options, &device)),
        "sparsify" => only_check(|| sparsify::<Cpu>(folder, &options, &device)),
        "llama-scope" => only_check(|| llama_scope::<Cpu>(folder, &options, &device)),
        "gemma-scope-2" if across_layers => {
            only_check(|| gemma_scope_2_cross_layer::<Cpu>(folder, &options, &device))
        }
        "gemma-scope-2" => only_check(|| gemma_scope_2::<Cpu>(folder, &options, &device)),
        "circuit-tracer" if across_layers => {
            only_check(|| circuit_tracer_cross_layer::<Cpu>(folder, &options, &device))
        }
        "circuit-tracer" => published.files.keys().try_for_each(|file| {
            let layer = file.strip_prefix("layer_").unwrap();
            let layer = layer.strip_suffix(".safetensors").unwrap();
            let layer = layer.parse().unwrap();
            only_check(|| circuit_tracer::<Cpu>(folder, layer, &options, &device))
        }),
        other => panic!("no loader for the format `{other}`"),
    }
}

/// Names, shapes, and dtypes of published SafeTensors files are those that their configurations
/// announce, except for one file, which its loader refuses for its names.
#[test]
fn published_safetensors_files_pass_every_check() {
    let configs = published_configs();
    let Inventories { folders, .. } = inventories();
    assert!(!folders.is_empty());
    for published in &folders {
        let config = configs
            .iter()
            .find(|config| {
                (&config.repository, &config.path) == (&published.repository, &published.config)
            })
            .unwrap();
        let name = format!("{}/{}", config.repository, config.path);
        // In some formats the names of the folders have a meaning.
        let (folder, file) = name.rsplit_once('/').unwrap();
        let folder = Folder::new(folder);
        folder.write(file, config.contents());
        for (file, tensors) in &published.files {
            let (header, size) = safetensors_header(tensors);
            write_sparse(&folder.path().join(file), size, &[(0, header)]);
        }
        let outcome = check(published, config, folder.path());
        match (&published.refused, outcome) {
            (None, Ok(())) => {}
            (Some(reason), Err(error)) => {
                assert!(error.to_string().contains(reason), "{name}: {error}");
            }
            (_, outcome) => panic!("{name}: {outcome:?}"),
        }
    }
}

/// The bytes of published NumPy archives around their numbers are read, also those of archives
/// with more than 4 GiB, which need 64-bit offsets.
#[test]
fn published_archives_pass_every_check() {
    let Inventories { archives, .. } = inventories();
    assert!(archives.iter().any(|archive| archive.size > 1 << 32));
    for archive in archives {
        let pieces: Vec<_> = archive
            .pieces
            .iter()
            .map(|(offset, digits)| {
                let digits = digits.as_bytes().chunks(2);
                let bytes = digits.map(|pair| {
                    u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap()
                });
                (*offset, bytes.collect())
            })
            .collect();
        // The path below the repository's name says what the archive contains.
        let name = format!("{}/{}", archive.repository, archive.path);
        let folder = Folder::new("hub");
        let path = folder.path().join(&name);
        write_sparse(&path, archive.size, &pieces);
        let outcome = only_check(|| dictionary::<Cpu>(&path, &defaults(), &device()));
        assert!(outcome.is_ok(), "{name}: {outcome:?}");
    }
}
