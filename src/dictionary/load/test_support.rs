//! Dictionary files in the publishers' layouts, written by the tests.
//!
//! The archives follow the ZIP specification and the choices of Python's
//! `zipfile`, which `numpy.savez` uses. Real files written by NumPy and by the
//! SafeTensors library for Python are covered by the golden fixtures in
//! `tests/fixtures/sparse_dictionaries.json`.

use std::{
    cell::Cell,
    io::Write,
    path::{Path, PathBuf},
};

use burn::tensor::{DType, Tensor, bf16, f16};
use flate2::{Compression, Crc, write::DeflateEncoder};
use safetensors::{Dtype, tensor::TensorView};
use serde_json::{Map, Value};

use super::super::test_support::{Cpu, F32_TOLERANCE, Matrix, assert_close, tensor, values};
use super::{DictionaryLoadOptions, LoadedDictionary};
use crate::{Error, Result};

// Files.

/// One tensor to write.
#[derive(Clone, Debug)]
pub(super) struct Stored {
    /// Name in the file.
    pub(super) name: String,
    /// Extents.
    pub(super) shape: Vec<usize>,
    /// Row-major elements.
    pub(super) values: Vec<f64>,
    /// Stored dtype.
    pub(super) dtype: Dtype,
}

impl Stored {
    /// An F32 tensor.
    pub(super) fn new(name: &str, shape: &[usize], values: &[f64]) -> Self {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        Self {
            name: name.to_owned(),
            shape: shape.to_vec(),
            values: values.to_vec(),
            dtype: Dtype::F32,
        }
    }

    /// An F32 vector.
    pub(super) fn vector(name: &str, values: &[f64]) -> Self {
        Self::new(name, &[values.len()], values)
    }

    /// An F32 matrix.
    pub(super) fn matrix(name: &str, values: &Matrix) -> Self {
        Self::new(name, &[values.len(), values[0].len()], &values.concat())
    }

    /// The transpose of `values` as an F32 matrix.
    pub(super) fn transposed(name: &str, values: &Matrix) -> Self {
        Self::matrix(name, &transpose(values))
    }

    /// The same tensor with another stored dtype.
    pub(super) fn with_dtype(mut self, dtype: Dtype) -> Self {
        self.dtype = dtype;
        self
    }

    /// Little-endian elements.
    pub(super) fn bytes(&self) -> Vec<u8> {
        let values = self.values.iter().copied();
        match self.dtype {
            Dtype::F64 => values.flat_map(f64::to_le_bytes).collect(),
            Dtype::F32 => values.flat_map(|x| (x as f32).to_le_bytes()).collect(),
            Dtype::F16 => values
                .flat_map(|x| f16::from_f64(x).to_le_bytes())
                .collect(),
            Dtype::BF16 => values
                .flat_map(|x| bf16::from_f64(x).to_le_bytes())
                .collect(),
            Dtype::I64 => values.flat_map(|x| (x as i64).to_le_bytes()).collect(),
            other => panic!("the tests write no {other:?}"),
        }
    }

    /// The array as `numpy.save` writes it.
    pub(super) fn npy(&self) -> Vec<u8> {
        let descr = match self.dtype {
            Dtype::F64 => "<f8",
            Dtype::F32 => "<f4",
            Dtype::F16 => "<f2",
            Dtype::I64 => "<i8",
            other => panic!("NumPy has no {other:?}"),
        };
        let extents: Vec<_> = self.shape.iter().map(usize::to_string).collect();
        let shape = match extents.as_slice() {
            [one] => format!("({one},)"),
            many => format!("({})", many.join(", ")),
        };
        let header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        [npy_header(&header), self.bytes()].concat()
    }
}

/// Swaps rows and columns.
pub(super) fn transpose(values: &Matrix) -> Matrix {
    (0..values[0].len())
        .map(|column| values.iter().map(|row| row[column]).collect())
        .collect()
}

/// A version 1 array header around a Python literal, padded to a multiple of 64 bytes.
pub(super) fn npy_header(literal: &str) -> Vec<u8> {
    let padding = 63 - (10 + literal.len()) % 64;
    let text = format!("{literal}{}\n", " ".repeat(padding));
    let length = (text.len() as u16).to_le_bytes();
    [b"\x93NUMPY\x01\x00".as_slice(), &length, text.as_bytes()].concat()
}

/// A folder of one dictionary inside a temporary directory of its own.
pub(super) struct Folder {
    /// Deletes everything when the test ends.
    root: tempfile::TempDir,
    /// The dictionary's folder.
    path: PathBuf,
}

impl Folder {
    /// Creates the folder `name`, which may contain several components.
    pub(super) fn new(name: &str) -> Self {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join(name);
        std::fs::create_dir_all(&path).unwrap();
        Self { root, path }
    }

    /// The temporary directory around the folder.
    pub(super) fn root(&self) -> &Path {
        self.root.path()
    }

    /// The folder.
    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    /// Writes a file.
    pub(super) fn write(&self, name: &str, contents: impl AsRef<[u8]>) -> &Self {
        let path = self.path.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, contents).unwrap();
        self
    }

    /// Writes a JSON file.
    pub(super) fn json(&self, name: &str, value: &Value) -> &Self {
        self.write(name, value.to_string())
    }

    /// Writes a SafeTensors file.
    pub(super) fn tensors(&self, name: &str, tensors: &[Stored]) -> &Self {
        let bytes: Vec<_> = tensors.iter().map(Stored::bytes).collect();
        let views = tensors.iter().zip(&bytes).map(|(tensor, bytes)| {
            let view = TensorView::new(tensor.dtype, tensor.shape.clone(), bytes).unwrap();
            (tensor.name.as_str(), view)
        });
        self.write(name, safetensors::serialize(views, None).unwrap())
    }

    /// Writes a NumPy archive.
    pub(super) fn arrays(&self, name: &str, arrays: &[Stored]) -> &Self {
        let members: Vec<_> = arrays
            .iter()
            .map(|array| Packed::new(&format!("{}.npy", array.name), &array.npy()))
            .collect();
        self.write(name, zip(&members))
    }
}

// Archives.

/// One member of a ZIP archive.
#[derive(Clone, Debug)]
pub(super) struct Packed {
    /// File name.
    pub(super) name: Vec<u8>,
    /// Bytes in the archive.
    pub(super) data: Vec<u8>,
    /// Decoded length.
    pub(super) size: u64,
    /// Checksum of the decoded bytes.
    pub(super) crc32: u32,
    /// `0` for stored, `8` for deflated members.
    pub(super) method: u16,
    /// General-purpose flags.
    pub(super) flags: u16,
}

impl Packed {
    /// A stored member, as from `numpy.savez`.
    pub(super) fn new(name: &str, contents: &[u8]) -> Self {
        let mut crc = Crc::new();
        crc.update(contents);
        Self {
            name: name.as_bytes().to_vec(),
            data: contents.to_vec(),
            size: contents.len() as u64,
            crc32: crc.sum(),
            method: 0,
            flags: 0,
        }
    }

    /// A deflated member, as from `numpy.savez_compressed`.
    pub(super) fn deflated(name: &str, contents: &[u8]) -> Self {
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(contents).unwrap();
        Self {
            data: encoder.finish().unwrap(),
            method: 8,
            ..Self::new(name, contents)
        }
    }

    /// The member's own header. NumPy always writes its sizes with 64 bits.
    pub(super) fn header(&self) -> Vec<u8> {
        let mut header = b"PK\x03\x04\x2d\x00".to_vec();
        header.extend(self.flags.to_le_bytes());
        header.extend(self.method.to_le_bytes());
        header.extend([0, 0, 0x21, 0]);
        header.extend(self.crc32.to_le_bytes());
        header.extend([0xFF; 8]);
        header.extend((self.name.len() as u16).to_le_bytes());
        header.extend(20_u16.to_le_bytes());
        header.extend(&self.name);
        header.extend(zip64_extra(&[self.size, self.data.len() as u64]));
        header
    }

    /// The directory entry of a member at `offset`.
    ///
    /// Values that do not fit into 32 bits move to a ZIP64 field.
    pub(super) fn entry(&self, offset: u64) -> Vec<u8> {
        let mut wide = Vec::new();
        let [size, compressed, offset] =
            [self.size, self.data.len() as u64, offset].map(|value| match u32::try_from(value) {
                Ok(narrow) if narrow != u32::MAX => narrow,
                _ => {
                    wide.push(value);
                    u32::MAX
                }
            });
        let extra = if wide.is_empty() {
            Vec::new()
        } else {
            zip64_extra(&wide)
        };
        let mut entry = b"PK\x01\x02\x2d\x03\x2d\x00".to_vec();
        entry.extend(self.flags.to_le_bytes());
        entry.extend(self.method.to_le_bytes());
        entry.extend([0, 0, 0x21, 0]);
        entry.extend(self.crc32.to_le_bytes());
        entry.extend(compressed.to_le_bytes());
        entry.extend(size.to_le_bytes());
        entry.extend((self.name.len() as u16).to_le_bytes());
        entry.extend((extra.len() as u16).to_le_bytes());
        entry.extend([0; 6]);
        entry.extend(0x0180_0000_u32.to_le_bytes());
        entry.extend(offset.to_le_bytes());
        entry.extend(&self.name);
        entry.extend(extra);
        entry
    }
}

/// A ZIP64 extra field.
pub(super) fn zip64_extra(values: &[u64]) -> Vec<u8> {
    let mut extra = 1_u16.to_le_bytes().to_vec();
    extra.extend(((values.len() * 8) as u16).to_le_bytes());
    extra.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    extra
}

/// End records for a directory of `size` bytes at `offset`, with ZIP64 records if needed.
pub(super) fn end_records([entries, size, offset]: [u64; 3]) -> Vec<u8> {
    let wide = entries >= 0xFFFF || size >= 0xFFFF_FFFF || offset >= 0xFFFF_FFFF;
    let mut records = Vec::new();
    if wide {
        records.extend(b"PK\x06\x06");
        records.extend(44_u64.to_le_bytes());
        records.extend([0x2d, 3, 0x2d, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        for value in [entries, entries, size, offset] {
            records.extend(value.to_le_bytes());
        }
        records.extend(b"PK\x06\x07\x00\x00\x00\x00");
        records.extend((offset + size).to_le_bytes());
        records.extend(1_u32.to_le_bytes());
    }
    records.extend(b"PK\x05\x06\x00\x00\x00\x00");
    let count = entries.min(0xFFFF) as u16;
    records.extend(count.to_le_bytes());
    records.extend(count.to_le_bytes());
    records.extend((size.min(0xFFFF_FFFF) as u32).to_le_bytes());
    records.extend((offset.min(0xFFFF_FFFF) as u32).to_le_bytes());
    records.extend([0, 0]);
    records
}

/// A complete archive.
pub(super) fn zip(members: &[Packed]) -> Vec<u8> {
    let (mut archive, mut directory) = (Vec::new(), Vec::new());
    for member in members {
        directory.extend(member.entry(archive.len() as u64));
        archive.extend(member.header());
        archive.extend(&member.data);
    }
    let place = [members.len(), directory.len(), archive.len()].map(|value| value as u64);
    archive.extend(directory);
    archive.extend(end_records(place));
    archive
}

// Real configuration files.

/// A configuration file as its publisher wrote it.
#[derive(Debug, serde::Deserialize)]
pub(super) struct PublishedConfig {
    /// Loader to which it belongs.
    format: String,
    /// Hugging Face repository.
    pub(super) repository: String,
    /// Path in the repository.
    pub(super) path: String,
    /// What the loader must read from it, or `refused: ` and a part of the reason.
    pub(super) expected: String,
    /// Contents of a JSON file.
    #[serde(default)]
    pub(super) json: Map<String, Value>,
    /// Contents of any other file.
    #[serde(default)]
    pub(super) text: String,
}

impl PublishedConfig {
    /// Contents of the file.
    pub(super) fn contents(&self) -> String {
        if self.json.is_empty() {
            self.text.clone()
        } else {
            Value::Object(self.json.clone()).to_string()
        }
    }
}

/// All files of the fixture `tests/fixtures/published_dictionary_configs.json`.
pub(super) fn published_configs() -> Vec<PublishedConfig> {
    /// The fixture.
    #[derive(serde::Deserialize)]
    struct Fixture {
        /// One entry per file.
        files: Vec<PublishedConfig>,
    }
    let fixture = include_str!("../../../tests/fixtures/published_dictionary_configs.json");
    let Fixture { files } = serde_json::from_str(fixture).unwrap();
    files
}

/// Checks what a loader reads from the published configuration files of `format`.
///
/// `summarize` parses one file and describes the result in the words of the
/// fixture.
pub(super) fn check_published_configs(
    format: &str,
    summarize: impl Fn(&PublishedConfig) -> Result<String>,
) {
    let mut files = published_configs();
    files.retain(|file| file.format == format);
    assert!(!files.is_empty(), "no file of the format `{format}`");
    for file in &files {
        let name = format!("{}/{}", file.repository, file.path);
        match (file.expected.strip_prefix("refused: "), summarize(file)) {
            (None, Ok(summary)) => assert_eq!(summary, file.expected, "{name}"),
            (Some(reason), Err(error)) => {
                let message = error.to_string();
                assert!(message.contains(reason), "{name}: {message}");
            }
            (_, outcome) => panic!("{name}: expected {}, found {outcome:?}", file.expected),
        }
    }
}

// Loaders without numbers.

thread_local! {
    /// Whether [`stop_if_only_checking`] stops loaders on this thread.
    static ONLY_CHECKING: Cell<bool> = const { Cell::new(false) };
}

/// Reason with which [`stop_if_only_checking`] stops a loader.
const CHECKED: &str = "every tensor passed its checks";

/// Called by [`install`](super::weights::install) before it reads the first number.
///
/// # Errors
///
/// Returns an error inside [`only_check`].
pub(super) fn stop_if_only_checking() -> Result<()> {
    if ONLY_CHECKING.get() {
        return Err(Error::configuration("dictionary.load", CHECKED));
    }
    Ok(())
}

/// Runs a loader until it has checked every tensor, so that it reads no number.
///
/// # Errors
///
/// Returns the error with which the loader refuses a file.
pub(super) fn only_check<T>(load: impl FnOnce() -> Result<T>) -> Result<()> {
    ONLY_CHECKING.set(true);
    let outcome = load();
    ONLY_CHECKING.set(false);
    match outcome {
        Ok(_) => panic!("the loader went on after its checks"),
        Err(Error::Configuration { reason, .. }) if reason == CHECKED => Ok(()),
        Err(error) => Err(error),
    }
}

// Comparison.

/// The CPU device.
pub(super) fn device() -> burn::backend::flex::FlexDevice {
    Default::default()
}

/// Options without any choice.
pub(super) fn defaults() -> DictionaryLoadOptions {
    DictionaryLoadOptions::default()
}

/// Message of the error that a loader must return.
#[track_caller]
pub(super) fn refusal<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => panic!("the file must be refused"),
        Err(error) => error.to_string(),
    }
}

/// Six seeded tokens of `width` channels, large enough that some features are active.
pub(super) fn tokens(width: usize) -> Matrix {
    super::super::test_support::matrix(900, 6, width)
        .into_iter()
        .map(|token| {
            token
                .into_iter()
                .map(|x| f64::from((3.0 * x) as f32))
                .collect()
        })
        .collect()
}

/// Checks features and output of a dictionary against the publisher's equations.
///
/// `expected` evaluates them for one token and returns features and output.
#[track_caller]
pub(super) fn assert_computes(
    dictionary: &LoadedDictionary<Cpu>,
    width: usize,
    expected: impl Fn(&[f64]) -> (Vec<f64>, Vec<f64>),
) {
    let tokens = tokens(width);
    let input: Tensor<Cpu, 3> = tensor(&tokens.concat(), [2, tokens.len() / 2, width], DType::F32);
    let (features, output) = match dictionary {
        LoadedDictionary::Autoencoder(module) => (
            module.encode(input.clone()).unwrap(),
            module.reconstruct(input).unwrap(),
        ),
        LoadedDictionary::Transcoder(module) => (
            module.encode(input.clone()).unwrap(),
            module.predict(input).unwrap(),
        ),
    };
    let (expected_features, expected_output): (Vec<_>, Vec<_>) =
        tokens.iter().map(|token| expected(token)).unzip();
    let expected_features = expected_features.concat();
    let active = expected_features
        .iter()
        .filter(|value| **value != 0.0)
        .count();
    assert!(
        active > 0 && active < expected_features.len(),
        "the inputs must exercise active and inactive features"
    );
    // Inputs are three times as large as in the tests of the modules.
    assert_close(&values(features), &expected_features, 4.0 * F32_TOLERANCE);
    assert_close(
        &values(output),
        &expected_output.concat(),
        8.0 * F32_TOLERANCE,
    );
}
