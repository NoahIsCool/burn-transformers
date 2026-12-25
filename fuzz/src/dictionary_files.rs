//! Files of published sparse dictionaries as untrusted input.
//!
//! `tests/fixtures/sparse_dictionaries.json` holds the complete folders of 25
//! tiny dictionaries, at least one per supported format and convention. Every
//! input damages one file of one of them and loads the folder:
//!
//! | input byte | meaning |
//! | --- | --- |
//! | 0 | dictionary, modulo their number |
//! | 1 | file of its folder in name order, modulo their number |
//! | 2 | modulo 3: replace the whole file, overwrite bytes, or cut it off and append |
//! | 3 and 4 | where to overwrite or cut, little-endian, modulo the length plus one |
//! | from 5 | the new bytes |
//!
//! The loader must return an error, or a dictionary that evaluates on the
//! case's activations with the promised shapes. Damage may be accepted:
//! settings have no checksum, so another digit can describe another valid
//! dictionary.

use std::{collections::BTreeMap, fs, path::Path, sync::LazyLock};

use burn::{
    backend::Flex,
    tensor::{Tensor, TensorData},
};
use serde::Deserialize;
use transformers::{
    checkpoint::{ArtifactLimits, DTypePolicy, TensorDType},
    dictionary::{
        ActivationDictionary,
        load::{self, DictionaryLoadOptions},
    },
};

use crate::Bytes;

/// F32 on the CPU.
type Cpu = Flex<f32, i32>;

/// Parsed fixture.
#[derive(Deserialize)]
struct Fixture {
    /// One entry per format and convention.
    cases: Vec<Case>,
}

/// One dictionary with reference values.
#[derive(Deserialize)]
pub(crate) struct Case {
    /// Function of [`load`] that reads it.
    loader: String,
    /// Folder of the files, which some loaders interpret.
    folder: String,
    /// Facts that the files do not state.
    options: Facts,
    /// File name below the folder, and contents.
    files: BTreeMap<String, Contents>,
    /// `[batch, token, channel]` of every input.
    shape: [usize; 3],
    /// Row-major activations, one list per layer.
    inputs: Vec<Vec<f64>>,
    /// Row-major reference outputs, one list per layer, for the harness's own tests.
    #[cfg(test)]
    pub(crate) outputs: Vec<Vec<f64>>,
}

/// Loader options of a case.
#[derive(Deserialize)]
struct Facts {
    /// Constant by which activations were multiplied during training.
    input_scale: Option<f64>,
}

/// Contents of a file.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Contents {
    /// UTF-8 text.
    Text(
        /// The text.
        String,
    ),
    /// Binary data.
    Hex(
        /// Two hexadecimal digits per byte.
        String,
    ),
}

impl Contents {
    /// The bytes to write.
    fn bytes(&self) -> Vec<u8> {
        match self {
            Self::Text(text) => text.clone().into_bytes(),
            Self::Hex(digits) => (0..digits.len())
                .step_by(2)
                .map(|start| u8::from_str_radix(&digits[start..start + 2], 16).unwrap())
                .collect(),
        }
    }
}

/// All golden dictionaries, parsed once.
pub(crate) static CASES: LazyLock<Vec<Case>> = LazyLock::new(|| {
    let text = include_str!("../../tests/fixtures/sparse_dictionaries.json");
    serde_json::from_str::<Fixture>(text).unwrap().cases
});

impl Case {
    /// Loads the dictionary in `folder` and returns its output for every layer.
    ///
    /// # Panics
    ///
    /// Panics if an accepted dictionary returns features or outputs of an
    /// unexpected shape.
    fn evaluate(&self, folder: &Path) -> transformers::Result<Vec<Vec<f64>>> {
        let options = DictionaryLoadOptions {
            dtype: DTypePolicy::Cast(TensorDType::F32),
            input_scale: self.options.input_scale,
            // Old SAELens files leave this open. The reference does not center.
            center_channels: Some(false),
            limits: ArtifactLimits {
                max_header_bytes: 8192,
                max_index_bytes: 8192,
                max_shards: 8,
                max_tensors: 64,
                max_rank: 8,
                max_metadata_entries: 16,
            },
            ..DictionaryLoadOptions::default()
        };
        let device = Default::default();
        let inputs = self.inputs.iter().map(|values| {
            let values = TensorData::new(values.clone(), self.shape).convert::<f32>();
            Tensor::<Cpu, 3>::from_data(values, &device)
        });
        let inputs: Vec<_> = inputs.collect();
        let dictionary = match self.loader.as_str() {
            "dictionary" => load::dictionary::<Cpu>(folder, &options, &device)?.dictionary,
            // The fixture holds the file of layer 1.
            "circuit_tracer" => {
                load::circuit_tracer::<Cpu>(folder, 1, &options, &device)?.dictionary
            }
            layers => {
                let published = if layers == "circuit_tracer_cross_layer" {
                    load::circuit_tracer_cross_layer::<Cpu>(folder, &options, &device)?
                } else {
                    load::gemma_scope_2_cross_layer::<Cpu>(folder, &options, &device)?
                };
                let outputs = published.transcoder.predict(&inputs)?;
                assert_eq!(outputs.len(), inputs.len(), "one output per layer");
                return Ok(outputs.into_iter().map(values).collect());
            }
        };
        let input = inputs[0].clone();
        let [batch, tokens, _] = self.shape;
        let features = dictionary.encode_sparse(input.clone(), None)?;
        assert_eq!(features.shape(), [batch, tokens, dictionary.features()]);
        let output = dictionary.predict_edited(input, &[])?;
        assert_eq!(output.dims()[..2], [batch, tokens]);
        Ok(vec![values(output)])
    }
}

/// Row-major values.
fn values(tensor: Tensor<Cpu, 3>) -> Vec<f64> {
    tensor.into_data().iter::<f64>().collect()
}

/// Loads one damaged folder.
///
/// Returns the outputs of an accepted dictionary, one list per layer, and the
/// error of a refused one, so that tests can require both.
pub fn exercise(input: &[u8]) -> transformers::Result<Vec<Vec<f64>>> {
    let mut bytes = Bytes::new(input);
    let case = &CASES[bytes.below(CASES.len())];
    let damaged = bytes.below(case.files.len());
    let damage = bytes.below(3);
    let position = usize::from(u16::from_le_bytes([bytes.byte(), bytes.byte()]));
    let new = bytes.take(crate::MAX_INPUT_BYTES);

    let root = tempfile::tempdir().expect("create isolated dictionary fuzz directory");
    let folder = root.path().join(&case.folder);
    for (index, (name, contents)) in case.files.iter().enumerate() {
        let mut contents = contents.bytes();
        if index == damaged {
            let start = position % (contents.len() + 1);
            match damage {
                0 => contents = new.to_vec(),
                1 => {
                    for (old, new) in contents[start..].iter_mut().zip(new) {
                        *old = *new;
                    }
                }
                _ => {
                    contents.truncate(start);
                    contents.extend_from_slice(new);
                }
            }
        }
        let path = folder.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
    }
    case.evaluate(&folder)
}

#[cfg(test)]
#[path = "dictionary_files_tests.rs"]
mod tests;
