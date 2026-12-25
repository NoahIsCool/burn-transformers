//! Published dictionary formats against values of an independent implementation.
//!
//! `tests/fixtures/sparse_dictionaries.json` holds the complete files of 25
//! small random dictionaries, at least one per supported format and
//! convention, with inputs, features, and outputs.
//! `scripts/generate_dictionary_goldens.py` computed them in F64 with PyTorch
//! from the publishers' equations. The tests write the files to a temporary
//! folder, load them, and compare both ways of evaluating a dictionary: with
//! complete feature tensors, and token by token with only active features.
//!
//! The same files, damaged in many ways, check that untrusted input leads to
//! errors and never to a panic or silently different parameters.
//!
//! These are ordinary tests on Flex. Ignored ones load all files on Metal or
//! CUDA and compare there; `tests/sparse_dictionary_backends.rs` covers the
//! operations for which there are no reference values:
//!
//! ```text
//! cargo test --locked --features metal --test sparse_dictionary_goldens -- --ignored --nocapture --test-threads 1
//! cargo test --locked --features cuda --test sparse_dictionary_goldens -- --ignored --nocapture --test-threads 1
//! ```

#![cfg(feature = "flex")]

#[path = "support/backend_numerics.rs"]
mod backend_numerics;
#[path = "support/tiny_goldens.rs"]
mod tiny_goldens;

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use burn::{
    backend::Flex,
    module::{Module, ModuleVisitor, Param},
    tensor::{
        DType, Tensor, TensorData,
        backend::{Backend, BackendTypes},
    },
};
use proptest::prelude::*;
use serde::Deserialize;
use tempfile::TempDir;
use transformers::{
    checkpoint::{DTypePolicy, TensorDType},
    dictionary::{
        ActivationDictionary, CrossLayerTranscoder, SparseFeatures,
        load::{self, DictionaryLoadOptions, LoadedDictionary},
    },
};

/// Deterministic CPU backend; its tensors can also hold F64 and BF16.
type Cpu = Flex<f32, i32>;

/// The only device of [`Cpu`].
fn device() -> <Cpu as BackendTypes>::Device {
    Default::default()
}

/// Largest F64 deviation, relative to each value: twice the rounding of the ten printed digits.
const F64_RELATIVE: f64 = 1e-9;
/// Largest F64 deviation near zero, where sums of terms up to about ten cancel.
const F64_ABSOLUTE: f64 = 1e-13;
/// Largest F32 deviation, the tolerance that `RELEASE_GATES.md` sets for goldens on Flex.
const F32_ABSOLUTE: f64 = 1e-5;

// Fixture.

/// Parsed `sparse_dictionaries.json`.
#[derive(Deserialize)]
struct Fixture {
    /// One entry per format and convention.
    cases: Vec<Case>,
}

/// One dictionary with reference values.
#[derive(Deserialize)]
struct Case {
    /// Unique name.
    name: String,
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
    /// Row-major inputs, one per layer. All values are multiples of 1/64, which F32 holds exactly.
    inputs: Vec<Vec<f64>>,
    /// Row-major features, one list per layer.
    features: Vec<Vec<f64>>,
    /// Row-major outputs, one list per layer.
    outputs: Vec<Vec<f64>>,
}

/// Loader options of a case.
#[derive(Deserialize)]
struct Facts {
    /// Constant by which activations were multiplied during training.
    input_scale: Option<f64>,
}

/// Contents of a file.
#[derive(Clone, Deserialize)]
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

/// Reads the committed fixture.
fn cases() -> Vec<Case> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sparse_dictionaries.json");
    let text = fs::read_to_string(path).expect("read the fixture");
    serde_json::from_str::<Fixture>(&text)
        .expect("parse the fixture")
        .cases
}

/// Returns the case called `name`.
fn case(name: &str) -> Case {
    cases()
        .into_iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("no case `{name}`"))
}

impl Case {
    /// Writes all files below `root` and returns the dictionary's folder.
    fn write(&self, root: &Path) -> PathBuf {
        let folder = root.join(&self.folder);
        for (name, contents) in &self.files {
            let path = folder.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, contents.bytes()).unwrap();
        }
        folder
    }

    /// Loads the dictionary from `folder` with the function that the case names.
    fn load<B: Backend>(
        &self,
        folder: &Path,
        dtype: DTypePolicy,
        device: &B::Device,
    ) -> transformers::Result<Loaded<B>> {
        let options = DictionaryLoadOptions {
            dtype,
            input_scale: self.options.input_scale,
            // Old SAELens files leave this open. The reference does not center.
            center_channels: Some(false),
            ..DictionaryLoadOptions::default()
        };
        Ok(match self.loader.as_str() {
            "dictionary" => {
                let published = load::dictionary(folder, &options, device)?;
                Loaded::Single(Box::new(published.dictionary))
            }
            // The fixture holds the file of layer 1.
            "circuit_tracer" => {
                let published = load::circuit_tracer(folder, 1, &options, device)?;
                Loaded::Single(Box::new(published.dictionary))
            }
            "circuit_tracer_cross_layer" => Loaded::Layers(
                load::circuit_tracer_cross_layer(folder, &options, device)?.transcoder,
            ),
            "gemma_scope_2_cross_layer" => Loaded::Layers(
                load::gemma_scope_2_cross_layer(folder, &options, device)?.transcoder,
            ),
            other => panic!("unknown loader `{other}`"),
        })
    }

    /// Writes and loads the undamaged files.
    fn loaded<B: Backend>(&self, dtype: DTypePolicy, device: &B::Device) -> Loaded<B> {
        let root = TempDir::new().unwrap();
        self.load(&self.write(root.path()), dtype, device)
            .unwrap_or_else(|error| panic!("{}: {error}", self.name))
    }

    /// One F32 input per layer.
    fn inputs<B: Backend>(&self, device: &B::Device) -> Vec<Tensor<B, 3>> {
        self.inputs
            .iter()
            .map(|values| {
                Tensor::from_data(
                    TensorData::new(values.clone(), self.shape),
                    (device, DType::F32),
                )
            })
            .collect()
    }
}

// Evaluation.

/// Module that a case loads.
enum Loaded<B: Backend> {
    /// An autoencoder or transcoder.
    Single(
        /// The module, boxed because it is much larger than the other variant.
        Box<LoadedDictionary<B>>,
    ),
    /// A cross-layer transcoder.
    Layers(
        /// The module with all its layers.
        CrossLayerTranscoder<B>,
    ),
}

/// Row-major features and outputs, one list per layer.
struct Values {
    /// `[batch, token, feature]`.
    features: Vec<Vec<f64>>,
    /// `[batch, token, output channel]`.
    outputs: Vec<Vec<f64>>,
}

impl<B: Backend> Loaded<B> {
    /// Evaluates with complete feature tensors, as training does.
    fn dense(&self, inputs: &[Tensor<B, 3>]) -> transformers::Result<Values> {
        let (features, outputs) = match self {
            Self::Single(module) => match module.as_ref() {
                LoadedDictionary::Autoencoder(module) => {
                    let output = module.forward(inputs[0].clone())?;
                    (vec![output.features], vec![output.reconstruction])
                }
                LoadedDictionary::Transcoder(module) => {
                    let [batch, tokens, _] = inputs[0].dims();
                    let shape = [batch, tokens, module.output_width()];
                    let target = Tensor::zeros(shape, &inputs[0].device());
                    let output = module.forward(inputs[0].clone(), target)?;
                    (vec![output.features], vec![output.reconstruction])
                }
            },
            Self::Layers(module) => {
                let output = module.forward(inputs, inputs, None)?;
                (output.features, output.predictions)
            }
        };
        Ok(Values {
            features: features.into_iter().map(values).collect(),
            outputs: outputs.into_iter().map(values).collect(),
        })
    }

    /// Evaluates through sparse host features and bounded chunks, as attached dictionaries do.
    fn streamed(&self, inputs: &[Tensor<B, 3>]) -> transformers::Result<Values> {
        let (features, outputs) = match self {
            Self::Single(module) => (
                vec![module.encode_sparse(inputs[0].clone(), None)?],
                vec![module.predict_edited(inputs[0].clone(), &[])?],
            ),
            Self::Layers(module) => (
                inputs
                    .iter()
                    .enumerate()
                    .map(|(layer, input)| module.encode_sparse(layer, input.clone(), None))
                    .collect::<transformers::Result<_>>()?,
                module.predict(inputs)?,
            ),
        };
        Ok(Values {
            features: features.iter().map(complete).collect(),
            outputs: outputs.into_iter().map(values).collect(),
        })
    }

    /// Every parameter in F64, in a fixed order.
    fn parameters(&self) -> Vec<Vec<f64>> {
        let Self::Single(module) = self else {
            unreachable!("only archives of single dictionaries are compared")
        };
        let (encoder, decoder) = match module.as_ref() {
            LoadedDictionary::Autoencoder(module) => (&module.encoder, &module.decoder),
            LoadedDictionary::Transcoder(module) => (&module.encoder, &module.decoder),
        };
        let threshold = encoder.threshold.as_ref().expect("a JumpReLU threshold");
        vec![
            values(encoder.weight.val()),
            values(encoder.bias.val()),
            values(threshold.val()),
            values(decoder.weight.val()),
            values(decoder.bias.val()),
        ]
    }

    /// Dtypes of all parameters.
    fn dtypes(&self) -> Vec<DType> {
        let mut found = ParameterDTypes(Vec::new());
        match self {
            Self::Single(module) => match module.as_ref() {
                LoadedDictionary::Autoencoder(module) => module.visit(&mut found),
                LoadedDictionary::Transcoder(module) => module.visit(&mut found),
            },
            Self::Layers(module) => module.visit(&mut found),
        }
        found.0
    }
}

/// Collects the dtypes of a module's parameters.
struct ParameterDTypes(
    /// Dtypes in visiting order.
    Vec<DType>,
);

impl<B: Backend> ModuleVisitor<B> for ParameterDTypes {
    /// Records the dtype of one parameter.
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<B, D>>) {
        self.0.push(parameter.val().dtype());
    }
}

/// Row-major values of a tensor of any floating dtype.
fn values<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Vec<f64> {
    tensor.into_data().iter::<f64>().collect()
}

/// Row-major values with the zeros of inactive features.
fn complete(features: &SparseFeatures) -> Vec<f64> {
    let [batch, tokens, count] = features.shape();
    let mut values = vec![0.0; batch * tokens * count];
    for row in 0..batch * tokens {
        for active in features.token(row / tokens, row % tokens).unwrap() {
            values[row * count + active.feature] = active.value;
        }
    }
    values
}

/// Largest magnitude among some values.
fn magnitude(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0, |largest, value| largest.max(value.abs()))
}

/// Compares one layer's values; returns the largest absolute deviation.
fn largest_gap(
    actual: &[f64],
    expected: &[f64],
    allowed: impl Fn(f64) -> f64,
    context: &str,
) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{context}: number of values");
    let mut largest = 0.0_f64;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let gap = (actual - expected).abs();
        assert!(
            gap <= allowed(*expected),
            "{context}[{index}]: {actual} differs from {expected} by {gap:e}"
        );
        largest = largest.max(gap);
    }
    largest
}

/// Compares all cases with their reference values, evaluated both ways.
///
/// `allowed` gives the largest deviation from an expected value, and also
/// receives the largest magnitude among the values of its layer.
fn compare<B: Backend>(
    device: &B::Device,
    dtype: TensorDType,
    allowed: impl Fn(f64, f64) -> f64 + Copy,
) {
    let mut largest = 0.0_f64;
    for case in cases() {
        let loaded = case.loaded::<B>(DTypePolicy::Cast(dtype), device);
        let inputs = case.inputs(device);
        for (path, result) in [
            ("dense", loaded.dense(&inputs)),
            ("streamed", loaded.streamed(&inputs)),
        ] {
            let result = result.unwrap_or_else(|error| panic!("{} ({path}): {error}", case.name));
            for (kind, actual, expected) in [
                ("features", &result.features, &case.features),
                ("outputs", &result.outputs, &case.outputs),
            ] {
                assert_eq!(
                    actual.len(),
                    expected.len(),
                    "{}: number of layers",
                    case.name
                );
                for (layer, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    let context = format!("{} ({path}) {kind} {layer}", case.name);
                    let scale = magnitude(expected);
                    let allowed = |value| allowed(value, scale);
                    largest = largest.max(largest_gap(actual, expected, allowed, &context));
                    if kind == "features" {
                        // Every decision has a safe margin, so the active sets must be equal.
                        let active = |values: &[f64]| {
                            values.iter().map(|value| *value != 0.0).collect::<Vec<_>>()
                        };
                        assert_eq!(
                            active(actual),
                            active(expected),
                            "{context}: active features"
                        );
                    }
                }
            }
        }
    }
    eprintln!("largest deviation in {dtype:?}: {largest:e}");
}

// Reference values.

/// In F64 every format agrees with the reference to all printed digits.
///
/// An F32 step anywhere between file and output would exceed the bound by a
/// factor of about a hundred.
#[test]
fn every_format_agrees_with_the_reference_to_the_printed_digits() {
    compare::<Cpu>(&device(), TensorDType::F64, |expected, _| {
        F64_RELATIVE * expected.abs() + F64_ABSOLUTE
    });
}

/// In F32, the usual dtype, every format stays within the tolerance of the other goldens.
#[test]
fn every_format_agrees_with_the_reference_in_f32() {
    compare::<Cpu>(&device(), TensorDType::F32, |_, _| F32_ABSOLUTE);
}

/// All parameters have the dtype in which the publisher computes, unless the options choose one.
///
/// Thresholds deserve this test most: some files state them as one number,
/// for which the loaders create the tensor themselves.
#[test]
fn parameters_have_the_published_or_the_chosen_dtype() {
    for case in cases() {
        let half = case.name.starts_with("llama-scope")
            || ["circuit-tracer-relu-skip", "circuit-tracer-jumprelu"]
                .contains(&case.name.as_str());
        let published = if half { DType::BF16 } else { DType::F32 };
        for (policy, expected) in [
            (DTypePolicy::Auto, published),
            (DTypePolicy::Cast(TensorDType::F16), DType::F16),
            (DTypePolicy::Cast(TensorDType::F64), DType::F64),
        ] {
            let dtypes = case.loaded::<Cpu>(policy, &device()).dtypes();
            // At least a matrix and a bias for either half.
            assert!(dtypes.len() >= 4, "{}: {dtypes:?}", case.name);
            assert!(
                dtypes.iter().all(|dtype| *dtype == expected),
                "{} in {expected:?}: {dtypes:?}",
                case.name
            );
        }
    }
}

/// A dictionary published in BF16 also runs in BF16, with correspondingly larger rounding errors.
///
/// ReLU is continuous, so rounding near zero cannot change a value by more
/// than the rounding itself. BF16 has a unit roundoff of 2⁻⁸ ≈ 0.4 %; the
/// bound allows a dozen such errors of the largest value.
#[test]
fn a_half_precision_dictionary_runs_in_its_own_dtype() {
    let case = case("circuit-tracer-relu-skip");
    let loaded = case.loaded::<Cpu>(DTypePolicy::Auto, &device());
    let inputs = case.inputs(&device());
    for result in [loaded.dense(&inputs), loaded.streamed(&inputs)] {
        let result = result.unwrap();
        for (actual, expected) in [
            (&result.features[0], &case.features[0]),
            (&result.outputs[0], &case.outputs[0]),
        ] {
            let scale = magnitude(expected);
            let gap = largest_gap(actual, expected, |_| 12.0 / 256.0 * scale, "BF16");
            assert!(gap > F32_ABSOLUTE, "computed in a wider dtype than BF16");
        }
    }
}

// Damaged files.

/// Changing any byte of a NumPy archive is reported or changes nothing.
///
/// Every member has a checksum, and all fields that matter occur twice or are
/// checked against each other. What remains are fields without influence,
/// such as modification times.
#[test]
fn no_damaged_byte_of_an_archive_changes_a_parameter() {
    for name in ["gemma-scope-residual", "gemma-scope-transcoder"] {
        let case = case(name);
        let load = |folder: &Path| case.load::<Cpu>(folder, DTypePolicy::Auto, &device());
        let original = case
            .loaded::<Cpu>(DTypePolicy::Auto, &device())
            .parameters();
        let root = TempDir::new().unwrap();
        let folder = case.write(root.path());
        let archive = folder.join("params.npz");
        let bytes = fs::read(&archive).unwrap();
        let mut refused = 0;
        for position in 0..bytes.len() {
            for difference in [0x01, 0x80, 0xFF] {
                let mut damaged = bytes.clone();
                damaged[position] ^= difference;
                fs::write(&archive, damaged).unwrap();
                match load(&folder) {
                    Ok(loaded) => assert!(
                        loaded.parameters() == original,
                        "{name}: byte {position} ^ {difference:#x} silently changes parameters"
                    ),
                    Err(_) => refused += 1,
                }
            }
        }
        // Payloads alone are most of the file.
        assert!(
            refused > 2 * bytes.len(),
            "{name}: only {refused} changes refused"
        );
    }
}

/// An archive that ends early is refused at every length.
#[test]
fn no_truncated_archive_is_accepted() {
    for name in ["gemma-scope-residual", "gemma-scope-transcoder"] {
        let case = case(name);
        let root = TempDir::new().unwrap();
        let folder = case.write(root.path());
        let archive = folder.join("params.npz");
        let bytes = fs::read(&archive).unwrap();
        for length in 0..bytes.len() {
            fs::write(&archive, &bytes[..length]).unwrap();
            assert!(
                case.load::<Cpu>(&folder, DTypePolicy::Auto, &device())
                    .is_err(),
                "{name}: accepted the first {length} of {} bytes",
                bytes.len()
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 768,
        rng_seed: proptest::test_runner::RngSeed::Fixed(20261224),
        ..ProptestConfig::default()
    })]

    /// Damaged configurations and headers lead to an error or to a dictionary that runs, never to a panic.
    ///
    /// Settings have no checksum, so a changed digit can describe another
    /// valid dictionary; what must not happen is a crash, now or later.
    #[test]
    fn damaged_files_never_panic(
        index in any::<prop::sample::Index>(),
        file in any::<prop::sample::Index>(),
        position in any::<prop::sample::Index>(),
        damage in prop_oneof![
            Just(None),
            prop::sample::select(b"\"{}[],:.-+0189eEntfaZ \n\\\x00\xFF".to_vec()).prop_map(Some),
        ],
    ) {
        let cases = cases();
        let case = &cases[index.index(cases.len())];
        let root = TempDir::new().unwrap();
        let folder = case.write(root.path());
        let (name, contents) = case.files.iter().nth(file.index(case.files.len())).unwrap();
        let mut bytes = contents.bytes();
        // Only the header of a SafeTensors file has structure to damage.
        let structured = if name.ends_with(".safetensors") {
            8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize
        } else {
            bytes.len()
        };
        let position = position.index(structured);
        match damage {
            Some(byte) => bytes[position] = byte,
            None => bytes.truncate(position),
        }
        fs::write(folder.join(name), bytes).unwrap();
        if let Ok(loaded) = case.load::<Cpu>(&folder, DTypePolicy::Auto, &device()) {
            let inputs = case.inputs(&device());
            let _ = loaded.dense(&inputs);
            let _ = loaded.streamed(&inputs);
        }
    }
}

// Accelerators.

/// Compares all cases in F32 on an accelerator, within the bound of its probed matrix precision.
#[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cuda"))]
fn compare_on_accelerator<B: Backend>(device: &B::Device) {
    let bound = tiny_goldens::golden_bound::<B>(device);
    compare::<B>(device, TensorDType::F32, |_, scale| {
        f64::from(bound.allowed(scale as f32))
    });
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    //! Metal against the reference values.

    use burn::backend::Metal;

    /// Metal: every format, loaded and computed in F32.
    #[test]
    #[ignore = "requires a Metal device"]
    fn metal_every_format_agrees_with_the_reference() {
        super::compare_on_accelerator::<Metal>(&Default::default());
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    //! CUDA against the reference values.

    use burn::backend::Cuda;

    /// CUDA: every format, loaded and computed in F32.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_every_format_agrees_with_the_reference() {
        super::compare_on_accelerator::<Cuda>(&Default::default());
    }
}
