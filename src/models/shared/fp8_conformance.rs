//! Checks that a family loads checkpoints with FP8 matrices.
//!
//! No mapping knows the format: the loader pairs a matrix with its scales and decodes it
//! before the mapping's transformation. So each family must load such a checkpoint like its
//! *twins*, which store the decoded matrices as plain floats:
//!
//! | Parameters | Twin |
//! |---|---|
//! | F32, because the caller casts to it | the products of codes and scales in F32 |
//! | BF16, by the automatic policy | these products in BF16, as DeepSeek's converter writes them |
//!
//! [`assert_loads_fp8`] writes the three checkpoints from the names and shapes of a family's
//! own contract. It stores every tensor with two axes as FP8, also embeddings and heads,
//! which published checkpoints leave in BF16. The codes are random, and [`BLOCK`] cuts off
//! blocks at both edges of nearly every matrix.

use std::{collections::BTreeMap, fs, path::Path};

use burn::{
    module::{Module, ModuleVisitor, Param},
    tensor::{DType, Tensor, TensorData, backend::Backend},
};
use serde::Serialize;
use serde_json::json;
use tempfile::TempDir;

use super::tiny_checkpoints::seeded_values;
use crate::checkpoint::{
    DTypePolicy, Fp8Record, LoadOptions, LoadReport, TensorDType,
    fp8_fixture::{Matrix, Stored, write},
};

/// Rows and columns of a block, which divide hardly any axis of a tiny model.
const BLOCK: [usize; 2] = [7, 5];

/// Every floating-point parameter of a model by its path.
#[derive(Default)]
struct Parameters {
    /// Modules from the root to the current parameter.
    path: Vec<String>,
    /// Values by path.
    values: BTreeMap<String, TensorData>,
}

impl<B: Backend> ModuleVisitor<B> for Parameters {
    /// Enters a module.
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.into());
    }

    /// Leaves a module.
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }

    /// Reads one parameter.
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<B, D>>) {
        let name = self.path.join(".");
        let earlier = self
            .values
            .insert(name.clone(), parameter.val().into_data());
        assert!(earlier.is_none(), "two parameters are called {name}");
    }
}

/// Reads every parameter of `model`.
fn parameters<B: Backend, M: Module<B>>(model: &M) -> BTreeMap<String, TensorData> {
    let mut parameters = Parameters::default();
    model.visit(&mut parameters);
    parameters.values
}

/// A checkpoint folder with `tensors` and the configuration that belongs to them.
fn folder(config: &serde_json::Value, tensors: Vec<Stored>) -> TempDir {
    let root = write(&[tensors]);
    fs::write(root.path().join("config.json"), config.to_string()).unwrap();
    root
}

/// Loads a checkpoint with FP8 matrices and its twins, and compares all parameters bit for bit.
///
/// `tensors` are the names and shapes that a checkpoint of `config` stores. `load` loads a
/// folder into a new model with the family's ordinary loader.
///
/// Returns the models from FP8 and from the twin, both with F32 parameters.
pub(crate) fn assert_loads_fp8<B: Backend, M: Module<B>>(
    config: &impl Serialize,
    tensors: &[(String, Vec<usize>)],
    load: impl Fn(&Path, &LoadOptions) -> (M, LoadReport),
) -> [M; 2] {
    let [mut fp8, mut full, mut half] = [(); 3].map(|()| Vec::new());
    let mut record = Fp8Record {
        matrices: 0,
        elements: 0,
        block_size: Some(BLOCK.map(|length| length as u64)),
    };
    for (index, (name, shape)) in tensors.iter().enumerate() {
        let &[rows, columns] = shape.as_slice() else {
            let values = seeded_values(name, shape.iter().product());
            let stored = Stored::floats(name, TensorDType::BF16, shape, &values);
            for checkpoint in [&mut fp8, &mut full, &mut half] {
                checkpoint.push(stored.clone());
            }
            continue;
        };
        let scale_dtype = [TensorDType::F32, TensorDType::BF16][index % 2];
        let mut matrix = Matrix::random(index as u64, [rows, columns], Some(BLOCK), scale_dtype);
        // The fixture's scales reach 16. Weights of a model are smaller.
        for scale in &mut matrix.scales {
            *scale /= 4096.0;
        }
        fp8.extend(matrix.stored(name));
        full.push(matrix.twin(name));
        half.push(Stored::floats(
            name,
            TensorDType::BF16,
            shape,
            &matrix.values(),
        ));
        record.matrices += 1;
        record.elements += (rows * columns) as u64;
    }
    let config = serde_json::to_value(config).unwrap();
    let mut stated = config.clone();
    // A multimodal model states the settings for its language model, which is what is loaded.
    let model = match stated.get_mut("text_config") {
        Some(text) => text,
        None => &mut stated,
    };
    model["quantization_config"] = json!({"quant_method": "fp8", "weight_block_size": BLOCK});
    let fp8 = folder(&stated, fp8);

    let compare = |twin: TempDir, dtype_policy: DTypePolicy, dtype: DType| {
        let options = LoadOptions {
            dtype_policy,
            ..LoadOptions::default()
        };
        let (model, report) = load(fp8.path(), &options);
        let (expected, plain) = load(twin.path(), &options);
        assert_eq!(report.fp8, Some(record));
        assert_eq!(plain.fp8, None);
        assert!(report.is_strictly_valid());
        for ignored in [&report.unexpected, &report.allowlisted_ignored] {
            assert!(ignored.is_empty(), "no scale is left over: {ignored:?}");
        }
        assert_eq!(report.applied, plain.applied);
        let [loaded, wanted] = [&model, &expected].map(parameters::<B, M>);
        assert!(loaded.values().any(|values| values.dtype == dtype));
        assert_eq!(loaded.len(), wanted.len());
        for (name, values) in loaded {
            assert_eq!(Some(&values), wanted.get(&name), "{name}");
        }
        [model, expected]
    };
    compare(folder(&config, half), DTypePolicy::Auto, DType::BF16);
    compare(
        folder(&config, full),
        DTypePolicy::Cast(TensorDType::F32),
        DType::F32,
    )
}
