//! Checkpoints with FP8 matrices for tests, and the same checkpoints without FP8.
//!
//! The oracle of the loader's FP8 tests is a *twin*: a checkpoint that stores each matrix as
//! the F32 values which its codes and scales stand for. Whatever a mapping does with the
//! matrices, the twin must give the same parameters, bit for bit.
//!
//! The values come from the definition of the format, one weight at a time. The files are
//! written with the `safetensors` crate.

use std::{collections::BTreeMap, convert::Infallible, fs, path::Path};

use burn::tensor::{TensorData, bf16, f16};
use proptest::prelude::*;
use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
use serde_json::{Value, json};
use tempfile::TempDir;

use super::{
    CheckpointManifest, LoadOptions, Result, TensorDType, TensorSink, discover_checkpoint,
};

/// One tensor as a file stores it.
#[derive(Debug, Clone)]
pub(crate) struct Stored {
    /// Name of the tensor.
    pub(crate) name: String,
    /// Stored dtype.
    pub(crate) dtype: TensorDType,
    /// Dimensions.
    pub(crate) shape: Vec<usize>,
    /// Little-endian scalars.
    pub(crate) bytes: Vec<u8>,
}

impl Stored {
    /// Stores F32 values as `dtype`, one of the plain floats.
    pub(crate) fn floats(name: &str, dtype: TensorDType, shape: &[usize], values: &[f32]) -> Self {
        let bytes = values.iter().flat_map(|&value| match dtype {
            TensorDType::F32 => value.to_le_bytes().to_vec(),
            TensorDType::BF16 => bf16::from_f32(value).to_le_bytes().to_vec(),
            TensorDType::F16 => f16::from_f32(value).to_le_bytes().to_vec(),
            other => panic!("{other} is not a plain float of the fixtures"),
        });
        Self {
            name: name.into(),
            dtype,
            shape: shape.to_vec(),
            bytes: bytes.collect(),
        }
    }
}

/// An FP8 matrix with one scale for every block.
#[derive(Debug, Clone)]
pub(crate) struct Matrix {
    /// Rows and columns.
    pub(crate) shape: [usize; 2],
    /// Rows and columns of a block, or `None` for one scale.
    pub(crate) block: Option<[usize; 2]>,
    /// One byte per weight, in row-major order.
    pub(crate) codes: Vec<u8>,
    /// One scale per block, in row-major order.
    pub(crate) scales: Vec<f32>,
    /// Dtype in which the scales are stored, which holds them exactly.
    pub(crate) scale_dtype: TensorDType,
}

impl Matrix {
    /// Builds a matrix from random bits, with scales that `scale_dtype` holds exactly.
    ///
    /// The scales lie between `2^-12` and `2^4`, so the products cover subnormal F16 values
    /// and none is too large for F16.
    pub(crate) fn random(
        seed: u64,
        shape: [usize; 2],
        block: Option<[usize; 2]>,
        scale_dtype: TensorDType,
    ) -> Self {
        // xorshift64, which must not start at zero.
        let mut state = seed | 1 << 63;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as u32
        };
        let codes = (0..shape[0] * shape[1])
            .map(|_| match next() as u8 {
                nan @ (0x7F | 0xFF) => nan - 1,
                code => code,
            })
            .collect();
        let mantissa_bits = match scale_dtype {
            TensorDType::F32 => 23,
            TensorDType::BF16 => 7,
            TensorDType::F16 => 10,
            TensorDType::F8_E8M0 => 0,
            other => panic!("FP8 scales are not stored as {other}"),
        };
        let [grid_rows, grid_columns] = grid(shape, block);
        let scales = (0..grid_rows * grid_columns)
            .map(|_| {
                let exponent = 127 - 12 + next() % 16;
                let mantissa = next() & 0x7F_FFFF & !(0x7F_FFFF >> mantissa_bits);
                f32::from_bits(exponent << 23 | mantissa)
            })
            .collect();
        Self {
            shape,
            block,
            codes,
            scales,
            scale_dtype,
        }
    }

    /// Returns the tensor with the codes.
    pub(crate) fn stored_codes(&self, name: &str) -> Stored {
        Stored {
            name: name.into(),
            dtype: TensorDType::F8_E4M3,
            shape: self.shape.to_vec(),
            bytes: self.codes.clone(),
        }
    }

    /// Returns the tensor with the scales, whose shape is the grid of the blocks.
    pub(crate) fn stored_scales(&self, name: &str) -> Stored {
        let shape = grid(self.shape, self.block);
        if self.scale_dtype != TensorDType::F8_E8M0 {
            return Stored::floats(name, self.scale_dtype, &shape, &self.scales);
        }
        Stored {
            name: name.into(),
            dtype: TensorDType::F8_E8M0,
            shape: shape.to_vec(),
            // The biased exponent of a power of two is its E8M0 code.
            bytes: self
                .scales
                .iter()
                .map(|scale| (scale.to_bits() >> 23) as u8)
                .collect(),
        }
    }

    /// Returns both tensors, the scales as `<name>_scale_inv`.
    pub(crate) fn stored(&self, name: &str) -> [Stored; 2] {
        [
            self.stored_codes(name),
            self.stored_scales(&format!("{name}_scale_inv")),
        ]
    }

    /// Returns what the pair stands for: every code's value times its block's scale, in F32.
    pub(crate) fn values(&self) -> Vec<f32> {
        let [rows, columns] = self.shape;
        let [block_rows, block_columns] = self.block.unwrap_or(self.shape);
        let grid_columns = columns.div_ceil(block_columns);
        (0..rows * columns)
            .map(|index| {
                let (row, column) = (index / columns, index % columns);
                let scale = self.scales[row / block_rows * grid_columns + column / block_columns];
                code_value(self.codes[index]) * scale
            })
            .collect()
    }

    /// Returns the tensor with the values in F32, as the twin stores it.
    pub(crate) fn twin(&self, name: &str) -> Stored {
        Stored::floats(name, TensorDType::F32, &self.shape, &self.values())
    }
}

/// Returns the grid of a matrix: one entry for every block, whole or cut off.
fn grid(shape: [usize; 2], block: Option<[usize; 2]>) -> [usize; 2] {
    let block = block.unwrap_or(shape);
    [shape[0].div_ceil(block[0]), shape[1].div_ceil(block[1])]
}

/// Returns the value of an E4M3 code by its definition; exact in F32.
pub(crate) fn code_value(code: u8) -> f32 {
    let (exponent, fraction) = (i32::from(code >> 3 & 15), f32::from(code & 7) / 8.0);
    let magnitude = if exponent == 0 {
        2_f32.powi(-6) * fraction
    } else {
        2_f32.powi(exponent - 7) * (1.0 + fraction)
    };
    if code >= 128 { -magnitude } else { magnitude }
}

/// Block sizes that divide the axes, cut blocks off, or are larger than the matrix.
pub(crate) fn any_block() -> impl Strategy<Value = Option<[usize; 2]>> {
    prop_oneof![1 => Just(None), 5 => [1_usize..12, 1_usize..12].prop_map(Some)]
}

/// Every dtype in which scales are stored.
pub(crate) fn any_scale_dtype() -> impl Strategy<Value = TensorDType> {
    prop::sample::select(vec![
        TensorDType::F32,
        TensorDType::BF16,
        TensorDType::F16,
        TensorDType::F8_E8M0,
    ])
}

/// Writes a checkpoint into a new folder: one file, or shards with an index.
///
/// The index declares the stored bytes.
pub(crate) fn write(shards: &[Vec<Stored>]) -> TempDir {
    let root = TempDir::new().unwrap();
    if let [tensors] = shards {
        write_file(&root.path().join("model.safetensors"), tensors);
        return root;
    }
    let mut weight_map = BTreeMap::new();
    for (index, tensors) in shards.iter().enumerate() {
        let file = format!("model-{:05}-of-{:05}.safetensors", index + 1, shards.len());
        write_file(&root.path().join(&file), tensors);
        weight_map.extend(tensors.iter().map(|tensor| (&tensor.name, file.clone())));
    }
    let bytes: usize = shards
        .iter()
        .flatten()
        .map(|tensor| tensor.bytes.len())
        .sum();
    let index = json!({"metadata": {"total_size": bytes}, "weight_map": weight_map});
    fs::write(
        root.path().join("model.safetensors.index.json"),
        index.to_string(),
    )
    .unwrap();
    root
}

/// Writes one SafeTensors file.
fn write_file(path: &Path, tensors: &[Stored]) {
    let views = tensors.iter().map(|tensor| {
        let dtype: Dtype = serde_json::from_value(json!(tensor.dtype.as_str())).unwrap();
        let view = TensorView::new(dtype, tensor.shape.clone(), &tensor.bytes).unwrap();
        (&tensor.name, view)
    });
    serialize_to_file(views, None, path).unwrap();
}

/// States a block size in the checkpoint's `config.json`, as published ones do.
pub(crate) fn state_block(root: &TempDir, block: Option<[usize; 2]>) {
    let settings: Value = json!({"quant_method": "fp8", "weight_block_size": block});
    let config = json!({"quantization_config": settings});
    fs::write(root.path().join("config.json"), config.to_string()).unwrap();
}

/// Writes a checkpoint, states its block size, and discovers it.
pub(crate) fn discover(
    shards: &[Vec<Stored>],
    block: Option<[usize; 2]>,
) -> (TempDir, CheckpointManifest) {
    let root = write(shards);
    state_block(&root, block);
    let manifest = try_discover(&root).unwrap();
    (root, manifest)
}

/// Discovers the checkpoint in `root` with the ordinary options.
pub(crate) fn try_discover(root: &TempDir) -> Result<CheckpointManifest> {
    discover_checkpoint(root.path(), &LoadOptions::default())
}

/// A model that keeps every parameter and alias it is given.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Parameters {
    /// Installed tensors by target name.
    pub(crate) tensors: BTreeMap<String, TensorData>,
    /// Owners of the aliases by alias name.
    pub(crate) aliases: BTreeMap<String, String>,
}

impl TensorSink for Parameters {
    /// Keeping a tensor cannot fail.
    type Error = Infallible;

    /// Keeps one tensor, which must not have been there before.
    fn write_tensor(
        &mut self,
        target: &str,
        data: TensorData,
    ) -> std::result::Result<(), Infallible> {
        assert!(
            self.tensors.insert(target.into(), data).is_none(),
            "{target}"
        );
        Ok(())
    }

    /// Keeps one alias, whose owner must be there already.
    fn alias_tensor(&mut self, target: &str, source: &str) -> std::result::Result<(), Infallible> {
        assert!(self.tensors.contains_key(source), "{target} -> {source}");
        self.aliases.insert(target.into(), source.into());
        Ok(())
    }
}
