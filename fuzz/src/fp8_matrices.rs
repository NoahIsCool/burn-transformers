//! FP8 matrices of a generated checkpoint against a naive decoder.
//!
//! The harness writes a checkpoint with one or two matrices in `F8_E4M3`, the scales of their
//! blocks, and an ordinary vector. It loads the files through discovery, planning, and
//! execution, and predicts the whole outcome from the definition of the format:
//!
//! - **Refusals.** Loading must fail exactly if the block size in `config.json` is neither
//!   `null` nor two positive integers, the size for the whole model contradicts the one in its
//!   `text_config`, the index declares neither the stored bytes nor two bytes for each
//!   element, or a matrix breaks a rule of [`Matrix::values`]: its scales are missing or
//!   stored under both names, it has another rank or an empty axis, the scales have an
//!   unsuitable dtype or do not form the grid of its blocks, a scale is negative or gives an
//!   infinite product, or a code is NaN.
//! - **Values.** Otherwise every parameter must hold the value of each code times the scale
//!   of its block, rounded to F32 and from there to its own dtype, also after a transposition
//!   or a split. The oracle computes in `f64`, where these products are exact, and shares no
//!   code with the loader. The report must count the matrices and their weights.

use std::{collections::BTreeMap, convert::Infallible, fs, path::Path};

use burn::tensor::{DType, TensorData};
use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;
use transformers::checkpoint::{
    CheckpointManifest, DTypePolicy, ExpectedTensor, LoadOptions, LoadReport, MappingPlan,
    TensorDType, TensorSink, build_load_plan, execute_local_load_plan,
};

use crate::Bytes;

/// Block size of a checkpoint that states none.
const USUAL_BLOCK: [u64; 2] = [128, 128];
/// Values of `weight_block_size` that are refused.
const INVALID_BLOCKS: [&str; 8] = [
    "128",
    "[2]",
    "[2,3,4]",
    "[0,3]",
    "[2,-3]",
    "[2.5,3]",
    "[\"2\",3]",
    "true",
];
/// Usable scales at the edges of F32: zero, subnormal ones, and the largest one.
const USABLE_SCALES: [u32; 6] = [0, 1, 0x007F_FFFF, 0x0080_0000, 0x7B00_0000, 0x7B12_4924];
/// Scales that are too large, infinite, NaN, or negative.
const UNUSABLE_SCALES: [u32; 8] = [
    0x7B12_4925,
    0x7F7F_FFFF,
    0x7F80_0000,
    0x7F80_0001,
    0x7FC0_0000,
    0x8000_0000,
    0xBF80_0000,
    0xFF80_0000,
];

/// A tensor as a file stores it.
#[derive(Debug, Clone)]
struct Stored {
    /// Name of the tensor.
    name: String,
    /// Stored dtype.
    dtype: Dtype,
    /// Dimensions.
    shape: Vec<usize>,
    /// Little-endian scalars.
    bytes: Vec<u8>,
}

impl Stored {
    /// The numbers of a tensor of scales, or `None` for a dtype that does not hold scales.
    fn scales(&self) -> Option<Vec<f64>> {
        let words = || {
            let words = self.bytes.as_chunks::<2>().0.iter();
            words.map(|&bytes| u16::from_le_bytes(bytes))
        };
        Some(match self.dtype {
            Dtype::F32 => (self.bytes.as_chunks::<4>().0.iter())
                .map(|&bytes| f64::from(f32::from_le_bytes(bytes)))
                .collect(),
            // BF16 is the upper half of an F32.
            Dtype::BF16 => words()
                .map(|word| f64::from(f32::from_bits(u32::from(word) << 16)))
                .collect(),
            Dtype::F16 => words().map(half_value).collect(),
            Dtype::F8_E8M0 => (self.bytes.iter())
                .map(|&code| match code {
                    255 => f64::NAN,
                    _ => 2_f64.powi(i32::from(code) - 127),
                })
                .collect(),
            _ => return None,
        })
    }
}

/// The value of an F16 pattern by its definition.
fn half_value(bits: u16) -> f64 {
    let (exponent, fraction) = (i32::from(bits >> 10 & 31), f64::from(bits & 1023) / 1024.0);
    let magnitude = match exponent {
        0 => 2_f64.powi(-14) * fraction,
        31 if fraction == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => 2_f64.powi(exponent - 15) * (1.0 + fraction),
    };
    if bits >> 15 == 1 {
        -magnitude
    } else {
        magnitude
    }
}

/// The value of an E4M3 code by its definition, or `None` for the two NaN codes.
fn code_value(code: u8) -> Option<f64> {
    let (exponent, fraction) = (i32::from(code >> 3 & 15), f64::from(code & 7) / 8.0);
    let magnitude = match code & 127 {
        127 => return None,
        0..8 => 2_f64.powi(-6) * fraction,
        _ => 2_f64.powi(exponent - 7) * (1.0 + fraction),
    };
    Some(if code >> 7 == 1 {
        -magnitude
    } else {
        magnitude
    })
}

/// Rounds an F32 value to the nearest number of `dtype`, a tie to the even one.
fn rounded(value: f64, dtype: TensorDType) -> f64 {
    // Significant bits, exponent of the smallest normal number, and that of infinity.
    let (digits, lowest, highest) = match dtype {
        TensorDType::BF16 => (8, -126, 128),
        TensorDType::F16 => (11, -14, 16),
        _ => return value,
    };
    // Every F32 value but zero is a normal `f64`, whose exponent field is exact.
    let exponent = (value.to_bits() >> 52 & 0x7FF) as i32 - 1023;
    let step = 2_f64.powi(exponent.max(lowest) - digits + 1);
    let nearest = (value / step).round_ties_even() * step;
    if nearest.abs() >= 2_f64.powi(highest) {
        f64::INFINITY.copysign(value)
    } else {
        nearest
    }
}

/// What a mapping does with a matrix.
#[derive(Debug, Clone, Copy)]
enum Operation {
    /// Renames it.
    Rename,
    /// Exchanges rows and columns.
    Transpose,
    /// Gives the first rows to one parameter and the others to another.
    Split(
        /// Number of rows of the first parameter.
        usize,
    ),
}

/// One matrix in FP8 with the tensors that could hold its scales.
#[derive(Debug, Clone)]
struct Matrix {
    /// The codes.
    codes: Stored,
    /// The tensor `<name>_scale_inv`, if there is one.
    suffixed: Option<Stored>,
    /// The tensor `<stem>.scale`, if there is one.
    sibling: Option<Stored>,
    /// What becomes of the matrix.
    operation: Operation,
}

impl Matrix {
    /// Draws a matrix of up to 8 × 8 weights with a grid for `block`, and at most one defect.
    fn decode(bytes: &mut Bytes<'_>, name: &str, block: Option<[u64; 2]>) -> Self {
        let mut extent = || match bytes.byte() {
            250.. => 0,
            other => 1 + usize::from(other) % 8,
        };
        let (rows, columns) = (extent(), extent());
        let mut shape = vec![rows, columns];
        let grid = |length: usize, axis: usize| match block {
            Some(size) => (length as u64).div_ceil(size[axis]) as usize,
            None => 1,
        };
        let mut scale_shape = vec![grid(rows, 0), grid(columns, 1)];
        if block.is_none() {
            // One scale is a scalar, a list, or a matrix.
            scale_shape.truncate(bytes.below(3));
        }
        let defect = bytes.byte();
        match defect {
            200..205 => shape = vec![rows * columns],
            205..210 => shape.push(1),
            210..215 => scale_shape.push(1),
            215..220 => scale_shape = vec![grid(rows, 0) + 1, grid(columns, 1)],
            220..225 => scale_shape = vec![grid(columns, 1), grid(rows, 0)],
            _ => {}
        }

        let mut codes: Vec<u8> = (0..rows * columns)
            .map(|_| match bytes.byte() {
                nan @ (127 | 255) => nan - 1,
                code => code,
            })
            .collect();
        if let (225..230, Some(position)) = (defect, usize::from(defect).checked_rem(codes.len())) {
            codes[position] |= 127;
        }

        let dtype = match defect {
            230 => Dtype::F64,
            231 => Dtype::U8,
            _ => bytes.pick(&[Dtype::F32, Dtype::BF16, Dtype::F16, Dtype::F8_E8M0]),
        };
        let count = scale_shape.iter().product();
        let mut words: Vec<u32> = (0..count).map(|_| usable_scale(bytes)).collect();
        if let (232..240, Some(position)) = (defect, usize::from(defect).checked_rem(count)) {
            words[position] = UNUSABLE_SCALES[usize::from(defect - 232)];
        }
        let scales = |name: String| Stored {
            name,
            dtype,
            shape: scale_shape.clone(),
            bytes: words
                .iter()
                .flat_map(|&word| stored_scale(word, dtype))
                .collect(),
        };
        let (suffixed, sibling) = match defect {
            240..243 => (false, false),
            243..246 => (true, true),
            _ => (defect.is_multiple_of(2), !defect.is_multiple_of(2)),
        };
        let operation = match bytes.below(3) {
            _ if shape.len() != 2 => Operation::Rename,
            1 => Operation::Transpose,
            2 if rows > 1 => Operation::Split(1 + bytes.below(rows - 1)),
            _ => Operation::Rename,
        };
        Self {
            codes: Stored {
                name: format!("{name}.weight"),
                dtype: Dtype::F8_E4M3,
                shape,
                bytes: codes,
            },
            suffixed: suffixed.then(|| scales(format!("{name}.weight_scale_inv"))),
            sibling: sibling.then(|| scales(format!("{name}.scale"))),
            operation,
        }
    }

    /// The weights in row-major order as F32 values, or `None` if the matrix must be refused.
    fn values(&self, block: Option<[u64; 2]>) -> Option<Vec<f64>> {
        let stored = match (&self.suffixed, &self.sibling) {
            (Some(scales), None) | (None, Some(scales)) => scales,
            _ => return None,
        };
        let &[rows, columns] = self.codes.shape.as_slice() else {
            return None;
        };
        if rows == 0 || columns == 0 {
            return None;
        }
        let size = block.unwrap_or([rows as u64, columns as u64]);
        let grid = [
            (rows as u64).div_ceil(size[0]) as usize,
            (columns as u64).div_ceil(size[1]) as usize,
        ];
        let fits = match block {
            Some(_) => stored.shape == grid,
            None => stored.shape.len() < 3 && stored.shape.iter().all(|&length| length == 1),
        };
        let scales = stored.scales().filter(|_| fits)?;
        let usable =
            |&scale: &f64| scale.is_sign_positive() && ((448.0 * scale) as f32).is_finite();
        if !scales.iter().all(usable) {
            return None;
        }
        (0..rows * columns)
            .map(|index| {
                let row = (index / columns) as u64 / size[0];
                let column = (index % columns) as u64 / size[1];
                let scale = scales[row as usize * grid[1] + column as usize];
                // Four and 24 significant bits: the product is exact, and rounded once.
                Some(f64::from(
                    (code_value(self.codes.bytes[index])? * scale) as f32,
                ))
            })
            .collect()
    }

    /// Adds the operation to a mapping, and returns the shapes of its targets.
    fn map(&self, mapping: &mut MappingPlan) -> Vec<ExpectedTensor> {
        let (source, shape) = (&self.codes.name, &self.codes.shape);
        let shape: Vec<u64> = shape.iter().map(|&length| length as u64).collect();
        let target = |part: usize| format!("{source}.{part}");
        match self.operation {
            Operation::Rename => {
                mapping.map(source, target(0));
                vec![ExpectedTensor::new(target(0), shape)]
            }
            Operation::Transpose => {
                mapping.transpose_2d(source, target(0));
                vec![ExpectedTensor::new(target(0), [shape[1], shape[0]])]
            }
            Operation::Split(cut) => {
                let parts = [cut as u64, shape[0] - cut as u64];
                mapping.split(source, 0, [(target(0), parts[0]), (target(1), parts[1])]);
                let part = |index| ExpectedTensor::new(target(index), [parts[index], shape[1]]);
                vec![part(0), part(1)]
            }
        }
    }

    /// The shapes and values of the parameters that [`Self::map`] names.
    fn parameters(&self, values: &[f64]) -> Vec<(String, Vec<usize>, Vec<f64>)> {
        let (rows, columns) = (self.codes.shape[0], self.codes.shape[1]);
        let target = |part: usize| format!("{}.{part}", self.codes.name);
        match self.operation {
            Operation::Rename => vec![(target(0), vec![rows, columns], values.to_vec())],
            Operation::Transpose => {
                let turned = (0..rows * columns)
                    .map(|index| values[index % rows * columns + index / rows])
                    .collect();
                vec![(target(0), vec![columns, rows], turned)]
            }
            Operation::Split(cut) => {
                let (upper, lower) = values.split_at(cut * columns);
                vec![
                    (target(0), vec![cut, columns], upper.to_vec()),
                    (target(1), vec![rows - cut, columns], lower.to_vec()),
                ]
            }
        }
    }
}

/// Draws the F32 pattern of a usable scale: mostly from `2^-12` to `2^4`, sometimes an edge.
fn usable_scale(bytes: &mut Bytes<'_>) -> u32 {
    let word = u32::from_le_bytes([bytes.byte(), bytes.byte(), bytes.byte(), 0]);
    match bytes.byte() {
        240.. => USABLE_SCALES[word as usize % USABLE_SCALES.len()],
        other => 0x3980_0000 + (u32::from(other % 8) << 24 | word),
    }
}

/// Stores the scale that an F32 pattern stands for, cut to the digits of `dtype`.
fn stored_scale(word: u32, dtype: Dtype) -> Vec<u8> {
    match dtype {
        Dtype::F64 => f64::from(f32::from_bits(word)).to_le_bytes().to_vec(),
        Dtype::F32 => word.to_le_bytes().to_vec(),
        Dtype::BF16 => ((word >> 16) as u16).to_le_bytes().to_vec(),
        Dtype::F16 => {
            // The exponent moves from bias 127 to bias 15; what F16 cannot hold becomes its
            // zero or its infinity.
            let (sign, exponent) = (word >> 16 & 0x8000, (word >> 23 & 255) as i32 - 112);
            let magnitude = match exponent {
                1..31 => (exponent as u32) << 10 | word >> 13 & 1023,
                31.. => 31 << 10,
                _ => 0,
            };
            ((sign | magnitude) as u16).to_le_bytes().to_vec()
        }
        // The exponent field of an F32 is the E8M0 code.
        _ => vec![(word >> 23) as u8],
    }
}

/// One generated checkpoint and how it is loaded.
#[derive(Debug)]
struct Case {
    /// Content of `config.json`, if there is one.
    config: Option<String>,
    /// The block size that applies (`None` inside is one scale for each matrix), or `None` if
    /// the stated one is refused.
    block: Option<Option<[u64; 2]>>,
    /// One or two matrices.
    matrices: Vec<Matrix>,
    /// A vector that is not in FP8.
    vector: Stored,
    /// Bit `n` says which of two files the `n`-th tensor lies in; `None` is a single file.
    places: Option<u8>,
    /// Selects the total size in the index, see [`Self::declared_total`].
    total: u8,
    /// Dtype policy of the load.
    policy: DTypePolicy,
}

impl Case {
    /// Decodes a case. Every byte string is one.
    fn decode(bytes: &mut Bytes<'_>) -> Self {
        let settings = |value: &str| {
            let method = r#""quant_method":"fp8""#;
            format!(r#""quantization_config":{{{method},"weight_block_size":{value}}}"#)
        };
        let stated = |value: &str| Some(format!("{{{}}}", settings(value)));
        let (config, block) = match bytes.byte() {
            0..8 => (None, Some(Some(USUAL_BLOCK))),
            8..16 => {
                // The language model inside a multimodal one states the size, alone, beside
                // the same size for the whole model, or beside another one.
                let size = [1 + bytes.below(9) as u64, 1 + bytes.below(9) as u64];
                let text = settings(&json!(size).to_string());
                let (whole, agree) = match bytes.below(3) {
                    0 => (String::new(), true),
                    1 => (format!("{text},"), true),
                    _ => (settings("null") + ",", false),
                };
                let config = format!(r#"{{{whole}"text_config":{{{text}}}}}"#);
                (Some(config), agree.then_some(Some(size)))
            }
            16..24 => (Some("{}".into()), Some(Some(USUAL_BLOCK))),
            24..32 => (
                Some(r#"{"quantization_config":{"quant_method":"fp8"}}"#.into()),
                Some(Some(USUAL_BLOCK)),
            ),
            32..64 => (stated("null"), Some(None)),
            other @ 64..72 => (stated(INVALID_BLOCKS[usize::from(other - 64)]), None),
            _ => {
                let size = [1 + bytes.below(9) as u64, 1 + bytes.below(9) as u64];
                (stated(&json!(size).to_string()), Some(Some(size)))
            }
        };
        let policy = match bytes.below(5) {
            0 => DTypePolicy::Auto,
            1 => DTypePolicy::Preserve,
            2 => DTypePolicy::Cast(TensorDType::F32),
            3 => DTypePolicy::Cast(TensorDType::F16),
            _ => DTypePolicy::Cast(TensorDType::BF16),
        };
        let places = bytes.flag().then(|| bytes.byte());
        let total = bytes.byte();
        // Three numbers that BF16 holds.
        let vector =
            [1.5_f32, -0.0, 3.0e-5].map(|value| f32::from_bits(value.to_bits() >> 16 << 16));
        let in_bf16 = bytes.flag();
        let vector = Stored {
            name: "norm.weight".into(),
            dtype: if in_bf16 { Dtype::BF16 } else { Dtype::F32 },
            shape: vec![3],
            bytes: vector
                .iter()
                .flat_map(|value| value.to_le_bytes()[if in_bf16 { 2 } else { 0 }..].to_vec())
                .collect(),
        };
        let count = 1 + bytes.below(2);
        let matrices = ["a", "b"][..count]
            .iter()
            .map(|name| Matrix::decode(bytes, name, block.unwrap_or(Some(USUAL_BLOCK))))
            .collect();
        Self {
            config,
            block,
            matrices,
            vector,
            places,
            total,
            policy,
        }
    }

    /// Every tensor of the checkpoint.
    fn tensors(&self) -> Vec<&Stored> {
        let matrices = self.matrices.iter().flat_map(|matrix| {
            [
                Some(&matrix.codes),
                matrix.suffixed.as_ref(),
                matrix.sibling.as_ref(),
            ]
        });
        matrices.flatten().chain([&self.vector]).collect()
    }

    /// Bytes of all tensors, and two bytes for each of their elements.
    fn totals(&self) -> [u64; 2] {
        let tensors = self.tensors();
        let stored: usize = tensors.iter().map(|tensor| tensor.bytes.len()).sum();
        let elements = |tensor: &&Stored| tensor.shape.iter().product::<usize>();
        let elements: usize = tensors.iter().map(elements).sum();
        [stored as u64, 2 * elements as u64]
    }

    /// The total size that the index declares, if it declares one.
    fn declared_total(&self) -> Option<u64> {
        let [stored, by_elements] = self.totals();
        match self.total {
            0..100 => Some(stored),
            100..200 => Some(by_elements),
            200..230 => None,
            // A few bytes less or more.
            other => Some((stored + u64::from(other)).saturating_sub(240)),
        }
    }

    /// Writes the files into a folder.
    fn write(&self, root: &Path) {
        if let Some(config) = &self.config {
            fs::write(root.join("config.json"), config).expect("write the configuration");
        }
        let write = |file: &str, tensors: &[&Stored]| {
            let views = tensors.iter().map(|tensor| {
                let view = TensorView::new(tensor.dtype, tensor.shape.clone(), &tensor.bytes);
                (&tensor.name, view.expect("consistent tensors"))
            });
            let bytes = safetensors::serialize(views, None).expect("tensors serialize");
            fs::write(root.join(file), bytes).expect("write a shard");
        };
        let tensors = self.tensors();
        let Some(places) = self.places else {
            return write("model.safetensors", &tensors);
        };
        let mut weight_map = BTreeMap::new();
        for shard in 0..2 {
            let file = format!("model-{shard}.safetensors");
            let own: Vec<_> = (tensors.iter().enumerate())
                .filter(|(index, _)| places >> index & 1 == shard)
                .map(|(_, tensor)| *tensor)
                .collect();
            write(&file, &own);
            weight_map.extend(own.iter().map(|tensor| (&tensor.name, file.clone())));
        }
        let mut metadata = json!({});
        if let Some(total) = self.declared_total() {
            metadata["total_size"] = json!(total);
        }
        let index = json!({"metadata": metadata, "weight_map": weight_map});
        let path = root.join("model.safetensors.index.json");
        fs::write(path, index.to_string()).expect("write the index");
    }

    /// Dtypes of the matrices and of the vector in the loaded model.
    fn target_dtypes(&self) -> [TensorDType; 2] {
        match self.policy {
            DTypePolicy::Cast(dtype) => [dtype; 2],
            DTypePolicy::Preserve if self.vector.dtype == Dtype::F32 => {
                [TensorDType::BF16, TensorDType::F32]
            }
            // `Auto` converts the vector too, because no weight is in BF16 without it.
            _ => [TensorDType::BF16; 2],
        }
    }

    /// Shape, dtype, and values of every parameter, or `None` if loading must fail.
    fn expected(&self) -> Option<BTreeMap<String, Parameter>> {
        let block = self.block?;
        let declared = self.declared_total().filter(|_| self.places.is_some());
        if declared.is_some_and(|total| !self.totals().contains(&total)) {
            return None;
        }
        let [dtype, vector_dtype] = self.target_dtypes();
        let mut parameters = BTreeMap::new();
        let mut expect = |name: String, dtype: TensorDType, shape: Vec<usize>, values: &[f64]| {
            let bits = values.iter().map(|&value| rounded(value, dtype).to_bits());
            let parameter = Parameter {
                dtype: storage(dtype),
                shape,
                bits: bits.collect(),
            };
            parameters.insert(name, parameter);
        };
        for matrix in &self.matrices {
            for (name, shape, values) in matrix.parameters(&matrix.values(block)?) {
                expect(name, dtype, shape, &values);
            }
        }
        let vector = self.vector.scales().expect("the vector has a float dtype");
        expect("norm".into(), vector_dtype, vec![3], &vector);
        Some(parameters)
    }

    /// Loads the files of a folder, or returns `None` if the loader refuses them.
    fn load(&self, root: &Path) -> Option<(Parameters, LoadReport)> {
        let options = LoadOptions {
            dtype_policy: self.policy,
            ..LoadOptions::default()
        };
        let manifest = CheckpointManifest::discover(root, &options).ok()?;
        let mut mapping = MappingPlan::new();
        mapping.map("norm.weight", "norm");
        let mut expected = vec![ExpectedTensor::new("norm", [3])];
        for matrix in &self.matrices {
            expected.extend(matrix.map(&mut mapping));
        }
        let plan = build_load_plan(&manifest, &expected, &mapping, &options).ok()?;
        let mut parameters = Parameters::default();
        let outcome = execute_local_load_plan(&manifest, &plan, &mut parameters).ok()?;
        let stats = &outcome.stats;
        assert_eq!(stats.source_reads, 2 * self.matrices.len() as u64 + 1);
        assert_eq!(stats.source_payload_bytes, self.totals()[0]);
        assert!(stats.peak_host_staging_bytes <= plan.memory.peak_host_staging_bytes);
        Some((parameters, outcome.report))
    }
}

/// Burn's dtype for a stored one.
fn storage(dtype: TensorDType) -> DType {
    match dtype {
        TensorDType::BF16 => DType::BF16,
        TensorDType::F16 => DType::F16,
        _ => DType::F32,
    }
}

/// One loaded parameter in a form that compares exactly.
#[derive(Debug, PartialEq)]
struct Parameter {
    /// Burn's dtype.
    dtype: DType,
    /// Dimensions.
    shape: Vec<usize>,
    /// `f64` patterns of the values, which tell the two zeros apart.
    bits: Vec<u64>,
}

/// A model that keeps every parameter it is given.
#[derive(Debug, Default)]
struct Parameters(
    /// Parameters by name.
    BTreeMap<String, Parameter>,
);

impl TensorSink for Parameters {
    /// Keeping a tensor cannot fail.
    type Error = Infallible;

    /// Keeps one tensor, which must not have been there before.
    fn write_tensor(&mut self, target: &str, data: TensorData) -> Result<(), Infallible> {
        let parameter = Parameter {
            dtype: data.dtype,
            shape: data.shape.to_vec(),
            bits: data.iter::<f64>().map(f64::to_bits).collect(),
        };
        assert!(
            self.0.insert(target.into(), parameter).is_none(),
            "{target}"
        );
        Ok(())
    }

    /// No mapping of this harness has an alias.
    fn alias_tensor(&mut self, target: &str, source: &str) -> Result<(), Infallible> {
        panic!("unexpected alias {target} of {source}")
    }
}

/// Loads one generated checkpoint and compares the outcome with the prediction.
///
/// The input holds, in this order: the block size (one to four bytes), the dtype policy,
/// whether there are two files and then the file of each tensor, the total size, the dtype of
/// the vector, and the number of matrices. Each matrix follows with its extents, the rank of a
/// single scale, a defect, one byte for each code, the dtype of the scales, four bytes for each
/// scale, and its operation.
///
/// Returns whether the checkpoint was loaded, so that tests can show that both outcomes occur.
pub fn exercise(input: &[u8]) -> bool {
    let case = Case::decode(&mut Bytes::new(input));
    let directory = tempfile::tempdir().expect("create a checkpoint folder");
    case.write(directory.path());
    let expected = case.expected();
    let loaded = case.load(directory.path());
    assert_eq!(loaded.is_some(), expected.is_some(), "{case:?}");
    let (Some((parameters, report)), Some(expected)) = (loaded, expected) else {
        return false;
    };
    assert_eq!(parameters.0, expected, "{case:?}");
    let record = report.fp8.expect("the report counts the matrices");
    let weights: usize = case.matrices.iter().map(|m| m.codes.bytes.len()).sum();
    assert_eq!(record.matrices, case.matrices.len() as u64);
    assert_eq!(record.elements, weights as u64);
    assert_eq!(Some(record.block_size), case.block);
    true
}

#[cfg(test)]
#[path = "fp8_matrices_tests.rs"]
mod tests;
