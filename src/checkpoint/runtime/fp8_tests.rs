//! Loading of FP8 checkpoints: every transformation, dtype, and source, and every refusal.
//!
//! What a plan must deliver comes from the checkpoint's twin, which stores the decoded
//! matrices in F32 (see [`fp8_fixture`](crate::checkpoint::fp8_fixture)).

use std::{collections::BTreeMap, convert::Infallible};

use burn::tensor::{DType, TensorData};
use proptest::prelude::*;

use super::super::{
    ExecutionFailure, ExecutionFailureCause, ExecutionOutcome, LocalShardSource, SourceStats,
    execute_load_plan, execute_load_plan_with_overrides, execute_local_load_plan,
};
use super::*;
use crate::checkpoint::{
    CheckpointManifest, DTypePolicy, ExpectedTensor, IndexTensorAlias, KeyMatcher, LoadOptions,
    LoadPlan, MappingPlan, PlannedTensorEquivalence, PlannedTransform, build_load_plan,
    fp8_fixture::{Matrix, Parameters, Stored, any_block, any_scale_dtype, code_value, discover},
};

/// A matrix whose blocks are cut off at both edges.
fn matrix(scale_dtype: TensorDType) -> Matrix {
    Matrix::random(7, [5, 7], Some([2, 3]), scale_dtype)
}

/// Options that give every parameter one dtype.
fn cast(dtype: TensorDType) -> LoadOptions {
    LoadOptions {
        dtype_policy: DTypePolicy::Cast(dtype),
        ..LoadOptions::default()
    }
}

/// Loads `a.weight` as the parameter `p`, and gives the plan with it.
fn single(manifest: &CheckpointManifest, shape: [usize; 2], options: &LoadOptions) -> LoadPlan {
    let mut mapping = MappingPlan::new();
    mapping.map("a.weight", "p");
    let expected = [ExpectedTensor::new("p", shape.map(|length| length as u64))];
    build_load_plan(manifest, &expected, &mapping, options).unwrap()
}

/// A mapping with every transformation, and what it expects of a checkpoint that
/// [`every_transformation`] built.
fn mapping_with_every_transformation(
    [rows, columns]: [usize; 2],
    extra: usize,
) -> (MappingPlan, Vec<ExpectedTensor>) {
    let mut mapping = MappingPlan::new();
    let mut expected = Vec::new();
    let mut expect = |name: &str, shape: [usize; 2]| {
        expected.push(ExpectedTensor::new(name, shape.map(|length| length as u64)));
    };
    mapping.map("same", "same").alias("same", "tied");
    expect("same", [rows, columns]);
    expect("tied", [rows, columns]);
    mapping.map("before", "renamed");
    expect("renamed", [rows, columns]);
    mapping.transpose_2d("turned", "transposed");
    expect("transposed", [columns, rows]);
    let sections = |first: &str, second: &str, length: usize| {
        [(first.into(), length as u64), (second.into(), extra as u64)]
    };
    mapping.split("rows", 0, sections("rows.0", "rows.1", rows));
    expect("rows.0", [rows, columns]);
    expect("rows.1", [extra, columns]);
    mapping.split("columns", 1, sections("columns.0", "columns.1", columns));
    expect("columns.0", [rows, columns]);
    expect("columns.1", [rows, extra]);
    mapping.concatenate(["top".into(), "bottom".into()], "stacked", 0);
    expect("stacked", [rows + extra, columns]);
    mapping.concatenate(["left".into(), "right".into()], "beside", 1);
    expect("beside", [rows, columns + extra]);
    (mapping, expected)
}

/// An FP8 checkpoint for [`mapping_with_every_transformation`], and its twin.
///
/// The tensor `right` is stored as BF16 beside FP8 matrices, and as F32 in the twin.
fn every_transformation(
    seed: u64,
    [rows, columns]: [usize; 2],
    extra: usize,
    block: Option<[usize; 2]>,
    scale_dtype: TensorDType,
) -> ([Vec<Stored>; 2], Vec<Stored>) {
    let shapes = [
        ("same", [rows, columns]),
        ("before", [rows, columns]),
        ("turned", [rows, columns]),
        ("rows", [rows + extra, columns]),
        ("columns", [rows, columns + extra]),
        ("top", [rows, columns]),
        ("bottom", [extra, columns]),
        ("left", [rows, columns]),
    ];
    let mut shards = [Vec::new(), Vec::new()];
    let mut twin = Vec::new();
    for (index, (name, shape)) in shapes.into_iter().enumerate() {
        let matrix = Matrix::random(seed.wrapping_add(index as u64), shape, block, scale_dtype);
        // Either tensor of a pair can come first, and they can lie in different files.
        let place = seed >> (2 * index);
        for (bit, tensor) in matrix.stored(name).into_iter().enumerate() {
            shards[(place >> bit & 1) as usize].push(tensor);
        }
        twin.push(matrix.twin(name));
    }
    let values: Vec<_> = (0..rows * extra).map(|value| value as f32 - 3.5).collect();
    for (tensors, dtype) in [
        (&mut shards[0], TensorDType::BF16),
        (&mut twin, TensorDType::F32),
    ] {
        tensors.push(Stored::floats("right", dtype, &[rows, extra], &values));
    }
    (shards, twin)
}

/// Executes a plan on the local files and returns what it delivered.
fn load(manifest: &CheckpointManifest, plan: &LoadPlan) -> (Parameters, ExecutionOutcome) {
    let mut parameters = Parameters::default();
    let outcome = execute_local_load_plan(manifest, plan, &mut parameters).unwrap();
    (parameters, outcome)
}

/// Returns the loader's error of a failed execution; the model of these tests has none.
fn loader_error(failure: ExecutionFailure<Infallible>) -> CheckpointError {
    match failure.cause {
        ExecutionFailureCause::Checkpoint(error) => error,
        ExecutionFailureCause::Sink(never) => match never {},
    }
}

/// Runs a plan that must fail and returns the target and the error.
fn failure(manifest: &CheckpointManifest, plan: &LoadPlan) -> (Option<String>, CheckpointError) {
    let mut parameters = Parameters::default();
    let failure = execute_local_load_plan(manifest, plan, &mut parameters).unwrap_err();
    assert!(parameters.tensors.is_empty(), "nothing reaches the model");
    (failure.failed_target.clone(), loader_error(*failure))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Every transformation delivers exactly the parameters of the twin, in every dtype.
    #[test]
    fn every_transformation_gives_the_parameters_of_the_twin(
        seed in any::<u64>(),
        shape in [1_usize..14, 1_usize..14],
        extra in 1_usize..6,
        block in any_block(),
        scale_dtype in any_scale_dtype(),
        dtype in prop::sample::select(vec![
            TensorDType::F16, TensorDType::BF16, TensorDType::F32, TensorDType::F64,
        ]),
    ) {
        let (mapping, expected) = mapping_with_every_transformation(shape, extra);
        // One scale per matrix is a grid of one block whatever the shape.
        let (shards, twin) = every_transformation(seed, shape, extra, block, scale_dtype);
        let shards: Vec<_> = shards.into_iter().filter(|tensors| !tensors.is_empty()).collect();
        let (_root, manifest) = discover(&shards, block);
        let plan = build_load_plan(&manifest, &expected, &mapping, &cast(dtype)).unwrap();
        let (parameters, outcome) = load(&manifest, &plan);

        let (_twin_root, twin_manifest) = discover(&[twin], None);
        let twin_plan = build_load_plan(&twin_manifest, &expected, &mapping, &cast(dtype)).unwrap();
        prop_assert_eq!(&parameters, &load(&twin_manifest, &twin_plan).0);
        prop_assert_eq!(parameters.tensors.len(), expected.len() - 1);
        prop_assert_eq!(&parameters.aliases["tied"], "same");

        // Every stored tensor was read once, and the staging bound is what was measured.
        let stats = outcome.stats;
        prop_assert_eq!(stats.source_reads, 8 * 2 + 1);
        prop_assert_eq!(stats.source_payload_bytes, manifest.tensor_bytes);
        prop_assert_eq!(
            stats.peak_host_staging_bytes,
            plan.required_host_staging_bytes().unwrap()
        );
        prop_assert!(stats.peak_host_staging_bytes <= plan.memory.peak_host_staging_bytes);
        prop_assert_eq!(outcome.report.fp8.unwrap().matrices, 8);
    }
}

/// The dtypes of the policies `Auto` and `Preserve` are BF16, and a pinned dtype wins.
#[test]
fn automatic_loads_deliver_bf16() {
    let matrix = matrix(TensorDType::F32);
    let (_root, manifest) = discover(&[matrix.stored("a.weight").to_vec()], matrix.block);
    let values = matrix.values();
    for dtype_policy in [DTypePolicy::Auto, DTypePolicy::Preserve] {
        let options = LoadOptions {
            dtype_policy,
            ..LoadOptions::default()
        };
        let (parameters, _) = load(&manifest, &single(&manifest, [5, 7], &options));
        let loaded = &parameters.tensors["p"];
        assert_eq!(loaded.dtype, DType::BF16);
        let rounded: Vec<_> = values.iter().map(|&value| bf16::from_f32(value)).collect();
        assert_eq!(loaded, &TensorData::new(rounded, [5, 7]));
    }
    // A pinned F32 keeps every digit of the product.
    let mut mapping = MappingPlan::new();
    mapping.map("a.weight", "p");
    let expected = [ExpectedTensor::new("p", [5, 7]).with_dtype(TensorDType::F32)];
    let plan = build_load_plan(&manifest, &expected, &mapping, &LoadOptions::default()).unwrap();
    let (parameters, _) = load(&manifest, &plan);
    assert_eq!(parameters.tensors["p"], TensorData::new(values, [5, 7]));
}

/// The sections of a split can have different dtypes, and one decoding serves them all.
#[test]
fn sections_of_a_split_keep_their_own_dtypes() {
    let matrix = matrix(TensorDType::BF16);
    let (_root, manifest) = discover(&[matrix.stored("a.weight").to_vec()], matrix.block);
    let mut mapping = MappingPlan::new();
    mapping.split("a.weight", 0, [("half".into(), 2), ("full".into(), 3)]);
    let expected = [
        ExpectedTensor::new("half", [2, 7]),
        ExpectedTensor::new("full", [3, 7]).with_dtype(TensorDType::F32),
    ];
    let plan = build_load_plan(&manifest, &expected, &mapping, &cast(TensorDType::F16)).unwrap();
    let (parameters, outcome) = load(&manifest, &plan);
    let values = matrix.values();
    let half: Vec<_> = values[..14]
        .iter()
        .map(|&value| f16::from_f32(value))
        .collect();
    assert_eq!(parameters.tensors["half"], TensorData::new(half, [2, 7]));
    let full = values[14..].to_vec();
    assert_eq!(parameters.tensors["full"], TensorData::new(full, [3, 7]));
    assert_eq!(outcome.stats.source_reads, 2);
}

/// Sections of the same codes share a decoded matrix only if their scales are the same, too.
///
/// The planner gives all sections of a split the same scales, but a caller can change a plan.
#[test]
fn sections_with_other_scales_are_decoded_on_their_own() {
    let matrix = matrix(TensorDType::F32);
    let mut other = matrix.clone();
    other.scales.reverse();
    let [codes, scales] = matrix.stored("a.weight");
    let tensors = vec![codes, scales, other.stored_scales("other")];
    let (_root, manifest) = discover(&[tensors], matrix.block);
    let mut mapping = MappingPlan::new();
    mapping.split("a.weight", 0, [("lower".into(), 2), ("upper".into(), 3)]);
    let expected = [
        ExpectedTensor::new("lower", [2, 7]),
        ExpectedTensor::new("upper", [3, 7]),
    ];
    let options = LoadOptions {
        allow_unexpected: vec![KeyMatcher::exact("other")],
        ..cast(TensorDType::F32)
    };
    let mut plan = build_load_plan(&manifest, &expected, &mapping, &options).unwrap();
    for changed in 0..2 {
        let original = plan.clone();
        let fp8 = plan.tensors[changed].sources[0].fp8.as_mut().unwrap();
        fp8.scales = PlannedSource::from(&manifest.tensors["other"]);
        let (parameters, outcome) = load(&manifest, &plan);
        let mut values = [matrix.values(), matrix.values()];
        values[changed] = other.values();
        let [lower, upper] = values;
        let lower = TensorData::new(lower[..14].to_vec(), [2, 7]);
        let upper = TensorData::new(upper[14..].to_vec(), [3, 7]);
        assert_eq!(parameters.tensors["lower"], lower, "{changed}");
        assert_eq!(parameters.tensors["upper"], upper, "{changed}");
        assert_eq!(outcome.stats.source_reads, 4);
        plan = original;
    }
}

/// A caller's source with every tensor in memory.
///
/// It serves a tensor only for the descriptor that discovery gave it, as a source would that
/// knows nothing about FP8.
struct MemorySource {
    /// Descriptors and bytes by tensor name.
    tensors: BTreeMap<String, (PlannedSource, Vec<u8>)>,
    /// Names in the order of the reads.
    reads: Vec<String>,
    /// Names of the tensors whose descriptors the source vouches for.
    certified: Vec<String>,
}

impl MemorySource {
    /// Holds the tensors of a discovered checkpoint.
    fn new(manifest: &CheckpointManifest, stored: &[Stored]) -> Self {
        let tensors = stored.iter().map(|tensor| {
            let descriptor = PlannedSource::from(&manifest.tensors[&tensor.name]);
            (tensor.name.clone(), (descriptor, tensor.bytes.clone()))
        });
        Self {
            tensors: tensors.collect(),
            reads: Vec::new(),
            certified: Vec::new(),
        }
    }
}

impl TensorSource for MemorySource {
    /// Vouches for the tensors that the test names.
    fn validate_tensor_descriptor(&self, source: &PlannedSource) -> Result<bool> {
        assert_eq!(source, &self.tensors[&source.name].0);
        Ok(self.certified.contains(&source.name))
    }

    /// Returns one stored tensor and notes its name.
    fn read_tensor(&mut self, source: &PlannedSource) -> Result<SourceTensor> {
        let (descriptor, bytes) = &self.tensors[&source.name];
        assert_eq!(source, descriptor);
        self.reads.push(source.name.clone());
        SourceTensor::new(&*source.name, &*source.shape, source.dtype, bytes.clone())
    }

    /// Has nothing to release.
    fn close(&mut self) -> Result<()> {
        Ok(())
    }

    /// Counts nothing.
    fn stats(&self) -> SourceStats {
        SourceStats::default()
    }
}

/// A caller's source is asked for the codes and the scales like for any other tensors.
#[test]
fn custom_sources_deliver_stored_tensors_only() {
    let matrix = matrix(TensorDType::F16);
    let stored = matrix.stored("a.weight");
    let (_root, manifest) = discover(&[stored.to_vec()], matrix.block);
    let plan = single(&manifest, [5, 7], &cast(TensorDType::F32));
    let mut source = MemorySource::new(&manifest, &stored);
    let mut parameters = Parameters::default();
    execute_load_plan(&plan, &mut source, &mut parameters).unwrap();
    assert_eq!(source.reads, ["a.weight", "a.weight_scale_inv"]);
    assert_eq!(
        parameters.tensors["p"],
        TensorData::new(matrix.values(), [5, 7])
    );

    // The answer for the scales is checked like every other.
    let scales = source.tensors.get_mut("a.weight_scale_inv").unwrap();
    scales.1.pop();
    let failure = execute_load_plan(&plan, &mut source, &mut Parameters::default()).unwrap_err();
    let error = loader_error(*failure);
    assert!(
        matches!(
            &error,
            CheckpointError::InvalidTensorPayload { tensor, .. } if tensor == "a.weight_scale_inv"
        ),
        "{error:?}"
    );
}

/// A packed parameter replaces its matrix unread only if both stored tensors are certified.
#[test]
fn overrides_need_certified_codes_and_scales() {
    let matrix = matrix(TensorDType::F32);
    let stored = matrix.stored("a.weight");
    let (_root, manifest) = discover(&[stored.to_vec()], matrix.block);
    let plan = single(&manifest, [5, 7], &cast(TensorDType::F32));
    for (certified, reads) in [
        (vec!["a.weight", "a.weight_scale_inv"], 0),
        (vec!["a.weight"], 2),
        (vec!["a.weight_scale_inv"], 2),
    ] {
        let mut source = MemorySource::new(&manifest, &stored);
        source.certified = certified.iter().map(|&name| name.to_owned()).collect();
        let mut parameters = Parameters::default();
        let replacement = TensorData::zeros::<f32, _>([5, 7]);
        execute_load_plan_with_overrides(
            &plan,
            &mut source,
            &mut parameters,
            |_, _| true,
            |_, _| Ok(Some(replacement.clone())),
        )
        .unwrap();
        assert_eq!(source.reads.len(), reads, "{certified:?}");
        assert_eq!(parameters.tensors["p"], replacement);
    }
}

/// Scales and codes that no quantizer writes are refused with their tensor and place.
#[test]
fn unusable_scales_and_codes_are_refused() {
    let block = Some([2, 3]);
    let refused = |dtype: TensorDType, change: &dyn Fn(&mut Stored, &mut Stored)| {
        let [mut codes, mut scales] = matrix(dtype).stored("a.weight");
        change(&mut codes, &mut scales);
        let (_root, manifest) = discover(&[vec![codes, scales]], block);
        let plan = single(&manifest, [5, 7], &LoadOptions::default());
        let (target, error) = failure(&manifest, &plan);
        assert_eq!(target.as_deref(), Some("p"));
        error.to_string()
    };
    // The scale of the last block in the second row of the grid.
    let scale = |bits: &[u8]| {
        let bits = bits.to_vec();
        move |_: &mut Stored, scales: &mut Stored| {
            let start = 5 * bits.len();
            scales.bytes[start..start + bits.len()].copy_from_slice(&bits);
        }
    };
    let message = |rule: &str| {
        format!(
            "invalid runtime payload for tensor `a.weight_scale_inv`: the scale of block [1, 2] \
             {rule}"
        )
    };
    let too_large = "is too large: its product with the largest code, 448, exceeds F32";
    let f32_cases = [
        (f32::NAN, "is NaN"),
        (-1.0, "has a minus sign"),
        (-0.0, "has a minus sign"),
        (f32::INFINITY, "is infinite"),
        (7.6e35, too_large),
    ];
    for (value, rule) in f32_cases {
        let error = refused(TensorDType::F32, &scale(&value.to_le_bytes()));
        assert_eq!(error, message(rule));
    }
    let bf16_nan = bf16::NAN.to_le_bytes();
    assert_eq!(
        refused(TensorDType::BF16, &scale(&bf16_nan)),
        message("is NaN")
    );
    let f16_infinity = f16::INFINITY.to_le_bytes();
    assert_eq!(
        refused(TensorDType::F16, &scale(&f16_infinity)),
        message("is infinite")
    );
    assert_eq!(
        refused(TensorDType::F8_E8M0, &scale(&[255])),
        message("is NaN")
    );
    assert_eq!(
        refused(TensorDType::F8_E8M0, &scale(&[254])),
        message(too_large)
    );

    for nan in [0x7F, 0xFF] {
        let error = refused(TensorDType::F32, &|codes, _| {
            codes.bytes[2 * 7 + 4] = nan;
            codes.bytes[4 * 7] = nan;
        });
        assert_eq!(
            error,
            "invalid runtime payload for tensor `a.weight`: the FP8 code at [2, 4] is NaN"
        );
    }
}

/// A scale of zero is allowed: its block is zero, with the signs of its codes.
#[test]
fn zero_scales_decode_to_zero() {
    let mut matrix = matrix(TensorDType::F32);
    matrix.scales[0] = 0.0;
    let (_root, manifest) = discover(&[matrix.stored("a.weight").to_vec()], matrix.block);
    let plan = single(&manifest, [5, 7], &cast(TensorDType::F32));
    let (parameters, _) = load(&manifest, &plan);
    let loaded = parameters.tensors["p"].to_vec::<f32>().unwrap();
    assert_eq!(loaded, matrix.values());
    assert_eq!([loaded[0], loaded[1], loaded[7]], [0.0; 3]);
    assert_eq!(loaded[0].is_sign_negative(), matrix.codes[0] >= 128);
}

/// Every code that is a number, in the order of the codes.
fn every_code() -> Vec<u8> {
    (0..=u8::MAX).filter(|code| code & 0x7F != 0x7F).collect()
}

/// Returns a product as F64 holds it, which is exactly.
fn exact(code: u8, scale: f32) -> f64 {
    f64::from(code_value(code)) * f64::from(scale)
}

/// Subnormal scales count like all others in every dtype that has them.
///
/// Arithmetic that takes subnormal numbers for zero would lose the whole block.
#[test]
fn subnormal_scales_are_not_zero() {
    let codes = every_code();
    for (dtype, patterns, unit) in [
        (TensorDType::F32, [1_u32, 1_234_567, 0x7F_FFFF], -149),
        (TensorDType::BF16, [1, 53, 0x7F], -133),
        (TensorDType::F16, [1, 341, 0x3FF], -24),
    ] {
        // A subnormal pattern is a multiple of the smallest positive number, and exact in F32.
        let scales = patterns.map(|pattern| (f64::from(pattern) * 2_f64.powi(unit)) as f32);
        check_scales(dtype, &patterns, &scales, &codes);
    }
    // Every E8M0 scale is a power of two, and the smallest one is subnormal in F32.
    let scales = [-127, -126].map(|exponent| 2_f64.powi(exponent) as f32);
    check_scales(TensorDType::F8_E8M0, &[0, 1], &scales, &codes);
}

/// Loads a matrix with a row of `codes` for every scale, and compares it with exact products.
///
/// `patterns` are the scales as `dtype` stores them.
fn check_scales(dtype: TensorDType, patterns: &[u32], scales: &[f32], codes: &[u8]) {
    let shape = [scales.len(), codes.len()];
    let matrix = Matrix {
        shape,
        block: Some([1, codes.len()]),
        codes: codes.repeat(scales.len()),
        scales: scales.to_vec(),
        scale_dtype: dtype,
    };
    let stored = matrix.stored("a.weight");
    let width = stored[1].bytes.len() / scales.len();
    for (bytes, pattern) in stored[1].bytes.chunks(width).zip(patterns) {
        assert_eq!(bytes, &pattern.to_le_bytes()[..width], "{dtype}");
    }
    let (_root, manifest) = discover(&[stored.to_vec()], matrix.block);
    let plan = single(&manifest, shape, &cast(TensorDType::F32));
    let (parameters, _) = load(&manifest, &plan);
    let loaded = parameters.tensors["p"].to_vec::<f32>().unwrap();
    for (index, loaded) in loaded.into_iter().enumerate() {
        let (scale, code) = (scales[index / codes.len()], codes[index % codes.len()]);
        let expected = exact(code, scale) as f32;
        assert_eq!(
            loaded.to_bits(),
            expected.to_bits(),
            "{dtype}: {code:#x} times {scale:e} gave {loaded:e} instead of {expected:e}"
        );
    }
}

/// A product beyond the range of a 16-bit target becomes infinite, as in a cast of its F32 value.
#[test]
fn products_beyond_the_target_are_infinite() {
    let codes = every_code();
    // The first number that rounds to infinity lies half a step above the largest finite one.
    for (dtype, scale, largest, limit) in [
        (TensorDType::F16, 150.0, f64::from(f16::MAX), 65_520.0),
        (
            TensorDType::BF16,
            7.59e35,
            f64::from(bf16::MAX),
            2_f64.powi(128) - 2_f64.powi(119),
        ),
    ] {
        let matrix = Matrix {
            shape: [1, codes.len()],
            block: None,
            codes: codes.clone(),
            scales: vec![scale],
            scale_dtype: TensorDType::F32,
        };
        let (_root, manifest) = discover(&[matrix.stored("a.weight").to_vec()], matrix.block);
        let plan = single(&manifest, matrix.shape, &cast(dtype));
        let (parameters, _) = load(&manifest, &plan);
        let mut infinite = 0;
        for (&code, loaded) in codes.iter().zip(parameters.tensors["p"].iter::<f64>()) {
            let exact = exact(code, scale);
            if exact.abs() >= limit {
                assert_eq!(loaded, f64::INFINITY.copysign(exact), "{dtype}, {code:#x}");
                infinite += 1;
            } else {
                assert!(loaded.abs() <= largest, "{dtype}, {code:#x}: {loaded}");
            }
        }
        assert_eq!(infinite, 2, "{dtype}: the largest code with both signs");
    }
}

/// Plans that a caller changed are refused before anything is read.
#[test]
fn changed_plans_are_refused_before_any_read() {
    let matrix = matrix(TensorDType::F32);
    // `b` lies in the first file, so a loader that checked a matrix only when its turn came
    // would read `b` before it noticed any of the changes.
    let (_root, manifest) = discover(
        &[
            vec![Stored::floats("b", TensorDType::F32, &[1], &[1.0])],
            matrix.stored("a.weight").to_vec(),
        ],
        matrix.block,
    );
    let mut mapping = MappingPlan::new();
    mapping.map("a.weight", "p").map("b", "q");
    let expected = [
        ExpectedTensor::new("p", [5, 7]),
        ExpectedTensor::new("q", [1]),
    ];
    let plan = build_load_plan(&manifest, &expected, &mapping, &LoadOptions::default()).unwrap();
    let refused = |change: &dyn Fn(&mut LoadPlan)| {
        let mut plan = plan.clone();
        change(&mut plan);
        let mut source = LocalShardSource::new(&manifest);
        let failure =
            execute_load_plan(&plan, &mut source, &mut Parameters::default()).unwrap_err();
        assert_eq!(source.stats().tensor_reads, 0);
        loader_error(*failure)
    };
    let source = |plan: &mut LoadPlan| plan.tensors[0].sources[0].clone();
    /// The FP8 part of the source of `p`, the first target.
    fn fp8(plan: &mut LoadPlan) -> &mut PlannedFp8 {
        plan.tensors[0].sources[0].fp8.as_mut().unwrap()
    }
    /// A change to a plan and the text that its refusal contains.
    type Refusal<'a> = (&'a dyn Fn(&mut LoadPlan), &'a str);
    let fp8_errors: [Refusal<'_>; 5] = [
        (
            &|plan| fp8(plan).block_size = Some([2, 4]),
            "block size Some([2, 4])",
        ),
        (&|plan| fp8(plan).block_size = None, "block size None"),
        (
            &|plan| fp8(plan).block_size = Some([0, 3]),
            "a block needs at least one row",
        ),
        (
            &|plan| {
                let scales = &mut fp8(plan).scales;
                (scales.dtype, scales.shape) = (TensorDType::U8, vec![4, 9]);
            },
            "the load plan has F8_E4M3 codes, U8 scales, and a BF16 target",
        ),
        (
            &|plan| plan.tensors[0].sources[0].dtype = TensorDType::U8,
            "the load plan has U8 codes, F32 scales, and a BF16 target",
        ),
    ];
    for (change, reason) in fp8_errors {
        let error = refused(change);
        assert!(
            matches!(&error, CheckpointError::InvalidFp8Matrix { tensor, .. } if tensor == "a.weight"),
            "{error:?}"
        );
        assert!(error.to_string().contains(reason), "{error}");
    }
    // A target into which nothing is decoded.
    let error = refused(&|plan| plan.tensors[0].dtype = TensorDType::I32);
    assert!(error.to_string().contains("and a I32 target"), "{error}");

    let mapping_errors: [Refusal<'_>; 4] = [
        (
            &|plan| {
                let inner = source(plan).fp8;
                fp8(plan).scales.fp8 = inner;
            },
            "`a.weight_scale_inv` is read as it is stored, but the plan gives it FP8 scales",
        ),
        (
            &|plan| fp8(plan).scales.data_offsets[1] += 4,
            "`a.weight_scale_inv` offsets describe 40 bytes, expected 36",
        ),
        (
            &|plan| fp8(plan).scales.name.clear(),
            "source descriptor has an empty tensor name",
        ),
        (
            &|plan| {
                plan.tensors[0].transform = PlannedTransform::DequantizeMxfp4;
            },
            "`a.weight` is read as it is stored, but the plan gives it FP8 scales",
        ),
    ];
    for (change, reason) in mapping_errors {
        let error = refused(change);
        assert!(
            matches!(error, CheckpointError::InvalidMapping { .. }),
            "{error:?}"
        );
        assert!(error.to_string().contains(reason), "{error}");
    }
    // Comparisons are of stored tensors.
    let error = refused(&|plan| {
        plan.equivalences = vec![PlannedTensorEquivalence {
            alias: source(plan),
            owner: source(plan).as_stored(),
        }];
    });
    assert!(
        error.to_string().contains("the plan gives it FP8 scales"),
        "{error}"
    );
    // Codes without scales are bytes that mean nothing.
    let error = refused(&|plan| plan.tensors[0].sources[0].fp8 = None);
    assert!(
        matches!(
            error,
            CheckpointError::UnsupportedRuntimeDType {
                dtype: TensorDType::F8_E4M3
            }
        ),
        "{error:?}"
    );
}

/// A second copy of a matrix must have the same codes and the same scales.
#[test]
fn copies_are_verified_by_codes_and_scales() {
    let matrix = matrix(TensorDType::F32);
    let options = LoadOptions {
        index_aliases: vec![IndexTensorAlias::new("copy.weight", "a.weight")],
        ..LoadOptions::default()
    };
    let checkpoint = |copy: [Stored; 2]| {
        let tensors = [matrix.stored("a.weight"), copy].concat();
        let (root, manifest) = discover(&[tensors], matrix.block);
        let plan = single(&manifest, [5, 7], &options);
        (root, manifest, plan)
    };
    let (_root, manifest, plan) = checkpoint(matrix.stored("copy.weight"));
    let (_, outcome) = load(&manifest, &plan);
    assert_eq!(outcome.stats.equivalences_verified, 2);
    assert_eq!(outcome.stats.equivalence_source_reads, 4);
    assert_eq!(
        outcome.report.equivalence_verified,
        plan.report.equivalence_planned
    );

    for (tensor, byte, name) in [(0, 33, "copy.weight"), (1, 5, "copy.weight_scale_inv")] {
        let mut copy = matrix.stored("copy.weight");
        copy[tensor].bytes[byte] ^= 1;
        let (_root, manifest, plan) = checkpoint(copy);
        let (target, error) = failure(&manifest, &plan);
        assert_eq!(target.as_deref(), Some(name));
        assert!(
            error
                .to_string()
                .ends_with(&format!("raw payload differs at byte offset {byte}")),
            "{error}"
        );
    }
}
