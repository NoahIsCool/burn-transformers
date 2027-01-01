//! Packing of FP8 checkpoints to 8 and 4 bits, and loading of the packed files.
//!
//! An FP8 checkpoint must pack exactly like its BF16 copy, which stores every product of a
//! code and its scale rounded to BF16.

use std::path::Path;

use burn::tensor::{DType, TensorData, bf16};

use super::*;
use crate::checkpoint::{
    CheckpointManifest, ExecutionFailureCause, ExpectedTensor, LoadOptions, LoadPlan,
    LocalShardSource, MappingPlan, TensorDType, build_load_plan, execute_local_load_plan,
    fp8_fixture::{Matrix, Parameters, Stored, discover, state_block, try_discover},
};

/// Rows and columns of a block; it cuts off the last columns of every matrix.
const BLOCK: [usize; 2] = [4, 48];

/// Parameter that is one section of a fused matrix.
const KEYS: &str = "model.layers.0.self_attn.k_proj.weight";

/// An FP8 checkpoint in two files, codes and scales apart, and its BF16 copy.
fn checkpoints() -> ([Vec<Stored>; 2], Vec<Stored>) {
    let mut files = [Vec::new(), Vec::new()];
    let mut copy = Vec::new();
    let shapes = [("query", [8, 64]), ("fused", [12, 64]), ("turned", [64, 6])];
    for (seed, (name, shape)) in (1..).zip(shapes) {
        let matrix = Matrix::random(seed, shape, Some(BLOCK), TensorDType::F32);
        let [codes, scales] = matrix.stored(name);
        files[0].push(codes);
        files[1].push(scales);
        let values = matrix.values();
        copy.push(Stored::floats(name, TensorDType::BF16, &shape, &values));
    }
    let norm = Stored::floats("norm", TensorDType::BF16, &[64], &[1.0; 64]);
    files[1].push(norm.clone());
    copy.push(norm);
    (files, copy)
}

/// Plans a rename, a split, and a transpose, and a vector that is never packed.
fn plan(manifest: &CheckpointManifest) -> LoadPlan {
    let mut mapping = MappingPlan::new();
    let (query, value, up) = (
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
    );
    mapping
        .map("query", query)
        .split("fused", 0, [(KEYS.into(), 4), (value.into(), 8)])
        .transpose_2d("turned", up)
        .map("norm", "model.norm.weight");
    let expected = [
        ExpectedTensor::new(query, [8, 64]),
        ExpectedTensor::new(KEYS, [4, 64]),
        ExpectedTensor::new(value, [8, 64]),
        ExpectedTensor::new(up, [6, 64]),
        ExpectedTensor::new("model.norm.weight", [64]),
    ];
    build_load_plan(manifest, &expected, &mapping, &LoadOptions::default()).unwrap()
}

/// Packs a checkpoint into `file` beside it, with one scale for every 32 weights.
fn pack(
    folder: &Path,
    file: &str,
    manifest: &CheckpointManifest,
    plan: &LoadPlan,
    scheme: SymmetricQuantization,
) -> (CheckpointQuantizationOutcome, QuantizedBurnpackArtifact) {
    let options = QuantizedCheckpointOptions {
        weights: WeightQuantizationConfig {
            scheme,
            group_size: QuantizationGroupSize::new(32).unwrap(),
        },
        ..QuantizedCheckpointOptions::default()
    };
    let path = folder.join(file);
    let outcome = quantize_local_checkpoint_to_burnpack(manifest, plan, &path, options).unwrap();
    (outcome, QuantizedBurnpackArtifact::open(path).unwrap())
}

/// FP8 checkpoints give the packed weights of their BF16 copy, and those load again.
#[test]
fn fp8_checkpoints_pack_and_load_like_their_bf16_copy() {
    let (files, copy) = checkpoints();
    let (root, manifest) = discover(&files, Some(BLOCK));
    let (copy_root, copy_manifest) = discover(&[copy], None);
    let (fp8, copy) = (plan(&manifest), plan(&copy_manifest));
    for (file, scheme) in [
        ("q8.bpk", SymmetricQuantization::Q8),
        ("q4.bpk", SymmetricQuantization::Q4),
    ] {
        let (outcome, mut packed) = pack(root.path(), file, &manifest, &fp8, scheme);
        let (_, mut expected) = pack(copy_root.path(), file, &copy_manifest, &copy, scheme);
        // The metadata of a weight has the digest of its packed bytes.
        let weights = &packed.manifest().tensors;
        assert_eq!(weights, &expected.manifest().tensors);
        assert_eq!(weights.len(), 4);
        assert!(
            weights
                .values()
                .all(|weight| weight.payload_sha256.is_some())
        );
        assert_eq!(outcome.execution.source_reads, 3 * 2 + 1);
        assert_eq!(
            outcome.execution.peak_host_staging_bytes,
            fp8.required_host_staging_bytes().unwrap()
        );
        assert_eq!(outcome.report.fp8.unwrap().matrices, 3);

        let [mut loaded, mut reference] = [Parameters::default(), Parameters::default()];
        let load = execute_local_quantized_load_plan(&manifest, &fp8, &mut packed, &mut loaded);
        let outcome = load.unwrap();
        execute_local_quantized_load_plan(&copy_manifest, &copy, &mut expected, &mut reference)
            .unwrap();
        assert_eq!(loaded, reference);
        assert_eq!(outcome.packed.tensors_applied, 4);
        // The packed weights replace the codes and the scales; only the norm is read.
        assert_eq!(outcome.execution.source_reads, 1);
    }
}

/// One section of a split can be packed while the other is decoded from the same matrix.
#[test]
fn packed_sections_stand_beside_decoded_ones() {
    let (files, _) = checkpoints();
    let (root, manifest) = discover(&files, Some(BLOCK));
    let plan = plan(&manifest);
    let path = root.path().join("keys.bpk");
    let mut session = QuantizedBurnpackSession::new(&path).unwrap();
    let keys = TensorData::new(vec![bf16::from_f32(0.5); 4 * 64], [4, 64]);
    session
        .append(KEYS, &keys, WeightQuantizationConfig::default())
        .unwrap();
    session.finalize().unwrap();
    let mut artifact = QuantizedBurnpackArtifact::open(path).unwrap();

    let [mut ordinary, mut mixed] = [Parameters::default(), Parameters::default()];
    execute_local_load_plan(&manifest, &plan, &mut ordinary).unwrap();
    let mut source = LocalShardSource::new(&manifest);
    execute_quantized_load_plan(&plan, &mut source, &mut artifact, &mut mixed).unwrap();
    let packed = mixed.tensors.remove(KEYS).unwrap();
    assert!(matches!(packed.dtype, DType::QFloat(_)));
    ordinary.tensors.remove(KEYS).unwrap();
    assert_eq!(mixed, ordinary);
}

/// A packed file belongs to one block size, although no digest covers `config.json`.
#[test]
fn packed_files_belong_to_one_block_size() {
    let (files, _) = checkpoints();
    let (root, manifest) = discover(&files, Some(BLOCK));
    let scheme = SymmetricQuantization::Q8;
    let (_, mut packed) = pack(root.path(), "q8.bpk", &manifest, &plan(&manifest), scheme);
    // Blocks of this size are as many, so the scales fit, but some weights change blocks.
    state_block(&root, Some([4, 50]));
    let manifest = try_discover(&root).unwrap();
    let mut parameters = Parameters::default();
    let failure = execute_local_quantized_load_plan(
        &manifest,
        &plan(&manifest),
        &mut packed,
        &mut parameters,
    )
    .unwrap_err();
    assert!(
        matches!(
            failure.cause,
            ExecutionFailureCause::Sink(QuantizedSinkError::Quantization(
                QuantizationError::LoadPlanProvenanceMismatch { .. }
            ))
        ),
        "{failure:?}"
    );
    assert!(parameters.tensors.is_empty());
}
