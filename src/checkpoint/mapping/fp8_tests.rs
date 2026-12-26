//! Which tensors a load plan pairs, what it records, and which checkpoints it refuses.

use proptest::prelude::*;

use super::*;
use crate::checkpoint::{
    CheckpointEquivalenceRecord, DTypePolicy, ExpectedTensor, Fp8Record, IndexTensorAlias,
    KeyMatcher, LoadOptions, LoadPlan, PlannedTransform, build_load_plan,
    fp8_fixture::{Matrix, Stored, any_block, any_scale_dtype, discover},
};

/// A small matrix whose blocks are cut off at both edges, with F32 scales.
fn matrix() -> Matrix {
    Matrix::random(1, [5, 7], Some([2, 3]), TensorDType::F32)
}

/// An F32 vector that no mapping consumes.
fn vector(name: &str) -> Stored {
    Stored::floats(name, TensorDType::F32, &[2], &[1.0, 2.0])
}

/// Plans the one matrix `a.weight` of a checkpoint as the parameter `p`.
fn plan_matrix(
    tensors: Vec<Stored>,
    block: Option<[usize; 2]>,
    shape: &[u64],
    options: &LoadOptions,
) -> Result<LoadPlan> {
    let (_root, manifest) = discover(&[tensors], block);
    let mut mapping = MappingPlan::new();
    mapping.map("a.weight", "p");
    build_load_plan(
        &manifest,
        &[ExpectedTensor::new("p", shape)],
        &mapping,
        options,
    )
}

/// Returns why the matrix `a.weight` of a checkpoint is refused.
fn refusal(tensors: Vec<Stored>, block: Option<[usize; 2]>) -> String {
    match plan_matrix(tensors, block, &[5, 7], &LoadOptions::default()) {
        Err(CheckpointError::InvalidFp8Matrix { tensor, reason }) => {
            assert_eq!(tensor, "a.weight");
            reason
        }
        other => panic!("the matrix should be refused, not {other:?}"),
    }
}

/// Options with a dtype policy.
fn policy(dtype_policy: DTypePolicy) -> LoadOptions {
    LoadOptions {
        dtype_policy,
        ..LoadOptions::default()
    }
}

/// Both published names are found, and the scales count as consumed with the matrix.
#[test]
fn both_names_of_the_scales_are_paired() {
    let matrix = matrix();
    for name in ["a.weight_scale_inv", "a.scale"] {
        let tensors = vec![matrix.stored_codes("a.weight"), matrix.stored_scales(name)];
        let plan = plan_matrix(tensors, Some([2, 3]), &[5, 7], &LoadOptions::default()).unwrap();
        let [source] = plan.tensors[0].sources.as_slice() else {
            panic!("the scales are not a source of their own");
        };
        assert_eq!(source.dtype, TensorDType::F8_E4M3);
        let fp8 = source.fp8.as_ref().unwrap();
        assert_eq!(fp8.block_size, Some([2, 3]));
        assert_eq!(fp8.scales.name, name);
        assert_eq!(fp8.scales.shape, [3, 3]);
        assert_eq!(fp8.scales.dtype, TensorDType::F32);
        assert_eq!(fp8.scales.fp8, None);
        assert!(plan.report.unexpected.is_empty() && plan.report.missing.is_empty());
    }
}

/// A matrix without the `.weight` suffix has only one possible name for its scales.
#[test]
fn matrices_with_other_names_use_the_suffix() {
    let matrix = matrix();
    let plan = |scales: &str| {
        let tensors = vec![
            matrix.stored_codes("a.kernel"),
            matrix.stored_scales(scales),
        ];
        let (_root, manifest) = discover(&[tensors], Some([2, 3]));
        let mut mapping = MappingPlan::new();
        mapping.map("a.kernel", "p");
        let expected = [ExpectedTensor::new("p", [5, 7])];
        build_load_plan(&manifest, &expected, &mapping, &LoadOptions::default())
    };
    assert!(plan("a.kernel_scale_inv").is_ok());
    let error = plan("a.scale").unwrap_err().to_string();
    assert_eq!(
        error,
        "FP8 tensor `a.kernel` cannot be decoded: its scales are missing; the checkpoint has no \
         `a.kernel_scale_inv`"
    );
}

/// A matrix needs exactly one tensor of scales.
#[test]
fn missing_and_ambiguous_scales_are_refused() {
    let matrix = matrix();
    let codes = matrix.stored_codes("a.weight");
    assert_eq!(
        refusal(vec![codes.clone(), vector("b.scale")], Some([2, 3])),
        "its scales are missing; the checkpoint has neither `a.weight_scale_inv` nor `a.scale`"
    );
    let both = vec![
        codes,
        matrix.stored_scales("a.weight_scale_inv"),
        matrix.stored_scales("a.scale"),
    ];
    assert_eq!(
        refusal(both, Some([2, 3])),
        "it has scales under two names, `a.weight_scale_inv` and `a.scale`"
    );
}

/// A grid that does not fit is refused with everything that decides about it.
#[test]
fn unfitting_grids_name_shapes_block_and_origin() {
    let matrix = matrix();
    let stored = || matrix.stored("a.weight").to_vec();
    assert_eq!(
        refusal(stored(), Some([2, 4])),
        "the scales must have one entry for every block; it has shape [5, 7], its scales \
         `a.weight_scale_inv` have shape [3, 3], and the checkpoint has blocks of 2 x 4, stated \
         by `config.json`"
    );
    assert_eq!(
        refusal(stored(), None),
        "the scales must have one entry for every block; it has shape [5, 7], its scales \
         `a.weight_scale_inv` have shape [3, 3], and the checkpoint has one scale for each \
         matrix, stated by `config.json`"
    );
    // The transposed grid has as many entries, but belongs to other blocks.
    let mut transposed =
        Matrix::random(1, [5, 7], Some([3, 2]), TensorDType::F32).stored("a.weight");
    transposed[1].shape = vec![4, 2];
    assert!(refusal(transposed.to_vec(), Some([3, 2])).contains("have shape [4, 2]"));
}

/// Only dtypes that F32 can hold exactly are read as scales.
#[test]
fn scales_in_other_dtypes_are_refused() {
    let matrix = matrix();
    for (dtype, width) in [
        (TensorDType::F64, 8),
        (TensorDType::U8, 1),
        (TensorDType::F8_E4M3, 1),
        (TensorDType::I32, 4),
    ] {
        let mut scales = matrix.stored_scales("a.weight_scale_inv");
        scales.dtype = dtype;
        scales.bytes = vec![1; 9 * width];
        assert_eq!(
            refusal(vec![matrix.stored_codes("a.weight"), scales], Some([2, 3])),
            format!(
                "its scales `a.weight_scale_inv` are stored as {dtype}, not as F32, BF16, F16, or \
                 F8_E8M0"
            )
        );
    }
}

/// Only matrices are decoded, whatever the shape of the scales.
#[test]
fn other_ranks_are_refused() {
    let matrix = matrix();
    for shape in [vec![35], vec![5, 7, 1], vec![1, 5, 7]] {
        let mut codes = matrix.stored_codes("a.weight");
        codes.shape = shape.clone();
        let reason = refusal(
            vec![codes, matrix.stored_scales("a.weight_scale_inv")],
            Some([2, 3]),
        );
        assert!(
            reason.starts_with(&format!(
                "FP8 codes must form a matrix; it has shape {shape:?}"
            )),
            "{reason}"
        );
    }
}

/// A manifest that was built by hand must state the block size.
#[test]
fn manifests_must_record_the_block_size() {
    let (_root, mut manifest) = discover(&[matrix().stored("a.weight").to_vec()], Some([2, 3]));
    manifest.fp8_block_size = None;
    let error = planned_source(&manifest, &manifest.tensors["a.weight"]).unwrap_err();
    assert_eq!(
        error.to_string(),
        "FP8 tensor `a.weight` cannot be decoded: the manifest does not record the block size of \
         the checkpoint"
    );
}

/// Scales belong to a matrix that is stored as FP8 and planned; others are unexpected.
#[test]
fn scales_without_their_matrix_stay_unexpected() {
    let matrix = matrix();
    let unexpected =
        |tensors| match plan_matrix(tensors, Some([2, 3]), &[5, 7], &LoadOptions::default()) {
            Err(CheckpointError::StrictValidation { report, .. }) => report.unexpected,
            other => panic!("the plan should be refused, not {other:?}"),
        };
    // The matrix of these scales is absent.
    let mut tensors = matrix.stored("a.weight").to_vec();
    tensors.push(matrix.stored_scales("b.weight_scale_inv"));
    assert_eq!(unexpected(tensors), ["b.weight_scale_inv"]);
    // The matrix is stored as F32, so nothing asks for scales.
    let tensors = vec![
        matrix.twin("a.weight"),
        matrix.stored_scales("a.weight_scale_inv"),
    ];
    assert_eq!(unexpected(tensors), ["a.weight_scale_inv"]);
}

/// A tensor with scales belongs to one matrix and to no mapping of its own.
#[test]
fn scales_cannot_be_mapped_as_well() {
    let (_root, manifest) = discover(&[matrix().stored("a.weight").to_vec()], Some([2, 3]));
    let expected = [
        ExpectedTensor::new("p", [5, 7]),
        ExpectedTensor::new("s", [3, 3]),
    ];
    for matrix_first in [true, false] {
        let mut mapping = MappingPlan::new();
        if matrix_first {
            mapping.map("a.weight", "p");
        }
        mapping.map("a.weight_scale_inv", "s");
        if !matrix_first {
            mapping.map("a.weight", "p");
        }
        let error = build_load_plan(&manifest, &expected, &mapping, &LoadOptions::default());
        assert!(
            matches!(
                &error,
                Err(CheckpointError::MappingSourceCollision { tensor })
                    if tensor == "a.weight_scale_inv"
            ),
            "{error:?}"
        );
    }
}

/// The values count as BF16, from which the policy and a pinned dtype start.
#[test]
fn the_dtype_policy_starts_from_bf16() {
    let planned = |dtype_policy, pinned: Option<TensorDType>| {
        let (_root, manifest) = discover(&[matrix().stored("a.weight").to_vec()], Some([2, 3]));
        let mut mapping = MappingPlan::new();
        mapping.map("a.weight", "p");
        let mut expected = ExpectedTensor::new("p", [5, 7]);
        expected.dtype = pinned;
        build_load_plan(&manifest, &[expected], &mapping, &policy(dtype_policy))
            .map(|plan| plan.tensors[0].dtype)
    };
    let (f16, bf16, f32, f64) = (
        TensorDType::F16,
        TensorDType::BF16,
        TensorDType::F32,
        TensorDType::F64,
    );
    assert_eq!(planned(DTypePolicy::Auto, None).unwrap(), bf16);
    assert_eq!(planned(DTypePolicy::Auto, Some(f32)).unwrap(), f32);
    assert_eq!(planned(DTypePolicy::Preserve, None).unwrap(), bf16);
    assert_eq!(planned(DTypePolicy::Preserve, Some(bf16)).unwrap(), bf16);
    for dtype in [f16, bf16, f32, f64] {
        assert_eq!(planned(DTypePolicy::Cast(dtype), None).unwrap(), dtype);
    }
    assert_eq!(planned(DTypePolicy::Cast(f16), Some(f32)).unwrap(), f32);
    let error = planned(DTypePolicy::Preserve, Some(f32)).unwrap_err();
    assert!(
        matches!(
            error,
            CheckpointError::DTypeMismatch { observed, expected, .. }
                if observed == bf16 && expected == f32
        ),
        "{error:?}"
    );
}

/// Weights beside the matrices become BF16 as well, unless one of them already is.
#[test]
fn other_weights_become_bf16_if_none_of_them_is() {
    let (bf16, f32, half) = (TensorDType::BF16, TensorDType::F32, TensorDType::F16);
    // The scales are in BF16, which says nothing about the weights.
    let fp8 = Matrix::random(3, [5, 7], Some([2, 3]), bf16).stored("a.weight");
    let sibling = Matrix::random(4, [5, 7], Some([2, 3]), bf16);
    let deepseek_v4 = [
        sibling.stored_codes("a.weight"),
        sibling.stored_scales("a.scale"),
    ];
    let planned = |matrix: Stored, scales: Option<Stored>, others: [TensorDType; 2], policy_| {
        let [embedding, norm] = others;
        let mut tensors = vec![
            matrix,
            Stored::floats("embedding", embedding, &[2, 7], &[0.5; 14]),
            Stored::floats("norm", norm, &[7], &[1.0; 7]),
            Stored::floats("bias", f32, &[2], &[0.25; 2]),
        ];
        tensors.extend(scales);
        let (_root, manifest) = discover(&[tensors], Some([2, 3]));
        let names = ["a.weight", "embedding", "norm", "bias"];
        let shapes = [vec![5, 7], vec![2, 7], vec![7], vec![2]];
        let mut mapping = MappingPlan::new();
        let mut expected = Vec::new();
        for (name, shape) in names.iter().zip(shapes) {
            mapping.map(*name, *name);
            expected.push(ExpectedTensor::new(*name, shape));
        }
        // The architecture reads this one in F32 whatever the others are.
        expected[3].dtype = Some(f32);
        let plan = build_load_plan(&manifest, &expected, &mapping, &policy(policy_)).unwrap();
        let dtype = |name| {
            let mut found = plan.tensors.iter().filter(|tensor| tensor.target == name);
            found.next().unwrap().dtype
        };
        let converted: Vec<_> = (plan.report.dtype_converted.iter())
            .map(|conversion| conversion.target.clone())
            .collect();
        (names.map(dtype), converted)
    };
    let both = ["embedding".to_owned(), "norm".to_owned()];
    for [codes, scales] in [fp8.clone(), deepseek_v4] {
        let auto = |others| {
            planned(
                codes.clone(),
                Some(scales.clone()),
                others,
                DTypePolicy::Auto,
            )
        };
        assert_eq!(auto([f32, f32]), ([bf16, bf16, bf16, f32], both.to_vec()));
        assert_eq!(auto([half, f32]), ([bf16, bf16, bf16, f32], both.to_vec()));
        // Some weight is in BF16, so the others are in F32 on purpose.
        assert_eq!(auto([bf16, f32]), ([bf16, bf16, f32, f32], vec![]));
        assert_eq!(auto([f32, bf16]), ([bf16, f32, bf16, f32], vec![]));
    }
    // Only the automatic policy decides for the caller, and only beside FP8 matrices.
    let [codes, scales] = fp8;
    let preserved = planned(codes, Some(scales), [f32, f32], DTypePolicy::Preserve);
    assert_eq!(preserved, ([bf16, f32, f32, f32], vec![]));
    let twin = sibling.twin("a.weight");
    let plain = planned(twin, None, [f32, f32], DTypePolicy::Auto);
    assert_eq!(plain, ([f32; 4], vec![]));
}

/// Tensors that the model does not read have no say in the dtype of those that it reads.
///
/// An FP8 matrix among them needs no scales either.
#[test]
fn unread_tensors_do_not_change_the_dtypes() {
    let (bf16, f32) = (TensorDType::BF16, TensorDType::F32);
    let options = LoadOptions {
        allow_unexpected: vec![KeyMatcher::prefix("image.")],
        ..LoadOptions::default()
    };
    let planned = |mut tensors: Vec<Stored>, unread: Stored| {
        tensors.extend([Stored::floats("norm", f32, &[7], &[1.0; 7]), unread]);
        let (_root, manifest) = discover(&[tensors], Some([2, 3]));
        let mut mapping = MappingPlan::new();
        mapping.map("a.weight", "matrix").map("norm", "norm");
        let expected = [
            ExpectedTensor::new("matrix", [5, 7]),
            ExpectedTensor::new("norm", [7]),
        ];
        let plan = build_load_plan(&manifest, &expected, &mapping, &options).unwrap();
        let dtypes: Vec<_> = plan.tensors.iter().map(|tensor| tensor.dtype).collect();
        (dtypes, plan.report.fp8.map(|record| record.matrices))
    };
    // No weight of the model itself is in BF16.
    let image = Stored::floats("image.weight", bf16, &[2], &[0.5; 2]);
    let stored = matrix().stored("a.weight").to_vec();
    assert_eq!(planned(stored, image), (vec![bf16, bf16], Some(1)));
    // No matrix of the model itself is in FP8.
    let image = matrix().stored_codes("image.weight");
    let twin = matrix().twin("a.weight");
    assert_eq!(planned(vec![twin], image), (vec![f32, f32], None));
}

/// The report sums up the decoded matrices, each once, and lists no dtype conversion.
#[test]
fn reports_count_every_decoded_matrix_once() {
    let block = Some([2, 3]);
    let fused = Matrix::random(2, [6, 7], block, TensorDType::BF16);
    let tensors = [
        matrix().stored("a.weight").to_vec(),
        fused.stored("fused.weight").to_vec(),
        matrix().stored("draft.weight").to_vec(),
        vec![Stored::floats(
            "plain",
            TensorDType::BF16,
            &[1, 7],
            &[1.0; 7],
        )],
    ]
    .concat();
    let (_root, manifest) = discover(&[tensors], block);
    let mut mapping = MappingPlan::new();
    mapping
        .split("fused.weight", 0, [("q".into(), 2), ("k".into(), 4)])
        .concatenate(["a.weight".into(), "plain".into()], "p", 0);
    let expected = [
        ExpectedTensor::new("q", [2, 7]),
        ExpectedTensor::new("k", [4, 7]),
        ExpectedTensor::new("p", [6, 7]),
    ];
    let options = LoadOptions {
        allow_unexpected: vec![KeyMatcher::prefix("draft.")],
        ..policy(DTypePolicy::Cast(TensorDType::F32))
    };
    let report = build_load_plan(&manifest, &expected, &mapping, &options)
        .unwrap()
        .report;
    assert_eq!(
        report.fp8,
        Some(Fp8Record {
            matrices: 2,
            elements: 5 * 7 + 6 * 7,
            block_size: Some([2, 3]),
        })
    );
    assert_eq!(
        report.allowlisted_ignored,
        ["draft.weight", "draft.weight_scale_inv"]
    );
    // Only the BF16 source of the concatenation was cast.
    let [conversion] = report.dtype_converted.as_slice() else {
        panic!("{:?}", report.dtype_converted);
    };
    assert_eq!(conversion.target, "p");
    assert_eq!(conversion.source, TensorDType::BF16);
    let sources: Vec<_> = report
        .transformed
        .iter()
        .map(|record| &record.sources)
        .collect();
    assert_eq!(
        sources,
        [
            &vec!["fused.weight".to_owned()],
            &vec!["a.weight".to_owned(), "plain".to_owned()],
            &vec!["fused.weight".to_owned()],
        ]
    );
    // A checkpoint without FP8 has no record.
    let plain = plan_matrix(
        vec![matrix().twin("a.weight")],
        block,
        &[5, 7],
        &LoadOptions::default(),
    );
    assert_eq!(plain.unwrap().report.fp8, None);
}

/// FP8 stands beside BF16 in a concatenation, but not beside another dtype.
#[test]
fn concatenations_treat_fp8_as_bf16() {
    let plan = |dtype| {
        let tensors = [
            matrix().stored("a.weight").to_vec(),
            vec![Stored::floats("plain", dtype, &[1, 7], &[1.0; 7])],
        ]
        .concat();
        let (_root, manifest) = discover(&[tensors], Some([2, 3]));
        let mut mapping = MappingPlan::new();
        mapping.concatenate(["a.weight".into(), "plain".into()], "p", 0);
        let expected = [ExpectedTensor::new("p", [6, 7])];
        build_load_plan(&manifest, &expected, &mapping, &LoadOptions::default())
    };
    assert_eq!(
        plan(TensorDType::BF16).unwrap().tensors[0].dtype,
        TensorDType::BF16
    );
    let error = plan(TensorDType::F32).unwrap_err().to_string();
    assert!(error.contains("mixes F8_E4M3 and F32"), "{error}");

    // The parts of a concatenation count among the weights that the model reads.
    let tensors = [
        matrix().stored("a.weight").to_vec(),
        matrix().stored("b.weight").to_vec(),
        vec![vector("norm")],
    ]
    .concat();
    let (_root, manifest) = discover(&[tensors], Some([2, 3]));
    let mut mapping = MappingPlan::new();
    mapping.concatenate(["a.weight".into(), "b.weight".into()], "p", 0);
    mapping.map("norm", "norm");
    let expected = [
        ExpectedTensor::new("p", [10, 7]),
        ExpectedTensor::new("norm", [2]),
    ];
    let plan = build_load_plan(&manifest, &expected, &mapping, &LoadOptions::default()).unwrap();
    for tensor in &plan.tensors {
        assert_eq!(tensor.dtype, TensorDType::BF16, "{}", tensor.target);
    }
}

/// Two copies of a matrix are planned as two comparisons, of the codes and of the scales.
#[test]
fn copies_are_compared_in_codes_and_scales() {
    let plan_with = |alias: [Stored; 2], declared: &[[&str; 2]]| {
        let tensors = [matrix().stored("a.weight").to_vec(), alias.to_vec()].concat();
        let (_root, manifest) = discover(&[tensors], Some([2, 3]));
        let mut mapping = MappingPlan::new();
        mapping.map("a.weight", "p");
        let aliases = declared
            .iter()
            .map(|&[alias, owner]| IndexTensorAlias::new(alias, owner));
        let options = LoadOptions {
            index_aliases: aliases.collect(),
            ..LoadOptions::default()
        };
        build_load_plan(
            &manifest,
            &[ExpectedTensor::new("p", [5, 7])],
            &mapping,
            &options,
        )
    };
    let weights = ["b.weight", "a.weight"];
    let plan = |alias| plan_with(alias, &[weights]);
    let planned = plan(matrix().stored("b.weight")).unwrap();
    assert_eq!(
        planned.report.equivalence_planned,
        [
            CheckpointEquivalenceRecord::new("b.weight", "a.weight"),
            CheckpointEquivalenceRecord::new("b.weight_scale_inv", "a.weight_scale_inv"),
        ]
    );
    // Saying so for the scales as well changes nothing.
    let scales = ["b.weight_scale_inv", "a.weight_scale_inv"];
    assert_eq!(
        plan_with(matrix().stored("b.weight"), &[scales, weights]).unwrap(),
        planned
    );
    // They cannot be copies of the owner's scales and of another tensor.
    let mut stray = matrix().stored("b.weight");
    stray[1].name = "b.scale".into();
    let error = plan_with(stray, &[weights, ["b.scale", "a.weight"]]).unwrap_err();
    assert!(error.to_string().contains("`b.scale`"), "{error}");
    // The scales are compared as stored tensors; no source of a comparison is decoded.
    for equivalence in &planned.equivalences {
        assert_eq!(equivalence.alias.fp8, None);
        assert_eq!(equivalence.owner.fp8, None);
    }
    // Nine F32 scales are larger than 35 codes, and two copies of them are held.
    assert_eq!(planned.memory.largest_equivalence_pair_bytes, 2 * 9 * 4);
    // Copies are the same parameter only once.
    assert_eq!(planned.report.fp8.unwrap().matrices, 1);

    // Other scales: another dtype, although every value could be the same.
    let half = Matrix::random(1, [5, 7], Some([2, 3]), TensorDType::BF16);
    let error = plan(half.stored("b.weight")).unwrap_err().to_string();
    assert_eq!(
        error,
        "checkpoint tensor `b.weight_scale_inv` is not equivalent to owner \
         `a.weight_scale_inv`: dtype BF16 differs from owner dtype F32"
    );
    // A decoded copy beside an FP8 one is refused by its dtype.
    let error = plan([matrix().twin("b.weight"), vector("c")])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("dtype F32 differs from owner dtype F8_E4M3"),
        "{error}"
    );
    // The copy's scales must be there.
    let error = plan([matrix().stored_codes("b.weight"), vector("c")]).unwrap_err();
    assert!(
        matches!(&error, CheckpointError::InvalidFp8Matrix { tensor, .. } if tensor == "b.weight"),
        "{error:?}"
    );
}

/// The bound counts codes, both forms of the scales, and the decoded copy.
#[test]
fn staging_counts_every_buffer_of_the_decoding() {
    let block = Some([2, 3]);
    let tensors = Matrix::random(3, [6, 6], block, TensorDType::F16).stored("a.weight");
    let (_root, manifest) = discover(&[tensors.to_vec()], block);
    let plan = |mapping: &MappingPlan, expected: &[ExpectedTensor], dtype| {
        let options = policy(DTypePolicy::Cast(dtype));
        build_load_plan(&manifest, expected, mapping, &options).unwrap()
    };
    // 36 codes, and 6 scales in F16 and in F32.
    let reading = 36 + 6 * 2 + 6 * 4;

    let mut identity = MappingPlan::new();
    identity.map("a.weight", "p");
    let expected = [ExpectedTensor::new("p", [6, 6])];
    // The decoded copy is the output.
    let planned = plan(&identity, &expected, TensorDType::BF16);
    assert_eq!(
        planned.required_host_staging_bytes().unwrap(),
        reading + 36 * 2
    );

    let mut transpose = MappingPlan::new();
    transpose.transpose_2d("a.weight", "p");
    // Decoded copy and output are larger than what decoding needs only in F64.
    for (dtype, width) in [(TensorDType::BF16, 2), (TensorDType::F64, 8)] {
        let planned = plan(&transpose, &expected, dtype);
        assert_eq!(
            planned.required_host_staging_bytes().unwrap(),
            (reading + 36 * width).max(2 * 36 * width)
        );
    }

    let mut split = MappingPlan::new();
    split.split("a.weight", 1, [("q".into(), 1), ("k".into(), 5)]);
    let sections = [
        ExpectedTensor::new("q", [6, 1]),
        ExpectedTensor::new("k", [6, 5]),
    ];
    let planned = plan(&split, &sections, TensorDType::BF16);
    let bytes: Vec<_> = planned
        .tensors
        .iter()
        .map(|tensor| tensor.staging_bytes().unwrap())
        .collect();
    // The shared copy is F32. `k` needs it and its own 30 BF16 values, which is less.
    assert_eq!(bytes, [reading + 36 * 4; 2]);
    let wide = plan(&split, &sections, TensorDType::F64);
    let bytes: Vec<_> = wide
        .tensors
        .iter()
        .map(|tensor| tensor.staging_bytes().unwrap())
        .collect();
    assert_eq!(bytes, [36 * 4 + 30 * 8, reading + 36 * 4]);
}

/// The estimate covers an FP8 matrix whose parts lie in different shards.
#[test]
fn the_memory_estimate_covers_the_decoding() {
    // One scale per weight, stored alone, takes four times the bytes of the codes.
    let matrix = Matrix::random(4, [64, 64], Some([1, 1]), TensorDType::F32);
    let [codes, scales] = matrix.stored("a.weight");
    let (_root, manifest) = discover(&[vec![codes], vec![scales]], Some([1, 1]));
    let mut mapping = MappingPlan::new();
    mapping.map("a.weight", "p");
    let expected = [ExpectedTensor::new("p", [64, 64])];
    let plan = build_load_plan(&manifest, &expected, &mapping, &LoadOptions::default()).unwrap();
    let required = 4096 * (1 + 4 + 4 + 2);
    assert_eq!(plan.required_host_staging_bytes().unwrap(), required);
    assert_eq!(plan.memory.peak_host_staging_bytes, required);
    assert!(plan.memory.largest_shard_bytes + 4096 * 2 < required);
}

proptest! {
    /// Every matrix with its own grid is planned, and the source describes both tensors.
    #[test]
    fn fitting_pairs_are_planned(
        seed in any::<u64>(),
        shape in [1_usize..20, 1_usize..20],
        block in any_block(),
        scale_dtype in any_scale_dtype(),
    ) {
        let matrix = Matrix::random(seed, shape, block, scale_dtype);
        let expected = shape.map(|length| length as u64);
        let plan = plan_matrix(
            matrix.stored("a.weight").to_vec(),
            block,
            &expected,
            &LoadOptions::default(),
        );
        let plan = plan.unwrap();
        prop_assert_eq!(&plan.tensors[0].transform, &PlannedTransform::Identity);
        let source = &plan.tensors[0].sources[0];
        let fp8 = source.fp8.as_ref().unwrap();
        prop_assert_eq!(fp8.scales.dtype, scale_dtype);
        prop_assert_eq!(fp8.scales.shape.iter().product::<u64>(), matrix.scales.len() as u64);
        prop_assert_eq!(plan.report.fp8.unwrap().elements, expected.iter().product::<u64>());
    }
}
