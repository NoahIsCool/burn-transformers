//! Adapter folders: orientation, stacked experts, dtypes, and what is refused.

use std::fs;

use burn::backend::Flex;
use proptest::prelude::*;
use serde_json::{Value, json};

use super::*;
use crate::adapter::test_support::{RawTensor, write_safetensors};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Path of the module that most tests adapt.
const MODULE: &str = "model.layers.0.self_attn.q_proj";

/// Path of the experts that the tests of stacked parameters adapt.
const EXPERTS: &str = "model.layers.0.mlp.experts";

/// Returns an F32 tensor whose entries count up from `start`.
fn counting(name: &str, shape: &[usize], start: f32) -> RawTensor {
    let count = shape.iter().product::<usize>();
    let bytes = (0..count).flat_map(|index| (start + index as f32).to_le_bytes());
    (name.to_owned(), "F32", shape.to_vec(), bytes.collect())
}

/// Returns both factors of an ordinary module with rank `rank`.
fn pair(module: &str, [output, rank, input]: [usize; 3]) -> [RawTensor; 2] {
    [
        counting(
            &format!("base_model.model.{module}.lora_A.weight"),
            &[rank, input],
            0.0,
        ),
        counting(
            &format!("base_model.model.{module}.lora_B.weight"),
            &[output, rank],
            100.0,
        ),
    ]
}

/// Writes a folder with `options` beside the adapter type and loads it.
fn loaded(options: Value, tensors: &[RawTensor]) -> Result<PeftAdapter<B>> {
    let folder = tempfile::tempdir().unwrap();
    write(folder.path(), options, tensors);
    PeftAdapter::load(folder.path(), "a", &Default::default())
}

/// Writes both files of an adapter folder.
fn write(folder: &Path, mut options: Value, tensors: &[RawTensor]) {
    options["peft_type"] = "LORA".into();
    fs::write(folder.join(CONFIG_FILE), options.to_string()).unwrap();
    write_safetensors(&folder.join(WEIGHTS_FILE), tensors);
}

/// Returns the entries of a tensor in row-major order.
fn values<const D: usize>(tensor: &Tensor<B, D>) -> Vec<f32> {
    tensor.to_data().convert::<f32>().to_vec().unwrap()
}

/// `D = lora_Aᵀ`, `U = lora_Bᵀ`, whichever of the accepted names the file uses.
#[test]
fn factors_are_transposed() {
    for (prefix, adapter) in [
        ("base_model.model.", ""),
        ("base_model.model.", ".default"),
        ("", ""),
        ("", ".pirate"),
    ] {
        let name = |factor| format!("{prefix}{MODULE}.{factor}{adapter}.weight");
        let tensors = [
            counting(&name("lora_A"), &[2, 3], 0.0),
            counting(&name("lora_B"), &[4, 2], 10.0),
        ];
        let adapter = loaded(json!({"r": 2, "lora_alpha": 3}), &tensors).unwrap();
        assert_eq!((adapter.set().len(), adapter.set().name()), (1, "a"));
        let update = adapter.set().module(MODULE).unwrap();
        assert_eq!(update.scale, 1.5);
        let AdapterFactors::Matrix { down, up } = &update.factors else {
            panic!("an ordinary module has no stacked factors");
        };
        assert_eq!((down.dims(), up.dims()), ([3, 2], [2, 4]));
        assert_eq!(values(down), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        assert_eq!(values(up), [10.0, 12.0, 14.0, 16.0, 11.0, 13.0, 15.0, 17.0]);
    }
}

/// The update of every expert is the one that PEFT computes.
///
/// The expected entries come from the formula in the module documentation, evaluated
/// with loops over the counted-up entries of the file.
#[test]
fn stacked_factors_follow_the_formula_of_peft() {
    let (experts, rank) = (3, 2);
    // Innermost wrapper first: the order in which Transformers registers them.
    let parameters = [("gate_up_proj", [10, 4]), ("down_proj", [4, 5])];
    for adapted in [&parameters[..], &parameters[..1], &parameters[1..]] {
        let mut tensors = Vec::new();
        for (position, (_, [first, second])) in adapted.iter().enumerate() {
            let wrappers = ".base_layer".repeat(adapted.len() - 1 - position);
            let name = |factor| format!("base_model.model.{EXPERTS}{wrappers}.{factor}.weight");
            tensors.push(counting(&name("lora_A"), &[rank * experts, *first], 1.0));
            tensors.push(counting(&name("lora_B"), &[*second, rank * experts], 2.0));
        }
        let targets: Vec<_> = adapted
            .iter()
            .map(|(parameter, _)| format!("mlp.experts.{parameter}"))
            .collect();
        let options = json!({"r": rank, "lora_alpha": 1, "target_parameters": targets});
        let adapter = loaded(options, &tensors).unwrap();
        assert_eq!(adapter.set().len(), adapted.len());
        for (parameter, [first, second]) in adapted {
            let update = adapter
                .set()
                .module(&format!("{EXPERTS}.{parameter}"))
                .unwrap();
            assert_eq!(update.scale, 0.5);
            let AdapterFactors::Stacked {
                first: f,
                second: s,
            } = &update.factors
            else {
                panic!("{parameter} is stacked");
            };
            let delta = values(&f.clone().matmul(s.clone()));
            let a = |row: usize, column: usize| (1 + row * first + column) as f32;
            let b = |row: usize, column: usize| (2 + row * rank * experts + column) as f32;
            for expert in 0..experts {
                for i in 0..*first {
                    for o in 0..*second {
                        let expected: f32 = (0..rank)
                            .map(|k| b(o, k * experts + expert) * a(expert * rank + k, i))
                            .sum();
                        let position = (expert * first + i) * second + o;
                        assert_eq!(delta[position], expected, "{parameter} {expert} {i} {o}");
                    }
                }
            }
        }
    }
}

/// Joining stacked factors restores the tensors of the file.
#[test]
fn stacking_inverts_unstacking() {
    let a = Tensor::<B, 2>::from_data(
        TensorData::new((0..24).map(|index| index as f32).collect(), [6, 4]),
        &Default::default(),
    );
    let b = Tensor::<B, 2>::from_data(
        TensorData::new((0..30).map(|index| index as f32).collect(), [5, 6]),
        &Default::default(),
    );
    let AdapterFactors::Stacked { first, second } = unstack(a.clone(), b.clone(), 3) else {
        panic!("stacked factors");
    };
    assert_eq!((first.dims(), second.dims()), ([3, 4, 2], [3, 2, 5]));
    let (joined_a, joined_b) = stack(first, second);
    assert_eq!(values(&joined_a), values(&a));
    assert_eq!(values(&joined_b), values(&b));
}

/// A matrix named as a parameter is the matrix of its module.
///
/// PEFT matches its patterns with the name of the parameter then.
#[test]
fn an_adapted_weight_is_an_ordinary_module() {
    let options = json!({
        "r": 8,
        "target_parameters": ["mlp.gate.weight"],
        "rank_pattern": {"mlp.gate.weight": 2, "mlp.gate": 4},
    });
    let adapter = loaded(options, &pair("model.layers.1.mlp.gate", [5, 2, 3])).unwrap();
    let update = adapter.set().module("model.layers.1.mlp.gate").unwrap();
    assert_eq!((update.factors.rank(), update.scale), (2, 4.0));
}

/// Factors keep the dtype of the file.
#[test]
fn stored_dtypes_are_kept() {
    for (dtype, bytes, expected) in [
        ("F16", 0x3c00_u16.to_le_bytes().to_vec(), DType::F16),
        ("BF16", 0x3f80_u16.to_le_bytes().to_vec(), DType::BF16),
        ("F32", 1.0_f32.to_le_bytes().to_vec(), DType::F32),
        ("F64", 1.0_f64.to_le_bytes().to_vec(), DType::F64),
    ] {
        let tensors = pair(MODULE, [4, 1, 3]).map(|(name, _, shape, _)| {
            let count = shape.iter().product();
            (name, dtype, shape, bytes.repeat(count))
        });
        let adapter = loaded(json!({"r": 1}), &tensors).unwrap();
        let factors = &adapter.set().module(MODULE).unwrap().factors;
        assert_eq!(factors.dtype(), expected);
        let AdapterFactors::Matrix { down, up } = factors else {
            panic!("an ordinary module");
        };
        assert_eq!((values(down), values(up)), (vec![1.0; 3], vec![1.0; 4]));
    }
}

/// Files whose tensors and options do not belong together are refused by name.
#[test]
fn inconsistent_files_are_refused() {
    let plain = || pair(MODULE, [4, 2, 3]).to_vec();
    let renamed = |from: &str, to: &str| {
        let mut tensors = plain();
        for (name, ..) in &mut tensors {
            *name = name.replace(from, to);
        }
        tensors
    };
    let with = |extra: RawTensor| {
        let mut tensors = plain();
        tensors.push(extra);
        tensors
    };
    let rank = json!({"r": 2});
    let experts = json!({"r": 2, "target_parameters": ["mlp.experts.down_proj"]});
    let both = json!({
        "r": 2,
        "target_parameters": ["mlp.experts.down_proj", "mlp.experts.gate_up_proj"],
    });
    for (options, tensors, expected) in [
        // One factor is missing.
        (rank.clone(), plain()[..1].to_vec(), "lacks its lora_B"),
        (rank.clone(), plain()[1..].to_vec(), "lacks its lora_A"),
        // Another rank than the configuration, or two ranks.
        (json!({"r": 4}), plain(), "rank 4"),
        (
            rank.clone(),
            vec![plain()[0].clone(), pair(MODULE, [4, 3, 3])[1].clone()],
            "one rank",
        ),
        // Tensors beside the factors.
        (
            rank.clone(),
            with(counting("base_model.model.lm_head.weight", &[4, 3], 0.0)),
            "lm_head.weight",
        ),
        (
            rank.clone(),
            with(counting(
                "base_model.model.lm_head.lora_A.other.weight",
                &[2, 3],
                0.0,
            )),
            "several adapters",
        ),
        // Another number of axes.
        (
            rank.clone(),
            vec![
                counting(&format!("{MODULE}.lora_A.weight"), &[2, 3, 1, 1], 0.0),
                counting(&format!("{MODULE}.lora_B.weight"), &[4, 2, 1, 1], 0.0),
            ],
            "convolutions",
        ),
        // Matrices without entries.
        (
            rank.clone(),
            pair(MODULE, [4, 2, 0]).to_vec(),
            "with entries",
        ),
        (
            experts.clone(),
            pair(EXPERTS, [0, 4, 3]).to_vec(),
            "with entries",
        ),
        // Entries that are no numbers or no floating values.
        (
            rank.clone(),
            with_entry(plain(), f32::NAN.to_le_bytes()),
            "not finite",
        ),
        (
            rank.clone(),
            plain()
                .into_iter()
                .map(|(name, _, shape, bytes)| (name, "I32", shape, bytes))
                .collect(),
            "dense floating dtype",
        ),
        // Wrappers that the options do not explain.
        (
            rank,
            renamed(".lora", ".base_layer.lora"),
            "target_parameters names none",
        ),
        (
            both,
            renamed(MODULE, EXPERTS),
            "selects 2 of its parameters",
        ),
        // Stacks with a part of an expert, or with a single one.
        (
            experts.clone(),
            pair(EXPERTS, [4, 5, 3]).to_vec(),
            "multiple of 2",
        ),
        (
            experts,
            pair(EXPERTS, [4, 2, 3]).to_vec(),
            "at least two experts",
        ),
    ] {
        let error = loaded(options.clone(), &tensors).unwrap_err().to_string();
        assert!(error.contains(expected), "{options}: {error}");
    }
}

/// Two small matrices are accepted exactly if they have entries and as many ranks as the
/// options say, or that many for each of at least two stacked experts.
#[test]
fn every_small_shape_is_judged() {
    let judge = |stacked: bool, rank: usize, [rows, input, output, columns]: [usize; 4]| {
        let owner = if stacked { EXPERTS } else { MODULE };
        let tensors = [
            counting(&format!("{owner}.lora_A.weight"), &[rows, input], 0.0),
            counting(&format!("{owner}.lora_B.weight"), &[output, columns], 0.0),
        ];
        let parameters = stacked.then_some(["experts.down_proj"]);
        let ranks_fit = if stacked {
            rows % rank == 0 && rows / rank >= 2
        } else {
            rows == rank
        };
        assert_eq!(
            loaded(
                json!({"r": rank, "target_parameters": parameters}),
                &tensors
            )
            .is_ok(),
            ranks_fit && rows == columns && input > 0 && output > 0,
            "{owner} with rank {rank}: {rows}x{input} and {output}x{columns}"
        );
    };
    let extents = [0, 1, 2, 4];
    for index in 0..256 {
        let shapes = [index / 64, index / 16 % 4, index / 4 % 4, index % 4].map(|i| extents[i]);
        for rank in [1, 2] {
            judge(false, rank, shapes);
            judge(true, rank, shapes);
        }
    }
}

/// Overwrites the first entry of the first tensor.
fn with_entry(mut tensors: Vec<RawTensor>, entry: [u8; 4]) -> Vec<RawTensor> {
    tensors[0].3[..4].copy_from_slice(&entry);
    tensors
}

/// Missing files, pickles and exceeded limits are errors that name the file.
#[test]
fn folders_without_usable_files_are_refused() {
    let folder = tempfile::tempdir().unwrap();
    let load = |limits: &ArtifactLimits| {
        PeftAdapter::<B>::load_with(folder.path(), "a", &Default::default(), limits)
            .unwrap_err()
            .to_string()
    };
    let limits = ArtifactLimits::default();
    assert!(load(&limits).contains(CONFIG_FILE));

    fs::write(folder.path().join(CONFIG_FILE), r#"{"peft_type": "LORA"}"#).unwrap();
    assert!(load(&limits).contains(WEIGHTS_FILE));
    fs::write(folder.path().join(PICKLE_FILE), b"pickle").unwrap();
    let error = load(&limits);
    assert!(
        error.contains(PICKLE_FILE) && error.contains("not read"),
        "{error}"
    );

    write(folder.path(), json!({"r": 2}), &pair(MODULE, [4, 2, 3]));
    let small = ArtifactLimits {
        max_tensors: 1,
        ..limits.clone()
    };
    assert!(load(&small).contains("limit"), "{}", load(&small));
    assert!(PeftAdapter::<B>::load(folder.path(), "", &Default::default()).is_err());

    let long = vec![b' '; MAX_CONFIG_BYTES as usize + 1];
    fs::write(folder.path().join(CONFIG_FILE), long).unwrap();
    assert!(load(&limits).contains("exceeds"));
}

/// A file without factors is an adapter without modules.
#[test]
fn an_empty_file_is_an_empty_set() {
    let adapter = loaded(json!({"target_modules": ["q_proj"]}), &[]).unwrap();
    assert!(adapter.set().is_empty());
}

proptest! {
    /// Whatever fits together or not, reading a folder never panics or loses a tensor.
    #[test]
    fn arbitrary_folders_never_panic(
        rank in 0_usize..4,
        [rows, input, output, columns] in prop::array::uniform4(0_usize..5),
        depths in prop::sample::subsequence(vec![0_usize, 1, 2], 0..3),
        targets in prop::sample::subsequence(
            vec!["down_proj", "gate_up_proj", "weight", "other"],
            0..3,
        ),
    ) {
        let mut tensors = std::collections::BTreeMap::new();
        for depth in depths {
            let wrappers = ".base_layer".repeat(depth);
            let name = |factor| format!("{EXPERTS}{wrappers}.{factor}.weight");
            for tensor in [
                counting(&name("lora_A"), &[rows, input], 0.0),
                counting(&name("lora_B"), &[output, columns], 0.0),
            ] {
                tensors.insert(tensor.0.clone(), tensor);
            }
        }
        let tensors: Vec<_> = tensors.into_values().collect();
        let targets: Vec<_> = targets.iter().map(|name| format!("experts.{name}")).collect();
        let options = json!({"r": rank, "target_parameters": targets});
        if let Ok(adapter) = loaded(options, &tensors) {
            let entries: usize = tensors.iter().map(|(.., bytes)| bytes.len() / 4).sum();
            prop_assert_eq!(adapter.set().num_params(), entries);
        }
    }
}
