//! Complete tiny checkpoints for the unit tests of the loaders.
//!
//! `tests/fixtures/tiny_goldens` holds one small model per case: its
//! configuration, its random weights, and the reference outputs that belong
//! to exactly these weights. The integration tests compare with those outputs.
//! A unit test of a loader needs a folder with every tensor of the family, but
//! not those particular weights. [`tiny_checkpoint`] therefore takes only the
//! configuration of a case and writes seeded numbers for every tensor that the
//! family's own checkpoint contract names. So the published crate can leave
//! the weights and the reference outputs out. [`seeded_checkpoint`] writes such
//! numbers for the tensors of any contract.

use std::{
    ops::Deref,
    path::{Path, PathBuf},
};

use safetensors::{Dtype, tensor::TensorView};

use crate::{
    checkpoint::{ExpectedTensor, MappingPlan, TensorOperation, TensorTransform},
    models::{
        config::ModelConfig,
        gemma::{GemmaCheckpointOptions, GemmaConfig},
        llama::{LlamaCheckpointOptions, LlamaFamilyConfig},
    },
};

/// A checkpoint folder that is deleted together with this value.
pub(crate) struct TinyCheckpoint(
    /// The temporary folder.
    tempfile::TempDir,
);

impl Deref for TinyCheckpoint {
    /// A checkpoint folder is used like its path.
    type Target = Path;

    /// The path of the folder.
    fn deref(&self) -> &Path {
        self.0.path()
    }
}

impl AsRef<Path> for TinyCheckpoint {
    /// The path of the folder.
    fn as_ref(&self) -> &Path {
        self
    }
}

/// Path of the committed configuration of `case`.
fn committed_config(case: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny_goldens")
        .join(case)
        .join("config.json")
}

/// Name and shape of every tensor that a checkpoint must store for `mappings`.
///
/// An alias takes the values of another target and stores nothing. A split
/// tensor is as long as all its sections. No contract without MXFP4 needs
/// another operation than these.
pub(crate) fn stored_tensors(
    expected: &[ExpectedTensor],
    mappings: &MappingPlan,
) -> Vec<(String, Vec<usize>)> {
    let shape_of = |target: &str| -> Vec<usize> {
        expected
            .iter()
            .find(|tensor| tensor.name == target)
            .unwrap_or_else(|| panic!("mapping target `{target}` must be expected"))
            .shape
            .iter()
            .map(|extent| usize::try_from(*extent).unwrap())
            .collect()
    };
    mappings
        .operations()
        .iter()
        .filter_map(|operation| match operation {
            TensorOperation::Map {
                source,
                target,
                transform,
            } => {
                let mut shape = shape_of(target);
                match transform {
                    TensorTransform::Identity => {}
                    TensorTransform::Transpose2d => {
                        assert_eq!(shape.len(), 2, "a transposed tensor must have rank two");
                        shape.reverse();
                    }
                }
                Some((source.clone(), shape))
            }
            TensorOperation::Split {
                source,
                axis,
                targets,
            } => {
                let mut shape = shape_of(&targets[0].0);
                shape[*axis] = targets
                    .iter()
                    .map(|(_, length)| usize::try_from(*length).unwrap())
                    .sum();
                Some((source.clone(), shape))
            }
            TensorOperation::Alias { .. } => None,
            TensorOperation::Concatenate { .. } | TensorOperation::DequantizeMxfp4 { .. } => {
                panic!("a tiny checkpoint supports map, split, and alias contracts only")
            }
        })
        .collect()
}

/// `count` reproducible numbers, uniform in `[-0.25, 0.25)`, that depend on `name`.
///
/// SplitMix64 (Steele, Lea, and Flood 2014) starts from the FNV-1a hash of the
/// name, so no two tensors hold the same values.
pub(super) fn seeded_values(name: &str, count: usize) -> Vec<f32> {
    let mut state = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            mixed ^= mixed >> 31;
            // The upper 24 bits are an integer that F32 represents exactly.
            (mixed >> 40) as f32 / (1_u32 << 25) as f32 - 0.25
        })
        .collect()
}

/// A folder with the text of a configuration and seeded F32 values for `tensors`.
///
/// `adjust` gets the name of a tensor and one of its [`seeded_values`], and returns what the
/// file should hold instead.
pub(crate) fn seeded_checkpoint(
    config: &str,
    tensors: &[(String, Vec<usize>)],
    adjust: impl Fn(&str, f32) -> f32,
) -> TinyCheckpoint {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("config.json"), config).unwrap();
    let payloads: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(name, shape)| {
            seeded_values(name, shape.iter().product())
                .into_iter()
                .flat_map(|value| adjust(name, value).to_le_bytes())
                .collect()
        })
        .collect();
    let views = tensors.iter().zip(&payloads).map(|((name, shape), bytes)| {
        let view = TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap();
        (name.as_str(), view)
    });
    let file = safetensors::serialize(views, None).unwrap();
    std::fs::write(folder.path().join("model.safetensors"), file).unwrap();
    TinyCheckpoint(folder)
}

/// A folder with the committed configuration of a Llama or Gemma `case` and seeded weights.
///
/// Every call writes its own folder, and every folder of one case holds the
/// same bytes.
pub(crate) fn tiny_checkpoint(case: &str) -> TinyCheckpoint {
    let text = std::fs::read_to_string(committed_config(case)).unwrap();
    let tensors = if case.starts_with("gemma") {
        let config = GemmaConfig::from_json_str(&text).unwrap();
        let contract = config
            .checkpoint_contract(GemmaCheckpointOptions::default())
            .unwrap();
        stored_tensors(contract.expected_tensors(), contract.mappings())
    } else {
        let config = LlamaFamilyConfig::from_json_str(&text).unwrap();
        let contract = config
            .checkpoint_contract(LlamaCheckpointOptions::default())
            .unwrap();
        stored_tensors(contract.expected_tensors(), contract.mappings())
    };
    seeded_checkpoint(&text, &tensors, |_, value| value)
}
