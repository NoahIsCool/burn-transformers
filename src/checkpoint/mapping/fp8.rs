//! Pairs the matrices that a checkpoint stores as FP8 with their scales.
//!
//! The mapping of a model family names the matrix alone, as if it were stored in BF16. When
//! the planner meets a source of dtype `F8_E4M3`, this module finds the tensor with its
//! scales, checks that the two belong together, and records both in one [`PlannedSource`].
//! The executor decodes them when it reads the source, before any transformation, so
//! renames, transposes, splits, concatenations, ties, and packing need no rule for FP8.
//!
//! # Names of the scales
//!
//! | Matrix | Scales | Used by |
//! | --- | --- | --- |
//! | `<name>` | `<name>_scale_inv` | DeepSeek-V3, V3.1, V3.2, and R1, Kimi K2, MiniMax-M2, and the `-FP8` editions of Qwen3 and Qwen3.5 |
//! | `<stem>.weight` | `<stem>.scale` | DeepSeek-V4 |
//!
//! Under both names they are the factors by which the codes are multiplied. A checkpoint
//! that has both for one matrix is refused, since nothing says which one counts.
//!
//! A third name is not known here: in the FP8 edition of Qwen4, `ngram_embedding.weight_scale`
//! is one factor for all shards of the n-gram table (`ngram_embedding.shard_0.weight` and so
//! on). A family that reads this table needs a rule for it, and gets the error about missing
//! scales until then.
//!
//! The scales are consumed with their matrix, so they are neither missing nor unexpected.
//! Scales whose matrix is absent or not stored as FP8 belong to nothing and stay unexpected
//! tensors.
//!
//! # The weights beside the matrices
//!
//! Under [`DTypePolicy::Auto`](super::DTypePolicy::Auto) a matrix becomes BF16, and every
//! other weight keeps its stored dtype. Published checkpoints store those weights in one of
//! two ways, which [`lacks_bf16`] tells apart:
//!
//! - Most have BF16 embeddings, and F32 only for vectors that the model reads in F32 whatever
//!   its dtype is: the correction biases of DeepSeek-V3's experts, the norms of V3.1-Terminus,
//!   the decay rates of Qwen3.5. Those must stay as they are.
//! - `Qwen3-30B-A3B-FP8` and `Qwen3-235B-A22B-FP8` have nothing in BF16: the embedding, the
//!   routers, the norms, and the output matrix are all in F32. An F32 embedding makes F32
//!   activations, which no BF16 matrix can be multiplied by. Every weight becomes BF16 then,
//!   as in the editions of these models without FP8.
//!
//! Only tensors that the model reads count. An image encoder or a draft layer that is skipped
//! may be stored in any dtype.

use std::slice;

use super::{
    CheckpointError, CheckpointManifest, MappingPlan, PlannedFp8, PlannedSource, Result,
    TensorDType, TensorInventory, TensorOperation,
};
use crate::checkpoint::fp8::fp8_geometry;

/// Describes how the values of `tensor` are read: with its scales if it is stored as FP8.
///
/// # Errors
///
/// [`CheckpointError::InvalidFp8Matrix`] names the matrix and says why it cannot be decoded:
/// its scales are missing or stored under both names, have an unsuitable dtype, or do not
/// fit the matrix and the checkpoint's block size.
pub(super) fn planned_source(
    manifest: &CheckpointManifest,
    tensor: &TensorInventory,
) -> Result<PlannedSource> {
    let mut source = PlannedSource::from(tensor);
    if tensor.dtype != TensorDType::F8_E4M3 {
        return Ok(source);
    }
    let scales = find_scales(manifest, tensor)?;
    if !scales.dtype.holds_fp8_scales() {
        return Err(invalid(
            tensor,
            format!(
                "its scales `{}` are stored as {}, not as F32, BF16, F16, or F8_E8M0",
                scales.name, scales.dtype
            ),
        ));
    }
    let blocks = manifest.fp8_block_size.as_ref().ok_or_else(|| {
        invalid(
            tensor,
            "the manifest does not record the block size of the checkpoint".into(),
        )
    })?;
    fp8_geometry(&tensor.shape, &scales.shape, blocks.size).map_err(|error| {
        invalid(
            tensor,
            format!(
                "{error}; it has shape {:?}, its scales `{}` have shape {:?}, and the checkpoint \
                 has {blocks}",
                tensor.shape, scales.name, scales.shape
            ),
        )
    })?;
    source.fp8 = Some(Box::new(PlannedFp8 {
        scales: scales.into(),
        block_size: blocks.size,
    }));
    Ok(source)
}

/// Finds the one tensor that holds the scales of the FP8 matrix `tensor`.
///
/// # Errors
///
/// [`CheckpointError::InvalidFp8Matrix`] names the matrix and the tensors that were looked
/// for, or the two that were found.
pub(super) fn find_scales<'a>(
    manifest: &'a CheckpointManifest,
    tensor: &TensorInventory,
) -> Result<&'a TensorInventory> {
    let suffixed = format!("{}_scale_inv", tensor.name);
    let sibling = tensor
        .name
        .strip_suffix(".weight")
        .map(|stem| format!("{stem}.scale"));
    let stored = |name: &String| manifest.tensors.get(name);
    let reason = match (stored(&suffixed), sibling.as_ref().and_then(stored)) {
        (Some(scales), None) | (None, Some(scales)) => return Ok(scales),
        (Some(first), Some(second)) => format!(
            "it has scales under two names, `{}` and `{}`",
            first.name, second.name
        ),
        (None, None) => match sibling {
            Some(sibling) => format!(
                "its scales are missing; the checkpoint has neither `{suffixed}` nor `{sibling}`"
            ),
            None => format!("its scales are missing; the checkpoint has no `{suffixed}`"),
        },
    };
    Err(invalid(tensor, reason))
}

/// Whether the model reads FP8 matrices, and none of its other weights is stored in BF16.
///
/// The scales of the matrices are not weights. No mapping names them, so they do not count.
pub(super) fn lacks_bf16(manifest: &CheckpointManifest, mappings: &MappingPlan) -> bool {
    let mut reads_fp8 = false;
    for operation in mappings.operations() {
        let sources = match operation {
            TensorOperation::Map { source, .. } | TensorOperation::Split { source, .. } => {
                slice::from_ref(source)
            }
            TensorOperation::Concatenate { sources, .. } => sources,
            // An alias reads nothing, and MXFP4 blocks have no dtype of their own.
            TensorOperation::Alias { .. } | TensorOperation::DequantizeMxfp4 { .. } => &[],
        };
        for tensor in sources.iter().filter_map(|name| manifest.tensor(name)) {
            match tensor.dtype {
                TensorDType::BF16 => return false,
                TensorDType::F8_E4M3 => reads_fp8 = true,
                _ => {}
            }
        }
    }
    reads_fp8
}

/// Builds the error for a matrix that cannot be decoded.
fn invalid(tensor: &TensorInventory, reason: String) -> CheckpointError {
    CheckpointError::InvalidFp8Matrix {
        tensor: tensor.name.clone(),
        reason,
    }
}

#[cfg(test)]
#[path = "fp8_tests.rs"]
mod tests;
