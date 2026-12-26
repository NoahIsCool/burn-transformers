//! Reads the values of planned sources, which decodes matrices that are stored as FP8.
//!
//! The transformations of the executor work on one payload per source. For most sources that
//! is what the file contains. An FP8 matrix is two tensors, codes and scales, which this
//! module reads one after the other and decodes with [`crate::checkpoint::fp8`]. The result
//! is the payload that a file would contain if it stored the matrix itself. So no
//! transformation has a rule for FP8, and a [`TensorSource`] only ever delivers the bytes of
//! one stored tensor, whether it is the built-in one or a caller's.
//!
//! The planner chooses the dtype of that payload ([`PlannedTensor::payload_dtype`]): the
//! target's own, or F32 for a matrix that is split. While the matrix is decoded, the codes,
//! the scales as stored, the scales in F32, and the decoded copy are in memory together.
//! Only the copy is left when [`read_values`] returns.
//!
//! [`PlannedTensor::payload_dtype`]: crate::checkpoint::PlannedTensor

use burn::tensor::{bf16, f16};

use super::{
    ExecutionStats, SourceTensor, TensorSource,
    transform::{host_len, observe_peak, read_verified},
};
use crate::checkpoint::{
    CheckpointError, PlannedFp8, PlannedSource, Result, TensorDType,
    fp8::{Fp8Fault, Fp8Geometry, decode, e8m0_scale, fp8_geometry},
};

/// Checks the shapes and the block size of an FP8 matrix in a public load plan.
///
/// The planner builds only plans that pass. A caller may have changed one since then.
///
/// # Errors
///
/// [`CheckpointError::InvalidFp8Matrix`] names the matrix, both shapes, and the block size.
pub(super) fn planned_geometry(source: &PlannedSource, fp8: &PlannedFp8) -> Result<Fp8Geometry> {
    fp8_geometry(&source.shape, &fp8.scales.shape, fp8.block_size).map_err(|error| {
        CheckpointError::InvalidFp8Matrix {
            tensor: source.name.clone(),
            reason: format!(
                "{error}; the load plan has shape {:?}, scales `{}` of shape {:?}, and block size \
                 {:?}",
                source.shape, fp8.scales.name, fp8.scales.shape, fp8.block_size
            ),
        }
    })
}

/// Reads one source, and decodes it into `dtype` if it is stored as FP8.
///
/// The payload of any other source has its stored dtype, and `dtype` does not matter then.
/// `held` is the size of an output that the caller has allocated already. It counts for the
/// staging high-water mark.
///
/// # Errors
///
/// Besides the errors of reading, [`CheckpointError::InvalidTensorPayload`] names the tensor
/// that holds an unusable scale or a NaN code, and where it is.
pub(super) fn read_values<S: TensorSource>(
    source: &mut S,
    planned: &PlannedSource,
    dtype: TensorDType,
    held: usize,
    stats: &mut ExecutionStats,
) -> Result<SourceTensor> {
    let Some(fp8) = &planned.fp8 else {
        return read_verified(source, planned, stats);
    };
    let geometry = planned_geometry(planned, fp8)?;
    let codes = read_verified(source, &planned.as_stored(), stats)?;
    let stored = read_verified(source, &fp8.scales, stats)?;
    let scales = scale_patterns(&stored)?;
    let buffers = [
        codes.byte_len(),
        stored.byte_len(),
        size_of_val(scales.as_slice()),
        host_len(dtype.tensor_storage_bytes(&planned.shape)?)?,
        held,
    ];
    let staged = buffers.into_iter().try_fold(0, usize::checked_add).ok_or(
        CheckpointError::ArithmeticOverflow {
            context: "adding up the buffers of an FP8 matrix",
        },
    )?;
    observe_peak(stats, staged, 0, &planned.name)?;
    let payloads = Fp8Payloads {
        matrix: &planned.name,
        scale_tensor: &fp8.scales.name,
        geometry,
        codes: codes.bytes(),
        scales: &scales,
    };
    SourceTensor::new(
        &*planned.name,
        &*planned.shape,
        dtype,
        payloads.decode(dtype)?,
    )
}

/// Returns the F32 patterns of stored scales. No value is rounded.
fn scale_patterns(scales: &SourceTensor) -> Result<Vec<u32>> {
    /// Applies `widen` to the bytes of every scale.
    fn widened<const W: usize>(bytes: &[u8], widen: impl Fn([u8; W]) -> u32) -> Vec<u32> {
        let (scales, _) = bytes.as_chunks();
        scales.iter().map(|&scale| widen(scale)).collect()
    }
    let bytes = scales.bytes();
    match scales.dtype() {
        TensorDType::F32 => Ok(widened(bytes, u32::from_le_bytes)),
        TensorDType::BF16 => Ok(widened(bytes, |scale| {
            bf16::from_le_bytes(scale).to_f32().to_bits()
        })),
        TensorDType::F16 => Ok(widened(bytes, |scale| {
            f16::from_le_bytes(scale).to_f32().to_bits()
        })),
        TensorDType::F8_E8M0 => Ok(widened(bytes, |[code]| e8m0_scale(code))),
        dtype => Err(CheckpointError::UnsupportedRuntimeDType { dtype }),
    }
}

/// The two payloads of one FP8 matrix, ready to be decoded.
struct Fp8Payloads<'a> {
    /// Name of the tensor with the codes, for errors.
    matrix: &'a str,
    /// Name of the tensor with the scales, for errors.
    scale_tensor: &'a str,
    /// Extents of the matrix and its grid.
    geometry: Fp8Geometry,
    /// One byte per weight.
    codes: &'a [u8],
    /// One F32 pattern per block.
    scales: &'a [u32],
}

impl Fp8Payloads<'_> {
    /// Returns the matrix in little-endian bytes of `dtype`, as a file would store it.
    ///
    /// F16 and BF16 round the F32 products to nearest with ties to even. F32 and F64 hold
    /// them exactly.
    fn decode(&self, dtype: TensorDType) -> Result<Vec<u8>> {
        match dtype {
            TensorDType::F16 => {
                self.decode_with(|bits| f16::from_f32(f32::from_bits(bits)).to_le_bytes())
            }
            TensorDType::BF16 => {
                self.decode_with(|bits| bf16::from_f32(f32::from_bits(bits)).to_le_bytes())
            }
            TensorDType::F32 => self.decode_with(u32::to_le_bytes),
            TensorDType::F64 => {
                self.decode_with(|bits| f64::from(f32::from_bits(bits)).to_le_bytes())
            }
            target_dtype => Err(CheckpointError::UnsupportedDTypeConversion {
                source_dtype: TensorDType::F8_E4M3,
                target_dtype,
            }),
        }
    }

    /// Decodes the matrix with one dtype's encoder of F32 patterns.
    fn decode_with<const W: usize>(
        &self,
        encode: impl Fn(u32) -> [u8; W] + Copy + Send + Sync,
    ) -> Result<Vec<u8>> {
        let weights = self.geometry.values();
        let mut values: Vec<[u8; W]> = Vec::new();
        values
            .try_reserve_exact(weights)
            .map_err(|_| CheckpointError::AllocationFailed {
                bytes: (weights as u64).saturating_mul(W as u64),
                context: "decoding an FP8 matrix",
            })?;
        values.resize(weights, [0; W]);
        decode(self.codes, self.scales, self.geometry, encode, &mut values)
            .map_err(|fault| self.invalid(fault))?;
        Ok(values.into_flattened())
    }

    /// Attributes a decoding fault to the tensor that contains it.
    fn invalid(&self, fault: Fp8Fault) -> CheckpointError {
        let tensor = match fault {
            Fp8Fault::Scale { .. } => self.scale_tensor,
            Fp8Fault::Code { .. } | Fp8Fault::Length => self.matrix,
        };
        CheckpointError::InvalidTensorPayload {
            tensor: tensor.to_owned(),
            reason: fault.to_string(),
        }
    }
}

#[cfg(test)]
#[path = "fp8_tests.rs"]
mod tests;
