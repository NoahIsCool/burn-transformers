//! Captured activations: the parts passes record, how they join, and their gradients.
//!
//! One pass records one *part* of a capture: the selected columns it holds.
//! After a single pass that part is the capture. After a generation the parts
//! are joined along the token axis into the tensor one stateless pass over the
//! whole sequence would have captured:
//!
//! - columns no pass processed (padding a coordinator skipped) read zero;
//! - an attention row computed when only `K_i` keys existed is extended with
//!   zeros to the final key axis, because a causal query never attends to later
//!   keys, so their entries in the stateless pattern are zero as well.
//!
//! # Gradients at an activation
//!
//! Burn keeps gradients of leaves only, and a captured activation `a` is not a
//! leaf. A capture that retains gradients therefore adds a zero leaf, the
//! *probe* `p = 0`, to the activation and lets the model continue with `a + p`:
//!
//! ```text
//! ∂L/∂p |_{p = 0} = ∂L/∂(a + p) = ∂L/∂a
//! ```
//!
//! The forward values do not change (a negative zero may become positive), no
//! parameter has to require gradients, and only computation downstream of the
//! earliest probe is recorded.

use core::ops::Range;

use burn::tensor::{DType, Tensor, backend::Backend};

use super::window::{JoinStep, OPEN_END, join_steps, joined_columns, split_axis};
use crate::{Error, Result};

/// Rank-independent activation retained with its original shape.
#[derive(Clone)]
pub(super) struct Saved<B: Backend> {
    /// Flattened activation, detached only when requested by the capture policy.
    pub(super) tensor: Tensor<B, 1>,
    /// Runtime dimensions restored when reading or editing the capture.
    pub(super) shape: Vec<usize>,
}

impl<B: Backend> Saved<B> {
    /// Forgets the static rank of a tensor.
    pub(super) fn from_tensor<const D: usize>(tensor: Tensor<B, D>) -> Self {
        Self {
            shape: tensor.dims().to_vec(),
            tensor: tensor.flatten(0, D - 1),
        }
    }

    /// Restores the static rank, or returns `None` when it differs.
    pub(super) fn to_tensor<const D: usize>(&self) -> Option<Tensor<B, D>> {
        let shape: [usize; D] = self.shape.clone().try_into().ok()?;
        Some(self.tensor.clone().reshape(shape))
    }
}

/// What one pass recorded for a capture.
pub(super) struct Part<B: Backend> {
    /// Flattened selected values, or `None` when no selected key existed yet.
    pub(super) values: Option<Tensor<B, 1>>,
    /// Zero leaf added to the activation when the capture retains gradients.
    pub(super) probe: Option<Tensor<B, 1>>,
    /// Dimensions of the part; the key axis is zero when `values` is `None`.
    pub(super) shape: Vec<usize>,
    /// Sequence columns the part covers along its token (or query) axis.
    ///
    /// `None` when that axis does not belong to the sequence, as for encoder
    /// states and cross-attention keys, or does not exist: such a part is the
    /// whole capture, and a later pass replaces it.
    pub(super) columns: Option<Range<usize>>,
    /// Whether the key axis grows from pass to pass, as cached self-attention does.
    pub(super) growing_keys: bool,
    /// Element type of the activation.
    pub(super) dtype: DType,
    /// Device of the activation.
    pub(super) device: B::Device,
}

/// How the parts of one selection join into a tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct JoinPlan {
    /// Dimension along which parts follow each other, if the point has one.
    pub(super) token: Option<usize>,
    /// Dimension of attended keys, if the point has one.
    pub(super) key: Option<usize>,
    /// Selected columns; `0..OPEN_END` when the token axis is not sliced.
    pub(super) columns: Range<usize>,
    /// Selected keys; `0..OPEN_END` when the key axis is not sliced.
    pub(super) keys: Range<usize>,
}

/// Everything a finished capture holds.
pub(super) struct Finished<B: Backend> {
    /// The captured activation.
    pub(super) saved: Saved<B>,
    /// Parts with their probes, kept only when the capture retains gradients.
    pub(super) probes: Vec<Part<B>>,
    /// Number of sequence columns the capture was joined over.
    total: usize,
}

impl<B: Backend> Finished<B> {
    /// Finishes a capture that one stateless or cached pass recorded.
    ///
    /// Returns `None` for a part without values, which a single pass never records.
    pub(super) fn from_part(part: Part<B>) -> Option<Self> {
        let saved = Saved {
            tensor: part.values.clone()?,
            shape: part.shape.clone(),
        };
        let total = part.columns.as_ref().map_or(0, |columns| columns.end);
        let probes = if part.probe.is_some() {
            vec![part]
        } else {
            Vec::new()
        };
        Some(Self {
            saved,
            probes,
            total,
        })
    }

    /// Joins the parts of a sequence of `total` columns.
    ///
    /// Returns `None` when the sequence ended before the selection did, or when
    /// no pass recorded anything.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Intervention`] when parts disagree in the axes that must
    /// be equal, naming `point`.
    pub(super) fn from_parts(
        point: &str,
        parts: Vec<Part<B>>,
        plan: &JoinPlan,
        total: usize,
    ) -> Result<Option<Self>> {
        let saved = join(point, &parts, plan, total, |part| Ok(part.values.clone()))?;
        Ok(saved.map(|saved| Self {
            saved,
            probes: if parts.iter().any(|part| part.probe.is_some()) {
                parts
            } else {
                Vec::new()
            },
            total,
        }))
    }

    /// Joins one tensor per recorded part, such as its gradient, like the capture itself.
    ///
    /// `read` returns the values of a part on any backend `O`, or `None` for zero.
    ///
    /// # Errors
    ///
    /// Returns the errors of `read` and of joining.
    pub(super) fn join_probes<O: Backend<Device = B::Device>>(
        &self,
        point: &str,
        plan: &JoinPlan,
        read: impl Fn(&Part<B>) -> Result<Option<Tensor<O, 1>>>,
    ) -> Result<Option<Saved<O>>> {
        if let [part] = self.probes.as_slice()
            && part.shape == self.saved.shape
        {
            let values = read(part)?;
            return Ok(Some(Saved {
                tensor: values.unwrap_or_else(|| zeros(part, part.shape.iter().product())),
                shape: part.shape.clone(),
            }));
        }
        join(point, &self.probes, plan, self.total, read)
    }
}

/// Zeros in the dtype and on the device of `part`.
fn zeros<B: Backend, O: Backend<Device = B::Device>>(
    part: &Part<B>,
    elements: usize,
) -> Tensor<O, 1> {
    Tensor::zeros([elements], (&part.device, part.dtype))
}

/// Joins `read(part)` over all parts into the capture's final layout.
///
/// Each part is first extended with zeros to the final key axis and then placed
/// along the token axis, with zeros for columns that no part holds. Tensors are
/// handled as `[outer, extent, inner]` around the axis at hand, so no static rank
/// is needed.
fn join<B: Backend, O: Backend<Device = B::Device>>(
    point: &str,
    parts: &[Part<B>],
    plan: &JoinPlan,
    total: usize,
    read: impl Fn(&Part<B>) -> Result<Option<Tensor<O, 1>>>,
) -> Result<Option<Saved<O>>> {
    let ranges: Option<Vec<Range<usize>>> = parts.iter().map(|part| part.columns.clone()).collect();
    let (Some(token), Some(ranges)) = (plan.token, ranges) else {
        // No part belongs to particular columns, so the latest one stands for all.
        return parts
            .last()
            .map(|part| extend_keys(point, part, plan, total, read(part)?))
            .transpose();
    };
    let Some(joined) = joined_columns(&plan.columns, total) else {
        return Ok(None);
    };
    let Some(first) = parts.first() else {
        return Ok(None);
    };
    let steps = join_steps(&joined, &ranges)
        .ok_or_else(|| Error::intervention(point, "recorded passes overlap or are out of order"))?;
    let mut shape: Option<Vec<usize>> = None;
    let mut extended = Vec::with_capacity(parts.len());
    for part in parts {
        let values = extend_keys(point, part, plan, total, read(part)?)?;
        let mut expected = values.shape.clone();
        expected[token] = joined.end - joined.start;
        if shape.get_or_insert_with(|| expected.clone()) != &expected {
            return Err(Error::intervention(
                point,
                format!("passes captured incompatible shapes {shape:?} and {expected:?}"),
            ));
        }
        extended.push(values);
    }
    let shape = shape.unwrap_or_default();
    if let ([JoinStep::Part { .. }], Some(only)) = (steps.as_slice(), extended.first()) {
        return Ok(Some(Saved {
            tensor: only.tensor.clone(),
            shape,
        }));
    }
    let around = |shape: &[usize]| {
        split_axis(shape, token)
            .ok_or_else(|| Error::intervention(point, "the captured shape has no token axis"))
    };
    let [outer, _, inner] = around(&shape)?;
    let mut blocks = Vec::with_capacity(steps.len());
    for step in steps {
        blocks.push(match step {
            JoinStep::Gap { columns } => {
                zeros::<B, O>(first, outer * columns * inner).reshape([outer, columns, inner])
            }
            JoinStep::Part { index } => {
                let values = &extended[index];
                values.tensor.clone().reshape(around(&values.shape)?)
            }
        });
    }
    Ok(Some(Saved {
        tensor: Tensor::cat(blocks, 1).flatten(0, 2),
        shape,
    }))
}

/// Extends a part's key axis with zeros to the keys its selection finally covers.
///
/// Keys that did not exist when the part was computed come later than its
/// queries. An attention over a fixed source keeps its key axis.
fn extend_keys<B: Backend, O: Backend<Device = B::Device>>(
    point: &str,
    part: &Part<B>,
    plan: &JoinPlan,
    total: usize,
    values: Option<Tensor<O, 1>>,
) -> Result<Saved<O>> {
    let mut shape = part.shape.clone();
    let Some(key) = plan.key.filter(|_| part.growing_keys) else {
        let elements = shape.iter().product();
        return Ok(Saved {
            tensor: values.unwrap_or_else(|| zeros(part, elements)),
            shape,
        });
    };
    let end = if plan.keys.end == OPEN_END {
        total
    } else {
        plan.keys.end
    };
    let wanted = end.saturating_sub(plan.keys.start);
    let [outer, present, inner] = split_axis(&shape, key)
        .ok_or_else(|| Error::intervention(point, "the captured shape has no key axis"))?;
    if present > wanted || wanted == 0 {
        return Err(Error::intervention(
            point,
            format!("a pass captured {present} keys of a selection that covers {wanted}"),
        ));
    }
    shape[key] = wanted;
    let missing = zeros::<B, O>(part, outer * (wanted - present) * inner);
    let tensor = match values {
        Some(values) if present == wanted => values,
        Some(values) => Tensor::cat(
            vec![
                values.reshape([outer, present, inner]),
                missing.reshape([outer, wanted - present, inner]),
            ],
            1,
        )
        .flatten(0, 2),
        None => zeros(part, outer * wanted * inner),
    };
    Ok(Saved { tensor, shape })
}
