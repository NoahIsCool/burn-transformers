//! Captured activations: the parts passes record, how they join, and their gradients.
//!
//! One pass records one *part* of a capture: the selected columns it holds.
//! After a single pass that part is the capture. After a generation the parts
//! are joined along the token axis into the tensor one stateless pass over the
//! whole sequence would have captured:
//!
//! - columns without a part read zero: padding that no pass processed, and
//!   attention rows computed before any selected key existed;
//! - an attention row computed when only `K_i` keys existed is extended with
//!   zeros to the final key axis, because a causal query never attends to later
//!   keys, so their entries in the stateless pattern are zero as well.
//!
//! The extents of the other axes come from the model. Every pass that emits the
//! point, or says that it leaves it out, reports them ([`Geometry`]), even one that
//! holds none of the selected columns, so a capture of nothing but padding is
//! still a tensor.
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

use super::window::{JoinStep, join_steps, split_axis};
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

/// Element type and device of an activation, which edits and later passes must preserve.
#[derive(Clone, Debug)]
pub(super) struct Placement<B: Backend> {
    /// Element type of the activation.
    pub(super) dtype: DType,
    /// Device of the activation.
    pub(super) device: B::Device,
}

impl<B: Backend> Placement<B> {
    /// Returns the placement of a tensor.
    pub(super) fn of<const D: usize>(tensor: &Tensor<B, D>) -> Self {
        Self {
            dtype: tensor.dtype(),
            device: tensor.device(),
        }
    }

    /// Whether two activations have the same element type and device.
    pub(super) fn matches(&self, other: &Self) -> bool {
        self.dtype == other.dtype && self.device == other.device
    }

    /// Builds `elements` zeros here, on any backend `O` that shares the device.
    fn zeros<O: Backend<Device = B::Device>>(&self, elements: usize) -> Tensor<O, 1> {
        Tensor::zeros([elements], (&self.device, self.dtype))
    }
}

/// What all parts of one capture have in common.
#[derive(Clone, Debug)]
pub(super) struct Geometry<B: Backend> {
    /// Selected extent of every axis; zero on axes that grow with the sequence.
    pub(super) extents: Vec<usize>,
    /// Element type and device.
    pub(super) place: Placement<B>,
}

/// Place of one part within the finished capture.
#[derive(Clone, Debug)]
pub(super) struct Span {
    /// Dimensions of the part.
    pub(super) shape: Vec<usize>,
    /// Sequence columns the part covers along its token (or query) axis.
    ///
    /// `None` when that axis does not belong to the sequence, as in encoder
    /// states, or does not exist: such a part is the whole capture, and a later
    /// pass replaces it.
    pub(super) columns: Option<Range<usize>>,
}

/// What one pass recorded for a capture.
pub(super) struct Part<B: Backend> {
    /// Shape and columns.
    pub(super) span: Span,
    /// Flattened selected values.
    pub(super) values: Tensor<B, 1>,
    /// Zero leaf added to the activation when the capture retains gradients.
    pub(super) probe: Option<Tensor<B, 1>>,
}

/// Which part of the sequence a finished capture covers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct JoinPlan {
    /// Dimension of tokens (or queries) and the columns covered there.
    ///
    /// `None` when the capture has no axis that follows the sequence.
    pub(super) tokens: Option<(usize, Range<usize>)>,
    /// Dimension of attended keys and the number of keys covered there.
    pub(super) keys: Option<(usize, usize)>,
}

/// What a running scope has recorded for one capture.
pub(super) struct Recording<B: Backend> {
    /// Known once a pass has emitted the captured point, or said that it leaves it out.
    geometry: Option<Geometry<B>>,
    /// Parts in the order of their columns.
    parts: Vec<Part<B>>,
}

impl<B: Backend> Default for Recording<B> {
    /// Starts a recording that knows nothing about its point.
    fn default() -> Self {
        Self {
            geometry: None,
            parts: Vec::new(),
        }
    }
}

impl<B: Backend> Recording<B> {
    /// Whether some pass has already told the shape of the captured point.
    pub(super) const fn is_described(&self) -> bool {
        self.geometry.is_some()
    }

    /// Notes the extents, element type, and device of the point in one pass.
    ///
    /// `joins` says that the parts of several passes will form one tensor, so
    /// that they must agree. Otherwise the latest emission counts.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Intervention`] naming `point` when a later pass disagrees.
    pub(super) fn describe(
        &mut self,
        point: &str,
        geometry: Geometry<B>,
        joins: bool,
    ) -> Result<()> {
        if let Some(known) = self.geometry.as_ref().filter(|_| joins) {
            if known.extents != geometry.extents || !known.place.matches(&geometry.place) {
                return Err(Error::intervention(
                    point,
                    format!(
                        "passes of one sequence disagree about this activation: extents {:?} in {:?}, then {:?} in {:?} (0 marks an axis that grows)",
                        known.extents, known.place.dtype, geometry.extents, geometry.place.dtype
                    ),
                ));
            }
            return Ok(());
        }
        self.geometry = Some(geometry);
        Ok(())
    }

    /// Adds one pass's part; a point emitted twice in one pass keeps its latest value.
    ///
    /// A part that belongs to no particular columns replaces the previous one,
    /// so a generation keeps the latest value of such points.
    pub(super) fn push(&mut self, part: Part<B>) {
        let last = self.parts.last().map(|last| &last.span.columns);
        let continues = match (last, &part.span.columns) {
            (Some(Some(last)), Some(next)) => last.end <= next.start,
            _ => false,
        };
        if !continues {
            let _replaced = self.parts.pop();
        }
        self.parts.push(part);
    }

    /// Joins everything recorded; `retain` keeps the gradient probes.
    ///
    /// Returns `None` when no pass told the shape of the point.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`join`], which name `point`.
    pub(super) fn finish(
        self,
        point: &str,
        plan: JoinPlan,
        retain: bool,
    ) -> Result<Option<Finished<B>>> {
        let Some(geometry) = self.geometry else {
            return Ok(None);
        };
        let mut spans = Vec::with_capacity(self.parts.len());
        let mut values = Vec::with_capacity(self.parts.len());
        let mut probes = Vec::new();
        for part in self.parts {
            spans.push(part.span);
            values.push(part.values);
            if retain {
                probes.push(part.probe);
            }
        }
        let saved = join(point, &geometry, &spans, &plan, |index| {
            Some(values[index].clone())
        })?;
        Ok(saved.map(|saved| Finished {
            saved,
            probes,
            spans,
            geometry,
            plan,
        }))
    }
}

/// Everything a finished capture holds.
pub(super) struct Finished<B: Backend> {
    /// The captured activation.
    pub(super) saved: Saved<B>,
    /// Gradient probe of every part, kept only when the capture retains gradients.
    probes: Vec<Option<Tensor<B, 1>>>,
    /// Place of every part.
    spans: Vec<Span>,
    /// What the parts have in common.
    geometry: Geometry<B>,
    /// Which part of the sequence the capture covers.
    plan: JoinPlan,
}

impl<B: Backend> Finished<B> {
    /// Joins the gradients at all parts like the capture itself.
    ///
    /// `read` returns the gradient of a probe on any backend `O`, or `None` for
    /// zero. The result is `None` when parts exist but no gradient reached any.
    /// Columns without a part have a zero gradient, because no computed value
    /// depends on them.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`join`], which name `point`.
    pub(super) fn gradient<O: Backend<Device = B::Device>>(
        &self,
        point: &str,
        read: impl Fn(&Tensor<B, 1>) -> Option<Tensor<O, 1>>,
    ) -> Result<Option<Saved<O>>> {
        let gradients = self
            .probes
            .iter()
            .map(|probe| probe.as_ref().and_then(&read))
            .collect::<Vec<_>>();
        if !gradients.is_empty() && gradients.iter().all(Option::is_none) {
            return Ok(None);
        }
        join(point, &self.geometry, &self.spans, &self.plan, |index| {
            gradients[index].clone()
        })
    }
}

/// Joins one tensor per part into the final layout of a capture.
///
/// `read(i)` returns the flattened tensor of part `i`, or `None` for zeros. Each
/// part is first extended with zeros to the final key axis and then placed along
/// the token axis, with zeros for columns that no part holds. Tensors are handled
/// as `[outer, extent, inner]` around the axis at hand, so no static rank is
/// needed. Without a token axis the only part is the capture; without any part
/// such a capture has no value and the result is `None`.
///
/// # Errors
///
/// Returns [`Error::Intervention`] naming `point` when parts overlap or a part
/// holds more keys than the capture covers.
fn join<B: Backend, O: Backend<Device = B::Device>>(
    point: &str,
    geometry: &Geometry<B>,
    spans: &[Span],
    plan: &JoinPlan,
    read: impl Fn(usize) -> Option<Tensor<O, 1>>,
) -> Result<Option<Saved<O>>> {
    let place = &geometry.place;
    let Some((token, columns)) = &plan.tokens else {
        let Some(span) = spans.last() else {
            return Ok(None);
        };
        let elements = span.shape.iter().product();
        return Ok(Some(Saved {
            tensor: read(spans.len() - 1).unwrap_or_else(|| place.zeros(elements)),
            shape: span.shape.clone(),
        }));
    };
    let mut shape = geometry.extents.clone();
    shape[*token] = columns.end - columns.start;
    if let Some((key, keys)) = plan.keys {
        shape[key] = keys;
    }
    let ranges = spans
        .iter()
        .map(|span| span.columns.clone().unwrap_or(0..0))
        .collect::<Vec<_>>();
    let steps = join_steps(columns, &ranges)
        .ok_or_else(|| Error::intervention(point, "recorded passes overlap or are out of order"))?;
    let [outer, _, inner] = split_axis(&shape, *token)
        .ok_or_else(|| Error::intervention(point, "the captured shape is not representable"))?;
    let mut blocks = Vec::with_capacity(steps.len());
    for step in steps {
        let (columns, values) = match step {
            JoinStep::Gap { columns } => (columns, None),
            JoinStep::Part { index } => (
                ranges[index].end - ranges[index].start,
                read(index)
                    .map(|values| extend_keys(point, place, &spans[index], plan, values))
                    .transpose()?,
            ),
        };
        let values = values.unwrap_or_else(|| place.zeros(outer * columns * inner));
        blocks.push(values.reshape([outer, columns, inner]));
    }
    let joined = if blocks.len() == 1 {
        blocks.remove(0)
    } else {
        Tensor::cat(blocks, 1)
    };
    Ok(Some(Saved {
        tensor: joined.flatten(0, 2),
        shape,
    }))
}

/// Extends a part's key axis with zeros to the keys the capture finally covers.
///
/// Keys that did not exist when the part was computed come later than its queries.
fn extend_keys<B: Backend, O: Backend<Device = B::Device>>(
    point: &str,
    place: &Placement<B>,
    span: &Span,
    plan: &JoinPlan,
    values: Tensor<O, 1>,
) -> Result<Tensor<O, 1>> {
    let Some((key, wanted)) = plan.keys else {
        return Ok(values);
    };
    let [outer, present, inner] = split_axis(&span.shape, key)
        .ok_or_else(|| Error::intervention(point, "the captured shape has no key axis"))?;
    if present == wanted {
        return Ok(values);
    }
    let Some(missing) = wanted.checked_sub(present) else {
        return Err(Error::intervention(
            point,
            format!("a pass captured {present} keys of a selection that covers {wanted}"),
        ));
    };
    let later = place.zeros::<O>(outer * missing * inner);
    let blocks = vec![
        values.reshape([outer, present, inner]),
        later.reshape([outer, missing, inner]),
    ];
    Ok(Tensor::cat(blocks, 1).flatten(0, 2))
}
