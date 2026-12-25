//! Input checks that read every device statistic in one host transfer.
//!
//! Validating token IDs, masks, and positions needs a handful of integer
//! reductions: `min`/`max` of each index tensor and the smallest number of
//! valid tokens in any row. Reading each scalar separately forces one blocking
//! device-to-host synchronization per value, which stalls asynchronous GPU
//! queues several times before any model math runs.
//!
//! [`DeferredChecks`] instead records the reductions as `[1]`-shaped device
//! tensors together with host predicates, concatenates the reductions into a
//! single vector, and reads it once. Predicates are evaluated afterwards in
//! the order they were registered, so error precedence matches the order in
//! which a family lists its checks. Reductions run in each tensor's integer
//! dtype; the only conversion is a lossless widening to `i64` when the
//! participating tensors use different integer dtypes.
//!
//! A path that compacts padded rows on the host also needs the whole `[B, S]`
//! mask. [`DeferredChecks::mask_columns`] appends the flattened mask to the
//! same transfer, so validation and row planning still cost one
//! synchronization; the copy moves `B·S` integers instead of a few scalars.
//!
//! Two parts need neither tensors nor error texts and are verified in place by
//! Verus through `verus/models.rs`: the private `readback` module keeps the
//! bookkeeping between the registered tensors and the host values (which
//! slots a handle owns, which check fails first), and [`layout`] decides which
//! layout rule of a causal input is violated first. This module adds the
//! tensors and the error texts.

use burn::tensor::{DType, Int, Tensor, backend::Backend};

use crate::{Error, Result, architecture::TokenMask};

use super::plan;

pub(super) mod layout; // Verified order of the grid and device rules of a causal input.
mod readback; // Verified slots, predicates, and handle reads of the fused readback.

use readback::{Check, CheckList, empty_list};
pub(crate) use readback::{MaskId, RangeId, Readout, RowCountId};

/// Range and occupancy checks resolved by a single device-to-host readback.
///
/// Register checks in the order their errors should take precedence, then
/// call [`DeferredChecks::run`]. Without registered tensors `run` performs
/// no backend work at all.
pub(crate) struct DeferredChecks<'a, B: Backend> {
    /// Flattened integer tensors (scalar reductions and whole masks) read
    /// together by [`Self::run`], in registration order.
    tensors: Vec<Tensor<B, 1, Int>>,
    /// Slots of `tensors` in the readback and the host predicates over them,
    /// in error-precedence order.
    checks: CheckList<'a>,
}

impl<'a, B: Backend> DeferredChecks<'a, B> {
    /// Creates an empty check list.
    pub(crate) const fn new() -> Self {
        Self {
            tensors: Vec::new(),
            checks: empty_list(),
        }
    }

    /// Requires every value to lie in `0..limit` and records the observed range.
    ///
    /// On failure the error is
    /// `Shape { tensor: name, expected: "{quantity} values in 0..{limit}",
    /// actual: "observed range {min}..={max}" }`.
    pub(crate) fn values_below<const D: usize>(
        &mut self,
        values: &Tensor<B, D, Int>,
        limit: usize,
        name: &'a str,
        quantity: &'static str,
    ) -> RangeId {
        // `Tensor::min`/`max` reduce every axis to a `[1]` tensor without a host read.
        self.tensors.push(values.clone().min());
        self.tensors.push(values.clone().max());
        self.checks.range(name, quantity, limit)
    }

    /// Requires every mask row to contain a valid token and records the smallest count.
    ///
    /// A fully masked row fails with `Shape { tensor: name, expected: "at least
    /// one valid token in every row", actual: "a fully masked row" }`.
    pub(crate) fn row_counts(&mut self, mask: &TokenMask<B>, name: &'a str) -> RowCountId {
        // Σ_t m[b, t] is row b's valid-token count; its minimum detects empty rows.
        self.tensors
            .push(mask.as_tensor().clone().int().sum_dim(1).min());
        self.checks.nonempty_rows(name)
    }

    /// Reads the whole mask back with the checks, so the caller can plan rows on the host.
    ///
    /// Registers no predicate; pair it with [`Self::row_counts`] when empty
    /// rows must be rejected. [`Readout::valid_columns`] then lists every
    /// row's valid columns.
    pub(crate) fn mask_columns(&mut self, mask: &TokenMask<B>) -> MaskId {
        let [batch, sequence] = mask.as_tensor().dims();
        self.tensors
            .push(mask.as_tensor().clone().int().reshape([batch * sequence]));
        self.checks.mask(batch, sequence)
    }

    /// Reads every registered tensor in one transfer and evaluates the predicates in order.
    ///
    /// # Errors
    ///
    /// Returns the first failing predicate's error, or
    /// [`Error::BackendCapability`] when the backend cannot read the values.
    pub(crate) fn run(self, label: &str) -> Result<Readout> {
        let readout = Readout {
            values: read_int_tensors(self.tensors, label)?,
        };
        match self.checks.first_failed(&readout) {
            Some(check) => Err(readout.failure(check)),
            None => Ok(readout),
        }
    }
}

impl Readout {
    /// Converts the maximum recorded under `id` into the context extent `max + 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Configuration`] for a negative maximum or an extent
    /// that does not fit `usize`.
    pub(crate) fn context(&self, id: RangeId, name: &str) -> Result<usize> {
        let (_, maximum) = self.range(id);
        plan::context_from_maximum(maximum).ok_or_else(|| {
            Error::configuration(
                name,
                format!("maximum position {maximum} has no representable context extent"),
            )
        })
    }

    /// Builds the error of a registered predicate that the host values violate.
    fn failure(&self, check: &Check<'_>) -> Error {
        match *check {
            Check::Range {
                name,
                quantity,
                limit,
                slot,
            } => {
                let (minimum, maximum) = self.range(RangeId(slot));
                range_error(name, quantity, limit, minimum, maximum)
            }
            Check::NonEmptyRows { name, .. } => Error::shape(
                name,
                "at least one valid token in every row",
                "a fully masked row",
            ),
        }
    }
}

/// Builds the shared out-of-range error for token or position values.
pub(crate) fn range_error(
    name: &str,
    quantity: &str,
    limit: usize,
    minimum: i64,
    maximum: i64,
) -> Error {
    Error::shape(
        name,
        format!("{quantity} values in 0..{limit}"),
        format!("observed range {minimum}..={maximum}"),
    )
}

/// Reads integer tensors to the host in one transfer, in order and flattened.
///
/// Tensors sharing one integer dtype are concatenated as-is; mixed dtypes are
/// first widened to `i64`, which is lossless for every Burn integer dtype the
/// crate produces. An empty list performs no backend work. The result holds
/// exactly one value per input element.
///
/// # Errors
///
/// Returns [`Error::BackendCapability`] when the backend cannot read the data
/// or returns a different number of values.
pub(crate) fn read_int_tensors<B: Backend>(
    tensors: Vec<Tensor<B, 1, Int>>,
    label: &str,
) -> Result<Vec<i64>> {
    let Some(first) = tensors.first() else {
        return Ok(Vec::new());
    };
    let expected = tensors.iter().map(|tensor| tensor.dims()[0]).sum::<usize>();
    let dtype = first.dtype();
    let uniform = tensors.iter().all(|tensor| tensor.dtype() == dtype);
    let tensors = if uniform {
        tensors
    } else {
        tensors
            .into_iter()
            .map(|tensor| tensor.cast(DType::I64))
            .collect()
    };
    let data = Tensor::cat(tensors, 0).try_into_data().map_err(|error| {
        Error::BackendCapability(format!("failed to read {label} from backend: {error}"))
    })?;
    let values = data.iter::<i64>().collect::<Vec<_>>();
    if values.len() != expected {
        return Err(Error::BackendCapability(format!(
            "{label} readback returned {} values, expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

/// Rejects a tensor that lives on a different device than its owner.
///
/// Called before any reduction or kernel mixes the tensors, so a mixed-device
/// call fails with [`Error::BackendCapability`] instead of a backend panic.
pub(crate) fn ensure_same_device<D: PartialEq>(
    name: &str,
    actual: &D,
    expected: &D,
    owner: &str,
) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(device_error(name, owner))
    }
}

/// Rejects an empty `[batch, sequence]` extent before embedding or reductions.
pub(crate) fn ensure_nonempty(batch: usize, sequence: usize, name: &str) -> Result<()> {
    if layout::empty_grid(batch, sequence) {
        return Err(empty_grid_error(batch, sequence, name));
    }
    Ok(())
}

/// Requires an auxiliary `[batch, sequence]` tensor to match the token grid.
pub(crate) fn ensure_grid(
    actual: [usize; 2],
    batch: usize,
    sequence: usize,
    name: &str,
) -> Result<()> {
    if !layout::same_grid(actual, batch, sequence) {
        return Err(grid_error(actual, batch, sequence, name));
    }
    Ok(())
}

/// Builds the shared error for a tensor on another device than its owner.
pub(super) fn device_error(name: &str, owner: &str) -> Error {
    Error::BackendCapability(format!("{name} and {owner} are on different devices"))
}

/// Builds the shared error for a `[batch, sequence]` extent without a cell.
pub(super) fn empty_grid_error(batch: usize, sequence: usize, name: &str) -> Error {
    Error::shape(
        name,
        "non-empty [batch, sequence]",
        format!("[{batch}, {sequence}]"),
    )
}

/// Builds the shared error for a tensor that does not match the token grid.
pub(super) fn grid_error(actual: [usize; 2], batch: usize, sequence: usize, name: &str) -> Error {
    Error::shape(
        name,
        format!("[{batch}, {sequence}]"),
        format!("{actual:?}"),
    )
}

#[cfg(test)]
#[path = "checks_tests.rs"]
mod tests;
