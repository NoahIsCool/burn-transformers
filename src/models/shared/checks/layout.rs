//! First layout fault of a `[batch, sequence]` causal input.
//!
//! Every stateless entry point receives token IDs and, optionally, a validity
//! mask and explicit positions. Before anything is read from the device, all
//! supplied tensors must live on the model's device and share one non-empty
//! `[B, S]` grid. Those rules only compare extents and device agreement, so
//! they are decided here without Burn; the caller turns the fault into its
//! error text.
//!
//! # Verified properties
//!
//! Verus checks every function here in place through `verus/models.rs` (see
//! `verus/README.md`): [`empty_grid`] holds exactly for a grid without a cell,
//! [`same_grid`] exactly for equal extents, and [`layout_fault`] returns the
//! first violated rule in the order *empty grid; device of the tokens; device,
//! then grid, of the mask; device, then grid, of the positions*. Without a
//! fault the grid has at least one cell, and every supplied tensor covers it
//! on the model's device, so later reductions never mix devices and never
//! reduce an empty tensor.

#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Tensor of a causal input.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputTensor {
    /// Token IDs, which define the `[batch, sequence]` grid.
    TokenIds,
    /// Validity mask.
    TokenMask,
    /// Explicit positions.
    PositionIds,
}

/// Extents of one supplied tensor and whether it lives on the model's device.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Placement {
    /// Extents `[batch, sequence]` of the tensor.
    pub(crate) dims: [usize; 2],
    /// Whether the tensor's device equals the model parameters' device.
    pub(crate) on_device: bool,
}

/// First violated layout rule of a causal input.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LayoutFault {
    /// The token grid has no cell.
    Empty,
    /// The tensor lives on another device than the model.
    Device(
        /// Tensor on the wrong device.
        InputTensor,
    ),
    /// The tensor's extents differ from the token grid.
    Grid(
        /// Tensor with the wrong extents.
        InputTensor,
        /// Its extents.
        [usize; 2],
    ),
}

#[cfg(verus_keep_ghost)]
verus! {

/// The supplied tensors of one input, with the token IDs always present.
pub(crate) open spec fn supplied(
    tensor: InputTensor,
    tokens: Placement,
    mask: Option<Placement>,
    positions: Option<Placement>,
) -> Option<Placement> {
    match tensor {
        InputTensor::TokenIds => Some(tokens),
        InputTensor::TokenMask => mask,
        InputTensor::PositionIds => positions,
    }
}

/// The input violates the rule named by `fault`.
pub(crate) open spec fn violates(
    fault: LayoutFault,
    tokens: Placement,
    mask: Option<Placement>,
    positions: Option<Placement>,
) -> bool {
    match fault {
        LayoutFault::Empty => tokens.dims@[0] * tokens.dims@[1] == 0,
        LayoutFault::Device(tensor) => match supplied(tensor, tokens, mask, positions) {
            Some(placement) => !placement.on_device,
            None => false,
        },
        LayoutFault::Grid(tensor, actual) => match supplied(tensor, tokens, mask, positions) {
            Some(placement) => placement.dims@ == actual@ && actual@ != tokens.dims@,
            None => false,
        },
    }
}

/// Position of a rule in the order in which layout faults are reported.
pub(crate) open spec fn precedence(fault: LayoutFault) -> int {
    match fault {
        LayoutFault::Empty => 0,
        LayoutFault::Device(InputTensor::TokenIds) => 1,
        LayoutFault::Grid(InputTensor::TokenIds, _) => 2,
        LayoutFault::Device(InputTensor::TokenMask) => 3,
        LayoutFault::Grid(InputTensor::TokenMask, _) => 4,
        LayoutFault::Device(InputTensor::PositionIds) => 5,
        LayoutFault::Grid(InputTensor::PositionIds, _) => 6,
    }
}

} // verus!

/// Returns whether a `[batch, sequence]` grid has no cell.
///
/// Proved: exactly when `batch * sequence == 0`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(empty =>
    ensures
        empty == (batch * sequence == 0),
))]
pub(super) const fn empty_grid(batch: usize, sequence: usize) -> bool {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert((batch * sequence == 0) == (batch == 0 || sequence == 0)) by (nonlinear_arith);
    }
    batch == 0 || sequence == 0
}

/// Returns whether a tensor has exactly the extents `[batch, sequence]`.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(same =>
    ensures
        same == (actual@ == seq![batch, sequence]),
))]
pub(super) const fn same_grid(actual: [usize; 2], batch: usize, sequence: usize) -> bool {
    #[cfg(verus_keep_ghost)]
    proof! {
        if actual@[0] == batch && actual@[1] == sequence {
            assert(actual@ =~= seq![batch, sequence]);
        }
    }
    actual[0] == batch && actual[1] == sequence
}

/// Returns the first layout rule that a causal input violates.
///
/// `tokens` defines the grid. Proved: the returned rule is violated and every
/// rule before it (see the module documentation) holds; `None` means that all
/// of them hold, so every supplied tensor covers the same non-empty grid on
/// the model's device.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[cfg_attr(verus_keep_ghost, verus_spec(fault =>
    ensures
        match fault {
            Some(fault) => {
                &&& violates(fault, tokens, mask, positions)
                &&& forall|earlier: LayoutFault| precedence(earlier) < precedence(fault)
                    ==> !#[trigger] violates(earlier, tokens, mask, positions)
            },
            None => {
                &&& forall|rule: LayoutFault| !#[trigger] violates(rule, tokens, mask, positions)
                &&& tokens.dims@[0] >= 1 && tokens.dims@[1] >= 1 && tokens.on_device
                &&& mask matches Some(mask) ==> mask.on_device && mask.dims@ == tokens.dims@
                &&& positions matches Some(positions) ==> positions.on_device
                    && positions.dims@ == tokens.dims@
            },
        },
))]
pub(crate) fn layout_fault(
    tokens: Placement,
    mask: Option<Placement>,
    positions: Option<Placement>,
) -> Option<LayoutFault> {
    let batch = tokens.dims[0];
    let sequence = tokens.dims[1];
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(tokens.dims@ =~= seq![batch, sequence]);
    }
    if empty_grid(batch, sequence) {
        return Some(LayoutFault::Empty);
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(batch >= 1 && sequence >= 1) by (nonlinear_arith)
            requires
                batch * sequence != 0,
                batch >= 0,
                sequence >= 0,
        ;
    }
    if !tokens.on_device {
        return Some(LayoutFault::Device(InputTensor::TokenIds));
    }
    if let Some(mask) = mask {
        if !mask.on_device {
            return Some(LayoutFault::Device(InputTensor::TokenMask));
        }
        if !same_grid(mask.dims, batch, sequence) {
            return Some(LayoutFault::Grid(InputTensor::TokenMask, mask.dims));
        }
    }
    if let Some(positions) = positions {
        if !positions.on_device {
            return Some(LayoutFault::Device(InputTensor::PositionIds));
        }
        if !same_grid(positions.dims, batch, sequence) {
            return Some(LayoutFault::Grid(InputTensor::PositionIds, positions.dims));
        }
    }
    None
}

#[cfg(test)]
#[path = "layout_tests.rs"]
/// Fault order and grid predicates against direct definitions.
mod tests;
