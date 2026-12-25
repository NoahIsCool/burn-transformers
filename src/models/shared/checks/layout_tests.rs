//! Tests for the order in which layout faults of a causal input are found.

use super::*;

/// Every placement with extents below three, on and off the model's device.
fn placements() -> Vec<Placement> {
    let mut placements = Vec::new();
    for batch in 0..3 {
        for sequence in 0..3 {
            for on_device in [false, true] {
                placements.push(Placement {
                    dims: [batch, sequence],
                    on_device,
                });
            }
        }
    }
    placements
}

/// Lists every rule in the documented order with whether the input breaks it.
fn rules(
    tokens: Placement,
    mask: Option<Placement>,
    positions: Option<Placement>,
) -> [(LayoutFault, bool); 6] {
    let off_device = |tensor: Option<Placement>| tensor.is_some_and(|t| !t.on_device);
    let other_grid = |tensor: Option<Placement>| tensor.is_some_and(|t| t.dims != tokens.dims);
    let dims = |tensor: Option<Placement>| tensor.map_or([0, 0], |t| t.dims);
    [
        (LayoutFault::Empty, tokens.dims[0] * tokens.dims[1] == 0),
        (
            LayoutFault::Device(InputTensor::TokenIds),
            off_device(Some(tokens)),
        ),
        (
            LayoutFault::Device(InputTensor::TokenMask),
            off_device(mask),
        ),
        (
            LayoutFault::Grid(InputTensor::TokenMask, dims(mask)),
            other_grid(mask),
        ),
        (
            LayoutFault::Device(InputTensor::PositionIds),
            off_device(positions),
        ),
        (
            LayoutFault::Grid(InputTensor::PositionIds, dims(positions)),
            other_grid(positions),
        ),
    ]
}

/// The reported fault is the first broken rule for every small input.
#[test]
fn first_layout_fault_follows_the_documented_order() {
    let optional = || std::iter::once(None).chain(placements().into_iter().map(Some));
    let mut found = 0;
    for tokens in placements() {
        for mask in optional() {
            for positions in optional() {
                let expected = rules(tokens, mask, positions)
                    .into_iter()
                    .find_map(|(fault, broken)| broken.then_some(fault));
                assert_eq!(
                    layout_fault(tokens, mask, positions),
                    expected,
                    "{tokens:?} {mask:?} {positions:?}"
                );
                found += usize::from(expected.is_none());
            }
        }
    }
    // Four non-empty grids, each with a matching or absent mask and positions.
    assert_eq!(found, 16);
}

/// Extents whose product exceeds `usize` are still told apart from empty grids.
#[test]
fn huge_grids_are_not_empty() {
    assert!(!empty_grid(usize::MAX, usize::MAX));
    assert!(empty_grid(usize::MAX, 0));
    assert!(empty_grid(0, usize::MAX));
    assert!(!empty_grid(1, 1));
}

/// Grids match only when both extents agree, in order.
#[test]
fn grids_match_in_both_extents() {
    assert!(same_grid([2, 3], 2, 3));
    assert!(!same_grid([3, 2], 2, 3));
    assert!(!same_grid([2, 4], 2, 3));
    assert!(!same_grid([1, 3], 2, 3));
}
