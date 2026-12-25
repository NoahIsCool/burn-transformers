//! Blocks, covered columns, and donor parts against definitions that look at every element.

use proptest::prelude::*;

use super::*;

/// Builds a slice of a singly declared axis.
fn slice(dimension: usize, range: Range<usize>) -> ResolvedSlice {
    ResolvedSlice {
        dimension,
        occurrences: 1,
        range,
    }
}

/// Builds a growing axis whose index 0 is the column `first`.
fn growing(dimension: usize, selected: Range<usize>, first: usize) -> GrowingAxis {
    GrowingAxis {
        dimension,
        selected,
        first,
    }
}

/// Reads the ranges and the accumulated extents of a block that holds something.
fn present(block: Result<PassBlock, usize>) -> (Vec<Range<usize>>, Vec<usize>) {
    let block = block.expect("the selection fits");
    assert!(block.present);
    (block.ranges, block.extents)
}

/// A sequence serves a selection that starts after the cached columns and ends within the plan.
#[test]
fn covered_columns_follow_the_selection_and_the_cache() {
    let covered = |selected: Range<usize>| covered_columns(Some(&selected), 3, 8, true);
    assert_eq!(covered(3..8), Ok(3..8));
    assert_eq!(covered(5..OPEN_END), Ok(5..OPEN_END));
    assert_eq!(covered(8..OPEN_END), Ok(8..OPEN_END));
    assert_eq!(covered(3..9), Err(CoverFault::Beyond));
    assert_eq!(covered(9..OPEN_END), Err(CoverFault::Beyond));
    assert_eq!(covered(2..5), Err(CoverFault::Cached));
    assert_eq!(covered(0..OPEN_END), Err(CoverFault::Cached));
    // Without a selection an action covers what the hooked passes compute.
    assert_eq!(covered_columns(None, 3, 8, false), Ok(3..OPEN_END));
    assert_eq!(covered_columns(None, 0, 8, true), Ok(0..OPEN_END));
    assert_eq!(covered_columns(None, 3, 8, true), Err(CoverFault::Unplaced));
}

/// A single pass selects its ranges, closes open ends, and keeps other dimensions whole.
#[test]
fn single_passes_select_their_ranges() {
    let shape = [2, 3, 4];
    let whole = pass_block(&shape, &[], &[]).unwrap();
    assert!(whole.whole && whole.present);
    assert_eq!(whole.ranges, [0..2, 0..3, 0..4]);
    let slices = [slice(1, 2..3), slice(2, 1..OPEN_END)];
    let block = pass_block(&shape, &slices, &[]).unwrap();
    assert!(!block.whole);
    assert_eq!(block.ranges, [0..2, 2..3, 1..4]);
    assert_eq!(block.extents, [2, 1, 3]);
    // Naming every index of an axis still reads the complete activation.
    assert!(pass_block(&shape, &[slice(0, 0..2)], &[]).unwrap().whole);
    assert!(pass_block(&[], &[], &[]).unwrap().whole);
}

/// The first slice that no activation of this shape holds is reported.
#[test]
fn slices_outside_the_activation_are_reported() {
    let find = |slices: &[ResolvedSlice]| pass_block(&[2, 3], slices, &[]).unwrap_err();
    assert_eq!(find(&[slice(1, 3..4)]), 0);
    assert_eq!(find(&[slice(0, 0..1), slice(1, 2..4)]), 1);
    assert_eq!(find(&[slice(0, 0..1), slice(2, 0..1)]), 1);
    assert_eq!(find(&[slice(1, 3..OPEN_END)]), 0);
}

/// A pass of a sequence takes its own part of the selected columns, or nothing.
#[test]
fn passes_hold_their_part_of_the_columns() {
    // Tokens 4..9 are selected; the pass holds the columns 6..10 of 3 channels.
    let axis = [growing(0, 4..9, 6)];
    let slices = [slice(0, 4..9), slice(1, 1..2)];
    let block = present(pass_block(&[4, 3], &slices, &axis));
    assert_eq!(block, (vec![0..3, 1..2], vec![0, 1]));
    let later = pass_block(&[4, 3], &slices, &[growing(0, 4..9, 9)]).unwrap();
    assert!(!later.present);
    assert_eq!(later.extents, [0, 1]);
    // Its other axes must hold their selection even then.
    let wrong = [slice(0, 4..9), slice(1, 3..4)];
    assert_eq!(pass_block(&[4, 3], &wrong, &[growing(0, 4..9, 9)]), Err(1));
    // A matrix of queries and keys grows on both axes, and its keys always start at column 0.
    let both = [growing(0, 5..OPEN_END, 5), growing(1, 2..4, 0)];
    let block = present(pass_block(&[1, 6], &[slice(1, 2..4)], &both));
    assert_eq!(block, (vec![0..1, 2..4], vec![0, 0]));
}

/// A donor supplies the columns of the pass, counted from the first selected one.
#[test]
fn donors_supply_the_columns_of_the_pass() {
    assert_eq!(donor_range(&(4..9), 6, &(0..3), 5), (2..5, true));
    assert_eq!(donor_range(&(4..9), 6, &(0..3), 4), (2..5, false));
    assert_eq!(donor_range(&(4..9), 6, &(0..3), 6), (2..5, false));
    // A donor for an open selection may be longer than the sequence turns out to be.
    let open = 4..OPEN_END;
    assert_eq!(donor_range(&open, 6, &(1..3), 9), (3..5, true));
    assert_eq!(donor_range(&open, 6, &(1..3), 4), (3..5, false));
}

/// Lists every coordinate of a shape in row-major order.
fn elements(shape: &[usize]) -> Vec<Vec<usize>> {
    let mut elements = vec![Vec::new()];
    for &extent in shape {
        elements = elements
            .into_iter()
            .flat_map(|front| {
                (0..extent).map(move |index| {
                    let mut at = front.clone();
                    at.push(index);
                    at
                })
            })
            .collect();
    }
    elements
}

/// Returns a range of columns, open-ended for every fourth `kind`.
fn columns(start: usize, length: usize, kind: usize) -> Range<usize> {
    start..if kind == 0 { OPEN_END } else { start + length }
}

proptest! {
    /// An element lies in the block exactly when the action selects it on every axis.
    #[test]
    fn blocks_hold_exactly_the_selected_elements(
        shape in prop::collection::vec(0_usize..4, 0..4),
        picks in prop::collection::vec((any::<bool>(), 0_usize..4, 1_usize..4, 0_usize..4), 4),
        grown in prop::collection::vec((any::<bool>(), 0_usize..5), 4),
    ) {
        let mut slices = Vec::new();
        let mut axes = Vec::new();
        for (dimension, &(sliced, start, length, kind)) in picks.iter().enumerate() {
            let range = columns(start, length, kind);
            if sliced {
                slices.push(slice(dimension, range.clone()));
            }
            let (grows, first) = grown[dimension];
            if grows && dimension < shape.len() {
                let selected = if sliced { range } else { 0..OPEN_END };
                axes.push(growing(dimension, selected, first));
            }
        }
        let grows = |dimension| axes.iter().find(|axis| axis.dimension == dimension);
        let fits = |slice: &ResolvedSlice| grows(slice.dimension).is_some()
            || shape.get(slice.dimension).is_some_and(|&extent| {
                let end = if slice.range.end == OPEN_END { extent } else { slice.range.end };
                slice.range.start < end && end <= extent
            });
        let block = match pass_block(&shape, &slices, &axes) {
            Ok(block) => block,
            Err(index) => {
                prop_assert_eq!(slices.iter().position(|slice| !fits(slice)), Some(index));
                return Ok(());
            }
        };
        prop_assert!(slices.iter().all(fits));
        let selected = |dimension: usize, index: usize| match grows(dimension) {
            Some(axis) => axis.selected.contains(&(axis.first + index)),
            None => slices
                .iter()
                .all(|slice| slice.dimension != dimension || slice.range.contains(&index)),
        };
        for at in elements(&shape) {
            let inside = block.present
                && at.iter().zip(&block.ranges).all(|(index, range)| range.contains(index));
            let expected = at.iter().enumerate().all(|(dimension, &index)| selected(dimension, index));
            prop_assert_eq!(inside, expected, "{:?}", at);
        }
        for (dimension, range) in block.ranges.iter().enumerate() {
            prop_assert!(range.start <= range.end && range.end <= shape[dimension]);
            let extent = if grows(dimension).is_some() { 0 } else { range.len() };
            prop_assert_eq!(block.extents[dimension], extent);
        }
        let ranges = block.ranges.iter().zip(&shape);
        prop_assert_eq!(block.whole, ranges.clone().all(|(range, &extent)| *range == (0..extent)));
    }

    /// Whatever the passes are, together they take every element of a donor once and in order.
    #[test]
    fn passes_take_a_donor_piece_by_piece(
        start in 0_usize..6,
        length in 1_usize..8,
        widths in prop::collection::vec(1_usize..5, 1..8),
    ) {
        let selected = start..start + length;
        let mut taken = Vec::new();
        let mut first = 0;
        for width in widths {
            let block = pass_block(&[width], &[], &[growing(0, selected.clone(), first)]).unwrap();
            if block.present {
                let (range, supplied) = donor_range(&selected, first, &block.ranges[0], length);
                prop_assert!(supplied);
                taken.extend(range);
            }
            first += width;
        }
        let reached = first.clamp(start, start + length) - start;
        prop_assert_eq!(taken, (0..reached).collect::<Vec<_>>());
    }
}
