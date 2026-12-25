//! Tests of the index maps between stored and original tensors.

use proptest::prelude::*;

use super::*;

/// Scatters a complete run in pieces of `piece` elements into a new target.
fn scattered(placement: &Placement, piece: usize) -> Vec<u32> {
    let source: Vec<u32> = (1..=placement.elements() as u32).collect();
    let mut target = vec![0; placement.end() as usize];
    for (index, values) in source.chunks(piece).enumerate() {
        scatter(placement, (index * piece) as u64, values, &mut target);
    }
    target
}

/// The same result, computed from the formula one element at a time.
fn expected(placement: &Placement) -> Vec<u32> {
    let mut target = vec![0; placement.end() as usize];
    for index in 0..placement.elements() {
        target[placement.target(index) as usize] = index as u32 + 1;
    }
    target
}

/// A plain copy is contiguous however it is written.
#[test]
fn adjacent_digits_merge_into_one_run() {
    let copy = Placement::contiguous(7, 24).unwrap();
    let nested = Placement::new(7, &[Axis::new(2, 12), Axis::new(3, 4), Axis::new(4, 1)]).unwrap();
    let padded = Placement::new(7, &[Axis::new(1, 99), Axis::new(24, 1), Axis::new(1, 5)]).unwrap();
    assert_eq!(nested, copy);
    assert_eq!(padded, copy);
    assert_eq!(copy.contiguous_offset(), Some(7));
    assert_eq!((copy.elements(), copy.end()), (24, 31));
    assert_eq!(copy.elements_per_outer(), 1);
    assert_eq!(copy.target(23), 30);
}

/// A single element and an empty run are contiguous, too.
#[test]
fn runs_without_digits_are_contiguous() {
    let one = Placement::new(3, &[]).unwrap();
    assert_eq!(
        (one.elements(), one.end(), one.contiguous_offset()),
        (1, 4, Some(3))
    );
    assert_eq!(scattered(&one, 1), [0, 0, 0, 1]);

    let none = Placement::new(3, &[Axis::new(0, 1), Axis::new(4, 1)]).unwrap();
    assert_eq!((none.elements(), none.end()), (0, 0));
    assert!(scattered(&none, 1).is_empty());
}

/// Two digits in the opposite order transpose a matrix.
#[test]
fn exchanged_digits_transpose_a_matrix() {
    // Stored as three rows of two; the original has two rows of three.
    let transposed = Placement::new(0, &[Axis::new(3, 1), Axis::new(2, 3)]).unwrap();
    assert_eq!(transposed.contiguous_offset(), None);
    assert_eq!(transposed.elements_per_outer(), 2);
    assert_eq!(scattered(&transposed, 6), [1, 3, 5, 2, 4, 6]);
}

/// Maps that would overwrite an element or exceed `u64` are refused.
#[test]
fn overlapping_and_overflowing_maps_are_refused() {
    let overlapping = [Axis::new(3, 2), Axis::new(3, 1)];
    assert_eq!(Placement::new(0, &overlapping), None);
    assert_eq!(Placement::new(0, &[Axis::new(2, 0)]), None);
    assert_eq!(Placement::new(u64::MAX, &[Axis::new(2, 1)]), None);
    // The position fits, but not the end of the run behind it.
    assert_eq!(Placement::contiguous(u64::MAX, 1), None);
    let last = Placement::contiguous(u64::MAX - 1, 1).unwrap();
    assert_eq!(last.end(), u64::MAX);
    assert_eq!(Placement::new(0, &[Axis::new(3, u64::MAX)]), None);
    let many = [Axis::new(1 << 40, 1 << 40), Axis::new(1 << 40, 1)];
    assert_eq!(Placement::new(0, &many), None);
}

/// Matrices beyond the parallel threshold are written like small ones.
#[test]
fn large_maps_are_shared_between_threads() {
    // Eight experts of a transposed, interleaved 37 x 300 matrix.
    let interleaved = Placement::new(
        1,
        &[
            Axis::new(8, 2 * 37 * 300),
            Axis::new(37, 2),
            Axis::new(300, 74),
        ],
    )
    .unwrap();
    assert!(interleaved.elements() as usize > PARALLEL_MIN_ELEMENTS);
    let whole = expected(&interleaved);
    for experts in [1, 3, 8] {
        assert_eq!(scattered(&interleaved, experts * 37 * 300), whole);
    }
    // Pieces of this size are large, but end in the middle of an expert.
    assert_eq!(scattered(&interleaved, 6 * 37 * 300 + 301), whole);
    // This one consists of whole experts in number only: it begins inside one.
    let source: Vec<u32> = (1..=interleaved.elements() as u32).collect();
    let mut target = vec![0; interleaved.end() as usize];
    let ends = [0, 1, 1 + 7 * 37 * 300, source.len()];
    for piece in ends.windows(2) {
        let values = &source[piece[0]..piece[1]];
        scatter(&interleaved, piece[0] as u64, values, &mut target);
    }
    assert_eq!(target, whole);
}

/// A placement built from arbitrary digits in an arbitrary order.
///
/// Strides are the products of the extents in a shuffled order, times a gap,
/// so the map is injective by construction.
fn any_placement() -> impl Strategy<Value = Placement> {
    (
        proptest::collection::vec(1_u64..6, 0..5),
        0_u64..4,
        1_u64..3,
    )
        .prop_flat_map(|(extents, offset, gap)| {
            let order = Just((0..extents.len()).collect::<Vec<_>>()).prop_shuffle();
            (Just(extents), Just(offset), Just(gap), order)
        })
        .prop_map(|(extents, offset, gap, order)| {
            let mut strides = vec![0; extents.len()];
            let mut stride = gap;
            for index in order {
                strides[index] = stride;
                stride *= extents[index];
            }
            let axes: Vec<_> = extents
                .iter()
                .zip(strides)
                .map(|(&extent, stride)| Axis::new(extent, stride))
                .collect();
            Placement::new(offset, &axes).expect("the strides are products of extents")
        })
}

proptest! {
    /// Every element gets its own place, and pieces of any size reach it.
    #[test]
    fn scattering_follows_the_formula(placement in any_placement(), piece in 1_usize..40) {
        let target = expected(&placement);
        let mut written: Vec<_> = target.iter().copied().filter(|&value| value != 0).collect();
        written.sort_unstable();
        let all: Vec<_> = (1..=placement.elements() as u32).collect();
        prop_assert_eq!(written, all);
        prop_assert_eq!(scattered(&placement, piece), target);
    }

    /// Arbitrary digits never panic, and accepted ones are injective.
    #[test]
    fn accepted_maps_are_injective(
        offset in any::<u64>(),
        axes in proptest::collection::vec((0_u64..5, 0_u64..9), 0..4),
    ) {
        let axes: Vec<_> = axes.iter().map(|&(e, s)| Axis::new(e, s)).collect();
        if let Some(placement) = Placement::new(offset, &axes) {
            let mut seen = std::collections::BTreeSet::new();
            for index in 0..placement.elements() {
                let target = placement.target(index);
                prop_assert!(target < placement.end());
                prop_assert!(seen.insert(target));
            }
        }
    }
}
