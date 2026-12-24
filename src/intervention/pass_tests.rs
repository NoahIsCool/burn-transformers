//! Conversions between execution slots and addresses against direct index arithmetic.

use burn::backend::Flex;
use proptest::prelude::*;

use super::*;

/// Deterministic F32 CPU backend used by layout fixtures.
type Cpu = Flex<f32, i32>;

/// Builds an integer grid on the default device.
fn grid(values: &[i64], shape: [usize; 2]) -> Tensor<Cpu, 2, Int> {
    Tensor::from_data(TensorData::new(values.to_vec(), shape), &Default::default())
}

/// Builds a Boolean grid on the default device.
fn mask(values: &[bool], shape: [usize; 2]) -> Tensor<Cpu, 2, Bool> {
    Tensor::from_data(TensorData::new(values.to_vec(), shape), &Default::default())
}

/// Reads a tensor in row-major order.
fn read<const D: usize>(tensor: Tensor<Cpu, D>) -> Vec<f32> {
    tensor.into_data().to_vec().unwrap()
}

/// Slots move to their columns, padding columns read zero, and stale slots are not exposed.
#[test]
fn compacted_slots_are_read_by_column_and_written_back() {
    // Row 0 holds columns 1 and 3; row 1 holds column 2 and one stale slot.
    let layout = PassLayout::<Cpu>::compacted(
        4,
        4,
        grid(&[1, 3, 2, 0], [2, 2]),
        Some(mask(&[true, true, true, false], [2, 2])),
    )
    .unwrap();
    let view = layout.tokens.unwrap();
    let stored =
        Tensor::<Cpu, 3>::from_floats([[[1.0], [2.0]], [[3.0], [99.0]]], &Default::default());
    let exposed = view.expose(stored.clone(), 0, 1).unwrap();
    assert_eq!(
        read(exposed.clone()),
        [0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0]
    );
    let restored = view
        .restore(exposed.mul_scalar(10.0).add_scalar(1.0), stored, 0, 1)
        .unwrap();
    assert_eq!(read(restored), [11.0, 21.0, 31.0, 99.0]);
}

/// A masked layout keeps its columns, zeroes skipped ones, and ignores edits there.
#[test]
fn masked_layouts_zero_skipped_columns_without_moving_any() {
    let layout = PassLayout::<Cpu>::masked(2, 2, mask(&[true, false], [1, 2])).unwrap();
    let view = layout.tokens.unwrap();
    let stored = Tensor::<Cpu, 3>::from_floats([[[4.0], [5.0]]], &Default::default());
    assert_eq!(read(view.expose(stored.clone(), 0, 1).unwrap()), [4.0, 0.0]);
    let edited = Tensor::<Cpu, 3>::from_floats([[[6.0], [7.0]]], &Default::default());
    assert_eq!(
        read(view.restore(edited, stored, 0, 1).unwrap()),
        [6.0, 5.0]
    );
}

/// Layouts reject grids that disagree with each other, with the pass, or with an activation.
#[test]
fn inconsistent_layouts_are_shape_errors() {
    let valid = mask(&[true, true], [1, 2]);
    assert!(PassLayout::<Cpu>::masked(3, 3, valid.clone()).is_err());
    assert!(PassLayout::<Cpu>::compacted(3, 3, grid(&[0], [1, 1]), Some(valid)).is_err());
    assert!(PassLayout::<Cpu>::compacted(0, 0, grid(&[0], [1, 1]), None).is_err());
    let layout = PassLayout::<Cpu>::compacted(3, 3, grid(&[0, 2], [1, 2]), None).unwrap();
    let view = layout.tokens.unwrap();
    let wrong_slots = Tensor::<Cpu, 3>::zeros([1, 3, 1], &Default::default());
    assert!(view.expose(wrong_slots, 0, 1).is_err());
    let wrong_rows = Tensor::<Cpu, 3>::zeros([2, 2, 1], &Default::default());
    assert!(view.expose(wrong_rows, 0, 1).is_err());
}

/// Dense keys need no conversion and must fill the addressed axis; a source is never converted.
#[test]
fn dense_and_source_keys_are_not_converted() {
    assert!(KeyAxis::<Cpu>::dense().view(4, 4, None).unwrap().is_none());
    assert!(KeyAxis::<Cpu>::dense().view(3, 4, None).is_err());
    assert!(KeyAxis::<Cpu>::source().view(3, 9, None).unwrap().is_none());
    let positions = grid(&[0, 1, 2], [1, 3]);
    let chronological = KeyAxis::<Cpu>::chronological(positions, None);
    assert!(chronological.view(3, 3, None).unwrap().is_none());
}

/// Ring slots are read by position, and by prompt column when the prompt was padded.
#[test]
fn stored_keys_are_read_by_position_or_prompt_column() {
    // The ring holds positions 3, 1, 2 of row 0 and position 0 of row 1.
    let keys = KeyAxis::<Cpu>::stored(
        grid(&[3, 1, 2, 0, 9, 9], [2, 3]),
        Some(mask(&[true, true, true, true, false, false], [2, 3])),
    );
    let stored = Tensor::<Cpu, 4>::from_floats(
        [[[[30.0, 10.0, 20.0]]], [[[5.0, 99.0, 99.0]]]],
        &Default::default(),
    );
    let by_position = keys.view(3, 4, None).unwrap().unwrap();
    assert_eq!(
        read(by_position.expose(stored.clone(), 0, 3).unwrap()),
        [0.0, 10.0, 20.0, 30.0, 5.0, 0.0, 0.0, 0.0]
    );
    // Row 1's prompt was `[pad, pad, pad, token]`: its position 0 is column 3.
    let columns = grid(&[0, 1, 2, 3, 3, 3, 3, 3], [2, 4]);
    let by_column = keys.view(3, 4, Some(&columns)).unwrap().unwrap();
    assert_eq!(
        read(by_column.expose(stored, 0, 3).unwrap()),
        [0.0, 10.0, 20.0, 30.0, 0.0, 0.0, 0.0, 5.0]
    );
}

/// Sequence plans build a column table only for padded prompts and check their geometry.
#[test]
fn sequence_plans_describe_padded_prompts() {
    let device = Default::default();
    let dense = SequencePlan::<Cpu>::with_prompt(4, &[true; 4], 2, 2, &device).unwrap();
    assert!(dense.key_columns.is_none());
    let padded =
        SequencePlan::<Cpu>::with_prompt(3, &[false, true, true, true], 2, 2, &device).unwrap();
    assert_eq!(
        padded
            .key_columns
            .unwrap()
            .into_data()
            .to_vec::<i32>()
            .unwrap(),
        [1, 2, 2, 0, 1, 2]
    );
    assert!(SequencePlan::<Cpu>::with_prompt(1, &[true; 4], 2, 2, &device).is_err());
    assert!(SequencePlan::<Cpu>::with_prompt(4, &[true; 3], 2, 2, &device).is_err());
    assert!(SequencePlan::<Cpu>::with_prompt(4, &[], 2, 0, &device).is_err());
}

proptest! {
    /// Exposing equals placing every valid slot by hand, and restoring inverts it.
    #[test]
    fn views_equal_direct_placement(
        rows in 1_usize..4,
        slots in 1_usize..4,
        extra in 0_usize..3,
        order in prop::collection::vec(any::<prop::sample::Index>(), 12),
        flags in prop::collection::vec(any::<bool>(), 12),
        transposed in any::<bool>(),
    ) {
        let extent = slots + extra;
        // Give the slots of every row distinct addresses.
        let mut coordinates = Vec::new();
        for row in 0..rows {
            let mut free: Vec<usize> = (0..extent).collect();
            for slot in 0..slots {
                let pick = order[row * 3 + slot].index(free.len());
                coordinates.push(free.remove(pick));
            }
        }
        let valid = &flags[..rows * slots];
        let view = AxisView::<Cpu>::new(
            grid(&coordinates.iter().map(|&c| c as i64).collect::<Vec<_>>(), [rows, slots]),
            Some(mask(valid, [rows, slots])),
            extent,
        ).unwrap();
        let values: Vec<f32> = (0..rows * slots).map(|i| i as f32 + 1.0).collect();
        let mut expected = vec![0.0; rows * extent];
        for (slot, &value) in values.iter().enumerate() {
            if valid[slot] {
                expected[slot / slots * extent + coordinates[slot]] = value;
            }
        }
        let stored = Tensor::<Cpu, 2>::from_data(
            TensorData::new(values, [rows, slots]),
            &Default::default(),
        );
        // The row axis may follow the converted axis.
        let (stored, batch, dim) = if transposed {
            (stored.transpose(), 1, 0)
        } else {
            (stored, 0, 1)
        };
        let exposed = view.expose(stored.clone(), batch, dim).unwrap();
        let by_row = if transposed { exposed.clone().transpose() } else { exposed.clone() };
        prop_assert_eq!(read(by_row), expected);
        let restored = view.restore(exposed, stored.clone(), batch, dim).unwrap();
        prop_assert_eq!(read(restored), read(stored));
    }
}
