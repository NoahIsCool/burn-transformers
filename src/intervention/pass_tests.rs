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
    let slots = vec![Some(1), Some(3), Some(2), None];
    let layout = PassLayout::<Cpu>::compacted(4, slots, &[5, 0], &Default::default()).unwrap();
    assert_eq!((layout.columns(), layout.context()), (4, 7));
    assert_eq!(layout.lengths(), [5, 0]);
    let grid = layout.grid().expect("two slots differ from their columns");
    assert_eq!(grid.slots()[grid.per_row()..], [Some(2), None]);
    let view = layout.tokens().unwrap();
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
    let layout = PassLayout::<Cpu>::masked(&[true, false], &[3], &Default::default()).unwrap();
    assert_eq!((layout.columns(), layout.context()), (2, 4));
    let view = layout.tokens().unwrap();
    let stored = Tensor::<Cpu, 3>::from_floats([[[4.0], [5.0]]], &Default::default());
    assert_eq!(read(view.expose(stored.clone(), 0, 1).unwrap()), [4.0, 0.0]);
    let edited = Tensor::<Cpu, 3>::from_floats([[[6.0], [7.0]]], &Default::default());
    assert_eq!(
        read(view.restore(edited, stored, 0, 1).unwrap()),
        [6.0, 5.0]
    );
}

/// A pass whose slots are its columns needs no conversion, however it was described.
#[test]
fn full_passes_need_no_conversion() {
    let device = Default::default();
    let every = vec![Some(0), Some(1), Some(0), Some(1)];
    for layout in [
        PassLayout::<Cpu>::dense(2, &[4, 1]),
        PassLayout::masked(&[true; 4], &[4, 1], &device).unwrap(),
        PassLayout::compacted(2, every, &[4, 1], &device).unwrap(),
    ] {
        assert!(layout.tokens().is_none());
        assert_eq!(layout.grid(), None);
        assert_eq!((layout.columns(), layout.context()), (2, 6));
    }
    // A stateful model may run a pass in which one row has nothing to add.
    let idle = PassLayout::<Cpu>::masked(&[true, false], &[4, 9], &device).unwrap();
    assert_eq!((idle.columns(), idle.context()), (1, 9));
}

/// Layouts reject grids that are empty, ragged, out of order, or beyond the pass.
#[test]
fn inconsistent_layouts_are_errors() {
    let device = Default::default();
    let build = |columns, slots: &[Option<usize>], lengths: &[usize]| {
        PassLayout::<Cpu>::compacted(columns, slots.to_vec(), lengths, &device)
    };
    for shape in [
        build(3, &[], &[0]),
        build(3, &[Some(0)], &[]),
        build(3, &[Some(0); 3], &[0, 0]),
        build(0, &[None], &[0]),
        PassLayout::masked(&[], &[0], &device),
        PassLayout::masked(&[true; 3], &[0, 0], &device),
        PassLayout::masked(&[true], &[], &device),
    ] {
        assert!(matches!(shape, Err(Error::Shape { .. })), "{shape:?}");
    }
    for (slots, fault) in [
        ([Some(2), Some(1)], "out of order"),
        ([Some(1), Some(1)], "one column twice"),
        ([Some(1), Some(3)], "beyond the pass"),
    ] {
        let error = build(3, &slots, &[0]).unwrap_err();
        assert!(
            error.to_string().contains("slot 1 of row 0"),
            "{fault}: {error}"
        );
    }
    let layout = build(3, &[Some(0), Some(2)], &[0]).unwrap();
    let view = layout.tokens().unwrap();
    let wrong_slots = Tensor::<Cpu, 3>::zeros([1, 3, 1], &Default::default());
    assert!(view.expose(wrong_slots, 0, 1).is_err());
    let wrong_rows = Tensor::<Cpu, 3>::zeros([2, 2, 1], &Default::default());
    assert!(view.expose(wrong_rows, 0, 1).is_err());
}

/// Keys in address order need no conversion; behind them, columns without a key read zero.
#[test]
fn dense_keys_are_converted_only_before_padding() {
    let device = Default::default();
    let dense = KeyAxis::<Cpu>::dense();
    assert!(dense.view([1, 4], 4, None, &device).unwrap().is_none());
    let view = dense.view([2, 2], 4, None, &device).unwrap().unwrap();
    let stored = Tensor::<Cpu, 3>::from_floats([[[1.0, 2.0]], [[3.0, 4.0]]], &device);
    assert_eq!(
        read(view.expose(stored, 0, 2).unwrap()),
        [1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0]
    );
    let positions = grid(&[0, 1, 2], [1, 3]);
    let chronological = KeyAxis::<Cpu>::chronological(positions, None);
    let view = chronological.view([1, 3], 3, None, &device);
    assert!(view.unwrap().is_none());
}

/// Dense keys need exactly one slot per cached token in every row; other keys say it themselves.
#[test]
fn dense_keys_must_match_the_cached_tokens_of_every_row() {
    let device = Default::default();
    let dense = KeyAxis::<Cpu>::dense();
    // Two rows of three cached tokens each, and two more columns.
    let layout = PassLayout::dense(2, &[3, 3]);
    dense.check(5, &layout).unwrap();
    for slots in [0, 4, 6] {
        let error = dense.check(slots, &layout).unwrap_err();
        assert!(matches!(error, Error::Shape { .. }), "{error}");
    }
    // Row 1 has one token fewer, so its last slot would be empty.
    let valid = [true, true, true, false];
    let ragged = PassLayout::masked(&valid, &[3, 3], &device).unwrap();
    let error = dense.check(5, &ragged).unwrap_err().to_string();
    assert!(error.contains("row 1"), "{error}");
    let stored = KeyAxis::<Cpu>::stored(grid(&[0; 10], [2, 5]), None);
    stored.check(5, &ragged).unwrap();
}

/// Dense keys of a padded sequence are read by the column that holds their token.
#[test]
fn dense_keys_follow_the_column_table() {
    // Row 0 was `[pad, a, b]` and row 1 `[c, d]` with one more column to come.
    let columns = grid(&[1, 2, 0, 1], [2, 2]);
    let stored = Tensor::<Cpu, 3>::from_floats([[[1.0, 2.0]], [[3.0, 4.0]]], &Default::default());
    let device = Default::default();
    let view = KeyAxis::<Cpu>::dense().view([2, 2], 3, Some(&columns), &device);
    assert_eq!(
        read(view.unwrap().unwrap().expose(stored, 0, 2).unwrap()),
        [0.0, 1.0, 2.0, 3.0, 4.0, 0.0]
    );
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
    let device = Default::default();
    let by_position = keys.view([2, 3], 4, None, &device).unwrap().unwrap();
    assert_eq!(
        read(by_position.expose(stored.clone(), 0, 3).unwrap()),
        [0.0, 10.0, 20.0, 30.0, 5.0, 0.0, 0.0, 0.0]
    );
    // Row 1's prompt was `[pad, pad, pad, token]`: its position 0 is column 3.
    let columns = grid(&[0, 1, 2, 3, 3, 3, 3, 3], [2, 4]);
    let by_column = keys.view([2, 3], 4, Some(&columns), &device);
    let by_column = by_column.unwrap().unwrap();
    assert_eq!(
        read(by_column.expose(stored, 0, 3).unwrap()),
        [0.0, 10.0, 20.0, 30.0, 0.0, 0.0, 0.0, 5.0]
    );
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
