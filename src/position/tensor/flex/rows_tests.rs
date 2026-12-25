//! Strided access compared with the index formula, and channel pairing with `rotate_half`.

use super::*;
use proptest::prelude::*;

/// Orders of the four axes from the outermost to the innermost stride.
fn axis_orders() -> impl Strategy<Value = Vec<usize>> {
    Just(vec![0_usize, 1, 2, 3]).prop_shuffle()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Every element of a permuted, offset view is read at the index the strides define.
    #[test]
    fn rows_of_permuted_views_read_the_strided_elements(
        shape in proptest::array::uniform4(1_usize..4),
        order in axis_orders(),
        offset in 0_usize..5,
    ) {
        // Contiguous storage in `order` gives the strides of the permuted view.
        let mut strides = [0_usize; 4];
        let mut size = 1;
        for &axis in order.iter().rev() {
            strides[axis] = size;
            size *= shape[axis];
        }
        let storage: Vec<usize> = (0..offset + size).collect();
        let rows = StridedRows { storage: &storage, strides, offset };
        let mut seen = vec![false; size];
        for batch in 0..shape[0] {
            for head in 0..shape[1] {
                for token in 0..shape[2] {
                    let start = rows.row_start(batch, head, token);
                    let expected: Vec<usize> = (0..shape[3])
                        .map(|channel| {
                            offset
                                + batch * strides[0]
                                + head * strides[1]
                                + token * strides[2]
                                + channel * strides[3]
                        })
                        .collect();
                    let read: Vec<usize> =
                        (0..shape[3]).map(|channel| rows.at(start, channel)).collect();
                    prop_assert_eq!(&read, &expected);
                    let adjacent = rows.contiguous_row(start, shape[3]);
                    prop_assert_eq!(adjacent.is_some(), strides[3] == 1);
                    if let Some(adjacent) = adjacent {
                        prop_assert_eq!(adjacent, &expected[..]);
                    }
                    for element in read {
                        prop_assert!(!std::mem::replace(&mut seen[element - offset], true));
                    }
                }
            }
        }
        prop_assert!(seen.into_iter().all(|element| element));
    }
}

/// The partner of every channel is the entry of `rotate_half`, which swaps halves and negates one.
#[test]
fn rotation_partners_spell_out_rotate_half() {
    for half in 1..=9_usize {
        let channels: Vec<i64> = (1..=2 * half as i64).collect();
        let (real, imaginary) = channels.split_at(half);
        let rotated: Vec<i64> = imaginary
            .iter()
            .map(|value| -value)
            .chain(real.iter().copied())
            .collect();
        for (channel, &expected) in rotated.iter().enumerate() {
            let (partner, negated) = rotation_partner(channel, half);
            let value = channels[partner];
            assert_eq!(if negated { -value } else { value }, expected);
            assert_eq!(rotation_partner(partner, half), (channel, !negated));
        }
    }
}
