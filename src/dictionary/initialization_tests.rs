//! Lazy parameters that share one random draw.

use super::*;
use crate::dictionary::test_support::{Cpu, values};

/// Rows and columns are the same draw in either order of first use.
#[test]
fn rows_and_columns_share_one_draw() {
    let device = Default::default();
    for columns_first in [false, true] {
        let directions = InitialDirections::<Cpu>::new(6, 4);
        let (rows, columns) = (directions.rows(&device), directions.columns(&device));
        if columns_first {
            let _ = columns.val();
        }
        assert_eq!(values(rows.val()), values(columns.val().transpose()));
        assert_eq!(rows.val().dims(), [6, 4]);
        assert_eq!(columns.val().dims(), [4, 6]);
    }
}

/// Different dictionaries start from different directions.
#[test]
fn separate_draws_differ() {
    let device = Default::default();
    let draw = || values(InitialDirections::<Cpu>::new(6, 4).rows(&device).val());
    assert_ne!(draw(), draw());
}

/// Constants fill the requested shape and are trainable.
#[test]
fn constants_fill_their_shape() {
    let device = Default::default();
    let parameter = constant::<Cpu, 1>([3], 0.25, &device);
    assert!(!parameter.is_initialized());
    assert_eq!(values(parameter.val()), [0.25; 3]);
    assert_eq!(values(zeros::<Cpu, 2>([1, 2], &device).val()), [0.0; 2]);
}

/// Under autodiff both parameters are separate leaves with their own gradients.
#[cfg(feature = "autodiff")]
#[test]
fn shared_directions_are_separate_leaves() {
    use burn::backend::Autodiff;
    let device = Default::default();
    let directions = InitialDirections::<Autodiff<Cpu>>::new(3, 2);
    let (rows, columns) = (directions.rows(&device), directions.columns(&device));
    let gradients = (rows.val() * 2.0 + columns.val().transpose() * 3.0)
        .sum()
        .backward();
    assert_eq!(values(rows.val().grad(&gradients).unwrap()), [2.0; 6]);
    assert_eq!(values(columns.val().grad(&gradients).unwrap()), [3.0; 6]);
}
