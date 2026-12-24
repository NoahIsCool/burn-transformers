//! Host features, their statistics, and the composition of edits.

use burn::tensor::{DType, Int};

use super::*;
use crate::dictionary::test_support::{Cpu, tensor, values};

/// Two sequences of two tokens over three features; the last token is excluded.
fn example() -> SparseFeatures {
    let mut sparse = SparseFeatures::with_capacity([2, 2, 3], vec![true, true, true, false]);
    sparse.push_dense_row([0.0, 2.0, 1.0].into_iter());
    sparse.push_dense_row([0.0; 3].into_iter());
    sparse.push_selected_row([(2, 4.0), (1, 0.0), (0, 4.0)].into_iter());
    sparse.push_selected_row([(1, 9.0)].into_iter());
    sparse
}

/// The dense tensor of [`example`], in which the excluded token has a value.
fn dense() -> Tensor<Cpu, 3> {
    let rows = [
        [0.0, 2.0, 1.0],
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 4.0],
        [0.0, 9.0, 0.0],
    ];
    tensor(&rows.concat(), [2, 2, 3], DType::F32)
}

/// Shorthand for one entry.
fn entry(feature: usize, value: f64) -> ActiveFeature {
    ActiveFeature { feature, value }
}

/// Entries are in feature order without zeros, and excluded tokens have none.
#[test]
fn tokens_hold_their_active_features() {
    let sparse = example();
    assert_eq!(sparse.shape(), [2, 2, 3]);
    assert_eq!(sparse.token(0, 0).unwrap(), [entry(1, 2.0), entry(2, 1.0)]);
    assert!(sparse.token(0, 1).unwrap().is_empty());
    assert_eq!(sparse.token(1, 0).unwrap(), [entry(0, 4.0), entry(2, 4.0)]);
    assert!(sparse.token(1, 1).unwrap().is_empty());
    assert!(sparse.token(0, 2).is_none() && sparse.token(2, 0).is_none());
}

/// Dense activations give the same features; masks and their shapes are respected.
#[test]
fn dense_activations_become_sparse() {
    let mask = |flags: &[i64], shape: [usize; 2]| {
        let flags = TensorData::new(flags.to_vec(), shape);
        let flags = Tensor::<Cpu, 2, Int>::from_data(flags, &Default::default());
        TokenMask::new(flags.equal_elem(1))
    };
    let included = mask(&[1, 1, 1, 0], [2, 2]);
    let sparse = SparseFeatures::from_dense(dense(), Some(&included)).unwrap();
    assert_eq!(sparse, example());
    let all = SparseFeatures::from_dense(dense(), None).unwrap();
    assert_eq!(all.token(1, 1).unwrap(), [entry(1, 9.0)]);
    assert_eq!(all.included_tokens(), 4);
    let wrong = mask(&[1; 4], [1, 4]);
    assert!(SparseFeatures::from_dense(dense(), Some(&wrong)).is_err());
}

/// An excluded token still takes its values from an iterator that other tokens share.
#[test]
fn excluded_rows_consume_their_values() {
    let included = vec![true, false, true];
    let mut dense = SparseFeatures::with_capacity([1, 3, 2], included.clone());
    let mut values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0].into_iter();
    let mut selected = SparseFeatures::with_capacity([1, 3, 2], included);
    let mut pairs = [(1, 2.0), (0, 1.0), (0, 3.0), (1, 4.0), (1, 6.0), (0, 5.0)].into_iter();
    for _ in 0..3 {
        dense.push_dense_row(values.by_ref().take(2));
        selected.push_selected_row(pairs.by_ref().take(2));
    }
    assert_eq!(dense, selected);
    assert!(dense.token(0, 1).unwrap().is_empty());
    assert_eq!(dense.token(0, 2).unwrap(), [entry(0, 5.0), entry(1, 6.0)]);
}

/// The most active features come first, equal values by index.
#[test]
fn top_features_are_ranked() {
    let sparse = example();
    assert_eq!(sparse.top(0, 0, 1), [entry(1, 2.0)]);
    assert_eq!(sparse.top(1, 0, 5), [entry(0, 4.0), entry(2, 4.0)]);
    assert!(sparse.top(7, 0, 5).is_empty());
}

/// Averages count tokens in scope only.
#[test]
fn statistics_ignore_excluded_tokens() {
    let sparse = example();
    assert_eq!(sparse.active(), 4);
    assert_eq!(sparse.included_tokens(), 3);
    assert!((sparse.mean_active() - 4.0 / 3.0).abs() < 1e-12);
    assert_eq!(sparse.firing_counts(), [1, 1, 2]);
    let empty = SparseFeatures::with_capacity([1, 1, 2], vec![false]);
    assert_eq!(empty.mean_active(), 0.0);
}

/// The dense form restores every zero.
#[test]
fn dense_form_restores_zeros() {
    let dense = example().to_dense::<Cpu>(&Default::default());
    assert_eq!(dense.dims(), [2, 2, 3]);
    assert_eq!(
        values(dense),
        [0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 4.0, 0.0, 4.0, 0.0, 0.0, 0.0]
    );
}

/// Every split of the entries uploads the right row numbers, also across empty tokens.
#[test]
fn uploaded_ranges_know_their_rows() {
    let sparse = example();
    let device = Default::default();
    for split in 0..=sparse.active() {
        let mut rows = Vec::new();
        let mut features = Vec::new();
        for range in [0..split, split..sparse.active()] {
            if range.is_empty() {
                continue;
            }
            let columns = sparse.upload::<Cpu>(range, &device, DType::F32).unwrap();
            rows.extend(columns.rows.into_data().iter::<i64>());
            features.extend(columns.features.into_data().iter::<i64>());
        }
        assert_eq!(rows, [0, 0, 2, 2]);
        assert_eq!(features, [1, 2, 0, 2]);
    }
}

/// Each operation is the affine map of the module table.
#[test]
fn operations_change_activations_as_documented() {
    let activations = tensor::<Cpu, 2>(&[3.0, 3.0, 3.0, 3.0], [1, 4], DType::F32);
    let edits = [
        FeatureEdit::ablate(0),
        FeatureEdit::scale(1, 2.0),
        FeatureEdit::set(2, 5.0),
        FeatureEdit::add(3, -1.0),
    ];
    let resolved = ResolvedEdits::new(&edits, 4).unwrap();
    assert_eq!(resolved.features, [0, 1, 2, 3]);
    // Changes f' − f, not the new values.
    assert_eq!(
        values(resolved.changes(activations)),
        [-3.0, 3.0, 2.0, -1.0]
    );
}

/// Several edits of one feature apply in the order they are listed.
#[test]
fn repeated_edits_compose_in_order() {
    let change = |edits: &[FeatureEdit]| {
        let resolved = ResolvedEdits::new(edits, 8).unwrap();
        assert_eq!(resolved.features, [5]);
        values(resolved.changes(tensor::<Cpu, 2>(&[3.0], [1, 1], DType::F32)))[0]
    };
    let (add, double) = (FeatureEdit::add(5, 1.0), FeatureEdit::scale(5, 2.0));
    assert_eq!(change(&[add, double]), 8.0 - 3.0);
    assert_eq!(change(&[double, add]), 7.0 - 3.0);
    assert_eq!(change(&[add, FeatureEdit::ablate(5)]), -3.0);
    assert_eq!(change(&[FeatureEdit::set(5, 2.0), double]), 1.0);
}

/// Dense activations receive the composed maps, and unedited features stay bit for bit.
#[test]
fn edits_apply_to_dense_activations() {
    let edits = [
        FeatureEdit::add(1, 1.0),
        FeatureEdit::scale(1, 0.1),
        FeatureEdit::set(2, 5.0),
    ];
    let edited = FeatureEdit::apply_all(&edits, dense()).unwrap();
    assert_eq!(edited.dims(), [2, 2, 3]);
    let tenth = |x: f32| f64::from(x * 0.1 + 0.1);
    assert_eq!(
        values(edited),
        [
            [0.0, tenth(2.0), 5.0],
            [0.0, tenth(0.0), 5.0],
            [4.0, tenth(0.0), 5.0],
            [0.0, tenth(9.0), 5.0],
        ]
        .concat()
    );
    let unchanged = FeatureEdit::apply_all(&[], dense()).unwrap();
    assert_eq!(values(unchanged), values(dense()));
    assert!(FeatureEdit::apply_all(&[FeatureEdit::ablate(3)], dense()).is_err());
}

/// Unknown features and non-finite coefficients are refused, also when they only overflow combined.
#[test]
fn unusable_edits_are_refused() {
    let refused = [
        vec![FeatureEdit::ablate(4)],
        vec![FeatureEdit::add(0, f64::NAN)],
        vec![FeatureEdit::scale(0, f64::INFINITY)],
        vec![FeatureEdit::scale(0, 1e200), FeatureEdit::scale(0, 1e200)],
    ];
    for edits in refused {
        assert!(ResolvedEdits::new(&edits, 4).is_err(), "{edits:?}");
    }
    assert!(ResolvedEdits::new(&[], 4).unwrap().is_empty());
}

/// Selections must name at least one existing feature.
#[test]
fn selections_are_checked() {
    check_features(&[0, 3, 0], 4).unwrap();
    assert!(check_features(&[], 4).is_err());
    let error = check_features(&[1, 4], 4).unwrap_err().to_string();
    assert!(
        error.contains("feature 4") && error.contains("has 4"),
        "{error}"
    );
}
