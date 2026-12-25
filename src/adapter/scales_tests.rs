//! Tables of row weights: defaults, refusals and the host lists given to projections.

use super::*;

/// Unset weights are zero, and only mentioned adapters are listed.
#[test]
fn unset_weights_are_zero() {
    let mut scales = RowScales::new(3);
    assert_eq!(scales.rows(), 3);
    assert_eq!(scales.adapters().count(), 0);
    assert_eq!(scales.weight(1, "a"), 0.0);
    scales.set(1, "b", 0.5).unwrap();
    scales.set(0, "a", 2.0).unwrap();
    scales.set(1, "b", -1.0).unwrap();
    assert_eq!(scales.adapters().collect::<Vec<_>>(), ["a", "b"]);
    assert_eq!(&*scales.row_weights("a"), [2.0, 0.0, 0.0]);
    assert_eq!(&*scales.row_weights("b"), [0.0, -1.0, 0.0]);
    assert_eq!(&*scales.row_weights("c"), [0.0; 3]);
    assert_eq!(scales.weight(3, "a"), 0.0, "a row outside the batch");
}

/// One adapter per row gives a one in its row and nothing elsewhere.
#[test]
fn one_adapter_per_row() {
    let scales = RowScales::one_each(&[Some("a"), None, Some("b"), Some("a")]);
    assert_eq!(&*scales.row_weights("a"), [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(&*scales.row_weights("b"), [0.0, 0.0, 1.0, 0.0]);
    assert_eq!(RowScales::one_each::<&str>(&[]).rows(), 0);
}

/// Rows outside the batch and weights that are no numbers change nothing.
#[test]
fn invalid_weights_are_refused() {
    let mut scales = RowScales::new(2);
    let error = scales.set(2, "a", 1.0).unwrap_err().to_string();
    assert!(error.contains("row 2"), "{error}");
    for weight in [f64::NAN, f64::INFINITY] {
        let error = scales.set(0, "a", weight).unwrap_err().to_string();
        assert!(error.contains("must be finite"), "{error}");
    }
    assert_eq!(scales, RowScales::new(2));
}
