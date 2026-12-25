//! What every attention layer owes its catalog, for the tests of all kernels.
//!
//! A layer lists its activation points once ([`PointInfo`]) and emits them from several
//! kernels. The two checks run a kernel and compare: each listed point is emitted once, in
//! order, with the sizes that the catalog states, and a kernel that leaves a point out
//! tells the hook engine its shape and dtype.

use core::cell::RefCell;

use burn::tensor::{DType, Tensor, backend::Backend};

use crate::{
    Result,
    intervention::{Axis, Hooks, KeyAxis, PassLayout, Point, PointInfo, SequencePlan},
};

/// Requires `run` to emit the points of `catalog` once each, in order, with their sizes.
///
/// `run` evaluates the layer inside a scope that this function opens.
#[track_caller]
pub(crate) fn assert_catalog_describes<B: Backend>(
    catalog: &[PointInfo],
    run: impl Fn(&mut Hooks<'_, B>) -> Result<Tensor<B, 3>>,
) {
    let seen = RefCell::new(Vec::new());
    let mut hooks = Hooks::new();
    for point in catalog {
        match point.rank() {
            3 => observe::<B, 3>(&mut hooks, point, &seen),
            _ => observe::<B, 4>(&mut hooks, point, &seen),
        }
    }
    hooks.run(catalog.to_vec(), run).unwrap();
    drop(hooks);
    let listed: Vec<_> = catalog.iter().map(|point| point.name.clone()).collect();
    assert_eq!(seen.into_inner(), listed);
}

/// Records the name of `point` when it is emitted, after checking the stated sizes.
fn observe<'a, B: Backend, const D: usize>(
    hooks: &mut Hooks<'a, B>,
    point: &PointInfo,
    seen: &'a RefCell<Vec<String>>,
) {
    let point = point.clone();
    let address = Point::<D>::try_from(point.clone()).unwrap();
    hooks.observe(address, move |tensor| {
        for (axis, extent) in point.axes.iter().zip(tensor.dims()) {
            let stated = point.size(*axis);
            assert!(
                stated.is_none_or(|stated| stated == extent),
                "{} {axis:?}: {stated:?} is not {extent}",
                point.name
            );
        }
        for axis in [Axis::Head, Axis::Channel] {
            let is_stated = point.size(axis).is_some();
            assert_eq!(point.axes.contains(&axis), is_stated, "{}", point.name);
        }
        seen.borrow_mut().push(point.name.clone());
    });
}

/// Requires a layer to tell the shape and the dtype of everything that a pass leaves out.
///
/// `run` attends to `[rows, tokens]` tokens, the first columns of a text with one column
/// more that holds no token. A capture of that column can only look like what the layer
/// computed or told before. The layer computes no point for an action at first, and then
/// one point at a time, because a kernel that computes one may still leave out others.
#[track_caller]
pub(crate) fn assert_omitted_points_keep_their_shape<B: Backend>(
    catalog: &[PointInfo],
    [rows, tokens]: [usize; 2],
    run: impl Fn(&mut Hooks<'_, B>) -> Result<Tensor<B, 3>>,
) {
    let capture_all = |hooks: &mut Hooks<'_, B>, token| {
        let captures = catalog.iter().map(|point| describe(hooks, point, token));
        captures.collect::<Vec<_>>()
    };
    let mut complete = Hooks::new();
    let computed = capture_all(&mut complete, 0);
    complete.run(catalog.to_vec(), &run).unwrap();
    for wanted in core::iter::once(None).chain(catalog.iter().map(Some)) {
        let mut hooks = Hooks::new();
        let _reader = wanted.map(|point| describe(&mut hooks, point, 0));
        let omitted = capture_all(&mut hooks, tokens);
        hooks
            .run_passes(catalog.to_vec(), SequencePlan::new(tokens + 1), |hooks| {
                let layout = || Ok(PassLayout::dense(tokens, &vec![0; rows]));
                hooks.run_pass(Vec::new, layout, |hooks| {
                    hooks.with_keys(|| Ok(KeyAxis::dense()), &run)
                })?;
                hooks.skip_columns(1)
            })
            .unwrap();
        for (point, (omitted, computed)) in catalog.iter().zip(omitted.iter().zip(&computed)) {
            let beside = wanted.map_or("nothing", |point| point.name.as_str());
            let context = format!("{} beside {beside}", point.name);
            let (shape, dtype) = omitted(&hooks);
            for (axis, extent) in point.axes.iter().zip(shape) {
                let expected = match axis {
                    Axis::Batch => rows,
                    Axis::Token | Axis::Query => 1,
                    Axis::Key => tokens + 1,
                    axis => point.size(*axis).unwrap(),
                };
                assert_eq!(extent, expected, "{context}: {axis:?}");
            }
            assert_eq!(dtype, computed(&complete).1, "{context}");
        }
    }
}

/// Reads the shape and the dtype of a capture.
type Description<B> = Box<dyn Fn(&Hooks<'_, B>) -> (Vec<usize>, DType)>;

/// Captures one token of a point of any rank and returns what describes the capture.
fn describe<B: Backend>(
    hooks: &mut Hooks<'_, B>,
    point: &PointInfo,
    token: usize,
) -> Description<B> {
    /// Captures it at a point of known rank.
    fn typed<B: Backend, const D: usize>(
        hooks: &mut Hooks<'_, B>,
        point: &PointInfo,
        token: usize,
    ) -> Description<B> {
        let point = Point::<D>::try_from(point.clone()).unwrap();
        let capture = hooks.capture(point.token(token));
        Box::new(move |hooks| {
            let values = hooks.get(&capture).unwrap();
            (values.dims().to_vec(), values.dtype())
        })
    }
    match point.rank() {
        3 => typed::<B, 3>(hooks, point, token),
        _ => typed::<B, 4>(hooks, point, token),
    }
}
